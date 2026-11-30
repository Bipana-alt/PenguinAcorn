import os
#import gc

import yaml
import torch
import scipy.sparse as sps
import pandas as pd
from tqdm import tqdm
import time
from time import perf_counter
import logging
import importlib
from pytorch_lightning import LightningModule
from collections import OrderedDict
import psutil
 
from acorn.stages.graph_construction.models.utils import build_edges
from acorn.stages.track_building import utils
from torch_geometric.utils import to_scipy_sparse_matrix
from acorn.utils.version_utils import get_pyg_data_keys
from acorn.stages.track_building.models import cc_and_walk_utils
 
from acorn.utils import handle_edge_features
 
import torch._dynamo
torch._dynamo.config.suppress_errors = False
torch._dynamo.config.verbose = True

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True

pd.set_option("display.float_format", "{:10.4f}".format)
 
import torch.utils.benchmark as benchmark

# --- Logging configuration ---
import sys
LOG_DIR = os.path.join(os.getcwd(), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "pipeline.log")

# Remove all handlers associated with the root logger object (to avoid duplicate/conflicting handlers)
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w"),
        logging.StreamHandler(sys.stdout)
    ]
)
logging.info("Logging initialized. Log file: %s", LOG_FILE)
# Set the PyTorch CUDA memory allocation config
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
logging.info("PYTORCH_CUDA_ALLOC_CONF: %s", os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))

try:
    import wandb
except ImportError:
    wandb = None
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.loggers.wandb import WandbLogger

 
# Local imports
from ..pipeline_stage import PipeLineStage

#from ....core.pruning import prune_sequence
import torch.utils.benchmark as benchmark
# ✅ Set Triton block size and memory settings via environment variables
os.environ["TORCHINDUCTOR_TUNING_BACKEND"] = "inductor"  # Ensure inductor backend is used
os.environ["TORCHINDUCTOR_MAX_AUTOTUNE"] = "1"  # Prevent aggressive tuning
os.environ["TRITON_NUM_STAGES"] = "3"  # Reduce num_stages to avoid memory errors
os.environ["TRITON_NUM_WARPS"] = "4"  # Reduce num_warps for stability
os.environ["TRITON_BLOCK_M"] = "64"
os.environ["TRITON_BLOCK_N"] = "64"
os.environ["TRITON_BLOCK_K"] = "32"
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

import torch._inductor.config as config
torch._inductor.config.force_fuse_int_mm_with_mul = True
torch._inductor.config.use_mixed_mm = True
 
class PipeLine(PipeLineStage):
    def __init__(self, hparams):
        super().__init__(hparams)
        """
        Initialise the Pipeline - a python implementation of the Inference Pipeline.
        """
        self.hparams = hparams
        self.process = psutil.Process()  # Cache the psutil.Process object
        self.use_pyg = True
        # Flag to indicate whether PyTorch Geometric (PyG) is used in the pipeline
        # Set device based on hparams["accelerator"] if provided, else auto-detect
        if "accelerator" in self.hparams:
            if self.hparams["accelerator"] == "gpu" and torch.cuda.is_available():
                self.device = "cuda"
            elif self.hparams["accelerator"] == "gpu":
                logging.warning("GPU accelerator requested but not available. Falling back to CPU.")
                self.device = "cpu"
                num_threads = self.hparams.get("num_threads", int(os.environ.get("NUM_THREADS", os.cpu_count())))
                torch.set_num_threads(num_threads)  # Use configurable or default CPU cores
                logging.info(f"Using {num_threads} CPU threads.")
                torch.set_num_threads(os.cpu_count())  # Use all CPU cores
        else:
            # Default: auto-detect
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logging.info(f"MKL Enabled: {torch.backends.mkl.is_available()}")
        logging.info(f"OpenMP Enabled: {torch.backends.openmp.is_available()}")

        self.model_inference_function_lookup = {
            "AthenaReader": "AthenaReaderInfer",
            "PyModuleMap": "moduleMapInfer",
            "InteractionGNN2": "interactionGNN2Infer",
            "InteractionGNN2WithPyG": "interactionGNN2Infer",
            "ChainedInteractionGNN2": "interactionGNN2Infer",
            "RecurrentInteractionGNN2": "interactionGNN2Infer",
            "ConnectedComponents": "cCInfer",
            "CCandWalk": "cCInfer",
            "FastWalkthrough": "cCInfer",
            "MetricLearning": "metricLearningInfer",
            "GNNFilter": "FilteringInfer",
        }

        logging.info("Initializing the pipeline...")
        self.stages = self.initialize_stages()
        self.warmup_runs = self.hparams.get("warmup_runs", 0)  # Default to 0 if not provided
        self.hparams["output_file"] = self.hparams.get("output_file", "default_output.csv")
        # self.profiler = PipelineProfiler(self.device, self.hparams, self.warmup_runs * 6)
        # memory_tracking_list = self.hparams.get("memory_tracking_list", [])
        # stage_dir = self.hparams.get("stage_dir", "./")
        # max_memory_tracking_list_size = 100  # Define a reasonable cap
        # memory_tracking_list_size = min(len(self.hparams["memory_tracking_list"]), max_memory_tracking_list_size)
        # self.memory_tracker = Memory_Usage(self.warmup_runs * memory_tracking_list_size, self.hparams["stage_dir"], self.hparams["output_file"])  # times 10 for full pipeline
        # self.memory_tracker = Memory_Usage(self.warmup_runs * len(self.hparams["memory_tracking_list"]), self.hparams["stage_dir"], self.hparams["output_file"]) # times 10 for full pipeline

        if hparams["wandb"]:
            if wandb is not None:
                wandb.init(
                    project=hparams["project"],
                    # track hyperparameters and run metadata
                    config=hparams
                )

            self.logger = (
                WandbLogger(
                    project=hparams["project"],
                    save_dir=hparams["stage_dir"],
                    # Maybe some of the other ones need configured, idk
                )
            if wandb is not None
            else CSVLogger(save_dir=hparams["stage_dir"])
            )
        else:
            self.logger = None

        logging.info("Results file: %s", self.hparams["stage_dir"] + self.hparams["output_file"])
        logging.info("Pipeline initialized.")
 
    def log_memory_usage(self, message_prefix=""):
        if self.device == "cuda":
            stats = torch.cuda.memory_stats()
            current_bytes_requirement = stats["allocated_bytes.all.current"]
            peak_bytes_requirement = stats["allocated_bytes.all.peak"]
            torch.cuda.reset_peak_memory_stats()
            logging.info(
                f"{message_prefix}Peak memory requirement: {peak_bytes_requirement / 1024 ** 3:.2f} GB"
            )

            if self.hparams.get("memory_tracker", False):
                self.memory_tracker.add(peak_bytes_requirement)
    
        else:
            memory_usage = self.process.memory_info().rss / (
                1024 * 1024
            )  # Convert to MB
            logging.info(f"{message_prefix}Current memory usage: {memory_usage:.2f} MB")
            print(f"{message_prefix}Current memory usage: {memory_usage:.2f} MB")
 
    def initialize_stages(self):
        stages = []
        for stage_info in self.hparams["infer_stages"]:
            model_instance, model_function = self.setup_stage(stage_info)
            stages.append({"model": model_instance, "model_function": model_function})
        return stages
 
    def setup_stage(self, stage_info):
        torch._dynamo.reset() 
        config_path = stage_info["config"]
        model_name = stage_info["model"]
        module_path = f"acorn.stages.{stage_info['stage_type']}"
        model_class = self.get_class_from_module(module_path, model_name)
        model_config = self.load_config(config_path)
        model_instance = self.create_model_instance(model_class, model_config).to(
            self.device
        )
        model_function = self.get_inference_function(model_name)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_instance = model_instance.to(device)

        torch._dynamo.config.capture_dynamic_output_shape_ops = True   
        # Compile models
        if self.hparams["torch_compile"]:
            # Compile metric learning
            if model_name == "MetricLearning":     
                model_instance.apply_embedding = torch._dynamo.optimize("inductor")(model_instance.apply_embedding)
                model_instance.apply_embedding = torch.compile(model_instance.apply_embedding, dynamic=True, mode="max-autotune")
            # Compile GNNFilter
            if model_name == "GNNFilter":    
                model_instance.gnn = torch.compile(model_instance.gnn, dynamic=True, mode="max-autotune")
                model_instance.net = torch.compile(model_instance.net, dynamic=True, mode="max-autotune")
            # Compile interaction gnn
            elif model_name == "InteractionGNN2WithPyG" or model_name == "InteractionGNN2" or model_name == "ChainedInteractionGNN2" or model_name == "RecurrentInteractionGNN2":     
                model_instance = torch.compile(model_instance, dynamic=True, mode="max-autotune")
        if model_name == "MetricLearning" or model_name == "GNNFilter" or model_name == "InteractionGNN2WithPyG" or model_name == "InteractionGNN2":
            model_instance.eval()
        return model_instance, model_function
 
    def load_config(self, config_path):
        with open(config_path, "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        return config
 
    def create_model_instance(self, model_class, model_config):
        if issubclass(model_class, LightningModule):
            checkpoint_path = model_config.get("checkpoint")
            logging.info("Checkpoint Path: %s", checkpoint_path)
            if checkpoint_path:
                model_instance = model_class.load_from_checkpoint(
                    checkpoint_path, map_location=self.device
                )
                model_instance._hparams = {
                    **model_instance.hparams,
                    **model_config,
                }
                return model_instance
 
        model_instance = model_class(model_config)
 
        return model_instance
 
    def merge_configs(self, model_hparams, pipeline_config):
        return {**model_hparams, **pipeline_config}
 
    def get_inference_function(self, model_name):
        return getattr(self, self.model_inference_function_lookup[model_name])
 
    @staticmethod
    def get_class_from_module(module_path, class_name):
        module = importlib.import_module(module_path)
        return getattr(module, class_name)
 
    def to(self, device):
        return self
 
    def timed(self, fn):
        if self.device == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
            start = time.time()
            starter.record()
            result = fn()
            ender.record()
            end = time.time()
            torch.cuda.synchronize()
            return result, starter.elapsed_time(ender) / 1000, end - start
        else:
            start = time.time()
            result = fn()
            end = time.time()
            return result, end - start
 
    def infer_events(self, dataset, data_name):
        """
        Build the graphs for the data.
        """
        logging.info(f"Run inference for {data_name}")
        os.makedirs(self.hparams["stage_dir"], exist_ok=True)
        resultsDF = pd.DataFrame()
 
        all_metrics = []
        gpu_time = 0
 
        if self.device == "cuda":
            logging.info(f"Warming up on {data_name}...")
            truth = None 
            # Run some warm-up iterations
            for i in range(self.warmup_runs):
                self.infer_event(dataset[i], data_name, truth)
            os.makedirs(self.hparams["stage_dir"], exist_ok=True)
 
        torch.cuda.reset_peak_memory_stats()  # Reset stats before measurement
        gpu_time = 0
        if self.device == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
        start = time.time()
        if self.device == "cuda":
            starter.record()        
        for batch in tqdm(dataset):
            batch, metrics = self.infer_event(batch, data_name, truth=None)
            all_metrics.append(metrics)

        if self.device == "cuda":
            ender.record()
            torch.cuda.synchronize()
            gpu_time = starter.elapsed_time(ender) / 1000.0
        end = time.time()
        logging.info(f"Total time: {end - start:.2f} seconds")
        logging.info(f"Total GPU time: {gpu_time:.2f} seconds")
        logging.info(f"Total CPU time: {end - start - gpu_time:.2f} seconds")
        
        peak_memory = torch.cuda.max_memory_allocated() / 1e6
        logging.info(f"Peak memory usage: {peak_memory:.2f} MB")
        
        # This is needed to place dummy data when we don't run module map
        if "7_num_edges_bg" not in all_metrics:
            for index in range(len(all_metrics)):
                #all_metrics[index].append(("7_num_edges_bg", 0))
                all_metrics[index]["num_edges_bg"] = 0

        resultsDF = metrics_to_dataframe(all_metrics)
        resultsDF.set_index("event_id", inplace=True)
        resultsDF.index = resultsDF.index.astype(str)

        resultsDF.loc["mean"] = resultsDF.mean(numeric_only=True)
        resultsDF.loc["std"] = resultsDF.std(numeric_only=True)
        resultsDF["num_nodes"] = resultsDF["num_nodes"].astype(int)
        # resultsDF["7_num_edges_bg"] = resultsDF["7_num_edges_bg"].astype(int)
        if self.stages[0]["model"] == "MetricLearning":
            resultsDF["7_num_edges_fil"] = resultsDF["7_num_edges_fil"].astype(int)
            #resultsDF["7_num_edges_gnn"] = resultsDF["7_num_edges_gnn"].astype(int)
 
        resultsDF = resultsDF.loc[:, (resultsDF != 0).any(axis=0)]
        resultsDF = resultsDF.reindex(sorted(resultsDF.columns), axis=1)
 
        resultsDF.to_csv(
            self.hparams["stage_dir"] + self.hparams["output_file"],
            mode="w",
            header=True,
        )
        with open(self.hparams["stage_dir"] + self.hparams["output_file"], "a") as f:  
            print(f"\nPeak memory usage: {peak_memory:.2f} MB", file=f)
        # Create a csv file containing the memory logging info
        if self.hparams["memory_tracker"]:
            self.memory_tracker.handle_memory_logging(all_metrics)
        
        # Create txt file of profiler results
        if self.hparams["profiler"]:
            wall_times = []
            gpu_times = []
            row_labels = []
            for key, value in self.profiler.profiler.items():
                if key != "warmup":
                    wall = value["wall"]["time"] / value["wall"]["count"]
                    gpu = value["gpu"]["time"] / value["gpu"]["count"]
                    wall_times.append(wall)
                    gpu_times.append(gpu)
                    row_labels.append(key)
            profiler_dataframe = pd.DataFrame({"":row_labels, "Wall Time": wall_times, "GPU Times": gpu_times})
            profiler_dataframe.to_csv(
            self.hparams["stage_dir"] + "profiler_" + self.hparams["output_file"][:-3] + ".txt",
            mode="w",
            header=True,
        )

        if self.logger:
            wandb.finish()
 

    def infer_event(self, batch, data_name, truth=None):
        metrics = OrderedDict(
            [("event_id", batch.event_id), ("num_nodes", batch.hit_id.size(0))]
        )
        for stage in self.stages:
            # logging.info(
            #     f"Running {stage['model'].__class__.__name__} stage, with batch on device {self.device}..."
            # )
            model = stage["model"]
            model_function = stage["model_function"]
           
            if self.hparams["profiler"]:
                batch, stage_metrics = self.profile_time(batch, model, data_name, truth, model_function.__name__)
            else:
                batch, stage_metrics = model_function(batch, model, data_name, truth=truth)
            metrics.update(stage_metrics)
        return batch, metrics
 
    # cCInfer, interactionGNN2Infer, FilteringInfer, metricLearningInfer
    def timings(self, batch, model, data_name, truth, model_function, stage):
        ml = benchmark.Timer(
        stmt='model_function(batch, model, data_name, truth=truth)',
        setup='import __main__',
        globals={"batch": batch, "model": model, "data_name": data_name, "truth": truth, "model_function": model_function})
        print(f"\n{stage} Stage: ", ml.timeit(1), "\n")
 
    def profile_time(self,batch, model, data_name, truth, model_name):
        if model_name == "metricLearningInfer":
            return self.profiler.metricLearningInferProfile(batch, model, data_name, truth=truth)
        elif model_name == "FilteringInfer":
            return self.profiler.GNNFilterProfile(batch, model, data_name, truth=truth)
        elif model_name == "interactionGNN2Infer":
            return self.profiler.interactionGNN2InferProfile(batch, model, data_name, truth=truth)
        elif model_name == "cCInfer":
            return self.profiler.ccInferProfile(batch, model, data_name, truth=truth)
 
    def moduleMapInfer(self, batch, model, data_name, truth):
        metrics = OrderedDict()
        gpu_time = 0
        if self.device == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
        start = time.time()
        if self.device == "cuda":
            starter.record()
        batch = model.build_graph(batch, truth)
 
        if self.device == "cuda":
            ender.record()
            torch.cuda.synchronize()
            gpu_time = starter.elapsed_time(ender) / 1000.0
        end = time.time()
        metrics["1_moduleMap_time"] = end - start
        metrics["1_moduleMap_gpu_time"] = gpu_time
        metrics["7_num_edges_bg"] = batch.edge_index.size(1)
        if "moduleMap" in self.hparams["memory_tracking_list"]:
            self.log_memory_usage("After ModuleMap processing: ")
        return batch, metrics
   
    def countNonZeroWeights(self, model):
        non_zeros = 0
        zeros = 0
        for param in model.parameters():
            if param is not None:
                zeros += param.numel() - param.nonzero().size(0)
                non_zeros += param.nonzero().size(0)
        return (non_zeros, zeros)
   
    def metricLearningInfer(self, batch, model, data_name, **kwargs):
        # print("Number of Parameters: ", self.countNonZeroWeights(model)[0])
        metrics = OrderedDict()
        gpu_ml_time = 0
        batch = batch.to(self.device,non_blocking=True)
        #comp_model = torch.compile(model.apply_embedding, dynamic=True, mode="max-autotune")
    
        if self.device == "cuda":
            starter_ml, ender_ml = torch.cuda.Event(
                enable_timing=True
            ), torch.cuda.Event(enable_timing=True)
        # Apply the Metric Learning model to the batch
        start_ml = time.time()
        if self.device == "cuda":
            starter_ml.record()

        #with torch.no_grad():
        #     # Start ddp tracker
        #     if self.hparams["ddp_flops_tracker"]:
        #         prof = FlopsProfiler(model)
        #         prof.start_profile()
        if self.device == "cuda" and self.hparams["amp_autocast"]:
            with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                # with profiler.profile(use_device = 'cuda') as prof:
                    embedding = model.apply_embedding(batch)
        else:
            embedding = model.apply_embedding(batch)
        #print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
            # End ddp tracker
            # if self.hparams["ddp_flops_tracker"]:
            #     prof.stop_profile()
            #     print("DDP:", prof.get_total_flops() / 1000000000000)
            #     prof.end_profile()

        if self.device == "cuda":
            ender_ml.record()
            torch.cuda.synchronize()
            gpu_ml_time = starter_ml.elapsed_time(ender_ml) / 1000.0
        end_ml = time.time()
        metrics["1_metric_learing_time"] = end_ml - start_ml
        metrics["1_metric_learning_gpu_time"] = gpu_ml_time
        if self.device == "cuda":
            starter_bg, ender_bg = torch.cuda.Event(
                enable_timing=True
            ), torch.cuda.Event(enable_timing=True)
        start_bg = time.time()
        start_time = perf_counter()
        if self.device == "cuda":
            starter_bg.record()
        # with profiler.profile(use_cuda=True) as prof:
            batch.edge_index = build_edges(
                query=embedding.to(self.device, non_blocking=True),  # Ensure it's on CUDA
                database=embedding.to(self.device, non_blocking=True),  # Ensure it's on CUDA
                indices=None,
                r_max=model.hparams["r_infer"], 
                k_max=model.hparams["knn_infer"],  
                backend= model.hparams["backend"], 
            )
        #print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
        # # Calculate truth from intersection between Prediction graph and Truth graph
        batch.edge_index, batch.edge_y, batch.track_to_edge_map, true_edges = model.get_truth(
            batch, batch.edge_index
        )

        #model.remove_duplicate_edges(batch)
        if self.device == "cuda":
            ender_bg.record()
            torch.cuda.synchronize()
            gpu_bg_time = starter_bg.elapsed_time(ender_bg) / 1000.0
        end_bg = time.time()
        end_time = perf_counter()
        metrics["2_build_graph_time"] = end_bg - start_bg
        metrics["2_build_graph_time_perf"] = end_time - start_time
        if self.device == "cuda" or self.device == "gpu":
            metrics["2_build_graph_gpu_time"] = gpu_bg_time
        metrics["7_num_edges_bg"] = batch.edge_index.size(1)
        # Add metrics for the GNN application
        # metrics["num_scores_above_threshold"] = (batch.scores > 0.5).sum().item()
        if "metricLearning" in self.hparams["memory_tracking_list"]:
            self.log_memory_usage("After metricLearning processing: ")
        return batch, metrics
 
   
    def FilteringInfer(self, batch, model, data_name, **kwargs):
        metrics = OrderedDict()
        gpu_fil_time = 0
        batch = batch.to(self.device, non_blocking=True)
        #print(batch.event_id)
        self.amp_dtype = torch.float16
        # ✅ Ensure CUDA is warmed up
        #torch.cuda.empty_cache()
        torch.cuda.memory._set_allocator_settings("max_split_size_mb:64")

        num_edges_bg = batch.edge_index.size(1)

        if self.device == "cuda":
            starter_fil, ender_fil = torch.cuda.Event(
                enable_timing=True
            ), torch.cuda.Event(enable_timing=True)
        # Apply the Metric Learning model to the batch
        start_fil = time.time()
        if self.device == "cuda":
            starter_fil.record()
        #torch.compiler.cudagraph_mark_step_begin()
        x = model.stack_x(batch)   
        z = model.gnn(x, batch.edge_index)
        with torch.no_grad():    
            if self.device == "cuda" and self.hparams["amp_autocast"]:
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                    #z = model.gnn(x, batch.edge_index)
                    out = model.split_batch(z, batch.edge_index, self.hparams["filter_batch_size"])
            else:
            #with profiler.profile(use_device = 'cuda') as prof:
                #z = model.gnn(x, batch.edge_index)
                out = model.split_batch(z, batch.edge_index, self.hparams["filter_batch_size"])
        batch.edge_scores = torch.sigmoid(out)
        
        batch.edge_index[:, batch.edge_index[0] > batch.edge_index[1]] = batch.edge_index[
            :, batch.edge_index[0] > batch.edge_index[1]
        ].flip(0)   
        
        if self.device == "cuda":
            ender_fil.record()
            torch.cuda.synchronize()
            gpu_fil_time = starter_fil.elapsed_time(ender_fil) / 1000.0
            #max_memory_py = torch.cuda.max_memory_allocated(self.device) / 1024**3
        end_fil = time.time()
        #print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10)) 
        metrics["3_filtering_time"] = end_fil - start_fil
        metrics["3_filtering_gpu_time"] = gpu_fil_time
        #metrics["3_filtering_memory"] = max_memory_py
        metrics["3_num_edges_bg"] = num_edges_bg

        if "filtering" in self.hparams["memory_tracking_list"]:
            self.log_memory_usage("After Filtering processing: ")
        #print(f"Max memory allocated: {torch.cuda.max_memory_allocated() / 1e9} GB")
        #del out
 
        metrics["7_num_edges_fil"] = (batch.edge_scores > self.hparams["edge_cut"]).sum().item()    
        # gc.collect()
        # torch.cuda.empty_cache()
        return batch, metrics
 
    def interactionGNN2Infer(self, batch, model, data_name, **kwargs):
        metrics = OrderedDict()
        gpu_preprocess_time = 0
        gpu_gnn_time = 0
        batch.to(self.device)        
        batch, gpu_preprocess_time, cpu_preprocess_time = self.timed(lambda: self.preprocess(batch, model))
        batch, gpu_gnn_time, cpu_gnn_time = self.timed(lambda: self.infer_GNN(batch, model, model))   
        metrics["4_preprocess_time"] = cpu_preprocess_time
        metrics["4_preprocess_gpu_time"] = gpu_preprocess_time
        metrics["5_interactionGNN2_time"] = cpu_gnn_time
        metrics["5_interactionGNN2_gpu_time"] = gpu_gnn_time

        if "interactionGNN2" in self.hparams["memory_tracking_list"]:
            self.log_memory_usage("After interactionGNN2Infer processing: ")
        return batch, metrics

    def preprocess(self, batch, model):
        # add_node_features(batch, model.hparams)
        #model.hparams["input_cut"] = 0.05
        #if model.hparams.get("input_cut") is not None:
        #batch.edge_index = batch.edge_index[:, batch.edge_scores > model.hparams["input_cut"]]

        if model.hparams["edge_features"] is not None:
            add_edge_features(batch, model.hparams)
            #batch.edge_features.copy_(add_edge_features(batch, model.hparams))
        return batch
    
    def infer_GNN(self, batch, model, model_ao):
        batch = batch.to(self.device)
        node_features = torch.stack(
                [batch[feature] for feature in model.hparams["node_features"]], dim=-1
            ).to(torch.float32)
        edge_attr = torch.stack(
            [batch[feature] for feature in model.hparams["edge_features"]], dim=-1
        ).to(torch.float32)
        with torch.inference_mode():
            if self.device == "cuda" and self.hparams["amp_autocast"]:
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                    batch.scores = torch.sigmoid(model(batch))
            else:
                batch.scores = torch.sigmoid(model(batch))
            return batch
 
    def cCInfer(self, batch, model, data_name, **kwargs):
        metrics = OrderedDict()
        start_event = time.time()
        gpu_time = 0
        if self.device == "cuda":
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            starter.record()
        # batch.labels = build_tracks_cc(batch, model.hparams["score_cut_cc"])
        batch = model._build_tracks_one_evt( #_build_event(
            batch,
            #on_truth_particle_edges=False,
            #on_true_graph_edges=False,
            #score_cut=model.hparams["score_cut_cc"],
            output_dir="",
        )
 
        if self.device == "cuda":
            ender.record()
            torch.cuda.synchronize()
            gpu_time = starter.elapsed_time(ender) / 1000.0
        end = time.time()
 
        metrics["6_cCInfer_time"] = end - start_event
        metrics["6_cCInfer_gpu_time"] = gpu_time
        if "ccInfer" in self.hparams["memory_tracking_list"]:
            self.log_memory_usage("After trackbuilding processing: ")
        # batch = batch.to("cpu")
        # model._save_event(
        #     batch,
        #     data_name,
        # )
        return batch, metrics
 
 
def make_result_summary(
    n_reconstructed_particles,
    n_particles,
    n_matched_tracks,
    n_tracks,
    n_dup_reconstructed_particles,
    eff,
    fake_rate,
    dup_rate,
):
    summary = f"Number of reconstructed particles: {n_reconstructed_particles}\n"
    summary += f"Number of particles: {n_particles}\n"
    summary += f"Number of matched tracks: {n_matched_tracks}\n"
    summary += f"Number of tracks: {n_tracks}\n"
    summary += (
        "Number of duplicate reconstructed particles:"
        f" {n_dup_reconstructed_particles}\n"
    )
    summary += f"Efficiency: {eff:.3f}\n"
    summary += f"Fake rate: {fake_rate:.3f}\n"
    summary += f"Duplication rate: {dup_rate:.3f}\n"
 
    return summary
 
 
def tracking_efficiency(dataset, config):
    """
    Plot the track efficiency vs. pT of the edge.
    """
    all_y_truth, all_pt = [], []
    # dataset = getattr(self, config["dataset"])
 
    evaluated_events = []
    for event in tqdm(dataset):
        evaluated_events.append(
            utils.evaluate_labelled_graph(
                event,
                matching_fraction=config["matching_fraction"],
                matching_style=config["matching_style"],
                sel_conf=config["target_tracks"],
                min_track_length=config["min_track_length"],
            )
        )
 
    evaluated_events = pd.concat(evaluated_events)
    # print("Debug: ", evaluated_events)
    particles = evaluated_events[evaluated_events["is_reconstructable"]]
    reconstructed_particles = particles[
        particles["is_reconstructed"] & particles["is_matchable"]
    ]
    tracks = evaluated_events[evaluated_events["is_matchable"]]
    matched_tracks = tracks[tracks["is_matched"]]
 
    n_particles = len(particles.drop_duplicates(subset=["event_id", "particle_id"]))
    n_reconstructed_particles = len(
        reconstructed_particles.drop_duplicates(subset=["event_id", "particle_id"])
    )
 
    n_tracks = len(tracks.drop_duplicates(subset=["event_id", "track_id"]))
    n_matched_tracks = len(
        matched_tracks.drop_duplicates(subset=["event_id", "track_id"])
    )
 
    n_dup_reconstructed_particles = (
        len(reconstructed_particles) - n_reconstructed_particles
    )
 
    eff = n_reconstructed_particles / n_particles
    fake_rate = 1 - (n_matched_tracks / n_tracks)
    dup_rate = n_dup_reconstructed_particles / n_reconstructed_particles
 
    result_summary = make_result_summary(
        n_reconstructed_particles,
        n_particles,
        n_matched_tracks,
        n_tracks,
        n_dup_reconstructed_particles,
        eff,
        fake_rate,
        dup_rate,
    )
 
    print(f"Number of reconstructed particles: {n_reconstructed_particles}")
    print(f"Number of particles: {n_particles}")
    print(f"Number of matched tracks: {n_matched_tracks}")
    print(f"Number of tracks: {n_tracks}")
    print(
        f"Number of duplicate reconstructed particles: {n_dup_reconstructed_particles}"
    )
    print(f"Efficiency: {eff:.3f}")
    print(f"Fake rate: {fake_rate:.3f}")
    print(f"Duplication rate: {dup_rate:.3f}")
 
    log = logging.getLogger("Track Building Results")
    log.info("Result Summary :\n\n" + result_summary)
    res_fname = os.path.join(
        config["stage_dir"],
        f"results_summary_{config['matching_style']}.txt",
    )
 
    with open(res_fname, "w") as f:
        f.write(result_summary)
 
    # First get the list of particles without duplicates
    grouped_reco_particles = particles.groupby("particle_id")["is_reconstructed"].any()
    # particles["is_reconstructed"] = particles["particle_id"].isin(grouped_reco_particles[grouped_reco_particles].index.values)
    particles.loc[
        particles["particle_id"].isin(
            grouped_reco_particles[grouped_reco_particles].index.values
        ),
        "is_reconstructed",
    ] = True
    particles = particles.drop_duplicates(subset=["particle_id"])
 
    # Plot the results across pT and eta (if provided in conf file)
    os.makedirs(config["stage_dir"], exist_ok=True)
 
    plot_config = config["plots"]["tracking_efficiency"]
    for var, varconf in plot_config["variables"].items():
        utils.plot_eff(
            particles,
            var,
            varconf,
            save_path=os.path.join(
                config["stage_dir"],
                f"track_reconstruction_eff_vs_{var}_{config['matching_style']}.png",
            ),
        )
 
 
def scale_features(event, config):
    """
    Handle feature scaling for the event
    """
 
    if (
        config is not None
        and "node_scales" in config.keys()
        and "node_features" in config.keys()
    ):
        assert isinstance(
            config["node_scales"], list
        ), "Feature scaling must be a list of ints or floats"
        for i, feature in enumerate(config["node_features"]):
            assert feature in get_pyg_data_keys(
                event
            ), f"Feature {feature} not found in event"
            event[feature] = event[feature] / config["node_scales"][i]
 
    return event
 
 
def add_edge_features(event, config):
    if "edge_features" in config.keys():
        assert isinstance(
            config["edge_features"], list
        ), "Edge features must be a list of strings"
        handle_edge_features(event, config["edge_features"])
    return event
 
 
def build_tracks_cc(batch, score_cut):
    edge_mask = batch.scores > score_cut
    # Get number of nodes
    if hasattr(batch, "num_nodes"):
        num_nodes = batch.num_nodes
    elif hasattr(batch, "x"):
        num_nodes = batch.x.size(0)
    elif hasattr(batch, "x_x"):
        num_nodes = batch.x_x.size(0)
    else:
        num_nodes = batch.edge_index.max().item() + 1
    # Convert to sparse scipy array
    sparse_edges = to_scipy_sparse_matrix(
        batch.edge_index[:, edge_mask], num_nodes=num_nodes
    )
    # Run connected components
    _, candidate_labels = sps.csgraph.connected_components(
        sparse_edges, directed=False, return_labels=True
    )
    return torch.from_numpy(candidate_labels).long()
 
 
def build_tracks_ccWalk(graph, score_cut, cc_only=False):
    # Remove cycles by pointing all edges outwards (necessary for topo-sort)
    graph = graph.to("cpu")
    all_trks = dict()
 
    score_name = "scores"
    threshold = 0.01
 
    R = graph.r**2 + graph.z**2
    graph = cc_and_walk_utils.remove_cycles(graph)
 
    # remove low-scoring edges
    G = cc_and_walk_utils.filter_graph(graph, score_name, threshold)
    # topological sort is really needed only if we run the wrangler afterwards
    G = cc_and_walk_utils.topological_sort_graph(G)
 
    # Simple paths from connected components
    all_trks["cc"] = cc_and_walk_utils.get_simple_path(G)
 
    # Walkthrough on remaining non simple paths (ie with branching)
    if not cc_only:
        all_trks["walk"] = cc_and_walk_utils.walk_through(
            G,
            score_name,
            0.1,  # self.hparams["score_cut_walk"]["min"],
            0.6,  # self.hparams["score_cut_walk"]["add"],
        )
 
    # Add tracks labels to the graph
    cc_and_walk_utils.add_track_labels(graph, all_trks)
 
    # Make a dataframe from pyg graph
    d = utils.load_reconstruction_df(graph)
    # Keep only hit_id associtated to a tracks (label >= 0, not -1)
    d = d[d.track_id >= 0]
    # Make a dataframe of list of hits (one row = one list of hits, ie one track)
    tracks = d.groupby("track_id", group_keys=False)["hit_id"].apply(list)
    return tracks

def add_node_features(event, config):
    for i in [1, 2]:  # For each cluster
        for feature in ["r", "phi", "eta"]:
            if f"cluster_{feature}_{i}" in config["node_features"]:
                required_coords = (
                    ["x", "y"] if feature != "eta" else ["x", "y", "z"]
                )
                available_coords = [
                    coord
                    for coord in required_coords
                    if f"cluster_{coord}_{i}" in get_pyg_data_keys(event)
                ]
                if len(available_coords) != len(required_coords):
                    raise ValueError(
                        f"Missing coordinates for calculating 'cluster_{feature}_{i}'. Required: {', '.join(required_coords)}."
                    )

                # Calculate 'r' and 'phi' if both 'x' and 'y' are available
                if feature in ["r", "phi"]:
                    event[f"cluster_r_{i}"] = torch.sqrt(
                        event[f"cluster_x_{i}"] ** 2 + event[f"cluster_y_{i}"] ** 2
                    )
                    event[f"cluster_phi_{i}"] = torch.arctan2(
                        event[f"cluster_y_{i}"],
                        event[f"cluster_x_{i}"],
                    )

                # Calculate 'eta' if 'z' is also available
                if feature == "eta":
                    theta = torch.arctan2(
                        event[f"cluster_r_{i}"],
                        event[f"cluster_z_{i}"],
                    )
                    event[f"cluster_eta_{i}"] = -1.0 * torch.log(torch.tan(theta / 2.0))
    return event

 
 
def metrics_to_dataframe(metrics):
    """
    Convert a list of metric dictionaries to a pandas DataFrame.
    Handles cases where dictionaries may have different sets of keys.
    """
    # Ensure all dictionaries have the same set of keys
    all_keys = set().union(*(d.keys() for d in metrics))
    # Preprocess metrics to ensure consistent keys and data types
    normalized_metrics = []
    for metric in metrics:
        normalized_metric = {}
        for key in all_keys:
            value = metric.get(key, None)
            # Convert non-serializable objects to strings
            if not isinstance(value, (int, float, str, bool, type(None))):
                value = str(value)
            normalized_metric[key] = value
        normalized_metrics.append(normalized_metric)

    # Create DataFrame
    resultsDF = pd.DataFrame.from_records(normalized_metrics)
    return resultsDF