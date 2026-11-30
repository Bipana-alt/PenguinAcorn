# Copyright (C) 2023 CERN for the benefit of the ATLAS collaboration

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This class represents the entire logic of the graph construction stage. In particular, it
1. Loads events from the Athena-dumped csv files
2. Processes them into PyG Data objects with the specificied structure (see docs)
3. Runs the training of the metric learning or module map
4. Can run inference to build graphs
5. Can run evaluation to plot/print the performance of the graph construction

TODO: Update structure with the latest Gravnet base class
"""
import importlib
import sys

sys.path.append("../")
import os
import re
import yaml
from torch_geometric.data import Dataset
import torch
from class_resolver import ClassResolver
from class_resolver import ClassResolver
import numpy as np
import pandas as pd
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from acorn.utils import run_data_tests, plot_eff_pur_region

# from acorn.utils import eval_utils
from acorn.utils.mapping_utils import get_condition_lambda
from acorn.utils import eval_utils
from acorn.utils.version_utils import get_pyg_data_keys
from acorn.utils.loading_utils import (
    add_variable_name_prefix_in_pyg,
    remove_variable_name_prefix_in_pyg,
    infer_num_nodes,
)
from acorn.utils.loading_utils import load_datafiles_in_dir
from acorn.stages.track_building.track_building_stage import TrackBuildingStage
from acorn.utils import (
    load_datafiles_in_dir,
    run_data_tests,
    handle_weighting,
    handle_hard_cuts,
    remap_from_mask,
    handle_edge_features,
    get_optimizers,
    get_condition_lambda,
    get_variable_type,
    VariableType,
)

from acorn.stages.graph_construction.graph_construction_stage import EventDataset

class PipeLineStage:
    def __init__(self, hparams):
        super().__init__()
        """
        Initialise the Lightning Module that can scan over different GNN training regimes
        """
        # self.save_hyperparameters(hparams)
        self.trainset, self.valset, self.testset = None, None, None
        # self.use_pyg = (
        #     False  # You can set this to True if you want to use the PyG LightningModule
        # )
        self.use_csv = False  # You can set this to True if you want to use CSV Reading
        # self.dataset_class = EventDataset
        self.use_pyg = True
        self.dataset_resolver = ClassResolver(
            [
                EventDatasetPipe2,
                #GraphDataset,
            ],
            base=Dataset,
            default=EventDatasetPipe2, #GraphDataset, #EventDataset,
        )
        self.output_file = None

    def setup(self, stage="fit"):
        """
        The setup logic of the stage.
        1. Setup the data for training, validation and testing.
        2. Run tests to ensure data is of the right format and loaded correctly.
        3. Construct the truth and weighting labels for the model training
        """

        preprocess = True
        input_dir = "input_dir"
        if stage in ["fit", "predict"]:
            self.load_data(stage, self.hparams[input_dir], preprocess)
            self.test_data()
            torch.set_float32_matmul_precision(
                "medium" if stage == "fit" else "highest"
            )
        elif stage == "test":
            # during test stage, allow the possibility of
            if not self.hparams.get("reprocess_classifier"):
                print("Reading data from stage_dir without preprocessing")
                input_dir = "stage_dir"
                preprocess = False
            self.load_data(stage, self.hparams[input_dir], preprocess)
            torch.set_float32_matmul_precision("highest")

    def load_data(self, stage, input_dir, preprocess=True):
        """
        Load in the data for training, validation and testing.
        """
        transform = None
        if self.hparams.get("transform") is not None and stage != "test":
            t_list = []
            if self.hparams.get("transform") is not None and stage != "test":
                # dynamically initiate transformations from pyg. The 'transform' configuration should be a list of elements like
                # {module_name: torch_geometric.transforms, class_name: ToSparseTensor, init_kwargs: {remove_edge_index: false}}
                module = importlib.import_module(t["module_name"])
                t = getattr(module, t["class_name"])(**t["init_kwargs"])
                t_list.append(t)
            transform = T.Compose(t_list)
        for data_name, data_num in zip(
            ["trainset", "valset", "testset"], self.hparams["data_split"]
        ):
            if data_num > 0:
                dataset = self.dataset_resolver.make(
                    self.hparams.get("dataset_class"),
                    input_dir=input_dir,
                    data_name=data_name,
                    num_events=data_num,
                    stage=stage,
                    hparams=self.hparams,
                    preprocess=preprocess,
                    transform=transform,
                    use_pyg=self.use_pyg,
                    use_csv=self.use_csv,
                )
                setattr(self, data_name, dataset)

    def test_data(self):
        """
        Test the data to ensure it is of the right format and loaded correctly.
        """
        required_features = [
            "hit_x",
            # "edge_index", # for graph construction stage
            "track_edges",
            # "track_to_edge_map",
            # "edge_y",
        ]
        optional_features = [
            "track_particle_id",
            "track_particle_nhits",
            "track_particle_primary",
            "track_particle_pdgId",
            "hit_region",
            "track_particle_pt",
        ]
        run_data_tests(
            [
                dataset
                for dataset in [self.trainset, self.valset, self.testset]
                if dataset is not None
            ],
            required_features,
            optional_features,
        )

    @classmethod
    def infer(cls, config, checkpoint, output_file):
        """
        The gateway for the inference stage. This class method is called from the infer_stage.py script.
        """
        if output_file is not None:
            config["output_file"] = output_file
        event_constructor = cls(config)

        event_constructor.setup(stage="predict")
        
        for data_name in ["trainset", "valset", "testset"]:
            if getattr(event_constructor, data_name):
                event_constructor.infer_events(
                    dataset=getattr(event_constructor, data_name), data_name=data_name
                )

    def infer_events(self, dataset, data_name, output_file):
        """
        Build the graphs using the trained model. This is the only function that needs to be overwritten by the child class.
        """
        pass

    @classmethod
    def evaluate(cls, config):
        """
        The gateway for the evaluation stage. This class method is called from the eval_stage.py script.
        """

        # Load data from testset directory
        config = yaml.load(
            open(config["infer_stages"][3]["config"]), Loader=yaml.FullLoader
        )


        track_builder = TrackBuildingStage(config)
        track_builder.setup(stage="test")

        config = yaml.load(
            open(config["eval_stages"][0]["config"]), Loader=yaml.FullLoader
        )
        all_plots = config["plots"]

        # TODO: Handle the list of plots properly
        for plot_function, plot_config in all_plots.items():
            if hasattr(track_builder, plot_function):
                getattr(track_builder, plot_function)(plot_config, config)
            else:
                print(f"Plot {plot_function} not implemented")

    # def evaluate(cls, config, *args):
    #     """
    #     The gateway for the evaluation stage. This class method is called from the eval_stage.py script.
    #     """
    #     print(config['eval_stages'][0]['config'])
    #     # Load data from testset directory
    #     graph_constructor = cls(config).to(device)
    #     graph_constructor.use_csv = False
    #     graph_constructor.setup(stage="test")

    #     config = yaml.load(open(config['eval_stages'][0]['config']), Loader=yaml.FullLoader)
    #     print(config)
    #     all_plots = config["plots"]

    #     # TODO: Handle the list of plots properly
    #     for plot_function, plot_config in all_plots.items():
    #         if hasattr(eval_utils, plot_function):
    #             getattr(eval_utils, plot_function)(
    #                 graph_constructor, plot_config, config
    #             )
    #         else:
    #             print(f"Plot {plot_function} not implemented")

    def graph_region_efficiency_purity(self, plot_config, config):
        edge_truth, edge_regions = [], []
        node_r, node_z, node_regions = [], [], []

        for event in tqdm(self.testset):
            edge_truth.append(event.y)
            edge_regions.append(
                event.x_region[event.edge_index[0]]
            )  # Assign region depending on first node in edge

            node_r.append(event.x_r)
            node_z.append(event.x_z)
            node_regions.append(event.x_region)

        edge_truth = torch.cat(edge_truth).cpu().numpy()
        edge_positive = np.ones(len(edge_truth))
        edge_regions = torch.cat(edge_regions).cpu().numpy()

        node_r = torch.cat(node_r).cpu().numpy()
        node_z = torch.cat(node_z).cpu().numpy()
        node_regions = torch.cat(node_regions).cpu().numpy()

        fig, ax = plot_eff_pur_region(
            edge_truth,
            edge_positive,
            edge_regions,
            node_r,
            node_z,
            node_regions,
            plot_config,
        )
        fig.savefig(os.path.join(config["stage_dir"], "region_eff_pur.png"))

    def apply_target_conditions(self, event, target_tracks):
        """
        Apply the target conditions to the event. This is used for the evaluation stage.
        Target_tracks is a list of dictionaries, each of which contains the conditions to be applied to the event.
        """
        passing_tracks = torch.ones(event.truth_map.shape[0], dtype=torch.bool).to(
            self.device
        )

        for condition_key, condition_val in target_tracks.items():
            condition_lambda = get_condition_lambda(condition_key, condition_val)
            passing_tracks = passing_tracks * condition_lambda(event).to(self.device)

        event.target_mask = passing_tracks


class EventDatasetPipe2(EventDataset):
    """
    The custom default GNN dataset to load graphs off the disk
    """

    def __init__(
        self,
        input_dir,
        data_name,
        num_events,
        use_csv=False,
        hparams=None,
        transform=None,
        pre_transform=None,
        pre_filter=None,
        **kwargs,
    ):
        super().__init__(input_dir, data_name=data_name, num_events=num_events, 
                         use_csv=use_csv, hparams=hparams, transform=transform, 
                         pre_transform=pre_transform, pre_filter=pre_filter, )

        self.input_dir = input_dir
        self.data_name = data_name
        self.hparams = hparams
        self.num_events = num_events
        self.loaded = False
        self.use_csv = False
        self.evt_ids = self.find_evt_ids()