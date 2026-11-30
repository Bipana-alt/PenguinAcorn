
import gzip
from pathlib import Path
from collections import Counter
import torch

from acorn.stages.graph_construction.models.utils import graph_intersection
from acorn.stages.track_building.utils import rearrange_by_distance
from acorn.utils.loading_utils import save_pyg

BASE = Path("/fs/scratch/PLS0144/Bipana/TraclMl/metric_learning")

INPUTS = {
    42: BASE / "1seed42/testset",
    56: BASE / "retrain_1gpu/testset",
    58: BASE / "1seed58/testset",
}

OUTPUT = BASE / "majority_vote_1gpu/testset"


def load_graph(path):
    with gzip.open(path, "rb") as f:
        return torch.load(f, map_location="cpu", weights_only=False)


def normalized_edges(graph):
    edges = rearrange_by_distance(
        graph, graph.edge_index.clone()
    )
    return set(map(tuple, edges.T.tolist()))


def main():
    file_sets = {
        seed: {p.name for p in folder.glob("*.pyg.gz")}
        for seed, folder in INPUTS.items()
    }

    if not all(file_sets.values()):
        raise RuntimeError("Missing inference graphs.")

    if not all(s == file_sets[42] for s in file_sets.values()):
        raise RuntimeError("Test event lists do not match.")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for filename in sorted(file_sets[42]):
        graphs = {
            seed: load_graph(INPUTS[seed] / filename)
            for seed in INPUTS
        }

        reference = graphs[42]

        for seed in (56, 58):
            if not torch.equal(reference.hit_id, graphs[seed].hit_id):
                raise RuntimeError("Hit ordering mismatch.")

            if not torch.equal(
                reference.track_edges, graphs[seed].track_edges
            ):
                raise RuntimeError("Truth edge mismatch.")

        votes = Counter()

        for graph in graphs.values():
            votes.update(normalized_edges(graph))

        selected = sorted(
            edge for edge, count in votes.items()
            if count >= 2
        )

        if selected:
            edges = torch.tensor(
                selected, dtype=torch.long
            ).T.contiguous()
        else:
            edges = torch.empty((2, 0), dtype=torch.long)

        edges, y, truth_map = graph_intersection(
            edges,
            reference.track_edges,
            return_y_pred=True,
            return_truth_to_pred=True,
            unique_pred=False,
            undirected=False,
        )

        voted = reference.clone()
        voted.edge_index = edges
        voted.y = y
        voted.truth_map = truth_map

        if hasattr(voted, "batch"):
            del voted.batch
        if hasattr(voted, "ptr"):
            del voted.ptr

        output_path = OUTPUT / filename.removesuffix(".gz")
        save_pyg(voted, str(output_path))

        print(
            f"{filename}: "
            f"seed42={graphs[42].edge_index.shape[1]}, "
            f"seed56={graphs[56].edge_index.shape[1]}, "
            f"seed58={graphs[58].edge_index.shape[1]}, "
            f"voted={edges.shape[1]}, "
            f"true={int(y.sum())}"
        )

    print("\nMajority voting completed.")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
