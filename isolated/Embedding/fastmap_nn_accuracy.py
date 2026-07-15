"""
Nearest-neighbor accuracy of FastMap across embedding dimensions.

For each graph and each dimension d, embeds the graph with FastMap, then
measures what fraction of nodes have the same nearest neighbor in the
original shortest-path distance space vs the embedded Euclidean space.
"""

import sys
sys.path.insert(0, ".")

import numpy as np
from pathlib import Path
from fastmap_graph_ml_pipeline import (
    create_generated_dataset,
    read_graph,
    shortest_path_distances,
    fastmap_python,
)

DIMENSIONS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16]
NUM_GRAPHS = 100
SEED = 42
RANDOM_STATE = 42


def nearest_neighbor_accuracy(distances: np.ndarray, coords: np.ndarray) -> float:
    num_nodes = distances.shape[0]
    if num_nodes < 2:
        return 1.0
    correct = 0
    for i in range(num_nodes):
        orig = distances[i].copy()
        orig[i] = np.inf
        nn_orig = int(np.argmin(orig))

        emb = np.linalg.norm(coords - coords[i], axis=1)
        emb[i] = np.inf
        nn_emb = int(np.argmin(emb))

        if nn_orig == nn_emb:
            correct += 1
    return correct / num_nodes


def run() -> None:
    artifacts_dir = Path("ml_artifacts_nn_accuracy")
    artifacts_dir.mkdir(exist_ok=True)
    dataset_dir = artifacts_dir / "graphs"

    manifest_path = create_generated_dataset(
        dataset_dir,
        num_graphs=NUM_GRAPHS,
        dataset_seed=SEED,
        problems=["vertex_cover"],
        size_choices=[6, 7, 8, 9, 10],
        probability_choices=[0.2, 0.35, 0.5, 0.65],
    )

    # Load unique graphs
    import csv
    with manifest_path.open("r", encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    graph_paths = []
    for row in rows:
        p = row["graph_path"]
        if p not in seen:
            seen.add(p)
            graph_paths.append(Path(p))

    print(f"Loaded {len(graph_paths)} unique graphs.\n")

    rng = np.random.default_rng(RANDOM_STATE)

    # Pre-compute distance matrices once
    print("Computing shortest-path distances for all graphs...")
    graphs_dist = []
    for gp in graph_paths:
        g = read_graph(gp, zero_indexed=False, directed=False)
        dist = shortest_path_distances(g["adjacency_list"])
        graphs_dist.append(dist)

    print(f"{'Dim':>5}  {'Mean NN Acc':>12}  {'Std':>8}  {'Min':>8}  {'Max':>8}")
    print("-" * 50)

    results = []
    for dim in DIMENSIONS:
        accs = []
        for dist in graphs_dist:
            coords = fastmap_python(dist, dimension=dim, rng=rng)
            acc = nearest_neighbor_accuracy(dist, coords)
            accs.append(acc)
        mean_acc = float(np.mean(accs))
        std_acc = float(np.std(accs))
        min_acc = float(np.min(accs))
        max_acc = float(np.max(accs))
        results.append((dim, mean_acc, std_acc, min_acc, max_acc))
        print(f"{dim:>5}  {mean_acc:>12.4f}  {std_acc:>8.4f}  {min_acc:>8.4f}  {max_acc:>8.4f}")

    # Save to CSV
    import csv as csv_mod
    out_path = artifacts_dir / "nn_accuracy_by_dimension.csv"
    with out_path.open("w", newline="", encoding="ascii") as f:
        w = csv_mod.writer(f)
        w.writerow(["dimension", "mean_nn_accuracy", "std", "min", "max"])
        w.writerows(results)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    run()
