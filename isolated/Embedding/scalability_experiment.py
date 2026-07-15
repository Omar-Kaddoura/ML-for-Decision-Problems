"""
Scalability experiment: measures embedding time vs. graph size for all four methods.
Generates Erdos-Renyi graphs at sizes 10..50, times each embedding REPS times,
saves results to ml_artifacts_final/scalability_results.csv, and saves a plot to
ml_artifacts_final/visuals/02_time_breakdown/scalability_embedding_time.png
"""

import csv
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from fastmap_graph_ml_pipeline import (
    build_graph2vec_feature_rows,
    run_deepwalk_embedding,
    run_node2vec_embedding,
    run_python_fastmap,
)

try:
    import networkx as nx
except ImportError as exc:
    raise SystemExit("networkx is required.") from exc

GRAPH_SIZES = [10, 15, 20, 25, 30, 40, 50]
EDGE_PROB   = 0.40
REPS        = 5
DIMENSION   = 8
RANDOM_STATE = 42

EMBEDDINGS = ["fastmap_python", "graph2vec", "node2vec", "deepwalk"]

COLORS = {
    "fastmap_python": "#2196F3",
    "graph2vec":      "#4CAF50",
    "node2vec":       "#FF5722",
    "deepwalk":       "#9C27B0",
}
LABELS = {
    "fastmap_python": "FastMap (ours)",
    "graph2vec":      "Graph2Vec",
    "node2vec":       "Node2Vec",
    "deepwalk":       "DeepWalk",
}


def make_graph_dict(num_nodes: int, edges: list, graph_id: str) -> dict:
    adjacency = np.zeros((num_nodes, num_nodes), dtype=int)
    adjacency_list = [[] for _ in range(num_nodes)]
    for a, b in edges:
        adjacency[a, b] = 1
        adjacency[b, a] = 1
        adjacency_list[a].append(b)
        adjacency_list[b].append(a)
    num_edges = len(edges)
    density = (2 * num_edges / (num_nodes * (num_nodes - 1))) if num_nodes > 1 else 0.0
    return {
        "graph_path": graph_id,
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "density": density,
        "adjacency": adjacency,
        "adjacency_list": adjacency_list,
        "edge_list": list(edges),
        "k": 1,
    }


def time_embeddings(embedding: str, graphs: list) -> list:
    if embedding == "fastmap_python":
        return [run_python_fastmap(g, DIMENSION, RANDOM_STATE)[3] for g in graphs]
    if embedding == "deepwalk":
        return [run_deepwalk_embedding(g, DIMENSION, RANDOM_STATE)[3] for g in graphs]
    if embedding == "node2vec":
        return [run_node2vec_embedding(g, DIMENSION, RANDOM_STATE)[3] for g in graphs]
    if embedding == "graph2vec":
        _, total = build_graph2vec_feature_rows(graphs, RANDOM_STATE, DIMENSION)
        per_graph = total / len(graphs)
        return [per_graph] * len(graphs)
    raise ValueError(f"Unknown embedding: {embedding}")


def run_experiment() -> list:
    master_rng = np.random.default_rng(RANDOM_STATE)
    results = []

    for size in GRAPH_SIZES:
        print(f"n={size}: generating {REPS} graphs...")
        graphs = []
        for rep in range(REPS):
            seed = int(master_rng.integers(100_000))
            nx_graph = nx.erdos_renyi_graph(size, EDGE_PROB, seed=seed)
            graph = make_graph_dict(size, list(nx_graph.edges()), f"g_n{size}_r{rep}")
            graphs.append(graph)

        for embedding in EMBEDDINGS:
            print(f"  {embedding}...", end=" ", flush=True)
            times = time_embeddings(embedding, graphs)
            avg = float(np.mean(times))
            std = float(np.std(times))
            print(f"avg={avg:.4f}s")
            results.append({
                "graph_size":     size,
                "embedding":      embedding,
                "avg_embed_time": avg,
                "std_embed_time": std,
            })

    return results


def save_csv(results: list, output_dir: Path) -> Path:
    path = output_dir / "scalability_results.csv"
    with path.open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=["graph_size", "embedding", "avg_embed_time", "std_embed_time"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved CSV: {path}")
    return path


def save_plot(results: list, output_dir: Path) -> None:
    by_emb: dict = {e: {"sizes": [], "times": [], "stds": []} for e in EMBEDDINGS}
    for row in results:
        e = row["embedding"]
        by_emb[e]["sizes"].append(row["graph_size"])
        by_emb[e]["times"].append(row["avg_embed_time"])
        by_emb[e]["stds"].append(row["std_embed_time"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Embedding Time Scalability vs. Graph Size", fontsize=13, fontweight="bold")

    for emb in EMBEDDINGS:
        d = by_emb[emb]
        sizes = d["sizes"]
        times = d["times"]
        stds  = d["stds"]
        color = COLORS[emb]
        label = LABELS[emb]

        ax1.plot(sizes, times, "o-", color=color, label=label, linewidth=2, markersize=6)
        ax1.fill_between(
            sizes,
            [max(0, t - s) for t, s in zip(times, stds)],
            [t + s for t, s in zip(times, stds)],
            alpha=0.15, color=color,
        )

        ax2.semilogy(sizes, [max(1e-6, t) for t in times], "o-",
                     color=color, label=label, linewidth=2, markersize=6)

    for ax, title, ylabel in [
        (ax1, "Linear Scale", "Embedding Time (seconds)"),
        (ax2, "Log Scale",    "Embedding Time (seconds, log)"),
    ]:
        ax.set_title(title)
        ax.set_xlabel("Number of Nodes")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, which="both")
        ax.set_xticks(GRAPH_SIZES)

    plt.tight_layout()
    plot_path = output_dir / "visuals" / "02_time_breakdown" / "scalability_embedding_time.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {plot_path}")


if __name__ == "__main__":
    output_dir = ROOT / "ml_artifacts_final"
    output_dir.mkdir(exist_ok=True)

    results = run_experiment()
    save_csv(results, output_dir)
    save_plot(results, output_dir)
    print("\nDone.")
