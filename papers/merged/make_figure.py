"""Accuracy against feature time for the embeddings in the merged paper (ER graphs).
Run from the repo root; reads papers/results/summary.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
s = json.loads((HERE.parent / "results" / "summary.json").read_text())
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "xtick.color": "#444444", "ytick.color": "#444444",
                     "axes.labelcolor": "#222222", "pdf.fonttype": 42})
LABEL = {"fastmap_only": "FastMap, Shape", "fastmap_nn_b": "FastMap, NN-Graph", "node2vec_pure": "Node2Vec, Shape",
         "node2vec_nn_b": "Node2Vec, NN-Graph", "deepwalk_pure": "DeepWalk, Shape",
         "deepwalk_nn_b": "DeepWalk, NN-Graph", "graph2vec_inductive_infer": "Graph2Vec"}
fig, ax = plt.subplots(figsize=(4.6, 2.5))
for e, name in LABEL.items():
    x, y = s["timing"][e]["ms_per_graph"], 100 * s["main"][e]["overall"][0]
    ax.scatter([x], [y], s=30, color="#257de0" if e.startswith("fastmap") else "#f47230", edgecolor="white", linewidth=1.5, zorder=3)
    ax.annotate(name, (x, y), xytext=(5, 2), textcoords="offset points", fontsize=6.5, color="#222222")
ax.set_xscale("log"); ax.set_xlim(0.2, 160); ax.set_ylim(88, 93)
ax.set_xticks([0.3, 1, 3, 10, 30, 100]); ax.set_xticklabels(["0.3", "1", "3", "10", "30", "100"])
ax.set_xlabel("Feature extraction time per graph (ms, log scale)"); ax.set_ylabel("Accuracy (%)")
ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(HERE / "embeddings_vs_time.pdf")
