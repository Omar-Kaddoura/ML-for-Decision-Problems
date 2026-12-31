"""Accuracy against feature time for the embeddings in the merged paper (ER graphs).
Times come from papers/results/summary.json, accuracies from papers/results/ext/out (as in Table 1:
NN-Graph is the mean of three embedding seeds, Shape has the same 43 features for all embeddings)."""
import csv
import json
from statistics import mean
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
s = json.loads((HERE.parent / "results" / "summary.json").read_text())
rows = [r for f in ("dims", "fair") for r in csv.DictReader(open(HERE.parent / "results" / "ext" / "out" / f"{f}_erdos_renyi_s1.csv"))]
acc = lambda *names: mean(100 * float(r["accuracy"]) for r in rows if r["embedding"] in names)
ACC = {"fastmap_only": acc("fastmap_shape43"), "node2vec_pure": acc("node2vec_pure|8"), "deepwalk_pure": acc("deepwalk_pure|8"),
       "graph2vec_inductive_infer": acc("g2v_ind_infer|8")}
ACC.update({e: acc(f"{e}|8", f"{e}|s43", f"{e}|s44") for e in ("fastmap_nn_b", "node2vec_nn_b", "deepwalk_nn_b")})
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "xtick.color": "#444444", "ytick.color": "#444444",
                     "axes.labelcolor": "#222222", "pdf.fonttype": 42})
LABEL = {"fastmap_only": "FastMap, Shape", "fastmap_nn_b": "FastMap, NN-Graph", "node2vec_pure": "Node2Vec, Shape",
         "node2vec_nn_b": "Node2Vec, NN-Graph", "deepwalk_pure": "DeepWalk, Shape",
         "deepwalk_nn_b": "DeepWalk, NN-Graph", "graph2vec_inductive_infer": "Graph2Vec"}
fig, ax = plt.subplots(figsize=(4.6, 2.5))
for e, name in LABEL.items():
    x, y = s["timing"][e]["ms_per_graph"], ACC[e]
    ax.scatter([x], [y], s=30, color="#257de0" if e.startswith("fastmap") else "#f47230", edgecolor="white", linewidth=1.5, zorder=3)
    ax.annotate(name, (x, y), xytext=(5, 2), textcoords="offset points", fontsize=6.5, color="#222222")
ax.set_xscale("log"); ax.set_xlim(0.2, 160); ax.set_ylim(88, 93)
ax.set_xticks([0.3, 1, 3, 10, 30, 100]); ax.set_xticklabels(["0.3", "1", "3", "10", "30", "100"])
ax.set_xlabel("Feature extraction time per graph (ms, log scale)"); ax.set_ylabel("Accuracy (%)")
ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(HERE / "embeddings_vs_time.pdf")
