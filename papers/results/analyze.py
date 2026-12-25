"""Summarise all experiment outputs into summary.json (numbers quoted in the papers)
and the figures under papers/figures/. Run from the repo root with .venv."""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent
FIG = R.parent / "figures"; FIG.mkdir(exist_ok=True)
PROBLEMS = ["vertex_cover", "independent_set", "dominating_set", "clique"]
CLFS = ["logistic_regression", "random_forest", "svm_rbf", "mlp"]
T95 = {9: 2.262, 2: 4.303}


def load(run):
    rows = list(csv.DictReader(open(R / run / "classifier_results.csv")))
    acc = defaultdict(dict)  # acc[emb][(prob, clf, seed)] = accuracy
    for r in rows:
        acc[r["embedding"]][(r["problem"], r["classifier"], int(r["seed"]))] = float(r["accuracy"])
    feats = {}
    fpath = R / run / "fastmap_features.csv"
    if fpath.exists():
        with open(fpath) as f:
            header = next(csv.reader(f))
        # one combined CSV; count per-embedding non-empty columns from first row of each embedding
        seen = {}
        for r in csv.DictReader(open(fpath)):
            e = r["embedding"]
            if e not in seen:
                seen[e] = sum(1 for k, v in r.items() if v not in ("", None) and k not in
                              {"graph_path", "label", "embedding", "problem", "embedding_time_seconds"})
        feats = seen
    return acc, feats


def seeds_of(a):
    return sorted({s for (_, _, s) in a})


def ci(x):
    x = np.asarray(x, float); n = len(x)
    return float(x.mean()), float(T95.get(n - 1, 2.0) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0


def summarize(acc, emb, ref="fastmap_only", clfs=CLFS):
    a = acc[emb]; S = seeds_of(a)
    per_seed = [np.mean([a[(p, c, s)] for p in PROBLEMS for c in clfs]) for s in S]
    out = {"overall": ci(per_seed)}
    out["per_problem"] = {p: float(np.mean([a[(p, c, s)] for c in clfs for s in S])) for p in PROBLEMS}
    out["per_clf"] = {c: float(np.mean([a[(p, c, s)] for p in PROBLEMS for s in S])) for c in clfs}
    out["per_problem_clf"] = {f"{p}|{c}": ci([a[(p, c, s)] for s in S]) for p in PROBLEMS for c in clfs}
    if ref in acc and emb != ref:
        b = acc[ref]
        diffs = [np.mean([a[(p, c, s)] - b[(p, c, s)] for p in PROBLEMS for c in clfs]) for s in S]
        out["diff_vs_" + ref] = ci(diffs)
        cells = [(np.mean([a[(p, c, s)] for s in S]), np.mean([b[(p, c, s)] for s in S])) for p in PROBLEMS for c in clfs]
        out["wins_vs_" + ref] = int(sum(x > y for x, y in cells))
        out["cells"] = len(cells)
    return out


summary = {}
main, main_feats = load("main")
main.update(load("nk_only")[0])


def merge_g2v(acc, run):
    """Add inductive Graph2Vec from its own run. Its graph2vec_pure rerun must match the
    original run exactly, which proves the splits (and dataset) are identical."""
    if not (R / run / "classifier_results.csv").exists():
        return None
    g, _ = load(run)
    a, b = g["graph2vec_pure"], acc["graph2vec_pure"]
    max_dev = max(abs(a[k] - b[k]) for k in b)
    for e in ("graph2vec_inductive", "graph2vec_inductive_infer"):
        if e in g:
            acc[e] = g[e]
    return max_dev


split_check = {"main": merge_g2v(main, "g2v_main")}
summary["main"] = {e: summarize(main, e) for e in main}
summary["main_feature_counts"] = main_feats
# paired comparisons used in the text
for e, ref in [("fastmap_nn_b", "graph_stats"), ("fastmap_nn_b", "fastmap_shuffled_nn_b"),
               ("fastmap_nn_b", "node2vec_nn_b"), ("fastmap_nn_b", "graph2vec_pure"),
               ("fastmap_only", "node2vec_pure"), ("fastmap_only", "deepwalk_pure"), ("fastmap_only", "graph2vec_pure"),
               ("node2vec_nn_b", "node2vec_pure"), ("deepwalk_nn_b", "deepwalk_pure"),
               ("fastmap_nn_b", "graph2vec_inductive"), ("fastmap_only", "graph2vec_inductive"),
               ("graph2vec_pure", "graph2vec_inductive"), ("node2vec_nn_b", "graph2vec_inductive"),
               ("graph_stats", "graph2vec_inductive"),
               ("graph2vec_inductive_infer", "graph2vec_inductive"), ("fastmap_nn_b", "graph2vec_inductive_infer"),
               ("fastmap_only", "graph2vec_inductive_infer"), ("graph2vec_pure", "graph2vec_inductive_infer"),
               ("node2vec_nn_b", "graph2vec_inductive_infer"), ("graph_stats", "graph2vec_inductive_infer")]:
    if e not in main or ref not in main:
        continue
    summary.setdefault("pairs", {})[f"{e}-{ref}"] = {k: v for k, v in summarize(main, e, ref).items() if k.startswith(("diff", "wins", "cells"))}

for d in [2, 4, 16]:
    if (R / f"dim_{d}" / "classifier_results.csv").exists():
        a, _ = load(f"dim_{d}")
        summary[f"dim_{d}"] = {e: summarize(a, e) for e in a}
summary["dim_8"] = {e: summary["main"][e] for e in ["fastmap_only", "fastmap_nn_b"]}

for gt in ["barabasi_albert", "watts_strogatz"]:
    if (R / f"family_{gt}" / "classifier_results.csv").exists():
        a, _ = load(f"family_{gt}")
        split_check[gt] = merge_g2v(a, f"g2v_family_{gt}")
        summary[f"family_{gt}"] = {e: summarize(a, e) for e in a}
        for e, ref in [("fastmap_nn_b", "graph2vec_inductive"), ("fastmap_only", "graph2vec_inductive"),
                       ("graph2vec_pure", "graph2vec_inductive"), ("node2vec_pure", "graph2vec_inductive"),
                       ("fastmap_nn_b", "graph2vec_pure"), ("fastmap_nn_b", "node2vec_pure"),
                       ("fastmap_only", "node2vec_pure"),
                       ("graph2vec_inductive_infer", "graph2vec_inductive"), ("fastmap_nn_b", "graph2vec_inductive_infer"),
                       ("fastmap_only", "graph2vec_inductive_infer"), ("graph2vec_pure", "graph2vec_inductive_infer"),
                       ("node2vec_pure", "graph2vec_inductive_infer")]:
            if e in a and ref in a:
                summary.setdefault(f"family_{gt}_pairs", {})[f"{e}-{ref}"] = {
                    k: v for k, v in summarize(a, e, ref).items() if k.startswith(("diff", "wins", "cells"))}
summary["g2v_split_check_max_abs_dev"] = split_check

# GRU: one model, compare against fastmap_only per classifier on identical splits
gdir = R / "gru"
if (gdir / "baseline.json").exists():
    base = json.loads((gdir / "baseline.json").read_text())
    g = {}
    for f in gdir.glob("gru_results_*.json"):
        g.update(json.loads(f.read_text()))
    variants = sorted({k.split("|")[0] for k in g})
    S = sorted({int(k.split("|")[1]) for k in g})
    gs = {}
    for v in variants:
        per_seed = [np.mean([g[f"{v}|{s}|{p}"] for p in PROBLEMS]) for s in S]
        gs[v] = {"overall": ci(per_seed), "per_problem": {p: float(np.mean([g[f"{v}|{s}|{p}"] for s in S])) for p in PROBLEMS}}
    for c in ["random_forest", "svm_rbf", "logistic_regression"]:
        per_seed = [np.mean([base[f"{c}|{s}|{p}"] for p in PROBLEMS]) for s in S]
        gs["fastmap_only_" + c] = {"overall": ci(per_seed), "per_problem": {p: float(np.mean([base[f"{c}|{s}|{p}"] for s in S])) for p in PROBLEMS}}
    if "walk_coords" in variants and "shuffled_coords" in variants:
        d = [np.mean([g[f"walk_coords|{s}|{p}"] - g[f"shuffled_coords|{s}|{p}"] for p in PROBLEMS]) for s in S]
        gs["order_effect"] = ci(d)
    summary["gru"] = gs

tj = R / "timing.json"
if tj.exists():
    summary["timing"] = json.loads(tj.read_text())

(R / "summary.json").write_text(json.dumps(summary, indent=1))
print("wrote", R / "summary.json")

# ---------------- figures (static, print) ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "xtick.color": "#444444", "ytick.color": "#444444",
                     "axes.labelcolor": "#222222", "pdf.fonttype": 42})
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
LABEL = {
    "fastmap_only": "Shape statistics", "fastmap_nn": "Anchor profile", "fastmap_nn_a": "Agreement",
    "fastmap_nn_b": "NN graph", "fastmap_shuffled_nn_b": "NN graph, shuffled coords",
    "fastmap_arrows_only": "NN graph, arrows only", "fastmap_nn_walk": "NN walk (raw)",
    "fastmap_nn_walk_local": "NN walk + local", "graph_stats": "Graph statistics",
    "node2vec_pure": "Node2Vec", "node2vec_nn_b": "Node2Vec + NN graph",
    "deepwalk_pure": "DeepWalk", "deepwalk_nn_b": "DeepWalk + NN graph", "graph2vec_pure": "Graph2Vec (transductive)",
    "graph2vec_inductive": "Graph2Vec (inductive, fitted train vectors)",
    "graph2vec_inductive_infer": "Graph2Vec",
}

# Fig A1: FastMap readouts, overall accuracy with 95% CI
readouts = ["fastmap_arrows_only", "fastmap_nn_walk", "fastmap_nn", "fastmap_nn_walk_local", "fastmap_only",
            "fastmap_nn_a", "fastmap_shuffled_nn_b", "fastmap_nn_b"]
readouts = [r for r in readouts if r in summary["main"]]
readouts.sort(key=lambda r: summary["main"][r]["overall"][0])
fig, ax = plt.subplots(figsize=(4.6, 2.7))
ys = np.arange(len(readouts))
m = [100 * summary["main"][r]["overall"][0] for r in readouts]
e = [100 * summary["main"][r]["overall"][1] for r in readouts]
ax.errorbar(m, ys, xerr=e, fmt="o", color=BLUE, ms=4, elinewidth=1.2, capsize=0)
gsx = 100 * summary["main"]["graph_stats"]["overall"][0]
ax.axvline(gsx, color=GRAY, lw=1, ls="--")
ax.text(gsx - 0.3, -0.7, "graph statistics (no embedding)", color="#444444", fontsize=6.5, ha="right", va="bottom")
nkx = 100 * summary["main"]["nk_only"]["overall"][0]
ax.axvline(nkx, color=GRAY, lw=1, ls=":")
ax.text(nkx + 0.3, len(readouts) - 0.6, "n and k only", color="#444444", fontsize=6.5, ha="left", va="top")
ax.set_xlim(70, 95)
ax.set_ylim(-0.8, len(readouts) - 0.4)
ax.set_yticks(ys); ax.set_yticklabels([LABEL[r] for r in readouts])
for y, v in zip(ys, m):
    ax.text(v, y + 0.28, f"{v:.1f}", ha="center", fontsize=6.5, color="#222222")
ax.set_xlabel("Accuracy (%), 95% CI over 10 seeds")
ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIG / "readouts.pdf"); plt.close(fig)

# Fig A2: dimension sweep
dims = [d for d in [2, 4, 8, 16] if f"dim_{d}" in summary]
fig, ax = plt.subplots(figsize=(3.3, 2.2))
for emb, col in [("fastmap_only", BLUE), ("fastmap_nn_b", ORANGE)]:
    mm = [100 * summary[f"dim_{d}"][emb]["overall"][0] for d in dims]
    ee = [100 * summary[f"dim_{d}"][emb]["overall"][1] for d in dims]
    ax.errorbar(dims, mm, yerr=ee, color=col, lw=2, marker="o", ms=4, capsize=0)
    ax.text(dims[-1] * 1.08, mm[-1], LABEL[emb], color="#222222", fontsize=7, va="center")
ax.set_xscale("log", base=2); ax.set_xticks(dims); ax.set_xticklabels([str(d) for d in dims])
ax.set_xlim(dims[0] * 0.8, dims[-1] * 2.6)
ax.set_xlabel("FastMap dimension d"); ax.set_ylabel("Accuracy (%)")
ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIG / "dimension.pdf"); plt.close(fig)

# Fig B1: accuracy vs end-to-end feature time
if "timing" in summary:
    pts = ["fastmap_only", "fastmap_nn_b", "node2vec_pure", "node2vec_nn_b", "deepwalk_pure", "deepwalk_nn_b",
           "graph2vec_inductive_infer", "graph_stats"]
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for p in pts:
        t = summary["timing"][p]["ms_per_graph"]; a = 100 * summary["main"][p]["overall"][0]
        col = BLUE if p.startswith("fastmap") else (GRAY if p == "graph_stats" else ORANGE)
        ax.scatter([t], [a], s=30, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        name = {"fastmap_only": "FastMap (shape statistics)", "fastmap_nn_b": "FastMap + NN graph"}.get(p, LABEL[p])
        off = {"graph2vec_inductive_infer": (5, -3), "graph_stats": (5, -3)}.get(p, (5, 2))
        ax.annotate(name, (t, a), xytext=off, textcoords="offset points", fontsize=6.5, color="#222222")
    ax.set_xscale("log"); ax.set_xlim(0.2, 120)
    ax.set_xticks([0.3, 1, 3, 10, 30]); ax.set_xticklabels(["0.3", "1", "3", "10", "30"])
    ax.set_xlabel("Feature extraction time per graph (ms, log scale)"); ax.set_ylabel("Accuracy (%)")
    ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG / "accuracy_vs_time.pdf"); plt.close(fig)
print("figures in", FIG)
