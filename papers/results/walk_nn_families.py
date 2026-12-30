"""Summarise run_walk_nn_families.sh into walk_nn_families.json and check the rerun
against the published numbers in summary.json. Run from the repo root.
Paired differences use the Nadeau-Bengio corrected 95% interval."""
import csv, json
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent
PROBLEMS = ["vertex_cover", "independent_set", "dominating_set", "clique"]
CLFS = ["logistic_regression", "random_forest", "svm_rbf", "mlp"]
T, N, RATIO = 2.262, 10, 165 / 335  # t(9), splits, test/train graphs
PLAIN, CORR = T * np.sqrt(1 / N), T * np.sqrt(1 / N + RATIO)
PAIRS = [("fastmap_nn_b", "node2vec_nn_b"), ("fastmap_nn_b", "deepwalk_nn_b"), ("node2vec_nn_b", "node2vec_pure"),
         ("deepwalk_nn_b", "deepwalk_pure"), ("fastmap_nn_b", "fastmap_only"),
         ("fastmap_nn_b", "graph2vec_inductive_infer"), ("node2vec_nn_b", "graph2vec_inductive_infer"),
         ("deepwalk_nn_b", "graph2vec_inductive_infer"), ("fastmap_only", "node2vec_pure"),
         ("fastmap_only", "deepwalk_pure"), ("graph_stats", "fastmap_nn_b"),
         ("graph_stats", "node2vec_nn_b"), ("graph_stats", "deepwalk_nn_b")]

old = json.loads((R / "summary.json").read_text())
out = {}
for gt in ["barabasi_albert", "watts_strogatz"]:
    acc = {}
    for c in CLFS:
        for r in csv.DictReader(open(R / f"walknn_{gt}" / c / "classifier_results.csv")):
            acc.setdefault(r["embedding"], {})[r["problem"], r["classifier"], int(r["seed"])] = float(r["accuracy"])
    seeds = sorted({k[2] for a in acc.values() for k in a})
    # array[problem, classifier, split]; a KeyError here means that a run is incomplete
    A = {e: 100 * np.array([[[a[p, c, s] for s in seeds] for c in CLFS] for p in PROBLEMS]) for e, a in acc.items()}
    assert len(seeds) == N
    print(f"\n== {gt} ==")
    o = {"overall": {}, "pairs": {}}
    for e, x in A.items():
        m = x.mean((0, 1))
        o["overall"][e] = {"mean": m.mean(), "ci95": PLAIN * m.std(ddof=1),
                           "per_problem": dict(zip(PROBLEMS, x.mean((1, 2)).tolist()))}
        ref = old[f"family_{gt}"].get(e)
        note = ""
        if ref:
            cells = np.array([[100 * ref["per_problem_clf"][f"{p}|{c}"][0] for c in CLFS] for p in PROBLEMS])
            d = x.mean(2) - cells
            o["overall"][e]["published"] = 100 * ref["overall"][0]
            o["overall"][e]["max_cell_deviation"] = float(np.abs(d).max())
            note = f"published {100 * ref['overall'][0]:.3f}, max cell deviation {np.abs(d).max():.2f}"
        print(f"{e:<28}{m.mean():.3f} +- {PLAIN * m.std(ddof=1):.2f}  {note}")
    for a, b in PAIRS:
        d = (A[a] - A[b]).mean((0, 1))
        wins = int((A[a].mean(2) > A[b].mean(2)).sum())
        o["pairs"][f"{a}-{b}"] = {"diff": d.mean(), "ci95_corrected": CORR * d.std(ddof=1), "wins": wins}
        print(f"{a} - {b}: {d.mean():+.2f} +- {CORR * d.std(ddof=1):.2f}  wins {wins}/16")
    out[gt] = o
(R / "walk_nn_families.json").write_text(json.dumps(out, indent=1))
