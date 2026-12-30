"""Tables for FAIRNESS.md from out/dims_*, fair_*, relabel_* and timing_walks.json (all from one machine).
Usage: analyze_fair.py [dataset ...]   -> prints markdown. Differences are in points, a - b, with the
Nadeau-Bengio corrected 95% interval and the number of the 16 problem-classifier cells that a wins."""
from lib import *
import json

OUT = EXT / "out"
FAM = {"erdos_renyi_s1": "Erdős-Rényi", "barabasi_albert_s1": "Barabási-Albert", "watts_strogatz_s1": "Watts-Strogatz"}
DIMS = [8, 16, 32, 64]
REG = ["ind_infer", "fresh_infer", "trans_infer", "trans_fitted"]


def read(f):
    return list(csv.DictReader(open(OUT / f)))


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def main(name):
    A = {k: v for f in ("dims", "fair", "relabel") for k, v in acc_table(read(f"{f}_{name}.csv")).items()}
    assert all(len(v) == 160 for v in A.values()), {k: len(v) for k, v in A.items() if len(v) != 160}
    acc = lambda e: "{:.1f} ±{:.1f}".format(*[100 * v for v in overall(A[e])])

    def d(a, b):
        r = paired(A[a], A[b])
        lo, hi = 100 * r["diff"], 100 * r["ci_nb"]
        return f"{'**' if abs(lo) > hi else ''}{lo:+.2f} ±{hi:.2f}{'**' if abs(lo) > hi else ''} ({r['wins']}/16)"

    print(f"\n# {FAM[name]}\n\n## 1 accuracy by dimension")
    es = ["fastmap_only", "node2vec_pure", "deepwalk_pure", "fastmap_nn_b", "node2vec_nn_b", "deepwalk_nn_b"] + [f"g2v_{r}" for r in REG]
    H = [f"d={x}" for x in DIMS]
    table(["embedding"] + H, [[e] + [acc(f"{e}|{x}") for x in DIMS] for e in es])
    print("## 1b FastMap minus baseline, same d")
    P1 = [("fastmap_only", "node2vec_pure"), ("fastmap_only", "deepwalk_pure"), ("fastmap_only", "g2v_ind_infer"),
          ("fastmap_nn_b", "node2vec_nn_b"), ("fastmap_nn_b", "deepwalk_nn_b"), ("fastmap_nn_b", "g2v_ind_infer")]
    table(["pair"] + H, [[f"{a} - {b}"] + [d(f"{a}|{x}", f"{b}|{x}") for x in DIMS] for a, b in P1])
    print("## 1c FastMap NN-Graph at d=8 minus baseline at each d")
    table(["baseline"] + H, [[b] + [d("fastmap_nn_b|8", f"{b}|{x}") for x in DIMS] for b in ("node2vec_nn_b", "deepwalk_nn_b", "g2v_ind_infer")])
    print("## 1d each embedding, d minus d=8")
    table(["embedding"] + H[1:], [[e] + [d(f"{e}|{x}", f"{e}|8") for x in DIMS[1:]] for e in es[:7]])
    print("## 1e NN-Graph minus Shape")
    table(["embedding"] + H, [[e] + [d(f"{e}_nn_b|{x}", f"{e}_{'only' if e == 'fastmap' else 'pure'}|{x}") for x in DIMS] for e in ("fastmap", "node2vec", "deepwalk")])
    print("## 2 Graph2Vec regimes")
    P2 = [("corpus size", "fresh_infer", "ind_infer"), ("seeing test graphs", "trans_infer", "fresh_infer"),
          ("fitted vectors", "trans_fitted", "trans_infer"), ("total", "trans_fitted", "ind_infer")]
    table(["effect"] + H, [[t] + [d(f"g2v_{a}|{x}", f"g2v_{b}|{x}") for x in DIMS] for t, a, b in P2])
    print("## 3 Shape without radii, d=8:", acc("fastmap_shape43"))
    table(["pair", "difference"], [[f"{a} - {b}".replace("|8", ""), d(a, b)] for a, b in
          [("fastmap_shape43", "fastmap_only|8"), ("fastmap_shape43", "node2vec_pure|8"), ("fastmap_shape43", "deepwalk_pure|8"),
           ("fastmap_shape43", "g2v_ind_infer|8"), ("fastmap_nn_b|8", "fastmap_shape43"), ("fastmap_only|8", "node2vec_pure|8"), ("fastmap_only|8", "deepwalk_pure|8")]])
    print("## 4 embedding seeds, NN-Graph, d=8")
    S = {42: "|8", 43: "|s43", 44: "|s44"}
    # "mean" averages the accuracy of the three seeds
    for e in ("fastmap", "node2vec", "deepwalk"):
        A[f"{e}_mean"] = {k: float(np.mean([A[f"{e}_nn_b{x}"][k] for x in S.values()])) for k in A[f"{e}_nn_b|8"]}
    table(["seed", "FastMap", "Node2Vec", "DeepWalk", "FastMap - Node2Vec", "FastMap - DeepWalk"],
          [[str(s)] + [acc(f"{e}_nn_b{x}") for e in ("fastmap", "node2vec", "deepwalk")] +
           [d(f"fastmap_nn_b{x}", f"{b}_nn_b{x}") for b in ("node2vec", "deepwalk")] for s, x in S.items()] +
          [["mean"] + [acc(f"{e}_mean") for e in ("fastmap", "node2vec", "deepwalk")] + [d("fastmap_mean", f"{b}_mean") for b in ("node2vec", "deepwalk")]])
    print("## 5 relabelled, d=8")
    table(["embedding", "original", "relabelled", "relabelled - original"], [[e, acc(f"{e}|8"), acc(f"{e}|relabel"), d(f"{e}|relabel", f"{e}|8")] for e in es[:6]])
    table(["pair", "original", "relabelled"], [[f"{a} - {b}", d(f"{a}|8", f"{b}|8"), d(f"{a}|relabel", f"{b}|relabel")] for a, b in P1 if "g2v" not in b])


for n in sys.argv[1:] or FAM:
    main(n)
f = OUT / "timing_walks.json"
if f.exists():
    t = {k: {m: float(np.median([r[m] for r in v])) for m in v[0]} for k, v in json.loads(f.read_text()).items()}
    print("## 6 timing (ms per graph, median of 3)")
    table(["embedding", "total", "fit only", "total / FastMap total", "fit only / FastMap total"],
          [[k, f"{v['total_ms']:.3f}", f"{v['fit_only_ms']:.3f}", f"{v['total_ms'] / t['fastmap']['total_ms']:.1f}", f"{v['fit_only_ms'] / t['fastmap']['total_ms']:.1f}"] for k, v in t.items()])
