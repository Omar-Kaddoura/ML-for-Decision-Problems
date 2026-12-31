"""Rows of the two breakdown tables of the merged paper, and FastMap's significant wins and losses.
NN-Graph, d = 8, mean of three embedding seeds; inductive Graph2Vec. Reads papers/results/ext/out."""
import collections
import csv
import math
import statistics as st
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "ext" / "out"
FAM = ["erdos_renyi_s1", "barabasi_albert_s1", "watts_strogatz_s1"]
PROB = {"vertex_cover": "VC", "independent_set": "IS", "dominating_set": "DS", "clique": "Clique"}
CLF = {"logistic_regression": "LR", "random_forest": "RF", "svm_rbf": "SVM", "mlp": "MLP"}
EMB = ["fastmap", "node2vec", "deepwalk", "g2v"]


def load(fam):
    A = collections.defaultdict(dict)
    for f in ("dims", "fair"):
        for r in csv.DictReader(open(OUT / f"{f}_{fam}.csv")):
            A[r["embedding"]][r["problem"], r["classifier"], r["seed"]] = 100 * float(r["accuracy"])
    M = {e: {k: st.mean(A[f"{e}_nn_b{s}"][k] for s in ("|8", "|s43", "|s44")) for k in A[f"{e}_nn_b|8"]} for e in EMB[:3]}
    return {**M, "g2v": A["g2v_ind_infer|8"]}


def per_split(a, ps, cs):
    return [st.mean(a[p, c, str(s)] for p in ps for c in cs) for s in range(42, 52)]


D = {f: load(f) for f in FAM}


def row(ps, cs):
    cells = []
    for f in FAM:
        v = [f"{st.mean(per_split(D[f][e], ps, cs)):.1f}" for e in EMB]
        cells += [rf"\textbf{{{x}}}" if x == max(v, key=float) else x for x in v]
    return " & ".join(cells)


def test(f, b, ps, cs):
    x = [u - v for u, v in zip(per_split(D[f]["fastmap"], ps, cs), per_split(D[f][b], ps, cs))]
    return st.mean(x), 2.262 * math.sqrt(1 / 10 + 165 / 335) * st.stdev(x)


for p, name in PROB.items():
    for c, cn in CLF.items():
        print(f"{name if cn == 'LR' else ''} & {cn} & {row([p], [c])} \\\\")
    print("\\midrule")
print("%")
# per-problem table: accuracy, arrow = significantly above (up) or below (down) FastMap
NAME = {"fastmap": "FastMap", "node2vec": "Node2Vec", "deepwalk": "DeepWalk", "g2v": "Graph2Vec"}
FNAME = [r"Erd\H{o}s--R\'enyi", r"Barab\'asi--Albert", "Watts--Strogatz"]
for f, fn in zip(FAM, FNAME):
    acc = {(e, p): f"{st.mean(per_split(D[f][e], [p], list(CLF))):.1f}" for e in EMB for p in PROB}
    for e in EMB:
        cells = []
        for p in PROB:
            x = acc[e, p]
            c = rf"\textbf{{{x}}}" if x == max((acc[b, p] for b in EMB), key=float) else x
            m, h = (0, 1) if e == "fastmap" else test(f, e, [p], list(CLF))
            cells.append(c + (r"\rlap{$^{\downarrow}$}" if m > h else r"\rlap{$^{\uparrow}$}" if -m > h else ""))
        print(f"{fn if e == 'fastmap' else ''} & {NAME[e]} & {' & '.join(cells)} \\\\")
    print("\\midrule")
print("%")
for f in FAM:
    for b in EMB[1:]:
        t = [test(f, b, [p], [c]) for p in PROB for c in CLF]
        w, l = sum(m > h for m, h in t), sum(-m > h for m, h in t)
        print(f"% {f[:6]} vs {b:9s} cells: {w} sig. wins, {l} sig. losses, {16 - w - l} not sig. | per problem:",
              {PROB[p]: "%+.1f±%.1f%s" % (*(r := test(f, b, [p], list(CLF))), "*" if abs(r[0]) > r[1] else "") for p in PROB})
