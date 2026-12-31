"""Tables of part E -> papers/followup/E_tables.md"""
import numpy as np

import report_bc as R
import sets as S
import show
from part_e import CPU, METHODS, RUNS, SEEDS, correct, split

LAB = {"pair_fastmap": "readout FastMap", "pair_node2vec": "readout Node2Vec", "pair_deepwalk": "readout DeepWalk", "pair_shuffled": "readout FastMap, shuffled (control)",
       "pair_edges": "readout edges only (control)", "gin": "GIN", "gin_rwse": "GIN + RWSE", "gps_rwse": "transformer + RWSE", "nng_fastmap": "NN-Graph FastMap",
       "nng_node2vec": "NN-Graph Node2Vec", "nng_deepwalk": "NN-Graph DeepWalk", "nng_shuffled": "NN-Graph FastMap, shuffled (control)", "graph2vec": "Graph2Vec"}
out = ["# Part E: tables", ""]
fmt = lambda x: "{:.1f} ± {:.1f}".format(*show.nb(x))
for w in ("swap", "regular"):
    z = np.load(S.DATA / f"pairs_{w}.npz")
    fam = z["source"] // 500 if w == "swap" else np.zeros(len(z["n"]), int)
    gap, sign = np.abs(z["opt"][:, 0] - z["opt"][:, 1]), np.sign(z["opt"][:, 0] - z["opt"][:, 1])
    fams = ["ER", "BA", "WS"] if w == "swap" else ["regular"]
    out += [f"## Set {w}", "", "**Pairs found**", "", "| family | problem | pairs | sources | gap 1 | gap 2 or more |", "|---|---|---|---|---|---|"]
    for f, F in enumerate(fams):
        for q in range(3):
            i = (fam == f) & (z["problem"] == q)
            out.append(f"| {F} | {R.PR[q]} | {i.sum()} | {len(np.unique(z['source'][i]))} | {(gap[i] == 1).sum()} | {(gap[i] > 1).sum()} |")
    cols = [(q, f) for q in range(3) for f in range(len(fams))]
    head = [f"{R.PR[q]} {fams[f]}" if len(fams) > 1 else R.PR[q] for q, f in cols]
    out += ["", "**Accuracy: which graph has the larger optimum (chance 50%)**", "", "| method | " + " | ".join(head) + " | mean |", "|---" * (len(cols) + 2) + "|"]
    noise = []
    for m in [*METHODS, *CPU]:
        p = RUNS / (f"E_{w}_{m}.npz" if m in METHODS else f"Ec_{w}_{m}.npz")
        if not p.exists():
            continue
        d, qs = np.load(p), None
        qs = d["problems"].tolist()
        acc = np.zeros((len(cols), len(SEEDS)))
        ratio = []
        for c, (q, f) in enumerate(cols):
            a = qs.index(q)
            for b, s in enumerate(SEEDS):
                te = split(z, w, q, s)[1]
                te = te[fam[te] == f]
                if m in METHODS:
                    x = d["pred"][a, b]  # [init, draw, pair, 2]
                    acc[c, b] = 100 * correct(x[:, 0], sign)[:, te].mean()
                    if m in ("pair_fastmap", "pair_node2vec", "pair_deepwalk", "pair_shuffled"):
                        ratio.append(np.median(np.abs(x[:, 0, te] - x[:, 1, te])) / np.median(np.abs(x[:, 0, te, 0] - x[:, 0, te, 1])))
                else:
                    acc[c, b] = 100 * d["correct"][a, b, d["cv"][a, b].argmax(), te].mean()
        out.append(f"| {LAB[m]} | " + " | ".join(fmt(x) for x in acc) + f" | {fmt(acc.mean(0))} |")
        if ratio:
            noise.append(f"| {LAB[m]} | {np.mean(ratio):.2f} |")
    e = np.load(S.DATA / f"pairs_{w}_emb.npz")
    for m in ("fastmap", "node2vec", "deepwalk"):
        x = e["nng_" + m]
        x = (x - x[:, 0].mean(0)) / np.maximum(x[:, 0].std(0), 1e-9)
        copy, real = np.linalg.norm(x[:, 0] - x[:, 1], axis=1), np.linalg.norm(x[::2, 0] - x[1::2, 0], axis=1)
        noise.append(f"| NN-Graph features, {m} | {np.median(copy) / np.median(real):.2f} |")
    out += ["", "**A graph against a renumbered copy of itself**: median difference between the two, divided by the median difference inside real pairs. "
            "0 = no noise, 1 = the difference in a real pair is no larger than noise.", "", "| method | ratio |", "|---|---|", *noise, ""]
(R.REP / "E_tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
