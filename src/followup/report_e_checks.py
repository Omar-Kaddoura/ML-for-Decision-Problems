"""Paired comparisons for part E -> papers/followup/E_checks.md. Same test pairs, five splits."""
import numpy as np

import report_bc as R
import sets as S
import show
from part_e import METHODS, RUNS, SEEDS, correct, split

PAIRS = [("pair_fastmap", "pair_shuffled"), ("pair_fastmap", "pair_node2vec"), ("pair_fastmap", "pair_deepwalk"), ("pair_fastmap", "gin"), ("pair_fastmap", "gin_rwse"),
         ("pair_fastmap", "nng"), ("gps_rwse", "gin_rwse")]
out = ["# Part E: paired comparisons", "", "First method minus second, same test pairs (points). * = 95% interval excludes 0.", ""]
for w in ("swap", "regular"):
    z = np.load(S.DATA / f"pairs_{w}.npz")
    fam = z["source"] // 500 if w == "swap" else np.zeros(len(z["n"]), int)
    sign = np.sign(z["opt"][:, 0] - z["opt"][:, 1])
    te = {(q, s): split(z, w, q, s)[1] for q in range(3) for s in SEEDS}

    def acc(m):
        d = np.load(RUNS / (f"Ec_{w}_nng_fastmap.npz" if m == "nng" else f"E_{w}_{m}.npz"))
        o = np.zeros((3, len(SEEDS)))
        for q in range(3):
            for b, s in enumerate(SEEDS):
                ok = d["correct"][q, b, d["cv"][q, b].argmax()] if m == "nng" else correct(d["pred"][q, b, :, 0], sign).mean(0)
                o[q, b] = np.mean([100 * ok[te[q, s]][fam[te[q, s]] == f].mean() for f in np.unique(fam)])
        return o
    a = {m: acc(m) for m in {x for p in PAIRS for x in p}}
    out += [f"**Set {w}**", "", "| comparison | IS | DS | Clique | mean |", "|---|---|---|---|---|"]
    for x, y in PAIRS:
        d = a[x] - a[y]
        c = [show.nb(v) for v in [*d, d.mean(0)]]
        out.append(f"| {x} minus {y} | " + " | ".join(f"{m:+.1f} ± {h:.1f}" + (" *" if abs(m) > h else "") for m, h in c) + " |")
    out.append("")
(R.REP / "E_checks.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
