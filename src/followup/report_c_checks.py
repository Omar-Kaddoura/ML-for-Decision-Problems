"""Extra checks of part C -> papers/followup/C_checks.md: paired differences, reruns of FastMap, training against test accuracy."""
import numpy as np

import report_bc as R
import sets as S
import show
from part_b_defs import FAM

ten = S.SEEDS
out = ["# Part C: checks", ""]
pm = lambda x: "{:+.1f} ± {:.1f}".format(*show.nb(x))


def paired(kind, inputs, seeds, reg):
    T = {f: R.collect(f"{kind}_{f}", inputs, "C") for f in FAM}
    base = "readout FastMap"
    rows = [m for m in dict.fromkeys(m for t in T.values() for m in t) if m != base]
    out.extend([f"**{'Error of opt/n x 100' if reg else 'Accuracy'}: readout FastMap minus other method, {inputs} inputs, in-family, paired by split** "
                + ("(negative = FastMap better)" if reg else "(positive = FastMap better)"), "", "| other method | ER | BA | WS | mean |", "|---|---|---|---|---|"])
    for m in rows:
        d = [(R.on(T[f][base]["small"], R.tests(f, seeds)) - R.on(T[f][m]["small"], R.tests(f, seeds))).mean(0) for f in FAM if base in T[f] and m in T[f]]
        if len(d) == 3:
            out.append(f"| {m} | " + " | ".join(pm(x) for x in d) + f" | {pm(np.mean(d, 0))} |")
    out.append("")


for kind, seeds, reg in (("small", ten, False), ("reg", ten[:5], True)):
    for i in ("norm", "raw"):
        paired(kind, i, seeds, reg)

out += ["**Rerunning the embedding with another numbering and start vertex (test graphs, in-family)**", "",
        "| family | variant | accuracy, paper's embedding | rerun 1 | rerun 2 | decisions that flip, % |", "|---|---|---|---|---|---|"]
tt = ["**Training against test accuracy, normalised inputs, in-family**", "", "| family | variant | training | test | gap |", "|---|---|---|---|---|"]
for f in FAM:
    te, tr = R.tests(f, ten), [S.split(s)[0] + 500 * FAM[f] for s in ten]
    for t in ("norm", "abl", "att"):
        if not (show.RUNS / f"C_small_{f}_{t}.npz").exists():
            continue
        z = np.load(show.RUNS / f"C_small_{f}_{t}.npz")["pred_small"]
        meta, o = show.load(f"C_small_{f}_{t}")
        M = np.stack([show.truth("small")["M"][p] for p in (1, 2, 3)]) > 0
        for v, w in enumerate(meta["variants"]):
            x = o["small"][v]
            acc = [R.on(x[..., d, :], te).mean() for d in range(3)]
            flip = np.mean([((z[v, p, s, :, 0][:, ix] > 0) != (z[v, p, s, :, d][:, ix] > 0))[:, M[p][ix]].mean() for p in range(3) for s, ix in enumerate(te) for d in (1, 2)])
            if w != "edges":
                out.append(f"| {f.upper()} | {R.READ[w]} | " + " | ".join(f"{a:.1f}" for a in acc) + f" | {100 * flip:.1f} |")
            a, b = R.on(x[..., 0, :], tr).mean(), acc[0]
            tt.append(f"| {f.upper()} | {R.READ[w]} | {a:.1f} | {b:.1f} | {a - b:.1f} |")
(R.REP / "C_checks.md").write_text("\n".join(out + [""] + tt) + "\n", encoding="utf-8")
print("\n".join(out + [""] + tt))
