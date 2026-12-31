"""Paired comparisons for part B -> papers/followup/B_checks.md
FastMap + NN-Graph minus every other method on the same splits (accuracy and loss), problem by problem, the majority class of every
size, and the two reproduction checks."""
import numpy as np

import report_bc as R
import sets as S
import show
from part_b_defs import FAM, PAIRS, SIZES, name

FM, out = "FastMap + NN-Graph", []


def ci(v):
    m, h = show.nb(v)
    return f"{m:+.1f} ± {h:.1f}" + (" *" if abs(m) > h else "")


def family(inputs, two=False, reg=False):
    """method -> [target, problem, seed] accuracy (or error) and loss, both on the target family's test graphs."""
    seeds, kind = S.SEEDS[:5] if reg else S.SEEDS, "reg" if reg else "small"
    base = {f: R.collect(f"{kind}_{f}", inputs, "B") for f in FAM}
    acc, loss = {}, {}
    if two:
        jobs = [(R.collect(f"pairs{'_reg' if reg else ''}_{'+'.join(p)}", inputs, "B"), next(f for f in FAM if f not in p)) for p in PAIRS]
        seeds = S.SEEDS[:5]
    else:
        jobs = [(base[a], b) for a in FAM for b in FAM if a != b]
    for o, b in jobs:
        ix = R.tests(b, seeds)
        for m in o:
            v = R.on(o[m]["small"], ix)
            acc.setdefault(m, []).append(v)
            loss.setdefault(m, []).append((R.on(base[b][m]["small"], ix)[:, :len(seeds)] - v) * (-1 if reg else 1))
    return {m: np.array(v) for m, v in acc.items()}, {m: np.array(v) for m, v in loss.items()}


for reg, two in ((False, False), (False, True), (True, False), (True, True)):
    unit = "error x 100, negative = FastMap better" if reg else "accuracy, positive = FastMap better"
    out += [f"**{'Ratio' if reg else 'Decision'}, {'two families to the third' if two else 'one family to another'}: FastMap minus the other method** ({unit}; loss: negative = FastMap loses less; * = interval excludes 0)", "",
            "| other method | raw: level | raw: loss | norm: level | norm: loss | norm loss, IS | norm loss, DS | norm loss, Clique |", "|---" * 8 + "|"]
    got = {i: family(i, two, reg) for i in ("raw", "norm")}
    for m in got["raw"][0]:
        if m == FM:
            continue
        c = []
        for i in ("raw", "norm"):
            a, l = got[i]
            c += [ci((a[FM] - a[m]).mean((0, 1))), ci((l[FM] - l[m]).mean((0, 1)))]
        l = got["norm"][1]
        c += [ci((l[FM] - l[m]).mean(0)[p]) for p in range(3)]
        out.append(f"| {m} | " + " | ".join(c) + " |")
    out.append("")

out += ["**Size shift, normalised inputs: majority class and mean over problems.** Decision accuracy minus the majority class (points), all 500 graphs", ""]
cols = [(f, n) for f in FAM for n in SIZES[f]]
head = ["| method | " + " | ".join(f"{f.upper()} {n}" for f, n in cols) + " |", "|---" * (len(cols) + 1) + "|"]
maj = {}
for f, n in cols:
    d = show.truth(name(f, n))
    for p in (1, 2, 3):
        y = (d["Y"][p] > 0.5)[d["M"][p] > 0]
        maj[f, n, p] = 100 * max(y.mean(), 1 - y.mean())
out += head + ["| majority class (%) | " + " | ".join(f"{np.mean([maj[f, n, p] for p in (1, 2, 3)]):.1f}" for f, n in cols) + " |"]
got = {f: R.collect(f"small_{f}", "norm", "B") for f in FAM}
for m in got["er"]:
    out.append(f"| {m} | " + " | ".join(f"{100 * got[f][m][name(f, n)].mean() - np.mean([maj[f, n, p] for p in (1, 2, 3)]):+.1f}" for f, n in cols) + " |")
out += ["", "**The same per problem, only the nets and embeddings, mean over the nine larger sets**", "", "| method | IS | DS | Clique | all | sets (of 9) above the majority class |", "|---|---|---|---|---|---|"]
for m in got["er"]:
    g = np.array([[100 * got[f][m][name(f, n)][p - 1].mean() - maj[f, n, p] for p in (1, 2, 3)] for f, n in cols])
    out.append(f"| {m} | " + " | ".join(f"{x:+.1f}" for x in g.mean(0)) + f" | {g.mean():+.1f} | {(g.mean(1) > 0).sum()} |")
out += ["", "**Ratio opt/n, normalised inputs: mean error x 100 over the larger sets of a family** (per problem over all nine sets)", "", "| method | ER | BA | WS | all | IS | DS | Clique |", "|---" * 8 + "|"]
got = {f: R.collect(f"reg_{f}", "norm", "B") for f in FAM}
for m in got["er"]:
    g = np.array([[100 * got[f][m][name(f, n)][p].mean() for p in range(3)] for f, n in cols])
    a = [g[[i for i, c in enumerate(cols) if c[0] == f]].mean() for f in FAM]
    out.append(f"| {m} | " + " | ".join(f"{x:.1f}" for x in [*a, g.mean(), *g.mean(0)]) + " |")
# exploratory: every ratio prediction limited to [0, 1], the possible range
plain = show.load


def clipped(tag):
    keep = show.outcome
    show.outcome = lambda pred, nm, pr: keep(np.clip(pred, 0, 1) if pred.shape[-1] == 1 else pred, nm, pr)
    try:
        return plain(tag)
    finally:
        show.outcome = keep


show.load = clipped
out += ["", "**Exploratory (added after seeing the results): the same with every prediction limited to the possible range 0 to 1.** Family shift = mean over the six pairs; loss against training in the test family", "",
        "| method | family shift: error | family shift: loss | ER sizes | BA sizes | WS sizes | all sizes |", "|---" * 7 + "|"]
a, l = family("norm", False, True)
got = {f: R.collect(f"reg_{f}", "norm", "B") for f in FAM}
for m in got["er"]:
    g = np.array([100 * got[f][m][name(f, n)].mean() for f, n in cols])
    b = [g[[i for i, c in enumerate(cols) if c[0] == f]].mean() for f in FAM]
    cells = ["{:.1f} ± {:.1f}".format(*show.nb(x[m].mean((0, 1)))) for x in (a, l)]
    out.append(f"| {m} | " + " | ".join(cells + [f"{x:.1f}" for x in [*b, g.mean()]]) + " |")
print("\n".join(out))
(R.REP / "B_checks.md").write_text("# Part B: paired comparisons\n\n" + "\n".join(out) + "\n", encoding="utf-8")
