"""Paired comparisons for parts C and D -> papers/followup/C_shift_checks.md and D_checks.md
C: readout FastMap minus every other method when the family or the size changes. D: pretrained frozen encoder minus the alternatives."""
import contextlib
import io

import numpy as np

import report_bc as R
import sets as S
import show
from part_b_defs import FAM, PAIRS, SIZES, name

BASE = "readout FastMap"


def ci(v):
    m, h = show.nb(v)
    return f"{m:+.1f} ± {h:.1f}" + (" *" if abs(m) > h else "")


def family(inputs, two, reg):
    """method -> [job, problem, seed] accuracy (or error), and the loss against training in the target family."""
    seeds, kind = S.SEEDS[:5] if reg or two else S.SEEDS, "reg" if reg else "small"
    base = {f: R.collect(f"{kind}_{f}", inputs, "C") for f in FAM}
    if two:
        jobs = [(R.collect(f"pairs{'_reg' if reg else ''}_{'+'.join(p)}", inputs, "C"), next(f for f in FAM if f not in p)) for p in PAIRS]
    else:
        jobs = [(base[a], b) for a in FAM for b in FAM if a != b]
    acc, loss = {}, {}
    for o, b in jobs:
        ix = R.tests(b, seeds)
        for m in o:
            v = R.on(o[m]["small"], ix)
            acc.setdefault(m, []).append(v)
            loss.setdefault(m, []).append((R.on(base[b][m]["small"], ix)[:, :len(seeds)] - v) * (-1 if reg else 1))
    return {m: np.array(v) for m, v in acc.items()}, {m: np.array(v) for m, v in loss.items()}


out = ["# Part C: paired comparisons under a shift", "", "* = the interval excludes 0.", ""]
for reg, two, inputs in ((False, False, "norm"), (False, False, "raw"), (False, True, "norm"), (True, False, "norm"), (True, False, "raw"), (True, True, "norm")):
    a, l = family(inputs, two, reg)
    out += [f"**{'Ratio opt/n' if reg else 'Decision'}, {'two families to the third' if two else 'one family to another'}, {inputs} inputs: readout FastMap minus the other method** "
            + ("(error x 100, negative = FastMap better" if reg else "(accuracy, positive = FastMap better") + "; loss: negative = FastMap loses less)", "",
            "| other method | level | loss | level, IS | level, DS | level, Clique |", "|---" * 6 + "|"]
    for m in a:
        if m != BASE and len(a[m]) == len(a[BASE]):
            d = a[BASE] - a[m]
            out.append(f"| {m} | {ci(d.mean((0, 1)))} | {ci((l[BASE] - l[m]).mean((0, 1)))} | " + " | ".join(ci(d.mean(0)[p]) for p in range(3)) + " |")
    out.append("")
cols = [(f, n) for f in FAM for n in SIZES[f]]
for reg in (False, True):
    out += [f"**Size shift, normalised inputs: {'mean error of opt/n x 100' if reg else 'accuracy'}, mean over the larger sets of a family**", "", "| method | ER | BA | WS | all nine sets |", "|---" * 5 + "|"]
    got = {f: R.collect(f"{'reg' if reg else 'small'}_{f}", "norm", "C") for f in FAM}
    for m in got["er"]:
        g = np.array([100 * got[f][m][name(f, n)].mean() for f, n in cols])
        out.append(f"| {m} | " + " | ".join(f"{g[[i for i, c in enumerate(cols) if c[0] == f]].mean():.1f}" for f in FAM) + f" | {g.mean():.1f} |")
    out.append("")
(R.REP / "C_shift_checks.md").write_text("\n".join(out), encoding="utf-8")

with contextlib.redirect_stdout(io.StringIO()):
    import report_d as D
ou = ["# Part D: paired comparisons", "", "Unseen problem, accuracy in points, mean of the three families, paired by split. * = the interval excludes 0.", ""]
for a in D.NAMES.values():
    pre = a + ", pretrained frozen"
    for other in (a + ", random frozen", a + ", from scratch", "FastMap + NN-Graph"):
        ou += [f"**{pre} minus {other}**", "", "| held-out problem | " + " | ".join(f"{b} graphs" for b in D.BUDGETS) + " |", "|---" * 5 + "|"]
        d = np.mean([D.val[f, pre] - D.val[f, other] for f in FAM], 0)  # [held, budget, seed]
        ou += [f"| {D.PNAME[h]} | " + " | ".join(ci(d[q, b]) for b in range(4)) + " |" for q, h in enumerate(D.HELD)]
        ou += ["| mean | " + " | ".join(ci(d[:, b].mean(0)) for b in range(4)) + " |", ""]
(R.REP / "D_checks.md").write_text("\n".join(ou), encoding="utf-8")
print("\n".join(out + ou))
