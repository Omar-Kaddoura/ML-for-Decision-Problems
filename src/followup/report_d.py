"""Tables of part D -> papers/followup/D_tables.md"""
import json

import numpy as np

import report_bc as R
import sets as S
import show
from part_b_defs import FAM
from part_d import BUDGETS, HELD

RUNS, NAMES = show.RUNS, {"gin": "GIN", "pair": "readout FastMap"}
PNAME = ["VC", "IS", "DS", "Clique", "max cut"]
out = ["# Part D: tables", "", "Test accuracy in %, ± Nadeau-Bengio 95% interval over splits.", ""]
fmt = lambda x: "{:.1f} ± {:.1f}".format(*show.nb(x))

out += ["**1. One shared encoder against separate models (raw inputs, 335 training graphs, 10 splits)**", "",
        "| model | family | problem | separate | shared | shared minus separate |", "|---|---|---|---|---|---|"]
for a in NAMES:
    alld = []
    for f in FAM:
        sep, sh = RUNS / (f"B_small_{f}_gin_raw.npz" if a == "gin" else f"C_small_{f}_raw.npz"), RUNS / f"D_shared_{f}_{a}.npz"
        if not (sep.exists() and sh.exists()):
            continue
        te = R.tests(f, S.SEEDS)
        x, y = (R.on(show.load(p.stem)[1]["small"][0, :, :, :, 0], te) for p in (sep, sh))
        alld.append((y - x).mean(0))
        for q, p in enumerate(R.PR):
            out.append(f"| {NAMES[a]} | {f.upper()} | {p} | {fmt(x[q])} | {fmt(y[q])} | {show.nb(y[q] - x[q])[0]:+.1f} ± {show.nb(y[q] - x[q])[1]:.1f} |")
        d = (y - x).mean(0)
        out.append(f"| {NAMES[a]} | {f.upper()} | mean | {fmt(x.mean(0))} | {fmt(y.mean(0))} | {show.nb(d)[0]:+.1f} ± {show.nb(d)[1]:.1f} |")
    if len(alld) == 3:
        h = show.nb(np.mean(alld, 0))
        out.append(f"| {NAMES[a]} | all | mean | | | {h[0]:+.1f} ± {h[1]:.1f} |")


def heads(tag, f):
    """D_pre / D_rand -> [held, budget, seed] test accuracy."""
    p = RUNS / f"D_{tag}.npz"
    if not p.exists():
        return None
    z, te = np.load(p)["pred_small"], R.tests(f, S.SEEDS[:5])
    o = show.outcome(z.reshape(1, 4, -1, 1500, 5), "small", list(HELD))[0].reshape(4, 4, 5, 3, 1500)
    return 100 * np.stack([o[:, :, s][..., te[s]].mean((-1, -2)) for s in range(5)], -1)


def scratch(a, f):
    r = []
    for B in BUDGETS:
        p = RUNS / f"D_scratch_{f}_{a}_{B}.npz"
        if not p.exists():
            return None
        r.append(R.on(show.load(p.stem)[1]["small"][0, :, :, :, 0], R.tests(f, S.SEEDS[:5])))
    return np.stack(r, 1)


def cpu(m, f):
    p = RUNS / f"D_cpu_{f}_{m}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    cv, x, te = z["cv"], z["pred_small"], R.tests(f, S.SEEDS[:5])  # cv [budget x seed, clf, problem]
    r = np.zeros((4, len(BUDGETS), 5))
    for i in range(len(cv)):
        b, s = divmod(i, 5)
        c = cv[i].argmax(0)  # chosen per held-out problem, because only this problem has labels
        for q in range(4):
            r[q, b, s] = 100 * show.outcome(x[i][c[q], q][None, None], "small", [q + 1])[0, 0][te[s]].mean()
    return r


out += ["", "**2. Unseen problem: accuracy by number of labelled graphs (5 splits)**", ""]
val = {}
for f in FAM:
    for a in NAMES:
        val[f, NAMES[a] + ", pretrained frozen"], val[f, NAMES[a] + ", random frozen"] = heads(f"pre_{f}_{a}", f), heads(f"rand_{f}_{a}", f)
        val[f, NAMES[a] + ", from scratch"] = scratch(a, f)
    val[f, "FastMap + NN-Graph"], val[f, "floor (n, k, k/n)"] = cpu("fastmap", f), cpu("nk_only", f)
methods = list(dict.fromkeys(m for _, m in val))
for q, h in enumerate(HELD):
    out += [f"*Held-out problem: {PNAME[h]}* (mean of the three families)", "", "| method | " + " | ".join(f"{b} graphs" for b in BUDGETS) + " |", "|---" * (len(BUDGETS) + 1) + "|"]
    for m in methods:
        v = [val[f, m] for f in FAM]
        if all(x is not None for x in v):
            out.append(f"| {m} | " + " | ".join(fmt(np.mean([x[q, b] for x in v], 0)) for b in range(len(BUDGETS))) + " |")
    out.append("")
out += ["**Per family**", "", "| held out | family | method | " + " | ".join(map(str, BUDGETS)) + " |", "|---" * (len(BUDGETS) + 3) + "|"]
for q, h in enumerate(HELD):
    for f in FAM:
        out += [f"| {PNAME[h]} | {f.upper()} | {m} | " + " | ".join(fmt(val[f, m][q, b]) for b in range(len(BUDGETS))) + " |" for m in methods if val[f, m] is not None]
(R.REP / "D_tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
