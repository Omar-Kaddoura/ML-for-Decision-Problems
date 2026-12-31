"""Tables of parts B and C: report_bc.py B|C  -> papers/followup/<part>_tables.md and <part>_values.csv
Decision: accuracy in %. Ratio: mean absolute error of opt/n times 100. Methods without a result file are left out."""
import csv
import sys

import numpy as np

import sets as S
import show
from part_b_defs import FAM, PAIRS, SIZES, name

REP = S.ROOT / "papers" / "followup"
PR = ["IS", "DS", "Clique"]
EMB = {"nk_only": "floor (n, k, k/n)", "fastmap": "FastMap + NN-Graph", "node2vec": "Node2Vec + NN-Graph", "deepwalk": "DeepWalk + NN-Graph", "graph2vec": "Graph2Vec"}
NETS = {"gin": "GIN", "gps": "transformer"}
READ = {"fastmap": "readout FastMap", "edges": "readout edges only", "node2vec": "readout Node2Vec", "deepwalk": "readout DeepWalk", "fixed": "readout FastMap, fixed",
        "coords": "readout coordinates only", "shuffled": "readout shuffled", "attention": "readout attention"}
CSV = []


def collect(kind, inputs, part):
    """method -> {set: [problem, seed, init, graph]} for the training setting `kind`, e.g. small_er, reg_ba, pairs_er+ba, ref_reg_<set>."""
    out, R = {}, show.RUNS
    ref = kind.startswith("ref")
    cpu_in = "norm" if ref else inputs
    for m, lab in EMB.items():
        if (R / f"Bc_{kind}_{m}_{cpu_in}.npz").exists():
            meta, o = show.load(f"Bc_{kind}_{m}_{cpu_in}")
            pick = meta["cv"].mean(1).argmax(0)  # classifier chosen on the training graphs of each split
            out[lab] = {e: np.stack([x[c, :, s] for s, c in enumerate(pick)], 1)[:, :, None] for e, x in o.items()}
    for a, lab in NETS.items():
        f = f"B_{kind}_{a}" + ("" if ref else f"_{inputs}")
        if (R / f"{f}.npz").exists():
            meta, o = show.load(f)
            for v, w in enumerate(meta["variants"]):
                out[lab + (" + RWSE" if w == "rwse" else "")] = {e: x[v, :, :, :, 0] for e, x in o.items()}
    if part == "C":
        for t in ([""] if ref else ["_" + inputs] + (["_abl", "_att"] if inputs == "norm" else [])):
            if (R / f"C_{kind}{t}.npz").exists():
                meta, o = show.load(f"C_{kind}{t}")
                for v, w in enumerate(meta["variants"]):
                    out[READ[w]] = {e: x[v, :, :, :, 0] for e, x in o.items()}
    return out


def tests(f, seeds):
    return [S.split(s)[1] + 500 * FAM[f] for s in seeds]


def on(x, idx):
    """[problem, seed, init, graph] -> [problem, seed], in %, each split on its own graphs."""
    return 100 * np.stack([x[:, s][:, :, ix].mean((1, 2)) for s, ix in enumerate(idx)], 1)


def cell(v, where, method):
    m, h = show.nb(v.mean(0))
    CSV.append([*where, method, *[f"{a:.2f}" for a in (m, h, *v.mean(1))]])
    return f"{m:.1f} ± {h:.1f}"


def table(title, rows, cols, data):
    out = [f"**{title}**", "", "| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    return "\n".join(out + [f"| {r} | " + " | ".join(data.get((r, c), "") for c in cols) + " |" for r in rows if any((r, c) in data for c in cols)]) + "\n"


def small_tables(part, reg, inputs):
    seeds, kind = S.SEEDS[:5] if reg else S.SEEDS, "reg" if reg else "small"
    unit = "error of opt/n x 100, lower is better" if reg else "accuracy %"
    task, R = "ratio" if reg else "decision", {f: collect(f"{kind}_{f}", inputs, part) for f in FAM}
    rows = [*EMB.values(), *[n + x for n in NETS.values() for x in ("", " + RWSE")], *READ.values()]
    text, fam, loss = [], {}, {}
    ins = {(m, f): on(R[f][m]["small"], tests(f, seeds)) for f in FAM for m in R[f]}
    for (m, f), v in ins.items():
        fam[m, f.upper()] = cell(v, (task, inputs, "in-family", f, f), m)
    text.append(table(f"In-family, {inputs} inputs ({unit})", rows, ["ER", "BA", "WS"], fam))
    d = {}
    for a in FAM:
        for b in FAM:
            for m in R[a]:
                if a != b:
                    v = on(R[a][m]["small"], tests(b, seeds))
                    d[m, f"{a.upper()} to {b.upper()}"] = cell(v, (task, inputs, "family", a, b), m)
                    if (m, b) in ins:
                        cell((v - ins[m, b]) * (1 if reg else -1), (task, inputs, "family loss", a, b), m)
                        loss.setdefault(m, []).append((v - ins[m, b]).mean(0) * (1 if reg else -1))
    for m, v in loss.items():
        if len(v) == 6:
            h = show.nb(np.mean(v, 0))
            d[m, "mean loss"] = f"{h[0]:.1f} ± {h[1]:.1f}"
    text.append(table(f"One family to another, {inputs} inputs ({unit}); loss against training in the test family", rows,
                      [f"{a.upper()} to {b.upper()}" for a in FAM for b in FAM if a != b] + ["mean loss"], d))
    d, loss, five = {}, {}, S.SEEDS[:5]
    for two in PAIRS:
        third = next(f for f in FAM if f not in two)
        for m, o in collect(f"pairs{'_reg' if reg else ''}_{'+'.join(two)}", inputs, part).items():
            v = on(o["small"], tests(third, five))
            col = f"{two[0].upper()}+{two[1].upper()} to {third.upper()}"
            d[m, col] = cell(v, (task, inputs, "two families", "+".join(two), third), m)
            if (m, third) in ins:
                loss.setdefault(m, []).append((v - ins[m, third][:, :5]).mean(0) * (1 if reg else -1))
    for m, v in loss.items():
        if len(v) == 3:
            h = show.nb(np.mean(v, 0))
            d[m, "mean loss"] = f"{h[0]:.1f} ± {h[1]:.1f}"
    if d:
        cols = [f"{a.upper()}+{b.upper()} to {next(f for f in FAM if f not in (a, b)).upper()}" for a, b in PAIRS] + ["mean loss"]
        text.append(table(f"Two families, tested on the third, {inputs} inputs ({unit})", rows, cols, d))
    # larger graphs: all 500 graphs, bootstrap over graphs, spread over training runs; loss against training at that size
    rng, big, los = np.random.default_rng(0), {}, {}
    for f in FAM:
        for n in SIZES[f]:
            e, col = name(f, n), f"{f.upper()} {n}"
            ref = collect(f"ref{'_reg' if reg else ''}_{e}", "norm", part)
            for m, o in R[f].items():
                if e not in o:
                    continue
                x = 100 * o[e]
                g, runs = x.mean((0, 1, 2)), x.mean((0, 3))
                bs = np.percentile(g[rng.integers(500, size=(2000, 500))].mean(1), [2.5, 97.5])
                big[m, col] = f"{g.mean():.1f} [{bs[0]:.1f}, {bs[1]:.1f}] s {runs.std():.1f}"
                CSV.append([task, inputs, "size", f, e, m, f"{g.mean():.2f}", f"{(bs[1] - bs[0]) / 2:.2f}", *[f"{a:.2f}" for a in x.mean((1, 2, 3))]])
                if m in ref:
                    te = [S.split(s)[1] for s in five]
                    r = on(ref[m][e], te)
                    los[m, col] = cell((on(o[e][:, :5], te) - r) * (1 if reg else -1), (task, inputs, "size loss", f, e), m) + f" (ref {r.mean():.1f})"
    cols = [f"{f.upper()} {n}" for f in FAM for n in SIZES[f]]
    text.append(table(f"Trained on 18 to 25 vertices, tested on larger graphs, {inputs} inputs ({unit}) [95% bootstrap over graphs], s = sd over training runs", rows, cols, big))
    text.append(table(f"Loss against training at the large size, {inputs} inputs (points, same test graphs)", rows, cols, los))
    return text


if __name__ == "__main__":
    part = sys.argv[1]
    text = [f"# Part {part}: all tables", "", "Mean over Independent Set, Dominating Set and Clique. Single problems: "
            f"`{part}_values.csv`. ± is the Nadeau-Bengio 95% interval over splits.", ""]
    for reg in (False, True):
        text.append(f"## {'Ratio opt/n' if reg else 'Decision'}\n")
        for i in ("raw", "norm"):
            text += small_tables(part, reg, i)
    (REP / f"{part}_tables.md").write_text("\n".join(text), encoding="utf-8")
    with open(REP / f"{part}_values.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "inputs", "setting", "train", "test", "method", "mean", "halfwidth", *PR])
        w.writerows(CSV)
    print("\n".join(text))
