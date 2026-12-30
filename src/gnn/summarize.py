"""Collect raw outputs into results/summary.json and results/tables.md."""
import json

import numpy as np

import data as D

R, T9 = D.RESULTS, 2.262
SHORT = {"vertex_cover": "VC", "independent_set": "IS", "dominating_set": "DS", "clique": "Clique"}
CLFS = ["logistic_regression", "random_forest", "svm_rbf", "mlp"]


def ci(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(T9 * x.std(ddof=1) / np.sqrt(len(x)))


def paired(a, b):
    """Mean difference, plain 95% CI, and the Nadeau-Bengio CI that accounts for the ten
    test sets overlapping (variance factor 1/10 + n_test/n_train instead of 1/10)."""
    d = np.asarray(a) - np.asarray(b)
    s = d.std(ddof=1)
    return {"diff": float(d.mean()), "ci": float(T9 * s / np.sqrt(10)),
            "ci_corrected": float(T9 * s * np.sqrt(1 / 10 + 165 / 335)), "seeds_won": int((d > 0).sum())}


def main():
    acc = {}  # method -> [4 problems, 10 seeds]
    raw = json.loads((R / "baselines_raw.json").read_text())
    for name in ("nk_only", "fastmap_nn_b", "graph_stats", "graph_stats+fastmap_nn_b"):
        a = {k: np.array([[[raw[f"{name}|{p}|{c}|{s}"][k] for s in D.SEEDS] for p in D.PROBLEMS] for c in CLFS])
             for k in ("test", "cv")}
        acc[f"{name} (mean of 4 clf)"] = a["test"].mean(0)
        pick = a["cv"].mean(1).argmax(0)  # per seed, best CV accuracy over the four problems, as for the GNNs
        acc[f"{name} (CV-selected clf)"] = np.stack([a["test"][pick[i], :, i] for i in range(10)], 1)
    extra = {}
    for f in sorted(R.glob("*_raw.json")):
        if f.name.startswith("baselines"):
            continue
        o = json.loads(f.read_text())
        for v in dict.fromkeys(r["variant"] for r in o["runs"]):
            get = {(r["problem"], r["seed"]): r for r in o["runs"] if r["variant"] == v}
            key = f"{o['arch'].upper()} + {v}" + ("" if o["head"] == "mlp" else " [threshold head]")
            acc[key] = np.array([[get[p, s]["test"] for s in D.SEEDS] for p in D.PROBLEMS])
            if v.startswith("fastmap"):
                extra[key] = float(np.mean([get[p, s]["test_other_fastmap_draws"] for s in D.SEEDS for p in D.PROBLEMS]))
    paper = json.loads((D.SRC.parent / "papers/results/summary.json").read_text())["main"]
    dev = max(abs(np.mean([raw[f"{e}|{p}|{c}|{s}"]["test"] for s in D.SEEDS]) - paper[e]["per_problem_clf"][f"{p}|{c}"][0])
              for e in ("graph_stats", "fastmap_nn_b") for p in D.PROBLEMS for c in CLFS)

    table = {m: {"overall": ci(a.mean(0)), **{p: ci(a[i]) for i, p in enumerate(D.PROBLEMS)}} for m, a in acc.items()}
    o = {m: a.mean(0) for m, a in acc.items()}
    contrasts = {}
    for m in acc:
        if m.startswith(("GIN", "GPS")):
            head = " [threshold head]" if "[" in m else ""
            refs = [f"{m[:3]} + none{head}", f"{m[:3]} + lappe{head}", f"{m[:3]} + rwse{head}", f"{m[:3]} + random{head}"]
            for r in refs + ["graph_stats (CV-selected clf)", "fastmap_nn_b (CV-selected clf)"]:
                if r != m and r in acc:
                    contrasts[f"{m} vs {r}"] = paired(o[m], o[r])
    a, b = "graph_stats+fastmap_nn_b (CV-selected clf)", "graph_stats (CV-selected clf)"
    contrasts[f"{a} vs {b}"] = paired(o[a], o[b])
    timing = json.loads((R / "timing.json").read_text()) if (R / "timing.json").exists() else {}
    out = {"accuracy_mean_ci95": table, "paired_contrasts_overall": contrasts, "fastmap_accuracy_after_redraw": extra,
           "max_abs_dev_from_paper_baselines": dev, "timing": timing}
    (R / "summary.json").write_text(json.dumps(out, indent=1))

    pc = lambda t: f"{100 * t[0]:.1f} ± {100 * t[1]:.1f}"
    L = ["| Method | Overall | " + " | ".join(SHORT.values()) + " |", "|---|---|---|---|---|---|"]
    L += [f"| {m} | {pc(t['overall'])} | " + " | ".join(pc(t[p]) for p in D.PROBLEMS) + " |"
          for m, t in sorted(table.items(), key=lambda kv: -kv[1]["overall"][0])]
    L += ["", "| Contrast (overall accuracy, points) | Diff | 95% CI | corrected CI | seeds won |", "|---|---|---|---|---|"]
    L += [f"| {k} | {100 * c['diff']:+.2f} | ±{100 * c['ci']:.2f} | ±{100 * c['ci_corrected']:.2f} | {c['seeds_won']}/10 |"
          for k, c in contrasts.items()]
    (R / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), f"\nmax deviation from paper baselines: {dev:.5f}\nFastMap accuracy after redraw: {extra}")


if __name__ == "__main__":
    main()
