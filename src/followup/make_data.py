"""Datasets of the follow-up study.
  make_data.py check                 solver against the pipeline's optima on the 1,500 existing graphs
  make_data.py pilot                 solve times, 4 graphs per parameter choice
  make_data.py gen <family>:<n> ...  500 graphs with exact optima -> data/<family>_<n>.npz (resumable)"""
import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import networkx as nx
import numpy as np
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fastmap_graph_ml_pipeline as P
from solve import solve_all

DATA, REP = HERE / "data", ROOT / "papers" / "followup"
PROBLEMS = ["vertex_cover", "independent_set", "dominating_set", "clique"]
FAMILIES = ["erdos_renyi", "barabasi_albert", "watts_strogatz"]
JOBS = int(os.environ.get("N_JOBS", 6))


def to_adj(n, edges, base=1):
    a = np.zeros((n, n), np.int8)
    if len(edges):
        e = np.asarray(edges) - base
        a[e[:, 0], e[:, 1]] = a[e[:, 1], e[:, 0]] = 1
    return a


def old_graphs(fam):
    """The published 18-25 vertex graphs and their branch-and-bound optima."""
    d = ROOT / "papers/results/ext/data" / f"{fam}_s1"
    opt = {}
    for r in csv.DictReader(open(d / "manifest.csv")):
        opt.setdefault(r["graph_path"].replace("\\", "/").split("/")[-1], {})[r["problem"]] = int(r["exact_target_value"])
    gs = [(f.name, P.read_graph(f)["adjacency"]) for f in sorted(d.glob("*.txt"))]
    return [a for _, a in gs], [opt[n] for n, _ in gs]


def draw(fam, n, count, seed):
    """Adjacency matrices from the pipeline's own generator (its solver is replaced, so nothing is solved)."""
    keep, P.exact_target_value = P.exact_target_value, lambda *a, **k: 1
    try:
        with tempfile.TemporaryDirectory() as tmp:
            P.create_generated_dataset(Path(tmp), count, seed, problems=["clique"], size_choices=[n], graph_type=fam)
            return [P.read_graph(f)["adjacency"].astype(np.int8) for f in sorted(Path(tmp).glob("*.txt"), key=lambda f: int(f.stem.split("_")[-1]))]
    finally:
        P.exact_target_value = keep


def par(fn, items):
    return Parallel(n_jobs=JOBS, batch_size=1)(delayed(fn)(*i) for i in items)


def check():
    for fam in FAMILIES:
        A, opt = old_graphs(fam)
        t = time.time()
        got = par(solve_all, [(a,) for a in A])
        bad = [(i, p, got[i][p][0], opt[i][p]) for i in range(len(A)) for p in PROBLEMS if got[i][p][0] != opt[i][p]]
        print(f"{fam}: {len(A)} graphs, {4 * len(A)} optima, disagreements {len(bad)} {bad[:3]} ({time.time() - t:.0f}s)", flush=True)
        assert len(A) == 500 and not bad


def pilot():
    cases = []
    for n in (50, 100, 200, 500):
        for s in range(4):
            if n <= 100:
                cases += [("erdos_renyi", n, f"p={p}", nx.gnp_random_graph(n, p, seed=s)) for p in (0.2, 0.35, 0.5, 0.65)]
            cases += [("barabasi_albert", n, f"m={m}", nx.barabasi_albert_graph(n, m, seed=s)) for m in (2, 3, 4)]
            cases += [("watts_strogatz", n, f"deg={k},p={p}", nx.watts_strogatz_graph(n, k, p, seed=s)) for k in (4, 6) for p in (0.1, 0.3, 0.5)]
    cases.sort(key=lambda c: c[1])
    res = par(solve_all, [(nx.to_numpy_array(c[3], dtype=int), 60.0) for c in cases])
    table = {}
    for (fam, n, par_, _), r in zip(cases, res):
        table.setdefault((fam, n, par_), []).append(r)
    rows = []
    for (fam, n, par_), rs in table.items():
        row = {"family": fam, "n": n, "parameters": par_}
        for p in PROBLEMS[1:]:
            t = [r[p][1] for r in rs]
            row[p] = f"{np.mean(t):.2f} / {max(t):.2f}" + (f" ({sum(r[p][0] is None for r in rs)} unsolved)" if any(r[p][0] is None for r in rs) else "")
        rows.append(row)
        print(*row.values(), sep=" | ", flush=True)
    P.write_csv(REP / "A_pilot.csv", rows)


def gen(fam, n):
    out = DATA / f"{fam}_{n}.npz"
    if out.exists():
        return print(out.name, "exists")
    DATA.mkdir(exist_ok=True)
    part = DATA / f"{fam}_{n}.partial.json"
    A, t0 = draw(fam, n, 500, 1000 + n), time.time()
    done = json.loads(part.read_text()) if part.exists() else []
    while len(done) < len(A):
        r = par(solve_all, [(a, 600.0) for a in A[len(done):len(done) + 60]])
        done += [{p: list(v) for p, v in x.items()} for x in r]
        part.write_text(json.dumps(done))
        print(f"{fam} {n}: {len(done)}/500 {time.time() - t0:.0f}s", flush=True)
    opt = np.array([[-1 if d[p][0] is None else d[p][0] for p in PROBLEMS] for d in done])
    sec = np.array([[d[p][1] for p in PROBLEMS] for d in done])
    np.savez_compressed(out, adj=np.stack(A), opt=opt, seconds=sec)
    part.unlink()
    print(f"{fam} {n}: unsolved {(opt < 0).sum(0).tolist()}, mean s {sec.mean(0).round(2).tolist()}, max s {sec.max(0).round(1).tolist()}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        for a in sys.argv[2:]:
            gen(*(lambda f, n: (f, int(n)))(*a.split(":")))
    else:
        {"check": check, "pilot": pilot}[cmd]()
