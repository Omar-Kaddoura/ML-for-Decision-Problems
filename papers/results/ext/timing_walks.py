"""Splits the walk-based embedding time into walk generation (Python) and skip-gram training (gensim, compiled).
Skip-gram training alone is a lower bound that no faster walk sampler can beat. Run alone on the CPU."""
import json
import time
from lib import *
gs = [P.read_graph(p) for p in sorted((EXT / "data" / "erdos_renyi_s1").glob("*.txt"))]
for g in gs:
    g["k"] = 1
out = {}
for rep in range(3):
    for nm, fn in {"fastmap": lambda g: P.run_python_fastmap(g, 8, 42), "deepwalk": lambda g: P.run_deepwalk_embedding(g, 8, 42),
                   "node2vec": lambda g: P.run_node2vec_embedding(g, 8, 42)}.items():
        t = time.perf_counter()
        inner = sum(fn(g)[3] for g in gs)
        tot = time.perf_counter() - t
        out.setdefault(nm, []).append({"total_ms": 1000 * tot / len(gs), "fit_only_ms": 1000 * inner / len(gs)})
(EXT / "out" / "timing_walks.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
