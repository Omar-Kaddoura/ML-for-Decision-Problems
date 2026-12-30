"""How much of gensim's skip-gram time is training and how much is thread start-up? (about a minute, idle CPU)
Same walks, same gensim kernel, 50 evenly spaced Erdos-Renyi graphs, median of 3. Writes out/timing_check.json.
  fit         Word2Vec(...) as the pipeline calls it (starts worker threads in each of the 20 epochs)
  no_threads  the same 20 epochs through gensim's compiled kernel, called directly"""
import json
import platform
import time
from gensim.models import Word2Vec
from lib import *

gs = [P.read_graph(p) for p in sorted((EXT / "data" / "erdos_renyi_s1").glob("*.txt"))][::10]
KW = dict(vector_size=8, window=5, min_count=0, sg=1, workers=1, seed=42)


def walks(g, p, q):
    rng = np.random.default_rng(42)
    return [P.random_walk(g["adjacency_list"], start_node=int(v), walk_length=20, rng=rng, return_parameter=p, inout_parameter=q)
            for _ in range(10) for v in rng.permutation(g["num_nodes"])]


def no_threads(w):
    m = Word2Vec(**KW)
    m.build_vocab(w)
    mem = m._get_thread_working_mem()
    for e in range(20):
        m._do_train_job(w, 0.025 * (1 - e / 20), mem)


def ms(f, items):
    r = []
    for _ in range(3):
        t = time.perf_counter()
        for x in items:
            f(x)
        r.append(1000 * (time.perf_counter() - t) / len(items))
    return float(np.median(r))


for g in gs:
    g["k"] = 1
W = {"deepwalk": [walks(g, 1.0, 1.0) for g in gs], "node2vec": [walks(g, 0.5, 2.0) for g in gs]}
fm = ms(lambda g: P.run_python_fastmap(g, 8, 42), gs)
out = {"machine": platform.processor(), "fastmap_total_ms": fm}
for k, w in W.items():
    a, b = ms(lambda x: Word2Vec(sentences=x, epochs=20, **KW), w), ms(no_threads, w)
    f = P.run_deepwalk_embedding if k == "deepwalk" else P.run_node2vec_embedding
    out[k] = {"total_ms": ms(lambda g: f(g, 8, 42), gs), "fit_ms": a, "no_threads_ms": b, "fit_ratio": a / fm, "no_threads_ratio": b / fm}
(EXT / "out" / "timing_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
