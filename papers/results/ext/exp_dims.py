"""Dimension sweep for every embedding, and a decomposition of the Graph2Vec leakage effect.

Usage: exp_dims.py <dataset_dir_name> [--smoke]     (run from the repo root with .venv)
  e.g. erdos_renyi_s1, barabasi_albert_s1, watts_strogatz_s1

Vertex embeddings (FastMap, Node2Vec, DeepWalk) x (Shape, NN-Graph) at d = 8, 16, 32, 64.
Graph2Vec at d = 8, 16, 32, 64 under four regimes, each fit separately per split:
  ind_infer    fit on the training graphs, infer every graph (the papers' protocol)
  fresh_infer  fit on the training graphs + 165 fresh graphs of the same distribution, infer every graph
  trans_infer  fit on training + test graphs, infer every graph
  trans_fitted fit on training + test graphs, use the fitted vectors (the usual transductive protocol)
fresh - ind = larger corpus; trans_infer - fresh = seeing the test graphs; trans_fitted - trans_infer =
fitted instead of inferred vectors.
Same splits, classifiers and hyperparameters as the papers. Resumable: finished configurations are kept.
"""
import json
import os
import sys
import tempfile
import time
from lib import *

name, SMOKE = sys.argv[1], "--smoke" in sys.argv
N_JOBS = int(os.environ.get("N_JOBS", 8))
DATA, OUT = EXT / "data" / name, EXT / "out"
VERTEX = ["fastmap_only", "fastmap_nn_b", "node2vec_pure", "node2vec_nn_b", "deepwalk_pure", "deepwalk_nn_b"]
REGIMES = ["ind_infer", "fresh_infer", "trans_infer", "trans_fitted"]
DIMS = [8, 16, 32, 64]
seeds, clfs = (SEEDS[:1], ["logistic_regression", "mlp"]) if SMOKE else (SEEDS, CLFS)
if SMOKE:
    DIMS = [8, 64]
path = OUT / f"dims_{name}{'_smoke' if SMOKE else ''}.csv"
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def build(dim):
    rows = P.build_embedding_feature_tables(P.load_manifest(DATA / "manifest.csv"), DATA, dim, False, False, 42, VERTEX)
    return [from_rows(f"{e}|{dim}", rows[e]) for e in VERTEX]


def signature(g):
    return P.graph_signature(g["num_nodes"], [tuple(e) for e in g["edge_list"]])


def fresh_docs(known):
    """WL documents of graphs drawn by the pipeline's generator with another seed (never solved)."""
    original, P.exact_target_value = P.exact_target_value, lambda *a, **k: 1
    try:
        with tempfile.TemporaryDirectory() as tmp:
            m = P.load_manifest(P.create_generated_dataset(Path(tmp), 500, 101, problems=["vertex_cover"],
                                                           graph_type=name.rsplit("_s", 1)[0]))
            gs = [P.read_graph(Path(p)) for p in dict.fromkeys(r["graph_path"] for r in m)]
    finally:
        P.exact_target_value = original
    return [P.wl_subtree_document(g) for g in gs if signature(g) not in known]


def g2v_table(base, docs, fresh, regime, dim, seed):
    from gensim.models import Doc2Vec
    from gensim.models.doc2vec import TaggedDocument
    train, test = split_graphs(base.graph[base.problem == PROBLEMS[0]], seed)
    for p in PROBLEMS[1:]:
        assert (train, test) == split_graphs(base.graph[base.problem == p], seed)
    corpus = [(g, docs[g]) for g in train]
    if regime.startswith("trans"):
        corpus += [(g, docs[g]) for g in test]
    elif regime == "fresh_infer":
        pick = np.random.default_rng(seed).choice(len(fresh), len(test), replace=False)
        corpus += [(f"fresh_{i}", fresh[i]) for i in pick]
    model = Doc2Vec(documents=[TaggedDocument(words=d, tags=[g]) for g, d in corpus], vector_size=dim, window=0,
                    min_count=1, dm=0, epochs=40, workers=1, seed=seed)
    vec = {g: np.array(model.dv[g] if regime == "trans_fitted" else model.infer_vector(docs[g]), float) for g in train + test}
    return Table(f"g2v_{regime}|{dim}", base.cols + [f"g{i}" for i in range(dim)],
                 np.hstack([base.X, np.array([vec[g] for g in base.graph])]),
                 base.graph, base.problem, base.k, base.label, base.n)


def vertex_job(t, clf, seed):
    return eval_standard(t, clf, seed)[0]


def g2v_job(base, docs, fresh, regime, dim, seed):
    t = g2v_table(base, docs, fresh, regime, dim, seed)
    return [r for c in clfs for r in eval_standard(t, c, seed)[0]]


tables = [t for ts in run_parallel([(build, (d,)) for d in DIMS], n_jobs=min(N_JOBS, len(DIMS))) for t in ts]
log("vertex tables", [(t.name, t.X.shape[1]) for t in tables])
assert all(np.isfinite(t.X).all() for t in tables)
base = nk_only(tables[0])
graphs = {p.name: P.read_graph(p) for p in sorted(DATA.glob("*.txt"))}
docs = {g: P.wl_subtree_document(x) for g, x in graphs.items()}
fresh = fresh_docs({signature(g) for g in graphs.values()})
log("graphs", len(graphs), "fresh distinct graphs", len(fresh))

rows = list(csv.DictReader(open(path))) if path.exists() and not SMOKE else []
done = {(r["embedding"], r["classifier"], int(r["seed"])) for r in rows}
jobs = [(vertex_job, (t, c, s)) for t in tables for c in clfs for s in seeds if (t.name, c, s) not in done]
jobs += [(g2v_job, (base, docs, fresh, r, d, s)) for d in DIMS for r in REGIMES for s in seeds
         if not all((f"g2v_{r}|{d}", c, s) in done for c in clfs)]
STEP = 80
for i in range(0, len(jobs), STEP):
    for rr in run_parallel(jobs[i:i + STEP], n_jobs=N_JOBS):
        rows += rr
    write_results(path, rows)
    log(f"{min(i + STEP, len(jobs))}/{len(jobs)} jobs")
if SMOKE:
    for e in dict.fromkeys(r["embedding"] for r in rows):
        print(f"  {e:24s}{100 * np.mean([float(r['accuracy']) for r in rows if r['embedding'] == e]):.2f}")
log("DONE")
