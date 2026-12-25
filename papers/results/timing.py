"""End-to-end feature-extraction time per method: graph in, graph-level feature vector out.
Unlike the pipeline's embed_time column, this counts every step (all-pairs shortest
paths for FastMap, walk generation for Node2Vec/DeepWalk, WL documents for Graph2Vec,
and the readout). Run alone (nothing else on the CPU), from the repo root, with .venv.
Writes papers/results/timing.json."""
import json, sys, tempfile, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import fastmap_graph_ml_pipeline as P
from gensim.models import Doc2Vec
from gensim.models.doc2vec import TaggedDocument

DIM, SEED, REPEATS = 8, 42, 3

with tempfile.TemporaryDirectory() as tmp:
    manifest = P.create_generated_dataset(Path(tmp), 500, 1, problems=["vertex_cover"])
    rows = P.load_manifest(manifest)
    paths = list(dict.fromkeys(r["graph_path"] for r in rows))
    graphs = [P.read_graph(Path(p)) for p in paths]
for g in graphs:
    g["k"] = 1
max_n = max(g["num_nodes"] for g in graphs)


def fastmap_coords(g):
    d = P.shortest_path_distances(g["adjacency_list"])
    coords = P.fastmap_python(d, DIM, np.random.default_rng(SEED))
    sr, lr = P.compute_radii(coords, g["adjacency"])
    return coords, sr, lr


def walk_coords(g, p, q):
    coords, sr, lr, _ = P.train_walk_embedding(g, DIM, SEED, 10, 20, p, q)
    return coords, sr, lr


def per_graph(fn):
    def run():
        for g in graphs:
            fn(g)
    return run


def graph2vec_all():
    docs = [TaggedDocument(words=P.wl_subtree_document(g), tags=[str(i)]) for i, g in enumerate(graphs)]
    Doc2Vec(documents=docs, vector_size=max(8, DIM), window=0, min_count=1, dm=0, epochs=40, workers=1, seed=SEED)


def graph2vec_inductive_infer():
    # fit on a 67% training corpus, then infer every graph (train and test) with the model frozen,
    # as in the pipeline's graph2vec_inductive_infer
    docs = [P.wl_subtree_document(g) for g in graphs]
    n_train = int(len(graphs) * 0.67)
    model = Doc2Vec(documents=[TaggedDocument(words=d, tags=[str(i)]) for i, d in enumerate(docs[:n_train])],
                    vector_size=max(8, DIM), window=0, min_count=1, dm=0, epochs=40, workers=1, seed=SEED)
    for d in docs:
        model.infer_vector(d)


_frozen = {}


def graph2vec_new_graphs():
    # cost of embedding unseen graphs with an already-trained model (model fit excluded)
    if "m" not in _frozen:
        n_train = int(len(graphs) * 0.67)
        _frozen["m"] = Doc2Vec(documents=[TaggedDocument(words=P.wl_subtree_document(g), tags=[str(i)])
                                          for i, g in enumerate(graphs[:n_train])],
                               vector_size=max(8, DIM), window=0, min_count=1, dm=0, epochs=40, workers=1, seed=SEED)
    for g in graphs:
        _frozen["m"].infer_vector(P.wl_subtree_document(g))


methods = {
    "fastmap_coords": per_graph(lambda g: fastmap_coords(g)),
    "fastmap_only": per_graph(lambda g: P.aggregate_graph_features_fastmap_only(*fastmap_coords(g), g)),
    "fastmap_nn_b": per_graph(lambda g: P.aggregate_graph_features_fastmap_structure(*fastmap_coords(g), g)),
    "fastmap_nn_walk": per_graph(lambda g: P.aggregate_graph_features_fastmap_nn_walk(fastmap_coords(g)[0], g, max_n)),
    "graph_stats": per_graph(lambda g: P.aggregate_graph_statistics(g)),
    "node2vec_pure": per_graph(lambda g: P.aggregate_pure_embedding(walk_coords(g, 0.5, 2.0)[0], g)),
    "node2vec_nn_b": per_graph(lambda g: P.aggregate_graph_features_fastmap_structure(*walk_coords(g, 0.5, 2.0), g)),
    "deepwalk_pure": per_graph(lambda g: P.aggregate_pure_embedding(walk_coords(g, 1.0, 1.0)[0], g)),
    "deepwalk_nn_b": per_graph(lambda g: P.aggregate_graph_features_fastmap_structure(*walk_coords(g, 1.0, 1.0), g)),
    "graph2vec_pure": graph2vec_all,
    "graph2vec_inductive_infer": graph2vec_inductive_infer,
    "graph2vec_new_graph": graph2vec_new_graphs,
}
# optional: time only the named methods and merge into an existing timing.json
only = sys.argv[1:]
if only:
    methods = {k: v for k, v in methods.items() if k in only}

OUT = Path(__file__).resolve().parent / "timing.json"
out = json.loads(OUT.read_text()) if only and OUT.exists() else {}
if "graph2vec_new_graph" in methods:
    graph2vec_new_graphs()  # fit the frozen model outside the timed region
for name, fn in methods.items():
    ts = []
    for _ in range(REPEATS if not name.startswith(("node2vec", "deepwalk")) else 1):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    out[name] = {"total_seconds_500_graphs": float(np.median(ts)), "ms_per_graph": 1000 * float(np.median(ts)) / len(graphs), "runs": ts}
    print(f"{name:18s} {out[name]['total_seconds_500_graphs']:9.2f}s  ({out[name]['ms_per_graph']:.2f} ms/graph)", flush=True)

OUT.write_text(json.dumps(out, indent=1))
