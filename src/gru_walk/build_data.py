"""Build walk sequences + fastmap_only baseline on the same dataset/splits.
Run with the project .venv python. Writes data.npz next to this script."""
import sys, tempfile, json
from pathlib import Path
import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import fastmap_graph_ml_pipeline as P

import os
OUT = Path(os.environ.get("GRU_OUT", Path(__file__).resolve().parent)); OUT.mkdir(parents=True, exist_ok=True)
NUM_GRAPHS, DATASET_SEED, DIM, FM_SEED = 500, 1, 8, 42
PROBLEMS = list(P.SUPPORTED_PROBLEMS)
SEEDS = list(range(42, 42 + int(os.environ.get("GRU_NSEEDS", "3"))))
TEST_SIZE = 0.33

with tempfile.TemporaryDirectory() as tmp:
    manifest = P.create_generated_dataset(Path(tmp), NUM_GRAPHS, DATASET_SEED, problems=PROBLEMS)
    rows = P.load_manifest(manifest)
    paths = list(dict.fromkeys(r["graph_path"] for r in rows))
    gidx = {p: i for i, p in enumerate(paths)}
    graphs = [P.read_graph(Path(p)) for p in paths]

max_n = max(g["num_nodes"] for g in graphs)
G = len(graphs)
# per-step features: 8 coords, step length from previous vertex, hop-is-real-edge flag
SEQ_F = DIM + 2
seq = np.zeros((G, max_n, SEQ_F), dtype=np.float32)
lengths = np.zeros(G, dtype=np.int64)
fm_cache = {}
for i, g in enumerate(graphs):
    coords, sr, lr, _ = P.run_python_fastmap(g, DIM, FM_SEED)
    fm_cache[i] = (coords, sr, lr)
    order = P.nearest_neighbor_walk_order(coords)
    n = len(order)
    lengths[i] = n
    for t, v in enumerate(order):
        seq[i, t, :DIM] = coords[v]
        if t > 0:
            u = order[t - 1]
            seq[i, t, DIM] = np.linalg.norm(coords[v] - coords[u])
            seq[i, t, DIM + 1] = float(g["adjacency"][u, v])

# instance table
inst_g = np.array([gidx[r["graph_path"]] for r in rows])
inst_prob = np.array([PROBLEMS.index(r.get("problem", "vertex_cover")) for r in rows])
inst_k = np.array([float(r["k"]) for r in rows])
inst_n = np.array([float(graphs[gi]["num_nodes"]) for gi in inst_g])
inst_y = np.array([1 if r["label"] == "Yes" else 0 for r in rows])

# fastmap_only features per instance
fm_rows = []
for r, gi in zip(rows, inst_g):
    g = dict(graphs[gi]); g["k"] = r["k"]
    coords, sr, lr = fm_cache[gi]
    fm_rows.append(P.aggregate_graph_features_fastmap_only(coords, sr, lr, g))
fm_names = list(fm_rows[0].keys())
fm_X = np.array([[f[k] for k in fm_names] for f in fm_rows], dtype=np.float64)

# graph-level splits, same rule as evaluate_embeddings (per problem, shuffle graphs in appearance order)
test_mask = np.zeros((len(SEEDS), len(rows)), dtype=bool)
for si, seed in enumerate(SEEDS):
    for pi in range(len(PROBLEMS)):
        idx = np.where(inst_prob == pi)[0]
        ug = list(dict.fromkeys(inst_g[idx].tolist()))
        np.random.default_rng(seed).shuffle(ug)
        n_test = max(1, int(len(ug) * TEST_SIZE))
        tg = set(ug[-n_test:])
        test_mask[si, idx] = [gi in tg for gi in inst_g[idx]]

# baseline: fastmap_only with RF / SVM / logreg on identical splits
base = {}
for cname in ["random_forest", "svm_rbf", "logistic_regression"]:
    for si, seed in enumerate(SEEDS):
        for pi, prob in enumerate(PROBLEMS):
            m = inst_prob == pi
            tr, te = m & ~test_mask[si], m & test_mask[si]
            clf = P.classifier_from_name(cname, seed)
            clf.fit(fm_X[tr], inst_y[tr])
            acc = float((clf.predict(fm_X[te]) == inst_y[te]).mean())
            base[f"{cname}|{seed}|{prob}"] = acc

np.savez(OUT / "data.npz", seq=seq, lengths=lengths, inst_g=inst_g, inst_prob=inst_prob,
         inst_k=inst_k, inst_n=inst_n, inst_y=inst_y, test_mask=test_mask, seeds=np.array(SEEDS))
(OUT / "baseline.json").write_text(json.dumps(base, indent=1))
print("graphs", G, "instances", len(rows), "max_n", max_n, "pos rate", inst_y.mean().round(3))
for cname in ["random_forest", "svm_rbf", "logistic_regression"]:
    v = [a for k, a in base.items() if k.startswith(cname)]
    print(f"fastmap_only {cname}: {np.mean(v):.4f}")
print(f"fastmap_only mean RF/SVM/LR: {np.mean(list(base.values())):.4f}")
