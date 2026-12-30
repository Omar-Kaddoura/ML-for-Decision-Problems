"""ER dataset, splits and encodings for the GNN experiments.

Everything that defines the task (graphs, exact labels, k values, graph-level splits,
FastMap coordinates, graph statistics) comes from src/fastmap_graph_ml_pipeline.py,
so results are directly comparable with papers/results/summary.json.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import fastmap_graph_ml_pipeline as P  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
CACHE = RESULTS / "dataset_er.npz"
PROBLEMS = ["vertex_cover", "independent_set", "dominating_set", "clique"]
SEEDS = list(range(42, 52))
NUM_GRAPHS, DATASET_SEED, TEST_SIZE = 500, 1, 0.33
NMAX, KMAX, DIM, COORD_SEED = 25, 5, 8, 42
N_DRAWS = 16


def _solve(problem: str, n: int, edges: list) -> int:
    return P.exact_target_value(problem, n, edges)


def _manifest(tmp: str, solver) -> list[dict]:
    """Run the pipeline's own generator with a given function in place of its exact solver."""
    original, P.exact_target_value = P.exact_target_value, solver
    try:
        return P.load_manifest(P.create_generated_dataset(Path(tmp), NUM_GRAPHS, DATASET_SEED, problems=PROBLEMS))
    finally:
        P.exact_target_value = original


def _generate(workers: int = 12) -> tuple[list[dict], list[str], list[dict]]:
    """The pipeline draws every graph before it solves any, so the exact solves can run in
    parallel: draw the graphs, solve them with the pipeline's solver, then let the
    pipeline write the manifest from those solutions."""
    from joblib import Parallel, delayed
    todo = []
    with tempfile.TemporaryDirectory() as tmp:
        _manifest(tmp, lambda p, n, e: todo.append((p, n, e)) or 1)
        opt = Parallel(n_jobs=workers)(delayed(_solve)(*t) for t in todo)
        table = {(p, P.graph_signature(n, e)): o for (p, n, e), o in zip(todo, opt)}
        rows = _manifest(tmp, lambda p, n, e: table[p, P.graph_signature(n, e)])
        paths = list(dict.fromkeys(r["graph_path"] for r in rows))
        return rows, paths, [P.read_graph(Path(p)) for p in paths]


def load_dataset() -> dict:
    """Arrays: adj [G,25,25], n [G], K/Y/Kmask [4,G,5]. Built once, then cached."""
    if CACHE.exists():
        return dict(np.load(CACHE))
    rows, paths, graphs = _generate()
    index = {p: i for i, p in enumerate(paths)}
    G = len(graphs)
    adj, n = np.zeros((G, NMAX, NMAX), np.float32), np.array([g["num_nodes"] for g in graphs])
    for i, g in enumerate(graphs):
        adj[i, : n[i], : n[i]] = g["adjacency"]
    K, Y, M = (np.zeros((4, G, KMAX), np.float32) for _ in range(3))
    fill = np.zeros((4, G), int)
    for r in rows:
        p, i = PROBLEMS.index(r["problem"]), index[r["graph_path"]]
        j = fill[p, i]
        K[p, i, j], Y[p, i, j], M[p, i, j] = r["k"], r["label"] == "Yes", 1
        fill[p, i] += 1
    out = {"adj": adj, "n": n, "K": K, "Y": Y, "Kmask": M}
    RESULTS.mkdir(exist_ok=True)
    tmp_file = CACHE.with_name("dataset_er.tmp.npz")
    np.savez_compressed(tmp_file, **out)
    tmp_file.replace(CACHE)
    return out


def graph_dict(adj: np.ndarray, n: int) -> dict:
    """Pipeline-format graph from a padded adjacency matrix."""
    a = adj[:n, :n].astype(int)
    iu, ju = np.nonzero(np.triu(a))
    return {"num_nodes": int(n), "adjacency": a, "adjacency_list": [np.nonzero(r)[0].tolist() for r in a],
            "edge_list": list(zip(iu.tolist(), ju.tolist())), "num_edges": len(iu)}


def split(seed: int, num_graphs: int = NUM_GRAPHS) -> tuple[np.ndarray, np.ndarray]:
    """Same graph-level split as pipeline.evaluate_embeddings (which shuffles by position)."""
    order = list(range(num_graphs))
    np.random.default_rng(seed).shuffle(order)
    n_test = max(1, int(num_graphs * TEST_SIZE))
    return np.array(order[:-n_test]), np.array(order[-n_test:])


def inner_folds(seed: int, k: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hyperparameter-selection folds. Training graphs only; the test graphs never appear."""
    train, _ = split(seed)
    parts = np.array_split(np.random.default_rng(1000 + seed).permutation(train), k)
    return [(np.concatenate([p for j, p in enumerate(parts) if j != i]), parts[i]) for i in range(k)]


# ---------------------------------------------------------------- encodings (one graph)
def fastmap_pe(g: dict, seed: int = COORD_SEED) -> np.ndarray:
    """Exactly the coordinates used in the papers when seed=42."""
    return P.fastmap_python(P.shortest_path_distances(g["adjacency_list"]), DIM, np.random.default_rng(seed))


def lap_pe(g: dict) -> np.ndarray:
    """First DIM non-trivial eigenvectors of the symmetric normalised Laplacian."""
    a = g["adjacency"].astype(float)
    d = a.sum(1)
    s = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1)), 0.0)
    _, vec = np.linalg.eigh(np.eye(len(a)) - s[:, None] * a * s[None, :])
    return vec[:, 1 : DIM + 1]


def rwse(g: dict) -> np.ndarray:
    """Return probabilities diag((D^-1 A)^t), t = 1..DIM."""
    a = g["adjacency"].astype(float)
    p = a / np.maximum(a.sum(1), 1)[:, None]
    q, out = p, [np.diag(p)]
    for _ in range(DIM - 1):
        q = q @ p
        out.append(np.diag(q))
    return np.stack(out, 1)


def fastmap_redraw(g: dict, seed: int) -> np.ndarray:
    """FastMap with a different starting vertex and vertex order (ties between equally
    distant pivots are broken by index, so vertex order changes the coordinates)."""
    n = g["num_nodes"]
    perm = np.random.default_rng(seed).permutation(n)
    a = g["adjacency"][np.ix_(perm, perm)]
    x = fastmap_pe({"adjacency_list": [np.nonzero(r)[0].tolist() for r in a]}, seed)
    out = np.empty_like(x)
    out[perm] = x
    return out


def encodings(ds: dict) -> dict[str, np.ndarray]:
    """name -> [draws, G, 25, DIM]. Random features are drawn on the fly in train.py."""
    G = len(ds["n"])
    out = {"fastmap": np.zeros((1 + N_DRAWS, G, NMAX, DIM), np.float32),
           "lappe": np.zeros((1, G, NMAX, DIM), np.float32), "rwse": np.zeros((1, G, NMAX, DIM), np.float32)}
    for i in range(G):
        n = ds["n"][i]
        g = graph_dict(ds["adj"][i], n)
        out["fastmap"][0, i, :n] = fastmap_pe(g)
        for r in range(N_DRAWS):
            out["fastmap"][1 + r, i, :n] = fastmap_redraw(g, 10_000 + 100 * i + r)
        out["lappe"][0, i, :n] = lap_pe(g)
        out["rwse"][0, i, :n] = rwse(g)
    return out


def feature_tables(ds: dict) -> dict[str, np.ndarray]:
    """Graph-level vectors without n, k, k/n: graph_stats (16) and fastmap_nn_b (24)."""
    rows = {"graph_stats": [], "fastmap_nn_b": []}
    for i, n in enumerate(ds["n"]):
        g = graph_dict(ds["adj"][i], n)
        g["k"] = 0
        c, sr, lr, _ = P.run_python_fastmap(g, DIM, COORD_SEED)
        for name, f in (("graph_stats", P.aggregate_graph_statistics(g)),
                        ("fastmap_nn_b", P.aggregate_graph_features_fastmap_structure(c, sr, lr, g))):
            rows[name].append([v for k, v in f.items() if k not in ("num_nodes", "k", "k_ratio")])
    return {k: np.array(v, float) for k, v in rows.items()}


def cached_inputs(ds: dict) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """(encodings, graph_stats table), cached next to the dataset. Delete both .npz files to rebuild."""
    path = RESULTS / "encodings_er.npz"
    if not path.exists():
        tmp = path.with_name(f"encodings_er.{np.random.default_rng().integers(1 << 40)}.npz")
        np.savez_compressed(tmp, stats=feature_tables(ds)["graph_stats"], **encodings(ds))
        tmp.replace(path)
    z = dict(np.load(path))
    return z, z.pop("stats")
