"""Single-thread encoding time per graph: the ER dataset, then larger sparse graphs.

Run alone on the CPU: python src/gnn/timing.py
The larger graphs (ER, average degree 10) are only timed, never labelled or trained on.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import eigsh

import data as D


def fastmap_pivots_only(A: sp.csr_matrix, seed: int = D.COORD_SEED, dim: int = D.DIM) -> np.ndarray:
    """Same output as the pipeline's FastMap, but runs a BFS from pivot candidates only
    instead of all-pairs shortest paths: O(dim * (n + m)) rather than O(n * m + dim * n^2).
    Connected graphs only (the pipeline's fill value for unreachable pairs needs all pairs)."""
    n = A.shape[0]
    X, cache, rng = np.zeros((n, dim)), {}, np.random.default_rng(seed)

    def row(p, c):
        if p not in cache:
            cache[p] = dijkstra(A, indices=p, unweighted=True, directed=False)
        d = cache[p]
        for j in range(c):
            d = np.sqrt(np.abs(d ** 2 - (X[p, j] - X[:, j]) ** 2))
        return d

    for c in range(dim):
        b = int(rng.integers(n))
        for _ in range(5):
            a = int(np.argmax(row(b, c)))
            b = int(np.argmax(row(a, c)))
        da, db = row(a, c), row(b, c)
        if da[b] == 0:
            break
        X[:, c] = (da ** 2 + da[b] ** 2 - db ** 2) / (2 * da[b])
    return X


def lap_sparse(A):
    d = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    S = sp.diags(1 / np.sqrt(d))
    return eigsh(S @ A @ S, k=D.DIM + 1, which="LA")[1][:, :-1]


def rwse_sparse(A):
    P = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    Q, out = P.tocsr(), [P.diagonal()]
    for t in range(D.DIM - 1):
        Q = Q @ P
        if sp.issparse(Q) and Q.nnz > 0.2 * A.shape[0] ** 2:
            Q = Q.toarray()
        out.append(Q.diagonal())
    return np.stack(out, 1)


def ms(fn, items, repeats):
    ts = []
    for _ in range(repeats):
        t = time.perf_counter()
        for g in items:
            fn(g)
        ts.append(1000 * (time.perf_counter() - t) / len(items))
    return float(np.median(ts))


def main():
    ds = D.load_dataset()
    graphs = [D.graph_dict(ds["adj"][i], n) for i, n in enumerate(ds["n"])]
    for g in graphs:
        g["k"], g["csr"] = 0, sp.csr_matrix(g["adjacency"].astype(float))
    rng = np.random.default_rng(0)
    small = {
        "fastmap (pipeline code)": ms(D.fastmap_pe, graphs, 5),
        "fastmap (pivot BFS only)": ms(lambda g: fastmap_pivots_only(g["csr"]), graphs, 3),
        "lappe": ms(D.lap_pe, graphs, 5), "rwse": ms(D.rwse, graphs, 5),
        "random": ms(lambda g: rng.standard_normal((g["num_nodes"], D.DIM)), graphs, 5),
        "graph_stats": ms(D.P.aggregate_graph_statistics, graphs, 3),
    }
    print(small, flush=True)
    large = {}
    for n in (100, 1000, 3000, 10000):
        G = D.P.nx.fast_gnp_random_graph(n, 10 / n, seed=n)
        G = D.P.nx.convert_node_labels_to_integers(G.subgraph(max(D.P.nx.connected_components(G), key=len)))
        A = sp.csr_matrix(D.P.nx.to_scipy_sparse_array(G, dtype=float))
        dense = lambda f: (lambda _: f({"adjacency": A.toarray()}))
        r = 5 if n <= 1000 else 1
        row = {"n": A.shape[0], "m": int(A.nnz // 2), "fastmap (pivot BFS only)": ms(fastmap_pivots_only, [A], 5),
               "lappe (sparse Lanczos)": ms(lap_sparse, [A], 5)}
        if n <= 3000:
            adjl = [A.indices[A.indptr[i]: A.indptr[i + 1]].tolist() for i in range(A.shape[0])]
            row["fastmap (pipeline code)"] = ms(D.fastmap_pe, [{"adjacency_list": adjl}], r)
            row["lappe (dense)"] = ms(dense(D.lap_pe), [0], r)
            row["rwse (sparse)"] = ms(rwse_sparse, [A], r)
        large[n] = row
        print(row, flush=True)
    (D.RESULTS / "timing.json").write_text(json.dumps({"er_dataset_ms_per_graph": small, "scaling_ms": large}, indent=1))


if __name__ == "__main__":
    main()
