"""Datasets of the follow-up study as arrays, with all embeddings cached.
  sets.py embed <name> ...     FastMap, RWSE, WL documents -> data/emb_<name>.npz
  sets.py walks <name> ...     Node2Vec and DeepWalk       -> data/walk_<name>.npz
<name>: small (the 1,500 published graphs, order ER, BA, WS) or <family>_<n> from make_data.py. Draw 0 is the paper's embedding (seed 42, original numbering); later draws
renumber the vertices and change the seed, in the same way for FastMap, Node2Vec and DeepWalk."""
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "papers/results/ext"), str(ROOT / "src/gnn"), str(ROOT / "src")]
import lib
from make_data import DATA, FAMILIES, PROBLEMS, old_graphs, par

P = lib.P
SEEDS = list(range(42, 52))
SMALL_DRAWS, LARGE_DRAWS = 16, 4
WALK = {"node2vec": P.run_node2vec_embedding, "deepwalk": P.run_deepwalk_embedding}
SHORT = {"er": FAMILIES[0], "ba": FAMILIES[1], "ws": FAMILIES[2]}


def gdict(a):
    a = np.asarray(a, dtype=int)
    iu, ju = np.nonzero(np.triu(a))
    return {"num_nodes": len(a), "adjacency": a, "adjacency_list": [np.nonzero(r)[0].tolist() for r in a],
            "edge_list": list(zip(iu.tolist(), ju.tolist())), "num_edges": len(iu), "k": 0}


def coords(method, a, seed=42):
    g = gdict(a)
    if method == "fastmap":
        return P.fastmap_python(P.shortest_path_distances(g["adjacency_list"]), 8, np.random.default_rng(seed))
    keep, P.compute_radii = P.compute_radii, lambda *x: (None, None)  # slow and not needed for NN-Graph
    try:
        return WALK[method](g, 8, seed)[0]
    finally:
        P.compute_radii = keep


def redraw(method, a, seed):
    """The embedding after renumbering the vertices and changing the seed, in the original order."""
    perm = np.random.default_rng(seed).permutation(len(a))
    x = coords(method, a[np.ix_(perm, perm)], seed)
    out = np.empty_like(x)
    out[perm] = x
    return out


def rwse(a):
    p = a / np.maximum(a.sum(1), 1)[:, None]
    q, out = p, [np.diag(p)]
    for _ in range(7):
        q = q @ p
        out.append(np.diag(q))
    return np.stack(out, 1)


def nng(x, a):
    f = lib.nng_features(lib.euclid(x), gdict(a))
    return [v for k, v in f.items() if k not in ("num_nodes", "k", "k_ratio")]


def embed_one(a, i, draws):
    """Embeddings of one graph: name -> [draws, n, 8], and the NN-Graph features of draw 0."""
    out = {}
    for m, d in draws.items():
        x = coords(m, a)
        out[m] = np.stack([x] + [redraw(m, a, 10_000 + 100 * i + r) for r in range(d)]).astype(np.float32)
        out["nng_" + m] = np.array(nng(x, a))
    if "fastmap" in draws:
        out["rwse"], out["wl"] = rwse(a.astype(float))[None], P.wl_subtree_document(gdict(a))
    return out


def graphs(name):
    """(list of adjacency matrices, optima [G,4] in the order of PROBLEMS)."""
    if name == "small":
        A, O = [], []
        for f in FAMILIES:
            a, o = old_graphs(f)
            A += a
            O += [[x[p] for p in PROBLEMS] for x in o]
        return [np.asarray(a, np.int8) for a in A], np.array(O)
    z = np.load(DATA / f"{name}.npz")
    return list(z["adj"]), z["opt"]


def embed(name, walks=False):
    path = DATA / f"{'walk' if walks else 'emb'}_{name}.npz"
    if path.exists():
        return print(path.name, "exists")
    A, _ = graphs(name)
    n = max(len(a) for a in A)
    wd = SMALL_DRAWS if name == "small" else LARGE_DRAWS if n <= 100 else 0
    draws, t, res = {"node2vec": wd, "deepwalk": wd} if walks else {"fastmap": SMALL_DRAWS}, time.time(), []
    for at in range(0, len(A), 100):
        res += par(embed_one, [(a, at + j, draws) for j, a in enumerate(A[at:at + 100])])
        print(f"{path.stem}: {len(res)}/{len(A)} {time.time() - t:.0f}s", flush=True)
    out = {}
    for m in draws if walks else ("rwse", "fastmap"):
        x = np.zeros((len(res[0][m]), len(A), n, 8), np.float32)
        for i, r in enumerate(res):
            x[:, i, : r[m].shape[1]] = r[m]
        out[m] = x
    for m in draws:
        out["nng_" + m] = np.stack([r["nng_" + m] for r in res])
    if not walks:
        out["wl"] = np.array([" ".join(r["wl"]) for r in res])
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(path)
    print("wrote", path.name, flush=True)


def load(name):
    """adj [G,N,N], n [G], K/Y/M [4,G,5] (k, answer, used), opt [G,4], and the cached embeddings."""
    A, opt = graphs(name)
    G, N = len(A), max(len(a) for a in A)
    adj, n = np.zeros((G, N, N), np.float32), np.array([len(a) for a in A])
    K, Y, M = (np.zeros((4, G, 5), np.float32) for _ in range(3))
    for i, a in enumerate(A):
        adj[i, : n[i], : n[i]] = a
        for p, prob in enumerate(PROBLEMS):
            for j, k in enumerate(P.candidate_ks_for_problem(prob, int(opt[i, p]), int(n[i]))):
                K[p, i, j], Y[p, i, j], M[p, i, j] = k, P.label_for_problem(prob, int(opt[i, p]), k) == "Yes", 1
    cut = DATA / "maxcut_small.npy"
    if name == "small" and cut.exists():  # problem 4, used in part D only
        c = np.load(cut)
        k = c[:, None] + np.arange(-2, 3)
        K, Y, M = (np.concatenate([a, b[None].astype(np.float32)]) for a, b in ((K, k), (Y, k <= c[:, None]), (M, k >= 0)))
        opt = np.concatenate([opt, c[:, None]], 1)
    out = {"adj": adj, "n": n, "K": K, "Y": Y, "M": M, "opt": opt}
    for e in (DATA / f"emb_{name}.npz", DATA / f"walk_{name}.npz"):
        if e.exists():
            out.update(np.load(e))
    return out


def split(seed, G=500, test=0.33):
    """The published graph-level split (positions within a family)."""
    order = list(range(G))
    np.random.default_rng(seed).shuffle(order)
    t = max(1, int(G * test))
    return np.array(order[:-t]), np.array(order[-t:])


def folds(train, seed, k=3):
    parts = np.array_split(np.random.default_rng(1000 + seed).permutation(train), k)
    return [(np.concatenate([p for j, p in enumerate(parts) if j != i]), parts[i]) for i in range(k)]


if __name__ == "__main__":
    for x in sys.argv[2:]:
        embed(x, walks=sys.argv[1] == "walks")
