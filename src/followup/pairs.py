"""Part E: pairs of graphs with equal statistics and different optimum.
  pairs.py make swap|regular     -> data/pairs_<set>.npz (checked by direct computation)
  pairs.py embed swap|regular    -> data/pairs_<set>_emb.npz"""
import sys
import time

import networkx as nx
import numpy as np

import sets as S
from solve import solve_all

W = 5354228880  # lcm(1..24): clustering times W is an integer for degrees up to 24
PROBS = S.PROBLEMS[1:]
CAND, PER_SOURCE, SOLVE = 1500, 2, 160


# ---------- fast exact optima (bit masks); every value that is used is checked with the integer program ----------
def bits(a):
    return [sum(1 << int(j) for j in np.nonzero(r)[0]) for r in a]


def max_is(nb):
    best = 0

    def go(c, size):
        nonlocal best
        while c:
            if size + c.bit_count() <= best:
                return
            # a vertex of degree <= 1 is always taken, otherwise branch on the largest degree
            top, tv, x = -1, 0, c
            while x:
                v = (x & -x).bit_length() - 1
                x &= x - 1
                d = (nb[v] & c).bit_count()
                if d <= 1:
                    top, tv = -1, v
                    break
                if d > top:
                    top, tv = d, v
            if top >= 0:
                go(c & ~nb[tv] & ~(1 << tv), size + 1)
                c &= ~(1 << tv)
            else:
                c &= ~nb[tv] & ~(1 << tv)
                size += 1
        best = max(best, size)
    go((1 << len(nb)) - 1, 0)
    return best


def min_ds(nb):
    n = len(nb)
    N = [b | 1 << v for v, b in enumerate(nb)]
    big = max(b.bit_count() for b in N)

    def go(left, r):
        if not left:
            return True
        if left.bit_count() > r * big:
            return False
        pick, few, x = 0, 99, left
        while x:
            v = (x & -x).bit_length() - 1
            x &= x - 1
            if N[v].bit_count() < few:
                few, pick = N[v].bit_count(), v
        opts, x = [], N[pick]
        while x:
            opts.append((x & -x).bit_length() - 1)
            x &= x - 1
        opts.sort(key=lambda u: -(N[u] & left).bit_count())
        return any(go(left & ~N[u], r - 1) for u in opts)
    r = 1
    while not go((1 << n) - 1, r):
        r += 1
    return r


def optima(a):
    """[IS, DS, Clique]"""
    return [max_is(bits(a)), min_ds(bits(a)), max_is(bits(1 - a - np.eye(len(a), dtype=a.dtype)))]


# ---------- statistics ----------
def keys(A):
    """[C,n,n] -> [C,4]: triangles, clustering * n * W, diameter (largest finite distance), components."""
    A = A.astype(np.int64)
    deg = A.sum(2)
    t = (A @ A * A).sum(2) // 2
    clus = (t * np.where(deg > 1, W // np.maximum(deg * (deg - 1) // 2, 1), 0)).sum(1)
    n = A.shape[1]
    reach = (A + np.eye(n, dtype=np.int64)) > 0
    step, diam = reach.astype(np.float32), np.zeros(len(A), int)
    diam[(A.sum((1, 2)) > 0)] = 1
    for d in range(2, n):
        new = (reach.astype(np.float32) @ step) > 0
        grew = (new != reach).any((1, 2))
        if not grew.any():
            break
        diam[grew], reach = d, new
    first = reach.argmax(2)  # smallest vertex of the component
    comp = (first == np.arange(n)).sum(1)
    return np.stack([t.sum(1) // 3, clus, diam, comp], 1)


def swaps(a, count, attempts, rng):
    """count independent copies of a, each after the same number of random swap attempts."""
    e = np.argwhere(np.triu(a))
    E, A, c = np.repeat(e[None], count, 0), np.repeat(a[None], count, 0).astype(np.int8), np.arange(count)
    for _ in range(attempts):
        i, j, f = rng.integers(len(e), size=count), rng.integers(len(e), size=count), rng.integers(2, size=count)
        x, y, u, v = E[c, i, 0], E[c, i, 1], E[c, j, f], E[c, j, 1 - f]
        ok = (i != j) & (x != u) & (x != v) & (y != u) & (y != v) & (A[c, x, v] == 0) & (A[c, u, y] == 0)
        q, i, j, x, y, u, v = c[ok], i[ok], j[ok], x[ok], y[ok], u[ok], v[ok]
        A[q, x, y] = A[q, y, x] = A[q, u, v] = A[q, v, u] = 0
        A[q, x, v] = A[q, v, x] = A[q, u, y] = A[q, y, u] = 1
        E[q, i] = np.stack([x, v], 1)
        E[q, j] = np.stack([u, y], 1)
    return A


def groups(K, rng):
    """Index groups with equal key and at least two members, in random order."""
    _, inv = np.unique(K, axis=0, return_inverse=True)
    inv = inv.ravel()
    g = [np.nonzero(inv == i)[0] for i in np.nonzero(np.bincount(inv) > 1)[0]]
    return [rng.permutation(g[i]) for i in rng.permutation(len(g))]


def match(gs, opt, q, limit, rng):
    """Disjoint pairs with different optimum of problem q, one round over all groups before a second one."""
    out, left = [], [list(g) for g in gs]
    while len(out) < limit:
        before = len(out)
        for g in left:
            hit = next(((a, b) for i, a in enumerate(g) for b in g[i + 1:] if opt[a][q] != opt[b][q]), None)
            if hit and len(out) < limit:
                out.append(hit if rng.random() < 0.5 else hit[::-1])
                g.remove(hit[0]), g.remove(hit[1])
        if len(out) == before:
            return out
    return out


def swap_source(a, i):
    rng = np.random.default_rng(70_000 + i)
    a = np.asarray(a, np.int8)
    m = int(a.sum()) // 2
    if m < 2:
        return []
    A = np.unique(swaps(a, CAND, max(1, round(0.2 * m)), rng), axis=0)
    A = A[(A != a).any((1, 2))]
    gs, use, total = groups(keys(A), rng), [], 0
    for g in gs:  # solve at most SOLVE candidates, at most 12 of one group
        if total >= SOLVE:
            break
        use.append(g[:12])
        total += len(use[-1])
    opt = {c: optima(A[c]) for g in use for c in g}
    return [(i, q, A[x], A[y], opt[x][q], opt[y][q]) for q in range(3) for x, y in match(use, opt, q, PER_SOURCE, rng)]


def regular_pool(n, d, part, count=250):
    out = []
    for r in range(count):
        a = nx.to_numpy_array(nx.random_regular_graph(d, n, seed=int(1e6 * n + 1e5 * d + 1000 * part + r)), nodelist=range(n), dtype=int).astype(np.int8)
        dist = S.P.shortest_path_distances(S.gdict(a)["adjacency_list"])
        dist = np.where(np.isfinite(dist), dist, 99)
        poly = np.round(np.poly(a.astype(float))).astype(np.int64)[:9]  # low coefficients are exact integers
        out.append((a, optima(a), hash((n, d, tuple(poly.tolist()), tuple(sorted(tuple(sorted(map(int, r))) for r in dist))))))
    return out


def verify(p):
    """Everything again, by other code. Returns None or the reason of the failure."""
    _, q, a, b, oa, ob = p
    G = [nx.from_numpy_array(np.asarray(x, int)) for x in (a, b)]

    def stat(g):
        cc = [g.subgraph(c) for c in nx.connected_components(g)]
        return (len(g), g.number_of_edges(), sorted(d for _, d in g.degree()), sum(nx.triangles(g).values()) // 3,
                round(nx.average_clustering(g), 12), max(nx.diameter(c) for c in cc), len(cc))
    if stat(G[0]) != stat(G[1]):
        return "statistics differ"
    if nx.is_isomorphic(*G):
        return "isomorphic"
    o = [solve_all(x)[PROBS[q]][0] for x in (a, b)]
    return None if o == [oa, ob] and oa != ob else f"optimum {o} {oa} {ob}"


def make(which, limit=None):
    t, rng = time.time(), np.random.default_rng(5)
    if which == "swap":
        A, _ = S.graphs("small")
        src = [(a, i) for i, a in enumerate(A)][:: (1 if limit is None else len(A) // limit)]
        P = [p for r in S.par(swap_source, src) for p in r]
    else:
        jobs = [(n, d, k) for n in (18, 20, 22, 24) for d in (3, 4, 5, 6) for k in range(8 if limit is None else 1)]
        res, P, at = S.par(regular_pool, jobs), [], 0
        for n, d in dict.fromkeys(j[:2] for j in jobs):
            seen, pool = set(), []
            for j, r in zip(jobs, res):
                for a, o, h in r if j[:2] == (n, d) else []:
                    if h not in seen:
                        seen.add(h)
                        pool.append((a, o))
            gs = groups(keys(np.stack([a for a, _ in pool])), rng)
            for q in range(3):
                for x, y in match(gs, [o for _, o in pool], q, 100, rng):
                    P.append((at, q, pool[x][0], pool[y][0], pool[x][1][q], pool[y][1][q]))
                    at += 1
    print(f"{which}: {len(P)} pairs {time.time() - t:.0f}s", flush=True)
    bad = [b for b in S.par(verify, [(p,) for p in P]) if b]
    print(f"checked all, {len(bad)} failures {bad[:3]} {time.time() - t:.0f}s", flush=True)
    assert not bad
    adj = np.zeros((len(P), 2, 25, 25), np.int8)
    for i, p in enumerate(P):
        for s in (0, 1):
            adj[i, s, : len(p[2]), : len(p[2])] = p[2 + s]
    out = dict(adj=adj, n=np.array([len(p[2]) for p in P]), source=np.array([p[0] for p in P]), problem=np.array([p[1] for p in P]),
               opt=np.array([p[4:] for p in P]))
    if limit is None:
        np.savez_compressed(S.DATA / f"pairs_{which}.npz", **out)
    return out


def table(z, which):
    fam = z["source"] // 500 if which == "swap" else np.zeros(len(z["n"]), int)
    gap = np.abs(z["opt"][:, 0] - z["opt"][:, 1])
    for f in np.unique(fam):
        for q in range(3):
            g = gap[(fam == f) & (z["problem"] == q)]
            print(which, "er ba ws".split()[f] if which == "swap" else "regular", PROBS[q], "pairs", len(g), "gaps", np.bincount(g).tolist(),
                  "sources", len(np.unique(z["source"][(fam == f) & (z["problem"] == q)])))


def embed_pair_graph(a, i):
    """Draw 0 is the paper's embedding, later draws renumber the graph. NN-Graph features of draws 0 and 1 and of shuffled FastMap."""
    out = {"rwse": S.rwse(a.astype(float)), "wl": " ".join(S.P.wl_subtree_document(S.gdict(a)))}
    for m, d in (("fastmap", 16), ("node2vec", 4), ("deepwalk", 4)):
        x = np.stack([S.coords(m, a)] + [S.redraw(m, a, 900_000 + 100 * i + r) for r in range(d)])
        out[m], out["nng_" + m] = x.astype(np.float32), np.stack([S.nng(x[0], a), S.nng(x[1], a)])
    out["nng_shuffled"] = np.stack([S.nng(out["fastmap"][0][np.random.default_rng(i + r).permutation(len(a))], a) for r in (0, 10**7)])
    return out


def embed(which, block=1000):
    """Resumable in blocks of 1,000 graphs."""
    z, t, parts = np.load(S.DATA / f"pairs_{which}.npz"), time.time(), []
    adj, n = z["adj"].reshape(-1, 25, 25), np.repeat(z["n"], 2)
    for at in range(0, len(n), block):
        f = S.DATA / f"part_{which}_{at}.npz"
        if not f.exists():
            res, out = S.par(embed_pair_graph, [(adj[i, : n[i], : n[i]], i) for i in range(at, min(at + block, len(n)))]), {}
            for k in res[0]:
                if k in ("fastmap", "node2vec", "deepwalk", "rwse"):
                    x = np.zeros((len(res),) + res[0][k].shape[:-2] + (25, 8), np.float32)
                    for i, r in enumerate(res):
                        x[i, ..., : r[k].shape[-2], :] = r[k]
                else:
                    x = np.stack([np.array(r[k]) for r in res])
                out[k] = x
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, **out)
            tmp.replace(f)
        parts.append(f)
        print(f"embed {which}: {min(at + block, len(n))}/{len(n)} {time.time() - t:.0f}s", flush=True)
    d = [np.load(f) for f in parts]
    np.savez(S.DATA / f"pairs_{which}_emb.npz", **{k: np.concatenate([x[k] for x in d]) for k in d[0].files})
    print(f"wrote pairs_{which}_emb", flush=True)


if __name__ == "__main__":
    for w in sys.argv[2:]:
        if sys.argv[1] == "embed":
            embed(w)
            continue
        table(make(w, 60 if sys.argv[1] == "try" else None), w)
