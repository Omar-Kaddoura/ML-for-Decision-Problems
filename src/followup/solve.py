"""Exact optima by integer programming (HiGHS). solve_all(adj, limit) -> dict problem -> (value or None, seconds).
A value is returned only if HiGHS proves optimality and the solution is verified here."""
import time

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix


def _milp(c, rows, n, lb, ub, limit):
    ij = np.array([(r, v) for r, s in enumerate(rows) for v in s], int).reshape(-1, 2)
    A = csr_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(len(rows), n))
    r = milp(c, constraints=LinearConstraint(A, lb, ub) if rows else None, integrality=np.ones(n), bounds=Bounds(0, 1),
             options={"mip_rel_gap": 0.0, "time_limit": limit})
    if r.status != 0 or r.x is None:
        return None
    return r.x > 0.5


def clique_cover(adj):
    """Greedy cliques that together contain every edge."""
    left, out = adj.astype(bool).copy(), []
    A = adj.astype(bool)
    for u in range(len(A)):
        while left[u].any():
            v = int(np.argmax(left[u]))
            q, cand = [u, v], A[u] & A[v]
            while cand.any():
                # prefer the candidate that covers most uncovered edges to the clique
                w = np.nonzero(cand)[0]
                w = int(w[np.argmax(left[np.ix_(w, q)].sum(1) * len(A) + A[np.ix_(w, np.nonzero(cand)[0])].sum(1))])
                q.append(w)
                cand &= A[w]
            left[np.ix_(q, q)] = False
            out.append(q)
    return out


def independent_set(adj, limit=600.0):
    n = len(adj)
    x = _milp(-np.ones(n), clique_cover(adj), n, -np.inf, 1, limit)
    if x is None:
        return None
    assert adj[np.ix_(x, x)].sum() == 0
    return int(x.sum())


def dominating_set(adj, limit=600.0):
    n = len(adj)
    N = adj.astype(bool) | np.eye(n, dtype=bool)
    x = _milp(np.ones(n), [np.nonzero(r)[0] for r in N], n, 1, np.inf, limit)
    if x is None:
        return None
    assert N[:, x].any(1).all()
    return int(x.sum())


def clique(adj, limit=600.0):
    n = len(adj)
    if adj.sum() < 0.3 * n * (n - 1):
        return max(len(c) for c in nx.find_cliques(nx.from_numpy_array(adj)))
    return independent_set(1 - adj - np.eye(n, dtype=adj.dtype), limit)


def solve_all(adj, limit=600.0):
    adj = np.asarray(adj, dtype=int)
    out = {}
    for name, f in (("independent_set", independent_set), ("dominating_set", dominating_set), ("clique", clique)):
        t = time.perf_counter()
        out[name] = (f(adj, limit), time.perf_counter() - t)
    v, s = out["independent_set"]
    out["vertex_cover"] = (None if v is None else len(adj) - v, s)
    return out
