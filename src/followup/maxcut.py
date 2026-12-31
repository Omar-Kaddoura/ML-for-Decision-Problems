"""Exact maximum cut of the 1,500 small graphs by enumeration on the GPU -> data/maxcut_small.npy.  maxcut.py [check]"""
import sys

import numpy as np
import torch

import sets as S


def maxcut(a):
    """Vertex 0 stays on side 0. Vertices are split in two halves: cut = cut(low) + cut(high) + cross terms."""
    n = len(a)
    A = torch.as_tensor(a, dtype=torch.float32, device="cuda")
    lo = (n - 1) // 2 + 1
    bits = lambda m: ((torch.arange(2 ** m, device="cuda")[:, None] >> torch.arange(m, device="cuda")) & 1).float()
    x = torch.cat([torch.zeros(2 ** (lo - 1), 1, device="cuda"), bits(lo - 1)], 1)  # [2^(lo-1), lo]
    y = bits(n - lo)
    inside = lambda z, B: ((z @ B) * (1 - z)).sum(1)
    C = A[:lo, lo:]
    # cross edges cut: x C (1-y) + (1-x) C y = xC1 + 1Cy - 2 xCy
    tot = inside(x, A[:lo, :lo])[:, None] + inside(y, A[lo:, lo:])[None] + (x @ C).sum(1)[:, None] + (y @ C.T).sum(1)[None] - 2 * (x @ C) @ y.T
    return int(tot.max().round())


def ilp(a):
    from scipy.optimize import Bounds, LinearConstraint, milp
    n, e = len(a), np.argwhere(np.triu(a))
    m = len(e)
    R, up = [], []
    for q, (i, j) in enumerate(e):  # z <= x_i + x_j, z <= 2 - x_i - x_j
        for s, u in ((-1, 0), (1, 2)):
            r = np.zeros(n + m)
            r[n + q], r[i], r[j] = 1, s, s
            R.append(r)
            up.append(u)
    c = np.concatenate([np.zeros(n), -np.ones(m)])
    r = milp(c, constraints=LinearConstraint(np.array(R), -np.inf, up), integrality=np.ones(n + m), bounds=Bounds(0, 1), options={"mip_rel_gap": 0.0, "time_limit": 60})
    return round(-r.fun) if r.status == 0 else None


if __name__ == "__main__":
    A, _ = S.graphs("small")
    if sys.argv[1:] == ["check"]:
        ids = [i for i in range(0, 1500, 75)]
        got = S.par(ilp, [(A[i],) for i in ids])
        mine = [maxcut(A[i]) for i in ids]
        print("unsolved", sum(g is None for g in got), "disagreements", sum(g is not None and g != m for g, m in zip(got, mine)), "of", len(ids))
    else:
        np.save(S.DATA / "maxcut_small.npy", np.array([maxcut(a) for a in A]))
