"""Part C, check 1: renumbering the vertices (rows of X and A together) or adding padding must not change the readout. Random weights, real graphs."""
import numpy as np
import torch

import sets as S
from nets import PairNet

G, N, rng = S.graphs("small")[0], 25, np.random.default_rng(0)
ix = np.r_[0:1500:30]
a = torch.tensor(np.stack([np.pad(np.asarray(G[i], float), (0, N - len(G[i]))) for i in ix]))
mask = torch.tensor(np.arange(N)[None] < np.array([len(G[i]) for i in ix])[:, None])
x = torch.randn(len(ix), N, 8, dtype=torch.float64) * mask[..., None]
torch.manual_seed(0)
for pool in ("mean", "att"):
    for raw in (False, True):
        net = PairNet(1, 3, 64, 0.1, raw, ["all"], pool).double().eval()
        z = net(a[None], mask[None], x[None])
        q = torch.tensor(np.stack([rng.permutation(N) for _ in ix]))  # also moves the padding to other places
        b = torch.arange(len(ix))[:, None]
        zp = net(a[b[..., None], q[:, :, None], q[:, None]][None], mask[b, q][None], x[b, q][None])
        other = net(a.roll(1, 0)[None], mask.roll(1, 0)[None], x.roll(1, 0)[None])
        print(f"pool {pool}, raw {raw}: largest change {float((z - zp).detach().abs().max()):.1e}, size of output {float(z.detach().abs().mean()):.2f}, "
              f"difference to another graph {float((z - other).detach().abs().mean()):.1e}")
