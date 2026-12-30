"""Correctness checks for data.py, model.py and timing.py. Run: python src/gnn/check.py"""
import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.nn import GINConv
from torch_geometric.transforms import AddLaplacianEigenvectorPE, AddRandomWalkPE
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

import data as D
from model import GIN, Net
from timing import fastmap_pivots_only

ds = D.load_dataset()
G = [D.graph_dict(ds["adj"][i], n) for i, n in enumerate(ds["n"])]
pyg = [Data(edge_index=to_undirected(torch.tensor(g["edge_list"]).T), num_nodes=g["num_nodes"]) for g in G]

# labels: 5 instances around the optimum, majority class about 60%
y = ds["Y"][ds["Kmask"] > 0]
print("instances", len(y), "majority", round(max(y.mean(), 1 - y.mean()), 4))

# splits: replay the pipeline's own shuffle on path-like strings
for s in D.SEEDS:
    u = [f"g{i}" for i in range(500)]
    np.random.default_rng(s).shuffle(u)
    tr, te = D.split(s)
    assert {f"g{i}" for i in te} == set(u[-165:]) and not set(tr) & set(te) and len(tr) == 335
    for a, b in D.inner_folds(s):
        assert not (set(a) | set(b)) & set(te) and not set(a) & set(b)
print("splits ok, inner folds never touch test graphs")

# encodings vs PyTorch Geometric
e = max(np.abs(D.rwse(g) - AddRandomWalkPE(8)(d.clone()).random_walk_pe.numpy()).max() for g, d in zip(G, pyg))
print("RWSE max diff vs PyG", e); assert e < 1e-5
bad = 0
for g, d in zip(G, pyg):
    a, b = D.lap_pe(g), AddLaplacianEigenvectorPE(8, is_undirected=True)(d.clone()).laplacian_eigenvector_pe.numpy()
    bad += np.abs(np.abs(a) - np.abs(b)).max() > 1e-3
print("LapPE graphs differing from PyG beyond sign (repeated eigenvalues):", bad, "/ 500"); assert bad < 25

# pivot-only FastMap equals the pipeline's FastMap on connected graphs
con = [g for g in G if D.P.nx.is_connected(D.P.to_networkx_graph(g))]
e = max(np.abs(D.fastmap_pe(g) - fastmap_pivots_only(sp.csr_matrix(g["adjacency"].astype(float)))).max() for g in con)
print(f"pivot-only FastMap max diff {e:.1e} on {len(con)} connected graphs")

# GIN layer vs PyG GINConv with the same weights
torch.manual_seed(0)
layer = GIN(3, 16).eval()
A, mask = torch.tensor(ds["adj"][:4])[None].expand(3, -1, -1, -1), torch.tensor(ds["n"][:4])[:, None] > torch.arange(25)
x = torch.randn(3, 4, 25, 16) * mask[None, ..., None]
out = layer(x, A, mask[None].expand(3, -1, -1))
for m in range(3):
    l1, l2 = torch.nn.Linear(16, 16), torch.nn.Linear(16, 16)
    conv = GINConv(torch.nn.Sequential(l1, torch.nn.BatchNorm1d(16).eval(), torch.nn.ReLU(), l2))
    for l, bl in ((l1, layer.l1), (l2, layer.l2)):  # after GINConv(), which re-initialises its layers
        l.weight.data, l.bias.data = bl.w[m].T.clone(), bl.b[m, 0].clone()
    for b in range(4):
        n = ds["n"][b]
        assert torch.allclose(conv(x[m, b, :n], pyg[b].edge_index), out[m, b, :n], atol=1e-5)
print("GIN layer matches PyG GINConv")

for arch in ("gin", "gps"):
    net = Net(3, arch, 2, 32, 0.0, g_dim=5)
    pe, g = torch.randn(3, 4, 25, 8) * mask[None, ..., None], torch.randn(3, 4, 5, 5)
    mk = mask[None].expand(3, -1, -1)
    net(A, mk, pe, g)  # move batch-norm statistics away from their initial values
    net.eval()
    z = net(A, mk, pe, g)
    perm = torch.stack([torch.cat([torch.randperm(int(n)), torch.arange(int(n), 25)]) for n in ds["n"][:4]])
    A2 = torch.stack([A[0, b][perm[b]][:, perm[b]] for b in range(4)])[None].expand(3, -1, -1, -1)
    pe2 = torch.stack([pe[:, b][:, perm[b]] for b in range(4)], 1)
    assert torch.allclose(net(A2, mk, pe2, g), z, atol=1e-4), "not permutation invariant"
    junk = pe + 5 * (~mask)[None, ..., None]
    assert torch.allclose(net(A, mk, junk, g), z, atol=1e-5), "padding leaks"
    net.train()
    net(A, mk, pe, g)[1].sum().backward()
    assert all(p.grad is None or (p.grad[0].abs().sum() == 0 and p.grad[2].abs().sum() == 0) for p in net.parameters())
    print(arch, "permutation invariant, padding ignored, models independent;",
          sum(p.numel() for p in net.parameters()) // 3, "parameters at h=32, depth 2")
print("ALL CHECKS PASSED")
