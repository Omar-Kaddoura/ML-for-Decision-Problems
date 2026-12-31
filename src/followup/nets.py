"""GIN, transformer and pair readout. M independent models train at once (leading axis M, see src/gnn/model.py).

inputs = "raw":  graph inputs n, k, k/n and mean + sum pooling, as in src/gnn
inputs = "norm": graph input k/n only and mean pooling
Every encoder maps a graph to a vector z; a head maps z and the graph inputs to one number."""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gnn"))
from model import GIN, AdamW, BLinear, BNorm  # noqa: F401
from model import Attention as _Attention


class Attention(_Attention):
    """Same layer; without padding the mask is dropped, which allows the fast attention kernels."""

    def forward(self, x, mask):
        if not mask.all():
            return super().forward(x, mask)
        M, B, N, h = x.shape
        q, k, v = self.q(x).view(M * B, N, 3, self.heads, h // self.heads).permute(2, 0, 3, 1, 4)
        return self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(M, B, N, h))


class GraphNet(nn.Module):
    """GIN or GraphGPS-style transformer; with inputs="raw" identical to src/gnn/model.py: Net up to the head."""

    def __init__(self, M, arch, depth, h, p, raw, pe_dim=8):
        super().__init__()
        self.arch, self.p, self.raw, self.out = arch, p, raw, 2 * h if raw else h
        self.pe_bn, self.inp = BNorm(M, pe_dim), BLinear(M, 2 + pe_dim, h)
        L = lambda f: nn.ModuleList(f() for _ in range(depth))
        self.gin, self.bn = L(lambda: GIN(M, h)), L(lambda: BNorm(M, h))
        if arch == "gps":
            self.att, self.bn2, self.bn3 = L(lambda: Attention(M, h)), L(lambda: BNorm(M, h)), L(lambda: BNorm(M, h))
            self.f1, self.f2 = L(lambda: BLinear(M, h, 2 * h)), L(lambda: BLinear(M, 2 * h, h))

    def forward(self, A, mask, pe):
        drop = lambda x: F.dropout(x, self.p, self.training)
        n, m = mask.sum(-1, keepdim=True).clamp(min=1).float(), mask[..., None]
        x = torch.stack([mask.float(), A.sum(-1) / n], -1)
        x = self.inp(torch.cat([x, self.pe_bn(pe * m, mask)], -1)) * m
        for i, gin in enumerate(self.gin):
            if self.arch == "gin":
                x = x + drop(F.relu(self.bn[i](gin(x, A, mask), mask)))
            else:
                a = self.bn[i](x + drop(gin(x, A, mask)), mask)
                x = a + self.bn2[i](x + drop(self.att[i](x, mask)), mask)
                x = self.bn3[i](x + drop(self.f2[i](drop(F.relu(self.f1[i](x))))) * m, mask)
        s = x.sum(2)
        return torch.cat([s / n, s / 22.0], -1) if self.raw else s / n


class PairNet(nn.Module):
    """Learnable readout of coordinates (part C). A token per ordered pair (v, u): embedded distance, |x_v - x_u|
    per axis, edge flag. Shared MLP, pool over u, second MLP, pool over v. depth = layers of each MLP.
    use: "all", "coords" (edge flag removed) or "edges" (coordinates removed). pool: "mean" or "att"."""

    def __init__(self, M, depth, h, p, raw, uses, pool="mean", heads=4, dim=8):
        super().__init__()
        self.p, self.raw, self.pool, self.heads = p, raw, pool, heads
        self.out = 2 * h if raw and pool == "mean" else h
        self.register_buffer("keep", torch.stack([torch.tensor(
            [float(u != "edges")] * (dim + 1) + [float(u != "coords")]) for u in uses])[:, None, None, None])
        self.tn = BNorm(M, dim + 2)
        mlp = lambda i: nn.ModuleList([BLinear(M, i, h)] + [BLinear(M, h, h) for _ in range(depth - 1)])
        self.phi, self.rho, self.b1, self.b2 = mlp(dim + 2), mlp(h * (2 if self.out > h else 1)), BNorm(M, h), BNorm(M, h)
        if pool == "att":
            self.s1, self.s2 = BLinear(M, h, heads), BLinear(M, h, heads)

    def pooled(self, x, mask, score):
        """x [.., N, h], mask [.., N]; attention pooling with one learned query per head."""
        w = score(x).masked_fill(~mask[..., None], -1e9).softmax(-2)
        s = x.shape
        return (x.view(*s[:-1], self.heads, -1) * w[..., None]).sum(-3).reshape(*s[:-2], s[-1])

    def forward(self, A, mask, X):
        """The token of (v, u) equals the token of (u, v), so each unordered pair is computed once."""
        M, B, N, _ = X.shape
        n = mask.sum(-1).clamp(min=2).float()
        i, j = torch.triu_indices(N, N, 1, device=A.device)
        pm = mask[..., i] & mask[..., j]
        d = (X[:, :, i] - X[:, :, j]).abs()
        t = torch.cat([(d * d).sum(-1, keepdim=True).sqrt(), d, A[:, :, i, j][..., None]], -1) * self.keep[:, :, :, 0]
        t = self.tn(t * pm[..., None], pm)
        for q, l in enumerate(self.phi):
            t = l(t)
            t = F.relu(self.b1(t * pm[..., None], pm) if q == 0 else t)
        t = t * pm[..., None]
        if self.pool == "att":
            at = torch.zeros(N, N, dtype=torch.long, device=A.device)
            at[i, j] = at[j, i] = torch.arange(len(i), device=A.device)
            at = at[~torch.eye(N, dtype=torch.bool, device=A.device)]  # N rows of the N-1 partners of each vertex
            v = self.pooled(t[:, :, at].view(M, B, N, N - 1, -1), pm[:, :, at].view(M, B, N, N - 1), self.s1)
        else:
            s = torch.zeros(M, B, N, t.shape[-1], device=t.device, dtype=t.dtype).index_add(2, i, t).index_add(2, j, t)
            v = s / (n - 1)[..., None, None]
            v = torch.cat([v, s / 22.0], -1) if self.raw else v
        for q, l in enumerate(self.rho):
            v = l(v)
            v = F.relu(self.b2(v * mask[..., None], mask) if q == 0 else v)
        v = F.dropout(v, self.p, self.training) * mask[..., None]
        if self.pool == "att":
            return self.pooled(v, mask, self.s2)
        s = v.sum(2)
        return torch.cat([s / n[..., None], s / 22.0], -1) if self.raw else s / n[..., None]


class Head(nn.Module):
    """MLP on (z, graph inputs) as in src/gnn. g: [M, B, Q, 3] with columns k, k/n, n (Q questions per graph)."""

    def __init__(self, M, z, h, p, raw, reg=False):
        super().__init__()
        self.cols = ([2] if raw else []) if reg else ([0, 1, 2] if raw else [1])
        self.p, self.reg = p, reg
        self.h1, self.h2, self.h3 = BLinear(M, z + len(self.cols), h), BLinear(M, h, h // 2), BLinear(M, h // 2, 1)

    def forward(self, z, g):
        g = g[:, :, :1] if self.reg else g
        t = torch.cat([z[:, :, None].expand(-1, -1, g.shape[2], -1), g[..., self.cols]], -1)
        t = F.dropout(F.relu(self.h1(t)), self.p, self.training)
        return self.h3(F.relu(self.h2(t)))[..., 0]


class Net(nn.Module):
    """Encoder + one head. kind: dict(arch gin|gps|pair, raw, reg, depth, p, pool)."""

    def __init__(self, M, kind, uses=None, h=64):
        super().__init__()
        a, raw, p = kind["arch"], kind["raw"], kind.get("p", 0.1)
        self.enc = (PairNet(M, kind["depth"], h, p, raw, uses, kind.get("pool", "mean")) if a == "pair"
                    else GraphNet(M, a, kind["depth"], h, p, raw))
        self.head = Head(M, self.enc.out, h, p, raw, kind.get("reg", False))

    def forward(self, A, mask, pe, g):
        return self.head(self.enc(A, mask, pe), g)
