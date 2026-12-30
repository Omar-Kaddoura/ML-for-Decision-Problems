"""GIN and a GraphGPS-style transformer, written so that M independent models train at once.

Every parameter has a leading model axis M (one entry per problem x seed x fold x lr ...).
Models share no parameters and the loss is a sum over models, so gradients are
independent. On graphs of at most 25 vertices this is far faster than M separate PyTorch
Geometric runs; check.py verifies that the layers match PyG's GINConv and transforms.
Shapes: nodes [M, B, N, h], adjacency [M, B, N, N], mask [M, B, N].
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class BLinear(nn.Module):
    def __init__(self, M, i, o):
        super().__init__()
        b = 1 / math.sqrt(i)  # same init range as torch.nn.Linear
        self.w = nn.Parameter(torch.empty(M, i, o).uniform_(-b, b))
        self.b = nn.Parameter(torch.empty(M, 1, o).uniform_(-b, b))

    def forward(self, x):
        s = x.shape
        return torch.baddbmm(self.b, x.reshape(s[0], -1, s[-1]), self.w).view(*s[:-1], -1)


class BNorm(nn.Module):
    """BatchNorm over real (unpadded) nodes, separately for each model."""

    def __init__(self, M, h, momentum=0.1):
        super().__init__()
        self.g = nn.Parameter(torch.ones(M, 1, 1, h))
        self.b = nn.Parameter(torch.zeros(M, 1, 1, h))
        self.register_buffer("mu", torch.zeros(M, 1, 1, h))
        self.register_buffer("var", torch.ones(M, 1, 1, h))
        self.m = momentum

    def forward(self, x, mask):
        """x must be zero on padding; the output is zero on padding too. Written with few
        full-size operations because training speed is limited by GPU memory bandwidth."""
        w = mask[..., None].to(x.dtype)
        if self.training:
            c = w.sum((1, 2), keepdim=True)
            mu = x.sum((1, 2), keepdim=True) / c
            var = ((x * x).sum((1, 2), keepdim=True) / c - mu * mu).clamp(min=0)
            with torch.no_grad():
                self.mu.lerp_(mu, self.m)
                self.var.lerp_(var * c / (c - 1), self.m)
        else:
            mu, var = self.mu, self.var
        scale = self.g / (var + 1e-5).sqrt()
        return torch.addcmul((self.b - mu * scale) * w, x, scale)


class GIN(nn.Module):
    """(1 + eps) x + sum over neighbours, then a two-layer MLP."""

    def __init__(self, M, h):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(M, 1, 1, 1))
        self.l1, self.bn, self.l2 = BLinear(M, h, h), BNorm(M, h), BLinear(M, h, h)

    def forward(self, x, A, mask):
        return self.l2(F.relu(self.bn(self.l1((1 + self.eps) * x + A @ x) * mask[..., None], mask))) * mask[..., None]


class Attention(nn.Module):
    def __init__(self, M, h, heads=4):
        super().__init__()
        self.q, self.o, self.heads = BLinear(M, h, 3 * h), BLinear(M, h, h), heads

    def forward(self, x, mask):
        M, B, N, h = x.shape
        q, k, v = self.q(x).view(M * B, N, 3, self.heads, h // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.reshape(M * B, 1, 1, N))
        return self.o(y.transpose(1, 2).reshape(M, B, N, h)) * mask[..., None]


class Net(nn.Module):
    def __init__(self, M, arch, depth, h, dropout, pe_dim=8, g_dim=3, head="mlp"):
        super().__init__()
        self.arch, self.head = arch, head
        self.p = float(dropout)
        self.pe_bn, self.inp = BNorm(M, pe_dim), BLinear(M, 2 + pe_dim, h)
        self.gin = nn.ModuleList(GIN(M, h) for _ in range(depth))
        self.bn = nn.ModuleList(BNorm(M, h) for _ in range(depth))
        if arch == "gps":
            self.att = nn.ModuleList(Attention(M, h) for _ in range(depth))
            self.bn2 = nn.ModuleList(BNorm(M, h) for _ in range(depth))
            self.bn3 = nn.ModuleList(BNorm(M, h) for _ in range(depth))
            self.f1 = nn.ModuleList(BLinear(M, h, 2 * h) for _ in range(depth))
            self.f2 = nn.ModuleList(BLinear(M, 2 * h, h) for _ in range(depth))
        # "threshold" head: logit = w * k + f(graph), i.e. compare k with a learned graph score.
        self.h1 = BLinear(M, 2 * h + (g_dim if head == "mlp" else g_dim - 2), h)
        self.h2, self.h3 = BLinear(M, h, h // 2), BLinear(M, h // 2, 1)
        self.wk = nn.Parameter(torch.zeros(M, 1, 1))

    def drop(self, x):
        return F.dropout(x, self.p, self.training)

    def forward(self, A, mask, pe, g):
        """g: [M, B, 5, g_dim] graph-level input per instance; columns 0,1 are k and k/n."""
        n = mask.sum(-1, keepdim=True).clamp(min=1).float()
        deg = A.sum(-1)
        x = torch.stack([mask.float(), deg / n], -1)
        x = self.inp(torch.cat([x, self.pe_bn(pe * mask[..., None], mask)], -1)) * mask[..., None]
        for i, gin in enumerate(self.gin):
            if self.arch == "gin":
                x = x + self.drop(F.relu(self.bn[i](gin(x, A, mask), mask)))
            else:
                a = self.bn[i](x + self.drop(gin(x, A, mask)), mask)
                b = self.bn2[i](x + self.drop(self.att[i](x, mask)), mask)
                x = a + b
                x = self.bn3[i](x + self.drop(self.f2[i](self.drop(F.relu(self.f1[i](x))))) * mask[..., None], mask)
        s = x.sum(2)
        pooled = torch.cat([s / n, s / 22.0], -1)[:, :, None].expand(-1, -1, g.shape[2], -1)
        t = torch.cat([pooled, g if self.head == "mlp" else g[..., 2:]], -1)
        t = self.drop(F.relu(self.h1(t)))
        y = self.h3(F.relu(self.h2(t)))[..., 0]
        return y + self.wk * g[..., 0] if self.head == "threshold" else y


class AdamW:
    """AdamW with one learning rate per model."""

    def __init__(self, params, lr, wd=1e-4, betas=(0.9, 0.999)):
        self.ps = list(params)
        self.m, self.v = ([torch.zeros_like(p) for p in self.ps] for _ in range(2))
        self.lr, self.wd, self.b, self.t = lr, wd, betas, 0
        self.shape = [(-1,) + (1,) * (p.dim() - 1) for p in self.ps]

    @torch.no_grad()
    def step(self, scale):
        self.t += 1
        b1, b2 = self.b
        gs = [torch.zeros_like(p) if p.grad is None else p.grad for p in self.ps]
        torch._foreach_lerp_(self.m, gs, 1 - b1)
        torch._foreach_mul_(self.v, b2)
        torch._foreach_addcmul_(self.v, gs, gs, 1 - b2)
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for p, m, v, s in zip(self.ps, self.m, self.v, self.shape):
            lr = (self.lr * scale).view(s)
            p.mul_(1 - lr * self.wd).sub_(lr * (m / c1) / ((v / c2).sqrt() + 1e-8))
            p.grad = None
