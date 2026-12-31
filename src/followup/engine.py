"""Training protocol of all learned models in parts B, C and D.

For each (variant, split): 3-fold CV on the training graphs scores the 4 configurations of the grid (mean over the
problems); the best one is retrained on all training graphs from several initialisations. Predictions of the retrained
models on every evaluation set are saved; nothing is ever chosen from them.
Variant: dict(name, pe none|rwse|fastmap|node2vec|deepwalk, aug redraw during training, shuffle coordinates among
vertices, use all|coords|edges (pair readout only))."""
import itertools
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import sets as S
from nets import AdamW, Net

DEV = "cuda"
RUNS = S.HERE / "runs"
GRID = {a: [dict(depth=d, lr=lr) for d, lr in itertools.product(ds, (1e-3, 4e-3))]
        for a, ds in (("gin", (2, 4)), ("gps", (2, 4)), ("pair", (2, 3)))}
EPOCHS, BATCH = 150, 32
torch.backends.cuda.matmul.allow_tf32 = True


class Bank:
    """One dataset on the GPU."""

    def __init__(self, name):
        s = S.load(name)
        t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=DEV)
        self.name, self.N, self.G = name, s["adj"].shape[1], len(s["n"])
        self.adj = torch.as_tensor(s["adj"].astype(np.int8), device=DEV)
        self.n = t(s["n"])
        self.mask = torch.arange(self.N, device=DEV)[None] < self.n[:, None]
        self.K, self.Y, self.M, self.opt = t(s["K"]), t(s["Y"]), t(s["M"]), t(s["opt"]).T
        self.pe = {m: t(s[m]) for m in ("rwse", "fastmap", "node2vec", "deepwalk") if m in s}
        r = torch.rand(self.G, self.N, device=DEV, generator=torch.Generator(DEV).manual_seed(5)) + ~self.mask
        self.perm = r.argsort(1)  # one fixed shuffle of the vertices per graph, padding stays last

    def g(self, p, idx):
        """[M, B, 5, 3]: k, k/n, n."""
        k, n = self.K[p[:, None], idx], self.n[idx][..., None].expand(-1, -1, 5)
        return torch.stack([k, k / n, n], -1)

    def coords(self, variants, idx, training, draw=0):
        out = torch.zeros(*idx.shape, self.N, 8, device=DEV)
        keys = [(v["pe"], bool(v.get("aug")), bool(v.get("shuffle"))) for v in variants]
        for key in sorted(set(keys)):
            pe, aug, shuffle = key
            if pe == "none":
                continue
            m = torch.tensor([i for i, k in enumerate(keys) if k == key], device=DEV)
            ix, src = idx[m], self.pe[pe]
            if training and aug:
                x = src[torch.randint(1, len(src), ix.shape, device=DEV), ix]
            else:
                x = src[draw][ix]
            if shuffle:
                pm = (torch.rand(ix.shape + (self.N,), device=DEV) + ~self.mask[ix]).argsort(-1) if training and aug else self.perm[ix]
                x = x.gather(2, pm[..., None].expand_as(x))
            out[m] = x
        return out


def chunk_size(arch, N):
    per = {"gin": 1.2, "gps": 5.0, "pair": 16.0}[arch]
    size = N * per * (N / 25 if arch == "pair" else max(1, (N / 100)))
    return max(4, min(560, int(16000 / size)))


def group_inputs(bank, p, tr):
    g, w = bank.g(p, tr), bank.M[p[:, None], tr][..., None]
    c = w.sum((1, 2), keepdim=True)
    mu = (g * w).sum((1, 2), keepdim=True) / c
    sd = (((g - mu) ** 2 * w).sum((1, 2), keepdim=True) / c).sqrt().clamp(min=1e-3)
    return mu, sd


def train(bank, jobs, kind, seed, epochs=EPOCHS, steps=None):
    """Train len(jobs) independent models. job: variant, problem, lr, train. Returns the network and its scalers."""
    torch.manual_seed(seed)
    M, reg = len(jobs), kind.get("reg", False)
    V = [j["variant"] for j in jobs]
    p = torch.tensor([j["problem"] for j in jobs], device=DEV)
    tr = torch.tensor(np.stack([j["train"] for j in jobs]), device=DEV)
    mu, sd = group_inputs(bank, p, tr)
    ratio = bank.opt / bank.n
    ty = ratio[p[:, None], tr]
    ymu, ysd = ty.mean(1, keepdim=True), ty.std(1, keepdim=True).clamp(min=1e-6)
    net = Net(M, kind, [v.get("use", "all") for v in V]).to(DEV).train()
    opt = AdamW(net.parameters(), torch.tensor([j["lr"] for j in jobs], device=DEV))
    T, s = tr.shape[1], 0
    if steps:
        epochs = math.ceil(steps / math.ceil(T / BATCH))
    steps = steps or epochs * math.ceil(T / BATCH)
    for _ in range(epochs):
        order = torch.rand(M, T, device=DEV).argsort(1)
        for at in range(0, T, BATCH):
            idx = tr.gather(1, order[:, at:at + BATCH])
            z = net(bank.adj[idx].float(), bank.mask[idx], bank.coords(V, idx, True), (bank.g(p, idx) - mu) / sd)
            if reg:
                loss = ((z[..., 0] - (ratio[p[:, None], idx] - ymu) / ysd) ** 2).mean(1)
            else:
                km = bank.M[p[:, None], idx]
                loss = F.binary_cross_entropy_with_logits(z, bank.Y[p[:, None], idx], reduction="none")
                loss = (loss * km).sum((1, 2)) / km.sum((1, 2))
            loss.sum().backward()
            s += 1
            opt.step(min(1.0, s / (0.05 * steps)) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    net.eval()
    return net, dict(V=V, p=p, mu=mu, sd=sd, ymu=ymu, ysd=ysd, reg=reg, arch=kind["arch"])


@torch.no_grad()
def predict(net, sc, bank, idx, draw=0):
    """idx [M, E] graph indices -> logits [M, E, 5], or predicted opt/n [M, E, 1]."""
    M, E = idx.shape
    cost = bank.N ** 2 * (64 * 4 if sc["arch"] == "pair" else 16) + bank.N * 64 * 4 * 6
    B, out = max(1, min(E, int(3e9 / (cost * M)))), []
    for at in range(0, E, B):
        ix = idx[:, at:at + B]
        out.append(net(bank.adj[ix].float(), bank.mask[ix], bank.coords(sc["V"], ix, False, draw), (bank.g(sc["p"], ix) - sc["mu"]) / sc["sd"]))
    z = torch.cat(out, 1)
    return z * sc["ysd"][..., None] + sc["ymu"][..., None] if sc["reg"] else z


def score(z, sc, bank, idx):
    """Accuracy, or minus the squared error in units of the training variance."""
    p = sc["p"][:, None]
    if sc["reg"]:
        return -(((z[..., 0] - (bank.opt / bank.n)[p, idx]) / sc["ysd"]) ** 2).mean(1)
    m = bank.M[p, idx]
    return (((z > 0) == (bank.Y[p, idx] > 0.5)) * m).sum((1, 2)) / m.sum((1, 2))


def run(tag, bank, kind, variants, train_of, seeds, inits, evals, problems=(1, 2, 3), epochs=EPOCHS, draws=(0,), steps=None):
    """evals: list of banks, always predicted completely (draws after the first only for the small graphs). Writes runs/<tag>.npz with pred_<bank> [variant, problem,
    seed, init, draw, graph, 5 or 1] and runs/<tag>.json with the chosen configurations."""
    out = RUNS / f"{tag}.npz"
    if out.exists():
        return print(tag, "exists", flush=True)
    RUNS.mkdir(exist_ok=True)
    t0, arch, grid = time.time(), kind["arch"], GRID[kind["arch"]]
    size = chunk_size(arch, bank.N)
    cvf, cv = RUNS / f"{tag}.cv.json", {}
    if cvf.exists():
        cv = json.loads(cvf.read_text())
    todo = [dict(key=f"{v['name']}|{s}|{c}|{p}|{f}", variant=v, problem=p, train=tv[0], val=tv[1], **grid[c])
            for c in range(len(grid)) for v in variants for s in seeds for p in problems
            for f, tv in enumerate(S.folds(train_of(s), s))]
    m = min(len(j["train"]) for j in todo)  # fold sizes differ by one graph
    todo = [j for j in todo if j["key"] not in cv]
    total = len(todo)
    while todo:
        part = [j for j in todo if j["depth"] == todo[0]["depth"] and len(j["val"]) == len(todo[0]["val"])][:size]
        net, sc = train(bank, [dict(j, train=j["train"][:m]) for j in part], dict(kind, depth=part[0]["depth"]), len(cv) + 1, epochs, steps)
        idx = torch.tensor(np.stack([j["val"] for j in part]), device=DEV)
        for j, a in zip(part, score(predict(net, sc, bank, idx), sc, bank, idx).tolist()):
            cv[j["key"]] = a
        cvf.write_text(json.dumps(cv))
        done = {j["key"] for j in part}
        todo = [j for j in todo if j["key"] not in done]
        print(f"[{tag} cv] {total - len(todo)}/{total} {time.time() - t0:.0f}s", flush=True)
    best = {(v["name"], s): max(range(len(grid)), key=lambda c: np.mean([cv[f"{v['name']}|{s}|{c}|{p}|{f}"] for p in problems for f in range(3)]))
            for v in variants for s in seeds}
    jobs = [dict(at=(a, b, c, i), variant=v, problem=p, train=train_of(s), **grid[best[v["name"], s]])
            for a, v in enumerate(variants) for b, p in enumerate(problems) for c, s in enumerate(seeds) for i in range(inits)]
    Q = 1 if kind.get("reg") else 5
    pred = {e.name: np.zeros((len(variants), len(problems), len(seeds), inits, len(draws) if e.N <= 25 else 1, e.G, Q), np.float16 if Q == 5 else np.float32) for e in evals}
    for depth in sorted({j["depth"] for j in jobs}):
        ids = [j for j in jobs if j["depth"] == depth]
        for c in range(0, len(ids), size):
            part = ids[c:c + size]
            net, sc = train(bank, part, dict(kind, depth=depth), 100_000 + 7 * c + depth, epochs, steps)
            for e in evals:
                idx = torch.arange(e.G, device=DEV)[None].expand(len(part), -1)
                for d, dr in enumerate(draws if e.N <= 25 else draws[:1]):
                    z = predict(net, sc, e, idx, dr).clamp(-6e4, 6e4).cpu().numpy()
                    for j, x in zip(part, z):
                        pred[e.name][j["at"][:4] + (d,)] = x
        print(f"[{tag} final] depth {depth}: {len(ids)} models {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    meta = dict(variants=[v["name"] for v in variants], problems=[(S.PROBLEMS + ["max_cut"])[p] for p in problems], seeds=list(seeds),
                config={f"{v}|{s}": grid[c] for (v, s), c in best.items()}, kind=kind, seconds=time.time() - t0)
    tmp = out.with_name(tag + ".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta), **{"pred_" + k: v for k, v in pred.items()})
    tmp.replace(out)
    (RUNS / f"{tag}.json").write_text(json.dumps(meta, indent=1))
