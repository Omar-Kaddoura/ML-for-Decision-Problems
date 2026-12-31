"""Part E: which graph of a pair has the larger optimum?
  part_e.py gpu swap|regular     scores of the learned networks -> runs/E_<set>_<method>.npz
  part_e.py cpu swap|regular     feature differences with the four classifiers -> runs/Ec_<set>_<method>.npz"""
import json
import math
import sys
import time
import warnings

import numpy as np

import sets as S

RUNS, SEEDS, STEPS, INITS = S.HERE / "runs", S.SEEDS[:5], 2500, 3
METHODS = {
    "pair_fastmap": ("pair", dict(pe="fastmap", aug=1)),
    "gin": ("gin", dict(pe="none")),
    "gin_rwse": ("gin", dict(pe="rwse")),
    "gps_rwse": ("gps", dict(pe="rwse")),
    "pair_node2vec": ("pair", dict(pe="node2vec", aug=1)),
    "pair_deepwalk": ("pair", dict(pe="deepwalk", aug=1)),
    "pair_shuffled": ("pair", dict(pe="fastmap", aug=1, shuffle=1)),
    "pair_edges": ("pair", dict(pe="none", use="edges")),
}
CPU = ["nng_fastmap", "nng_node2vec", "nng_deepwalk", "nng_shuffled", "graph2vec"]


def load(which):
    z, e = np.load(S.DATA / f"pairs_{which}.npz"), np.load(S.DATA / f"pairs_{which}_emb.npz")
    return {k: z[k] for k in z.files}, {k: e[k] for k in e.files}


def split(z, which, q, seed):
    """Pair indices (train, test, folds) of problem q; everything is split by source."""
    mine = np.nonzero(z["problem"] == q)[0]
    if which == "swap":
        tr, te = S.split(seed)
        tr, te = (np.concatenate([x + 500 * f for f in range(3)]) for x in (tr, te))
    else:
        src = np.random.default_rng(seed).permutation(np.unique(z["source"][mine]))
        te, tr = src[: len(src) * 33 // 100], src[len(src) * 33 // 100:]
    pick = lambda s: mine[np.isin(z["source"][mine], s)]
    assert not set(z["source"][pick(tr)]) & set(z["source"][pick(te)])
    return pick(tr), pick(te), [(pick(a), pick(b)) for a, b in S.folds(tr, seed)]


def gpu(which, methods, steps=STEPS, seeds=SEEDS, runs=RUNS):
    import torch
    import torch.nn.functional as F
    import engine as E
    from nets import AdamW, Net
    DEV, (z, e) = "cuda", load(which)
    t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=DEV)
    G = 2 * len(z["n"])

    class Pairs(E.Bank):
        def __init__(self):
            self.N, self.G, self.n = 25, G, t(np.repeat(z["n"], 2))
            self.adj = torch.as_tensor(z["adj"].reshape(G, 25, 25), device=DEV)
            self.mask = torch.arange(25, device=DEV)[None] < self.n[:, None]
            self.pe = {m: t(e[m]).transpose(0, 1) for m in ("fastmap", "node2vec", "deepwalk")} | {"rwse": t(e["rwse"])[None]}
            r = torch.rand(G, 25, device=DEV, generator=torch.Generator(DEV).manual_seed(5)) + ~self.mask
            self.perm = r.argsort(1)
    bank = Pairs()
    sign = t(np.sign(z["opt"][:, 0] - z["opt"][:, 1]))

    def scores(net, V, pi, training, draw=0):
        """pi [M,B] pair indices -> [M,B,2]"""
        ix = torch.stack([2 * pi, 2 * pi + 1], -1).flatten(1)
        g = ((bank.n[ix] - 21.5) / 2.5)[..., None, None].expand(-1, -1, 1, 3)
        return net(bank.adj[ix].float(), bank.mask[ix], bank.coords(V, ix, training, draw), g)[..., 0].view(*pi.shape, 2)

    def train(kind, V, jobs, seed):
        torch.manual_seed(seed)
        M, L = len(jobs), torch.tensor([len(j["train"]) for j in jobs], device=DEV)
        tr = np.zeros((M, int(L.max())), np.int64)
        for i, j in enumerate(jobs):
            tr[i, : len(j["train"])] = j["train"]
        tr = torch.tensor(tr, device=DEV)
        net = Net(M, dict(kind, depth=jobs[0]["depth"]), [v.get("use", "all") for v in V]).to(DEV).train()
        opt = AdamW(net.parameters(), torch.tensor([j["lr"] for j in jobs], device=DEV))
        for s in range(1, steps + 1):
            pi = tr.gather(1, (torch.rand(M, 32, device=DEV) * L[:, None]).long())
            d = scores(net, V, pi, True)
            F.softplus(-(d[..., 0] - d[..., 1]) * sign[pi]).mean(1).sum().backward()
            opt.step(min(1.0, s / (0.05 * steps)) * 0.5 * (1 + math.cos(math.pi * s / steps)))
        return net.eval()

    @torch.no_grad()
    def predict(net, V, pi, draw=0):
        return torch.cat([scores(net, V, pi[:, a:a + 64], False, draw) for a in range(0, pi.shape[1], 64)], 1)

    qs = [q for q in range(3) if (z["problem"] == q).sum() >= 150]
    for name in methods:
        out = runs / f"E_{which}_{name}.npz"
        if out.exists():
            continue
        t0, (arch, v) = time.time(), METHODS[name]
        kind, size = dict(arch=arch, raw=True, reg=True), E.chunk_size(arch, 25) // 2
        jobs = [dict(q=q, s=s, c=c, train=a, val=b, **E.GRID[arch][c]) for c in range(4) for q in qs for s in seeds for a, b in split(z, which, q, s)[2]]
        cv = {}
        for at, part in enumerate(chunks(jobs, size)):
            V = [dict(v)] * len(part)
            net = train(kind, V, part, at)
            m = max(len(j["val"]) for j in part)
            pi = torch.tensor(np.stack([np.resize(j["val"], m) for j in part]), device=DEV)
            ok = correct(predict(net, V, pi).cpu().numpy(), np.sign(sign[pi].cpu().numpy()))
            for j, x in zip(part, ok):
                cv.setdefault((j["q"], j["s"], j["c"]), []).append(x[: len(j["val"])].mean())
            print(f"[{which} {name}] cv chunk {at}, {len(part)} models {time.time() - t0:.0f}s", flush=True)
        final = []
        for a, q in enumerate(qs):
            for b, s in enumerate(seeds):
                c = max(range(4), key=lambda c: np.mean(cv[q, s, c]))
                final += [dict(at=(a, b, i), train=split(z, which, q, s)[0], **E.GRID[arch][c]) for i in range(INITS)]
        pred = np.zeros((len(qs), len(seeds), INITS, 2, len(z["n"]), 2), np.float32)
        for at, part in enumerate(chunks(final, size)):
            V = [dict(v)] * len(part)
            net = train(kind, V, part, 700 + at)
            pi = torch.arange(len(z["n"]), device=DEV)[None].expand(len(part), -1)
            for d in (0, 1) if v["pe"] in ("fastmap", "node2vec", "deepwalk") else (0,):
                for j, x in zip(part, predict(net, V, pi, d).cpu().numpy()):
                    pred[(*j["at"], d)] = x
        np.savez_compressed(out, pred=pred, problems=qs, cv=json.dumps({f"{k}": [float(y) for y in x] for k, x in cv.items()}))
        print(f"[{which} {name}] done {time.time() - t0:.0f}s", flush=True)


def chunks(jobs, size):
    for d in sorted({j["depth"] for j in jobs}):
        part = [j for j in jobs if j["depth"] == d]
        yield from (part[i:i + size] for i in range(0, len(part), size))


def correct(s, sign):
    """s [..., pairs, 2]; equal scores (below 1e-5 of the spread) count as half."""
    d = s[..., 0] - s[..., 1]
    tie = np.abs(d) < 1e-5 * np.maximum(s.std(axis=(-1, -2)), 1e-12)[..., None]
    return np.where(tie, 0.5, np.sign(d) == sign)


def cpu_cell(which, m, q, seed):
    warnings.filterwarnings("ignore")
    z, e = load(which)
    tr, te, fo = split(z, which, q, seed)
    y = np.where(z["opt"][:, 0] > z["opt"][:, 1], "Yes", "No")
    fit = lambda c, X, t: S.P.classifier_from_name(c, seed).fit(np.vstack([X[t], -X[t]]), np.concatenate([y[t], np.where(y[t] == "Yes", "No", "Yes")]))

    def diff(train, test):
        if m != "graph2vec":
            f = e[m].reshape(-1, 2, *e[m].shape[1:])
            return f[:, 0, 0] - f[:, 1, 0]
        d = {str(i): e["wl"][i].split() for p in np.concatenate([train, test]) for i in (2 * p, 2 * p + 1)}
        k = lambda t: [str(i) for p in t for i in (2 * p, 2 * p + 1)]
        v, X = S.lib.g2v_vectors(d, k(train), k(test), seed), np.zeros((len(y), 8))
        for p in np.concatenate([train, test]):
            X[p] = v[str(2 * p)] - v[str(2 * p + 1)]
        return X
    cv = np.zeros(4)
    for a, b in fo:
        X = diff(a, b)
        cv += [np.mean(fit(c, X, a).predict(X[b]) == y[b]) / 3 for c in S.lib.CLFS]
    X, ok = diff(tr, te), np.full((4, len(y)), np.nan, np.float32)
    for i, c in enumerate(S.lib.CLFS):
        ok[i, te] = fit(c, X, tr).predict(X[te]) == y[te]
    return cv, ok


def cpu(which, seeds=SEEDS, runs=RUNS):
    z = np.load(S.DATA / f"pairs_{which}.npz")
    qs = [q for q in range(3) if (z["problem"] == q).sum() >= 150]
    for m in CPU:
        out, t = runs / f"Ec_{which}_{m}.npz", time.time()
        if not out.exists():
            r = S.par(cpu_cell, [(which, m, q, s) for q in qs for s in seeds])
            shape = (len(qs), len(seeds))
            np.savez_compressed(out, cv=np.stack([x[0] for x in r]).reshape(*shape, 4), correct=np.stack([x[1] for x in r]).reshape(*shape, 4, -1), problems=qs)
            print(out.stem, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    for w in sys.argv[2:]:
        gpu(w, METHODS) if sys.argv[1] == "gpu" else cpu(w)
