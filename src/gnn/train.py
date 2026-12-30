"""Experiments A and B: GIN and a GraphGPS-style transformer with different node encodings.

  python src/gnn/train.py --arch gin          (or gps)
  python src/gnn/train.py --arch gin --pilot  (seed 42, inner folds only, never prints test)

Protocol, identical for every variant:
  1. for each outer seed, 3-fold CV on the training graphs scores every grid config
  2. per (variant, seed) the config with the best CV accuracy over the four problems wins
  3. that config is retrained on all training graphs from 5 initialisations; the reported
     accuracy for a seed is the mean of the 5 test accuracies (not an ensemble)
"""
import argparse
import itertools
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import data as D
from model import AdamW, Net

DEV = "cuda" if torch.cuda.is_available() else "cpu"
VARIANTS = ["none", "random", "lappe", "rwse", "fastmap", "fastmap_aug", "none+stats"]
# A pilot on seed 42's first inner fold (results/pilot_*.txt) showed a plateau by 150 epochs
# and no effect of dropout 0 vs 0.3, so dropout is fixed and depth x learning rate is searched.
GRID = [dict(depth=d, lr=lr, dropout=0.1) for d, lr in itertools.product((2, 4), (1e-3, 4e-3))]
HID, BATCH, EPOCHS, FOLDS, INITS = 64, 32, 150, 3, 5


class Bank:
    """The whole dataset on the GPU."""

    def __init__(self):
        ds = D.load_dataset()
        t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=DEV)
        self.adj, self.n = t(ds["adj"]), t(ds["n"])
        self.mask = torch.arange(D.NMAX, device=DEV)[None] < self.n[:, None]
        self.K, self.Y, self.Km = t(ds["K"]), t(ds["Y"]), t(ds["Kmask"])
        pe, stats = D.cached_inputs(ds)
        self.pe, self.stats = {k: t(v) for k, v in pe.items()}, t(stats)

    def raw_g(self, p, idx):
        k, n = self.K[p[:, None], idx], self.n[idx][..., None].expand(-1, -1, 5)
        st = self.stats[idx][:, :, None].expand(-1, -1, 5, -1)
        return torch.cat([torch.stack([k, k / n, n], -1), st], -1)


def make_pe(bank, variants, idx, training, draw=0):
    """[M, B, 25, 8]. Random features are resampled every step, LapPE signs are flipped
    every step, fastmap_aug picks one of 16 FastMap draws; all others are fixed."""
    M, B = idx.shape
    out = torch.zeros(M, B, D.NMAX, D.DIM, device=DEV)
    for v in sorted(set(variants)):
        m = torch.tensor([i for i, u in enumerate(variants) if u == v], device=DEV)
        ix = idx[m]
        if v == "random":
            out[m] = torch.randn(len(m), B, D.NMAX, D.DIM, device=DEV) * bank.mask[ix][..., None]
        elif v == "lappe":
            x = bank.pe["lappe"][0][ix]
            if training:
                x = x * (torch.randint(0, 2, (len(m), B, 1, D.DIM), device=DEV) * 2 - 1)
            out[m] = x
        elif v == "rwse":
            out[m] = bank.pe["rwse"][0][ix]
        elif v == "fastmap":
            out[m] = bank.pe["fastmap"][draw][ix]
        elif v == "fastmap_aug":
            r = torch.randint(1, D.N_DRAWS + 1, ix.shape, device=DEV) if training else torch.full_like(ix, draw)
            out[m] = bank.pe["fastmap"][r, ix]
    return out


def run_group(bank, jobs, arch, depth, head, epochs, seed, curve=None, draws=(0,)):
    """Train len(jobs) independent models. A job has variant, problem, lr, dropout, train, test."""
    torch.manual_seed(seed)
    M = len(jobs)
    variants = [j["variant"] for j in jobs]
    p = torch.tensor([j["problem"] for j in jobs], device=DEV)
    tr = torch.tensor(np.stack([j["train"] for j in jobs]), device=DEV)
    te = torch.tensor(np.stack([j["test"] for j in jobs]), device=DEV)
    # graph-level inputs standardised with training-graph statistics, as in the sklearn baselines
    g_all, w = bank.raw_g(p, tr), bank.Km[p[:, None], tr][..., None]
    mu = (g_all * w).sum((1, 2), keepdim=True) / w.sum((1, 2), keepdim=True)
    sd = (((g_all - mu) ** 2 * w).sum((1, 2), keepdim=True) / w.sum((1, 2), keepdim=True)).sqrt().clamp(min=1e-6)
    use = torch.ones(M, 1, 1, g_all.shape[-1], device=DEV)
    use[[i for i, v in enumerate(variants) if v != "none+stats"], ..., 3:] = 0
    g_of = lambda idx: (bank.raw_g(p, idx) - mu) / sd * use

    net = Net(M, arch, depth, HID, jobs[0]["dropout"], g_dim=g_all.shape[-1], head=head).to(DEV)
    opt = AdamW(net.parameters(), torch.tensor([j["lr"] for j in jobs], device=DEV))
    T = tr.shape[1]
    steps = epochs * math.ceil(T / BATCH)

    def evaluate(draw=0):
        net.eval()
        with torch.no_grad():
            z = net(bank.adj[te], bank.mask[te], make_pe(bank, variants, te, False, draw), g_of(te))
        return z.float()

    def acc(z):
        ok, km = (z > 0) == (bank.Y[p[:, None], te] > 0.5), bank.Km[p[:, None], te]
        return ((ok * km).sum((1, 2)) / km.sum((1, 2))).cpu().numpy()

    s = 0
    for ep in range(epochs):
        net.train()
        order = torch.rand(M, T, device=DEV).argsort(1)
        for at in range(0, T, BATCH):
            idx = tr.gather(1, order[:, at : at + BATCH])
            z = net(bank.adj[idx], bank.mask[idx], make_pe(bank, variants, idx, True), g_of(idx))
            km = bank.Km[p[:, None], idx]
            loss = F.binary_cross_entropy_with_logits(z.float(), bank.Y[p[:, None], idx], reduction="none")
            ((loss * km).sum((1, 2)) / km.sum((1, 2))).sum().backward()
            s += 1
            opt.step(min(1.0, s / (0.05 * steps)) * 0.5 * (1 + math.cos(math.pi * s / steps)))
        if curve is not None and (ep + 1) % 25 == 0:
            curve.append((ep + 1, acc(evaluate())))
    zs = [evaluate(d) for d in draws]
    return [acc(z) for z in zs], [z.cpu().numpy() for z in zs]


def run_all(bank, jobs, arch, head, epochs, chunk, draws=(0,), tag=""):
    """Group jobs by depth and training-set size, train in chunks, return accuracies in job order."""
    res = [None] * len(jobs)
    groups = {}
    for i, j in enumerate(jobs):
        groups.setdefault((j["depth"], j["dropout"], len(j["train"]), len(j["test"])), []).append(i)
    t0, done = time.time(), 0
    for (depth, *_), ids in groups.items():
        for c in range(0, len(ids), chunk):
            part = ids[c : c + chunk]
            accs, zs = run_group(bank, [jobs[i] for i in part], arch, depth, head, epochs, 7 * c + depth, draws=draws)
            for r, i in enumerate(part):
                res[i] = ([float(a[r]) for a in accs], [z[r] for z in zs])
            done += len(part)
            print(f"[{tag}] {done}/{len(jobs)} models, {time.time() - t0:.0f}s, "
                  f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["gin", "gps"], default="gin")
    ap.add_argument("--head", choices=["mlp", "threshold"], default="mlp")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--chunk", type=int, default=560)
    ap.add_argument("--suffix", default="", help="appended to output names, for smoke tests")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    bank = Bank()

    if a.pilot:
        fold = D.inner_folds(42)[0]
        for depth in (2, 4):
            jobs = [dict(variant=v, problem=p, train=fold[0], test=fold[1], **c)
                    for c in GRID if c["depth"] == depth for v in ("none", "fastmap", "rwse") for p in range(4)]
            curve, t0 = [], time.time()
            run_group(bank, jobs, a.arch, depth, a.head, a.epochs, 0, curve)
            print(f"{a.arch} depth {depth}: {len(jobs)} models x {a.epochs} epochs in {time.time() - t0:.0f}s")
            for ep, acc in curve:
                print(f"  epoch {ep}: inner-val acc per config", acc.reshape(len(jobs) // 12, -1).mean(1).round(3))
        return

    jobs = [dict(variant=v, problem=p, seed=s, cfg=c, train=f[0], test=f[1], **GRID[c])
            for c in range(len(GRID)) for v in a.variants for p in range(4) for s in D.SEEDS for f in D.inner_folds(s, FOLDS)]
    name = f"{a.arch}_{a.head}{a.suffix}"
    cv_file = D.RESULTS / f"{name}_cvcache.json"  # accuracies in job order, so a crash later loses nothing
    settings = json.loads(json.dumps([a.epochs, HID, BATCH, FOLDS, GRID, a.variants]))
    saved = json.loads(cv_file.read_text()) if cv_file.exists() else {}
    if saved.get("settings") != settings:
        res = run_all(bank, jobs, a.arch, a.head, a.epochs, a.chunk, tag=f"{a.arch} cv")
        saved = {"settings": settings, "acc": [r[0][0] for r in res]}
        cv_file.write_text(json.dumps(saved))
    cv = {}
    for j, r in zip(jobs, saved["acc"]):
        cv.setdefault((j["variant"], j["seed"], j["cfg"]), {}).setdefault(j["problem"], []).append(r)
    score = {k: float(np.mean([np.mean(x) for x in d.values()])) for k, d in cv.items()}
    best = {(v, s): max(range(len(GRID)), key=lambda c: score[v, s, c]) for v in a.variants for s in D.SEEDS}

    final = []
    for (v, s), c in best.items():
        tr, te = D.split(s)
        final += [dict(variant=v, problem=p, seed=s, cfg=c, init=i, train=tr, test=te, **GRID[c])
                  for p in range(4) for i in range(INITS)]
    runs, logits = {}, {}
    for j, (accs, zs) in zip(final, run_all(bank, final, a.arch, a.head, a.epochs, a.chunk, draws=(0, 1, 2),
                                            tag=f"{a.arch} final")):
        v, s, c, p = j["variant"], j["seed"], j["cfg"], j["problem"]
        runs.setdefault((v, p, s, c), []).append(accs)
        logits[f"{v}|{D.PROBLEMS[p]}|{s}|{j['init']}"] = np.stack(zs)
    rows = []
    for (v, p, s, c), x in runs.items():
        x = np.array(x)  # [init, FastMap draw]
        rows.append(dict(variant=v, problem=D.PROBLEMS[p], seed=s, config=GRID[c], test=float(x[:, 0].mean()),
                         test_per_init=x[:, 0].tolist(), test_other_fastmap_draws=x[:, 1:].mean(0).tolist(),
                         cv=float(np.mean(cv[v, s, c][p]))))
    out = {"arch": a.arch, "head": a.head, "epochs": a.epochs, "batch_graphs": BATCH, "hidden": HID, "inner_folds": FOLDS, "inits": INITS, "grid": GRID,
           "runs": rows, "cv_scores": [dict(variant=k[0], seed=k[1], config=GRID[k[2]], cv=x) for k, x in score.items()]}
    (D.RESULTS / f"{name}_raw.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(D.RESULTS / f"{name}_test_logits.npz", **logits)


if __name__ == "__main__":
    main()
