"""Part D: shared encoder and unseen problems. part_d.py [group ...]   groups: shared unseen cpu"""
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import engine as E
import sets as S
from nets import AdamW, BLinear, GraphNet, Head, PairNet
from part_b_defs import FAM, small_train

DEV, RUNS = E.DEV, E.RUNS
ENC = {"gin": dict(name="none", pe="none"), "pair": dict(name="fastmap", pe="fastmap", aug=1)}
BUDGETS, STEPS = (25, 50, 100, 335), 1650
HELD = {1: (2, 3), 2: (1, 3), 3: (1, 2), 4: (1, 2, 3)}  # held-out problem -> training problems of the encoder
sched = lambda s, n: min(1.0, s / (0.05 * n)) * 0.5 * (1 + math.cos(math.pi * s / n))


class Multi(nn.Module):
    """Shared encoder, one head for each of the problems 1 to 3."""

    def __init__(self, M, arch, depth, h=64):
        super().__init__()
        self.enc = PairNet(M, depth, h, 0.1, True, ["all"] * M) if arch == "pair" else GraphNet(M, arch, depth, h, 0.1, True)
        self.heads = nn.ModuleList(Head(M, self.enc.out, h, 0.1, True) for _ in range(3))


def scaler(bank, q, tr):
    """Mean and sd of (k, k/n, n) of problem q over the training graphs of each model."""
    return E.group_inputs(bank, torch.full((len(tr),), q, device=DEV), tr)


def g_in(bank, q, idx, sc):
    return (bank.g(torch.full((len(idx),), q, device=DEV), idx) - sc[0]) / sc[1]


def bce(z, bank, q, idx):
    m = bank.M[q, idx]
    return (F.binary_cross_entropy_with_logits(z, bank.Y[q, idx], reduction="none") * m).sum((1, 2)) / m.sum((1, 2))


def acc(z, bank, q, idx):
    m = bank.M[q, idx]
    return (((z > 0) == (bank.Y[q, idx] > 0.5)) * m).sum((1, 2)) / m.sum((1, 2))


def train_multi(bank, arch, jobs, seed, epochs=150):
    """jobs: train, lr, depth (equal), src (training problems)."""
    torch.manual_seed(seed)
    M, V = len(jobs), [ENC[arch]] * len(jobs)
    tr = torch.tensor(np.stack([j["train"] for j in jobs]), device=DEV)
    use = torch.tensor([[float(q in j["src"]) / len(j["src"]) for q in (1, 2, 3)] for j in jobs], device=DEV)
    sc = {q: scaler(bank, q, tr) for q in (1, 2, 3)}
    net = Multi(M, arch, jobs[0]["depth"]).to(DEV).train()
    opt = AdamW(net.parameters(), torch.tensor([j["lr"] for j in jobs], device=DEV))
    T, s, n = tr.shape[1], 0, epochs * math.ceil(tr.shape[1] / 32)
    for _ in range(epochs):
        order = torch.rand(M, T, device=DEV).argsort(1)
        for at in range(0, T, 32):
            idx = tr.gather(1, order[:, at:at + 32])
            z = net.enc(bank.adj[idx].float(), bank.mask[idx], bank.coords(V, idx, True))
            loss = sum((bce(net.heads[q - 1](z, g_in(bank, q, idx, sc[q])), bank, q, idx) * use[:, q - 1]) for q in (1, 2, 3))
            loss.sum().backward()
            s += 1
            opt.step(sched(s, n))
    net.eval()
    return net, sc


@torch.no_grad()
def encode(net, bank, arch, idx, draw=0):
    V, out = [ENC[arch]] * len(idx), []
    for at in range(0, idx.shape[1], 64):
        ix = idx[:, at:at + 64]
        out.append(net.enc(bank.adj[ix].float(), bank.mask[ix], bank.coords(V, ix, False, draw)))
    return torch.cat(out, 1)


def chunks(jobs, size, *keys):
    left = list(jobs)
    while left:
        part = [j for j in left if all(j[k] == left[0][k] for k in keys)][:size]
        ids = {id(j) for j in part}
        left = [j for j in left if id(j) not in ids]
        yield part


def fit_multi(bank, arch, srcs, seeds, train_of, inits, keep_encoder, tag, epochs=150):
    """Grid by CV on the training problems, then final networks. Yields (part, net, scalers) of the final networks."""
    grid, size, t = E.GRID[arch], E.chunk_size(arch, 25), time.time()
    file = RUNS / f"{tag}.cv.json"
    if file.exists():
        cv = json.loads(file.read_text())
    else:
        cv, jobs = {}, []
        for src in srcs:
            for s in seeds:
                fo = S.folds(train_of(s), s)
                m = min(len(a) for a, _ in fo)
                jobs += [dict(src=src, s=s, c=c, f=f, train=a[:m], val=b[: len(train_of(s)) - m - 1], **grid[c]) for c in range(4) for f, (a, b) in enumerate(fo)]
        for n, part in enumerate(chunks(jobs, size, "depth")):
            m = min(len(j["val"]) for j in part)
            net, sc = train_multi(bank, arch, [dict(j) for j in part], n, epochs)
            idx = torch.tensor(np.stack([j["val"][:m] for j in part]), device=DEV)
            with torch.no_grad():
                z = encode(net, bank, arch, idx)
                a = torch.stack([acc(net.heads[q - 1](z, g_in(bank, q, idx, sc[q])), bank, q, idx) for q in (1, 2, 3)], 1).cpu().numpy()
            for j, x in zip(part, a):
                cv.setdefault(f"{j['src']}|{j['s']}|{j['c']}", []).append(float(np.mean([x[q - 1] for q in j["src"]])))
            print(f"[{tag} cv] chunk {n} {time.time() - t:.0f}s", flush=True)
        file.write_text(json.dumps(cv))
    jobs = []
    for a, src in enumerate(srcs):
        for b, s in enumerate(seeds):
            c = max(range(4), key=lambda c: np.mean(cv[f"{src}|{s}|{c}"]))
            jobs += [dict(at=(a, b, i), src=src, s=s, train=train_of(s), **grid[c]) for i in range(inits)]
    for n, part in enumerate(chunks(jobs, size, "depth")):
        net, sc = train_multi(bank, arch, part, 500 + n, epochs)
        print(f"[{tag} final] {len(part)} encoders {time.time() - t:.0f}s", flush=True)
        yield part, net, sc


def shared(bank, epochs=150):
    for arch in ("gin", "pair"):
        for f in FAM:
            out = RUNS / f"D_shared_{f}_{arch}.npz"
            if out.exists():
                continue
            pred = np.zeros((1, 3, 10, 3, 1, bank.G, 5), np.float16)
            for part, net, sc in fit_multi(bank, arch, [(1, 2, 3)], S.SEEDS, small_train([f]), 3, False, out.stem, epochs):
                idx = torch.arange(bank.G, device=DEV)[None].expand(len(part), -1)
                z = encode(net, bank, arch, idx)
                for q in (1, 2, 3):
                    with torch.no_grad():
                        y = net.heads[q - 1](z, g_in(bank, q, idx, sc[q])).clamp(-6e4, 6e4).cpu().numpy()
                    for j, x in zip(part, y):
                        pred[0, q - 1, j["at"][1], j["at"][2], 0] = x
            np.savez_compressed(out, meta=json.dumps(dict(variants=["shared"], problems=S.PROBLEMS[1:], seeds=S.SEEDS)), pred_small=pred)


def fit_heads(bank, Z, jobs, seed, steps=STEPS):
    """New heads on frozen graph vectors. Z: list of [draws, G, dz] tensors; job: z (index in Z), problem, train, lr.
    A head trained on redrawn coordinates sees draws 1, 2, ...; the test uses draw 0."""
    torch.manual_seed(seed)
    M = len(jobs)
    zi = torch.tensor([j["z"] for j in jobs], device=DEV)
    p = torch.tensor([j["problem"] for j in jobs], device=DEV)
    tr = torch.tensor(np.stack([j["train"] for j in jobs]), device=DEV)
    mu, sd = E.group_inputs(bank, p, tr)
    D = Z.shape[1]
    x = Z[zi[:, None], 0, tr]
    zmu, zsd = x.mean(1, keepdim=True), x.std(1, keepdim=True).clamp(min=1e-5)
    head = Head(M, Z.shape[-1], 64, 0.1, True).to(DEV).train()
    opt = AdamW(head.parameters(), torch.tensor([j["lr"] for j in jobs], device=DEV))
    T, s = tr.shape[1], 0
    while s < steps:
        order = torch.rand(M, T, device=DEV).argsort(1)
        for at in range(0, T, 32):
            idx = tr.gather(1, order[:, at:at + 32])
            d = torch.randint(min(1, D - 1), D, idx.shape, device=DEV)
            y = head((Z[zi[:, None], d, idx] - zmu) / zsd, (bank.g(p, idx) - mu) / sd)
            km = bank.M[p[:, None], idx]
            loss = F.binary_cross_entropy_with_logits(y, bank.Y[p[:, None], idx], reduction="none")
            ((loss * km).sum((1, 2)) / km.sum((1, 2))).sum().backward()
            s += 1
            opt.step(sched(s, steps))
            if s == steps:
                break
    head.eval()

    @torch.no_grad()
    def f(idx):
        return head((Z[zi[:, None], 0, idx] - zmu) / zsd, (bank.g(p, idx) - mu) / sd)
    return f, p


def heads_cv(bank, Zs, cells, seeds, train_of, out_shape, tag):
    """cells: list of dict(at, s, problem, budget, options=[(z index, lr) x 4], final). Chooses the option by 3-fold CV
    inside the labelled graphs and returns predictions for all graphs."""
    pred = np.zeros(out_shape + (bank.G, 5), np.float16)
    for b in BUDGETS:
        cs = [c for c in cells if c["budget"] == b]
        jobs = []
        for c in cs:
            fo = S.folds(train_of(c["s"])[:b], c["s"])
            m, v = min(len(a) for a, _ in fo), min(len(x) for _, x in fo)
            jobs += [dict(cell=c, o=o, z=z, lr=lr, problem=c["problem"], train=a[:m], val=x[:v]) for o, (z, lr) in enumerate(c["options"]) for a, x in fo]
        sc = {}
        for n in range(0, len(jobs), 2000):
            part = jobs[n:n + 2000]
            f, p = fit_heads(bank, Zs, part, n)
            idx = torch.tensor(np.stack([j["val"] for j in part]), device=DEV)
            y, m = f(idx), bank.M[p[:, None], idx]
            a = (((y > 0) == (bank.Y[p[:, None], idx] > 0.5)) * m).sum((1, 2)) / m.sum((1, 2))
            for j, x in zip(part, a.tolist()):
                sc.setdefault((id(j["cell"]), j["o"]), []).append(x)
        final = []
        for c in cs:
            o = max(range(4), key=lambda o: np.mean(sc[id(c), o]))
            final.append(dict(cell=c, z=c["options"][o][0], lr=c["options"][o][1], problem=c["problem"], train=train_of(c["s"])[:b]))
        for n in range(0, len(final), 300):
            part = final[n:n + 300]
            f, _ = fit_heads(bank, Zs, part, 9000 + n)
            y = f(torch.arange(bank.G, device=DEV)[None].expand(len(part), -1)).clamp(-6e4, 6e4).cpu().numpy()
            for j, x in zip(part, y):
                pred[j["cell"]["at"]] = x
        print(f"[{tag}] budget {b} done", flush=True)
    return pred


def unseen(bank, epochs=150):
    seeds, held = S.SEEDS[:5], list(HELD)
    for arch in ("gin", "pair"):
        draws = range(9) if arch == "pair" else range(1)
        for f in FAM:
            tr, shape = small_train([f]), (4, 4, 5, 3)  # held-out problem, budget, seed, init
            out = RUNS / f"D_pre_{f}_{arch}.npz"
            if not out.exists():
                Z = [None] * (4 * 5 * 3)
                for part, net, _ in fit_multi(bank, arch, [HELD[h] for h in held], seeds, tr, 3, True, out.stem, epochs):
                    idx = torch.arange(bank.G, device=DEV)[None].expand(len(part), -1)
                    z = torch.stack([encode(net, bank, arch, idx, d) for d in draws], 1)
                    for j, x in zip(part, z):
                        a, b, i = j["at"]
                        Z[(a * 5 + b) * 3 + i] = x
                cells = [dict(at=(a, q, b, i), s=s, problem=h, budget=B, options=[((a * 5 + b) * 3 + i, lr) for lr in (5e-4, 1e-3, 2e-3, 4e-3)])
                         for a, h in enumerate(held) for q, B in enumerate(BUDGETS) for b, s in enumerate(seeds) for i in range(3)]
                np.savez_compressed(out, pred_small=heads_cv(bank, torch.stack(Z), cells, seeds, tr, shape, out.stem))
            out = RUNS / f"D_rand_{f}_{arch}.npz"
            if not out.exists():
                torch.manual_seed(77)
                Z = []
                for depth in [g["depth"] for g in E.GRID[arch]][::2]:
                    net = Multi(3, arch, depth).to(DEV).train()  # BatchNorm statistics from the training graphs, no training
                    idx = torch.tensor(tr(42), device=DEV)[None].expand(3, -1)
                    with torch.no_grad():
                        for _ in range(60):
                            ix = idx.gather(1, torch.rand(idx.shape, device=DEV).argsort(1)[:, :32])
                            net.enc(bank.adj[ix].float(), bank.mask[ix], bank.coords([ENC[arch]] * 3, ix, True))
                    net.eval()
                    idx = torch.arange(bank.G, device=DEV)[None].expand(3, -1)
                    Z.append(torch.stack([encode(net, bank, arch, idx, d) for d in draws], 1))
                Z = torch.cat(Z)  # depth 1: inits 0-2, depth 2: inits 3-5
                cells = [dict(at=(a, q, b, i), s=s, problem=h, budget=B, options=[(3 * d + i, lr) for d in (0, 1) for lr in (1e-3, 4e-3)])
                         for a, h in enumerate(held) for q, B in enumerate(BUDGETS) for b, s in enumerate(seeds) for i in range(3)]
                np.savez_compressed(out, pred_small=heads_cv(bank, Z, cells, seeds, tr, shape, out.stem))
            for q, B in enumerate(BUDGETS):
                E.run(f"D_scratch_{f}_{arch}_{B}", bank, dict(arch=arch, raw=True), [ENC[arch]], lambda s: tr(s)[:B], seeds, 3, [bank],
                      problems=(1, 2, 3, 4), steps=STEPS if epochs == 150 else 30)


def cpu():
    """FastMap + NN-Graph and the floor with few labels."""
    import part_b_cpu as C
    from joblib import Parallel, delayed
    for f in FAM:
        for m in ("nk_only", "fastmap"):
            out = RUNS / f"D_cpu_{f}_{m}.npz"
            if out.exists():
                continue
            jobs = [(B, s) for B in BUDGETS for s in S.SEEDS[:5]]
            r = Parallel(n_jobs=C.JOBS, batch_size=1)(delayed(C.cell)(m, "raw", False, "small", small_train([f])(s)[:B], [("small", np.arange(1500))], s, (1, 2, 3, 4)) for B, s in jobs)
            np.savez_compressed(out, cv=np.stack([x[0] for x in r]), pred_small=np.stack([x[1][0] for x in r]))  # [budget x seed, clf, problem, ...]
            print(out.stem, flush=True)


if __name__ == "__main__":
    for g in sys.argv[1:]:
        cpu() if g == "cpu" else {"shared": shared, "unseen": unseen}[g](E.Bank("small"))
