"""GRU over the nearest-neighbour walk. Run with system python3 (has torch).
Variants:
  walk_coords      : coords in walk order
  shuffled_coords  : same points, random order (does order matter?)
  walk_full        : coords + step length + hop-is-real-edge flag, walk order
Head sees GRU summary + [n, k, k/n]. Same graph-level splits/seeds as baseline."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(int(os.environ.get("GRU_THREADS", "8")))
D = Path(os.environ.get("GRU_OUT", Path(__file__).resolve().parent))
z = np.load(D / "data.npz")
seq, lengths = z["seq"], z["lengths"]
inst_g, inst_prob, inst_k, inst_n, inst_y = z["inst_g"], z["inst_prob"], z["inst_k"], z["inst_n"], z["inst_y"]
test_mask, SEEDS = z["test_mask"], z["seeds"].tolist()
PROBLEMS = ["vertex_cover", "independent_set", "dominating_set", "clique"]
DIM = 8
G, T, F = seq.shape
VARIANTS = sys.argv[1:] or ["walk_coords", "shuffled_coords", "walk_full"]


def make_seq(variant, rng):
    s = seq.copy()
    if variant == "walk_coords":
        return s[:, :, :DIM]
    if variant == "walk_full":
        return s
    if variant == "shuffled_coords":
        out = np.zeros((G, T, DIM), dtype=np.float32)
        for g in range(G):
            n = lengths[g]
            out[g, :n] = s[g, rng.permutation(n), :DIM]
        return out
    raise ValueError(variant)


class Net(nn.Module):
    def __init__(self, f_in, hidden=64):
        super().__init__()
        self.gru = nn.GRU(f_in, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden + 3, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, x, lens, scal):
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)                      # h: (2, B, H)
        h = torch.cat([h[0], h[1]], dim=1)
        return self.head(torch.cat([h, scal], dim=1)).squeeze(1)


def run(variant, seed, pi):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = make_seq(variant, np.random.default_rng(1000 + seed))
    m = inst_prob == pi
    tr_all = np.where(m & ~test_mask[SEEDS.index(seed)])[0]
    te = np.where(m & test_mask[SEEDS.index(seed)])[0]
    # validation = 15% of training graphs, for early stopping
    tr_graphs = np.unique(inst_g[tr_all])
    rng.shuffle(tr_graphs)
    val_graphs = set(tr_graphs[: max(1, int(0.15 * len(tr_graphs)))].tolist())
    va = np.array([i for i in tr_all if inst_g[i] in val_graphs])
    tr = np.array([i for i in tr_all if inst_g[i] not in val_graphs])

    # standardize step features using training graphs' valid steps
    tg = np.unique(inst_g[tr])
    valid = np.concatenate([X[g, : lengths[g]] for g in tg])
    mu, sd = valid.mean(0), valid.std(0) + 1e-6
    Xs = np.zeros_like(X)
    for g in range(G):
        Xs[g, : lengths[g]] = (X[g, : lengths[g]] - mu) / sd
    scal = np.stack([inst_n / 25.0, inst_k / 25.0, inst_k / inst_n], 1).astype(np.float32)
    s_mu, s_sd = scal[tr].mean(0), scal[tr].std(0) + 1e-6
    scal = (scal - s_mu) / s_sd

    Xt, Lt = torch.tensor(Xs), torch.tensor(lengths)
    St, Yt, Gt = torch.tensor(scal), torch.tensor(inst_y, dtype=torch.float32), torch.tensor(inst_g)

    def batch(idx):
        idx = torch.tensor(idx)
        g = Gt[idx]
        return Xt[g], Lt[g], St[idx], Yt[idx]

    def acc(idx):
        net.eval()
        with torch.no_grad():
            x, l, s, y = batch(idx)
            return float(((net(x, l, s) > 0).float() == y).float().mean())

    net = Net(Xs.shape[2])
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
    pos = inst_y[tr].mean()
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, dtype=torch.float32))
    best, best_state, patience = -1, None, 0
    for epoch in range(200):
        net.train()
        perm = rng.permutation(tr)
        for b in range(0, len(perm), 128):
            x, l, s, y = batch(perm[b : b + 128])
            opt.zero_grad()
            lossf(net(x, l, s), y).backward()
            opt.step()
        v = acc(va)
        if v > best:
            best, best_state, patience = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 25:
                break
    net.load_state_dict(best_state)
    return acc(te), epoch


results = {}
base = json.loads((D / "baseline.json").read_text())
for variant in VARIANTS:
    t0 = time.time()
    for seed in SEEDS:
        for pi, prob in enumerate(PROBLEMS):
            a, ep = run(variant, seed, pi)
            results[f"{variant}|{seed}|{prob}"] = a
            print(f"{variant:16s} seed {seed} {prob:16s} acc {a:.4f} (stopped ep {ep})", flush=True)
    print(f"== {variant}: mean {np.mean([v for k, v in results.items() if k.startswith(variant + '|')]):.4f}  ({time.time()-t0:.0f}s)", flush=True)

out = D / ("gru_results_" + "_".join(VARIANTS) + ".json")
out.write_text(json.dumps(results, indent=1))
print("\nper problem (mean over seeds):")
print(f"{'':18s}" + "".join(f"{p[:14]:>16s}" for p in PROBLEMS) + f"{'ALL':>10s}")
rowsets = {f"fastmap_only {c[:6]}": c for c in ["random_forest", "svm_rbf", "logistic_regression"]}
for label, c in rowsets.items():
    vals = [np.mean([base[f"{c}|{s}|{p}"] for s in SEEDS]) for p in PROBLEMS]
    print(f"{label:18s}" + "".join(f"{v:16.4f}" for v in vals) + f"{np.mean(vals):10.4f}")
for variant in VARIANTS:
    vals = [np.mean([results[f"{variant}|{s}|{p}"] for s in SEEDS]) for p in PROBLEMS]
    print(f"{'gru ' + variant:18s}" + "".join(f"{v:16.4f}" for v in vals) + f"{np.mean(vals):10.4f}")
