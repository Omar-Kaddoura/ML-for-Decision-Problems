"""Part B, embeddings with the four classifiers: part_b_cpu.py [group ...]   groups: small pairs reg pairs_reg ref ref_reg
Writes runs/Bc_<...>.npz: pred_<set> [classifier, problem, seed, graph, 5 or 1] and cv [classifier, problem, seed]."""
import json
import os
import sys
import time
import warnings

import numpy as np

import sets as S
from part_b_defs import FAM, SIZES, name, small_train
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

METHODS = ["nk_only", "fastmap", "node2vec", "deepwalk", "graph2vec"]
CLFS = S.lib.CLFS
JOBS = int(os.environ.get("N_JOBS", 5))
_mem = {}


def data(nm):
    if nm not in _mem:
        d = S.load(nm)
        _mem[nm] = {k: d[k] for k in ("n", "K", "Y", "M", "opt", "nng_fastmap", "nng_node2vec", "nng_deepwalk")}
        _mem[nm]["wl"] = [str(w).split() for w in d["wl"]]
    return _mem[nm]


def regressor(clf, seed):
    if clf == "random_forest":
        return RandomForestRegressor(500, max_features="sqrt", min_samples_leaf=2, random_state=seed)
    return make_pipeline(StandardScaler(), {"logistic_regression": Ridge(1.0), "svm_rbf": SVR(C=10.0, epsilon=0.1), "mlp": MLPRegressor(
        hidden_layer_sizes=(128, 64, 32), alpha=0.001, max_iter=2000, random_state=seed)}[clf])


def rows(d, vec, p, idx, inputs, reg):
    """Feature matrix and targets. Column order n, k, k/n, then the graph features, as in the pipeline."""
    n = d["n"][idx].astype(float)
    if reg:
        cols = [n[:, None]] if inputs == "raw" else []
        X = np.hstack(cols + [vec]) if cols or vec.shape[1] else np.zeros((len(idx), 1))
        return X, d["opt"][idx, p] / n, np.ones((len(idx), 1), bool)
    k, m = d["K"][p, idx].astype(float), d["M"][p, idx] > 0
    nn = np.repeat(n[:, None], 5, 1)
    cols = [nn[m], k[m], (k / nn)[m]] if inputs == "raw" else [(k / nn)[m]]
    X = np.hstack([np.stack(cols, 1), np.repeat(vec, 5, 0)[m.ravel()]])
    return X, np.where(d["Y"][p, idx][m] > 0.5, "Yes", "No"), m


def vectors(method, tr_set, tr, evals, seed):
    """Graph vectors of the training graphs and of the evaluation sets [(set, idx)]."""
    if method == "graph2vec":
        docs = {("t", i): data(tr_set)["wl"][i] for i in tr}
        ev = [[(e, i) for i in ix] for e, ix in evals]
        docs.update({q: data(q[0])["wl"][q[1]] for l in ev for q in l})
        t = [("t", i) for i in tr]
        # gensim tags must be strings or ints
        key = {q: str(q) for q in docs}
        v = S.lib.g2v_vectors({key[q]: w for q, w in docs.items()}, [key[q] for q in t], [key[q] for l in ev for q in l], seed)
        return np.array([v[key[q]] for q in t]), [np.array([v[key[q]] for q in l]) for l in ev]
    get = (lambda s, i: np.zeros((len(i), 0))) if method == "nk_only" else (lambda s, i: data(s)["nng_" + method][i])
    return get(tr_set, tr), [get(e, ix) for e, ix in evals]


def cell(method, inputs, reg, tr_set, tr, evals, seed, problems=(1, 2, 3)):
    """All classifiers and problems for one split: CV score on the training graphs, then predictions of the final fits."""
    warnings.filterwarnings("ignore")
    tr = np.sort(tr)
    Q = 1 if reg else 5
    cv = np.zeros((4, len(problems)))
    pred = [np.zeros((4, len(problems), len(ix), Q), np.float32 if reg else np.int8) for _, ix in evals]

    def fit(a, X, y):
        m = regressor(CLFS[a], seed) if reg else S.P.classifier_from_name(CLFS[a], seed)
        if not reg:
            return m.fit(X, y).predict
        mu, sd = y.mean(), max(y.std(), 1e-9)
        m.fit(X, (y - mu) / sd)
        return lambda Z: m.predict(Z) * sd + mu

    for a_, b_ in S.folds(tr, seed):
        a_, b_ = np.sort(a_), np.sort(b_)
        vt, (vv,) = vectors(method, tr_set, a_, [(tr_set, b_)], seed)
        for q, p in enumerate(problems):
            X, y, _ = rows(data(tr_set), vt, p, a_, inputs, reg)
            Z, yz, _ = rows(data(tr_set), vv, p, b_, inputs, reg)
            for a in range(4):
                h = fit(a, X, y)(Z)
                cv[a, q] += (-np.mean((h - yz) ** 2) / y.var() if reg else np.mean(h == yz)) / 3
    vt, ve = vectors(method, tr_set, tr, evals, seed)
    for q, p in enumerate(problems):
        X, y, _ = rows(data(tr_set), vt, p, tr, inputs, reg)
        for a in range(4):
            f = fit(a, X, y)
            for (e, ix), v, out in zip(evals, ve, pred):
                Z, _, m = rows(data(e), v, p, ix, inputs, reg)
                h = f(Z)
                out[a, q][m] = h if reg else np.where(h == "Yes", 1, -1)
    return cv, pred


def run(tag, reg, inputs, tr_set, train_of, seeds, evals, methods=METHODS):
    """One file per method, all splits in parallel."""
    todo = [m for m in methods if not (S.HERE / "runs" / f"Bc_{tag}_{m}_{inputs}.npz").exists()]
    if not todo:
        return
    t = time.time()
    ev = [(e, np.arange(len(data(e)["n"]))) for e in evals]
    res = Parallel(n_jobs=JOBS, batch_size=1)(delayed(cell)(m, inputs, reg, tr_set, train_of(s), ev, s) for m in todo for s in seeds)
    for i, m in enumerate(todo):
        r = res[i * len(seeds):(i + 1) * len(seeds)]
        np.savez_compressed(S.HERE / "runs" / f"Bc_{tag}_{m}_{inputs}.npz", cv=np.stack([x[0] for x in r], -1), seeds=seeds,
                            **{f"pred_{e}": np.stack([x[1][j] for x in r], 2) for j, e in enumerate(evals)})
    print(f"{tag} {inputs}: {time.time() - t:.0f}s", flush=True)


def main(groups):
    ten, five = S.SEEDS, S.SEEDS[:5]
    for g in groups:
        reg = g.endswith("reg")
        if g in ("small", "reg"):
            for f in FAM:
                for i in ("raw", "norm"):
                    run(f"{g}_{f}", reg, i, "small", small_train([f]), five if reg else ten, ["small"] + [name(f, n) for n in SIZES[f]])
        if g.startswith("pairs"):
            for two in (("er", "ba"), ("er", "ws"), ("ba", "ws")):
                for i in ("raw", "norm"):
                    run(f"{g}_{'+'.join(two)}", reg, i, "small", small_train(two), five, ["small"])
        if g.startswith("ref"):
            for f in FAM:
                for n in SIZES[f]:
                    run(f"{g}_{name(f, n)}", reg, "norm", name(f, n), lambda s: S.split(s)[0], five, [name(f, n)])


if __name__ == "__main__":
    main(sys.argv[1:])
