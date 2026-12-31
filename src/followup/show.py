"""Read predictions of parts B to D. load(tag) -> (meta, dict set -> correct [variant, problem, seed, init, draw, graph, 5] or error)."""
import json
from functools import lru_cache

import numpy as np

import sets as S

RUNS = S.HERE / "runs"


@lru_cache(None)
def truth(name):
    d = S.load(name)
    return {k: d[k] for k in ("n", "K", "Y", "M", "opt")}


def outcome(pred, name, problems):
    """Per graph: share of correct answers (decision) or absolute error of opt/n. pred: [..., P, <rest>, G, Q], P at axis 1."""
    d, out = truth(name), np.zeros(pred.shape[:-1], np.float32)
    for q, p in enumerate(problems):
        x = pred[:, q].astype(np.float32)
        if x.shape[-1] == 1:
            out[:, q] = np.abs(x[..., 0] - d["opt"][:, p] / d["n"])
        else:
            m = d["M"][p]
            out[:, q] = (((x > 0) == (d["Y"][p] > 0.5)) * m).sum(-1) / m.sum(-1)
    return out


def load(tag):
    z = np.load(RUNS / f"{tag}.npz")
    if "meta" in z:
        meta = json.loads(str(z["meta"]))
        probs = [(S.PROBLEMS + ["max_cut"]).index(p) for p in meta["problems"]]
    else:  # CPU file: [classifier, problem, seed, graph, Q]
        meta, probs = dict(seeds=z["seeds"].tolist(), cv=z["cv"]), [1, 2, 3]
    return meta, {k[5:]: outcome(z[k], k[5:], probs) for k in z.files if k.startswith("pred_")}


def nb(x, frac=165 / 335):
    """Mean over splits and the half width of the Nadeau-Bengio 95% interval."""
    from scipy import stats
    x = np.asarray(x, float)
    J = len(x)
    return x.mean(), stats.t.ppf(0.975, J - 1) * np.sqrt((1 / J + frac) * x.var(ddof=1))
