"""Tabular baselines on the same splits, with the papers' four classifiers.

Records test accuracy of every classifier plus its 5-fold CV accuracy on the training
graphs, so the best classifier can be chosen without touching the test graphs.
Fits are independent and run in parallel: python src/gnn/baselines.py [workers]
"""
import json
import sys
import warnings

import numpy as np
from joblib import Parallel, delayed

import data as D

CLFS = ["logistic_regression", "random_forest", "svm_rbf", "mlp"]


def fit_score(X, y, a, b, clf, seed):
    warnings.filterwarnings("ignore")
    m = D.P.classifier_from_name(clf, seed)
    if clf == "svm_rbf":  # Platt scaling is slow and does not change predict()
        m.named_steps["model"].set_params(probability=False)
    return float((m.fit(X[a], y[a]).predict(X[b]) == y[b]).mean())


def main(workers: int) -> None:
    ds = D.load_dataset()
    T = D.feature_tables(ds)
    sets = {"nk_only": None, "graph_stats": T["graph_stats"], "fastmap_nn_b": T["fastmap_nn_b"],
            "graph_stats+fastmap_nn_b": np.hstack([T["graph_stats"], T["fastmap_nn_b"]])}
    jobs, keys = [], []
    for clf in sorted(CLFS, key=lambda c: c != "mlp"):  # slowest first, for load balance
        for p, problem in enumerate(D.PROBLEMS):
            gi, kj = np.nonzero(ds["Kmask"][p])
            k, n, y = ds["K"][p][gi, kj], ds["n"][gi].astype(float), ds["Y"][p][gi, kj].astype(int)
            for name, Z in sets.items():
                X = np.column_stack([n, k, k / n] + ([] if Z is None else [Z[gi]]))
                for seed in D.SEEDS:
                    for tr, te in [D.split(seed)] + D.inner_folds(seed):
                        jobs.append(delayed(fit_score)(X, y, np.isin(gi, tr), np.isin(gi, te), clf, seed))
                    keys.append(f"{name}|{problem}|{clf}|{seed}")
    s = np.array(Parallel(n_jobs=workers, verbose=1)(jobs)).reshape(-1, 6)
    out = {k: {"test": float(r[0]), "cv": float(r[1:].mean())} for k, r in zip(keys, s)}
    (D.RESULTS / "baselines_raw.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
