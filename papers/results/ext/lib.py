"""Shared helpers for the extension experiments (papers/results/ext).

Splits reproduce fastmap_graph_ml_pipeline.evaluate_embeddings exactly: per problem,
unique graphs in row order, shuffled with default_rng(seed), last 33% are test graphs.
Classifiers come from the pipeline's classifier_from_name, so hyperparameters match.
"""
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

EXT = Path(__file__).resolve().parent
RES = EXT.parent
sys.path.insert(0, str(RES.parents[1] / "src"))
import fastmap_graph_ml_pipeline as P  # noqa: E402

PROBLEMS = ["vertex_cover", "independent_set", "dominating_set", "clique"]
CLFS = ["logistic_regression", "random_forest", "svm_rbf", "mlp"]
SEEDS = list(range(42, 52))
META = {"graph_path", "label", "embedding", "problem", "embedding_time_seconds"}
MINIMISE = {"vertex_cover", "dominating_set"}


# --------------------------------------------------------------------------- feature order
def _toy_graph(k=3):
    n = 6
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 2), (1, 4)]
    adj = np.zeros((n, n), dtype=int)
    al = [[] for _ in range(n)]
    for a, b in edges:
        adj[a, b] = adj[b, a] = 1
        al[a].append(b)
        al[b].append(a)
    return {"graph_path": "toy", "num_nodes": n, "num_edges": len(edges), "adjacency": adj,
            "adjacency_list": al, "edge_list": edges, "k": k, "label": "Yes", "problem": "vertex_cover"}


def canonical_keys(embedding):
    """Feature names in the order the pipeline's dict produces them (RF is column-order sensitive)."""
    g = _toy_graph()
    rng = np.random.default_rng(0)
    coords = rng.normal(size=(g["num_nodes"], 8))
    sr, lr = P.compute_radii(coords, g["adjacency"])
    f = {
        "fastmap_only": lambda: P.aggregate_graph_features_fastmap_only(coords, sr, lr, g),
        "fastmap_nn": lambda: P.aggregate_graph_features_fastmap_nn(coords, sr, lr, g),
        "fastmap_nn_a": lambda: P.aggregate_graph_features_fastmap_agreement(coords, sr, lr, g),
        "fastmap_nn_b": lambda: P.aggregate_graph_features_fastmap_structure(coords, sr, lr, g),
        "fastmap_shuffled_nn_b": lambda: P.aggregate_graph_features_fastmap_structure(coords, sr, lr, g),
        "node2vec_nn_b": lambda: P.aggregate_graph_features_fastmap_structure(coords, sr, lr, g),
        "deepwalk_nn_b": lambda: P.aggregate_graph_features_fastmap_structure(coords, sr, lr, g),
        "fastmap_arrows_only": lambda: P.aggregate_graph_features_fastmap_arrows_only(coords, sr, lr, g),
        "node2vec_pure": lambda: P.aggregate_pure_embedding(coords, g),
        "deepwalk_pure": lambda: P.aggregate_pure_embedding(coords, g),
        "graph_stats": lambda: P.aggregate_graph_statistics(g),
    }[embedding]()
    return [k for k in f if k not in META]


# --------------------------------------------------------------------------- tables
class Table:
    """Feature table for one readout: rows aligned across readouts (same graph/problem/k order)."""

    def __init__(self, name, cols, X, graph, problem, k, label, n):
        self.name, self.cols = name, list(cols)
        self.X = np.asarray(X, float)
        self.graph, self.problem = np.asarray(graph), np.asarray(problem)
        self.k, self.label, self.n = np.asarray(k, float), np.asarray(label), np.asarray(n, float)

    def renamed(self, name):
        return Table(name, self.cols, self.X, self.graph, self.problem, self.k, self.label, self.n)

    def select(self, cols, name):
        idx = [self.cols.index(c) for c in cols]
        return Table(name, cols, self.X[:, idx], self.graph, self.problem, self.k, self.label, self.n)


def load_saved(run, embeddings):
    """Read a pipeline run's fastmap_features.csv into Tables (canonical column order)."""
    want = set(embeddings)
    rows = {e: [] for e in embeddings}
    with open(RES / run / "fastmap_features.csv") as fh:
        for r in csv.DictReader(fh):
            if r["embedding"] in want:
                rows[r["embedding"]].append(r)
    out = {}
    for e in embeddings:
        rs = rows[e]
        assert rs, f"{e} missing in {run}"
        cols = canonical_keys(e)
        X = np.array([[float(r[c]) for c in cols] for r in rs])
        out[e] = Table(e, cols, X, [os.path.basename(r["graph_path"]) for r in rs], [r["problem"] for r in rs],
                       [float(r["k"]) for r in rs], [r["label"] for r in rs], [float(r["num_nodes"]) for r in rs])
    return out


def from_rows(name, rows):
    """Tables from pipeline-style feature dicts (as build_embedding_feature_tables returns)."""
    cols = [c for c in rows[0] if c not in META]
    X = np.array([[float(r[c]) for c in cols] for r in rows])
    return Table(name, cols, X, [os.path.basename(r["graph_path"]) for r in rows], [r["problem"] for r in rows],
                 [float(r["k"]) for r in rows], [r["label"] for r in rows], [float(r["num_nodes"]) for r in rows])


def combine(a, b, name):
    """Concatenate b's features after a's (b's n, k, k/n dropped; name clashes prefixed)."""
    assert (a.graph == b.graph).all() and (a.problem == b.problem).all() and (a.k == b.k).all()
    keep = [i for i, c in enumerate(b.cols) if c not in ("num_nodes", "k", "k_ratio")]
    cols = a.cols + [f"{b.name}:{b.cols[i]}" for i in keep]
    return Table(name, cols, np.hstack([a.X, b.X[:, keep]]), a.graph, a.problem, a.k, a.label, a.n)


def nk_only(t):
    return t.select(["num_nodes", "k", "k_ratio"], "nk_only")


def opt_of(t):
    """Exact optimum per row, recovered from the labels of the five k values of each graph."""
    opt = {}
    for g, p, k, y in zip(t.graph, t.problem, t.k, t.label):
        key = (g, p)
        if y == "Yes":
            if p in MINIMISE:
                opt[key] = min(opt.get(key, 1e9), k)
            else:
                opt[key] = max(opt.get(key, -1e9), k)
    return np.array([opt[(g, p)] for g, p in zip(t.graph, t.problem)])


# --------------------------------------------------------------------------- splits
def split_graphs(graphs_in_row_order, seed, test_size=0.33):
    unique = list(dict.fromkeys(graphs_in_row_order))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_test = max(1, int(len(unique) * test_size))
    test = set(unique[-n_test:])
    return [g for g in unique if g not in test], unique[-n_test:]


def fit_predict(clf, seed, Xtr, ytr, Xte):
    model = P.classifier_from_name(clf, seed)
    model.fit(Xtr, ytr)
    return model.predict(Xte)


def eval_standard(t, clf, seed, problems=PROBLEMS, g2v=None):
    """Standard graph-level split. Returns (results, predictions). g2v: dict-like WL docs -> append
    inductive Graph2Vec vectors (fit on this split's training graphs, infer all)."""
    res, preds = [], []
    for p in problems:
        m = t.problem == p
        X, y, graphs, ks = t.X[m], t.label[m], t.graph[m], t.k[m]
        train_g, test_g = split_graphs(graphs, seed)
        test_set = set(test_g)
        te = np.array([g in test_set for g in graphs])
        if g2v is not None:
            vec = g2v_vectors(g2v, train_g, test_g, seed)
            X = np.hstack([X, np.array([vec[g] for g in graphs])])
        yhat = fit_predict(clf, seed, X[~te], y[~te], X[te])
        res.append({"embedding": t.name, "problem": p, "classifier": clf, "seed": seed,
                    "accuracy": float(np.mean(yhat == y[te]))})
        preds.append({"embedding": t.name, "problem": p, "classifier": clf, "seed": seed,
                      "graph": graphs[te], "k": ks[te], "y": y[te], "yhat": yhat})
    return res, preds


def g2v_vectors(docs, train_graphs, test_graphs, seed):
    """Inductive Graph2Vec (graph2vec_inductive_infer): fit on training graphs, infer all."""
    from gensim.models import Doc2Vec
    from gensim.models.doc2vec import TaggedDocument
    model = Doc2Vec(documents=[TaggedDocument(words=docs[g], tags=[g]) for g in train_graphs],
                    vector_size=8, window=0, min_count=1, dm=0, epochs=40, workers=1, seed=seed)
    return {g: np.array(model.infer_vector(docs[g]), float) for g in list(train_graphs) + list(test_graphs)}


# --------------------------------------------------------------------------- parallel
def run_parallel(jobs, n_jobs=10):
    """jobs: list of (callable, args). Returns list of results in order."""
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs, verbose=0)(delayed(f)(*a) for f, a in jobs)


def standard_grid(tables, clfs=CLFS, seeds=SEEDS, g2v=None):
    """Evaluate every table x classifier x seed on the standard split, in parallel."""
    jobs = [(eval_standard, (t, c, s, PROBLEMS, g2v if t.name.startswith("g2v") or "+g2v" in t.name else None))
            for t in tables for c in clfs for s in seeds]
    out = run_parallel(jobs)
    res = [r for rr, _ in out for r in rr]
    preds = [p for _, pp in out for p in pp]
    return res, preds


def write_results(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def save_preds(path, preds):
    """Flatten prediction blocks to an .npz (embedding, problem, classifier, seed, graph, k, y, yhat)."""
    cols = {c: [] for c in ("embedding", "problem", "classifier", "seed", "graph", "k", "y", "yhat")}
    for b in preds:
        m = len(b["y"])
        for c in ("embedding", "problem", "classifier", "seed"):
            cols[c].extend([b[c]] * m)
        for c in ("graph", "k", "y", "yhat"):
            cols[c].extend(list(b[c]))
    np.savez_compressed(path, **{c: np.array(v) for c, v in cols.items()})


# --------------------------------------------------------------------------- stats
T95 = {9: 2.262}


def mean_ci(x):
    x = np.asarray(x, float)
    n = len(x)
    return float(x.mean()), float(T95.get(n - 1, 2.0) * x.std(ddof=1) / np.sqrt(n))


def acc_table(rows):
    """acc[emb][(problem, clf, seed)] = accuracy."""
    out = {}
    for r in rows:
        out.setdefault(r["embedding"], {})[(r["problem"], r["classifier"], int(r["seed"]))] = float(r["accuracy"])
    return out


def overall(a, clfs=CLFS, seeds=SEEDS):
    return mean_ci([np.mean([a[(p, c, s)] for p in PROBLEMS for c in clfs]) for s in seeds])


def paired(a, b, clfs=CLFS, seeds=SEEDS, test_frac=0.33):
    """Paired difference a-b: mean, naive 95% CI, Nadeau-Bengio corrected 95% CI and p, cells won."""
    from scipy import stats
    d = np.array([np.mean([a[(p, c, s)] - b[(p, c, s)] for p in PROBLEMS for c in clfs]) for s in seeds])
    J = len(d)
    var = d.var(ddof=1)
    naive = T95.get(J - 1, 2.0) * np.sqrt(var / J)
    corr_se = np.sqrt((1.0 / J + test_frac / (1 - test_frac)) * var)
    t = d.mean() / corr_se if corr_se > 0 else np.inf
    p = float(2 * stats.t.sf(abs(t), J - 1))
    cells = sum(np.mean([a[(pp, c, s)] for s in seeds]) > np.mean([b[(pp, c, s)] for s in seeds])
                for pp in PROBLEMS for c in clfs)
    return {"diff": float(d.mean()), "ci_naive": float(naive), "ci_nb": float(T95.get(J - 1, 2.0) * corr_se),
            "p_nb": p, "wins": int(cells), "cells": len(PROBLEMS) * len(clfs)}


# --------------------------------------------------------------------------- new readouts
def nng_features(pairwise, graph):
    """NN-Graph readout from an arbitrary pairwise dissimilarity matrix. Same code path as
    P.aggregate_graph_features_fastmap_structure, which builds pairwise from coordinates."""
    n_nodes = pairwise.shape[0]
    features = {"num_nodes": float(graph["num_nodes"]), "k": float(graph["k"]),
                "k_ratio": float(graph["k"]) / float(graph["num_nodes"])}
    adjacency = graph["adjacency"]
    pw = pairwise.copy()
    np.fill_diagonal(pw, np.inf)
    order = np.argsort(pw, axis=1)
    nearest_neighbor = order[:, 0]
    decomposition = P.decompose_functional_graph(nearest_neighbor.tolist())
    component_sizes = {}
    for comp_id in decomposition["component_id"]:
        component_sizes[comp_id] = component_sizes.get(comp_id, 0) + 1
    cap = 8.0
    cycle_lengths = list(decomposition["cycle_length_of"].values())
    features["components_ratio"] = decomposition["num_components"] / n_nodes
    features["mean_cycle_length_ratio"] = (float(np.mean([min(l, cap) for l in cycle_lengths])) / cap
                                           if cycle_lengths else 0.0)
    features["on_cycle_fraction"] = float(np.mean(decomposition["on_cycle"]))
    features["max_tail_depth_ratio"] = max(decomposition["tail_depth"]) / n_nodes
    features["largest_component_ratio"] = max(component_sizes.values()) / n_nodes
    features["largest_cycle_ratio"] = (max(cycle_lengths) / n_nodes) if cycle_lengths else 0.0
    indegree = np.bincount(nearest_neighbor, minlength=n_nodes).astype(float)
    features["indeg_zero_fraction"] = float(np.mean(indegree == 0))
    features["indeg_one_fraction"] = float(np.mean(indegree == 1))
    features["indeg_two_plus_fraction"] = float(np.mean(indegree >= 2))
    features["max_indegree_ratio"] = float(np.max(indegree)) / (n_nodes - 1)
    probabilities = indegree[indegree > 0] / n_nodes
    entropy = float(-np.sum(probabilities * np.log(probabilities))) if probabilities.size else 0.0
    features["indegree_entropy_norm"] = entropy / np.log(n_nodes) if n_nodes > 1 else 0.0
    is_true_edge = adjacency[np.arange(n_nodes), nearest_neighbor] == 1
    features["nn_edge_precision"] = float(np.mean(is_true_edge))
    num_true_edges = int(np.sum(adjacency)) // 2
    recovered = 0
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if adjacency[i, j] == 1 and (nearest_neighbor[i] == j or nearest_neighbor[j] == i):
                recovered += 1
    features["nn_edge_recall"] = (recovered / num_true_edges) if num_true_edges else 0.0
    mutual_pairs = [(i, int(nearest_neighbor[i])) for i in range(n_nodes)
                    if nearest_neighbor[nearest_neighbor[i]] == i and i < nearest_neighbor[i]]
    features["mutual_and_true_fraction"] = (float(np.mean([adjacency[i, j] == 1 for i, j in mutual_pairs]))
                                            if mutual_pairs else 0.0)
    avg_degree = (2.0 * (int(np.sum(adjacency)) // 2)) / n_nodes
    for k in (2, 3):
        k_eff = min(k, n_nodes - 1)
        knn = order[:, :k_eff]
        features[f"knn_precision_k{k}"] = float(np.mean([np.mean(adjacency[i, knn[i]]) for i in range(n_nodes)]))
    k_avg_eff = min(max(int(round(avg_degree)), 1), n_nodes - 1)
    knn_avg = order[:, :k_avg_eff]
    features["knn_precision_kavgdeg"] = float(np.mean([np.mean(adjacency[i, knn_avg[i]]) for i in range(n_nodes)]))
    rank_of = np.empty((n_nodes, n_nodes), dtype=float)
    for i in range(n_nodes):
        rank_of[i, order[i]] = np.arange(n_nodes)
    ranks = [rank_of[i, j] / (n_nodes - 1) for i in range(n_nodes) for j in range(n_nodes)
             if i != j and adjacency[i, j] == 1]
    if ranks:
        r = np.array(ranks)
        features["true_edge_rank_mean"] = float(np.mean(r))
        features["true_edge_rank_median"] = float(np.median(r))
        features["true_edge_rank_p90"] = float(np.percentile(r, 90))
    else:
        features["true_edge_rank_mean"] = features["true_edge_rank_median"] = features["true_edge_rank_p90"] = 0.0
    hop_distances = P.shortest_path_distances(graph["adjacency_list"])
    hops = hop_distances[np.arange(n_nodes), nearest_neighbor]
    features["nn_hop_1_fraction"] = float(np.mean(hops == 1))
    features["nn_hop_2_fraction"] = float(np.mean(hops == 2))
    features["nn_hop_3_fraction"] = float(np.mean(hops == 3))
    features["nn_hop_4plus_fraction"] = float(np.mean(hops >= 4))
    return features


def euclid(coords):
    d = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((d ** 2).sum(-1))


def degree_sequence_features(graph, pad=25):
    """Degree-only baseline: sorted degree sequence / (n-1), zero-padded, plus n, k, k/n."""
    n = graph["num_nodes"]
    deg = np.sort(graph["adjacency"].sum(axis=1))[::-1] / (n - 1)
    f = {"num_nodes": float(n), "k": float(graph["k"]), "k_ratio": float(graph["k"]) / n}
    for i in range(pad):
        f[f"deg_{i}"] = float(deg[i]) if i < n else 0.0
    return f


NNG_GROUPS = {
    "shape": ["components_ratio", "mean_cycle_length_ratio", "on_cycle_fraction", "max_tail_depth_ratio",
              "largest_component_ratio", "largest_cycle_ratio"],
    "indeg": ["indeg_zero_fraction", "indeg_one_fraction", "indeg_two_plus_fraction", "max_indegree_ratio",
              "indegree_entropy_norm"],
    "agree": ["nn_edge_precision", "nn_edge_recall", "mutual_and_true_fraction"],
    "knn": ["knn_precision_k2", "knn_precision_k3", "knn_precision_kavgdeg", "true_edge_rank_mean",
            "true_edge_rank_median", "true_edge_rank_p90"],
    "hop": ["nn_hop_1_fraction", "nn_hop_2_fraction", "nn_hop_3_fraction", "nn_hop_4plus_fraction"],
}


def nng_ablations(t):
    """Feature-group ablations of an NN-Graph table: each group alone, all-but-one, edge groups only."""
    nk = ["num_nodes", "k", "k_ratio"]
    out = {}
    for g, cols in NNG_GROUPS.items():
        out[f"nng_only_{g}"] = t.select(nk + cols, f"nng_only_{g}")
        rest = [c for c in t.cols if c not in cols]
        out[f"nng_minus_{g}"] = t.select(rest, f"nng_minus_{g}")
    edge = NNG_GROUPS["agree"] + NNG_GROUPS["knn"] + NNG_GROUPS["hop"]
    out["nng_edge_groups"] = t.select(nk + edge, "nng_edge_groups")
    return out
