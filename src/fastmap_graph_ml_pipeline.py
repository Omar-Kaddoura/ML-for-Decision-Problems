import argparse
import csv
import hashlib
import sys
import tempfile
import time
import warnings
from collections import deque
from itertools import combinations
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated", category=FutureWarning)

try:
    import networkx as nx
    from gensim.models import Doc2Vec, Word2Vec
    from gensim.models.doc2vec import TaggedDocument
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
except ImportError as exc:
    raise SystemExit(
        "scikit-learn is required. Install it with:\n"
        "C:\\Users\\HPZ4-01-Adm01\\AppData\\Local\\Programs\\Python\\Python310\\python.exe -m pip install scikit-learn"
    ) from exc


ROOT = Path(__file__).resolve().parent
PROBLEM_ORDER = {
    "vertex_cover": 0,
    "independent_set": 1,
    "dominating_set": 2,
    "clique": 3,
}
SUPPORTED_PROBLEMS = tuple(PROBLEM_ORDER.keys())
SUPPORTED_CLASSIFIERS = ("random_forest", "svm_rbf", "logistic_regression", "mlp", "knn")


def normalize_undirected_edges(edges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return sorted({(min(a, b), max(a, b)) for a, b in edges if a != b})


def graph_signature(num_nodes: int, edges: list[tuple[int, int]]) -> tuple[int, tuple[tuple[int, int], ...]]:
    return num_nodes, tuple(normalize_undirected_edges(edges))


def build_neighbor_sets(num_nodes: int, edges: list[tuple[int, int]]) -> dict[int, set[int]]:
    neighbors = {vertex: set() for vertex in range(1, num_nodes + 1)}
    for a, b in normalize_undirected_edges(edges):
        neighbors[a].add(b)
        neighbors[b].add(a)
    return neighbors


def is_vertex_cover(edges: list[tuple[int, int]], chosen: tuple[int, ...]) -> bool:
    chosen_set = set(chosen)
    for a, b in normalize_undirected_edges(edges):
        if a not in chosen_set and b not in chosen_set:
            return False
    return True


def _greedy_matching_lower_bound(uncovered: list[tuple[int, int]]) -> int:
    matched: set[int] = set()
    count = 0
    for a, b in uncovered:
        if a not in matched and b not in matched:
            matched.add(a)
            matched.add(b)
            count += 1
    return count


def exact_vertex_cover_size(num_nodes: int, edges: list[tuple[int, int]]) -> int:
    normalized_edges = normalize_undirected_edges(edges)
    if not normalized_edges:
        return 0

    remaining = list(normalized_edges)
    greedy_cover: set[int] = set()
    while remaining:
        degree: dict[int, int] = {}
        for a, b in remaining:
            degree[a] = degree.get(a, 0) + 1
            degree[b] = degree.get(b, 0) + 1
        v = max(degree, key=lambda x: degree[x])
        greedy_cover.add(v)
        remaining = [(a, b) for a, b in remaining if a != v and b != v]

    best = [len(greedy_cover)]

    def bb(uncovered: list[tuple[int, int]], depth: int) -> None:
        if depth >= best[0]:
            return
        if not uncovered:
            best[0] = depth
            return
        if depth + _greedy_matching_lower_bound(uncovered) >= best[0]:
            return
        degree: dict[int, int] = {}
        for a, b in uncovered:
            degree[a] = degree.get(a, 0) + 1
            degree[b] = degree.get(b, 0) + 1
        u, v = max(uncovered, key=lambda e: max(degree[e[0]], degree[e[1]]))
        if degree.get(v, 0) > degree.get(u, 0):
            u, v = v, u
        bb([e for e in uncovered if u not in e], depth + 1)
        bb([e for e in uncovered if v not in e], depth + 1)

    bb(normalized_edges, 0)
    return best[0]


def is_independent_set(edges: list[tuple[int, int]], chosen: tuple[int, ...]) -> bool:
    edge_set = set(normalize_undirected_edges(edges))
    for a, b in combinations(sorted(chosen), 2):
        if (a, b) in edge_set:
            return False
    return True


def maximum_independent_set_size(num_nodes: int, edges: list[tuple[int, int]]) -> int:
    # Gallai's theorem: α(G) + τ(G) = n for any graph
    return num_nodes - exact_vertex_cover_size(num_nodes, edges)


def is_dominating_set(num_nodes: int, edges: list[tuple[int, int]], chosen: tuple[int, ...]) -> bool:
    neighbors = build_neighbor_sets(num_nodes, edges)
    dominated = set(chosen)
    for vertex in chosen:
        dominated.update(neighbors[vertex])
    return len(dominated) == num_nodes


def minimum_dominating_set_size(num_nodes: int, edges: list[tuple[int, int]]) -> int:
    neighbors = build_neighbor_sets(num_nodes, edges)
    vertices = list(range(1, num_nodes + 1))
    closed_neighborhood = {v: neighbors[v] | {v} for v in vertices}

    dominated: set[int] = set()
    greedy_ds: set[int] = set()
    while len(dominated) < num_nodes:
        v = max(vertices, key=lambda x: len(closed_neighborhood[x] - dominated))
        greedy_ds.add(v)
        dominated.update(closed_neighborhood[v])

    best = [len(greedy_ds)]

    def bb(chosen: frozenset, dominated: frozenset, depth: int) -> None:
        if depth >= best[0]:
            return
        undominated = [v for v in vertices if v not in dominated]
        if not undominated:
            best[0] = depth
            return
        u = min(undominated, key=lambda v: len(closed_neighborhood[v]))
        for c in sorted(closed_neighborhood[u]):
            if c not in chosen:
                bb(chosen | {c}, dominated | closed_neighborhood[c], depth + 1)

    bb(frozenset(), frozenset(), 0)
    return best[0]


def is_clique(edges: list[tuple[int, int]], chosen: tuple[int, ...]) -> bool:
    edge_set = set(normalize_undirected_edges(edges))
    for a, b in combinations(sorted(chosen), 2):
        if (a, b) not in edge_set:
            return False
    return True


def maximum_clique_size(num_nodes: int, edges: list[tuple[int, int]]) -> int:
    # Max clique in G = max independent set in complement(G) = n - min VC in complement(G)
    all_pairs = [(a, b) for a in range(1, num_nodes + 1) for b in range(a + 1, num_nodes + 1)]
    edge_set = set(normalize_undirected_edges(edges))
    complement_edges = [(a, b) for a, b in all_pairs if (a, b) not in edge_set]
    return num_nodes - exact_vertex_cover_size(num_nodes, complement_edges)


def exact_target_value(problem: str, num_nodes: int, edges: list[tuple[int, int]]) -> int:
    if problem == "vertex_cover":
        return exact_vertex_cover_size(num_nodes, edges)
    if problem == "independent_set":
        return maximum_independent_set_size(num_nodes, edges)
    if problem == "dominating_set":
        return minimum_dominating_set_size(num_nodes, edges)
    if problem == "clique":
        return maximum_clique_size(num_nodes, edges)
    raise ValueError(f"Unsupported problem: {problem}")


def label_for_problem(problem: str, target_value: int, k: int) -> str:
    if problem in {"vertex_cover", "dominating_set"}:
        return "Yes" if target_value <= k else "No"
    if problem in {"independent_set", "clique"}:
        return "Yes" if target_value >= k else "No"
    raise ValueError(f"Unsupported problem: {problem}")


def candidate_ks_for_problem(problem: str, target_value: int, num_nodes: int, k_radius: int = 2) -> list[int]:
    del problem
    candidate_ks = {target_value}
    for offset in range(1, k_radius + 1):
        candidate_ks.add(max(0, target_value - offset))
        if target_value not in {0, num_nodes}:
            candidate_ks.add(min(num_nodes, target_value + offset))
    return sorted(candidate_ks)


def load_manifest(manifest_path: Path) -> list[dict]:
    with manifest_path.open("r", encoding="ascii", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Manifest is empty.")
    if not {"graph_path", "k", "label"}.issubset(rows[0].keys()):
        raise ValueError("Manifest must contain graph_path,k,label columns.")
    for row in rows:
        row["k"] = int(row["k"])
        row["problem"] = row.get("problem", "vertex_cover") or "vertex_cover"
        if row["problem"] not in SUPPORTED_PROBLEMS:
            raise ValueError(f"Unsupported problem in manifest: {row['problem']}")
        if "exact_target_value" in row and row["exact_target_value"] != "":
            row["exact_target_value"] = int(row["exact_target_value"])
        if "exact_cover_size" in row and row["exact_cover_size"] != "":
            row["exact_cover_size"] = int(row["exact_cover_size"])
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    seen = set(fieldnames)
    for row in rows[1:]:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="ascii", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_graph(graph_path: Path, zero_indexed: bool = False, directed: bool = False) -> dict:
    with graph_path.open("r", encoding="ascii") as handle:
        tokens = handle.read().split()
    cursor = 0
    num_nodes = int(tokens[cursor])
    cursor += 1
    num_edges = int(tokens[cursor])
    cursor += 1

    adjacency = np.zeros((num_nodes, num_nodes), dtype=int)
    adjacency_list = [[] for _ in range(num_nodes)]
    edge_list = []
    correction = 0 if zero_indexed else 1

    for _ in range(num_edges):
        a = int(tokens[cursor]) - correction
        b = int(tokens[cursor + 1]) - correction
        cursor += 2
        edge_list.append((a, b))
        adjacency[a, b] = 1
        adjacency_list[a].append(b)
        if not directed:
            adjacency[b, a] = 1
            adjacency_list[b].append(a)

    density = 0.0 if num_nodes < 2 else float(np.sum(adjacency)) / (num_nodes * (num_nodes - 1))
    return {
        "graph_path": str(graph_path),
        "num_nodes": num_nodes,
        "num_edges": int(np.sum(adjacency) if directed else np.sum(adjacency) // 2),
        "density": density,
        "adjacency": adjacency,
        "adjacency_list": adjacency_list,
        "edge_list": edge_list,
    }


def shortest_path_distances(adjacency_list: list[list[int]]) -> np.ndarray:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path as _sp_shortest_path

    num_nodes = len(adjacency_list)
    if num_nodes == 0:
        return np.zeros((0, 0), dtype=float)
    rows: list[int] = []
    cols: list[int] = []
    for source, neighbors in enumerate(adjacency_list):
        for neighbor in neighbors:
            rows.append(source)
            cols.append(neighbor)
    data = np.ones(len(rows), dtype=float)
    graph = csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes))
    # C-accelerated unweighted BFS shortest paths (identical result to the previous
    # per-source Python BFS, just far faster).
    distances = _sp_shortest_path(graph, method="D", unweighted=True, directed=False)
    finite = distances[np.isfinite(distances)]
    fill_value = (np.max(finite) + 1.0) if finite.size else 1.0
    distances[~np.isfinite(distances)] = fill_value
    return distances


def compute_radii(coords: np.ndarray, adjacency: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    num_nodes = coords.shape[0]
    pairwise = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    small_radius = np.full(num_nodes, np.nan, dtype=float)
    large_radius = np.full(num_nodes, np.nan, dtype=float)

    for node in range(num_nodes):
        neighbor_distances = []
        non_neighbor_distances = []
        for other in range(num_nodes):
            if node == other:
                continue
            if adjacency[node, other] == 1:
                neighbor_distances.append(pairwise[node, other])
            else:
                non_neighbor_distances.append(pairwise[node, other])

        if neighbor_distances:
            small_radius[node] = max(neighbor_distances)
        if non_neighbor_distances:
            large_radius[node] = min(non_neighbor_distances)

    return small_radius, large_radius


def to_networkx_graph(graph: dict) -> nx.Graph:
    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(range(graph["num_nodes"]))
    nx_graph.add_edges_from(graph["edge_list"])
    return nx_graph


def stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("ascii")).hexdigest()[:16]


def wl_subtree_document(graph: dict, iterations: int = 2) -> list[str]:
    nx_graph = to_networkx_graph(graph)
    labels = {node: str(nx_graph.degree(node)) for node in nx_graph.nodes()}
    document = list(labels.values())

    for _ in range(iterations):
        next_labels = {}
        for node in nx_graph.nodes():
            neighborhood = sorted(labels[neighbor] for neighbor in nx_graph.neighbors(node))
            next_labels[node] = stable_hash(labels[node] + "|" + "|".join(neighborhood))
        labels = next_labels
        document.extend(labels.values())
    return document


def random_walk(
    adjacency_list: list[list[int]],
    start_node: int,
    walk_length: int,
    rng: np.random.Generator,
    return_parameter: float = 1.0,
    inout_parameter: float = 1.0,
) -> list[str]:
    walk = [start_node]
    while len(walk) < walk_length:
        current = walk[-1]
        neighbors = adjacency_list[current]
        if not neighbors:
            break

        if len(walk) == 1 or (return_parameter == 1.0 and inout_parameter == 1.0):
            next_node = int(rng.choice(neighbors))
        else:
            previous = walk[-2]
            weights = []
            previous_neighbors = set(adjacency_list[previous])
            for neighbor in neighbors:
                if neighbor == previous:
                    weights.append(1.0 / return_parameter)
                elif neighbor in previous_neighbors:
                    weights.append(1.0)
                else:
                    weights.append(1.0 / inout_parameter)
            probabilities = np.array(weights, dtype=float)
            probabilities /= np.sum(probabilities)
            next_node = int(rng.choice(neighbors, p=probabilities))
        walk.append(next_node)
    return [str(node) for node in walk]


def train_walk_embedding(
    graph: dict,
    dimension: int,
    random_state: int,
    walks_per_node: int,
    walk_length: int,
    return_parameter: float,
    inout_parameter: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    vector_size = max(8, dimension)
    rng = np.random.default_rng(random_state)
    walks = []
    nodes = list(range(graph["num_nodes"]))
    for _ in range(walks_per_node):
        shuffled = list(rng.permutation(nodes))
        for node in shuffled:
            walks.append(
                random_walk(
                    graph["adjacency_list"],
                    start_node=int(node),
                    walk_length=walk_length,
                    rng=rng,
                    return_parameter=return_parameter,
                    inout_parameter=inout_parameter,
                )
            )

    start = time.perf_counter()
    model = Word2Vec(
        sentences=walks,
        vector_size=vector_size,
        window=5,
        min_count=0,
        sg=1,
        workers=1,
        epochs=20,
        seed=random_state,
    )
    coords = np.array([model.wv[str(node)] for node in nodes], dtype=float)
    elapsed = time.perf_counter() - start
    small_radius, large_radius = compute_radii(coords, graph["adjacency"])
    return coords, small_radius, large_radius, elapsed


def run_deepwalk_embedding(graph: dict, dimension: int, random_state: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    return train_walk_embedding(
        graph=graph,
        dimension=dimension,
        random_state=random_state,
        walks_per_node=10,
        walk_length=20,
        return_parameter=1.0,
        inout_parameter=1.0,
    )


def run_node2vec_embedding(graph: dict, dimension: int, random_state: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    return train_walk_embedding(
        graph=graph,
        dimension=dimension,
        random_state=random_state,
        walks_per_node=10,
        walk_length=20,
        return_parameter=0.5,
        inout_parameter=2.0,
    )


def aggregate_pure_embedding(coords: np.ndarray, graph: dict) -> dict:
    # Same coordinate readout as the FastMap coords+radii method (per-axis mean/std/
    # min/max, node-norm stats, and pairwise-distance stats), so node-coordinate
    # embeddings are summarised identically. The only feature FastMap has beyond this
    # is its method-specific small/large radii, which Node2Vec/DeepWalk do not produce.
    features = {
        "num_nodes": float(graph["num_nodes"]),
        "k":         float(graph["k"]),
        "k_ratio":   0.0 if graph["num_nodes"] == 0 else float(graph["k"]) / float(graph["num_nodes"]),
    }
    for axis in range(coords.shape[1]):
        features.update(safe_stats(coords[:, axis], f"axis_{axis}"))
    node_norms = np.linalg.norm(coords, axis=1)
    features.update(safe_stats(node_norms, "node_norm"))
    n_nodes = coords.shape[0]
    if n_nodes >= 2:
        diffs = coords[:, None, :] - coords[None, :, :]
        dmat = np.sqrt((diffs ** 2).sum(-1))
        pairwise_array = dmat[np.triu_indices(n_nodes, k=1)]
    else:
        pairwise_array = np.array([0.0], dtype=float)
    features.update(safe_stats(pairwise_array, "embedded_pairwise"))
    return features


def aggregate_pure_graph2vec(graph_vector: np.ndarray, graph: dict) -> dict:
    features = {
        "num_nodes": float(graph["num_nodes"]),
        "k":         float(graph["k"]),
        "k_ratio":   0.0 if graph["num_nodes"] == 0 else float(graph["k"]) / float(graph["num_nodes"]),
    }
    for axis, value in enumerate(graph_vector):
        features[f"graph_embedding_{axis}"] = float(value)
    return features


def build_graph2vec_feature_rows(
    graphs: list[dict],
    random_state: int,
    dimension: int,
) -> tuple[dict[str, np.ndarray], float]:
    vector_size = max(8, dimension)
    unique_graphs: dict[str, dict] = {}
    for graph in graphs:
        unique_graphs.setdefault(graph["graph_path"], graph)

    tagged_documents = [
        TaggedDocument(words=wl_subtree_document(graph), tags=[graph_path])
        for graph_path, graph in unique_graphs.items()
    ]

    start = time.perf_counter()
    model = Doc2Vec(
        documents=tagged_documents,
        vector_size=vector_size,
        window=0,
        min_count=1,
        dm=0,
        epochs=40,
        workers=1,
        seed=random_state,
    )
    elapsed = time.perf_counter() - start
    vectors = {graph_path: np.array(model.dv[graph_path], dtype=float) for graph_path in unique_graphs}
    return vectors, elapsed


# Inductive Graph2Vec: WL documents are built once per graph, but the Doc2Vec model is
# fit inside each train/test split on the training graphs only. Test-graph vectors come
# from infer_vector with the model frozen, so test graphs never shape the embedding space.
_WL_DOCS: dict[str, list[str]] = {}
_G2V_VECTOR_SIZE = 8
_G2V_CACHE: dict[tuple, tuple[dict[str, np.ndarray], float]] = {}


def inductive_graph2vec_vectors(
    train_graphs: list[str],
    test_graphs: list[str],
    random_state: int,
    infer_train: bool = False,
) -> tuple[dict[str, np.ndarray], float]:
    """infer_train=False: training graphs keep the vectors learned during fitting.
    infer_train=True: training graphs are also re-embedded with infer_vector, so train and
    test vectors come from the same procedure (no train/test distribution mismatch)."""
    key = (tuple(sorted(train_graphs)), tuple(sorted(test_graphs)), random_state, _G2V_VECTOR_SIZE, infer_train)
    if key in _G2V_CACHE:
        return _G2V_CACHE[key]
    start = time.perf_counter()
    model = Doc2Vec(
        documents=[TaggedDocument(words=_WL_DOCS[path], tags=[path]) for path in train_graphs],
        vector_size=_G2V_VECTOR_SIZE,
        window=0,
        min_count=1,
        dm=0,
        epochs=40,
        workers=1,
        seed=random_state,
    )
    vectors = {} if infer_train else {path: np.array(model.dv[path], dtype=float) for path in train_graphs}
    for path in (list(train_graphs) + list(test_graphs) if infer_train else test_graphs):
        vectors[path] = np.array(model.infer_vector(_WL_DOCS[path]), dtype=float)
    elapsed = time.perf_counter() - start
    _G2V_CACHE[key] = (vectors, elapsed)
    return vectors, elapsed


def choose_distant_objects(distances: np.ndarray, rng: np.random.Generator) -> tuple[int, int]:
    num_nodes = distances.shape[0]
    second_object = int(rng.integers(num_nodes))
    first_object = -1

    for _ in range(5):
        first_object = int(np.argmax(distances[second_object]))
        second_object = int(np.argmax(distances[first_object]))

    return first_object, second_object


def fastmap_python(distances: np.ndarray, dimension: int, rng: np.random.Generator) -> np.ndarray:
    num_nodes = distances.shape[0]
    coords = np.zeros((num_nodes, dimension), dtype=float)

    def recurse(current_distances: np.ndarray, remaining_dimension: int, column: int) -> None:
        if remaining_dimension <= 0:
            return

        distant_object1, distant_object2 = choose_distant_objects(current_distances, rng)
        pivot_distance = current_distances[distant_object1, distant_object2]

        if pivot_distance == 0.0:
            coords[:, column] = 0.0
            return

        coords[:, column] = (
            current_distances[distant_object1] ** 2
            + pivot_distance ** 2
            - current_distances[distant_object2] ** 2
        ) / (2.0 * pivot_distance)

        # Vectorised residual distance matrix (identical to the previous double loop):
        # residual[i,j] = sqrt(|d[i,j]^2 - (coord[i]-coord[j])^2|).
        col_vals = coords[:, column]
        coord_diff = col_vals[:, None] - col_vals[None, :]
        residual = np.sqrt(np.abs(current_distances ** 2 - coord_diff ** 2))

        recurse(residual, remaining_dimension - 1, column + 1)

    recurse(distances, dimension, 0)
    return coords


def run_python_fastmap(graph: dict, dimension: int, random_state: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    distances = shortest_path_distances(graph["adjacency_list"])
    rng = np.random.default_rng(random_state)

    start = time.perf_counter()
    coords = fastmap_python(distances, dimension=dimension, rng=rng)
    elapsed = time.perf_counter() - start

    small_radius, large_radius = compute_radii(coords, graph["adjacency"])
    return coords, small_radius, large_radius, elapsed


def safe_stats(values: np.ndarray, prefix: str) -> dict:
    clean = values[np.isfinite(values)]
    if clean.size == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_min": 0.0,
            f"{prefix}_max": 0.0,
        }
    return {
        f"{prefix}_mean": float(np.mean(clean)),
        f"{prefix}_std": float(np.std(clean)),
        f"{prefix}_min": float(np.min(clean)),
        f"{prefix}_max": float(np.max(clean)),
    }


def aggregate_graph_features_fastmap_only(coords: np.ndarray, small_radius: np.ndarray, large_radius: np.ndarray, graph: dict) -> dict:
    # Pure geometric readout: only embedding-derived quantities (coordinate stats,
    # node norms, embedded pairwise distances, and the FastMap small/large radii)
    # plus the unavoidable num_nodes/k/k_ratio scalars. No num_edges or density.
    features = {
        "num_nodes": float(graph["num_nodes"]),
        "k":         float(graph["k"]),
        "k_ratio":   0.0 if graph["num_nodes"] == 0 else float(graph["k"]) / float(graph["num_nodes"]),
    }
    for axis in range(coords.shape[1]):
        features.update(safe_stats(coords[:, axis], f"axis_{axis}"))
    node_norms = np.linalg.norm(coords, axis=1)
    features.update(safe_stats(node_norms, "node_norm"))
    n_nodes = coords.shape[0]
    if n_nodes >= 2:
        diffs = coords[:, None, :] - coords[None, :, :]
        dmat = np.sqrt((diffs ** 2).sum(-1))
        pairwise_array = dmat[np.triu_indices(n_nodes, k=1)]
    else:
        pairwise_array = np.array([0.0], dtype=float)
    features.update(safe_stats(pairwise_array, "embedded_pairwise"))
    gap = large_radius - small_radius
    features.update(safe_stats(small_radius, "small_radius"))
    features.update(safe_stats(large_radius, "large_radius"))
    features.update(safe_stats(gap, "radius_gap"))
    finite_gap = gap[np.isfinite(gap)]
    features["radius_gap_positive_fraction"] = float(np.mean(finite_gap > 0.0)) if finite_gap.size else 0.0
    return features


def aggregate_graph_features_fastmap_nn(
    coords: np.ndarray,
    small_radius: np.ndarray,
    large_radius: np.ndarray,
    graph: dict,
    num_buckets: int = 16,
) -> dict:
    # Nearest-neighbour readout: instead of describing the coordinate cloud's shape,
    # pick one anchor node (the one whose embedded nearest neighbour has the smallest
    # small_radius) and describe how well the anchor's closest-to-farthest ordering
    # tracks real adjacency. small_radius/large_radius are used only to pick the anchor
    # and to threshold "inside the friend circle" -- their magnitudes never become features.
    features = {
        "num_nodes": float(graph["num_nodes"]),
        "k":         float(graph["k"]),
        "k_ratio":   0.0 if graph["num_nodes"] == 0 else float(graph["k"]) / float(graph["num_nodes"]),
    }
    n_nodes = coords.shape[0]

    if n_nodes < 2:
        features["anchor_degree_ratio"] = 0.0
        features["first_nonneighbor_rank"] = 0.0
        features["last_true_neighbor_rank"] = 0.0
        for bucket in range(num_buckets):
            features[f"bucket_{bucket}_true_neighbor_fraction"] = 0.0
            features[f"bucket_{bucket}_mean_hop"] = 0.0
            features[f"bucket_{bucket}_inside_small_radius_fraction"] = 0.0
        return features

    adjacency = graph["adjacency"]
    diffs = coords[:, None, :] - coords[None, :, :]
    pairwise = np.sqrt((diffs ** 2).sum(-1))

    # nn(i): each node's own closest other node, used only to rank anchor candidates.
    pairwise_for_nn = pairwise.copy()
    np.fill_diagonal(pairwise_for_nn, np.inf)
    nearest_neighbor = np.argmin(pairwise_for_nn, axis=1)
    nn_small_radius = small_radius[nearest_neighbor]
    nn_small_radius = np.where(np.isfinite(nn_small_radius), nn_small_radius, np.inf)
    anchor = int(np.argmin(nn_small_radius))

    others = [j for j in range(n_nodes) if j != anchor]
    order = sorted(others, key=lambda j: pairwise[anchor, j])
    is_neighbor = [bool(adjacency[anchor, j]) for j in order]

    # Single-source BFS hop distance from the anchor over the real graph, capped at 4.
    hop = {anchor: 0}
    queue = deque([anchor])
    while queue:
        node = queue.popleft()
        if hop[node] >= 4:
            continue
        for neighbor in graph["adjacency_list"][node]:
            if neighbor not in hop:
                hop[neighbor] = hop[node] + 1
                queue.append(neighbor)
    hops = [float(hop.get(j, 4)) for j in order]

    features["anchor_degree_ratio"] = float(np.sum(adjacency[anchor])) / len(others)

    nonneighbor_positions = [pos for pos, flag in enumerate(is_neighbor) if not flag]
    neighbor_positions = [pos for pos, flag in enumerate(is_neighbor) if flag]
    features["first_nonneighbor_rank"] = (nonneighbor_positions[0] / len(others)) if nonneighbor_positions else 1.0
    features["last_true_neighbor_rank"] = (neighbor_positions[-1] / len(others)) if neighbor_positions else 0.0

    anchor_small_radius = small_radius[anchor]
    inside_ball = [
        bool(np.isfinite(anchor_small_radius)) and pairwise[anchor, j] <= anchor_small_radius
        for j in order
    ]

    bucket_indices = np.array_split(np.arange(len(others)), num_buckets)
    for bucket, indices in enumerate(bucket_indices):
        if indices.size == 0:
            features[f"bucket_{bucket}_true_neighbor_fraction"] = 0.0
            features[f"bucket_{bucket}_mean_hop"] = 0.0
            features[f"bucket_{bucket}_inside_small_radius_fraction"] = 0.0
            continue
        features[f"bucket_{bucket}_true_neighbor_fraction"] = float(np.mean([is_neighbor[i] for i in indices]))
        features[f"bucket_{bucket}_mean_hop"] = float(np.mean([hops[i] for i in indices]))
        features[f"bucket_{bucket}_inside_small_radius_fraction"] = float(np.mean([inside_ball[i] for i in indices]))

    return features


def nearest_neighbor_walk_order(coords: np.ndarray) -> list[int]:
    # Greedy tour in embedded space: start at the vertex with the smallest axis-0
    # coordinate (FastMap's first pivot end), then repeatedly hop to the closest
    # unvisited vertex. Ties break by lowest index (np.argmin).
    n_nodes = coords.shape[0]
    if n_nodes == 0:
        return []
    current = int(np.argmin(coords[:, 0]))
    order = [current]
    visited = np.zeros(n_nodes, dtype=bool)
    visited[current] = True
    for _ in range(n_nodes - 1):
        dist = np.linalg.norm(coords - coords[current], axis=1)
        dist[visited] = np.inf
        current = int(np.argmin(dist))
        order.append(current)
        visited[current] = True
    return order


def aggregate_graph_features_fastmap_nn_walk(coords: np.ndarray, graph: dict, max_nodes: int) -> dict:
    # Vector = coordinates of each vertex, in nearest-neighbour walk order, concatenated.
    # Zero-padded to max_nodes vertices so every graph has the same length.
    # num_nodes/k/k_ratio kept because the label depends on k.
    features = {
        "num_nodes": float(graph["num_nodes"]),
        "k":         float(graph["k"]),
        "k_ratio":   0.0 if graph["num_nodes"] == 0 else float(graph["k"]) / float(graph["num_nodes"]),
    }
    dimension = coords.shape[1]
    order = nearest_neighbor_walk_order(coords)
    for step in range(max_nodes):
        point = coords[order[step]] if step < len(order) else np.zeros(dimension)
        for axis in range(dimension):
            features[f"walk_{step}_axis_{axis}"] = float(point[axis])
    return features


def aggregate_graph_features_fastmap_nn_walk_local(coords: np.ndarray, graph: dict, max_nodes: int) -> dict:
    # Same walk as fastmap_nn_walk, but each step also carries the visited vertex's
    # degree and local clustering coefficient. Padding steps are all zeros.
    features = aggregate_graph_features_fastmap_nn_walk(coords, graph, max_nodes)
    order = nearest_neighbor_walk_order(coords)
    degree = graph["adjacency"].sum(axis=1)
    clustering = nx.clustering(to_networkx_graph(graph))
    for step in range(max_nodes):
        if step < len(order):
            vertex = order[step]
            features[f"walk_{step}_degree"] = float(degree[vertex])
            features[f"walk_{step}_clustering"] = float(clustering[vertex])
        else:
            features[f"walk_{step}_degree"] = 0.0
            features[f"walk_{step}_clustering"] = 0.0
    return features


def aggregate_graph_features_fastmap_agreement(
    coords: np.ndarray, small_radius: np.ndarray, large_radius: np.ndarray, graph: dict
) -> dict:
    # Candidate A from the nearest-neighbour redesign: keep the existing coordinate-shape
    # backbone (axis/node-norm/pairwise stats) and only replace the 13 radius-magnitude
    # features with agreement checks between embedded closeness and real adjacency.
    features = {
        "num_nodes": float(graph["num_nodes"]),
        "k":         float(graph["k"]),
        "k_ratio":   0.0 if graph["num_nodes"] == 0 else float(graph["k"]) / float(graph["num_nodes"]),
    }
    for axis in range(coords.shape[1]):
        features.update(safe_stats(coords[:, axis], f"axis_{axis}"))
    node_norms = np.linalg.norm(coords, axis=1)
    features.update(safe_stats(node_norms, "node_norm"))

    n_nodes = coords.shape[0]
    if n_nodes < 2:
        features.update(safe_stats(np.array([0.0]), "embedded_pairwise"))
        features["nn_edge_precision"] = 0.0
        features["mutual_nn_fraction"] = 0.0
        features["separable_fraction"] = 0.0
        features.update(safe_stats(np.array([0.0]), "ball_jaccard"))
        features.update(safe_stats(np.array([0.0]), "nn_dist_norm"))
        return features

    adjacency = graph["adjacency"]
    diffs = coords[:, None, :] - coords[None, :, :]
    pairwise = np.sqrt((diffs ** 2).sum(-1))
    pairwise_array = pairwise[np.triu_indices(n_nodes, k=1)]
    features.update(safe_stats(pairwise_array, "embedded_pairwise"))
    median_pairwise = float(np.median(pairwise_array)) if pairwise_array.size else 0.0

    pairwise_for_nn = pairwise.copy()
    np.fill_diagonal(pairwise_for_nn, np.inf)
    nearest_neighbor = np.argmin(pairwise_for_nn, axis=1)

    is_true_edge = adjacency[np.arange(n_nodes), nearest_neighbor] == 1
    features["nn_edge_precision"] = float(np.mean(is_true_edge))

    is_mutual = nearest_neighbor[nearest_neighbor] == np.arange(n_nodes)
    features["mutual_nn_fraction"] = float(np.mean(is_mutual))

    finite_small = np.isfinite(small_radius)
    finite_large = np.isfinite(large_radius)
    both_finite = finite_small & finite_large
    features["separable_fraction"] = (
        float(np.mean(small_radius[both_finite] < large_radius[both_finite])) if np.any(both_finite) else 0.0
    )

    jaccard = np.zeros(n_nodes, dtype=float)
    for i in range(n_nodes):
        true_neighbors = set(np.nonzero(adjacency[i])[0].tolist())
        if finite_small[i]:
            ball = {j for j in range(n_nodes) if j != i and pairwise[i, j] <= small_radius[i]}
        else:
            ball = set()
        union = true_neighbors | ball
        jaccard[i] = float(len(true_neighbors & ball)) / len(union) if union else 1.0
    features.update(safe_stats(jaccard, "ball_jaccard"))

    nn_dist = pairwise[np.arange(n_nodes), nearest_neighbor]
    nn_dist_norm = nn_dist / median_pairwise if median_pairwise > 0 else np.zeros_like(nn_dist)
    features.update(safe_stats(nn_dist_norm, "nn_dist_norm"))

    return features


def decompose_functional_graph(successor: list[int]) -> dict:
    # Every node has exactly one outgoing edge i -> successor[i], so each weakly
    # connected component contains exactly one directed cycle with trees feeding into it.
    n = len(successor)
    state = [0] * n
    component_id = [-1] * n
    on_cycle = [False] * n
    tail_depth = [0] * n
    cycle_length_of: dict[int, int] = {}
    next_component_id = 0

    for start in range(n):
        if state[start] != 0:
            continue
        path: list[int] = []
        node = start
        while state[node] == 0:
            state[node] = 1
            path.append(node)
            node = successor[node]

        if state[node] == 1:
            cycle_start = path.index(node)
            cycle_nodes = path[cycle_start:]
            comp_id = next_component_id
            next_component_id += 1
            cycle_length_of[comp_id] = len(cycle_nodes)
            for c in cycle_nodes:
                on_cycle[c] = True
                component_id[c] = comp_id
                tail_depth[c] = 0
                state[c] = 2
            for depth, c in enumerate(reversed(path[:cycle_start])):
                component_id[c] = comp_id
                tail_depth[c] = depth + 1
                state[c] = 2
        else:
            comp_id = component_id[node]
            base_depth = tail_depth[node]
            for depth, c in enumerate(reversed(path)):
                component_id[c] = comp_id
                tail_depth[c] = base_depth + depth + 1
                state[c] = 2

    return {
        "component_id": component_id,
        "on_cycle": on_cycle,
        "tail_depth": tail_depth,
        "cycle_length_of": cycle_length_of,
        "num_components": next_component_id,
    }


def aggregate_graph_features_fastmap_structure(
    coords: np.ndarray, small_radius: np.ndarray, large_radius: np.ndarray, graph: dict
) -> dict:
    # Candidate B from the nearest-neighbour redesign: no coordinate-shape numbers at
    # all. Coordinates are used once to build the "every node points to its closest
    # node" arrow graph, then every feature describes that arrow graph and how well it
    # matches the real edges.
    del large_radius
    features = {
        "num_nodes": float(graph["num_nodes"]),
        "k":         float(graph["k"]),
        "k_ratio":   0.0 if graph["num_nodes"] == 0 else float(graph["k"]) / float(graph["num_nodes"]),
    }
    n_nodes = coords.shape[0]
    if n_nodes < 2:
        for name in [
            "components_ratio", "mean_cycle_length_ratio", "on_cycle_fraction",
            "max_tail_depth_ratio", "largest_component_ratio", "largest_cycle_ratio",
            "indeg_zero_fraction", "indeg_one_fraction", "indeg_two_plus_fraction",
            "max_indegree_ratio", "indegree_entropy_norm",
            "nn_edge_precision", "nn_edge_recall", "mutual_and_true_fraction",
            "knn_precision_k2", "knn_precision_k3", "knn_precision_kavgdeg",
            "true_edge_rank_mean", "true_edge_rank_median", "true_edge_rank_p90",
            "nn_hop_1_fraction", "nn_hop_2_fraction", "nn_hop_3_fraction", "nn_hop_4plus_fraction",
        ]:
            features[name] = 0.0
        return features

    adjacency = graph["adjacency"]
    diffs = coords[:, None, :] - coords[None, :, :]
    pairwise = np.sqrt((diffs ** 2).sum(-1))
    pairwise_for_nn = pairwise.copy()
    np.fill_diagonal(pairwise_for_nn, np.inf)
    order = np.argsort(pairwise_for_nn, axis=1)
    nearest_neighbor = order[:, 0]

    # --- functional-graph shape: components, cycles, tails ---
    decomposition = decompose_functional_graph(nearest_neighbor.tolist())
    component_sizes: dict[int, int] = {}
    for comp_id in decomposition["component_id"]:
        component_sizes[comp_id] = component_sizes.get(comp_id, 0) + 1
    cap = 8.0
    cycle_lengths = list(decomposition["cycle_length_of"].values())
    features["components_ratio"] = decomposition["num_components"] / n_nodes
    features["mean_cycle_length_ratio"] = (
        float(np.mean([min(length, cap) for length in cycle_lengths])) / cap if cycle_lengths else 0.0
    )
    features["on_cycle_fraction"] = float(np.mean(decomposition["on_cycle"]))
    features["max_tail_depth_ratio"] = max(decomposition["tail_depth"]) / n_nodes
    features["largest_component_ratio"] = max(component_sizes.values()) / n_nodes
    features["largest_cycle_ratio"] = (max(cycle_lengths) / n_nodes) if cycle_lengths else 0.0

    # --- in-degree distribution of the arrow graph ---
    indegree = np.bincount(nearest_neighbor, minlength=n_nodes).astype(float)
    features["indeg_zero_fraction"] = float(np.mean(indegree == 0))
    features["indeg_one_fraction"] = float(np.mean(indegree == 1))
    features["indeg_two_plus_fraction"] = float(np.mean(indegree >= 2))
    features["max_indegree_ratio"] = float(np.max(indegree)) / (n_nodes - 1)
    probabilities = indegree[indegree > 0] / n_nodes
    entropy = float(-np.sum(probabilities * np.log(probabilities))) if probabilities.size else 0.0
    features["indegree_entropy_norm"] = entropy / np.log(n_nodes) if n_nodes > 1 else 0.0

    # --- arrow graph vs true edges ---
    is_true_edge = adjacency[np.arange(n_nodes), nearest_neighbor] == 1
    features["nn_edge_precision"] = float(np.mean(is_true_edge))
    num_true_edges = int(np.sum(adjacency)) // 2
    recovered = 0
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if adjacency[i, j] == 1 and (nearest_neighbor[i] == j or nearest_neighbor[j] == i):
                recovered += 1
    features["nn_edge_recall"] = (recovered / num_true_edges) if num_true_edges else 0.0

    mutual_pairs = [
        (i, int(nearest_neighbor[i]))
        for i in range(n_nodes)
        if nearest_neighbor[nearest_neighbor[i]] == i and i < nearest_neighbor[i]
    ]
    features["mutual_and_true_fraction"] = (
        float(np.mean([adjacency[i, j] == 1 for i, j in mutual_pairs])) if mutual_pairs else 0.0
    )

    # --- k-NN edge precision sweep ---
    avg_degree = (2.0 * (int(np.sum(adjacency)) // 2)) / n_nodes
    for k in (2, 3):
        k_eff = min(k, n_nodes - 1)
        knn = order[:, :k_eff]
        precision = np.mean([np.mean(adjacency[i, knn[i]]) for i in range(n_nodes)])
        features[f"knn_precision_k{k}"] = float(precision)
    k_avg_eff = min(max(int(round(avg_degree)), 1), n_nodes - 1)
    knn_avg = order[:, :k_avg_eff]
    features["knn_precision_kavgdeg"] = float(np.mean([np.mean(adjacency[i, knn_avg[i]]) for i in range(n_nodes)]))

    # --- rank of the true edge's other endpoint in the closeness ordering ---
    rank_of = np.empty((n_nodes, n_nodes), dtype=float)
    for i in range(n_nodes):
        rank_of[i, order[i]] = np.arange(n_nodes)
    ranks = [
        rank_of[i, j] / (n_nodes - 1)
        for i in range(n_nodes)
        for j in range(n_nodes)
        if i != j and adjacency[i, j] == 1
    ]
    if ranks:
        ranks_arr = np.array(ranks)
        features["true_edge_rank_mean"] = float(np.mean(ranks_arr))
        features["true_edge_rank_median"] = float(np.median(ranks_arr))
        features["true_edge_rank_p90"] = float(np.percentile(ranks_arr, 90))
    else:
        features["true_edge_rank_mean"] = 0.0
        features["true_edge_rank_median"] = 0.0
        features["true_edge_rank_p90"] = 0.0

    # --- real-graph hop distance from each node to its embedded nearest neighbour ---
    hop_distances = shortest_path_distances(graph["adjacency_list"])
    hops = hop_distances[np.arange(n_nodes), nearest_neighbor]
    features["nn_hop_1_fraction"] = float(np.mean(hops == 1))
    features["nn_hop_2_fraction"] = float(np.mean(hops == 2))
    features["nn_hop_3_fraction"] = float(np.mean(hops == 3))
    features["nn_hop_4plus_fraction"] = float(np.mean(hops >= 4))

    return features


ARROW_ONLY_FEATURES = (
    "num_nodes", "k", "k_ratio",
    "components_ratio", "mean_cycle_length_ratio", "on_cycle_fraction",
    "max_tail_depth_ratio", "largest_component_ratio", "largest_cycle_ratio",
    "indeg_zero_fraction", "indeg_one_fraction", "indeg_two_plus_fraction",
    "max_indegree_ratio", "indegree_entropy_norm",
)


def aggregate_graph_features_fastmap_arrows_only(
    coords: np.ndarray, small_radius: np.ndarray, large_radius: np.ndarray, graph: dict
) -> dict:
    # Embedding-only ablation of Candidate B: keep just the arrow-graph shape and
    # in-degree features, which never read the real adjacency, so any gain over
    # fastmap_only comes from the embedding and not from the true edges.
    features = aggregate_graph_features_fastmap_structure(coords, small_radius, large_radius, graph)
    return {name: features[name] for name in ARROW_ONLY_FEATURES}


def aggregate_graph_statistics(graph: dict) -> dict:
    # No-embedding baseline: raw graph-theoretic descriptors read straight from the
    # adjacency matrix, no coordinates involved. Tests whether the embedding pipeline
    # earns its place over the trivial features a reviewer would try first.
    n = graph["num_nodes"]
    features = {
        "num_nodes": float(n),
        "k":         float(graph["k"]),
        "k_ratio":   0.0 if n == 0 else float(graph["k"]) / float(n),
    }
    adjacency = graph["adjacency"]
    degrees = np.asarray(adjacency.sum(axis=1), dtype=float).ravel()
    num_edges = float(degrees.sum() / 2.0)
    possible = n * (n - 1) / 2.0
    features["num_edges"] = num_edges
    features["density"] = 0.0 if possible == 0 else num_edges / possible
    features.update(safe_stats(degrees, "degree"))
    features["degree_median"] = float(np.median(degrees)) if degrees.size else 0.0
    features["degree_p90"] = float(np.percentile(degrees, 90)) if degrees.size else 0.0
    features["max_degree_ratio"] = 0.0 if n < 2 else float(degrees.max()) / (n - 1)
    features["isolated_fraction"] = float(np.mean(degrees == 0)) if degrees.size else 0.0

    nx_graph = to_networkx_graph(graph)
    triangles = sum(nx.triangles(nx_graph).values()) / 3.0
    features["triangle_count"] = float(triangles)
    features["triangles_per_node"] = 0.0 if n == 0 else float(triangles) / n
    features["transitivity"] = float(nx.transitivity(nx_graph)) if n > 0 else 0.0
    features["avg_clustering"] = float(nx.average_clustering(nx_graph)) if n > 0 else 0.0
    components = list(nx.connected_components(nx_graph))
    features["num_components_ratio"] = 0.0 if n == 0 else len(components) / n
    features["largest_component_ratio"] = 0.0 if n == 0 else max((len(c) for c in components), default=0) / n
    return features


def classifier_from_name(name: str, random_state: int):
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=2,
            random_state=random_state,
            class_weight="balanced",
        )
    if name == "svm_rbf":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", SVC(kernel="rbf", C=10.0, probability=True, random_state=random_state, class_weight="balanced")),
            ]
        )
    if name == "logistic_regression":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(C=5.0, max_iter=2000, random_state=random_state, class_weight="balanced")),
            ]
        )
    if name == "mlp":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64, 32),
                        activation="relu",
                        alpha=0.001,
                        max_iter=2000,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if name == "knn":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        )
    raise ValueError(f"Unknown classifier: {name}")


def build_embedding_feature_tables(
    manifest_rows: list[dict],
    artifacts_dir: Path,
    dimension: int,
    directed: bool,
    zero_indexed: bool,
    random_state: int,
    embeddings: list[str],
) -> dict[str, list[dict]]:
    tables = {embedding: [] for embedding in embeddings}

    graphs = []
    for row in manifest_rows:
        graph_path = Path(row["graph_path"])
        if not graph_path.is_absolute():
            graph_path = (ROOT / graph_path).resolve()
        graph = read_graph(graph_path, zero_indexed=zero_indexed, directed=directed)
        graph["label"] = row["label"]
        graph["k"] = row["k"]
        graph["problem"] = row.get("problem", "vertex_cover")
        graphs.append(graph)

    graph2vec_vectors: dict[str, np.ndarray] = {}
    graph2vec_total_time = 0.0
    if "graph2vec_pure" in embeddings:
        graph2vec_vectors, graph2vec_total_time = build_graph2vec_feature_rows(
            graphs=graphs,
            random_state=random_state,
            dimension=dimension,
        )
    if "graph2vec_inductive" in embeddings or "graph2vec_inductive_infer" in embeddings:
        global _G2V_VECTOR_SIZE
        _G2V_VECTOR_SIZE = max(8, dimension)
        for graph in graphs:
            if graph["graph_path"] not in _WL_DOCS:
                _WL_DOCS[graph["graph_path"]] = wl_subtree_document(graph)
    unique_graph_count = max(1, len({graph["graph_path"] for graph in graphs}))
    max_nodes = max((graph["num_nodes"] for graph in graphs), default=0)

    node_embedding_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    fastmap_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    emitted_embedding_time: set[tuple[str, str]] = set()

    total_items = len(graphs) * len(embeddings)
    processed = 0
    loop_start = time.perf_counter()
    _is_tty = sys.stdout.isatty()

    for graph_index, graph in enumerate(graphs):
        for embedding_name in embeddings:
            processed += 1
            elapsed = time.perf_counter() - loop_start
            eta = (elapsed / processed) * (total_items - processed) if processed > 1 else 0.0
            bar_len = 25
            filled = int(bar_len * processed / total_items)
            bar = "#" * filled + "-" * (bar_len - filled)
            line = (
                f"  [{bar}] {processed:>{len(str(total_items))}}/{total_items}"
                f"  {embedding_name:<24}"
                f"  graph {graph_index + 1}/{len(graphs)}"
                f"  {elapsed:5.1f}s elapsed"
                f"  ETA {eta:5.1f}s   "
            )
            if _is_tty:
                print(f"\r{line}", end="", flush=True)
            elif processed == 1 or processed % 500 == 0 or processed == total_items:
                print(line, flush=True)
            if embedding_name == "node2vec_pure":
                cache_key = ("node2vec", graph["graph_path"])
                if cache_key not in node_embedding_cache:
                    node_embedding_cache[cache_key] = run_node2vec_embedding(
                        graph=graph, dimension=dimension, random_state=random_state,
                    )
                coords, small_radius, large_radius, embed_time = node_embedding_cache[cache_key]
                feature_row = aggregate_pure_embedding(coords, graph)
                feature_row["embedding_time_seconds"] = embed_time if cache_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(cache_key)
            elif embedding_name == "node2vec_nn_b":
                cache_key = ("node2vec", graph["graph_path"])
                if cache_key not in node_embedding_cache:
                    node_embedding_cache[cache_key] = run_node2vec_embedding(
                        graph=graph, dimension=dimension, random_state=random_state,
                    )
                coords, small_radius, large_radius, embed_time = node_embedding_cache[cache_key]
                feature_row = aggregate_graph_features_fastmap_structure(coords, small_radius, large_radius, graph)
                timing_key = ("node2vec_nn_b", graph["graph_path"])
                feature_row["embedding_time_seconds"] = embed_time if timing_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(timing_key)
            elif embedding_name == "deepwalk_pure":
                cache_key = ("deepwalk", graph["graph_path"])
                if cache_key not in node_embedding_cache:
                    node_embedding_cache[cache_key] = run_deepwalk_embedding(
                        graph=graph, dimension=dimension, random_state=random_state,
                    )
                coords, small_radius, large_radius, embed_time = node_embedding_cache[cache_key]
                feature_row = aggregate_pure_embedding(coords, graph)
                feature_row["embedding_time_seconds"] = embed_time if cache_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(cache_key)
            elif embedding_name == "deepwalk_nn_b":
                cache_key = ("deepwalk", graph["graph_path"])
                if cache_key not in node_embedding_cache:
                    node_embedding_cache[cache_key] = run_deepwalk_embedding(
                        graph=graph, dimension=dimension, random_state=random_state,
                    )
                coords, small_radius, large_radius, embed_time = node_embedding_cache[cache_key]
                feature_row = aggregate_graph_features_fastmap_structure(coords, small_radius, large_radius, graph)
                timing_key = ("deepwalk_nn_b", graph["graph_path"])
                feature_row["embedding_time_seconds"] = embed_time if timing_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(timing_key)
            elif embedding_name == "graph2vec_pure":
                graph_vector = graph2vec_vectors[graph["graph_path"]]
                feature_row = aggregate_pure_graph2vec(graph_vector, graph)
                timing_key = ("graph2vec", graph["graph_path"])
                feature_row["embedding_time_seconds"] = (
                    graph2vec_total_time / unique_graph_count if timing_key not in emitted_embedding_time else 0.0
                )
                emitted_embedding_time.add(timing_key)
            elif embedding_name in ("graph2vec_inductive", "graph2vec_inductive_infer"):
                # Vector columns are added per split in evaluate_embeddings.
                feature_row = aggregate_pure_graph2vec(np.zeros(0), graph)
                feature_row["embedding_time_seconds"] = 0.0
            elif embedding_name == "fastmap_only":
                cache_key = ("fastmap_python", graph["graph_path"])
                if cache_key not in fastmap_cache:
                    fastmap_cache[cache_key] = run_python_fastmap(
                        graph=graph, dimension=dimension, random_state=random_state,
                    )
                coords, small_radius, large_radius, embed_time = fastmap_cache[cache_key]
                feature_row = aggregate_graph_features_fastmap_only(coords, small_radius, large_radius, graph)
                feature_row["embedding_time_seconds"] = embed_time if cache_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(cache_key)
            elif embedding_name == "fastmap_nn":
                cache_key = ("fastmap_python", graph["graph_path"])
                if cache_key not in fastmap_cache:
                    fastmap_cache[cache_key] = run_python_fastmap(
                        graph=graph, dimension=dimension, random_state=random_state,
                    )
                coords, small_radius, large_radius, embed_time = fastmap_cache[cache_key]
                feature_row = aggregate_graph_features_fastmap_nn(coords, small_radius, large_radius, graph)
                timing_key = ("fastmap_nn", graph["graph_path"])
                feature_row["embedding_time_seconds"] = embed_time if timing_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(timing_key)
            elif embedding_name == "fastmap_nn_a":
                cache_key = ("fastmap_python", graph["graph_path"])
                if cache_key not in fastmap_cache:
                    fastmap_cache[cache_key] = run_python_fastmap(
                        graph=graph, dimension=dimension, random_state=random_state,
                    )
                coords, small_radius, large_radius, embed_time = fastmap_cache[cache_key]
                feature_row = aggregate_graph_features_fastmap_agreement(coords, small_radius, large_radius, graph)
                timing_key = ("fastmap_nn_a", graph["graph_path"])
                feature_row["embedding_time_seconds"] = embed_time if timing_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(timing_key)
            elif embedding_name == "fastmap_nn_b":
                cache_key = ("fastmap_python", graph["graph_path"])
                if cache_key not in fastmap_cache:
                    fastmap_cache[cache_key] = run_python_fastmap(
                        graph=graph, dimension=dimension, random_state=random_state,
                    )
                coords, small_radius, large_radius, embed_time = fastmap_cache[cache_key]
                feature_row = aggregate_graph_features_fastmap_structure(coords, small_radius, large_radius, graph)
                timing_key = ("fastmap_nn_b", graph["graph_path"])
                feature_row["embedding_time_seconds"] = embed_time if timing_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(timing_key)
            elif embedding_name == "fastmap_nn_walk":
                cache_key = ("fastmap_python", graph["graph_path"])
                if cache_key not in fastmap_cache:
                    fastmap_cache[cache_key] = run_python_fastmap(
                        graph=graph, dimension=dimension, random_state=random_state,
                    )
                coords, small_radius, large_radius, embed_time = fastmap_cache[cache_key]
                feature_row = aggregate_graph_features_fastmap_nn_walk(coords, graph, max_nodes)
                timing_key = ("fastmap_nn_walk", graph["graph_path"])
                feature_row["embedding_time_seconds"] = embed_time if timing_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(timing_key)
            elif embedding_name == "fastmap_nn_walk_local":
                cache_key = ("fastmap_python", graph["graph_path"])
                if cache_key not in fastmap_cache:
                    fastmap_cache[cache_key] = run_python_fastmap(
                        graph=graph, dimension=dimension, random_state=random_state,
                    )
                coords, small_radius, large_radius, embed_time = fastmap_cache[cache_key]
                feature_row = aggregate_graph_features_fastmap_nn_walk_local(coords, graph, max_nodes)
                timing_key = ("fastmap_nn_walk_local", graph["graph_path"])
                feature_row["embedding_time_seconds"] = embed_time if timing_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(timing_key)
            elif embedding_name == "fastmap_arrows_only":
                cache_key = ("fastmap_python", graph["graph_path"])
                if cache_key not in fastmap_cache:
                    fastmap_cache[cache_key] = run_python_fastmap(
                        graph=graph, dimension=dimension, random_state=random_state,
                    )
                coords, small_radius, large_radius, embed_time = fastmap_cache[cache_key]
                feature_row = aggregate_graph_features_fastmap_arrows_only(coords, small_radius, large_radius, graph)
                timing_key = ("fastmap_arrows_only", graph["graph_path"])
                feature_row["embedding_time_seconds"] = embed_time if timing_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(timing_key)
            elif embedding_name == "graph_stats":
                start = time.perf_counter()
                feature_row = aggregate_graph_statistics(graph)
                elapsed = time.perf_counter() - start
                timing_key = ("graph_stats", graph["graph_path"])
                feature_row["embedding_time_seconds"] = elapsed if timing_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(timing_key)
            elif embedding_name == "fastmap_shuffled_nn_b":
                cache_key = ("fastmap_python", graph["graph_path"])
                if cache_key not in fastmap_cache:
                    fastmap_cache[cache_key] = run_python_fastmap(
                        graph=graph, dimension=dimension, random_state=random_state,
                    )
                coords, small_radius, large_radius, embed_time = fastmap_cache[cache_key]
                shuffle_rng = np.random.default_rng(abs(hash(graph["graph_path"])) % (2 ** 32))
                shuffled_coords = coords[shuffle_rng.permutation(coords.shape[0])]
                feature_row = aggregate_graph_features_fastmap_structure(shuffled_coords, small_radius, large_radius, graph)
                timing_key = ("fastmap_shuffled_nn_b", graph["graph_path"])
                feature_row["embedding_time_seconds"] = embed_time if timing_key not in emitted_embedding_time else 0.0
                emitted_embedding_time.add(timing_key)
            else:
                raise ValueError(f"Unknown graph-specific embedding method: {embedding_name}")
            feature_row["graph_path"] = graph["graph_path"]
            feature_row["label"] = graph["label"]
            feature_row["embedding"] = embedding_name
            feature_row["problem"] = graph["problem"]
            tables[embedding_name].append(feature_row)

    elapsed_total = time.perf_counter() - loop_start
    done_line = f"  [{'#' * 25}] {total_items}/{total_items}  done  {elapsed_total:.1f}s total{' ' * 30}"
    if _is_tty:
        print(f"\r{done_line}")
    else:
        print(done_line)
    return tables


def evaluate_embeddings(
    embedding_tables: dict[str, list[dict]],
    classifier_name: str,
    test_size: float,
    random_state: int,
) -> tuple[list[dict], list[dict]]:
    embedding_results = []
    prediction_rows = []

    for embedding_name, feature_rows in embedding_tables.items():
        problems = sorted(
            {row.get("problem", "vertex_cover") for row in feature_rows},
            key=lambda problem: (PROBLEM_ORDER.get(problem, 999), problem),
        )
        for problem in problems:
            problem_rows = [row for row in feature_rows if row.get("problem", "vertex_cover") == problem]
            feature_names = [
                key for key in problem_rows[0].keys()
                # embedding_time_seconds is only nonzero on each graph's first row (the
                # smallest k), so as a feature it leaks the label. Keep it for timing only.
                if key not in {"graph_path", "label", "embedding", "problem", "embedding_time_seconds"}
            ]
            X = np.array([[row[name] for name in feature_names] for row in problem_rows], dtype=float)
            y = np.array([row["label"] for row in problem_rows])
            positive_label = "Yes" if "Yes" in set(y) else sorted(set(y))[-1]

            # Graph-level split: all instances from the same graph go to train OR test only
            unique_graphs = list(dict.fromkeys(row["graph_path"] for row in problem_rows))
            rng_split = np.random.default_rng(random_state)
            rng_split.shuffle(unique_graphs)
            n_test_graphs = max(1, int(len(unique_graphs) * test_size))
            test_graphs = set(unique_graphs[-n_test_graphs:])
            train_indices = np.array([i for i, row in enumerate(problem_rows) if row["graph_path"] not in test_graphs])
            test_indices  = np.array([i for i, row in enumerate(problem_rows) if row["graph_path"] in test_graphs])
            g2v_time = 0.0
            if embedding_name in ("graph2vec_inductive", "graph2vec_inductive_infer"):
                train_graph_list = [path for path in unique_graphs if path not in test_graphs]
                test_graph_list = [path for path in unique_graphs if path in test_graphs]
                vectors, g2v_time = inductive_graph2vec_vectors(
                    train_graph_list, test_graph_list, random_state,
                    infer_train=(embedding_name == "graph2vec_inductive_infer"),
                )
                X = np.hstack([X, np.array([vectors[row["graph_path"]] for row in problem_rows])])
            X_train, X_test = X[train_indices], X[test_indices]
            y_train, y_test = y[train_indices], y[test_indices]

            model = classifier_from_name(classifier_name, random_state)
            train_start = time.perf_counter()
            model.fit(X_train, y_train)
            train_time = time.perf_counter() - train_start

            inference_start = time.perf_counter()
            predictions = model.predict(X_test)
            inference_time = time.perf_counter() - inference_start

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(X_test)
                positive_index = list(model.classes_).index(positive_label)
                scores = probabilities[:, positive_index]
            elif hasattr(model, "decision_function"):
                scores = np.asarray(model.decision_function(X_test), dtype=float)
            else:
                scores = np.full(len(test_indices), np.nan, dtype=float)

            total_embedding_time = float(sum(row["embedding_time_seconds"] for row in problem_rows)) + g2v_time
            embedding_results.append(
                {
                    "problem": problem,
                    "embedding": embedding_name,
                    "classifier": classifier_name,
                    "accuracy": accuracy_score(y_test, predictions),
                    "precision": precision_score(y_test, predictions, average="binary", pos_label=positive_label, zero_division=0),
                    "recall": recall_score(y_test, predictions, average="binary", pos_label=positive_label, zero_division=0),
                    "f1": f1_score(y_test, predictions, average="binary", pos_label=positive_label, zero_division=0),
                    "embed_time_seconds": total_embedding_time,
                    "train_time_seconds": train_time,
                    "inference_time_seconds": inference_time,
                    "total_time_seconds": total_embedding_time + train_time + inference_time,
                }
            )

            for row_index, sample_index in enumerate(test_indices):
                prediction_rows.append(
                    {
                        "problem": problem,
                        "embedding": embedding_name,
                        "classifier": classifier_name,
                        "graph_path": problem_rows[sample_index]["graph_path"],
                        "k": problem_rows[sample_index]["k"],
                        "actual_label": y_test[row_index],
                        "predicted_label": predictions[row_index],
                        "score": scores[row_index],
                        "split": "test",
                    }
                )

    return embedding_results, prediction_rows



def create_generated_dataset(
    dataset_dir: Path,
    num_graphs: int,
    dataset_seed: int | None,
    problems: list[str] | None = None,
    size_choices: list[int] | None = None,
    probability_choices: list[float] | None = None,
    k_radius: int = 2,
    graph_type: str = "erdos_renyi",
) -> Path:
    def write_graph_file(path: Path, num_nodes: int, edges: list[tuple[int, int]]) -> None:
        normalized_edges = normalize_undirected_edges(edges)
        with path.open("w", encoding="ascii") as handle:
            handle.write(f"{num_nodes} {len(normalized_edges)}\n")
            for a, b in normalized_edges:
                handle.write(f"{a} {b}\n")

    dataset_dir.mkdir(parents=True, exist_ok=True)
    for existing_path in dataset_dir.iterdir():
        if existing_path.is_file():
            existing_path.unlink()

    manifest_rows = []
    graph_specs: list[tuple[str, int, list[tuple[int, int]]]] = []
    rng = np.random.default_rng(dataset_seed)
    seen_signatures = set()
    problems = problems or ["vertex_cover"]
    size_choices = size_choices or [18, 20, 22, 25]
    probability_choices = probability_choices or [0.2, 0.35, 0.5, 0.65]

    # BA: number of edges each new node attaches to
    ba_m_choices = [2, 3, 4]
    # WS: (k_neighbors, rewiring_probability) pairs
    ws_params = [(4, 0.1), (4, 0.3), (6, 0.1), (6, 0.3), (4, 0.5), (6, 0.5)]

    nx_seed = int(rng.integers(0, 2**31))

    while len(graph_specs) < num_graphs:
        num_nodes = int(rng.choice(size_choices))

        if graph_type == "erdos_renyi":
            edge_probability = float(rng.choice(probability_choices))
            edges = []
            for a in range(1, num_nodes + 1):
                for b in range(a + 1, num_nodes + 1):
                    if rng.random() < edge_probability:
                        edges.append((a, b))
            prefix = "erdos_renyi"

        elif graph_type == "barabasi_albert":
            m = int(rng.choice(ba_m_choices))
            m = min(m, num_nodes - 1)
            nx_g = nx.barabasi_albert_graph(num_nodes, m, seed=nx_seed + len(graph_specs))
            edges = [(a + 1, b + 1) for a, b in nx_g.edges()]
            prefix = "barabasi_albert"

        elif graph_type == "watts_strogatz":
            k_ws, p_ws = ws_params[int(rng.integers(0, len(ws_params)))]
            k_ws = min(k_ws, num_nodes - 1)
            nx_g = nx.watts_strogatz_graph(num_nodes, k_ws, p_ws, seed=nx_seed + len(graph_specs))
            edges = [(a + 1, b + 1) for a, b in nx_g.edges()]
            prefix = "watts_strogatz"

        else:
            raise ValueError(f"Unknown graph_type: {graph_type}")

        signature = graph_signature(num_nodes, edges)
        if signature in seen_signatures:
            continue

        seen_signatures.add(signature)
        graph_specs.append((f"{prefix}_{len(graph_specs):03d}", num_nodes, edges))

    for name, num_nodes, edges in graph_specs:
        graph_path = dataset_dir / f"{name}.txt"
        write_graph_file(graph_path, num_nodes, edges)

        for problem in problems:
            target_value = exact_target_value(problem, num_nodes, edges)
            for k in candidate_ks_for_problem(problem, target_value, num_nodes, k_radius=k_radius):
                manifest_rows.append(
                    {
                        "graph_path": str(graph_path.resolve()),
                        "problem": problem,
                        "k": k,
                        "label": label_for_problem(problem, target_value, k),
                        "exact_target_value": target_value,
                    }
                )

    manifest_path = dataset_dir / "manifest.csv"
    write_csv(manifest_path, manifest_rows)
    return manifest_path


# Two-sided 95% t-distribution critical values, indexed by degrees of freedom (n-1).
# Used to build confidence intervals from a small number of repeated runs.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 14: 2.145, 19: 2.093, 29: 2.045}


def _t_critical_95(df: int) -> float:
    if df <= 0:
        return 0.0
    if df in _T95:
        return _T95[df]
    # Fall back to the nearest tabulated df, or the normal approximation for large df.
    if df > 29:
        return 1.96
    keys = sorted(_T95)
    return _T95[min(keys, key=lambda k: abs(k - df))]


def aggregate_seed_results(per_seed_results: list[list[dict]]) -> list[dict]:
    """Collapse results from repeated seeded runs into mean +/- std and 95% CI rows."""
    metrics = ("accuracy", "precision", "recall", "f1",
               "embed_time_seconds", "train_time_seconds",
               "inference_time_seconds", "total_time_seconds")
    grouped: dict[tuple, dict[str, list]] = {}
    for results in per_seed_results:
        for row in results:
            key = (row["problem"], row["embedding"], row["classifier"])
            bucket = grouped.setdefault(key, {metric: [] for metric in metrics})
            for metric in metrics:
                bucket[metric].append(float(row[metric]))

    aggregated = []
    for (problem, embedding, classifier), bucket in grouped.items():
        n = len(bucket["accuracy"])
        agg = {
            "problem": problem,
            "embedding": embedding,
            "classifier": classifier,
            "n_seeds": n,
        }
        for metric in metrics:
            arr = np.array(bucket[metric], dtype=float)
            mean = float(np.mean(arr))
            std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
            agg[f"{metric}_mean"] = mean
            agg[f"{metric}_std"] = std
            if metric in ("accuracy", "f1"):
                ci = _t_critical_95(n - 1) * std / np.sqrt(n) if n > 1 else 0.0
                agg[f"{metric}_ci95"] = float(ci)
        aggregated.append(agg)
    return aggregated


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare graph embeddings using the same downstream classifier.")
    parser.add_argument(
        "--manifest",
        type=Path,
        help="CSV file with graph_path,k,label columns and an optional problem column. If omitted, a fresh Erdos-Renyi dataset is generated automatically.",
    )
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "ml_artifacts")
    parser.add_argument("--dimension", type=int, default=8)
    parser.add_argument("--test-size", type=float, default=0.33)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-seeds", type=int, default=1, help="Number of repeated runs with different random seeds for statistical rigor (reports mean +/- std and 95%% CI).")
    parser.add_argument("--dataset-seed", type=int, help="Optional seed for reproducible Erdos-Renyi dataset generation.")
    parser.add_argument("--num-graphs", type=int, default=50, help="Number of Erdos-Renyi graphs to generate when no manifest is provided.")
    parser.add_argument("--k-radius", type=int, default=2, help="Range of k values around the optimum to generate (e.g. 2 → opt±2, 3 → opt±3).")
    parser.add_argument(
        "--graph-sizes",
        nargs="+",
        type=int,
        default=[18, 20, 22, 25],
        help="Vertex counts to sample from when generating Erdos-Renyi graphs.",
    )
    parser.add_argument(
        "--edge-probabilities",
        nargs="+",
        type=float,
        default=[0.2, 0.35, 0.5, 0.65],
        help="Edge probabilities to sample from when generating Erdos-Renyi graphs.",
    )
    parser.add_argument(
        "--graph-type",
        default="erdos_renyi",
        choices=["erdos_renyi", "barabasi_albert", "watts_strogatz"],
        help="Graph family to generate for the dataset.",
    )
    parser.add_argument("--directed", action="store_true")
    parser.add_argument("--zero-indexed", action="store_true")
    parser.add_argument(
        "--problems",
        nargs="+",
        default=["vertex_cover"],
        choices=list(SUPPORTED_PROBLEMS),
        help="Decision problems to generate when no manifest is provided.",
    )
    parser.add_argument(
        "--embeddings",
        nargs="+",
        default=["fastmap_only", "node2vec_pure", "deepwalk_pure", "graph2vec_pure"],
        choices=[
            "fastmap_only", "fastmap_nn", "fastmap_nn_a", "fastmap_nn_b", "fastmap_nn_walk", "fastmap_nn_walk_local",
            "fastmap_shuffled_nn_b", "fastmap_arrows_only", "graph_stats",
            "node2vec_pure", "node2vec_nn_b", "deepwalk_pure", "deepwalk_nn_b",
            "graph2vec_pure", "graph2vec_inductive", "graph2vec_inductive_infer",
        ],
        help="Graph-specific embedding backends to compare. Every method is evaluated as a pure embedding (no handcrafted graph-theoretic descriptors).",
    )
    parser.add_argument(
        "--classifier",
        choices=list(SUPPORTED_CLASSIFIERS),
        help="Optional single downstream classifier used for embedding comparison. Ignored if --classifiers is provided.",
    )
    parser.add_argument(
        "--classifiers",
        nargs="+",
        choices=list(SUPPORTED_CLASSIFIERS),
        help="One or more downstream classifiers to evaluate on every embedding. If neither --classifier nor --classifiers is provided, all supported classifiers are run.",
    )
    args = parser.parse_args()

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    graph_type = args.graph_type
    with tempfile.TemporaryDirectory(prefix=f"{graph_type}_graphs_", dir=args.artifacts_dir) as temp_dir_name:
        manifest_path = args.manifest
        print("[1/3] Generating dataset...", flush=True)
        if manifest_path is None:
            temp_dataset_dir = Path(temp_dir_name)
            manifest_path = create_generated_dataset(
                temp_dataset_dir,
                num_graphs=args.num_graphs,
                dataset_seed=args.dataset_seed,
                problems=args.problems,
                size_choices=args.graph_sizes,
                probability_choices=args.edge_probabilities,
                k_radius=args.k_radius,
                graph_type=graph_type,
            )
            print(
                f"Generated {args.num_graphs} {graph_type} graphs for problems {', '.join(args.problems)} "
                f"in temporary workspace {temp_dataset_dir}"
            )

        manifest_rows = load_manifest(manifest_path)

        print(
            f"[2/3] Computing embeddings ({len(manifest_rows)} graph instances "
            f"x {len(args.embeddings)} embedding method(s))...",
            flush=True,
        )
        embedding_tables = build_embedding_feature_tables(
            manifest_rows=manifest_rows,
            artifacts_dir=args.artifacts_dir,
            dimension=args.dimension,
            directed=args.directed,
            zero_indexed=args.zero_indexed,
            random_state=args.random_state,
            embeddings=args.embeddings,
        )
        classifier_names = args.classifiers if args.classifiers else ([args.classifier] if args.classifier else list(SUPPORTED_CLASSIFIERS))
        combined_feature_rows = [row for rows in embedding_tables.values() for row in rows]
        n_seeds = max(1, args.n_seeds)
        seeds = [args.random_state + offset for offset in range(n_seeds)]
        embedding_results = []
        prediction_rows = []
        per_seed_results: list[list[dict]] = []

        total_runs = len(classifier_names) * len(seeds)
        runs_done = 0
        run_loop_start = time.perf_counter()
        _is_tty = sys.stdout.isatty()
        print(
            f"[3/3] Training & evaluating {len(classifier_names)} classifier(s) "
            f"x {len(seeds)} seed(s) = {total_runs} run(s)...",
            flush=True,
        )
        for classifier_name in classifier_names:
            for seed in seeds:
                classifier_results, classifier_predictions = evaluate_embeddings(
                    embedding_tables=embedding_tables,
                    classifier_name=classifier_name,
                    test_size=args.test_size,
                    random_state=seed,
                )
                for row in classifier_results:
                    row["seed"] = seed
                per_seed_results.append(classifier_results)
                embedding_results.extend(classifier_results)
                # Keep per-sample predictions only from the first seed to bound file size.
                if seed == seeds[0]:
                    prediction_rows.extend(classifier_predictions)

                runs_done += 1
                elapsed = time.perf_counter() - run_loop_start
                eta = (elapsed / runs_done) * (total_runs - runs_done) if runs_done > 1 else 0.0
                bar_len = 25
                filled = int(bar_len * runs_done / total_runs)
                bar = "#" * filled + "-" * (bar_len - filled)
                line = (
                    f"  [{bar}] {runs_done:>{len(str(total_runs))}}/{total_runs}"
                    f"  {classifier_name:<20}  seed {seed}"
                    f"  {elapsed:5.1f}s elapsed  ETA {eta:5.1f}s   "
                )
                if _is_tty:
                    print(f"\r{line}", end="", flush=True)
                else:
                    print(line, flush=True)
        if _is_tty:
            print()

        features_path = args.artifacts_dir / "fastmap_features.csv"
        results_path = args.artifacts_dir / "classifier_results.csv"
        predictions_path = args.artifacts_dir / "classifier_predictions.csv"
        write_csv(features_path, combined_feature_rows)
        write_csv(results_path, embedding_results)
        write_csv(predictions_path, prediction_rows)

        print(f"Wrote graph-level features to {features_path}")
        print(f"Wrote embedding comparison to {results_path}")
        print(f"Wrote per-sample predictions to {predictions_path}")

        if n_seeds > 1:
            aggregated = aggregate_seed_results(per_seed_results)
            stats_path = args.artifacts_dir / "classifier_results_stats.csv"
            write_csv(stats_path, aggregated)
            print(f"Wrote aggregated statistics ({n_seeds} seeds) to {stats_path}")
            for row in aggregated:
                print(
                    f"{row['problem']} | {row['embedding']} + {row['classifier']}: "
                    f"accuracy={row['accuracy_mean']:.3f} +/- {row['accuracy_std']:.3f} "
                    f"(95% CI +/-{row['accuracy_ci95']:.3f}), "
                    f"f1={row['f1_mean']:.3f} +/- {row['f1_std']:.3f}"
                )
        else:
            for row in embedding_results:
                print(
                    f"{row['problem']} | {row['embedding']} + {row['classifier']}: "
                    f"accuracy={row['accuracy']:.3f}, f1={row['f1']:.3f}, total_time={row['total_time_seconds']:.3f}s"
                )


if __name__ == "__main__":
    main()
