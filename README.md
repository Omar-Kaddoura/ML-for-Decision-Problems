# Points2Vec: ML for Graph Decision Problems

**A machine learning approach to NP-hard graph decision problems using fast, lightweight graph embeddings.**

This repository accompanies the paper *"Points2Vec: A Machine Learning Approach for Decision Problems on Graphs"* (Abu-Khzam & Kaddoura, Lebanese American University). It embeds graphs into a low-dimensional space using **FastMap** and trains classifiers to predict the answer to classic NP-hard decision problems — without ever running an exact solver at inference time.

> Given a graph `G` and an integer `k`, does `G` have a Vertex Cover / Independent Set / Dominating Set / Clique of size `k`? Instead of solving this exactly, we embed the graph and let a classifier answer it in milliseconds.

---

## Why FastMap?

Most graph-ML pipelines reach for neural, walk-based embeddings (Node2Vec, DeepWalk) or graph-level neural embeddings (Graph2Vec). Those work, but they're expensive: every graph requires training a Word2Vec-style model over random walks.

**FastMap** instead projects vertices into `ℝ^d` by iteratively picking far-apart pivot points and computing coordinates that approximately preserve shortest-path distance — no training step, no neural network. It turns out this cheap geometric embedding is **competitive with, and often better than**, the expensive learned embeddings, while being **an order of magnitude faster**.

| | Accuracy (competitive) | Speed |
|---|---|---|
| **FastMap** | Best or tied-best on 3/4 problems (Logistic Regression) | **1.57s** for 500 graphs |
| Node2Vec | Close behind FastMap | 42.4s — **~27× slower** |
| DeepWalk | Weakest across all problems | 40.5s — **~26× slower** |
| Graph2Vec | Strongest on Clique | 1.78s — comparable speed |

---

## Visuals

**Metric comparison across embeddings and classifiers** (accuracy, precision, recall, F1):

![Metric comparison by embedding and classifier](old_visuals/multi_model/01_embedding_metric_heatmap.png)

**Pipeline runtime breakdown** — FastMap and Graph2Vec finish in a fraction of a second; the walk-based embeddings (Node2Vec, DeepWalk) spend over a second just training their embedding model per run:

![Time cost per embedding and classifier pipeline](old_visuals/multi_model/02_embedding_time_breakdown.png)

**Accuracy vs. cost trade-off** — the ideal pipeline sits in the top-left (high F1, low time). FastMap + Logistic Regression dominates this corner:

![Embedding and classifier quality vs cost](old_visuals/multi_model/03_embedding_tradeoff.png)

More example outputs (confusion matrices, PCA feature-space projections, per-problem breakdowns for Vertex Cover / Independent Set / Dominating Set / Clique) are available under [`old_visuals/`](old_visuals/). These figures are generated automatically by [`visualize_classifier_results.py`](isolated/Embedding/visualize_classifier_results.py) every time the pipeline runs.

---

## How it works

1. **Generate or load graphs.** Erdős–Rényi, Barabási–Albert, or Watts–Strogatz random graphs are generated on the fly, or supplied via a manifest CSV.
2. **Compute exact labels.** For each graph, branch-and-bound solvers compute the exact optimum for Vertex Cover, Independent Set (via Gallai's theorem), Dominating Set, and Clique (via complement-graph reduction to Independent Set). Decision instances are created by pairing each graph with `k` values around its optimum (`k*-2 … k*+2`), producing balanced yes/no instances near the true decision boundary.
3. **Embed each graph.** Four interchangeable embedding backends are supported:
   - **FastMap** — per-vertex coordinates in `ℝ^d`, plus neighbor-separation radii, summarized into a graph-level feature vector (mean/std/min/max of coordinates, norms, pairwise distances, and radius gaps).
   - **Node2Vec** / **DeepWalk** — random-walk + Word2Vec node embeddings, summarized per-axis.
   - **Graph2Vec** — whole-graph Doc2Vec embedding.
   
   Every method is evaluated as a **pure embedding**: no hand-crafted graph descriptors (density, clustering coefficient, spectral radius, etc.) are mixed in, so the comparison isolates embedding quality alone (see the ablation study in the paper).
4. **Classify.** The graph-level feature vector is fed to a supervised classifier — Logistic Regression, Random Forest, SVM (RBF), or an MLP — trained to predict whether a solution of size `k` exists.
5. **Evaluate without leakage.** Since each graph yields several `k`-instances, splitting is done at the **graph level** (67/33), so no graph's instances appear in both train and test. Every experiment is repeated over multiple random seeds and reported as mean ± std with a 95% confidence interval.

---

## Results

Accuracy (%) under Logistic Regression, mean ± std over ten graph-level train/test splits, 500 Erdős–Rényi graphs (18–25 vertices):

| Embedding | Vertex Cover | Independent Set | Dominating Set | Clique |
|---|---|---|---|---|
| **FastMap**  | **90.2 ± 0.3** | **90.1 ± 0.4** | **94.9 ± 0.5** | 89.6 ± 0.6 |
| Node2Vec     | 89.8 ± 0.8     | 89.7 ± 0.7     | 94.7 ± 0.6     | 88.6 ± 1.0 |
| DeepWalk     | 85.7 ± 0.7     | 83.7 ± 0.9     | 89.9 ± 0.8     | 82.5 ± 0.7 |
| Graph2Vec    | 89.9 ± 0.9     | **90.1 ± 1.0** | 92.6 ± 0.7     | **92.8 ± 0.8** |

Total pipeline runtime (embed + train + infer) on Vertex Cover at 500 graphs:

| Embedding | Time (s) | Relative speed |
|---|---|---|
| **FastMap**  | **1.57** | `1×` (baseline) |
| Node2Vec     | 42.39    | ~27× slower |
| DeepWalk     | 40.50    | ~26× slower |
| Graph2Vec    | 1.78     | ~1.1× slower |

The ranking holds up when the benchmark is regenerated on Barabási–Albert (scale-free) and Watts–Strogatz (small-world) graphs — FastMap stays in the top two in nearly every family/problem combination. Full tables, an ablation study isolating embedding-only vs. hand-crafted structural features, and discussion are in [`paper_latex.txt`](paper_latex.txt).

---

## Repository structure

```
.
├── isolated/Embedding/
│   ├── fastmap_graph_ml_pipeline.py   # Main pipeline: dataset generation, exact solvers,
│   │                                  # embeddings, classifiers, evaluation
│   ├── visualize_classifier_results.py # Generates the plots shown above
│   ├── scalability_experiment.py       # Embedding time vs. graph size (all 4 methods)
│   ├── fastmap_nn_accuracy.py          # Nearest-neighbor fidelity of FastMap vs. dimension
│   ├── fastmap_visual_explainer.py     # Step-by-step visual walkthrough of the FastMap algorithm
│   ├── Embedding.java                  # Standalone Java FastMap embedding CLI
│   └── Algorithms/FastMapEmbedding.java
├── old_visuals/                        # Example figures produced by the pipeline
├── paper_latex.txt                     # Full paper (LaTeX source)
└── requirements.txt
```

---

## Getting started

### Requirements

```
numpy
networkx
gensim
scikit-learn
```

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the pipeline

From `isolated/Embedding/`, the pipeline can generate its own dataset and run the full comparison end to end:

```bash
cd isolated/Embedding

python fastmap_graph_ml_pipeline.py \
  --problems vertex_cover independent_set dominating_set clique \
  --embeddings fastmap_only node2vec_pure deepwalk_pure graph2vec_pure \
  --classifiers logistic_regression random_forest svm_rbf mlp \
  --num-graphs 500 \
  --n-seeds 10 \
  --dimension 8
```

This writes graph-level features, per-sample predictions, and aggregated (mean/std/95% CI) statistics as CSVs to `ml_artifacts/`. Then generate the figures:

```bash
python visualize_classifier_results.py --artifacts-dir ml_artifacts
```

Other useful entry points:

```bash
# Embedding time vs. graph size, across all four embedding methods
python scalability_experiment.py

# How well FastMap's Euclidean space preserves nearest neighbors, per dimension
python fastmap_nn_accuracy.py

# Visual, step-by-step explanation of how FastMap builds its coordinate axes
python fastmap_visual_explainer.py
```

Key flags on the main pipeline:

| Flag | Description |
|---|---|
| `--graph-type` | `erdos_renyi` \| `barabasi_albert` \| `watts_strogatz` |
| `--graph-sizes` / `--edge-probabilities` | Vertex counts / edge probabilities to sample from |
| `--k-radius` | Spread of `k` values generated around each graph's true optimum |
| `--dimension` | FastMap / node embedding dimension (default `8`) |
| `--n-seeds` | Repeated runs for mean ± std ± 95% CI reporting |
| `--manifest` | Supply your own graphs via a CSV instead of generating them |

---

## Citation

```bibtex
@inproceedings{abukhzam2026points2vec,
  title     = {Points2Vec: A Machine Learning Approach for Decision Problems on Graphs},
  author    = {Abu-Khzam, Faisal N. and Kaddoura, Omar},
  institution = {Lebanese American University},
  note      = {Supported by the President's Intramural Research Fund PIRF0056}
}
```
