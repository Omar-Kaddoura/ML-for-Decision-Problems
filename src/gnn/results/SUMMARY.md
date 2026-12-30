# GNN baselines and FastMap as a positional encoding

**Finding: FastMap does not work as a positional encoding (PE) on the ER dataset.** The paper's coordinates lower accuracy by 1.8 points in GIN and 2.2 in a graph transformer, on all 10 seeds. This supports option (b), merging the two papers, over the ICML story.

## Setup
Same 500 ER graphs (n = 18 to 25), labels and ten graph-level splits (seeds 42 to 51) as the papers. Each cell is the mean accuracy in % over 10 seeds with a 95% CI. Hyperparameters (depth 2 or 4, learning rate 1e-3 or 4e-3) are chosen by 3-fold CV on training graphs only, with the same grid, size and epochs for every variant. Each seed averages 5 initialisations. k, k/n and n enter before the final MLP. "GPS" is a small GraphGPS-style transformer (GIN layer plus global attention).

## Accuracy
| Encoding (d = 8) | GIN | GPS |
|---|---|---|
| RWSE | 94.8 ± 0.3 | 94.5 ± 0.4 |
| Random, resampled | 94.5 ± 0.4 | 94.2 ± 0.4 |
| FastMap, redrawn during training | 94.3 ± 0.4 | 94.2 ± 0.4 |
| None | 94.2 ± 0.4 | 94.1 ± 0.3 |
| LapPE | 94.2 ± 0.4 | 94.3 ± 0.4 |
| **FastMap, paper coordinates** | **92.4 ± 0.3** | **91.9 ± 0.3** |

| Classical features | Best classifier by CV | Mean of 4 classifiers (as in the papers) |
|---|---|---|
| graph_stats + fastmap_nn_b | 94.0 ± 0.2 | 93.2 ± 0.1 |
| graph_stats | 93.6 ± 0.3 | 93.6 ± 0.3 |
| fastmap_nn_b | 92.9 ± 0.4 | 92.2 ± 0.2 |
| n and k only | 73.0 ± 0.6 | 72.8 ± 0.5 |

Per-problem numbers and all paired contrasts are in `tables.md`.

## What the numbers say
The ten test sets overlap, so the ± values below are paired 95% CIs corrected for that (Nadeau-Bengio).
- **FastMap hurts.** Against no PE: GIN -1.79 ± 0.75, GPS -2.21 ± 0.82.
- **The cause is overfitting.** GIN reaches 99.9% on its own training graphs with FastMap and 95.7% without (3 seeds, one configuration). Redrawing the coordinates during training removes the loss, but the gain over no PE is about zero (GIN +0.07 ± 0.37, GPS +0.05 ± 0.47).
- **No PE helps much here.** RWSE is best, but its gain over no PE is within the corrected CI (GIN +0.53 ± 0.81, GPS +0.37 ± 0.79).
- **GNNs beat graph_stats only narrowly.** Plain GIN +0.65 ± 0.85 (not significant), GIN + RWSE +1.18 ± 0.78.
- **FastMap may add a little to graph_stats** in classical models: +0.36 ± 0.56, 8 of 10 seeds, not significant.
- **A threshold head** (logit = w k + f(graph)) did not help: GIN without PE falls from 94.2 to 93.4.

## Encoding time (ms per graph, one CPU thread)
| | FastMap, paper code | FastMap, BFS from pivots only | LapPE | RWSE |
|---|---|---|---|---|
| ER dataset (n = 18 to 25) | 0.56 | 2.80 | 0.05 | 0.03 |
| n = 1000 | 218 | 7.4 | 11.8 | 63 |
| n = 3000 | 2010 | 22.9 | 52.1 | 624 |
| n = 10000 | not run | 65.4 | 255 | not run |

LapPE is dense on the ER dataset and sparse Lanczos above it; the larger graphs are single ER graphs with average degree 10. FastMap is the slowest PE at this paper's scale and the cheapest only on large graphs (it is ahead at n = 1000, behind at n = 100), with the pivot-only version.

## Limits
- One dataset: small ER graphs. This does not rule out a benefit on large or structured graphs.
- Training uses a dense PyTorch implementation, for speed. The GIN layer and RWSE match PyTorch Geometric; LapPE matches up to sign except on 10 graphs with repeated eigenvalues. The attention layer has invariance checks but no PyG comparison.
- Classical baselines reproduce the papers: graph_stats within 0.06 points in every cell, fastmap_nn_b within 0.6 points in single SVM and MLP cells.
- GNNs use 3 inner folds, classical models 5.

Reproduce with `src/gnn/run_all.sh`.
