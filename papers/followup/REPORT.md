# Follow-up study on suggestions 1 to 5

Graphs have 18 to 25 vertices unless stated otherwise. Accuracy is in %, differences are in points, and ± is the 95% interval over splits (Nadeau-Bengio). Averages are over Independent Set, Dominating Set and Clique. Vertex Cover is the same question as Independent Set here, so it is not counted twice.

## Short answers

| suggestion | answer | main number |
|---|---|---|
| 1. Learnable, permutation-invariant readout of FastMap | **Yes, it works, but the gain is small** and FastMap is not needed for it | +0.8 ± 0.4 over the hand-made NN-Graph readout, 1.4 ± 0.4 below GIN |
| 2. Distinguish graphs with the same statistics but different optimum | **Hardly** | 58.3 ± 2.6 and 63.7 ± 2.0 on two sets of pairs (chance 50). GNNs with random-walk encodings: 81 to 87 |
| 3a. From small to larger graphs | **Decision: no, for every method. Ratio opt/n: yes** for FastMap, Node2Vec and DeepWalk | error of opt/n x 100: FastMap 3.9, Node2Vec 3.6, DeepWalk 3.3, best GNN 8.9 (6.3 with outputs limited to 0 to 1), no graph information 8.5 |
| 3b. From one family to another | **Partly.** FastMap does not lose less than Node2Vec | FastMap 85.6 (loses 7.7 ± 0.9), Node2Vec 87.5 (loses 6.2 ± 0.6), GIN 84.1 (loses 11.4 ± 2.3) |
| 4a. One representation for several known problems | **Yes** | shared minus separate encoders: -0.2 ± 0.3 (GIN), +0.1 ± 0.2 (FastMap readout) |
| 4b. A problem not seen in training | **Unclear.** It carries something over, but training from scratch is at least as good | FastMap readout with 25 labelled graphs: +4.1 ± 0.5 over an untrained encoder, -1.4 ± 0.8 against training from scratch |
| 5. Modern GNNs and graph transformers | **They are better on the family they were trained on**, and less reliable outside it | in-family: 2.2 to 2.5 points above FastMap + NN-Graph on average, 4 to 5 points on Barabási-Albert graphs |

**What this means for FastMap.** No part shows that FastMap is better than the other embeddings in general. Its clearest advantage in this study is over Graph2Vec. Node2Vec is as good or better in almost every test. Where geometry helps, shuffling the coordinates among the vertices usually keeps most of the gain. So the useful signal is mainly the overall distribution of embedded distances, not where each vertex lies.

## Which suggestion can carry a second paper?

**Suggestions 3 and 5 together**, as an evaluation paper and not as a "FastMap wins" paper. The possible message:

> GNNs win on the kind of graphs they were trained on. When trained on small graphs and asked for the ratio opt/n on larger ones, simple vertex coordinates with a fixed readout are far more reliable on dense graphs and at least as good on sparse ones.

- **Why this one:** exact labels up to 500 vertices, three families, eight methods, and a large effect on dense graphs. On larger Erdős-Rényi graphs the error is 3.4 to 5.2 for the coordinates and 25.6 for the best GNN (15.6 after limiting its outputs to 0 to 1). On sparse graphs the gap is small: 4.7 against 5.1 on Barabási-Albert and 2.0 against 2.9 on Watts-Strogatz graphs for FastMap and the best GNN.
- **The matched pairs of suggestion 2** fit in as a diagnostic test. They show clearly which methods see beyond simple statistics.
- **Not strong enough alone:** suggestion 1 (a gain of about one point, still below GIN) and suggestion 4 (positive only for known problems).
- **Needed first:** GNNs with a bounded output and other pooling, because part of their failure may be easy to repair; real graphs or more families; and a search of the literature for similar studies, which was not done here.

---

## Tables

### 1. All methods

| method | in-family: ER | BA | WS | one family to another | loss | two families to the third | ratio error x 100 on larger graphs: ER | BA | WS |
|---|---|---|---|---|---|---|---|---|---|
| floor (only n, k, k/n) | 74.3 | 83.4 | 86.1 | 73.5 | 7.7 | 75.2 | 12.5 | 8.0 | 6.5 |
| FastMap + NN-Graph | 93.2 | 91.7 | 95.1 | 85.6 | 7.7 | 84.9 | 5.2 | 4.7 | 2.0 |
| Node2Vec + NN-Graph | 93.4 | 92.3 | 95.2 | 87.5 | 6.2 | 87.0 | 3.8 | 4.7 | 1.9 |
| DeepWalk + NN-Graph | 92.9 | 91.2 | 95.3 | 86.2 | 6.9 | 85.4 | 3.4 | 4.3 | 1.8 |
| Graph2Vec | 90.5 | 90.3 | 94.5 | 80.8 | 11.0 | 81.7 | 11.5 | 6.9 | 4.8 |
| GIN | 94.6 | 96.0 | 95.9 | 84.1 | 11.4 | 87.3 | 158.9 | 9.9 | 5.5 |
| GIN + RWSE | 94.9 | 96.2 | 96.4 | 84.9 | 10.9 | 87.0 | 340.6 | 10.4 | 2.9 |
| transformer | 94.4 | 96.5 | 95.9 | 85.7 | 9.9 | 87.7 | 87.8 | 11.8 | 3.6 |
| transformer + RWSE | 94.7 | 96.5 | 96.0 | 87.3 | 8.4 | 88.2 | 25.6 | 5.1 | 2.9 |
| learned readout, FastMap | 93.5 | 93.4 | 95.5 | 85.2 | 9.0 | 85.7 | 5.1 | 5.1 | 5.2 |
| learned readout, Node2Vec | 93.1 | 92.9 | 95.3 | 84.9 | 8.9 | 84.4 | 8.6 | 7.3 | 4.4 |
| learned readout, DeepWalk | 92.6 | 92.9 | 95.3 | 85.2 | 8.4 | 85.6 | 7.3 | 7.1 | 4.3 |
| learned readout, edges only | 91.6 | 92.4 | 95.1 | 84.6 | 8.5 | 83.2 | 12.1 | 8.1 | 5.6 |

Inputs independent of graph size (k/n, mean pooling). ER = Erdős-Rényi, BA = Barabási-Albert, WS = Watts-Strogatz. RWSE = random-walk structural encoding. Larger graphs: 50 and 100 vertices for ER, 50 to 500 for BA, 50 to 200 for WS. The largest GNN errors come partly from outputs outside 0 to 1. Limited to that range, the GNNs have 15.6 to 33.7 on ER (exploratory, `B_checks.md`).

### 2. The decision on larger graphs (trained on 18 to 25 vertices)

| method | ER 50 | ER 100 | BA 50 | BA 100 | BA 200 | WS 50 | WS 100 | WS 200 |
|---|---|---|---|---|---|---|---|---|
| FastMap + NN-Graph | 70.8 | 55.6 | 77.1 | 53.8 | 48.2 | 85.2 | 66.4 | 55.5 |
| Node2Vec + NN-Graph | 77.7 | 57.4 | 80.8 | 60.9 | 51.8 | 87.4 | 69.3 | 56.3 |
| GIN | 61.7 | 54.5 | 71.9 | 59.3 | 56.2 | 77.9 | 65.3 | 59.7 |
| transformer + RWSE | 62.1 | 54.4 | 78.5 | 59.8 | 52.0 | 79.8 | 68.7 | 61.5 |
| FastMap, trained at that size | 92.9 | 95.6 | 86.9 | 84.4 | 79.4 | 93.0 | 91.4 | 89.2 |

Always giving the majority answer scores 60.0. The task stays learnable at these sizes, but the knowledge from small graphs is not precise enough, because k differs from the optimum by at most 2.

### 3. What the learned readout uses (paired, in-family)

| FastMap readout minus | size-normalised inputs | raw inputs |
|---|---|---|
| FastMap + NN-Graph | +0.8 ± 0.4 | +1.2 ± 0.1 |
| GIN | -1.4 ± 0.4 | -1.0 ± 0.4 |
| same readout, edges only | +1.1 ± 0.4 | +0.3 ± 0.2 |
| same readout, Node2Vec | +0.3 ± 0.2 | -0.2 ± 0.2 |
| same readout, coordinates shuffled among the vertices | +0.3 ± 0.3 | not run |
| same readout, coordinates not redrawn in training | +2.2 ± 0.4 | not run |

### 4. Unseen problem (mean of four held-out problems, paired)

| pretrained frozen encoder minus | model | 25 labelled graphs | 335 labelled graphs |
|---|---|---|---|
| untrained frozen encoder | GIN | -0.2 ± 1.0 | -0.0 ± 0.5 |
| untrained frozen encoder | FastMap readout | +4.1 ± 0.5 | +2.8 ± 0.3 |
| training from scratch | GIN | -1.8 ± 1.4 | -0.7 ± 0.5 |
| training from scratch | FastMap readout | -1.4 ± 0.8 | -0.7 ± 0.5 |
| FastMap + NN-Graph | FastMap readout | +3.0 ± 0.9 | +0.8 ± 0.3 |

The four problems are Independent Set, Dominating Set, Clique and maximum cut. Maximum cut is never used for pretraining.

### 5. Pairs with the same statistics but a different optimum (chance 50)

| method | made by edge swaps (7,114 pairs) | regular graphs (3,717 pairs) |
|---|---|---|
| FastMap + NN-Graph | 51.5 ± 2.2 | 51.1 ± 3.0 |
| learned readout, FastMap | 58.3 ± 2.6 | 63.7 ± 2.0 |
| learned readout, FastMap shuffled (control) | 54.0 ± 1.5 | 62.0 ± 1.2 |
| learned readout, Node2Vec | 55.3 ± 3.4 | 65.6 ± 1.4 |
| Graph2Vec | 52.2 ± 2.4 | 50.7 ± 5.1 |
| GIN | 73.0 ± 3.0 | 50.0 ± 0.0 |
| GIN + RWSE | 84.1 ± 0.8 | 80.8 ± 1.8 |
| transformer + RWSE | 86.8 ± 1.6 | 83.0 ± 0.8 |

## Checks that passed

- The new exact solver agrees with the old one on all 6,000 optima of the 1,500 existing graphs. All 4,500 larger graphs were solved to proven optimality.
- The published results are reproduced: GIN 94.3 (94.2), FastMap + NN-Graph 92.2 (92.2).
- All 10,831 pairs were verified with separate code. GIN without encodings is at exactly 50.0% on the regular pairs, as theory says.
- The learned readout does not depend on the order of the vertices.

## Problems and limits

- **Small training sets:** 335 graphs of 18 to 25 vertices. More data would probably help the learned models most.
- **Only random graphs** from three families. No real graphs.
- **Watts-Strogatz graphs with 500 vertices were dropped** after the pilot, because many could not be solved to proven optimality in 60 seconds.
- **Size and family were never changed together.**
- **Results differ by problem.** On Independent Set FastMap loses more than Node2Vec under a family change, on Clique it loses less. The reports of the parts give each problem.
- **Wide intervals** for two training families, the ratio under a family change, the pairs and the unseen problems (5 splits each).
- **Only the frozen encoder** was tested on unseen problems, not fine-tuning.
- **Many comparisons, no correction.** A single small significant difference should not be used alone.

## Where to find more

| part | report | tables |
|---|---|---|
| A: data and solver | `A_data.md` | `A_datasets.csv` |
| B: generalization | `B_generalization.md` | `B_tables.md`, `B_checks.md` |
| C: learned readout | `C_readout.md` | `C_tables.md`, `C_checks.md`, `C_shift_checks.md` |
| D: several problems | `D_shared.md` | `D_tables.md`, `D_checks.md` |
| E: matched pairs | `E_pairs.md` | `E_tables.md`, `E_checks.md` |

Code is in `src/followup/`. Trained-model outputs are only on the PC (`src/followup/runs/`, ignored by git).
