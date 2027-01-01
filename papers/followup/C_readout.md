# Part C: a learnable readout of FastMap coordinates

## Plan (written before running)

**Claim to test.** Does FastMap's geometry add anything over the same model that sees only the edges, and over GIN? With edges as input this model is close to a one-layer GNN with geometric pair features, so a high accuracy alone proves nothing about geometry.

**Model** (`PairNet` in `src/followup/nets.py`). For each ordered pair (v, u): embedded distance, absolute difference on each of the 8 axes, edge flag. A shared MLP maps the token to 64 numbers; mean over u gives one vector per vertex; a second MLP and the mean over v give the graph vector z. The head is the one used for GIN: an MLP on z and the graph inputs. Raw and normalised versions as in part B (raw: also sums, and n, k, k/n; normalised: means and k/n).

**Variants.**

| name | coordinates | redrawn in training | edge flag | pooling | inputs |
|---|---|---|---|---|---|
| fastmap | FastMap | yes | yes | mean | raw, normalised |
| edges only | none | - | yes | mean | raw, normalised |
| node2vec | Node2Vec | yes | yes | mean | raw, normalised |
| deepwalk | DeepWalk | yes | yes | mean | raw, normalised |
| fastmap, fixed | FastMap | no | yes | mean | normalised |
| coordinates only | FastMap | yes | no | mean | normalised |
| shuffled | FastMap, vertices shuffled within the graph | yes | yes | mean | normalised |
| attention | FastMap | yes | yes | attention, 4 heads | normalised |

Redrawing: in every step the model sees one of 16 embeddings of the graph, computed after renumbering the vertices and with a new seed. The test uses the paper's embedding (seed 42, original numbering), which is not among the 16.

**Protocol.** That of part B: grid of four (layers per MLP {2, 3} x learning rate {0.001, 0.004}), 3-fold cross-validation on training graphs, 3 initialisations, 150 epochs, batch 32, dropout 0.1, hidden 64.
- In-family and tested on all shifts: splits 42 to 51 for the decision, 42 to 46 for opt/n.
- Two families, tested on the third: the four main variants, normalised inputs, splits 42 to 46.
- Reference at the large size: fastmap and edges only at 50 vertices. Not at 100 and above (the number of pairs makes it too expensive).

**Comparisons**, paired by split: fastmap minus edges only (decides whether geometry matters); fastmap minus GIN without encoding, GIN with RWSE and the transformer; fastmap minus NN-Graph on the same coordinates; fastmap minus node2vec and deepwalk; fastmap minus shuffled; redrawn minus fixed.

**Checks.** (1) Permuting the rows of X together with the adjacency matrix must not change the output. (2) How much the output changes when FastMap is rerun with another numbering and start vertex: share of decisions that flip, and the accuracy with each rerun. (3) Training and test accuracy with and without redrawing.

No further architectures. Anything added later is marked exploratory.

## Results

All tables: `C_tables.md`. Paired comparisons: `C_checks.md` (in-family) and `C_shift_checks.md` (other family, other size). Single problems: `C_values.csv`. ± is the Nadeau-Bengio 95% interval over splits. Numbers are means over Independent Set, Dominating Set and Clique.

### Answer

**The learned readout works, but it does not show that FastMap is special.**
- **Better than the hand-made readout on the same coordinates? Yes, by about one point** (+0.8 ± 0.4 with normalised inputs, +1.2 ± 0.1 with raw inputs).
- **Better than GIN or the transformer? No.** It is 1.0 to 1.7 points below them. The gap is largest on Barabási-Albert graphs (2 to 3 points).
- **Does the geometry add anything over edges only? A little** (+1.1 ± 0.4 normalised, +0.3 ± 0.2 raw). But with the coordinates shuffled among the vertices the result is almost the same (+0.3 ± 0.3, not significant). So what helps is the overall spread of the embedded distances in a graph, not where each vertex lies.
- **Is FastMap better than Node2Vec or DeepWalk with this readout? Practically no** (Node2Vec +0.3 ± 0.2 normalised, -0.2 ± 0.2 raw).

"Edges only" is a weak opponent: in this model it sees no more than the degree of each vertex. A gain over it says little.

### 1. In-family accuracy (%)

| method | ER | BA | WS | FastMap readout minus this method |
|---|---|---|---|---|
| floor (n, k, k/n) | 74.3 | 83.4 | 86.1 | +12.8 ± 0.6 |
| FastMap + NN-Graph | 93.2 | 91.7 | 95.1 | +0.8 ± 0.4 |
| Node2Vec + NN-Graph | 93.4 | 92.3 | 95.2 | +0.5 ± 0.3 |
| DeepWalk + NN-Graph | 92.9 | 91.2 | 95.3 | +1.0 ± 0.3 |
| Graph2Vec | 90.5 | 90.3 | 94.5 | +2.4 ± 0.6 |
| GIN | 94.6 | 96.0 | 95.9 | -1.4 ± 0.4 |
| GIN + RWSE | 94.9 | 96.2 | 96.4 | -1.7 ± 0.5 |
| transformer | 94.4 | 96.5 | 95.9 | -1.5 ± 0.4 |
| transformer + RWSE | 94.7 | 96.5 | 96.0 | -1.6 ± 0.5 |
| **readout FastMap** | 93.5 | 93.4 | 95.5 | |
| readout Node2Vec | 93.1 | 92.9 | 95.3 | +0.3 ± 0.2 |
| readout DeepWalk | 92.6 | 92.9 | 95.3 | +0.5 ± 0.4 |
| readout edges only | 91.6 | 92.4 | 95.1 | +1.1 ± 0.4 |
| readout FastMap, shuffled | 92.9 | 93.1 | 95.4 | +0.3 ± 0.3 |
| readout FastMap, coordinates only | 91.3 | 91.5 | 94.8 | +1.6 ± 0.4 |
| readout FastMap, not redrawn | 91.3 | 91.3 | 93.1 | +2.2 ± 0.4 |
| readout FastMap, attention | 93.8 | 93.4 | 95.6 | -0.2 ± 0.2 |

Normalised inputs. With raw inputs the picture is similar, except that the readout with edges only comes within 0.3 ± 0.2 points and Node2Vec is level. Predicting the ratio opt/n gives the same picture.

### 2. Checks of the model

- **Order of the vertices.** Renumbering the vertices of 50 graphs (random weights, double precision) changes the output by less than 1e-16, about a trillion times less than the difference between two graphs (`check_invariance.py`). The readout is invariant.
- **Rerunning FastMap** with another numbering and start vertex changes 1.8 to 3.6% of the decisions. The accuracy stays the same (within 0.3 points). Without redrawing in training, 6.2 to 8.4% of the decisions change.
- **Redrawing prevents memorising.** With fixed coordinates the model reaches 100.0% on the training graphs and 91.3, 91.3, 93.1% on the test graphs. With redrawn coordinates it has 94.2, 94.2, 96.3% in training and 93.5, 93.4, 95.5% in the test.
- **Attention pooling** gives no reliable gain over the mean in-family (+0.2 ± 0.2). On an unseen family it is 1.5 ± 0.8 points better with normalised inputs, but on larger graphs its ratio error is higher (8.6 against 5.2).

### 3. Another family (accuracy in %)

| method | one family to another, raw | loss | normalised | loss | two families to the third, normalised | loss |
|---|---|---|---|---|---|---|
| floor (n, k, k/n) | 74.5 | 7.4 ± 1.0 | 73.5 | 7.7 ± 0.8 | 75.2 | 6.1 ± 1.5 |
| FastMap + NN-Graph | 84.5 | 8.7 ± 2.0 | 85.6 | 7.7 ± 0.9 | 84.9 | 8.5 ± 1.2 |
| Node2Vec + NN-Graph | 87.1 | 6.5 ± 0.9 | 87.5 | 6.2 ± 0.6 | 87.0 | 6.7 ± 1.9 |
| DeepWalk + NN-Graph | 86.1 | 7.0 ± 0.4 | 86.2 | 6.9 ± 0.4 | 85.4 | 7.7 ± 0.9 |
| Graph2Vec | 81.9 | 10.2 ± 1.6 | 80.8 | 11.0 ± 0.8 | 81.7 | 10.0 ± 1.6 |
| GIN | 84.4 | 10.9 ± 2.1 | 84.1 | 11.4 ± 2.3 | 87.3 | 8.2 ± 2.4 |
| GIN + RWSE | 85.5 | 10.3 ± 1.8 | 84.9 | 10.9 ± 1.6 | 87.0 | 8.8 ± 1.7 |
| transformer | 85.5 | 9.9 ± 1.1 | 85.7 | 9.9 ± 1.3 | 87.7 | 7.9 ± 2.1 |
| transformer + RWSE | 86.7 | 9.0 ± 1.4 | 87.3 | 8.4 ± 1.3 | 88.2 | 7.6 ± 2.4 |
| readout FastMap | 87.3 | 7.1 ± 0.9 | 85.2 | 9.0 ± 0.4 | 85.7 | 8.4 ± 1.0 |
| readout Node2Vec | 87.5 | 7.0 ± 1.0 | 84.9 | 8.9 ± 0.7 | 84.4 | 9.3 ± 0.9 |
| readout DeepWalk | 86.6 | 7.8 ± 1.0 | 85.2 | 8.4 ± 0.6 | 85.6 | 8.0 ± 2.1 |
| readout edges only | 85.4 | 8.7 ± 0.8 | 84.6 | 8.5 ± 0.7 | 83.2 | 9.9 ± 0.6 |

- **Against the hand-made readout: mixed.** With raw inputs the learned readout is better (+2.8 ± 2.3), with normalised inputs it is level (-0.4 ± 0.6).
- **Against GIN: it loses less** when trained on one family (by 3.8 ± 2.7 points raw, 2.5 ± 2.2 normalised), as the coordinate methods in part B do. With two training families there is no difference.
- **Node2Vec with the hand-made readout stays at least as good** (+0.1 ± 1.5 raw, -2.3 ± 0.6 normalised).
- **Over edges only** the geometry gives +1.9 ± 0.9 raw and nothing clear with normalised inputs (+0.6 ± 0.6).
- **By problem.** With normalised inputs the learned readout is weak on Independent Set (7 to 10 points below the networks) and better than GIN on Dominating Set (+6.5 ± 3.8) and Clique (+3.8 ± 3.1).

### 4. Larger graphs (trained on 18 to 25 vertices, normalised inputs, mean over the larger sets)

| method | decision: ER | BA | WS | ratio error x 100: ER | BA | WS |
|---|---|---|---|---|---|---|
| FastMap + NN-Graph | 63.2 | 56.6 | 69.0 | 5.2 | 4.7 | 2.0 |
| Node2Vec + NN-Graph | 67.6 | 60.7 | 71.0 | 3.8 | 4.7 | 1.9 |
| DeepWalk + NN-Graph | 71.5 | 52.8 | 68.5 | 3.4 | 4.3 | 1.8 |
| GIN | 58.1 | 60.8 | 67.7 | 158.9 | 9.9 | 5.5 |
| transformer + RWSE | 58.2 | 59.9 | 70.0 | 25.6 | 5.1 | 2.9 |
| readout FastMap | 63.3 | 64.2 | 62.1 | 5.1 | 5.1 | 5.2 |
| readout Node2Vec | 58.8 | 55.4 | 61.1 | 8.6 | 7.3 | 4.4 |
| readout DeepWalk | 60.9 | 55.7 | 61.8 | 7.3 | 7.1 | 4.3 |
| readout edges only | 55.0 | 55.3 | 61.4 | 12.1 | 8.1 | 5.6 |
| floor (n, k, k/n) | 58.0 | 58.0 | 63.0 | 12.5 | 8.0 | 6.5 |

- The decision is close to the 60% majority class for every method, as in part B.
- This is the one place where FastMap is ahead of Node2Vec and DeepWalk with the same learned readout: ratio error 5.2 against 6.6 and 6.2 over all nine sets, and 8.1 for edges only. Shuffled FastMap coordinates give 5.4, so here too it is the spread of the distances that transfers, not the position of the vertices.
- It does not help in the end, because the hand-made readout is better still (3.9 for FastMap, 3.6 for Node2Vec, 3.3 for DeepWalk), mainly on Watts-Strogatz graphs.
- With raw inputs the ratio fails on larger graphs for the learned readout too.

## Limits

- One architecture with one variant, a grid of four, 335 training graphs. A larger model or more data could change the gap to GIN.
- At the large size only 50 vertices were trained as a reference for the readout (cost, decided before running).
- Two training families and the ratio task have 5 splits, so those intervals are wide.
- Many comparisons are shown without correction. Single small differences marked as significant should not be used alone.
