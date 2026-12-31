# Part B: generalization to larger graphs and to other families

## Plan (written before running)

**Question.** Does FastMap lose less accuracy than the learned embeddings and the GNNs when graph size or graph family changes?

**Data.** Published graphs with 18 to 25 vertices (500 per family; ER, BA, WS) and the larger graphs of part A. Vertex Cover and Independent Set are the same instances (k becomes n-k, same answer), so only Independent Set, Dominating Set and Clique are run and averaged. The only exception is the check against the published GIN number, which uses all four.

**Tasks.** (1) The decision: is the answer for k "yes", with k in opt-2, ..., opt+2 (majority class about 60%). (2) The ratio opt/n, predicted directly; error = mean absolute error of the ratio. The reference point for (2) is always predicting the mean ratio of the training graphs.

**Methods**, each with d = 8:
- FastMap, Node2Vec, DeepWalk with the NN-Graph readout; inductive Graph2Vec (fitted on the training graphs, all vectors inferred).
- GIN and the GraphGPS-style transformer of `src/gnn`, each without encoding and with RWSE.
- Floor: only n, k, k/n (for the ratio task: only n).

**Raw and size-normalised inputs**, fixed in advance and both reported:
- raw: graph inputs n, k, k/n; GNN pooling by mean and sum (the published model).
- normalised: graph input k/n only; GNN pooling by mean only. The NN-Graph features are ratios already.
- For the ratio task the inputs are the same without k and k/n.

**Selection.** Grid of four for every method, chosen by 3-fold cross-validation on the training graphs of a split, mean over the three problems.
- Embeddings and floor: logistic regression, random forest, SVM, MLP with the settings of the paper (ratio task: ridge regression, random forest, support vector regression, MLP regression with matching settings).
- GNNs: depth {2, 4} x learning rate {0.001, 0.004}; hidden 64, dropout 0.1, batch 32, 150 epochs.
- The chosen GNN is retrained from 3 initialisations (5 in the check against the published number); the accuracy of a split is their mean.

**Training sets**, always 335 graphs:
- In-family at 18 to 25 vertices: the training part of the published splits (seeds 42 to 51). Tested on: the test part of the same family; the same split's test part of the two other families; all 500 graphs of every larger size of the same family.
- Two families: 335 graphs, half from the training part of each family, tested on the third family. The number of graphs stays the same, so only the variety changes. Splits 42 to 46.
- Reference for larger sizes: trained on 335 and tested on 165 graphs of the large size (splits 42 to 46). n is constant there, so raw and normalised inputs carry the same information; only the normalised version is run. No reference for the transformer at 200 vertices and for GNNs at 500 vertices (cost).
- Ratio task: splits 42 to 46.

**Numbers reported.**
- In-family and family shift: mean over splits with the Nadeau-Bengio interval.
- Size shift: accuracy on all 500 large graphs, bootstrap interval over the test graphs, and the standard deviation over training runs. Loss = reference minus transferred model on the same test graphs.
- Per problem and family, not only averages.

**Expected difficulty, stated before running.** k stays within 2 of the optimum, so on a graph with 200 vertices a model has to know the optimum to about 1% of n. Decision accuracy may fall to the 60% majority level for every method; the ratio task shows whether anything useful is still transferred.

**Checks.** GIN without encoding must reproduce the published Erdős-Rényi accuracy of 94.2%, and FastMap with NN-Graph the published 92.2% (mean of the four classifiers, four problems).

## Results

All tables: `B_tables.md`. Paired comparisons on the same splits: `B_checks.md`. Single problems: `B_values.csv`. ± is the Nadeau-Bengio 95% interval over splits. The main tables here use the normalised inputs, which suit size changes better; the raw inputs are in `B_tables.md`.

**Checks.** Both published numbers are reproduced on Erdős-Rényi graphs (four problems): GIN 94.3 ± 1.2 (published 94.2), FastMap with NN-Graph 92.2 (published 92.2).

### Answer

**Does FastMap lose less than the others when size or family changes? Not in general.**
- **Against Node2Vec: no.** Node2Vec loses less under a family change and is also more accurate there. DeepWalk is level with FastMap on the decision and slightly better on the ratio.
- **Against Graph2Vec: yes** when training on one family and for the ratio opt/n. With two training families the difference in decision loss is not significant.
- **Against the GNNs: only partly.** With one training family FastMap loses less than GIN (by 3.7 ± 2.6 points), but it ends at about the same accuracy, because GIN starts higher. With two training families the losses are equal and GIN is more accurate. Predicting opt/n, FastMap loses less than GIN under a family change and far less than all GNNs on larger Erdős-Rényi graphs. Against the transformer with RWSE the difference under a family change is not significant (-1.6 ± 2.4).
- **On larger graphs the decision fails for every method** by 100 vertices or a little later. The ratio opt/n still transfers with the coordinate methods.

What does hold is a statement about the readout, not about FastMap: **vertex coordinates with the NN-Graph readout transfer to an unseen Erdős-Rényi family and to larger graphs (ratio) more steadily than GNNs, and FastMap is not the best of these coordinates.**

### 1. Family change, decision (accuracy in %, mean of three problems)

| method | in-family (ER, BA, WS) | one family to another | loss | two families to the third | loss |
|---|---|---|---|---|---|
| floor (n, k, k/n) | 74.3, 83.4, 86.1 | 73.5 | 7.7 ± 0.8 | 75.2 | 6.1 ± 1.5 |
| FastMap + NN-Graph | 93.2, 91.7, 95.1 | 85.6 | 7.7 ± 0.9 | 84.9 | 8.5 ± 1.2 |
| Node2Vec + NN-Graph | 93.4, 92.3, 95.2 | 87.5 | 6.2 ± 0.6 | 87.0 | 6.7 ± 1.9 |
| DeepWalk + NN-Graph | 92.9, 91.2, 95.3 | 86.2 | 6.9 ± 0.4 | 85.4 | 7.7 ± 0.9 |
| Graph2Vec | 90.5, 90.3, 94.5 | 80.8 | 11.0 ± 0.8 | 81.7 | 10.0 ± 1.6 |
| GIN | 94.6, 96.0, 95.9 | 84.1 | 11.4 ± 2.3 | 87.3 | 8.2 ± 2.4 |
| GIN + RWSE | 94.9, 96.2, 96.4 | 84.9 | 10.9 ± 1.6 | 87.0 | 8.8 ± 1.7 |
| transformer | 94.4, 96.5, 95.9 | 85.7 | 9.9 ± 1.3 | 87.7 | 7.9 ± 2.1 |
| transformer + RWSE | 94.7, 96.5, 96.0 | 87.3 | 8.4 ± 1.3 | 88.2 | 7.6 ± 2.4 |

The loss of the floor is small because it has little to lose. It must be read together with the accuracy.

FastMap minus the other method, paired on the same splits (loss: negative means FastMap loses less; * interval excludes 0):

| other method | one family: accuracy | one family: loss | two families: accuracy | two families: loss |
|---|---|---|---|---|
| Node2Vec + NN-Graph | -1.9 ± 0.9 * | +1.6 ± 1.0 * | -2.1 ± 2.2 | +1.8 ± 2.6 |
| DeepWalk + NN-Graph | -0.6 ± 0.8 | +0.8 ± 1.0 | -0.5 ± 0.9 | +0.8 ± 1.5 |
| Graph2Vec | +4.8 ± 0.9 * | -3.2 ± 1.0 * | +3.2 ± 1.9 * | -1.5 ± 1.6 |
| GIN | +1.5 ± 2.5 | -3.7 ± 2.6 * | -2.4 ± 2.2 * | +0.3 ± 1.8 |
| GIN + RWSE | +0.6 ± 1.9 | -3.1 ± 1.6 * | -2.1 ± 2.1 * | -0.3 ± 2.1 |
| transformer | -0.1 ± 1.4 | -2.2 ± 1.2 * | -2.8 ± 2.9 | +0.6 ± 3.1 |
| transformer + RWSE | -1.7 ± 1.4 * | -0.7 ± 1.6 | -3.3 ± 2.5 * | +0.9 ± 1.8 |

**By problem.** The picture is not the same for the three problems. On Independent Set (and so Vertex Cover, the same instances) FastMap loses more than Node2Vec (+5.3 ± 2.1) and DeepWalk (+2.6 ± 1.9), and more than GIN + RWSE and both transformers. On Clique it loses less than every GNN and less than Node2Vec (-1.6 ± 1.1) and DeepWalk (-1.8 ± 1.0). On Dominating Set it loses less than GIN, GIN + RWSE and the plain transformer.

**By direction.** GNNs trained on Erdős-Rényi graphs transfer well (GIN: 93.3 on Barabási-Albert, 92.0 on Watts-Strogatz, against 83.8 and 89.5 for FastMap). GNNs trained on the sparse families fail on Erdős-Rényi graphs (GIN: 76.7 and 71.8, FastMap 85.3 and 86.4, Node2Vec 90.2 and 86.9). So the advantage of the coordinate methods over GNNs comes from the cases with Erdős-Rényi as the unseen family.

### 2. Larger graphs, decision (accuracy in %, trained on 18 to 25 vertices; always answering with the majority class gives 60.0)

| method | ER 50 | ER 100 | BA 50 | BA 100 | BA 200 | BA 500 | WS 50 | WS 100 | WS 200 |
|---|---|---|---|---|---|---|---|---|---|
| floor (n, k, k/n) | 62.2 | 53.8 | 65.3 | 59.5 | 55.5 | 51.8 | 67.6 | 62.5 | 59.0 |
| FastMap + NN-Graph | 70.8 | 55.6 | 77.1 | 53.8 | 48.2 | 47.1 | 85.2 | 66.4 | 55.5 |
| Node2Vec + NN-Graph | 77.7 | 57.4 | 80.8 | 60.9 | 51.8 | 49.2 | 87.4 | 69.3 | 56.3 |
| DeepWalk + NN-Graph | 78.4 | 64.6 | 70.7 | 54.4 | 42.4 | 43.5 | 83.9 | 66.9 | 54.8 |
| Graph2Vec | 68.7 | 59.5 | 71.7 | 63.0 | 53.9 | 48.6 | 79.7 | 73.5 | 64.9 |
| GIN | 61.7 | 54.5 | 71.9 | 59.3 | 56.2 | 55.8 | 77.9 | 65.3 | 59.7 |
| GIN + RWSE | 56.4 | 52.9 | 71.2 | 59.7 | 56.3 | 55.0 | 80.1 | 70.3 | 62.7 |
| transformer | 63.3 | 54.5 | 78.3 | 58.5 | 50.6 | 48.2 | 84.3 | 72.6 | 63.4 |
| transformer + RWSE | 62.1 | 54.4 | 78.5 | 59.8 | 52.0 | 49.1 | 79.8 | 68.7 | 61.5 |
| *trained at that size: FastMap* | 92.9 | 95.6 | 86.9 | 84.4 | 79.4 | 74.6 | 93.0 | 91.4 | 89.2 |
| *trained at that size: GIN* | 94.7 | 96.2 | 93.9 | 91.5 | 86.4 | not run | 94.2 | 92.5 | 89.8 |

- At 50 vertices the coordinate methods keep 71 to 87%, more than GIN on Erdős-Rényi and Watts-Strogatz graphs. FastMap is behind Node2Vec on all three families.
- From 100 vertices on most entries are close to or below the majority class. Differences there have no practical meaning.
- The bootstrap intervals over the 500 test graphs are narrow (below ± 1 point). The spread between training runs is larger: up to 4.6 points for the embeddings and up to 6.3 for the networks.
- The task itself is not hopeless at these sizes: trained on large graphs, the same methods work. The one exception is Barabási-Albert with 500 vertices, where FastMap (74.6) is hardly above the floor (73.7).

### 3. The ratio opt/n (mean absolute error x 100, lower is better)

| method | in-family (ER, BA, WS) | family change | larger ER | larger BA | larger WS |
|---|---|---|---|---|---|
| always the mean ratio of the training graphs or n only | 6.7, 4.1, 3.5 | 7.3 | 12.5 | 8.0 | 6.5 |
| FastMap + NN-Graph | 2.0, 2.2, 1.6 | 3.7 | 5.2 | 4.7 | 2.0 |
| Node2Vec + NN-Graph | 1.9, 2.1, 1.6 | 3.1 | 3.8 | 4.7 | 1.9 |
| DeepWalk + NN-Graph | 2.0, 2.3, 1.6 | 3.5 | 3.4 | 4.3 | 1.8 |
| Graph2Vec | 2.8, 2.8, 1.9 | 5.5 | 11.5 | 6.9 | 4.8 |
| GIN | 1.7, 1.4, 1.4 | 10.5 | 158.9 | 9.9 | 5.5 |
| transformer + RWSE | 1.6, 1.3, 1.4 | 4.8 | 25.6 | 5.1 | 2.9 |

- The coordinate methods still know the ratio on larger graphs far better than the floor. FastMap is third of the three, but the gaps are small.
- The GNNs are best in-family and fail on dense graphs they were not trained for. Part of the very large numbers comes from outputs outside the possible range 0 to 1. **Exploratory, added after seeing this:** with all predictions limited to that range, the GIN error on larger Erdős-Rényi graphs is 24.1 and the transformer with RWSE has 15.6, still far behind FastMap (5.2). The conclusion does not change.
- With raw inputs the ratio fails for all methods on larger graphs, because n itself is far outside the training range. This is why the normalised inputs matter.

## Limits

- Vertex Cover and Independent Set are the same instances, so they count as one piece of evidence.
- The largest graphs with a family comparison have 18 to 25 vertices. Family and size were not changed at the same time.
- Two training families: 5 splits, so those intervals are wide.
- The networks have no protection against outputs outside the range of the training graphs. A bounded output or another pooling might help them. This was not tuned, for any method.
- No reference trained at the large size for the transformer at 200 and for GNNs at 500 vertices (cost, decided before running).
