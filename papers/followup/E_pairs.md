# Part E. Same statistics, different optimum

## Plan (written before running)

**Question.** Two graphs agree on all simple statistics but have different optima. Can a method tell which optimum is larger? Chance is 50%.

**Set 1, "swap".** For each of the 1,500 published graphs (the source) we draw 1,500 candidates. Every candidate starts from the source and gets the same number of random degree-preserving edge swap attempts (0.2 times the number of edges). Two candidates form a pair if they have exactly the same number of triangles, average clustering (compared as an integer, not as a rounded number), diameter (largest finite distance) and number of components. n, number of edges and degree sequence are the same by construction and are checked again. The original graph itself is never part of a pair. Both graphs of a pair come from the same random procedure, so "original or swapped" cannot give anything away. At most 2 pairs per source and problem.

**Set 2, "regular".** Random regular graphs with n in {18, 20, 22, 24} and degree in {3, 4, 5, 6}, paired with equal n, degree, triangles, diameter and components. 1-WL cannot tell two such graphs apart. Each graph is in at most one pair per problem. At most 100 pairs per problem, n and degree.

**Checks.** All statistics of every pair are computed again with networkx, all optima again with the integer program, and every pair is tested for isomorphism.

**Problems.** Independent Set (Vertex Cover is the same question with the answer reversed), Dominating Set, Clique. A problem with fewer than 150 pairs in a set is not trained.

**Split.** By source graph, with the published 335/165 split inside each family, seeds 42 to 46. All pairs of one source are on the same side. One model per problem is trained on the three families together and tested per family. The regular set is split by pair. The order inside a pair is random.

**Methods.** Every learned network gives one score per graph, and the graph with the higher score is the answer. This makes the answer independent of the order. Loss: logistic loss on the difference of the scores.
- Part C readout on FastMap, Node2Vec and DeepWalk coordinates, redrawn during training
- GIN, GIN with RWSE, transformer with RWSE
- NN-Graph features of FastMap, Node2Vec and DeepWalk, and Graph2Vec vectors, with the four classifiers on the difference of the two feature vectors (each training pair is used in both orders)

Same grid of four configurations, 3-fold cross-validation inside the training sources, 2,500 steps, 3 initialisations. Equal scores (difference below 1e-5 of the spread) count as half.

**Controls.**
- FastMap coordinates shuffled among the vertices
- Readout with edges only: it sees no more than the degrees, so it must be at chance on both sets
- GIN without encodings must be at chance on the regular set
- A graph against a renumbered copy of itself: the size of the score difference, compared with the difference inside real pairs. This is the part of a "difference" that is only noise.

**Reading.** A method "can tell" if its 95% interval over splits is above 50%.


## Results

All tables: `E_tables.md`. Paired comparisons on the same test pairs: `E_checks.md`. ± is the Nadeau-Bengio 95% interval over five splits. Chance is 50%.

### Answer

**Can a method see more than the simple statistics? Yes, but FastMap sees little of it.**
- **The NN-Graph readout of the paper does not see it.** With FastMap it is at chance on both sets (51.5 ± 2.2 and 51.1 ± 3.0).
- **The learned readout on FastMap is above chance, but weak:** 58.3 ± 2.6 on the swap pairs and 63.7 ± 2.0 on the regular pairs.
- **Networks that use the edges together with random-walk encodings (RWSE) see it well:** 84.1 and 86.8 on the swap pairs, 80.8 and 83.0 on the regular pairs.

So this test does not support a claim that FastMap geometry carries information that other methods miss.

### Pairs and checks

- Swap set: 7,114 pairs (between 501 and 1,000 for each family and problem). Regular set: 3,717 pairs (1,600 Independent Set, 1,206 Dominating Set, 911 Clique). In nearly all pairs the two optima differ by exactly 1.
- All 10,831 pairs were checked again with other code (statistics, optima, not isomorphic): 0 failures.
- The controls are where they must be: GIN without encodings is at exactly 50.0% on the regular pairs, and the readout with edges only is at 50.0% on both sets. The pairs therefore leak nothing.

### Accuracy (%)

| method | swap: IS | swap: DS | swap: Clique | swap: mean | regular: IS | regular: DS | regular: Clique | regular: mean |
|---|---|---|---|---|---|---|---|---|
| readout FastMap | 57.6 | 58.0 | 59.2 | 58.3 ± 2.6 | 73.0 | 61.2 | 56.8 | 63.7 ± 2.0 |
| GIN | 83.4 | 79.8 | 55.7 | 73.0 ± 3.0 | 50.0 | 50.0 | 50.0 | 50.0 ± 0.0 |
| GIN + RWSE | 92.2 | 82.5 | 77.5 | 84.1 ± 0.8 | 85.2 | 73.0 | 84.3 | 80.8 ± 1.8 |
| transformer + RWSE | 94.2 | 82.0 | 84.2 | 86.8 ± 1.6 | 84.8 | 74.5 | 89.6 | 83.0 ± 0.8 |
| readout Node2Vec | 52.0 | 53.5 | 60.4 | 55.3 ± 3.4 | 58.9 | 54.3 | 83.4 | 65.6 ± 1.4 |
| readout DeepWalk | 50.3 | 52.6 | 52.0 | 51.7 ± 2.1 | 59.3 | 52.4 | 71.8 | 61.2 ± 3.2 |
| readout FastMap, shuffled (control) | 54.6 | 51.5 | 55.9 | 54.0 ± 1.5 | 71.3 | 61.5 | 53.1 | 62.0 ± 1.2 |
| readout edges only (control) | 50.0 | 50.0 | 50.0 | 50.0 ± 0.0 | 50.0 | 50.0 | 50.0 | 50.0 ± 0.0 |
| NN-Graph FastMap | 51.0 | 52.2 | 51.5 | 51.5 ± 2.2 | 53.0 | 53.7 | 46.5 | 51.1 ± 3.0 |
| NN-Graph Node2Vec | 54.6 | 52.3 | 51.9 | 52.9 ± 3.1 | 55.0 | 49.3 | 60.2 | 54.8 ± 1.6 |
| NN-Graph DeepWalk | 50.2 | 50.0 | 50.2 | 50.1 ± 1.1 | 58.6 | 52.8 | 56.5 | 56.0 ± 1.2 |
| NN-Graph FastMap, shuffled (control) | 50.3 | 49.6 | 50.5 | 50.1 ± 5.0 | 52.7 | 48.0 | 49.2 | 50.0 ± 1.0 |
| Graph2Vec | 54.1 | 53.0 | 49.6 | 52.2 ± 2.4 | 50.8 | 50.1 | 51.3 | 50.7 ± 5.1 |

The swap columns are means over the three families; every family is in `E_tables.md`.

### What the numbers say

- **Learned readout against hand-made readout.** On the same FastMap coordinates the learned readout is 6.7 ± 2.9 points better on swap pairs and 12.6 ± 4.3 on regular pairs. The 27 hand-made features lose what is needed here.
- **Is it the position of each vertex?** On swap pairs partly: shuffling the coordinates among the vertices costs 4.2 ± 3.0 points. On regular pairs no: shuffling costs only 1.7 ± 2.7 points (not significant). There the signal is the overall distribution of embedded distances, not where a given vertex lies relative to its neighbours.
- **FastMap against the walk embeddings, same learned readout.** On swap pairs FastMap is better than DeepWalk (+6.6 ± 3.2) and level with Node2Vec (+3.0 ± 3.8). On regular pairs it is better on Independent Set and Dominating Set and clearly worse on Clique (56.8 against 83.4 for Node2Vec).
- **GIN and Clique.** GIN without encodings does well on swap pairs for Independent Set and Dominating Set, but hardly beats chance on Clique (55.7). There the encodings or attention are needed.
- **Noise.** For a graph and a renumbered copy of itself, the learned FastMap score differs by 0.76 (swap) and 0.65 (regular) of the typical difference inside a real pair. For the NN-Graph features it is 0.92 to 0.99. Most of the difference that the embeddings show between two such graphs is therefore only the randomness of the embedding.

## Limits

- "Same statistics" means the statistics in the plan. Others, such as the number of 4-cycles, may differ inside a pair, and RWSE can use them.
- Nearly all pairs differ by 1 in the optimum, so this is the hardest version of the question.
- The swap pairs are taken from rewired graphs, not from the original families.
- Independent Set and Vertex Cover are the same question here and count once.
