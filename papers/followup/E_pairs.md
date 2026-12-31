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

