# Part B: paired comparisons

**Decision, one family to another: FastMap minus the other method** (accuracy, positive = FastMap better; loss: negative = FastMap loses less; * = interval excludes 0)

| other method | raw: level | raw: loss | norm: level | norm: loss | norm loss, IS | norm loss, DS | norm loss, Clique |
|---|---|---|---|---|---|---|---|
| floor (n, k, k/n) | +10.0 ± 2.0 * | +1.3 ± 1.8 | +12.1 ± 1.4 * | +0.0 ± 1.4 | +2.6 ± 5.9 | -1.9 ± 2.8 | -0.7 ± 4.1 |
| Node2Vec + NN-Graph | -2.6 ± 2.4 * | +2.2 ± 2.4 | -1.9 ± 0.9 * | +1.6 ± 1.0 * | +5.3 ± 2.1 * | +1.0 ± 1.0 * | -1.6 ± 1.1 * |
| DeepWalk + NN-Graph | -1.6 ± 2.1 | +1.7 ± 2.1 | -0.6 ± 0.8 | +0.8 ± 1.0 | +2.6 ± 1.9 * | +1.8 ± 1.0 * | -1.8 ± 1.0 * |
| Graph2Vec | +2.6 ± 2.0 * | -1.5 ± 2.1 | +4.8 ± 0.9 * | -3.2 ± 1.0 * | -6.2 ± 2.5 * | -1.1 ± 1.5 | -2.3 ± 0.9 * |
| GIN | +0.1 ± 2.2 | -2.2 ± 2.2 * | +1.5 ± 2.5 | -3.7 ± 2.6 * | +1.0 ± 2.7 | -5.9 ± 4.6 * | -6.1 ± 3.2 * |
| GIN + RWSE | -1.0 ± 1.7 | -1.6 ± 1.7 | +0.6 ± 1.9 | -3.1 ± 1.6 * | +2.0 ± 1.6 * | -4.4 ± 3.0 * | -7.0 ± 2.0 * |
| transformer | -1.0 ± 2.3 | -1.2 ± 2.2 | -0.1 ± 1.4 | -2.2 ± 1.2 * | +2.2 ± 1.5 * | -3.7 ± 3.0 * | -5.0 ± 2.4 * |
| transformer + RWSE | -2.2 ± 1.7 * | -0.3 ± 1.4 | -1.7 ± 1.4 * | -0.7 ± 1.6 | +3.4 ± 1.5 * | -1.9 ± 4.4 | -3.5 ± 2.2 * |

**Decision, two families to the third: FastMap minus the other method** (accuracy, positive = FastMap better; loss: negative = FastMap loses less; * = interval excludes 0)

| other method | raw: level | raw: loss | norm: level | norm: loss | norm loss, IS | norm loss, DS | norm loss, Clique |
|---|---|---|---|---|---|---|---|
| floor (n, k, k/n) | +7.9 ± 2.7 * | +3.3 ± 2.0 * | +9.7 ± 1.7 * | +2.4 ± 1.7 * | +3.5 ± 3.9 | +2.3 ± 3.3 | +1.3 ± 3.3 |
| Node2Vec + NN-Graph | -2.6 ± 3.3 | +2.2 ± 3.5 | -2.1 ± 2.2 | +1.8 ± 2.6 | +6.5 ± 4.7 * | -0.8 ± 3.3 | -0.2 ± 1.3 |
| DeepWalk + NN-Graph | -0.9 ± 2.5 | +1.1 ± 2.8 | -0.5 ± 0.9 | +0.8 ± 1.5 | +3.9 ± 2.8 * | +0.8 ± 2.4 | -2.3 ± 2.6 |
| Graph2Vec | +1.8 ± 2.7 | -0.6 ± 3.3 | +3.2 ± 1.9 * | -1.5 ± 1.6 | -4.0 ± 4.3 | +1.9 ± 3.4 | -2.3 ± 2.3 * |
| GIN | -2.9 ± 4.1 | +0.8 ± 4.0 | -2.4 ± 2.2 * | +0.3 ± 1.8 | +4.9 ± 1.6 * | -0.6 ± 5.3 | -3.3 ± 3.3 |
| GIN + RWSE | -3.1 ± 2.7 * | +0.6 ± 2.5 | -2.1 ± 2.1 * | -0.3 ± 2.1 | +4.2 ± 5.0 | -0.6 ± 4.0 | -4.6 ± 2.0 * |
| transformer | -3.9 ± 3.7 * | +1.6 ± 3.5 | -2.8 ± 2.9 | +0.6 ± 3.1 | +5.1 ± 7.1 | +0.8 ± 1.7 | -4.1 ± 4.2 |
| transformer + RWSE | -3.9 ± 4.0 | +1.3 ± 3.9 | -3.3 ± 2.5 * | +0.9 ± 1.8 | +6.8 ± 5.3 * | -0.6 ± 6.8 | -3.4 ± 4.2 |

**Ratio, one family to another: FastMap minus the other method** (error x 100, negative = FastMap better; loss: negative = FastMap loses less; * = interval excludes 0)

| other method | raw: level | raw: loss | norm: level | norm: loss | norm loss, IS | norm loss, DS | norm loss, Clique |
|---|---|---|---|---|---|---|---|
| floor (n, k, k/n) | -3.5 ± 0.2 * | -0.9 ± 0.2 * | -3.6 ± 0.2 * | -0.8 ± 0.2 * | -1.9 ± 0.5 * | +0.3 ± 0.1 * | -0.6 ± 0.3 * |
| Node2Vec + NN-Graph | +0.6 ± 0.0 * | +0.5 ± 0.1 * | +0.6 ± 0.1 * | +0.5 ± 0.1 * | +1.4 ± 0.3 * | +0.2 ± 0.1 * | -0.1 ± 0.1 |
| DeepWalk + NN-Graph | +0.2 ± 0.1 * | +0.3 ± 0.1 * | +0.2 ± 0.1 * | +0.3 ± 0.1 * | +0.8 ± 0.3 * | +0.3 ± 0.0 * | -0.3 ± 0.1 * |
| Graph2Vec | -1.5 ± 0.3 * | -1.3 ± 0.2 * | -1.8 ± 0.3 * | -1.2 ± 0.3 * | -2.9 ± 0.6 * | -0.3 ± 0.4 | -0.4 ± 0.1 * |
| GIN | -5.6 ± 3.1 * | -6.0 ± 3.1 * | -6.8 ± 6.0 * | -7.2 ± 5.9 * | -5.9 ± 13.2 | -2.3 ± 1.2 * | -13.4 ± 7.3 * |
| GIN + RWSE | -7.2 ± 6.2 * | -7.8 ± 6.2 * | -6.8 ± 11.0 | -7.3 ± 10.9 | -6.7 ± 7.6 | -2.3 ± 4.8 | -13.0 ± 23.3 |
| transformer | -9.7 ± 12.2 | -10.2 ± 12.2 | -8.4 ± 12.4 | -8.8 ± 12.4 | -9.2 ± 26.1 | -7.4 ± 10.2 | -9.8 ± 8.7 * |
| transformer + RWSE | -1.0 ± 1.5 | -1.5 ± 1.4 * | -1.1 ± 2.4 | -1.6 ± 2.4 | -1.7 ± 2.7 | -1.1 ± 3.4 | -2.0 ± 3.1 |

**Ratio, two families to the third: FastMap minus the other method** (error x 100, negative = FastMap better; loss: negative = FastMap loses less; * = interval excludes 0)

| other method | raw: level | raw: loss | norm: level | norm: loss | norm loss, IS | norm loss, DS | norm loss, Clique |
|---|---|---|---|---|---|---|---|
| floor (n, k, k/n) | -2.7 ± 0.2 * | -0.0 ± 0.2 | -2.8 ± 0.3 * | +0.0 ± 0.2 | -0.4 ± 0.7 | +0.8 ± 0.3 * | -0.4 ± 0.2 * |
| Node2Vec + NN-Graph | +0.7 ± 0.4 * | +0.6 ± 0.4 * | +0.6 ± 0.5 * | +0.5 ± 0.6 | +1.6 ± 1.2 * | -0.1 ± 0.5 | +0.1 ± 0.1 |
| DeepWalk + NN-Graph | +0.3 ± 0.3 * | +0.3 ± 0.3 * | +0.3 ± 0.3 | +0.3 ± 0.3 | +1.0 ± 0.9 * | +0.2 ± 0.4 | -0.4 ± 0.4 |
| Graph2Vec | -1.4 ± 0.5 * | -1.2 ± 0.4 * | -1.7 ± 0.5 * | -1.1 ± 0.4 * | -3.2 ± 1.4 * | +0.5 ± 0.5 | -0.5 ± 0.5 * |
| GIN | -4.0 ± 6.9 | -4.5 ± 6.9 | -3.6 ± 5.9 | -4.1 ± 5.9 | -0.9 ± 3.7 | -2.9 ± 8.2 | -8.5 ± 10.3 |
| GIN + RWSE | -2.6 ± 3.1 | -3.1 ± 3.0 * | -2.5 ± 2.5 | -3.0 ± 2.5 * | -2.6 ± 2.7 | -2.4 ± 5.9 | -3.9 ± 2.0 * |
| transformer | -0.7 ± 2.0 | -1.2 ± 2.0 | -1.8 ± 3.9 | -2.3 ± 3.8 | -0.7 ± 1.5 | -4.4 ± 7.9 | -1.8 ± 4.7 |
| transformer + RWSE | +0.2 ± 1.3 | -0.4 ± 1.3 | +0.1 ± 1.2 | -0.4 ± 1.2 | +0.6 ± 2.8 | -0.5 ± 2.3 | -1.1 ± 1.1 |

**Size shift, normalised inputs: majority class and mean over problems.** Decision accuracy minus the majority class (points), all 500 graphs

| method | ER 50 | ER 100 | BA 50 | BA 100 | BA 200 | BA 500 | WS 50 | WS 100 | WS 200 |
|---|---|---|---|---|---|---|---|---|---|
| majority class (%) | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 |
| floor (n, k, k/n) | +2.2 | -6.2 | +5.3 | -0.5 | -4.5 | -8.2 | +7.6 | +2.5 | -1.0 |
| FastMap + NN-Graph | +10.8 | -4.4 | +17.1 | -6.2 | -11.8 | -12.9 | +25.2 | +6.4 | -4.5 |
| Node2Vec + NN-Graph | +17.7 | -2.6 | +20.8 | +0.9 | -8.2 | -10.8 | +27.4 | +9.3 | -3.7 |
| DeepWalk + NN-Graph | +18.4 | +4.6 | +10.7 | -5.6 | -17.6 | -16.5 | +23.9 | +6.9 | -5.2 |
| Graph2Vec | +8.7 | -0.5 | +11.7 | +3.0 | -6.1 | -11.4 | +19.7 | +13.5 | +4.9 |
| GIN | +1.7 | -5.5 | +11.9 | -0.7 | -3.8 | -4.2 | +17.9 | +5.3 | -0.3 |
| GIN + RWSE | -3.6 | -7.1 | +11.2 | -0.3 | -3.7 | -5.0 | +20.1 | +10.3 | +2.7 |
| transformer | +3.3 | -5.5 | +18.3 | -1.5 | -9.4 | -11.8 | +24.3 | +12.6 | +3.4 |
| transformer + RWSE | +2.1 | -5.6 | +18.5 | -0.2 | -8.0 | -10.9 | +19.8 | +8.7 | +1.5 |

**The same per problem, only the nets and embeddings, mean over the nine larger sets**

| method | IS | DS | Clique | all | sets (of 9) above the majority class |
|---|---|---|---|---|---|
| floor (n, k, k/n) | -1.9 | +0.7 | +0.2 | -0.3 | 4 |
| FastMap + NN-Graph | +4.0 | +0.2 | +2.3 | +2.2 | 4 |
| Node2Vec + NN-Graph | +9.6 | +6.9 | +0.4 | +5.6 | 5 |
| DeepWalk + NN-Graph | -3.0 | +4.4 | +5.2 | +2.2 | 5 |
| Graph2Vec | +3.9 | +10.5 | +0.1 | +4.8 | 6 |
| GIN | +2.5 | +6.0 | -1.1 | +2.5 | 4 |
| GIN + RWSE | +4.5 | +3.4 | +0.3 | +2.7 | 4 |
| transformer | +3.4 | +6.9 | +1.0 | +3.8 | 5 |
| transformer + RWSE | +5.2 | +2.3 | +1.1 | +2.9 | 5 |

**Ratio opt/n, normalised inputs: mean error x 100 over the larger sets of a family** (per problem over all nine sets)

| method | ER | BA | WS | all | IS | DS | Clique |
|---|---|---|---|---|---|---|---|
| floor (n, k, k/n) | 12.5 | 8.0 | 6.5 | 8.5 | 7.3 | 4.5 | 13.8 |
| FastMap + NN-Graph | 5.2 | 4.7 | 2.0 | 3.9 | 4.1 | 3.9 | 3.7 |
| Node2Vec + NN-Graph | 3.8 | 4.7 | 1.9 | 3.6 | 5.4 | 1.8 | 3.4 |
| DeepWalk + NN-Graph | 3.4 | 4.3 | 1.8 | 3.3 | 4.6 | 2.7 | 2.5 |
| Graph2Vec | 11.5 | 6.9 | 4.8 | 7.2 | 5.0 | 2.9 | 13.7 |
| GIN | 158.9 | 9.9 | 5.5 | 41.5 | 53.7 | 31.2 | 39.8 |
| GIN + RWSE | 340.6 | 10.4 | 2.9 | 81.3 | 38.5 | 44.7 | 160.6 |
| transformer | 87.8 | 11.8 | 3.6 | 25.9 | 27.7 | 36.0 | 14.1 |
| transformer + RWSE | 25.6 | 5.1 | 2.9 | 8.9 | 10.2 | 7.0 | 9.7 |

**Exploratory (added after seeing the results): the same with every prediction limited to the possible range 0 to 1.** Family shift = mean over the six pairs; loss against training in the test family

| method | family shift: error | family shift: loss | ER sizes | BA sizes | WS sizes | all sizes |
|---|---|---|---|---|---|---|
| floor (n, k, k/n) | 7.3 ± 0.1 | 2.5 ± 0.1 | 12.5 | 8.0 | 6.5 | 8.5 |
| FastMap + NN-Graph | 3.7 ± 0.1 | 1.8 ± 0.1 | 5.2 | 4.2 | 2.0 | 3.7 |
| Node2Vec + NN-Graph | 3.1 ± 0.1 | 1.3 ± 0.0 | 3.8 | 3.9 | 1.7 | 3.1 |
| DeepWalk + NN-Graph | 3.5 ± 0.2 | 1.5 ± 0.1 | 3.4 | 3.9 | 1.8 | 3.1 |
| Graph2Vec | 5.5 ± 0.2 | 3.0 ± 0.2 | 11.5 | 6.9 | 4.8 | 7.2 |
| GIN | 7.7 ± 1.8 | 6.2 ± 1.8 | 24.1 | 7.0 | 4.9 | 10.1 |
| GIN + RWSE | 7.8 ± 3.2 | 6.3 ± 3.2 | 33.7 | 8.5 | 2.7 | 12.2 |
| transformer | 7.3 ± 3.2 | 5.8 ± 3.2 | 15.6 | 7.0 | 3.2 | 7.6 |
| transformer + RWSE | 4.5 ± 1.3 | 3.0 ± 1.4 | 15.6 | 4.2 | 2.9 | 6.3 |
