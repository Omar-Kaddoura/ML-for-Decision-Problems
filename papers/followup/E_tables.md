# Part E: tables

## Set swap

**Pairs found**

| family | problem | pairs | sources | gap 1 | gap 2 or more |
|---|---|---|---|---|---|
| ER | IS | 668 | 360 | 661 | 7 |
| ER | DS | 501 | 272 | 497 | 4 |
| ER | Clique | 653 | 350 | 652 | 1 |
| BA | IS | 915 | 471 | 872 | 43 |
| BA | DS | 811 | 427 | 805 | 6 |
| BA | Clique | 677 | 371 | 676 | 1 |
| WS | IS | 1000 | 500 | 978 | 22 |
| WS | DS | 921 | 468 | 919 | 2 |
| WS | Clique | 968 | 492 | 967 | 1 |

**Accuracy: which graph has the larger optimum (chance 50%)**

| method | IS ER | IS BA | IS WS | DS ER | DS BA | DS WS | Clique ER | Clique BA | Clique WS | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| readout FastMap | 54.5 ± 9.3 | 59.2 ± 0.9 | 59.0 ± 8.4 | 59.6 ± 9.9 | 58.3 ± 7.9 | 56.1 ± 2.8 | 54.4 ± 4.3 | 63.5 ± 7.0 | 59.8 ± 3.9 | 58.3 ± 2.6 |
| GIN | 79.7 ± 3.7 | 95.4 ± 1.7 | 75.2 ± 4.4 | 80.2 ± 6.4 | 90.8 ± 2.7 | 68.5 ± 7.2 | 55.0 ± 6.8 | 56.9 ± 4.6 | 55.2 ± 6.7 | 73.0 ± 3.0 |
| GIN + RWSE | 89.5 ± 6.7 | 97.4 ± 1.4 | 89.7 ± 1.1 | 81.1 ± 4.6 | 92.0 ± 3.5 | 74.3 ± 3.9 | 69.8 ± 2.6 | 79.2 ± 6.0 | 83.6 ± 3.4 | 84.1 ± 0.8 |
| transformer + RWSE | 92.6 ± 4.0 | 98.2 ± 0.6 | 91.7 ± 2.2 | 79.3 ± 4.3 | 89.9 ± 6.3 | 76.8 ± 4.9 | 75.6 ± 4.3 | 88.6 ± 1.0 | 88.4 ± 1.9 | 86.8 ± 1.6 |
| readout Node2Vec | 52.7 ± 4.7 | 52.2 ± 8.6 | 51.0 ± 2.9 | 53.4 ± 6.6 | 53.7 ± 3.9 | 53.5 ± 3.0 | 56.6 ± 4.7 | 54.4 ± 4.4 | 70.1 ± 12.5 | 55.3 ± 3.4 |
| readout DeepWalk | 50.4 ± 3.9 | 50.3 ± 6.2 | 50.3 ± 6.3 | 53.5 ± 6.6 | 53.4 ± 4.6 | 50.9 ± 3.1 | 49.5 ± 3.9 | 52.2 ± 2.1 | 54.4 ± 7.6 | 51.7 ± 2.1 |
| readout FastMap, shuffled (control) | 52.9 ± 7.1 | 54.3 ± 6.7 | 56.7 ± 3.5 | 50.9 ± 4.5 | 51.1 ± 1.3 | 52.6 ± 6.5 | 54.4 ± 4.1 | 55.2 ± 5.4 | 58.1 ± 1.3 | 54.0 ± 1.5 |
| readout edges only (control) | 50.0 ± 0.0 | 50.0 ± 0.1 | 50.0 ± 0.0 | 50.0 ± 0.2 | 50.0 ± 0.2 | 50.0 ± 0.1 | 50.0 ± 0.1 | 50.0 ± 0.0 | 50.0 ± 0.1 | 50.0 ± 0.0 |
| NN-Graph FastMap | 49.5 ± 10.3 | 51.2 ± 7.1 | 52.2 ± 4.8 | 51.1 ± 5.4 | 53.6 ± 3.6 | 51.9 ± 4.4 | 51.1 ± 10.5 | 53.9 ± 6.6 | 49.4 ± 4.7 | 51.5 ± 2.2 |
| NN-Graph Node2Vec | 53.0 ± 1.8 | 56.3 ± 3.0 | 54.4 ± 6.6 | 52.2 ± 8.7 | 53.3 ± 5.4 | 51.5 ± 8.2 | 48.4 ± 11.0 | 51.5 ± 2.4 | 55.7 ± 6.1 | 52.9 ± 3.1 |
| NN-Graph DeepWalk | 49.0 ± 6.0 | 50.9 ± 5.3 | 50.7 ± 6.6 | 52.5 ± 9.5 | 48.7 ± 8.6 | 48.9 ± 3.9 | 48.8 ± 5.2 | 49.0 ± 11.3 | 52.8 ± 6.0 | 50.1 ± 1.1 |
| NN-Graph FastMap, shuffled (control) | 48.6 ± 7.3 | 51.1 ± 3.2 | 51.3 ± 9.5 | 49.7 ± 11.7 | 49.3 ± 7.2 | 49.7 ± 8.7 | 49.4 ± 2.0 | 51.8 ± 9.5 | 50.3 ± 4.6 | 50.1 ± 5.0 |
| Graph2Vec | 51.5 ± 8.1 | 57.9 ± 9.7 | 52.9 ± 7.6 | 51.9 ± 7.9 | 54.7 ± 10.0 | 52.4 ± 4.8 | 51.2 ± 5.7 | 48.8 ± 7.1 | 48.9 ± 6.0 | 52.2 ± 2.4 |

**A graph against a renumbered copy of itself**: median difference between the two, divided by the median difference inside real pairs. 0 = no noise, 1 = the difference in a real pair is no larger than noise.

| method | ratio |
|---|---|
| readout FastMap | 0.76 |
| readout Node2Vec | 0.99 |
| readout DeepWalk | 1.14 |
| readout FastMap, shuffled (control) | 0.83 |
| NN-Graph features, fastmap | 0.94 |
| NN-Graph features, node2vec | 0.95 |
| NN-Graph features, deepwalk | 0.99 |

## Set regular

**Pairs found**

| family | problem | pairs | sources | gap 1 | gap 2 or more |
|---|---|---|---|---|---|
| regular | IS | 1600 | 1600 | 1599 | 1 |
| regular | DS | 1206 | 1206 | 1206 | 0 |
| regular | Clique | 911 | 911 | 911 | 0 |

**Accuracy: which graph has the larger optimum (chance 50%)**

| method | IS | DS | Clique | mean |
|---|---|---|---|---|
| readout FastMap | 73.0 ± 2.4 | 61.2 ± 2.5 | 56.8 ± 4.0 | 63.7 ± 2.0 |
| GIN | 50.0 ± 0.0 | 50.0 ± 0.0 | 50.0 ± 0.0 | 50.0 ± 0.0 |
| GIN + RWSE | 85.2 ± 2.3 | 73.0 ± 3.3 | 84.3 ± 3.1 | 80.8 ± 1.8 |
| transformer + RWSE | 84.8 ± 2.4 | 74.5 ± 0.4 | 89.6 ± 1.8 | 83.0 ± 0.8 |
| readout Node2Vec | 58.9 ± 2.0 | 54.3 ± 3.3 | 83.4 ± 2.0 | 65.6 ± 1.4 |
| readout DeepWalk | 59.3 ± 3.7 | 52.4 ± 3.9 | 71.8 ± 4.4 | 61.2 ± 3.2 |
| readout FastMap, shuffled (control) | 71.3 ± 2.7 | 61.5 ± 1.9 | 53.1 ± 2.7 | 62.0 ± 1.2 |
| readout edges only (control) | 50.0 ± 0.0 | 50.0 ± 0.0 | 50.0 ± 0.0 | 50.0 ± 0.0 |
| NN-Graph FastMap | 53.0 ± 4.5 | 53.7 ± 4.0 | 46.5 ± 7.7 | 51.1 ± 3.0 |
| NN-Graph Node2Vec | 55.0 ± 4.4 | 49.3 ± 2.9 | 60.2 ± 3.9 | 54.8 ± 1.6 |
| NN-Graph DeepWalk | 58.6 ± 2.7 | 52.8 ± 4.1 | 56.5 ± 8.7 | 56.0 ± 1.2 |
| NN-Graph FastMap, shuffled (control) | 52.7 ± 5.8 | 48.0 ± 3.1 | 49.2 ± 6.3 | 50.0 ± 1.0 |
| Graph2Vec | 50.8 ± 3.3 | 50.1 ± 5.8 | 51.3 ± 8.3 | 50.7 ± 5.1 |

**A graph against a renumbered copy of itself**: median difference between the two, divided by the median difference inside real pairs. 0 = no noise, 1 = the difference in a real pair is no larger than noise.

| method | ratio |
|---|---|
| readout FastMap | 0.65 |
| readout Node2Vec | 0.69 |
| readout DeepWalk | 0.79 |
| readout FastMap, shuffled (control) | 0.62 |
| NN-Graph features, fastmap | 0.92 |
| NN-Graph features, node2vec | 0.95 |
| NN-Graph features, deepwalk | 0.96 |

