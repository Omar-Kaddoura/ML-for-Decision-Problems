# Part C: paired comparisons under a shift

* = the interval excludes 0.

**Decision, one family to another, norm inputs: readout FastMap minus the other method** (accuracy, positive = FastMap better; loss: negative = FastMap loses less)

| other method | level | loss | level, IS | level, DS | level, Clique |
|---|---|---|---|---|---|
| floor (n, k, k/n) | +11.6 ± 1.3 * | +1.2 ± 1.1 * | +10.3 ± 5.8 * | +13.2 ± 2.7 * | +11.4 ± 4.2 * |
| FastMap + NN-Graph | -0.4 ± 0.6 | +1.2 ± 0.8 * | -1.7 ± 1.2 * | +1.8 ± 0.8 * | -1.5 ± 1.0 * |
| Node2Vec + NN-Graph | -2.3 ± 0.6 * | +2.8 ± 0.6 * | -7.6 ± 1.4 * | +0.9 ± 0.9 * | -0.2 ± 1.0 |
| DeepWalk + NN-Graph | -1.1 ± 0.5 * | +2.1 ± 0.4 * | -4.0 ± 1.3 * | +0.5 ± 0.5 * | +0.3 ± 1.2 |
| Graph2Vec | +4.4 ± 0.5 * | -2.0 ± 0.6 * | +6.0 ± 2.1 * | +3.7 ± 1.0 * | +3.4 ± 1.2 * |
| GIN | +1.1 ± 2.1 | -2.5 ± 2.2 * | -7.0 ± 2.4 * | +6.5 ± 3.8 * | +3.8 ± 3.1 * |
| GIN + RWSE | +0.2 ± 1.6 | -1.9 ± 1.4 * | -9.0 ± 1.5 * | +5.0 ± 2.7 * | +4.6 ± 2.7 * |
| transformer | -0.5 ± 1.2 | -1.0 ± 1.2 | -8.5 ± 1.6 * | +4.4 ± 2.3 * | +2.5 ± 2.7 |
| transformer + RWSE | -2.2 ± 1.2 * | +0.5 ± 1.3 | -10.3 ± 1.6 * | +2.8 ± 3.4 | +1.0 ± 1.7 |
| readout edges only | +0.6 ± 0.6 | +0.5 ± 0.7 | -2.4 ± 1.2 * | +4.3 ± 1.3 * | -0.1 ± 0.9 |
| readout Node2Vec | +0.3 ± 0.7 | +0.0 ± 0.7 | -4.7 ± 1.3 * | +3.0 ± 0.8 * | +2.5 ± 1.4 * |
| readout DeepWalk | -0.1 ± 0.4 | +0.6 ± 0.5 * | -4.3 ± 0.8 * | +3.1 ± 1.3 * | +1.0 ± 0.7 * |
| readout FastMap, fixed | +1.9 ± 0.6 * | +0.3 ± 0.6 | +3.3 ± 1.0 * | +2.6 ± 1.9 * | -0.1 ± 1.2 |
| readout coordinates only | +3.2 ± 0.5 * | -1.6 ± 0.7 * | +8.0 ± 1.3 * | +2.0 ± 0.9 * | -0.4 ± 1.2 |
| readout shuffled | -0.1 ± 0.5 | +0.4 ± 0.6 | -1.4 ± 1.7 | +1.2 ± 0.7 * | -0.2 ± 0.9 |
| readout attention | -1.5 ± 0.8 * | +1.3 ± 0.8 * | -5.4 ± 2.2 * | -0.0 ± 1.4 | +1.1 ± 2.2 |

**Decision, one family to another, raw inputs: readout FastMap minus the other method** (accuracy, positive = FastMap better; loss: negative = FastMap loses less)

| other method | level | loss | level, IS | level, DS | level, Clique |
|---|---|---|---|---|---|
| floor (n, k, k/n) | +12.8 ± 1.2 * | -0.3 ± 1.2 | +17.3 ± 4.4 * | +9.2 ± 2.3 * | +11.9 ± 4.6 * |
| FastMap + NN-Graph | +2.8 ± 2.3 * | -1.6 ± 2.4 | +5.2 ± 4.7 * | +0.4 ± 1.7 | +2.7 ± 1.6 * |
| Node2Vec + NN-Graph | +0.1 ± 1.5 | +0.6 ± 1.4 | -1.8 ± 3.0 | -1.4 ± 1.7 | +3.6 ± 1.4 * |
| DeepWalk + NN-Graph | +1.2 ± 0.6 * | +0.1 ± 0.8 | +1.2 ± 1.8 | -1.7 ± 0.9 * | +4.0 ± 1.1 * |
| Graph2Vec | +5.4 ± 1.1 * | -3.1 ± 1.8 * | +9.0 ± 2.8 * | +1.6 ± 1.4 * | +5.6 ± 1.7 * |
| GIN | +2.8 ± 2.5 * | -3.8 ± 2.7 * | -1.7 ± 2.6 | +2.8 ± 2.7 * | +7.4 ± 3.5 * |
| GIN + RWSE | +1.8 ± 1.7 * | -3.2 ± 2.0 * | -3.6 ± 2.2 * | +1.8 ± 2.3 | +7.0 ± 3.1 * |
| transformer | +1.7 ± 1.5 * | -2.8 ± 1.5 * | -3.0 ± 2.4 * | +2.2 ± 2.3 | +6.0 ± 2.7 * |
| transformer + RWSE | +0.5 ± 1.7 | -1.9 ± 1.8 * | -4.5 ± 3.6 * | +1.1 ± 2.2 | +5.0 ± 2.9 * |
| readout edges only | +1.9 ± 0.9 * | -1.6 ± 0.9 * | +2.0 ± 1.8 * | +1.9 ± 0.9 * | +1.8 ± 1.7 * |
| readout Node2Vec | -0.3 ± 1.1 | +0.1 ± 1.2 | -2.9 ± 2.1 * | +1.3 ± 0.9 * | +0.8 ± 1.4 |
| readout DeepWalk | +0.7 ± 0.8 | -0.6 ± 0.9 | +0.2 ± 1.9 | +2.4 ± 1.5 * | -0.5 ± 2.1 |

**Decision, two families to the third, norm inputs: readout FastMap minus the other method** (accuracy, positive = FastMap better; loss: negative = FastMap loses less)

| other method | level | loss | level, IS | level, DS | level, Clique |
|---|---|---|---|---|---|
| floor (n, k, k/n) | +10.4 ± 1.8 * | +2.3 ± 2.0 * | +12.5 ± 3.8 * | +8.9 ± 3.6 * | +9.8 ± 2.1 * |
| FastMap + NN-Graph | +0.8 ± 0.6 * | -0.1 ± 1.1 | +1.4 ± 1.9 | +2.1 ± 2.4 | -1.2 ± 2.5 |
| Node2Vec + NN-Graph | -1.3 ± 1.9 | +1.8 ± 2.1 | -5.7 ± 3.6 * | +3.1 ± 3.6 | -1.3 ± 2.8 |
| DeepWalk + NN-Graph | +0.3 ± 0.9 | +0.7 ± 0.9 | -2.1 ± 2.8 | +1.7 ± 2.4 | +1.1 ± 2.3 |
| Graph2Vec | +4.0 ± 2.3 * | -1.5 ± 2.1 | +6.9 ± 5.8 * | +0.9 ± 3.2 | +4.1 ± 0.8 * |
| GIN | -1.7 ± 2.5 | +0.2 ± 2.1 | -7.9 ± 3.8 * | +1.6 ± 6.2 | +1.4 ± 3.4 |
| GIN + RWSE | -1.3 ± 2.5 | -0.4 ± 2.4 | -8.2 ± 3.7 * | +1.6 ± 5.6 | +2.7 ± 2.1 * |
| transformer | -2.0 ± 2.9 | +0.5 ± 2.9 | -8.4 ± 6.2 * | +0.4 ± 2.9 | +2.0 ± 1.9 * |
| transformer + RWSE | -2.6 ± 3.1 | +0.8 ± 2.9 | -10.7 ± 6.3 * | +1.9 ± 7.8 | +1.1 ± 5.0 |
| readout edges only | +2.5 ± 1.6 * | -1.5 ± 1.6 | +1.2 ± 4.3 | +4.6 ± 1.6 * | +1.7 ± 2.3 |
| readout Node2Vec | +1.2 ± 1.6 | -0.9 ± 1.5 | -5.3 ± 4.2 * | +6.4 ± 0.9 * | +2.6 ± 2.0 * |
| readout DeepWalk | +0.1 ± 1.0 | +0.4 ± 1.6 | -4.9 ± 2.1 * | +3.6 ± 3.0 * | +1.5 ± 1.1 * |

**Ratio opt/n, one family to another, norm inputs: readout FastMap minus the other method** (error x 100, negative = FastMap better; loss: negative = FastMap loses less)

| other method | level | loss | level, IS | level, DS | level, Clique |
|---|---|---|---|---|---|
| floor (n, k, k/n) | -2.6 ± 0.5 * | +0.4 ± 0.4 | -3.3 ± 1.1 * | -2.0 ± 0.2 * | -2.4 ± 0.4 * |
| FastMap + NN-Graph | +1.0 ± 0.4 * | +1.1 ± 0.4 * | +2.2 ± 1.2 * | -0.2 ± 0.2 | +0.8 ± 0.3 * |
| Node2Vec + NN-Graph | +1.5 ± 0.4 * | +1.6 ± 0.5 * | +3.8 ± 1.2 * | +0.0 ± 0.1 | +0.7 ± 0.2 * |
| DeepWalk + NN-Graph | +1.2 ± 0.3 * | +1.4 ± 0.4 * | +2.9 ± 1.0 * | +0.1 ± 0.2 | +0.5 ± 0.2 * |
| Graph2Vec | -0.8 ± 0.6 * | -0.1 ± 0.6 | -1.0 ± 1.6 | -0.6 ± 0.5 * | -0.9 ± 0.4 * |
| GIN | -5.8 ± 6.1 | -6.1 ± 6.1 * | -2.9 ± 13.5 | -2.2 ± 1.3 * | -12.4 ± 7.5 * |
| GIN + RWSE | -5.9 ± 10.9 | -6.2 ± 10.9 | -3.6 ± 7.0 | -2.2 ± 4.9 | -11.9 ± 23.3 |
| transformer | -7.4 ± 12.3 | -7.7 ± 12.3 | -6.1 ± 26.1 | -7.3 ± 10.1 | -8.8 ± 8.7 * |
| transformer + RWSE | -0.1 ± 2.3 | -0.5 ± 2.4 | +1.6 ± 2.4 | -1.0 ± 3.2 | -0.9 ± 3.1 |
| readout edges only | -0.9 ± 0.6 * | -0.7 ± 0.7 * | -2.4 ± 1.5 * | -0.7 ± 0.4 * | +0.3 ± 0.4 |
| readout Node2Vec | +0.2 ± 0.5 | +0.2 ± 0.5 | +2.4 ± 1.5 * | -0.8 ± 0.6 * | -1.1 ± 0.8 * |
| readout DeepWalk | +0.4 ± 0.2 * | +0.5 ± 0.2 * | +2.2 ± 0.3 * | -0.5 ± 0.3 * | -0.6 ± 0.4 * |
| readout FastMap, fixed | -0.1 ± 0.5 | +0.4 ± 0.5 | -0.3 ± 1.1 | -0.5 ± 0.1 * | +0.5 ± 0.4 * |
| readout coordinates only | -0.8 ± 0.4 * | -0.4 ± 0.4 | -2.2 ± 1.1 * | -0.3 ± 0.2 * | +0.2 ± 0.2 * |
| readout shuffled | -0.1 ± 0.4 | -0.0 ± 0.4 | +0.0 ± 0.6 | -0.3 ± 0.3 | +0.0 ± 0.6 |
| readout attention | +0.7 ± 0.6 * | +0.7 ± 0.6 * | +2.9 ± 0.9 * | -0.3 ± 1.0 | -0.4 ± 1.1 |

**Ratio opt/n, one family to another, raw inputs: readout FastMap minus the other method** (error x 100, negative = FastMap better; loss: negative = FastMap loses less)

| other method | level | loss | level, IS | level, DS | level, Clique |
|---|---|---|---|---|---|
| floor (n, k, k/n) | -3.8 ± 0.2 * | -0.9 ± 0.3 * | -5.8 ± 0.3 * | -2.2 ± 0.3 * | -3.6 ± 0.2 * |
| FastMap + NN-Graph | -0.3 ± 0.2 * | -0.1 ± 0.2 | -0.2 ± 0.2 | -0.3 ± 0.3 | -0.6 ± 0.2 * |
| Node2Vec + NN-Graph | +0.2 ± 0.2 * | +0.4 ± 0.1 * | +1.4 ± 0.3 * | -0.1 ± 0.3 | -0.7 ± 0.3 * |
| DeepWalk + NN-Graph | -0.1 ± 0.2 | +0.2 ± 0.2 | +0.5 ± 0.3 * | -0.0 ± 0.4 | -0.9 ± 0.2 * |
| Graph2Vec | -1.9 ± 0.2 * | -1.4 ± 0.1 * | -3.2 ± 0.7 * | -0.7 ± 0.3 * | -1.8 ± 0.5 * |
| GIN | -5.9 ± 3.0 * | -6.1 ± 3.0 * | -5.4 ± 10.6 | -3.0 ± 1.4 * | -9.4 ± 10.8 |
| GIN + RWSE | -7.6 ± 6.3 * | -7.9 ± 6.4 * | -6.2 ± 8.5 | -2.3 ± 2.4 | -14.2 ± 15.7 |
| transformer | -10.0 ± 12.2 | -10.2 ± 12.2 | -11.4 ± 30.0 | -5.7 ± 11.9 | -12.9 ± 8.3 * |
| transformer + RWSE | -1.3 ± 1.4 | -1.6 ± 1.4 * | -0.2 ± 2.3 | -1.6 ± 1.2 * | -2.1 ± 2.3 |
| readout edges only | -1.6 ± 0.6 * | -1.6 ± 0.5 * | -3.3 ± 1.5 * | -1.5 ± 1.0 * | -0.2 ± 0.1 * |
| readout Node2Vec | -0.0 ± 0.3 | -0.1 ± 0.3 | +1.1 ± 0.6 * | -0.8 ± 0.7 * | -0.3 ± 0.3 * |
| readout DeepWalk | -0.4 ± 0.6 | -0.4 ± 0.6 | -0.1 ± 1.5 | -0.9 ± 0.4 * | -0.1 ± 0.2 |

**Ratio opt/n, two families to the third, norm inputs: readout FastMap minus the other method** (error x 100, negative = FastMap better; loss: negative = FastMap loses less)

| other method | level | loss | level, IS | level, DS | level, Clique |
|---|---|---|---|---|---|
| floor (n, k, k/n) | -2.2 ± 1.1 * | +0.7 ± 1.0 | -2.6 ± 2.9 | -1.6 ± 0.6 * | -2.4 ± 1.1 * |
| FastMap + NN-Graph | +0.5 ± 1.0 | +0.7 ± 1.0 | +1.4 ± 2.7 | -0.3 ± 0.7 | +0.6 ± 1.1 |
| Node2Vec + NN-Graph | +1.2 ± 1.3 | +1.2 ± 1.3 | +3.2 ± 3.5 | -0.4 ± 0.9 | +0.7 ± 1.2 |
| DeepWalk + NN-Graph | +0.8 ± 1.1 | +1.0 ± 1.1 | +2.4 ± 3.1 | -0.1 ± 0.7 | +0.2 ± 1.0 |
| Graph2Vec | -1.1 ± 1.2 | -0.4 ± 1.2 | -2.1 ± 3.2 | -0.0 ± 0.4 | -1.2 ± 1.1 * |
| GIN | -3.1 ± 5.6 | -3.4 ± 5.6 | +1.4 ± 2.3 | -2.9 ± 8.7 | -7.7 ± 10.1 |
| GIN + RWSE | -1.9 ± 2.2 | -2.3 ± 2.2 * | -0.2 ± 3.4 | -2.5 ± 6.3 | -3.0 ± 1.5 * |
| transformer | -1.3 ± 4.1 | -1.6 ± 4.1 | +1.6 ± 2.4 | -4.5 ± 7.6 | -0.9 ± 4.4 |
| transformer + RWSE | +0.7 ± 1.2 | +0.4 ± 1.2 | +3.0 ± 4.0 | -0.7 ± 2.7 | -0.3 ± 1.7 |
| readout edges only | -1.4 ± 0.7 * | -1.2 ± 0.7 * | -3.4 ± 2.4 * | -0.8 ± 0.8 | +0.0 ± 0.9 |
| readout Node2Vec | +0.2 ± 0.7 | +0.2 ± 0.6 | +3.0 ± 2.3 * | -1.3 ± 0.7 * | -1.1 ± 0.6 * |
| readout DeepWalk | +0.3 ± 0.9 | +0.4 ± 1.0 | +2.5 ± 2.9 | -0.9 ± 0.9 * | -0.8 ± 0.8 |

**Size shift, normalised inputs: accuracy, mean over the larger sets of a family**

| method | ER | BA | WS | all nine sets |
|---|---|---|---|---|
| floor (n, k, k/n) | 58.0 | 58.0 | 63.0 | 59.7 |
| FastMap + NN-Graph | 63.2 | 56.6 | 69.0 | 62.2 |
| Node2Vec + NN-Graph | 67.6 | 60.7 | 71.0 | 65.6 |
| DeepWalk + NN-Graph | 71.5 | 52.8 | 68.5 | 62.2 |
| Graph2Vec | 64.1 | 59.3 | 72.7 | 64.8 |
| GIN | 58.1 | 60.8 | 67.7 | 62.5 |
| GIN + RWSE | 54.6 | 60.5 | 71.1 | 62.7 |
| transformer | 58.9 | 58.9 | 73.4 | 63.8 |
| transformer + RWSE | 58.2 | 59.9 | 70.0 | 62.9 |
| readout FastMap | 63.3 | 64.2 | 62.1 | 63.3 |
| readout edges only | 55.0 | 55.3 | 61.4 | 57.3 |
| readout Node2Vec | 58.8 | 55.4 | 61.1 | 58.1 |
| readout DeepWalk | 60.9 | 55.7 | 61.8 | 58.9 |
| readout FastMap, fixed | 60.9 | 59.4 | 61.6 | 60.5 |
| readout coordinates only | 65.3 | 57.6 | 59.8 | 60.0 |
| readout shuffled | 59.1 | 60.8 | 62.0 | 60.8 |
| readout attention | 65.3 | 60.6 | 63.6 | 62.6 |

**Size shift, normalised inputs: mean error of opt/n x 100, mean over the larger sets of a family**

| method | ER | BA | WS | all nine sets |
|---|---|---|---|---|
| floor (n, k, k/n) | 12.5 | 8.0 | 6.5 | 8.5 |
| FastMap + NN-Graph | 5.2 | 4.7 | 2.0 | 3.9 |
| Node2Vec + NN-Graph | 3.8 | 4.7 | 1.9 | 3.6 |
| DeepWalk + NN-Graph | 3.4 | 4.3 | 1.8 | 3.3 |
| Graph2Vec | 11.5 | 6.9 | 4.8 | 7.2 |
| GIN | 158.9 | 9.9 | 5.5 | 41.5 |
| GIN + RWSE | 340.6 | 10.4 | 2.9 | 81.3 |
| transformer | 87.8 | 11.8 | 3.6 | 25.9 |
| transformer + RWSE | 25.6 | 5.1 | 2.9 | 8.9 |
| readout FastMap | 5.1 | 5.1 | 5.2 | 5.2 |
| readout edges only | 12.1 | 8.1 | 5.6 | 8.1 |
| readout Node2Vec | 8.6 | 7.3 | 4.4 | 6.6 |
| readout DeepWalk | 7.3 | 7.1 | 4.3 | 6.2 |
| readout FastMap, fixed | 5.7 | 5.3 | 4.8 | 5.2 |
| readout coordinates only | 8.2 | 5.0 | 4.3 | 5.5 |
| readout shuffled | 7.6 | 4.6 | 5.1 | 5.4 |
| readout attention | 5.1 | 11.5 | 7.2 | 8.6 |
