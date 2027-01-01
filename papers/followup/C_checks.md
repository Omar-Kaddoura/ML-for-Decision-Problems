# Part C: checks

**Accuracy: readout FastMap minus other method, norm inputs, in-family, paired by split** (positive = FastMap better)

| other method | ER | BA | WS | mean |
|---|---|---|---|---|
| floor (n, k, k/n) | +19.2 ± 1.4 | +9.9 ± 1.0 | +9.4 ± 1.3 | +12.8 ± 0.6 |
| FastMap + NN-Graph | +0.3 ± 0.7 | +1.7 ± 0.8 | +0.4 ± 0.7 | +0.8 ± 0.4 |
| Node2Vec + NN-Graph | +0.1 ± 0.6 | +1.1 ± 0.8 | +0.3 ± 0.7 | +0.5 ± 0.3 |
| DeepWalk + NN-Graph | +0.6 ± 0.8 | +2.2 ± 0.7 | +0.2 ± 0.4 | +1.0 ± 0.3 |
| Graph2Vec | +3.0 ± 1.5 | +3.1 ± 0.7 | +1.0 ± 0.6 | +2.4 ± 0.6 |
| GIN | -1.1 ± 0.8 | -2.7 ± 0.6 | -0.4 ± 0.7 | -1.4 ± 0.4 |
| GIN + RWSE | -1.4 ± 0.9 | -2.8 ± 1.3 | -0.9 ± 0.3 | -1.7 ± 0.5 |
| transformer | -1.0 ± 0.8 | -3.1 ± 0.8 | -0.4 ± 0.3 | -1.5 ± 0.4 |
| transformer + RWSE | -1.2 ± 1.0 | -3.2 ± 0.8 | -0.5 ± 0.5 | -1.6 ± 0.5 |
| readout edges only | +1.9 ± 0.6 | +1.0 ± 0.8 | +0.4 ± 0.3 | +1.1 ± 0.4 |
| readout Node2Vec | +0.3 ± 0.5 | +0.4 ± 0.7 | +0.2 ± 0.3 | +0.3 ± 0.2 |
| readout DeepWalk | +0.9 ± 0.6 | +0.4 ± 1.0 | +0.2 ± 0.3 | +0.5 ± 0.4 |
| readout FastMap, fixed | +2.2 ± 0.7 | +2.1 ± 0.6 | +2.4 ± 0.5 | +2.2 ± 0.4 |
| readout coordinates only | +2.2 ± 0.9 | +1.9 ± 0.7 | +0.7 ± 0.4 | +1.6 ± 0.4 |
| readout shuffled | +0.6 ± 0.5 | +0.3 ± 0.7 | +0.1 ± 0.4 | +0.3 ± 0.3 |
| readout attention | -0.3 ± 0.5 | -0.0 ± 0.5 | -0.1 ± 0.3 | -0.2 ± 0.2 |

**Accuracy: readout FastMap minus other method, raw inputs, in-family, paired by split** (positive = FastMap better)

| other method | ER | BA | WS | mean |
|---|---|---|---|---|
| floor (n, k, k/n) | +19.4 ± 1.7 | +9.0 ± 0.7 | +9.0 ± 1.5 | +12.5 ± 0.6 |
| FastMap + NN-Graph | +0.7 ± 0.4 | +2.1 ± 0.8 | +0.8 ± 0.4 | +1.2 ± 0.1 |
| Node2Vec + NN-Graph | +0.4 ± 0.7 | +1.3 ± 0.5 | +0.6 ± 0.6 | +0.8 ± 0.3 |
| DeepWalk + NN-Graph | +0.9 ± 0.6 | +2.4 ± 1.0 | +0.4 ± 0.5 | +1.2 ± 0.3 |
| Graph2Vec | +3.5 ± 2.6 | +2.6 ± 1.0 | +0.8 ± 0.9 | +2.3 ± 1.1 |
| GIN | -0.7 ± 0.7 | -2.2 ± 1.1 | -0.1 ± 0.5 | -1.0 ± 0.4 |
| GIN + RWSE | -1.1 ± 1.0 | -2.5 ± 0.5 | -0.7 ± 0.6 | -1.4 ± 0.5 |
| transformer | -0.6 ± 0.9 | -2.6 ± 0.7 | -0.0 ± 0.4 | -1.1 ± 0.4 |
| transformer + RWSE | -0.9 ± 1.0 | -2.7 ± 1.0 | -0.5 ± 0.4 | -1.4 ± 0.5 |
| readout edges only | +0.2 ± 0.4 | +0.5 ± 0.6 | +0.1 ± 0.4 | +0.3 ± 0.2 |
| readout Node2Vec | -0.1 ± 0.5 | -0.2 ± 0.3 | -0.2 ± 0.4 | -0.2 ± 0.2 |
| readout DeepWalk | +0.2 ± 0.6 | +0.0 ± 0.5 | -0.0 ± 0.6 | +0.1 ± 0.3 |

**Error of opt/n x 100: readout FastMap minus other method, norm inputs, in-family, paired by split** (negative = FastMap better)

| other method | ER | BA | WS | mean |
|---|---|---|---|---|
| floor (n, k, k/n) | -4.7 ± 0.3 | -2.1 ± 0.2 | -2.0 ± 0.3 | -2.9 ± 0.2 |
| FastMap + NN-Graph | -0.1 ± 0.1 | -0.3 ± 0.1 | -0.1 ± 0.1 | -0.2 ± 0.1 |
| Node2Vec + NN-Graph | -0.0 ± 0.1 | -0.1 ± 0.1 | -0.1 ± 0.2 | -0.1 ± 0.1 |
| DeepWalk + NN-Graph | -0.1 ± 0.1 | -0.4 ± 0.2 | -0.1 ± 0.1 | -0.2 ± 0.1 |
| Graph2Vec | -0.9 ± 0.2 | -0.9 ± 0.2 | -0.4 ± 0.1 | -0.7 ± 0.0 |
| GIN | +0.2 ± 0.1 | +0.6 ± 0.1 | +0.1 ± 0.1 | +0.3 ± 0.0 |
| GIN + RWSE | +0.3 ± 0.2 | +0.6 ± 0.1 | +0.1 ± 0.1 | +0.4 ± 0.1 |
| transformer | +0.3 ± 0.1 | +0.7 ± 0.1 | +0.0 ± 0.1 | +0.3 ± 0.0 |
| transformer + RWSE | +0.3 ± 0.1 | +0.6 ± 0.1 | +0.1 ± 0.1 | +0.3 ± 0.1 |
| readout edges only | -0.3 ± 0.1 | -0.2 ± 0.1 | -0.1 ± 0.1 | -0.2 ± 0.1 |
| readout Node2Vec | -0.1 ± 0.1 | -0.0 ± 0.1 | -0.1 ± 0.1 | -0.1 ± 0.0 |
| readout DeepWalk | -0.2 ± 0.1 | -0.0 ± 0.1 | -0.0 ± 0.1 | -0.1 ± 0.1 |
| readout FastMap, fixed | -0.5 ± 0.1 | -0.5 ± 0.1 | -0.5 ± 0.1 | -0.5 ± 0.1 |
| readout coordinates only | -0.5 ± 0.1 | -0.5 ± 0.2 | -0.2 ± 0.0 | -0.4 ± 0.1 |
| readout shuffled | -0.1 ± 0.1 | -0.0 ± 0.1 | -0.0 ± 0.1 | -0.1 ± 0.1 |
| readout attention | +0.0 ± 0.0 | +0.1 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |

**Error of opt/n x 100: readout FastMap minus other method, raw inputs, in-family, paired by split** (negative = FastMap better)

| other method | ER | BA | WS | mean |
|---|---|---|---|---|
| floor (n, k, k/n) | -4.8 ± 0.2 | -2.1 ± 0.2 | -1.9 ± 0.2 | -2.9 ± 0.1 |
| FastMap + NN-Graph | -0.2 ± 0.1 | -0.4 ± 0.1 | -0.2 ± 0.2 | -0.3 ± 0.1 |
| Node2Vec + NN-Graph | -0.1 ± 0.1 | -0.2 ± 0.1 | -0.2 ± 0.1 | -0.2 ± 0.0 |
| DeepWalk + NN-Graph | -0.2 ± 0.1 | -0.5 ± 0.2 | -0.2 ± 0.1 | -0.3 ± 0.1 |
| Graph2Vec | -0.8 ± 0.6 | -0.5 ± 0.2 | -0.1 ± 0.1 | -0.5 ± 0.2 |
| GIN | +0.1 ± 0.1 | +0.5 ± 0.1 | -0.0 ± 0.1 | +0.2 ± 0.1 |
| GIN + RWSE | +0.2 ± 0.2 | +0.5 ± 0.2 | +0.1 ± 0.0 | +0.3 ± 0.1 |
| transformer | +0.2 ± 0.1 | +0.6 ± 0.1 | -0.0 ± 0.1 | +0.3 ± 0.0 |
| transformer + RWSE | +0.2 ± 0.2 | +0.6 ± 0.2 | +0.1 ± 0.1 | +0.3 ± 0.1 |
| readout edges only | -0.1 ± 0.1 | -0.1 ± 0.1 | -0.1 ± 0.1 | -0.1 ± 0.1 |
| readout Node2Vec | +0.0 ± 0.1 | +0.1 ± 0.1 | +0.1 ± 0.1 | +0.1 ± 0.0 |
| readout DeepWalk | -0.0 ± 0.1 | +0.0 ± 0.1 | +0.0 ± 0.1 | +0.0 ± 0.0 |

**Rerunning the embedding with another numbering and start vertex (test graphs, in-family)**

| family | variant | accuracy, paper's embedding | rerun 1 | rerun 2 | decisions that flip, % |
|---|---|---|---|---|---|
| ER | readout FastMap | 93.5 | 93.3 | 93.6 | 3.5 |
| ER | readout Node2Vec | 93.1 | 93.0 | 92.9 | 2.8 |
| ER | readout DeepWalk | 92.6 | 92.7 | 92.5 | 3.2 |
| ER | readout FastMap, fixed | 91.3 | 90.8 | 91.1 | 8.4 |
| ER | readout coordinates only | 91.3 | 91.6 | 91.5 | 5.9 |
| ER | readout shuffled | 92.9 | 93.0 | 93.1 | 3.2 |
| ER | readout attention | 93.8 | 93.6 | 93.8 | 3.6 |
| BA | readout FastMap | 93.4 | 93.5 | 93.7 | 3.6 |
| BA | readout Node2Vec | 92.9 | 93.3 | 93.2 | 3.1 |
| BA | readout DeepWalk | 92.9 | 92.9 | 93.0 | 3.1 |
| BA | readout FastMap, fixed | 91.3 | 91.0 | 91.1 | 8.1 |
| BA | readout coordinates only | 91.5 | 91.4 | 91.3 | 4.7 |
| BA | readout shuffled | 93.1 | 92.9 | 93.2 | 3.4 |
| BA | readout attention | 93.4 | 93.7 | 93.7 | 4.0 |
| WS | readout FastMap | 95.5 | 95.5 | 95.6 | 1.8 |
| WS | readout Node2Vec | 95.3 | 95.3 | 95.2 | 1.6 |
| WS | readout DeepWalk | 95.3 | 95.1 | 95.2 | 1.5 |
| WS | readout FastMap, fixed | 93.1 | 93.1 | 93.4 | 6.2 |
| WS | readout coordinates only | 94.8 | 94.9 | 95.1 | 2.5 |
| WS | readout shuffled | 95.4 | 95.5 | 95.5 | 1.4 |
| WS | readout attention | 95.6 | 95.5 | 95.6 | 1.9 |

**Training against test accuracy, normalised inputs, in-family**

| family | variant | training | test | gap |
|---|---|---|---|---|
| ER | readout FastMap | 94.2 | 93.5 | 0.7 |
| ER | readout edges only | 91.8 | 91.6 | 0.2 |
| ER | readout Node2Vec | 93.5 | 93.1 | 0.3 |
| ER | readout DeepWalk | 93.0 | 92.6 | 0.4 |
| ER | readout FastMap, fixed | 100.0 | 91.3 | 8.7 |
| ER | readout coordinates only | 91.8 | 91.3 | 0.4 |
| ER | readout shuffled | 93.5 | 92.9 | 0.6 |
| ER | readout attention | 94.6 | 93.8 | 0.8 |
| BA | readout FastMap | 94.2 | 93.4 | 0.8 |
| BA | readout edges only | 92.8 | 92.4 | 0.4 |
| BA | readout Node2Vec | 93.7 | 92.9 | 0.7 |
| BA | readout DeepWalk | 93.5 | 92.9 | 0.6 |
| BA | readout FastMap, fixed | 100.0 | 91.3 | 8.7 |
| BA | readout coordinates only | 92.0 | 91.5 | 0.5 |
| BA | readout shuffled | 93.5 | 93.1 | 0.5 |
| BA | readout attention | 94.4 | 93.4 | 1.0 |
| WS | readout FastMap | 96.3 | 95.5 | 0.8 |
| WS | readout edges only | 95.6 | 95.1 | 0.5 |
| WS | readout Node2Vec | 96.1 | 95.3 | 0.8 |
| WS | readout DeepWalk | 95.9 | 95.3 | 0.6 |
| WS | readout FastMap, fixed | 100.0 | 93.1 | 6.9 |
| WS | readout coordinates only | 95.4 | 94.8 | 0.6 |
| WS | readout shuffled | 96.0 | 95.4 | 0.6 |
| WS | readout attention | 96.4 | 95.6 | 0.8 |
