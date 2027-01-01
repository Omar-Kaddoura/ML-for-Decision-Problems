# Part D: paired comparisons

Unseen problem, accuracy in points, mean of the three families, paired by split. * = the interval excludes 0.

**GIN, pretrained frozen minus GIN, random frozen**

| held-out problem | 25 graphs | 50 graphs | 100 graphs | 335 graphs |
|---|---|---|---|---|
| IS | +0.5 ± 2.3 | +0.6 ± 1.1 | +0.1 ± 0.4 | +0.3 ± 1.2 |
| DS | +0.1 ± 1.5 | -0.0 ± 1.1 | -0.2 ± 0.4 | -0.2 ± 0.8 |
| Clique | -0.3 ± 2.1 | -0.1 ± 1.0 | +0.2 ± 0.5 | -0.0 ± 0.4 |
| max cut | -1.1 ± 2.9 | -0.7 ± 2.6 | -0.9 ± 1.9 | -0.3 ± 0.8 |
| mean | -0.2 ± 1.0 | -0.0 ± 1.0 | -0.2 ± 0.6 | -0.0 ± 0.5 |

**GIN, pretrained frozen minus GIN, from scratch**

| held-out problem | 25 graphs | 50 graphs | 100 graphs | 335 graphs |
|---|---|---|---|---|
| IS | -1.2 ± 2.8 | -1.7 ± 1.7 | -1.9 ± 0.8 * | -1.6 ± 0.8 * |
| DS | -1.3 ± 2.3 | -0.7 ± 0.8 | -0.5 ± 0.1 * | -0.8 ± 0.7 * |
| Clique | -1.2 ± 1.8 | -1.0 ± 1.2 | -0.5 ± 0.5 * | -0.2 ± 0.1 * |
| max cut | -3.6 ± 3.9 | -3.3 ± 1.3 * | -1.1 ± 0.9 * | -0.4 ± 1.4 |
| mean | -1.8 ± 1.4 * | -1.7 ± 0.8 * | -1.0 ± 0.3 * | -0.7 ± 0.5 * |

**GIN, pretrained frozen minus FastMap + NN-Graph**

| held-out problem | 25 graphs | 50 graphs | 100 graphs | 335 graphs |
|---|---|---|---|---|
| IS | +2.4 ± 3.5 | +2.4 ± 2.5 | +2.2 ± 1.0 * | +2.8 ± 0.8 * |
| DS | -0.6 ± 1.6 | -0.2 ± 2.0 | +0.9 ± 0.8 * | +0.5 ± 0.4 * |
| Clique | +0.4 ± 3.1 | -0.4 ± 2.7 | +0.1 ± 1.0 | +0.6 ± 0.4 * |
| max cut | +5.5 ± 6.7 | +2.4 ± 3.1 | +2.3 ± 2.4 | +1.7 ± 1.5 * |
| mean | +1.9 ± 1.7 * | +1.1 ± 0.4 * | +1.4 ± 0.4 * | +1.4 ± 0.5 * |

**readout FastMap, pretrained frozen minus readout FastMap, random frozen**

| held-out problem | 25 graphs | 50 graphs | 100 graphs | 335 graphs |
|---|---|---|---|---|
| IS | +4.4 ± 1.2 * | +4.5 ± 1.4 * | +3.6 ± 1.7 * | +3.0 ± 0.7 * |
| DS | +0.4 ± 0.2 * | +1.1 ± 0.5 * | +1.0 ± 0.6 * | +1.1 ± 0.3 * |
| Clique | +1.6 ± 0.9 * | +1.2 ± 0.6 * | +1.3 ± 0.5 * | +0.8 ± 0.6 * |
| max cut | +9.7 ± 1.3 * | +9.8 ± 0.9 * | +8.0 ± 1.4 * | +6.3 ± 1.5 * |
| mean | +4.1 ± 0.5 * | +4.2 ± 0.3 * | +3.5 ± 0.8 * | +2.8 ± 0.3 * |

**readout FastMap, pretrained frozen minus readout FastMap, from scratch**

| held-out problem | 25 graphs | 50 graphs | 100 graphs | 335 graphs |
|---|---|---|---|---|
| IS | -0.8 ± 1.1 | -0.2 ± 0.3 | -0.6 ± 1.0 | -0.6 ± 0.4 * |
| DS | -0.3 ± 1.4 | -0.3 ± 0.5 | -0.2 ± 0.4 | -0.1 ± 0.4 |
| Clique | -0.3 ± 1.0 | -0.2 ± 0.7 | -0.3 ± 0.8 | -0.5 ± 0.1 * |
| max cut | -4.1 ± 1.9 * | -3.6 ± 0.9 * | -1.3 ± 1.9 | -1.7 ± 1.3 * |
| mean | -1.4 ± 0.8 * | -1.1 ± 0.2 * | -0.6 ± 0.7 | -0.7 ± 0.5 * |

**readout FastMap, pretrained frozen minus FastMap + NN-Graph**

| held-out problem | 25 graphs | 50 graphs | 100 graphs | 335 graphs |
|---|---|---|---|---|
| IS | +3.2 ± 1.6 * | +2.5 ± 2.4 * | +1.9 ± 1.6 * | +1.6 ± 0.7 * |
| DS | +0.5 ± 1.4 | +0.6 ± 1.4 | +1.2 ± 0.8 * | +0.3 ± 0.3 * |
| Clique | +1.6 ± 2.6 | +0.2 ± 1.4 | +0.4 ± 1.2 | +0.5 ± 0.7 |
| max cut | +6.7 ± 7.2 | +3.3 ± 1.9 * | +2.2 ± 1.4 * | +0.6 ± 1.4 |
| mean | +3.0 ± 0.9 * | +1.7 ± 0.5 * | +1.4 ± 0.5 * | +0.8 ± 0.3 * |
