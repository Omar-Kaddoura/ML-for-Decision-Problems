# Part D: tables

Test accuracy in %, ± Nadeau-Bengio 95% interval over splits.

**1. One shared encoder against separate models (raw inputs, 335 training graphs, 10 splits)**

| model | family | problem | separate | shared | shared minus separate |
|---|---|---|---|---|---|
| GIN | ER | IS | 93.6 ± 1.6 | 93.2 ± 1.4 | -0.4 ± 0.5 |
| GIN | ER | DS | 96.3 ± 0.5 | 96.1 ± 0.8 | -0.2 ± 0.8 |
| GIN | ER | Clique | 93.6 ± 1.2 | 93.7 ± 1.0 | +0.1 ± 0.5 |
| GIN | ER | mean | 94.5 ± 0.9 | 94.3 ± 0.9 | -0.1 ± 0.2 |
| GIN | BA | IS | 95.2 ± 1.8 | 94.2 ± 0.8 | -1.0 ± 1.4 |
| GIN | BA | DS | 94.7 ± 0.8 | 94.3 ± 0.8 | -0.4 ± 1.0 |
| GIN | BA | Clique | 97.4 ± 0.8 | 97.6 ± 0.7 | +0.2 ± 0.6 |
| GIN | BA | mean | 95.8 ± 0.8 | 95.4 ± 0.5 | -0.4 ± 0.7 |
| GIN | WS | IS | 94.2 ± 1.2 | 94.3 ± 1.2 | +0.1 ± 0.5 |
| GIN | WS | DS | 96.7 ± 0.7 | 96.7 ± 0.6 | -0.0 ± 0.3 |
| GIN | WS | Clique | 96.5 ± 0.9 | 96.7 ± 0.7 | +0.1 ± 0.4 |
| GIN | WS | mean | 95.8 ± 0.5 | 95.9 ± 0.4 | +0.1 ± 0.3 |
| GIN | all | mean | | | -0.2 ± 0.3 |
| readout FastMap | ER | IS | 92.5 ± 1.4 | 92.5 ± 1.6 | -0.0 ± 0.7 |
| readout FastMap | ER | DS | 94.9 ± 0.9 | 95.1 ± 0.7 | +0.2 ± 0.7 |
| readout FastMap | ER | Clique | 94.0 ± 1.1 | 94.2 ± 0.8 | +0.1 ± 0.6 |
| readout FastMap | ER | mean | 93.8 ± 0.8 | 93.9 ± 0.7 | +0.1 ± 0.4 |
| readout FastMap | BA | IS | 89.8 ± 1.3 | 90.0 ± 1.2 | +0.2 ± 0.7 |
| readout FastMap | BA | DS | 93.7 ± 1.1 | 93.9 ± 0.6 | +0.1 ± 0.9 |
| readout FastMap | BA | Clique | 97.3 ± 0.5 | 97.4 ± 0.7 | +0.1 ± 0.3 |
| readout FastMap | BA | mean | 93.6 ± 0.5 | 93.8 ± 0.5 | +0.1 ± 0.5 |
| readout FastMap | WS | IS | 94.0 ± 1.1 | 94.1 ± 0.8 | +0.1 ± 0.7 |
| readout FastMap | WS | DS | 96.6 ± 0.8 | 96.6 ± 0.7 | -0.0 ± 0.4 |
| readout FastMap | WS | Clique | 96.6 ± 0.8 | 96.6 ± 0.9 | +0.0 ± 0.5 |
| readout FastMap | WS | mean | 95.7 ± 0.5 | 95.8 ± 0.5 | +0.0 ± 0.3 |
| readout FastMap | all | mean | | | +0.1 ± 0.2 |

**2. Unseen problem: accuracy by number of labelled graphs (5 splits)**

*Held-out problem: IS* (mean of the three families)

| method | 25 graphs | 50 graphs | 100 graphs | 335 graphs |
|---|---|---|---|---|
| GIN, pretrained frozen | 87.6 ± 3.9 | 89.7 ± 1.1 | 91.1 ± 1.1 | 92.8 ± 0.7 |
| GIN, random frozen | 87.1 ± 3.1 | 89.1 ± 0.8 | 91.0 ± 0.7 | 92.4 ± 0.6 |
| GIN, from scratch | 88.8 ± 2.6 | 91.4 ± 1.8 | 93.0 ± 1.4 | 94.3 ± 0.7 |
| readout FastMap, pretrained frozen | 88.4 ± 1.5 | 89.8 ± 0.7 | 90.8 ± 0.9 | 91.6 ± 0.5 |
| readout FastMap, random frozen | 84.0 ± 1.7 | 85.3 ± 1.1 | 87.2 ± 1.0 | 88.6 ± 0.8 |
| readout FastMap, from scratch | 89.2 ± 1.2 | 90.0 ± 0.9 | 91.4 ± 0.7 | 92.2 ± 0.4 |
| FastMap + NN-Graph | 85.2 ± 1.1 | 87.3 ± 2.4 | 88.9 ± 1.0 | 90.0 ± 1.1 |
| floor (n, k, k/n) | 73.1 ± 5.4 | 76.1 ± 2.0 | 75.4 ± 2.3 | 76.0 ± 1.8 |

*Held-out problem: DS* (mean of the three families)

| method | 25 graphs | 50 graphs | 100 graphs | 335 graphs |
|---|---|---|---|---|
| GIN, pretrained frozen | 91.2 ± 2.6 | 92.8 ± 1.3 | 94.1 ± 0.6 | 95.1 ± 0.4 |
| GIN, random frozen | 91.1 ± 1.8 | 92.9 ± 1.6 | 94.3 ± 1.0 | 95.3 ± 0.4 |
| GIN, from scratch | 92.5 ± 1.0 | 93.5 ± 1.2 | 94.7 ± 0.6 | 95.9 ± 0.4 |
| readout FastMap, pretrained frozen | 92.3 ± 0.7 | 93.6 ± 0.6 | 94.3 ± 0.5 | 95.0 ± 0.4 |
| readout FastMap, random frozen | 91.9 ± 0.8 | 92.5 ± 0.6 | 93.3 ± 0.6 | 93.9 ± 0.5 |
| readout FastMap, from scratch | 92.5 ± 1.7 | 93.9 ± 0.6 | 94.5 ± 0.4 | 95.0 ± 0.3 |
| FastMap + NN-Graph | 91.8 ± 1.8 | 93.0 ± 0.9 | 93.2 ± 0.6 | 94.7 ± 0.3 |
| floor (n, k, k/n) | 83.3 ± 2.6 | 85.1 ± 1.6 | 84.6 ± 1.7 | 85.8 ± 0.8 |

*Held-out problem: Clique* (mean of the three families)

| method | 25 graphs | 50 graphs | 100 graphs | 335 graphs |
|---|---|---|---|---|
| GIN, pretrained frozen | 92.0 ± 3.1 | 93.4 ± 2.3 | 94.7 ± 0.6 | 95.7 ± 0.3 |
| GIN, random frozen | 92.3 ± 1.6 | 93.4 ± 1.7 | 94.6 ± 0.9 | 95.7 ± 0.7 |
| GIN, from scratch | 93.1 ± 1.5 | 94.4 ± 1.6 | 95.3 ± 0.3 | 95.9 ± 0.5 |
| readout FastMap, pretrained frozen | 93.1 ± 1.1 | 94.0 ± 0.5 | 95.1 ± 0.4 | 95.6 ± 0.4 |
| readout FastMap, random frozen | 91.5 ± 1.0 | 92.8 ± 0.7 | 93.8 ± 0.3 | 94.8 ± 0.4 |
| readout FastMap, from scratch | 93.4 ± 1.0 | 94.2 ± 0.9 | 95.4 ± 0.9 | 96.1 ± 0.4 |
| FastMap + NN-Graph | 91.6 ± 2.9 | 93.8 ± 1.0 | 94.7 ± 0.8 | 95.1 ± 0.4 |
| floor (n, k, k/n) | 84.1 ± 2.3 | 84.7 ± 2.0 | 84.6 ± 0.8 | 84.5 ± 1.1 |

*Held-out problem: max cut* (mean of the three families)

| method | 25 graphs | 50 graphs | 100 graphs | 335 graphs |
|---|---|---|---|---|
| GIN, pretrained frozen | 72.7 ± 1.9 | 75.4 ± 1.4 | 78.1 ± 1.1 | 80.8 ± 1.9 |
| GIN, random frozen | 73.9 ± 1.5 | 76.0 ± 3.3 | 79.0 ± 1.6 | 81.1 ± 1.2 |
| GIN, from scratch | 76.3 ± 3.0 | 78.7 ± 1.3 | 79.2 ± 1.6 | 81.2 ± 1.9 |
| readout FastMap, pretrained frozen | 74.0 ± 2.0 | 76.3 ± 0.7 | 78.0 ± 0.7 | 79.7 ± 1.2 |
| readout FastMap, random frozen | 64.3 ± 1.2 | 66.4 ± 0.8 | 70.0 ± 1.2 | 73.4 ± 0.5 |
| readout FastMap, from scratch | 78.1 ± 2.3 | 79.8 ± 0.8 | 79.3 ± 1.3 | 81.4 ± 1.8 |
| FastMap + NN-Graph | 67.3 ± 7.0 | 73.0 ± 2.1 | 75.9 ± 1.6 | 79.1 ± 1.6 |
| floor (n, k, k/n) | 67.0 ± 1.7 | 69.4 ± 2.7 | 72.7 ± 1.1 | 73.3 ± 1.7 |

**Per family**

| held out | family | method | 25 | 50 | 100 | 335 |
|---|---|---|---|---|---|---|
| IS | ER | GIN, pretrained frozen | 87.0 ± 7.8 | 89.3 ± 3.9 | 91.2 ± 1.8 | 92.5 ± 1.2 |
| IS | ER | GIN, random frozen | 86.4 ± 5.2 | 88.7 ± 2.4 | 91.5 ± 1.3 | 92.5 ± 1.6 |
| IS | ER | GIN, from scratch | 88.7 ± 4.6 | 91.0 ± 2.3 | 92.7 ± 1.4 | 93.3 ± 1.0 |
| IS | ER | readout FastMap, pretrained frozen | 89.1 ± 1.9 | 90.3 ± 1.1 | 91.8 ± 1.7 | 92.1 ± 1.5 |
| IS | ER | readout FastMap, random frozen | 87.1 ± 3.9 | 87.6 ± 1.4 | 90.0 ± 1.4 | 90.7 ± 1.3 |
| IS | ER | readout FastMap, from scratch | 89.6 ± 1.8 | 90.5 ± 2.9 | 92.0 ± 2.0 | 92.4 ± 1.7 |
| IS | ER | FastMap + NN-Graph | 87.9 ± 5.6 | 89.9 ± 1.8 | 90.8 ± 1.2 | 92.0 ± 0.9 |
| IS | ER | floor (n, k, k/n) | 67.7 ± 4.9 | 69.4 ± 2.1 | 68.3 ± 3.3 | 68.6 ± 1.5 |
| IS | BA | GIN, pretrained frozen | 86.4 ± 5.9 | 88.2 ± 2.3 | 89.3 ± 2.1 | 91.7 ± 1.1 |
| IS | BA | GIN, random frozen | 85.7 ± 3.8 | 87.3 ± 1.8 | 88.9 ± 1.1 | 91.1 ± 1.9 |
| IS | BA | GIN, from scratch | 87.9 ± 4.7 | 90.9 ± 2.4 | 92.8 ± 2.5 | 95.1 ± 1.9 |
| IS | BA | readout FastMap, pretrained frozen | 85.2 ± 4.2 | 86.7 ± 1.5 | 87.7 ± 1.5 | 88.9 ± 1.4 |
| IS | BA | readout FastMap, random frozen | 79.9 ± 3.3 | 80.9 ± 2.8 | 82.6 ± 2.3 | 83.7 ± 1.8 |
| IS | BA | readout FastMap, from scratch | 86.3 ± 1.9 | 87.3 ± 1.5 | 88.6 ± 1.1 | 89.9 ± 1.3 |
| IS | BA | FastMap + NN-Graph | 79.6 ± 6.4 | 82.0 ± 5.4 | 84.7 ± 2.7 | 85.7 ± 2.9 |
| IS | BA | floor (n, k, k/n) | 73.4 ± 7.0 | 76.4 ± 2.6 | 76.5 ± 2.6 | 76.5 ± 2.6 |
| IS | WS | GIN, pretrained frozen | 89.4 ± 1.8 | 91.6 ± 2.9 | 92.7 ± 1.9 | 94.1 ± 1.3 |
| IS | WS | GIN, random frozen | 89.1 ± 3.8 | 91.3 ± 2.8 | 92.6 ± 1.6 | 93.8 ± 0.9 |
| IS | WS | GIN, from scratch | 89.9 ± 2.6 | 92.3 ± 3.8 | 93.6 ± 1.5 | 94.6 ± 1.1 |
| IS | WS | readout FastMap, pretrained frozen | 90.9 ± 1.9 | 92.4 ± 0.9 | 93.0 ± 0.9 | 93.8 ± 1.4 |
| IS | WS | readout FastMap, random frozen | 85.0 ± 1.9 | 87.3 ± 1.3 | 89.1 ± 2.1 | 91.4 ± 0.5 |
| IS | WS | readout FastMap, from scratch | 91.7 ± 2.0 | 92.3 ± 1.5 | 93.6 ± 0.7 | 94.3 ± 1.2 |
| IS | WS | FastMap + NN-Graph | 88.2 ± 3.5 | 90.0 ± 2.9 | 91.3 ± 1.4 | 92.2 ± 0.7 |
| IS | WS | floor (n, k, k/n) | 78.3 ± 10.0 | 82.4 ± 3.8 | 81.6 ± 3.8 | 82.8 ± 2.7 |
| DS | ER | GIN, pretrained frozen | 90.5 ± 8.3 | 92.9 ± 4.5 | 94.5 ± 1.3 | 95.6 ± 0.8 |
| DS | ER | GIN, random frozen | 90.4 ± 6.7 | 92.9 ± 4.0 | 94.7 ± 1.5 | 95.7 ± 0.5 |
| DS | ER | GIN, from scratch | 92.4 ± 2.8 | 93.5 ± 3.3 | 95.3 ± 1.2 | 96.2 ± 0.5 |
| DS | ER | readout FastMap, pretrained frozen | 92.3 ± 3.6 | 93.6 ± 2.0 | 94.4 ± 1.1 | 94.9 ± 1.2 |
| DS | ER | readout FastMap, random frozen | 92.0 ± 2.3 | 92.9 ± 1.2 | 93.8 ± 1.4 | 94.2 ± 1.1 |
| DS | ER | readout FastMap, from scratch | 92.4 ± 3.0 | 93.7 ± 2.4 | 94.1 ± 1.0 | 94.7 ± 1.0 |
| DS | ER | FastMap + NN-Graph | 92.2 ± 2.8 | 93.5 ± 1.8 | 94.1 ± 0.9 | 95.1 ± 0.8 |
| DS | ER | floor (n, k, k/n) | 77.1 ± 9.0 | 81.2 ± 2.3 | 80.6 ± 3.9 | 82.1 ± 1.3 |
| DS | BA | GIN, pretrained frozen | 89.6 ± 3.0 | 91.4 ± 1.2 | 92.5 ± 0.8 | 93.7 ± 1.0 |
| DS | BA | GIN, random frozen | 89.2 ± 4.9 | 91.3 ± 2.4 | 92.7 ± 1.9 | 93.9 ± 0.6 |
| DS | BA | GIN, from scratch | 90.9 ± 3.4 | 91.9 ± 1.9 | 93.1 ± 1.3 | 94.8 ± 1.2 |
| DS | BA | readout FastMap, pretrained frozen | 90.7 ± 2.3 | 91.7 ± 0.7 | 92.8 ± 0.5 | 93.5 ± 0.5 |
| DS | BA | readout FastMap, random frozen | 91.2 ± 2.1 | 91.5 ± 2.2 | 92.3 ± 0.6 | 92.8 ± 1.0 |
| DS | BA | readout FastMap, from scratch | 91.3 ± 3.3 | 92.3 ± 1.9 | 93.2 ± 0.3 | 93.8 ± 1.1 |
| DS | BA | FastMap + NN-Graph | 89.3 ± 4.8 | 91.0 ± 2.1 | 91.2 ± 1.4 | 92.5 ± 1.1 |
| DS | BA | floor (n, k, k/n) | 85.9 ± 4.2 | 86.3 ± 3.9 | 85.7 ± 3.5 | 87.5 ± 1.4 |
| DS | WS | GIN, pretrained frozen | 93.4 ± 3.1 | 94.2 ± 1.4 | 95.3 ± 0.6 | 96.0 ± 1.2 |
| DS | WS | GIN, random frozen | 93.8 ± 5.5 | 94.4 ± 1.6 | 95.5 ± 1.2 | 96.3 ± 0.9 |
| DS | WS | GIN, from scratch | 94.1 ± 4.2 | 95.2 ± 1.5 | 95.6 ± 0.8 | 96.7 ± 0.7 |
| DS | WS | readout FastMap, pretrained frozen | 93.9 ± 3.6 | 95.5 ± 1.4 | 95.8 ± 0.9 | 96.5 ± 0.7 |
| DS | WS | readout FastMap, random frozen | 92.4 ± 2.9 | 93.3 ± 1.7 | 93.9 ± 0.4 | 94.7 ± 0.9 |
| DS | WS | readout FastMap, from scratch | 93.9 ± 2.4 | 95.6 ± 2.5 | 96.3 ± 0.7 | 96.7 ± 0.9 |
| DS | WS | FastMap + NN-Graph | 93.8 ± 2.1 | 94.6 ± 2.4 | 94.3 ± 2.6 | 96.4 ± 0.9 |
| DS | WS | floor (n, k, k/n) | 86.8 ± 3.0 | 87.9 ± 1.3 | 87.4 ± 2.5 | 87.7 ± 1.3 |
| Clique | ER | GIN, pretrained frozen | 88.3 ± 3.7 | 90.4 ± 3.8 | 92.6 ± 1.5 | 93.6 ± 1.1 |
| Clique | ER | GIN, random frozen | 88.2 ± 3.8 | 90.1 ± 1.5 | 92.3 ± 1.7 | 93.4 ± 1.9 |
| Clique | ER | GIN, from scratch | 89.8 ± 2.9 | 91.8 ± 1.3 | 93.0 ± 1.4 | 93.8 ± 1.5 |
| Clique | ER | readout FastMap, pretrained frozen | 90.1 ± 1.9 | 91.3 ± 0.7 | 92.7 ± 0.3 | 93.2 ± 1.1 |
| Clique | ER | readout FastMap, random frozen | 88.1 ± 1.6 | 89.5 ± 1.5 | 91.4 ± 0.9 | 92.1 ± 0.9 |
| Clique | ER | readout FastMap, from scratch | 90.4 ± 2.6 | 91.6 ± 0.9 | 93.3 ± 1.3 | 94.2 ± 0.8 |
| Clique | ER | FastMap + NN-Graph | 87.1 ± 5.9 | 90.0 ± 2.0 | 91.1 ± 1.9 | 92.1 ± 1.2 |
| Clique | ER | floor (n, k, k/n) | 74.3 ± 3.5 | 74.6 ± 3.4 | 73.9 ± 2.3 | 74.0 ± 2.5 |
| Clique | BA | GIN, pretrained frozen | 94.6 ± 1.8 | 96.2 ± 1.5 | 96.4 ± 0.5 | 97.2 ± 0.6 |
| Clique | BA | GIN, random frozen | 95.5 ± 1.0 | 96.2 ± 1.2 | 96.6 ± 1.4 | 97.2 ± 0.5 |
| Clique | BA | GIN, from scratch | 95.8 ± 1.1 | 96.8 ± 1.1 | 96.9 ± 1.3 | 97.4 ± 0.4 |
| Clique | BA | readout FastMap, pretrained frozen | 95.9 ± 2.1 | 96.4 ± 0.9 | 96.6 ± 1.4 | 97.0 ± 0.8 |
| Clique | BA | readout FastMap, random frozen | 93.8 ± 2.1 | 94.9 ± 1.5 | 95.4 ± 1.1 | 96.4 ± 1.0 |
| Clique | BA | readout FastMap, from scratch | 96.0 ± 1.1 | 96.8 ± 0.7 | 97.0 ± 0.9 | 97.2 ± 0.6 |
| Clique | BA | FastMap + NN-Graph | 95.3 ± 2.4 | 96.4 ± 2.4 | 96.7 ± 1.5 | 96.6 ± 1.3 |
| Clique | BA | floor (n, k, k/n) | 89.6 ± 3.8 | 90.4 ± 1.3 | 90.5 ± 1.3 | 90.5 ± 1.3 |
| Clique | WS | GIN, pretrained frozen | 93.0 ± 5.3 | 93.4 ± 3.8 | 95.2 ± 1.4 | 96.2 ± 1.3 |
| Clique | WS | GIN, random frozen | 93.0 ± 4.0 | 94.0 ± 4.0 | 94.9 ± 2.2 | 96.3 ± 0.9 |
| Clique | WS | GIN, from scratch | 93.7 ± 3.6 | 94.6 ± 3.6 | 95.8 ± 1.6 | 96.5 ± 0.9 |
| Clique | WS | readout FastMap, pretrained frozen | 93.5 ± 3.6 | 94.4 ± 1.8 | 96.0 ± 1.1 | 96.5 ± 0.6 |
| Clique | WS | readout FastMap, random frozen | 92.6 ± 3.7 | 94.1 ± 2.2 | 94.7 ± 1.5 | 95.9 ± 0.5 |
| Clique | WS | readout FastMap, from scratch | 93.8 ± 2.4 | 94.3 ± 2.5 | 96.0 ± 1.7 | 96.8 ± 1.3 |
| Clique | WS | FastMap + NN-Graph | 92.3 ± 4.2 | 94.9 ± 2.3 | 96.2 ± 0.8 | 96.6 ± 1.5 |
| Clique | WS | floor (n, k, k/n) | 88.4 ± 3.3 | 89.0 ± 2.8 | 89.5 ± 1.4 | 88.9 ± 3.3 |
| max cut | ER | GIN, pretrained frozen | 68.4 ± 6.8 | 71.9 ± 4.1 | 75.7 ± 1.0 | 78.9 ± 2.0 |
| max cut | ER | GIN, random frozen | 69.0 ± 4.6 | 72.6 ± 5.7 | 76.7 ± 2.9 | 79.2 ± 2.4 |
| max cut | ER | GIN, from scratch | 71.8 ± 8.6 | 76.1 ± 4.2 | 74.7 ± 1.9 | 77.3 ± 4.7 |
| max cut | ER | readout FastMap, pretrained frozen | 68.3 ± 5.0 | 71.3 ± 1.7 | 73.7 ± 3.8 | 75.1 ± 2.1 |
| max cut | ER | readout FastMap, random frozen | 60.5 ± 5.5 | 62.9 ± 2.0 | 65.5 ± 0.5 | 67.5 ± 1.7 |
| max cut | ER | readout FastMap, from scratch | 74.6 ± 6.1 | 75.5 ± 4.3 | 73.4 ± 2.0 | 75.9 ± 2.5 |
| max cut | ER | FastMap + NN-Graph | 57.8 ± 8.3 | 62.1 ± 8.7 | 68.8 ± 1.2 | 72.9 ± 1.2 |
| max cut | ER | floor (n, k, k/n) | 53.6 ± 9.0 | 54.5 ± 7.8 | 60.8 ± 1.8 | 61.5 ± 1.2 |
| max cut | BA | GIN, pretrained frozen | 74.5 ± 2.2 | 77.7 ± 2.7 | 79.6 ± 2.7 | 81.7 ± 1.7 |
| max cut | BA | GIN, random frozen | 75.8 ± 5.3 | 77.7 ± 5.5 | 80.4 ± 1.8 | 81.5 ± 2.2 |
| max cut | BA | GIN, from scratch | 78.5 ± 4.0 | 80.3 ± 2.0 | 81.5 ± 1.5 | 82.7 ± 1.0 |
| max cut | BA | readout FastMap, pretrained frozen | 75.2 ± 4.0 | 77.3 ± 1.6 | 78.6 ± 1.2 | 80.8 ± 2.4 |
| max cut | BA | readout FastMap, random frozen | 63.8 ± 3.3 | 64.6 ± 0.6 | 67.8 ± 1.3 | 70.9 ± 1.4 |
| max cut | BA | readout FastMap, from scratch | 80.2 ± 4.5 | 81.7 ± 1.9 | 80.9 ± 3.7 | 83.0 ± 2.4 |
| max cut | BA | FastMap + NN-Graph | 68.7 ± 11.0 | 76.4 ± 3.3 | 77.9 ± 5.7 | 81.8 ± 2.7 |
| max cut | BA | floor (n, k, k/n) | 73.4 ± 11.1 | 78.6 ± 3.1 | 80.8 ± 3.4 | 81.3 ± 3.2 |
| max cut | WS | GIN, pretrained frozen | 75.3 ± 6.3 | 76.5 ± 4.7 | 79.1 ± 3.5 | 81.8 ± 3.7 |
| max cut | WS | GIN, random frozen | 76.8 ± 3.0 | 77.9 ± 3.9 | 80.0 ± 2.6 | 82.5 ± 3.1 |
| max cut | WS | GIN, from scratch | 78.6 ± 5.8 | 79.6 ± 3.0 | 81.3 ± 2.1 | 83.5 ± 2.4 |
| max cut | WS | readout FastMap, pretrained frozen | 78.4 ± 4.9 | 80.1 ± 3.0 | 81.8 ± 1.9 | 83.3 ± 1.5 |
| max cut | WS | readout FastMap, random frozen | 68.4 ± 2.6 | 71.7 ± 1.7 | 76.8 ± 3.8 | 81.7 ± 1.6 |
| max cut | WS | readout FastMap, from scratch | 79.4 ± 4.6 | 82.3 ± 2.8 | 83.6 ± 2.0 | 85.5 ± 1.5 |
| max cut | WS | FastMap + NN-Graph | 75.2 ± 3.3 | 80.5 ± 3.3 | 80.9 ± 2.9 | 82.6 ± 2.0 |
| max cut | WS | floor (n, k, k/n) | 74.0 ± 5.0 | 75.0 ± 5.0 | 76.5 ± 2.2 | 77.1 ± 3.4 |
