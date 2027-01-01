# Part D: one representation for several problems

## Plan (written before running)

**Questions.** (1) Does one shared encoder with a head per problem match separate models? (2) Does an encoder trained on some problems help on a problem it has never seen?

**Data.** Published graphs with 18 to 25 vertices, each family separately. Vertex Cover and Independent Set are the same instances here, so only Independent Set is used and Vertex Cover never appears as "another" problem. A fourth, new problem is **maximum cut** (is there a cut with at least k edges, k in opt-2, ..., opt+2). Its optimum comes from full enumeration of all 2^(n-1) cuts on the GPU, checked against the integer program on a sample.

**Models.** GIN without encoding and the part C readout of FastMap (coordinates redrawn), both with raw inputs, the published form. Hidden 64, dropout 0.1, batch 32.

**1. Shared or separate.** One encoder, three heads (Independent Set, Dominating Set, Clique), loss = mean over problems, 150 epochs, grid of four chosen by 3-fold cross-validation (mean over the problems), 3 initialisations, splits 42 to 51. Compared with the separate models of parts B and C (same protocol, same splits).

**2. Unseen problem.** Held out in turn: Independent Set (encoder trained on Dominating Set and Clique), Dominating Set, Clique, and maximum cut (encoder trained on all three others). Splits 42 to 46, 3 initialisations. For the held-out problem 25, 50, 100 or all 335 training graphs carry labels (nested subsets).
- **pretrained, frozen:** the encoder sees all 335 training graphs with the labels of the other problems; then only a new head is trained.
- **random, frozen:** the same network, never trained; only the head is trained.
- **from scratch:** encoder and head trained on the labelled graphs of the held-out problem only.
- **FastMap + NN-Graph** with the four classifiers, which never sees any problem, and the floor n, k, k/n.

Training of heads and of the models from scratch: 1,650 updates for every budget (the number of updates of 150 epochs with 335 graphs). Grid of four, chosen by 3-fold cross-validation inside the labelled graphs: from scratch depth x learning rate as before; random frozen depth x learning rate {0.001, 0.004}; pretrained frozen: head learning rate {0.0005, 0.001, 0.002, 0.004} (its encoder was chosen on the other problems only). The graph vector of a frozen encoder is standardised with the labelled graphs.

**Reading the result.** One representation supports an unseen problem if "pretrained, frozen" beats "random, frozen" and comes close to "from scratch" with all labels, or beats it with few labels.

## Results

All tables, also per family: `D_tables.md`. Paired comparisons: `D_checks.md`. ± is the Nadeau-Bengio 95% interval over splits, * means the interval excludes 0. The enumeration of maximum cut agreed with the integer program on all 20 sampled graphs.

### Answer

- **Can one representation be trained for several problems at once? Yes.** One shared encoder with three heads is as accurate as three separate models: -0.2 ± 0.3 points for GIN, +0.1 ± 0.2 for the FastMap readout.
- **Does it support a problem it has never seen? Partly.** With the FastMap readout the frozen encoder is clearly better than an untrained one (+2.8 to +4.2 points). But it never beats training from scratch on the new problem, not even with 25 labelled graphs.
- **For GIN, pretraining adds nothing:** a frozen encoder with random weights does as well (-0.2 to 0.0 points).

By the rule in the plan, the FastMap readout passes the first half (better than random) and comes close to training from scratch for the three original problems. It does not for maximum cut with few labels. GIN fails the first half.

### 1. Shared against separate (accuracy in %, mean of the three problems, 335 training graphs)

| model | family | separate | shared | difference |
|---|---|---|---|---|
| GIN | ER | 94.5 | 94.3 | -0.1 ± 0.2 |
| GIN | BA | 95.8 | 95.4 | -0.4 ± 0.7 |
| GIN | WS | 95.8 | 95.9 | +0.1 ± 0.3 |
| readout FastMap | ER | 93.8 | 93.9 | +0.1 ± 0.4 |
| readout FastMap | BA | 93.6 | 93.8 | +0.1 ± 0.5 |
| readout FastMap | WS | 95.7 | 95.8 | +0.0 ± 0.3 |

No single problem and family shows a significant loss either. The shared model needs one encoder instead of three.

### 2. Unseen problem (accuracy in %, mean of the three families)

| method | IS: 25 | IS: 335 | DS: 25 | DS: 335 | Clique: 25 | Clique: 335 | max cut: 25 | max cut: 335 |
|---|---|---|---|---|---|---|---|---|
| GIN, pretrained frozen | 87.6 | 92.8 | 91.2 | 95.1 | 92.0 | 95.7 | 72.7 | 80.8 |
| GIN, random frozen | 87.1 | 92.4 | 91.1 | 95.3 | 92.3 | 95.7 | 73.9 | 81.1 |
| GIN, from scratch | 88.8 | 94.3 | 92.5 | 95.9 | 93.1 | 95.9 | 76.3 | 81.2 |
| readout FastMap, pretrained frozen | 88.4 | 91.6 | 92.3 | 95.0 | 93.1 | 95.6 | 74.0 | 79.7 |
| readout FastMap, random frozen | 84.0 | 88.6 | 91.9 | 93.9 | 91.5 | 94.8 | 64.3 | 73.4 |
| readout FastMap, from scratch | 89.2 | 92.2 | 92.5 | 95.0 | 93.4 | 96.1 | 78.1 | 81.4 |
| FastMap + NN-Graph | 85.2 | 90.0 | 91.8 | 94.7 | 91.6 | 95.1 | 67.3 | 79.1 |
| floor (n, k, k/n) | 73.1 | 76.0 | 83.3 | 85.8 | 84.1 | 84.5 | 67.0 | 73.3 |

25 and 335 are the numbers of labelled graphs of the new problem. The steps at 50 and 100 are in `D_tables.md`.

Pretrained frozen encoder minus the alternative, mean of the four held-out problems:

| comparison | 25 graphs | 50 | 100 | 335 |
|---|---|---|---|---|
| GIN: minus random frozen | -0.2 ± 1.0 | -0.0 ± 1.0 | -0.2 ± 0.6 | -0.0 ± 0.5 |
| GIN: minus from scratch | -1.8 ± 1.4 * | -1.7 ± 0.8 * | -1.0 ± 0.3 * | -0.7 ± 0.5 * |
| GIN: minus FastMap + NN-Graph | +1.9 ± 1.7 * | +1.1 ± 0.4 * | +1.4 ± 0.4 * | +1.4 ± 0.5 * |
| readout FastMap: minus random frozen | +4.1 ± 0.5 * | +4.2 ± 0.3 * | +3.5 ± 0.8 * | +2.8 ± 0.3 * |
| readout FastMap: minus from scratch | -1.4 ± 0.8 * | -1.1 ± 0.2 * | -0.6 ± 0.7 | -0.7 ± 0.5 * |
| readout FastMap: minus FastMap + NN-Graph | +3.0 ± 0.9 * | +1.7 ± 0.5 * | +1.4 ± 0.5 * | +0.8 ± 0.3 * |

### What the numbers say

- **The gain of the readout over a random encoder is mostly maximum cut and Independent Set** (+9.7 and +4.4 points with 25 graphs). For Dominating Set and Clique it is about one point.
- **Random GIN features are already very good here.** With sum pooling on small graphs, untrained message passing keeps most of what the head needs. So a good result of a frozen encoder alone would not prove that anything was learned.
- **FastMap + NN-Graph is the cheap alternative.** It has never seen any problem either, and is 0.8 to 3.0 points below the pretrained readout.
- **Maximum cut is the hard case.** Here pretraining on the other three problems is 4.1 ± 1.9 points worse than training from scratch with 25 graphs.

## Limits

- Small graphs of 18 to 25 vertices, each family separately, 5 splits for the unseen problem. The intervals at 25 graphs are wide.
- Only two or three problems were available for pretraining. More problems could give a more general encoder.
- Only the frozen encoder was tested, as planned. Fine-tuning the pretrained encoder might beat training from scratch with few labels.
- Vertex Cover was left out because it is the same question as Independent Set here.
