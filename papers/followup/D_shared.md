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
