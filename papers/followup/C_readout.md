# Part C: a learnable readout of FastMap coordinates

## Plan (written before running)

**Claim to test.** Does FastMap's geometry add anything over the same model that sees only the edges, and over GIN? With edges as input this model is close to a one-layer GNN with geometric pair features, so a high accuracy alone proves nothing about geometry.

**Model** (`PairNet` in `src/followup/nets.py`). For each ordered pair (v, u): embedded distance, absolute difference on each of the 8 axes, edge flag. A shared MLP maps the token to 64 numbers; mean over u gives one vector per vertex; a second MLP and the mean over v give the graph vector z. The head is the one used for GIN: an MLP on z and the graph inputs. Raw and normalised versions as in part B (raw: also sums, and n, k, k/n; normalised: means and k/n).

**Variants.**

| name | coordinates | redrawn in training | edge flag | pooling | inputs |
|---|---|---|---|---|---|
| fastmap | FastMap | yes | yes | mean | raw, normalised |
| edges only | none | - | yes | mean | raw, normalised |
| node2vec | Node2Vec | yes | yes | mean | raw, normalised |
| deepwalk | DeepWalk | yes | yes | mean | raw, normalised |
| fastmap, fixed | FastMap | no | yes | mean | normalised |
| coordinates only | FastMap | yes | no | mean | normalised |
| shuffled | FastMap, vertices shuffled within the graph | yes | yes | mean | normalised |
| attention | FastMap | yes | yes | attention, 4 heads | normalised |

Redrawing: in every step the model sees one of 16 embeddings of the graph, computed after renumbering the vertices and with a new seed. The test uses the paper's embedding (seed 42, original numbering), which is not among the 16.

**Protocol.** That of part B: grid of four (layers per MLP {2, 3} x learning rate {0.001, 0.004}), 3-fold cross-validation on training graphs, 3 initialisations, 150 epochs, batch 32, dropout 0.1, hidden 64.
- In-family and tested on all shifts: splits 42 to 51 for the decision, 42 to 46 for opt/n.
- Two families, tested on the third: the four main variants, normalised inputs, splits 42 to 46.
- Reference at the large size: fastmap and edges only at 50 vertices. Not at 100 and above (the number of pairs makes it too expensive).

**Comparisons**, paired by split: fastmap minus edges only (decides whether geometry matters); fastmap minus GIN without encoding, GIN with RWSE and the transformer; fastmap minus NN-Graph on the same coordinates; fastmap minus node2vec and deepwalk; fastmap minus shuffled; redrawn minus fixed.

**Checks.** (1) Permuting the rows of X together with the adjacency matrix must not change the output. (2) How much the output changes when FastMap is rerun with another numbering and start vertex: share of decisions that flip, and the accuracy with each rerun. (3) Training and test accuracy with and without redrawing.

No further architectures. Anything added later is marked exploratory.
