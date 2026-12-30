# Papers

- `fastmap-readouts/main.tex`: how to turn a FastMap embedding into a graph feature vector (readout comparison + controls).
- `fastmap-vs-embeddings/main.tex`: FastMap vs Node2Vec, DeepWalk, Graph2Vec (readout-controlled, end-to-end timing).
- `merged/main.tex`: the two papers above merged into one. Main story: training-free FastMap vs the learned embeddings (Node2Vec, DeepWalk, Graph2Vec) under a matched readout on all three graph families; the readout study, the GNNs and FastMap as a positional encoding support it (GNN code and numbers in `src/gnn/`, run with `src/gnn/run_all.sh`). Its figure comes from `merged/make_figure.py`. Its paired differences use Nadeau-Bengio corrected intervals.

Build: `cd papers/<paper> && tectonic main.tex`

Reproduce every number (from repo root, ~25 min on 10 cores):

```
./papers/results/run_all.sh          # main run, dimension sweep, graph families, GRU
./papers/results/run_g2v_inductive.sh   # inductive Graph2Vec (train graphs only), all 3 families
./papers/results/run_walk_nn_families.sh   # merged paper: Node2Vec/DeepWalk + NN-Graph on BA and WS
.venv/bin/python papers/results/nk_only.py
.venv/bin/python papers/results/timing.py   # run with nothing else on the CPU
.venv/bin/python papers/results/analyze.py  # writes summary.json and papers/figures/*.pdf
.venv/bin/python papers/results/walk_nn_families.py  # writes walk_nn_families.json, checks the rerun against summary.json
```

Graph2Vec: the papers report `graph2vec_inductive_infer` (Doc2Vec fit on each split's training
graphs, then every graph's vector inferred with the model frozen). `graph2vec_pure` is the old
transductive version (trained on all graphs, test graphs included), shown only for reference.
analyze.py checks that the rerun of `graph2vec_pure` in the g2v_* runs matches the main runs exactly
(`g2v_split_check_max_abs_dev` in summary.json must be 0), which proves the splits are identical.
