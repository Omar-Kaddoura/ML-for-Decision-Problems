# Handoff between laptop and PC

How this file works: one machine writes a task under **Current task**, commits and pushes. On the other machine, tell Claude: "Pull main, read HANDOFF.md and do the current task." When it is done, that Claude fills in **Result**, sets the status and commits. Keep only the current task here; git history has the old ones.

- **Status:** DONE on the PC (finished 2027-01-01)
- **Written:** 2026-12-31, on the laptop
- **Run on:** the PC. Do not run these experiments on the laptop, it overheats.

## Current task: follow-up study on suggestions 1 to 5

These come from the professor. Suggestion 6 (theory) is postponed: do not work on it.

1. A new representation that combines geometry and structure through a **learnable, permutation-invariant readout** of FastMap embeddings, instead of predefined summary statistics.
2. Can the geometric representation distinguish graphs with **identical classical structural statistics but different optimal solutions**?
3. **Generalization:** train on small graphs and test on much larger ones; train on one family and test on others.
4. Can **one representation support several problems**, including problems not seen while it was trained?
5. Compare with **modern GNNs and graph transformers**, not only traditional embeddings.

Do the parts in the order A to E below. Each part ends with a short report and a local commit, so work is never lost and the user can stop after any part. After part A, and again after part C, show the user the results and ask whether to go on.

### What exists already
- `papers/merged/main.tex`: the current paper, a comparison of embeddings. **Do not edit it.** This is a separate study. Its main numbers are in Tables 1 to 3.
- `src/fastmap_graph_ml_pipeline.py`: generators, exact solvers, FastMap, Node2Vec, DeepWalk, Graph2Vec and the readouts. `fastmap_nn_b` is the paper's NN-Graph readout (27 hand-made features).
- `papers/results/ext/lib.py`: splits, classifiers, `paired` (use its `ci_nb`, the Nadeau-Bengio interval).
- `src/gnn/`: GIN and a GraphGPS-style transformer, for Erdős-Rényi graphs with at most 25 vertices (`NMAX = 25` in `data.py`). FastMap coordinates as node inputs lowered accuracy there by about 2 points through memorisation. Redrawing the coordinates during training removed the loss but gave no gain.
- `src/gru_walk/`: a GRU on a nearest-neighbour walk. It depends on the order, and scored below the hand-made readouts.
- Early generalization results (Dec 21, laptop only, FastMap + NN-Graph): 18-20 to 22-25 vertices costs 5 to 6 points; another family costs about 11 points on average (77 to 87% accuracy). GNNs were not tested in either.

Put code in `src/followup/`, and reports and small CSVs in `papers/followup/`. Do not name any folder `results` or `ml_*`: git ignores those.

### Rules for every part
- Write the plan of each part (models, grids, seeds, comparisons) at the top of its report **before** running it. Mark anything added later as exploratory.
- Split by graph, never by instance. Choose hyperparameters on training graphs only, with the same grid size for every learned model. Test graphs are used once.
- Use the ten published splits (seeds 42 to 51), several initialisations for learned models, and `ci_nb` for splits of one dataset. That interval does not apply to separate test sets such as larger graphs; there, bootstrap over test graphs and also report the spread over training runs.
- Always show the floor that sees only `n`, `k` and `k/n`.
- Show results per problem and family, not only averages. Vertex Cover and Independent Set are the same instances here (k becomes n-k), so count them as one piece of evidence.
- Report results that hurt FastMap or the new readout as plainly as those that help. If the new readout does not beat GIN or NN-Graph, say so. Do not keep changing it until it wins.
- The study compares embeddings, learned readouts and GNNs. Do not add graph statistics or raw shortest-path distances as competing methods. In part E, statistics are used only to build the matched pairs.
- Do not overwrite existing data. `create_generated_dataset` **deletes every file in its target folder**, so always give it a new one.
- Smoke-test every script on a tiny case first. Leave two physical cores free. Make long runs resumable.

### Part A. Data and exact labels for larger graphs
1. The pipeline's solvers are too slow for this. Write an exact solver with `scipy.optimize.milp` (HiGHS, `mip_rel_gap=0`), one thread per solve: maximum independent set (vertex cover is n minus it), minimum dominating set, and maximum clique (`networkx.find_cliques`, or independent set on the complement for dense graphs).
2. **Check it** against the pipeline's solvers on all 1,500 existing graphs. They must agree on every one.
3. A label counts only if the solver proves optimality. Never use a time-limited solution as an optimum. If a setting has more than 1% unsolved graphs, drop the whole setting: removing only the hard graphs would bias the test.
4. A laptop pilot (one graph each, one thread) for orientation: Barabási-Albert (m=3) and Watts-Strogatz (degree 4) with 200 vertices solve in under 0.4 s. Erdős-Rényi with p = 0.2 or 0.5 takes up to 3.3 s at 100 vertices and does not finish in 8 s at 200. Other settings were not tried, so run a small pilot for each first.
5. Generate, with the parameter choices of the paper: 500 graphs per size for n = 50 and 100 in all three families, and n = 200 for Barabási-Albert and Watts-Strogatz. Go to 500 vertices for these two if the pilot allows it. Use new dataset seeds, and save the optimum of every graph.
6. Keep k in opt-2, ..., opt+2, so the 60% majority class stays. This range is relatively narrower on large graphs, where the optimum can be near 100. So also predict `opt/n` directly and report its error.

### Part B. Generalization with the existing methods (suggestions 3 and 5)
Methods: FastMap, Node2Vec and DeepWalk with NN-Graph, inductive Graph2Vec, GIN, and the transformer. GIN and the transformer without an encoding and with RWSE. d = 8.
1. Extend `src/gnn` to the other two families and to larger graphs. First reproduce the published Erdős-Rényi result (plain GIN 94.2%) as a check. Use smaller batches for large graphs, since attention is dense.
2. In-family accuracy of the GNNs on Barabási-Albert and Watts-Strogatz graphs, which is missing so far.
3. **Size:** train on the existing 18-25 vertex graphs, test on 50, 100, 200 and more, same family. Reference: the same method trained and tested at the large size, with the same number of training graphs.
4. **Family:** all six train/test pairs at 18-25 vertices, against the in-family result. Also train on two families and test on the third.
5. Sum pooling and raw `n` and `k` may extrapolate badly. Run every method with raw inputs and with size-normalised inputs (`k/n`, mean pooling), fixed in advance, and report both.

Question to answer: does FastMap lose less than the learned embeddings and the GNNs when size or family changes?

### Part C. Learnable readout of FastMap (suggestion 1)
1. Input of a graph: FastMap coordinates X (n x 8) and the edges. For each ordered vertex pair (v, u), build a token from the embedded distance, the per-axis absolute differences, and whether (v, u) is an edge. A shared MLP maps tokens to vectors, pooling over u gives one vector per vertex, a second MLP and pooling over v give the graph vector z. Then n, k, k/n and an MLP head. This is invariant to vertex order and needs no predefined statistics.
2. One variant with attention pooling (Set Transformer style). No further architectures unless marked exploratory.
3. Test the invariance numerically: permuting the rows of X and the adjacency matrix together must not change the output. Separately measure how much the output changes when FastMap itself is rerun with another start vertex or numbering, since the coordinates are not unique.
4. Redraw the coordinates during training to prevent the memorisation seen before. Report training and test accuracy with and without this.
5. Ablations, which decide whether geometry matters: coordinates only (no edges); edges only (no coordinates); coordinates shuffled among vertices.
6. Use the same readout on Node2Vec and DeepWalk coordinates, redrawn in the same way, so that a gain is not credited to FastMap wrongly.
7. Compare with NN-Graph, GIN and the transformer: in-family on all three families, and on the size and family shifts of part B.

Be precise in the report: with edges as input, this model is close to a one-layer GNN with geometric pair features. The claim to test is whether FastMap's geometry adds anything over "edges only" and over GIN.

### Part D. One representation for several problems (suggestion 4)
1. Train one shared encoder with one head per problem. Compare with separate models per problem.
2. **Unseen problem:** train the encoder on the other problems, freeze it, and train only a new head on the held-out problem. Do not hold out Vertex Cover while training on Independent Set or the reverse: they are the same question. The valid groups are {Vertex Cover, Independent Set}, {Dominating Set} and {Clique}.
3. Compare with: a random frozen encoder, an encoder trained from scratch on the held-out problem, and FastMap + NN-Graph, which never sees any problem. Vary the number of labelled graphs for the new head (for example 25, 50, 100, all).
4. Run it for the part C readout and for GIN. If time allows, add a new held-out problem with an exact ILP, such as maximum cut or minimum feedback vertex set.

### Part E. Same statistics, different optimum (suggestion 2)
1. Build pairs of graphs that agree **exactly** on n, number of edges, degree sequence, number of triangles, average clustering, diameter and number of components, but differ in the optimum of the problem. Start from existing graphs and use degree-preserving edge swaps, keeping a swap sequence only if all statistics match. Check every pair by direct computation, and check that the two graphs are not isomorphic.
2. Add a second, harder set of pairs that the 1-WL colour refinement test cannot tell apart, such as random regular graphs with equal n and degree. A plain GIN without encodings must be at chance there, which is a useful check of the code.
3. Task: which graph of a pair has the larger optimum? Chance is 50%. Split by source graph, so that no graph or its relatives occur in both training and test. Randomise the order within pairs, so that "original or swapped" gives nothing away. Report how many pairs were found per problem, family and optimum gap.
4. Methods: FastMap + NN-Graph, the part C readout, the same readouts on Node2Vec and DeepWalk coordinates, Graph2Vec, GIN, GIN with RWSE, and the transformer.
5. Controls: shuffled FastMap coordinates, and pairs made of a graph and a renumbered copy of itself. FastMap may give different coordinates for those, so this measures how much of a "difference" is only noise.

### Final report
Write `papers/followup/REPORT.md`: one page of plain answers to suggestions 1 to 5 first (yes, no or unclear, with the main number for each), then the tables, then problems and limits. Say which suggestion is strong enough to carry a second paper. Fill in **Result** below with a short version, set the status, and commit. **Ask the user before pushing.** Then run `graphify update .` as `CLAUDE.md` asks.

## Result
All parts A to E are finished. The full report is `papers/followup/REPORT.md`; each part has its own report next to it.

1. **Learnable readout: works, small gain.** +0.8 ± 0.4 points over NN-Graph, 1.4 ± 0.4 below GIN. Node2Vec coordinates give almost the same.
2. **Same statistics, different optimum: FastMap hardly sees it.** 58.3 and 63.7% (chance 50). The NN-Graph readout is at chance. GNNs with random-walk encodings reach 81 to 87%.
3. **Generalization: partly.** On larger graphs the decision falls to about the majority class by 100 vertices for nearly all methods, but the ratio opt/n transfers with FastMap, Node2Vec and DeepWalk (error x 100: 3.9, 3.6, 3.3; best GNN 8.9). Under a family change FastMap loses 7.7 points, Node2Vec 6.2, GIN 11.4.
4. **One representation for several problems: yes for known problems** (no loss from sharing). **Unclear for an unseen one:** better than an untrained encoder for the FastMap readout, but never better than training from scratch.
5. **GNNs and transformers:** 2.2 to 2.5 points better than FastMap + NN-Graph in-family, but much worse on dense graphs they were not trained for.

**Second paper:** suggestions 3 and 5 together are the strongest, as an evaluation paper with the pairs of suggestion 2 as a diagnostic. No part supports "FastMap is better than the other embeddings". A literature search for similar studies is still needed.

**Changed from the plan:** Watts-Strogatz graphs with 500 vertices were dropped after the pilot (too many unsolved). Maximum cut was added as an unseen problem. The check-ins after parts A and C were skipped because Omar asked for it. Raw outputs are only on the PC (`src/followup/runs/` and `src/followup/data/`).

## Notes
- The fairness task is finished and is now in the paper. `papers/results/ext/FAIRNESS.md` has the full report; its line numbers refer to the paper before these edits. `timing_walks.json` and `timing_check.json` now hold the laptop's times, which the paper uses. The PC's times, quoted in section 6 of that report, are in the files ending in `_pc.json`.
- Waiting for the professor: the venue (the paper has 16 pages), and whether this study belongs in the current paper or in a second one.
