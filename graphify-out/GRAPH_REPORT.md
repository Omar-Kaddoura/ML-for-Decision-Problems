# Graph Report - ML-for-Decision-Problems  (2027-01-01)

## Corpus Check
- 102 files · ~191,966 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 37 file(s) not represented in the graph (top: .csv 29, .tex 4, (none) 2)
- WARNING: 37 of 180 files seen (21%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 793 nodes · 1484 edges · 54 communities (38 shown, 16 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 71 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `bcc0b3a6`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- visualize_classifier_results.py
- engine.py
- Embedding.java
- Points2Vec: ML for Graph Decision Problems
- numpy
- Embedding Time per Method (500 Graphs) Benchmark Chart
- numpy
- part_d.py
- fastmap_graph_ml_pipeline.py
- Watts-Strogatz
- pairs.py
- part_e.py
- results/timing.py
- CLAUDE.md
- exp_dims.py
- os
- Current task: follow-up study on suggestions 1 to 5
- lib.py
- sys
- sets.py
- exp_dims.py
- Is the FastMap comparison fair? Results from the PC
- show.py
- Follow-up study on suggestions 1 to 5
- Results
- analyze_fair.py
- Table
- report_bc.py
- train_gru.py
- Results
- Results
- Results
- report_b_checks.py
- GNN baselines and FastMap as a positional encoding
- report_cd_paired.py
- os
- maxcut.py
- Part A: larger graphs with exact labels
- Part B: all tables
- Part C: all tables
- Part E: tables
- standard_grid
- run_dims.sh
- run_walk_nn_families.sh
- report_c_checks.py
- B_checks.md
- C_checks.md
- C_shift_checks.md
- D_checks.md
- D_tables.md
- E_checks.md
- results/run_all.sh
- run_g2v_inductive.sh

## God Nodes (most connected - your core abstractions)
1. `build_embedding_feature_tables()` - 19 edges
2. `PairNet` - 13 edges
3. `small_train()` - 13 edges
4. `Embedding` - 12 edges
5. `solve_all()` - 12 edges
6. `BLinear` - 12 edges
7. `eval_standard()` - 11 edges
8. `GraphNet` - 11 edges
9. `name()` - 11 edges
10. `run_group()` - 11 edges

## Surprising Connections (you probably didn't know these)
- `Rules for every part` --references--> `create_generated_dataset()`  [INFERRED]
  HANDOFF.md → src/fastmap_graph_ml_pipeline.py
- `Plan (written before running)` --references--> `PairNet`  [INFERRED]
  papers/followup/C_readout.md → src/followup/nets.py
- `graph2vec_all()` --indirect_call--> `graphs()`  [INFERRED]
  papers/results/timing.py → src/followup/sets.py
- `graph2vec_inductive_infer()` --indirect_call--> `graphs()`  [INFERRED]
  papers/results/timing.py → src/followup/sets.py
- `graph2vec_new_graphs()` --indirect_call--> `graphs()`  [INFERRED]
  papers/results/timing.py → src/followup/sets.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Four Embedding Methods Compared on 500-Graph Runtime Benchmark** — figures_embedding_time_standalone_fastmap_only, figures_embedding_time_standalone_node2vec_pure, figures_embedding_time_standalone_deepwalk_pure, figures_embedding_time_standalone_graph2vec_pure, figures_embedding_time_standalone_graph_embedding_benchmark [EXTRACTED 1.00]

## Communities (54 total, 16 thin omitted)

### Community 0 - "visualize_classifier_results.py"
Cohesion: 0.08
Nodes (27): load(), per_split(), row(), test(), ci(), load(), merge_g2v(), seeds_of() (+19 more)

### Community 1 - "engine.py"
Cohesion: 0.05
Nodes (15): Bank, chunk_size(), group_inputs(), predict(), run(), score(), train(), AdamW (+7 more)

### Community 2 - "Embedding.java"
Cohesion: 0.09
Nodes (5): FastMapEmbedding, Embedding, Config, GraphData, NodeDistance

### Community 3 - "Points2Vec: ML for Graph Decision Problems"
Cohesion: 0.18
Nodes (10): Citation, Getting started, How it works, Points2Vec: ML for Graph Decision Problems, Repository structure, Requirements, Results, Run the pipeline (+2 more)

### Community 4 - "numpy"
Cohesion: 0.06
Nodes (27): check(), draw(), gen(), old_graphs(), par(), pilot(), to_adj(), cell() (+19 more)

### Community 5 - "Embedding Time per Method (500 Graphs) Benchmark Chart"
Cohesion: 0.33
Nodes (6): Embedding Time per Method (500 Graphs) Benchmark Chart, deepwalk_pure (237.33s embedding time), fastmap_only (1.54s embedding time), graph2vec_pure (15.23s embedding time), Graph Embedding Runtime Benchmark (500-graph corpus), node2vec_pure (236.40s embedding time)

### Community 6 - "numpy"
Cohesion: 0.09
Nodes (17): cached_inputs(), encodings(), fastmap_pe(), fastmap_redraw(), feature_tables(), _generate(), graph_dict(), inner_folds() (+9 more)

### Community 7 - "part_d.py"
Cohesion: 0.06
Nodes (22): Attention, GraphNet, Head, PairNet, acc(), bce(), chunks(), encode() (+14 more)

### Community 8 - "fastmap_graph_ml_pipeline.py"
Cohesion: 0.07
Nodes (60): gensim, networkx, numpy, scikit-learn, aggregate_graph_features_fastmap_agreement(), aggregate_graph_features_fastmap_arrows_only(), aggregate_graph_features_fastmap_nn(), aggregate_graph_features_fastmap_nn_walk() (+52 more)

### Community 9 - "Watts-Strogatz"
Cohesion: 0.06
Nodes (31): 1 accuracy by dimension, 1 accuracy by dimension, 1 accuracy by dimension, 1b FastMap minus baseline, same d, 1b FastMap minus baseline, same d, 1b FastMap minus baseline, same d, 1c FastMap NN-Graph at d=8 minus baseline at each d, 1c FastMap NN-Graph at d=8 minus baseline at each d (+23 more)

### Community 10 - "pairs.py"
Cohesion: 0.12
Nodes (16): bits(), embed(), embed_pair_graph(), groups(), keys(), make(), match(), max_is() (+8 more)

### Community 11 - "part_e.py"
Cohesion: 0.13
Nodes (12): Net, chunks(), correct(), cpu(), cpu_cell(), gpu(), predict(), scores() (+4 more)

### Community 12 - "results/timing.py"
Cohesion: 0.10
Nodes (6): graph2vec_all(), graph2vec_inductive_infer(), graph2vec_new_graphs(), per_graph(), graphs(), load()

### Community 14 - "exp_dims.py"
Cohesion: 0.50
Nodes (3): PYTHONUNBUFFERED, PYTHONWARNINGS, run_all.sh script

### Community 16 - "Current task: follow-up study on suggestions 1 to 5"
Cohesion: 0.15
Nodes (12): Current task: follow-up study on suggestions 1 to 5, Final report, Handoff between laptop and PC, Notes, Part A. Data and exact labels for larger graphs, Part B. Generalization with the existing methods (suggestions 3 and 5), Part C. Learnable readout of FastMap (suggestion 1), Part D. One representation for several problems (suggestion 4) (+4 more)

### Community 17 - "lib.py"
Cohesion: 0.11
Nodes (11): canonical_keys(), degree_sequence_features(), euclid(), load_saved(), mean_ci(), nng_ablations(), nng_features(), opt_of() (+3 more)

### Community 18 - "sys"
Cohesion: 0.19
Nodes (6): main(), name(), small_train(), main(), main(), cpu()

### Community 19 - "sets.py"
Cohesion: 0.22
Nodes (9): coords(), embed(), embed_one(), folds(), gdict(), nng(), redraw(), rwse() (+1 more)

### Community 20 - "exp_dims.py"
Cohesion: 0.17
Nodes (9): fresh_docs(), g2v_job(), g2v_table(), signature(), vertex_job(), eval_standard(), fit_predict(), g2v_vectors() (+1 more)

### Community 21 - "Is the FastMap comparison fair? Results from the PC"
Cohesion: 0.13
Nodes (14): 1. Dimensions, 2. Graph2Vec: how much is leakage?, 3. Shape without the 13 radius features (d = 8), 4. Embedding seeds (NN-Graph, d = 8), 5. Random vertex numbering (d = 8), 6. Time without walk generation, A version of the main claim that these results support, Claims in the paper (+6 more)

### Community 22 - "show.py"
Cohesion: 0.22
Nodes (6): cpu(), heads(), scratch(), load(), outcome(), truth()

### Community 23 - "Follow-up study on suggestions 1 to 5"
Cohesion: 0.15
Nodes (12): 1. All methods, 2. The decision on larger graphs (trained on 18 to 25 vertices), 3. What the learned readout uses (paired, in-family), 4. Unseen problem (mean of four held-out problems, paired), 5. Pairs with the same statistics but a different optimum (chance 50), Checks that passed, Follow-up study on suggestions 1 to 5, Problems and limits (+4 more)

### Community 24 - "Results"
Cohesion: 0.20
Nodes (9): 1. In-family accuracy (%), 2. Checks of the model, 3. Another family (accuracy in %), 4. Larger graphs (trained on 18 to 25 vertices, normalised inputs, mean over the larger sets), Answer, Limits, Part C: a learnable readout of FastMap coordinates, Plan (written before running) (+1 more)

### Community 25 - "analyze_fair.py"
Cohesion: 0.24
Nodes (6): main(), d(), read(), table(), acc_table(), paired()

### Community 26 - "Table"
Cohesion: 0.20
Nodes (4): build(), combine(), from_rows(), Table

### Community 27 - "report_bc.py"
Cohesion: 0.31
Nodes (6): cell(), collect(), on(), small_tables(), table(), tests()

### Community 28 - "train_gru.py"
Cohesion: 0.27
Nodes (5): make_seq(), Net, run(), acc(), batch()

### Community 29 - "Results"
Cohesion: 0.22
Nodes (8): 1. Family change, decision (accuracy in %, mean of three problems), 2. Larger graphs, decision (accuracy in %, trained on 18 to 25 vertices; always answering with the majority class gives 60.0), 3. The ratio opt/n (mean absolute error x 100, lower is better), Answer, Limits, Part B: generalization to larger graphs and to other families, Plan (written before running), Results

### Community 30 - "Results"
Cohesion: 0.22
Nodes (8): 1. Shared against separate (accuracy in %, mean of the three problems, 335 training graphs), 2. Unseen problem (accuracy in %, mean of the three families), Answer, Limits, Part D: one representation for several problems, Plan (written before running), Results, What the numbers say

### Community 31 - "Results"
Cohesion: 0.22
Nodes (8): Accuracy (%), Answer, Limits, Pairs and checks, Part E. Same statistics, different optimum, Plan (written before running), Results, What the numbers say

### Community 32 - "report_b_checks.py"
Cohesion: 0.22
Nodes (5): ci(), clipped(), family(), ci(), nb()

### Community 33 - "GNN baselines and FastMap as a positional encoding"
Cohesion: 0.29
Nodes (6): Accuracy, Encoding time (ms per graph, one CPU thread), GNN baselines and FastMap as a positional encoding, Limits, Setup, What the numbers say

### Community 37 - "Part A: larger graphs with exact labels"
Cohesion: 0.50
Nodes (3): Part A: larger graphs with exact labels, Plan (written before running), Results

### Community 38 - "Part B: all tables"
Cohesion: 0.50
Nodes (3): Decision, Part B: all tables, Ratio opt/n

### Community 39 - "Part C: all tables"
Cohesion: 0.50
Nodes (3): Decision, Part C: all tables, Ratio opt/n

### Community 40 - "Part E: tables"
Cohesion: 0.50
Nodes (3): Part E: tables, Set regular, Set swap

### Community 42 - "run_dims.sh"
Cohesion: 0.50
Nodes (3): N_JOBS, PY, run_dims.sh script

### Community 43 - "run_walk_nn_families.sh"
Cohesion: 0.50
Nodes (3): OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_walk_nn_families.sh script

## Knowledge Gaps
- **11 isolated node(s):** `PY`, `N_JOBS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `matplotlib` (+6 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 360 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **16 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `PairNet` connect `part_d.py` to `engine.py`, `part_e.py`, `Results`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **What connects `PY`, `N_JOBS`, `OMP_NUM_THREADS` to the rest of the system?**
  _11 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `visualize_classifier_results.py` be split into smaller, more focused modules?**
  _Cohesion score 0.083710407239819 - nodes in this community are weakly interconnected._
- **Why does `create_generated_dataset()` connect `fastmap_graph_ml_pipeline.py` to `Current task: follow-up study on suggestions 1 to 5`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Should `engine.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05027322404371585 - nodes in this community are weakly interconnected._
- **Why does `Rules for every part` connect `Current task: follow-up study on suggestions 1 to 5` to `fastmap_graph_ml_pipeline.py`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._
- **Should `Embedding.java` be split into smaller, more focused modules?**
  _Cohesion score 0.09269162210338681 - nodes in this community are weakly interconnected._