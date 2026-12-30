# Graph Report - ML-for-Decision-Problems  (2026-12-30)

## Corpus Check
- 56 files · ~127,180 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 23 file(s) not represented in the graph (top: .csv 16, .tex 4, .npz 2)

## Summary
- 413 nodes · 779 edges · 24 communities (18 shown, 6 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 38 edges (avg confidence: 0.81)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `25449cd9`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- visualize_classifier_results.py
- train.py
- Embedding.java
- Points2Vec: ML for Graph Decision Problems
- results/timing.py
- Embedding Time per Method (500 Graphs) Benchmark Chart
- numpy
- gnn/timing.py
- fastmap_graph_ml_pipeline.py
- analyze.py
- results/run_all.sh
- run_g2v_inductive.sh
- lib.py
- CLAUDE.md
- exp_dims.py
- os
- Current task: fairness experiments for `papers/merged/main.tex`
- Analyse
- Table
- GNN baselines and FastMap as a positional encoding
- standard_grid
- run_dims.sh
- run_walk_nn_families.sh

## God Nodes (most connected - your core abstractions)
1. `build_embedding_feature_tables()` - 19 edges
2. `Embedding` - 12 edges
3. `eval_standard()` - 11 edges
4. `run_group()` - 11 edges
5. `main()` - 10 edges
6. `save_embedding_time_breakdown()` - 10 edges
7. `encodings()` - 10 edges
8. `Table` - 9 edges
9. `create_generated_dataset()` - 9 edges
10. `save_embedding_metric_heatmap()` - 9 edges

## Surprising Connections (you probably didn't know these)
- `Analyse` --references--> `acc_table()`  [INFERRED]
  HANDOFF.md → papers/results/ext/lib.py
- `Analyse` --references--> `overall()`  [INFERRED]
  HANDOFF.md → papers/results/ext/lib.py
- `Analyse` --references--> `paired()`  [INFERRED]
  HANDOFF.md → papers/results/ext/lib.py
- `Papers` --references--> `graph2vec_inductive_infer()`  [INFERRED]
  papers/README.md → papers/results/timing.py
- `build()` --calls--> `from_rows()`  [EXTRACTED]
  papers/results/ext/exp_dims.py → papers/results/ext/lib.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Four Embedding Methods Compared on 500-Graph Runtime Benchmark** — figures_embedding_time_standalone_fastmap_only, figures_embedding_time_standalone_node2vec_pure, figures_embedding_time_standalone_deepwalk_pure, figures_embedding_time_standalone_graph2vec_pure, figures_embedding_time_standalone_graph_embedding_benchmark [EXTRACTED 1.00]

## Communities (24 total, 6 thin omitted)

### Community 0 - "visualize_classifier_results.py"
Cohesion: 0.22
Nodes (17): matplotlib, build_paths(), clear_old_visuals(), figure_output_path(), load_csv(), load_features(), load_results(), main() (+9 more)

### Community 1 - "train.py"
Cohesion: 0.06
Nodes (12): AdamW, Attention, BLinear, BNorm, GIN, Net, Bank, main() (+4 more)

### Community 2 - "Embedding.java"
Cohesion: 0.09
Nodes (5): FastMapEmbedding, Embedding, Config, GraphData, NodeDistance

### Community 3 - "Points2Vec: ML for Graph Decision Problems"
Cohesion: 0.18
Nodes (10): Citation, Getting started, How it works, Points2Vec: ML for Graph Decision Problems, Repository structure, Requirements, Results, Run the pipeline (+2 more)

### Community 4 - "results/timing.py"
Cohesion: 0.07
Nodes (8): Papers, graph2vec_inductive_infer(), per_graph(), make_seq(), Net, run(), acc(), batch()

### Community 5 - "Embedding Time per Method (500 Graphs) Benchmark Chart"
Cohesion: 0.33
Nodes (6): Embedding Time per Method (500 Graphs) Benchmark Chart, deepwalk_pure (237.33s embedding time), fastmap_only (1.54s embedding time), graph2vec_pure (15.23s embedding time), Graph Embedding Runtime Benchmark (500-graph corpus), node2vec_pure (236.40s embedding time)

### Community 6 - "numpy"
Cohesion: 0.08
Nodes (22): fit_score(), main(), cached_inputs(), encodings(), fastmap_pe(), fastmap_redraw(), feature_tables(), _generate() (+14 more)

### Community 7 - "gnn/timing.py"
Cohesion: 0.18
Nodes (5): fastmap_pivots_only(), lap_sparse(), main(), ms(), rwse_sparse()

### Community 8 - "fastmap_graph_ml_pipeline.py"
Cohesion: 0.06
Nodes (60): gensim, networkx, numpy, scikit-learn, aggregate_graph_features_fastmap_agreement(), aggregate_graph_features_fastmap_arrows_only(), aggregate_graph_features_fastmap_nn(), aggregate_graph_features_fastmap_nn_walk() (+52 more)

### Community 9 - "analyze.py"
Cohesion: 0.31
Nodes (5): ci(), load(), merge_g2v(), seeds_of(), summarize()

### Community 12 - "lib.py"
Cohesion: 0.11
Nodes (10): canonical_keys(), degree_sequence_features(), euclid(), load_saved(), nng_ablations(), nng_features(), opt_of(), save_preds() (+2 more)

### Community 14 - "exp_dims.py"
Cohesion: 0.17
Nodes (9): fresh_docs(), g2v_job(), g2v_table(), signature(), vertex_job(), eval_standard(), fit_predict(), g2v_vectors() (+1 more)

### Community 15 - "os"
Cohesion: 0.22
Nodes (3): build(), build(), from_rows()

### Community 16 - "Current task: fairness experiments for `papers/merged/main.tex`"
Cohesion: 0.25
Nodes (7): After this, on the laptop, Context, Current task: fairness experiments for `papers/merged/main.tex`, Handoff between laptop and PC, Result, Rules, Run

### Community 17 - "Analyse"
Cohesion: 0.29
Nodes (5): Analyse, acc_table(), mean_ci(), overall(), paired()

### Community 19 - "GNN baselines and FastMap as a positional encoding"
Cohesion: 0.29
Nodes (6): Accuracy, Encoding time (ms per graph, one CPU thread), GNN baselines and FastMap as a positional encoding, Limits, Setup, What the numbers say

### Community 21 - "run_dims.sh"
Cohesion: 0.50
Nodes (3): N_JOBS, PY, run_dims.sh script

### Community 22 - "run_walk_nn_families.sh"
Cohesion: 0.50
Nodes (3): OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, run_walk_nn_families.sh script

## Knowledge Gaps
- **11 isolated node(s):** `PY`, `N_JOBS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `matplotlib` (+6 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 165 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Analyse` connect `Analyse` to `Current task: fairness experiments for `papers/merged/main.tex``?**
  _High betweenness centrality (0.032) - this node is a cross-community bridge._
- **What connects `PY`, `N_JOBS`, `OMP_NUM_THREADS` to the rest of the system?**
  _11 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `train.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05587808417997097 - nodes in this community are weakly interconnected._
- **Why does `Current task: fairness experiments for `papers/merged/main.tex`` connect `Current task: fairness experiments for `papers/merged/main.tex`` to `Analyse`?**
  _High betweenness centrality (0.028) - this node is a cross-community bridge._
- **Should `Embedding.java` be split into smaller, more focused modules?**
  _Cohesion score 0.09269162210338681 - nodes in this community are weakly interconnected._
- **Should `results/timing.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06825396825396825 - nodes in this community are weakly interconnected._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.0784313725490196 - nodes in this community are weakly interconnected._