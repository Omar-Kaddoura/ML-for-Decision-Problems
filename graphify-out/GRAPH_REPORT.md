# Graph Report - ML-for-Decision-Problems  (2026-12-29)

## Corpus Check
- 32 files · ~51,720 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 6 file(s) not represented in the graph (top: .tex 4, (none) 1, .npz 1)

## Summary
- 320 nodes · 627 edges · 14 communities (11 shown, 3 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 28 edges (avg confidence: 0.79)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `f3cbdd1b`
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
- results/timing.py
- CLAUDE.md

## God Nodes (most connected - your core abstractions)
1. `build_embedding_feature_tables()` - 19 edges
2. `Embedding` - 12 edges
3. `run_group()` - 11 edges
4. `main()` - 10 edges
5. `save_embedding_time_breakdown()` - 10 edges
6. `encodings()` - 10 edges
7. `create_generated_dataset()` - 9 edges
8. `save_embedding_metric_heatmap()` - 9 edges
9. `normalize_undirected_edges()` - 9 edges
10. `FastMapEmbedding` - 8 edges

## Surprising Connections (you probably didn't know these)
- `Papers` --references--> `graph2vec_inductive_infer()`  [INFERRED]
  papers/README.md → papers/results/timing.py
- `run_group()` --calls--> `AdamW`  [EXTRACTED]
  src/gnn/train.py → src/gnn/model.py
- `run_group()` --calls--> `Net`  [EXTRACTED]
  src/gnn/train.py → src/gnn/model.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Four Embedding Methods Compared on 500-Graph Runtime Benchmark** — figures_embedding_time_standalone_fastmap_only, figures_embedding_time_standalone_node2vec_pure, figures_embedding_time_standalone_deepwalk_pure, figures_embedding_time_standalone_graph2vec_pure, figures_embedding_time_standalone_graph_embedding_benchmark [EXTRACTED 1.00]

## Communities (14 total, 3 thin omitted)

### Community 0 - "visualize_classifier_results.py"
Cohesion: 0.25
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
Nodes (13): fit_score(), main(), PYTHONUNBUFFERED, PYTHONWARNINGS, run_all.sh script, ci(), main(), paired() (+5 more)

### Community 5 - "Embedding Time per Method (500 Graphs) Benchmark Chart"
Cohesion: 0.33
Nodes (6): Embedding Time per Method (500 Graphs) Benchmark Chart, deepwalk_pure (237.33s embedding time), fastmap_only (1.54s embedding time), graph2vec_pure (15.23s embedding time), Graph Embedding Runtime Benchmark (500-graph corpus), node2vec_pure (236.40s embedding time)

### Community 6 - "numpy"
Cohesion: 0.13
Nodes (14): cached_inputs(), encodings(), fastmap_pe(), fastmap_redraw(), feature_tables(), _generate(), graph_dict(), inner_folds() (+6 more)

### Community 7 - "gnn/timing.py"
Cohesion: 0.21
Nodes (5): fastmap_pivots_only(), lap_sparse(), main(), ms(), rwse_sparse()

### Community 8 - "fastmap_graph_ml_pipeline.py"
Cohesion: 0.06
Nodes (60): gensim, networkx, numpy, scikit-learn, aggregate_graph_features_fastmap_agreement(), aggregate_graph_features_fastmap_arrows_only(), aggregate_graph_features_fastmap_nn(), aggregate_graph_features_fastmap_nn_walk() (+52 more)

### Community 9 - "analyze.py"
Cohesion: 0.31
Nodes (5): ci(), load(), merge_g2v(), seeds_of(), summarize()

### Community 12 - "results/timing.py"
Cohesion: 0.15
Nodes (3): Papers, graph2vec_inductive_infer(), per_graph()

## Knowledge Gaps
- **7 isolated node(s):** `matplotlib`, `gensim`, `networkx`, `numpy`, `scikit-learn` (+2 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 117 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `fastmap_pivots_only()` connect `gnn/timing.py` to `numpy`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **What connects `matplotlib`, `gensim`, `networkx` to the rest of the system?**
  _7 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `train.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05587808417997097 - nodes in this community are weakly interconnected._
- **Should `Embedding.java` be split into smaller, more focused modules?**
  _Cohesion score 0.09269162210338681 - nodes in this community are weakly interconnected._
- **Should `results/timing.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07179487179487179 - nodes in this community are weakly interconnected._
- **Should `numpy` be split into smaller, more focused modules?**
  _Cohesion score 0.13333333333333333 - nodes in this community are weakly interconnected._
- **Should `fastmap_graph_ml_pipeline.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05809979494190021 - nodes in this community are weakly interconnected._