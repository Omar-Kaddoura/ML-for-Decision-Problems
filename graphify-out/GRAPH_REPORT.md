# Graph Report - ML-for-Decision-Problems  (2026-12-20)

## Corpus Check
- 15 files · ~18,920 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 139 nodes · 279 edges · 14 communities (12 shown, 2 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 12 edges (avg confidence: 0.83)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `c03605b7`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Results Visualization Scripts
- ndarray
- Embedding
- Paper Concepts and Classifiers
- train_gru.py
- Runtime Benchmark Figure
- papers/README.md
- fastmap_graph_ml_pipeline.py
- create_generated_dataset
- normalize_undirected_edges
- build_embedding_feature_tables
- aggregate_graph_features_fastmap_nn_walk_local
- aggregate_graph_features_fastmap_structure
- CLAUDE.md

## God Nodes (most connected - your core abstractions)
1. `build_embedding_feature_tables()` - 19 edges
2. `Embedding` - 12 edges
3. `main()` - 9 edges
4. `normalize_undirected_edges()` - 8 edges
5. `create_generated_dataset()` - 8 edges
6. `main()` - 8 edges
7. `save_embedding_time_breakdown()` - 8 edges
8. `Points2Vec: ML for Graph Decision Problems` - 8 edges
9. `FastMapEmbedding` - 7 edges
10. `save_embedding_metric_heatmap()` - 7 edges

## Surprising Connections (you probably didn't know these)
- `graph_signature()` --calls--> `normalize_undirected_edges()`  [EXTRACTED]
  src/fastmap_graph_ml_pipeline.py → src/fastmap_graph_ml_pipeline.py  _Bridges community 9 → community 8_
- `build_embedding_feature_tables()` --references--> `Path`  [EXTRACTED]
  src/fastmap_graph_ml_pipeline.py →   _Bridges community 8 → community 10_
- `aggregate_graph_features_fastmap_structure()` --calls--> `shortest_path_distances()`  [EXTRACTED]
  src/fastmap_graph_ml_pipeline.py → src/fastmap_graph_ml_pipeline.py  _Bridges community 1 → community 12_
- `aggregate_graph_features_fastmap_agreement()` --references--> `ndarray`  [EXTRACTED]
  src/fastmap_graph_ml_pipeline.py →   _Bridges community 1 → community 10_
- `aggregate_graph_features_fastmap_nn_walk()` --references--> `ndarray`  [EXTRACTED]
  src/fastmap_graph_ml_pipeline.py →   _Bridges community 1 → community 11_

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Four Embedding Methods Compared on 500-Graph Runtime Benchmark** — figures_embedding_time_standalone_fastmap_only, figures_embedding_time_standalone_node2vec_pure, figures_embedding_time_standalone_deepwalk_pure, figures_embedding_time_standalone_graph2vec_pure, figures_embedding_time_standalone_graph_embedding_benchmark [EXTRACTED 1.00]

## Communities (14 total, 2 thin omitted)

### Community 0 - "Results Visualization Scripts"
Cohesion: 0.29
Nodes (18): matplotlib, build_paths(), clear_old_visuals(), figure_output_path(), load_csv(), load_features(), load_results(), main() (+10 more)

### Community 1 - "ndarray"
Cohesion: 0.33
Nodes (10): ndarray, choose_distant_objects(), compute_radii(), fastmap_python(), random_walk(), run_deepwalk_embedding(), run_node2vec_embedding(), run_python_fastmap() (+2 more)

### Community 2 - "Embedding"
Cohesion: 0.14
Nodes (6): Override, FastMapEmbedding, Config, Embedding, GraphData, NodeDistance

### Community 3 - "Paper Concepts and Classifiers"
Cohesion: 0.18
Nodes (10): Citation, Getting started, How it works, Points2Vec: ML for Graph Decision Problems, Repository structure, Requirements, Results, Run the pipeline (+2 more)

### Community 4 - "train_gru.py"
Cohesion: 0.38
Nodes (4): make_seq(), Net, GRU over the nearest-neighbour walk. Run with system python3 (has torch).…, run()

### Community 5 - "Runtime Benchmark Figure"
Cohesion: 0.33
Nodes (9): Embedding Time per Method (500 Graphs) Benchmark Chart, deepwalk_pure (237.33s embedding time), Dual Linear/Log Scale Panel Presentation, fastmap_only (1.54s embedding time), FastMap Embedding Speed Advantage, graph2vec_pure (15.23s embedding time), Graph Embedding Runtime Benchmark (500-graph corpus), node2vec_pure (236.40s embedding time) (+1 more)

### Community 7 - "fastmap_graph_ml_pipeline.py"
Cohesion: 0.22
Nodes (8): gensim, networkx, numpy, scikit-learn, build_graph2vec_feature_rows(), stable_hash(), wl_subtree_document(), Build walk sequences + fastmap_only baseline on the same dataset/splits. Run…

### Community 8 - "create_generated_dataset"
Cohesion: 0.16
Nodes (16): aggregate_seed_results(), candidate_ks_for_problem(), classifier_from_name(), create_generated_dataset(), evaluate_embeddings(), graph_signature(), inductive_graph2vec_vectors(), label_for_problem() (+8 more)

### Community 9 - "normalize_undirected_edges"
Cohesion: 0.25
Nodes (11): build_neighbor_sets(), exact_target_value(), exact_vertex_cover_size(), is_clique(), is_dominating_set(), is_independent_set(), is_vertex_cover(), maximum_clique_size() (+3 more)

### Community 10 - "build_embedding_feature_tables"
Cohesion: 0.38
Nodes (7): aggregate_graph_features_fastmap_agreement(), aggregate_graph_features_fastmap_nn(), aggregate_graph_features_fastmap_only(), aggregate_pure_embedding(), aggregate_pure_graph2vec(), build_embedding_feature_tables(), safe_stats()

### Community 11 - "aggregate_graph_features_fastmap_nn_walk_local"
Cohesion: 0.40
Nodes (6): Graph, aggregate_graph_features_fastmap_nn_walk(), aggregate_graph_features_fastmap_nn_walk_local(), aggregate_graph_statistics(), nearest_neighbor_walk_order(), to_networkx_graph()

### Community 12 - "aggregate_graph_features_fastmap_structure"
Cohesion: 0.67
Nodes (3): aggregate_graph_features_fastmap_arrows_only(), aggregate_graph_features_fastmap_structure(), decompose_functional_graph()

## Knowledge Gaps
- **15 isolated node(s):** `graphify`, `Why FastMap?`, `Visuals`, `How it works`, `Results` (+10 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `build_embedding_feature_tables()` connect `build_embedding_feature_tables` to `ndarray`, `fastmap_graph_ml_pipeline.py`, `create_generated_dataset`, `aggregate_graph_features_fastmap_nn_walk_local`, `aggregate_graph_features_fastmap_structure`?**
  _High betweenness centrality (0.008) - this node is a cross-community bridge._
- **Why does `inductive_graph2vec_vectors()` connect `create_generated_dataset` to `ndarray`, `fastmap_graph_ml_pipeline.py`?**
  _High betweenness centrality (0.007) - this node is a cross-community bridge._
- **What connects `graphify`, `Why FastMap?`, `Visuals` to the rest of the system?**
  _15 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Embedding` be split into smaller, more focused modules?**
  _Cohesion score 0.14 - nodes in this community are weakly interconnected._