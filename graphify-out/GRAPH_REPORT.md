# Graph Report - ML-for-Decision-Problems  (2026-08-14)

## Corpus Check
- 5 files · ~12,296 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 115 nodes · 229 edges · 13 communities (12 shown, 1 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 12 edges (avg confidence: 0.83)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `1ee74796`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Results Visualization Scripts
- Python Embedding Backends
- Java Embedding Driver
- Paper Concepts and Classifiers
- Graph Generation and Data IO
- Runtime Benchmark Figure
- NP-Hard Decision Problems
- Java FastMap Algorithm
- Dataset and Instance Builder
- Exact Cover and Clique Solvers
- Graph2Vec WL Features
- Seed Aggregation and Statistics
- Dominating Set Solver

## God Nodes (most connected - your core abstractions)
1. `Embedding` - 12 edges
2. `build_embedding_feature_tables()` - 11 edges
3. `main()` - 9 edges
4. `normalize_undirected_edges()` - 8 edges
5. `create_generated_dataset()` - 8 edges
6. `main()` - 8 edges
7. `save_embedding_time_breakdown()` - 8 edges
8. `Points2Vec: ML for Graph Decision Problems` - 8 edges
9. `FastMapEmbedding` - 7 edges
10. `save_embedding_metric_heatmap()` - 7 edges

## Surprising Connections (you probably didn't know these)
- `build_neighbor_sets()` --calls--> `normalize_undirected_edges()`  [EXTRACTED]
  src/fastmap_graph_ml_pipeline.py → src/fastmap_graph_ml_pipeline.py  _Bridges community 6 → community 12_
- `exact_vertex_cover_size()` --calls--> `normalize_undirected_edges()`  [EXTRACTED]
  src/fastmap_graph_ml_pipeline.py → src/fastmap_graph_ml_pipeline.py  _Bridges community 6 → community 9_
- `graph_signature()` --calls--> `normalize_undirected_edges()`  [EXTRACTED]
  src/fastmap_graph_ml_pipeline.py → src/fastmap_graph_ml_pipeline.py  _Bridges community 6 → community 8_
- `exact_target_value()` --calls--> `minimum_dominating_set_size()`  [EXTRACTED]
  src/fastmap_graph_ml_pipeline.py → src/fastmap_graph_ml_pipeline.py  _Bridges community 12 → community 9_
- `create_generated_dataset()` --calls--> `exact_target_value()`  [EXTRACTED]
  src/fastmap_graph_ml_pipeline.py → src/fastmap_graph_ml_pipeline.py  _Bridges community 9 → community 8_

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Four Embedding Methods Compared on 500-Graph Runtime Benchmark** — figures_embedding_time_standalone_fastmap_only, figures_embedding_time_standalone_node2vec_pure, figures_embedding_time_standalone_deepwalk_pure, figures_embedding_time_standalone_graph2vec_pure, figures_embedding_time_standalone_graph_embedding_benchmark [EXTRACTED 1.00]

## Communities (13 total, 1 thin omitted)

### Community 0 - "Results Visualization Scripts"
Cohesion: 0.29
Nodes (18): matplotlib, build_paths(), clear_old_visuals(), figure_output_path(), load_csv(), load_features(), load_results(), main() (+10 more)

### Community 1 - "Python Embedding Backends"
Cohesion: 0.30
Nodes (14): ndarray, aggregate_graph_features_fastmap_only(), aggregate_pure_embedding(), aggregate_pure_graph2vec(), build_embedding_feature_tables(), build_graph2vec_feature_rows(), compute_radii(), fastmap_python() (+6 more)

### Community 2 - "Java Embedding Driver"
Cohesion: 0.23
Nodes (5): Override, Config, Embedding, GraphData, NodeDistance

### Community 3 - "Paper Concepts and Classifiers"
Cohesion: 0.18
Nodes (10): Citation, Getting started, How it works, Points2Vec: ML for Graph Decision Problems, Repository structure, Requirements, Results, Run the pipeline (+2 more)

### Community 4 - "Graph Generation and Data IO"
Cohesion: 0.22
Nodes (8): gensim, networkx, numpy, scikit-learn, choose_distant_objects(), classifier_from_name(), evaluate_embeddings(), random_walk()

### Community 5 - "Runtime Benchmark Figure"
Cohesion: 0.33
Nodes (9): Embedding Time per Method (500 Graphs) Benchmark Chart, deepwalk_pure (237.33s embedding time), Dual Linear/Log Scale Panel Presentation, fastmap_only (1.54s embedding time), FastMap Embedding Speed Advantage, graph2vec_pure (15.23s embedding time), Graph Embedding Runtime Benchmark (500-graph corpus), node2vec_pure (236.40s embedding time) (+1 more)

### Community 6 - "NP-Hard Decision Problems"
Cohesion: 0.50
Nodes (4): is_clique(), is_independent_set(), is_vertex_cover(), normalize_undirected_edges()

### Community 8 - "Dataset and Instance Builder"
Cohesion: 0.33
Nodes (9): candidate_ks_for_problem(), create_generated_dataset(), graph_signature(), label_for_problem(), load_manifest(), main(), Path, read_graph() (+1 more)

### Community 9 - "Exact Cover and Clique Solvers"
Cohesion: 0.83
Nodes (4): exact_target_value(), exact_vertex_cover_size(), maximum_clique_size(), maximum_independent_set_size()

### Community 10 - "Graph2Vec WL Features"
Cohesion: 0.50
Nodes (4): Graph, stable_hash(), to_networkx_graph(), wl_subtree_document()

### Community 11 - "Seed Aggregation and Statistics"
Cohesion: 0.67
Nodes (3): aggregate_seed_results(), Collapse results from repeated seeded runs into mean +/- std and 95% CI rows., _t_critical_95()

### Community 12 - "Dominating Set Solver"
Cohesion: 0.67
Nodes (3): build_neighbor_sets(), is_dominating_set(), minimum_dominating_set_size()

## Knowledge Gaps
- **13 isolated node(s):** `Why FastMap?`, `Visuals`, `How it works`, `Results`, `Repository structure` (+8 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **1 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Embedding` connect `Java Embedding Driver` to `Java FastMap Algorithm`?**
  _High betweenness centrality (0.027) - this node is a cross-community bridge._
- **What connects `Why FastMap?`, `Visuals`, `How it works` to the rest of the system?**
  _13 weakly-connected nodes found - possible documentation gaps or missing edges._