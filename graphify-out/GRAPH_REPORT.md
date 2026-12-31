# Graph Report - ML-for-Decision-Problems  (2026-12-31)

## Corpus Check
- 27 files · ~25,559 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 304 nodes · 555 edges · 14 communities (11 shown, 3 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 20 edges (avg confidence: 0.73)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `00295596`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- visualize_classifier_results.py
- train.py
- Embedding.java
- Paper Concepts and Classifiers
- train_gru.py
- Runtime Benchmark Figure
- data.py
- timing.py
- fastmap_graph_ml_pipeline.py
- CLAUDE.md
- run_all.sh
- papers/README.md
- Current task: fairness experiments for `papers/merged/main.tex`
- ambiguous_python_import_5cf985808070

## God Nodes (most connected - your core abstractions)
1. `build_embedding_feature_tables()` - 19 edges
2. `Embedding` - 12 edges
3. `encodings()` - 9 edges
4. `main()` - 9 edges
5. `normalize_undirected_edges()` - 8 edges
6. `create_generated_dataset()` - 8 edges
7. `main()` - 8 edges
8. `Net` - 8 edges
9. `Bank` - 8 edges
10. `run_group()` - 8 edges

## Surprising Connections (you probably didn't know these)
- `fastmap_pivots_only()` --calls--> `row()`  [INFERRED]
  src/gnn/timing.py → papers/merged/make_breakdown.py
- `Bank` --uses--> `Net`  [INFERRED]
  src/gnn/train.py → src/gnn/model.py
- `Bank` --uses--> `AdamW`  [INFERRED]
  src/gnn/train.py → src/gnn/model.py
- `run_group()` --calls--> `Net`  [EXTRACTED]
  src/gnn/train.py → src/gnn/model.py
- `run_group()` --calls--> `AdamW`  [EXTRACTED]
  src/gnn/train.py → src/gnn/model.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Four Embedding Methods Compared on 500-Graph Runtime Benchmark** — figures_embedding_time_standalone_fastmap_only, figures_embedding_time_standalone_node2vec_pure, figures_embedding_time_standalone_deepwalk_pure, figures_embedding_time_standalone_graph2vec_pure, figures_embedding_time_standalone_graph_embedding_benchmark [EXTRACTED 1.00]

## Communities (14 total, 3 thin omitted)

### Community 0 - "visualize_classifier_results.py"
Cohesion: 0.29
Nodes (18): matplotlib, build_paths(), clear_old_visuals(), figure_output_path(), load_csv(), load_features(), load_results(), main() (+10 more)

### Community 1 - "train.py"
Cohesion: 0.07
Nodes (30): argparse, itertools, math, no_grad, numpy, AdamW, Attention, BLinear (+22 more)

### Community 2 - "Embedding.java"
Cohesion: 0.09
Nodes (16): arraydeque, arraylist, arrays, file, filewriter, ioexception, list, locale (+8 more)

### Community 3 - "Paper Concepts and Classifiers"
Cohesion: 0.18
Nodes (10): Citation, Getting started, How it works, Points2Vec: ML for Graph Decision Problems, Repository structure, Requirements, Results, Run the pipeline (+2 more)

### Community 4 - "train_gru.py"
Cohesion: 0.07
Nodes (31): collections, csv, joblib, json, matplotlib, matplotlib_pyplot, os, per_split() (+23 more)

### Community 5 - "Runtime Benchmark Figure"
Cohesion: 0.33
Nodes (9): Embedding Time per Method (500 Graphs) Benchmark Chart, deepwalk_pure (237.33s embedding time), Dual Linear/Log Scale Panel Presentation, fastmap_only (1.54s embedding time), FastMap Embedding Speed Advantage, graph2vec_pure (15.23s embedding time), Graph Embedding Runtime Benchmark (500-graph corpus), node2vec_pure (236.40s embedding time) (+1 more)

### Community 6 - "data.py"
Cohesion: 0.12
Nodes (29): cached_inputs(), encodings(), fastmap_pe(), fastmap_redraw(), feature_tables(), _generate(), graph_dict(), inner_folds() (+21 more)

### Community 7 - "timing.py"
Cohesion: 0.14
Nodes (17): csr_matrix, scipy_sparse, scipy_sparse_csgraph, scipy_sparse_linalg, Correctness checks for data.py, model.py and timing.py. Run: python…, fastmap_pivots_only(), lap_sparse(), main() (+9 more)

### Community 8 - "fastmap_graph_ml_pipeline.py"
Cohesion: 0.06
Nodes (73): gensim_models, gensim_models_doc2vec, Graph, hashlib, networkx, gensim, networkx, numpy (+65 more)

### Community 14 - "run_all.sh"
Cohesion: 0.50
Nodes (3): PYTHONUNBUFFERED, PYTHONWARNINGS, run_all.sh script

### Community 16 - "Current task: fairness experiments for `papers/merged/main.tex`"
Cohesion: 0.22
Nodes (8): After this, on the laptop, Analyse, Context, Current task: fairness experiments for `papers/merged/main.tex`, Handoff between laptop and PC, Result, Rules, Run

## Knowledge Gaps
- **24 isolated node(s):** `run_all.sh script`, `PYTHONUNBUFFERED`, `PYTHONWARNINGS`, `graphify`, `Context` (+19 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Net` connect `train.py` to `timing.py`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **What connects `run_all.sh script`, `PYTHONUNBUFFERED`, `PYTHONWARNINGS` to the rest of the system?**
  _24 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `train.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06826241134751773 - nodes in this community are weakly interconnected._
- **Should `Embedding.java` be split into smaller, more focused modules?**
  _Cohesion score 0.08739495798319327 - nodes in this community are weakly interconnected._
- **Should `train_gru.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06666666666666667 - nodes in this community are weakly interconnected._
- **Should `data.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11724137931034483 - nodes in this community are weakly interconnected._
- **Should `timing.py` be split into smaller, more focused modules?**
  _Cohesion score 0.14035087719298245 - nodes in this community are weakly interconnected._