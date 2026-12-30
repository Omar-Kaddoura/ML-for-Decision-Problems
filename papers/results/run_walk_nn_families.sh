#!/bin/bash
# Node2Vec and DeepWalk with the NN-Graph readout on the BA and WS graphs.
# Same datasets, seeds and splits as run_all.sh. The methods that run_all.sh and
# run_g2v_inductive.sh already cover are rerun so that all differences are paired
# and the rerun can be checked against summary.json (see walk_nn_families.py).
# One single-threaded process per family and classifier (8 in total).
# Run from the repo root. PY can point to another interpreter.
set -u
PY=${PY:-.venv/bin/python}
R=papers/results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for gt in barabasi_albert watts_strogatz; do
  for clf in random_forest svm_rbf logistic_regression mlp; do
    $PY src/fastmap_graph_ml_pipeline.py --num-graphs 500 --dataset-seed 1 --n-seeds 10 --dimension 8 \
      --problems vertex_cover independent_set dominating_set clique --classifiers $clf --graph-type $gt \
      --embeddings fastmap_only fastmap_nn_b node2vec_pure node2vec_nn_b deepwalk_pure deepwalk_nn_b \
        graph2vec_inductive_infer graph_stats \
      --artifacts-dir $R/walknn_$gt/$clf > $R/log_walknn_${gt}_$clf.txt 2>&1 &
  done
done
wait
echo ALL DONE
