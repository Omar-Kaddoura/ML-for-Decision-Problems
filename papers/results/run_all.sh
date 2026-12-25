#!/bin/zsh
# Reproduces every number in both papers. Run from the repo root.
set -u
PY=.venv/bin/python
P=src/fastmap_graph_ml_pipeline.py
R=papers/results
COMMON=(--num-graphs 500 --dataset-seed 1 --n-seeds 10 --problems vertex_cover independent_set dominating_set clique
        --classifiers random_forest svm_rbf logistic_regression mlp)

# 1. main comparison: every readout and every embedding, ER graphs, d=8
$PY $P $COMMON --dimension 8 --artifacts-dir $R/main --embeddings \
  fastmap_only fastmap_nn fastmap_nn_a fastmap_nn_b fastmap_shuffled_nn_b fastmap_arrows_only \
  fastmap_nn_walk fastmap_nn_walk_local graph_stats \
  node2vec_pure node2vec_nn_b deepwalk_pure deepwalk_nn_b graph2vec_pure > $R/log_main.txt 2>&1 &

# 2. FastMap dimension sweep
for d in 2 4 16; do
  $PY $P $COMMON --dimension $d --artifacts-dir $R/dim_$d --embeddings fastmap_only fastmap_nn_b > $R/log_dim_$d.txt 2>&1 &
done

# 3. other graph families
for gt in barabasi_albert watts_strogatz; do
  $PY $P $COMMON --dimension 8 --graph-type $gt --artifacts-dir $R/family_$gt --embeddings \
    fastmap_only fastmap_nn_b graph_stats node2vec_pure deepwalk_pure graph2vec_pure > $R/log_family_$gt.txt 2>&1 &
done

# 4. GRU on the walk, same dataset, 10 seeds
( GRU_OUT=$R/gru GRU_NSEEDS=10 $PY src/gru_walk/build_data.py > $R/log_gru_build.txt 2>&1 && \
  for v in walk_coords shuffled_coords walk_full; do
    GRU_OUT=$R/gru GRU_THREADS=2 /usr/bin/python3 src/gru_walk/train_gru.py $v > $R/log_gru_$v.txt 2>&1 &
  done; wait ) &
wait
echo ALL DONE
