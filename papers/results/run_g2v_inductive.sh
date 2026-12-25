#!/bin/zsh
# Inductive Graph2Vec: Doc2Vec fit on training graphs only, test graphs inferred.
# graph2vec_inductive_infer also re-infers the training graphs so both sides match.
# Same datasets and seeds as run_all.sh; graph2vec_pure is rerun as a split check.
set -u
PY=.venv/bin/python
P=src/fastmap_graph_ml_pipeline.py
R=papers/results
COMMON=(--num-graphs 500 --dataset-seed 1 --n-seeds 10 --problems vertex_cover independent_set dominating_set clique
        --classifiers random_forest svm_rbf logistic_regression mlp --dimension 8
        --embeddings graph2vec_pure graph2vec_inductive graph2vec_inductive_infer)
$PY $P $COMMON --artifacts-dir $R/g2v_main > $R/log_g2v_main.txt 2>&1 &
for gt in barabasi_albert watts_strogatz; do
  $PY $P $COMMON --graph-type $gt --artifacts-dir $R/g2v_family_$gt > $R/log_g2v_family_$gt.txt 2>&1 &
done
wait
echo ALL DONE
