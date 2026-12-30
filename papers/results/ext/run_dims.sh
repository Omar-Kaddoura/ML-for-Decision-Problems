#!/bin/bash
# Fairness runs for papers/merged: dimension sweep, Graph2Vec leakage control, Shape without radii,
# embedding seeds, vertex relabelling, walk timing. Run from the repo root.
#   PY=<python> N_JOBS=<physical cores - 2> bash papers/results/ext/run_dims.sh
# exp_dims.py resumes from its CSV, so a stopped run can simply be started again.
set -eu
export PY=${PY:-.venv/bin/python} N_JOBS=${N_JOBS:-8}
X=papers/results/ext
mkdir -p $X/out $X/data
for d in erdos_renyi barabasi_albert watts_strogatz; do
  [ -f $X/data/${d}_s1/manifest.csv ] || $PY $X/make_data.py $d 1
done
$PY $X/check_data.py
for d in erdos_renyi_s1 barabasi_albert_s1 watts_strogatz_s1; do
  for e in exp_dims exp_fair exp_relabel; do
    echo "$e $d"; $PY $X/$e.py $d > $X/log_${e}_$d.txt 2>&1
  done
done
$PY $X/timing_walks.py > $X/log_timing_walks.txt 2>&1   # last, on an idle CPU
echo ALL DONE
