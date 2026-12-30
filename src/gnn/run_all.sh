#!/bin/bash
# Reproduces src/gnn/results (about 1.5 h on an RTX A4500). Needs the .venv with torch and torch_geometric.
set -eu
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python; [ -x "$PY" ] || PY=../../.venv/bin/python
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
$PY timing.py                                   # first, while nothing else uses the CPU
$PY check.py
$PY baselines.py 12                             # about 5 min on 12 cores
rm -f results/*_cvcache.json                     # drop saved tuning results so everything is retrained
$PY train.py --arch gin
$PY train.py --arch gin --head threshold --variants none lappe rwse fastmap
$PY train.py --arch gps --variants none random lappe rwse fastmap fastmap_aug
$PY overfit.py
$PY summarize.py
