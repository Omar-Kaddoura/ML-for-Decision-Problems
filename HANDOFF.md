# Handoff between laptop and PC

How this file works: one machine writes a task under **Current task**, commits and pushes. On the other machine, tell Claude: "Pull main, read HANDOFF.md and do the current task." When it is done, that Claude fills in **Result**, sets the status and commits. Keep only the current task here; git history has the old ones.

- **Status:** WAITING FOR PC
- **Written:** 2026-12-30, on the laptop
- **Run on:** the PC. Do not run these experiments on the laptop, it overheats.

## Current task: fairness experiments for `papers/merged/main.tex`

Scripts are in `papers/results/ext`. The entry point is `run_dims.sh`; read its header first.

### Context
The paper compares FastMap with Node2Vec, DeepWalk and Graph2Vec for predicting NP-hard decision problems. These runs test whether that comparison is fair.

- `exp_dims.py`: all embeddings at d = 8, 16, 32, 64, and four Graph2Vec training regimes that split the "leakage" effect into corpus size, seeing the test graphs, and fitted vs inferred vectors.
- `exp_fair.py`: FastMap Shape without its 13 radius features (`fastmap_shape43`), and embedding seeds 43 and 44.
- `exp_relabel.py`: random vertex renumbering, because FastMap breaks ties by vertex index.
- `timing_walks.py`: skip-gram training time without the Python walk generation.

### Run
1. Use the project's Python environment. Laptop versions: numpy 2.4.6, scikit-learn 1.9.0, gensim 4.4.0, networkx 3.6.1, scipy 1.17.1. Report any difference.
2. Generate the datasets with `make_data.py` (`erdos_renyi 1`, `barabasi_albert 1`, `watts_strogatz 1`), then run `check_data.py`. If it says the data is DIFFERENT, stop and tell the user. Do not edit the hashes.
3. Quick test: `exp_dims.py erdos_renyi_s1 --smoke`. The final scripts were compiled but not test-run on the laptop, so fix any problem before going on.
4. In the background: `PY=<python> N_JOBS=<physical cores minus 2> bash papers/results/ext/run_dims.sh`. Expect very roughly an hour. If it stops, start it again: `exp_dims.py` resumes, the other scripts restart. Lower `N_JOBS` if the machine runs hot. `timing_walks.py` must run with nothing else on the CPU.

### Analyse
Write `papers/results/ext/FAIRNESS.md`. Use `lib.acc_table`, `lib.overall` and `lib.paired` (report `ci_nb`, the Nadeau-Bengio corrected interval, and wins). Compare only runs from this PC. For each graph family, answer:

1. Accuracy of every embedding and readout at each d. Does any baseline overtake FastMap when it gets more dimensions? Show all dimensions; do not pick the best d by test accuracy.
2. Graph2Vec at each d: `fresh_infer - ind_infer` (corpus size), `trans_infer - fresh_infer` (seeing the test graphs), `trans_fitted - trans_infer` (fitted vectors). How much of the paper's 3.4-point effect is really leakage?
3. `fastmap_shape43` vs `fastmap_only`, `node2vec_pure` and `deepwalk_pure` at d = 8.
4. FastMap vs Node2Vec and DeepWalk with NN-Graph (`nn_b`) for embedding seeds 42 (from `exp_dims`, d = 8), 43 and 44.
5. Relabelled vs original accuracy (d = 8) for each embedding, and whether the ranking changes.
6. Speedup of FastMap over skip-gram training alone (`fit_only_ms`), next to the full-time speedup.

End with a list of every claim in `papers/merged/main.tex` that the results support, weaken or contradict, with line numbers.

### Rules
- Report results that hurt FastMap as plainly as those that help it.
- Do not edit the paper yet. The user decides after seeing the results.
- Scope of the paper is comparing embeddings with each other. Do not add non-embedding methods to it.
- `papers/results` is git-ignored. Commit `FAIRNESS.md`, the new CSVs (`out/dims_*`, `out/fair_*`, `out/relabel_*`) and `out/timing_walks.json` with `git add -f`. Do not commit `data/` or logs.
- Ask the user before pushing.

## Result
_(The PC fills this in: a short summary, any problems, and a pointer to `FAIRNESS.md`.)_

## After this, on the laptop
1. Check the PC's numbers and give a final verdict on whether the paper is ready to submit.
2. Paper edits still open, waiting for the user's go-ahead:
   - Soften "ahead of DeepWalk" on Erdős-Rényi graphs: the lead is not significant on two further ER datasets.
   - Add those two ER datasets, and the shuffled-coordinates control for Barabási-Albert and Watts-Strogatz graphs.
   - Replace the Graph2Vec caveats (8 dimensions, leakage) with the new results.
   - State exact solver times (0.1 to 0.3 ms per graph at this size).
3. Next experiment to consider: larger graphs, where exact solvers are slow. This is the paper's main gap.
