# Part A: larger graphs with exact labels

## Plan (written before running)

- **Solver** (`src/followup/solve.py`): `scipy.optimize.milp` (HiGHS, `mip_rel_gap=0`), one thread per solve.
  - Maximum independent set: one binary variable per vertex. Instead of one constraint per edge we use a greedy cover of the edges by cliques (at most one chosen vertex per clique). This has the same integer solutions and a tighter relaxation.
  - Minimum vertex cover: n minus the maximum independent set.
  - Minimum dominating set: one covering constraint per closed neighbourhood.
  - Maximum clique: `networkx.find_cliques` when the density is below 0.3, otherwise the independent set of the complement.
  - A result counts only if HiGHS reports status "optimal" and the returned vertex set is checked to be feasible and to have the reported size.
- **Check:** all three optima against the pipeline's branch-and-bound values on all 1,500 existing graphs. One disagreement stops the work.
- **Pilot:** 4 graphs per parameter choice at n = 50, 100 (all families), 200 and 500 (Barabási-Albert, Watts-Strogatz), time limit 60 s per solve. A size is generated if every solve of the pilot finishes and the projected total time on 6 processes is below about two hours.
- **Datasets:** 500 graphs per family and size, parameter choices of the paper (Erdős-Rényi p in {0.20, 0.35, 0.50, 0.65}; Barabási-Albert m in {2, 3, 4}; Watts-Strogatz ring degree 4 or 6 with rewiring 0.1, 0.3, 0.5), drawn by the pipeline's own generator. Dataset seeds: 1000 + n.
- **Dropping rule:** if more than 1% of the graphs of a setting are not solved to proven optimality in 600 s, the whole setting is dropped.
- **Instances:** k in opt-2, ..., opt+2 by the pipeline's own function.

## Results

**Solver check.** 6,000 optima on the 1,500 published graphs (four problems), 0 disagreements with the pipeline.

**Pilot** (4 graphs per parameter choice, 60 s limit, `A_pilot.csv`). Everything finished except Watts-Strogatz graphs with 500 vertices: 13 of 24 dominating set solves and 6 of 24 independent set solves hit the limit. By the rule above, **Watts-Strogatz at 500 vertices was not generated**. All other settings were.

**Datasets.** 9 sets of 500 graphs. All 4,500 graphs were solved to proven optimality for all problems, so nothing was dropped after the pilot. No set contains the same graph twice.

| family | n | edges (mean) | IS/n | DS/n | Clique/n | mean seconds IS, DS, Clique | slowest solve |
|---|---|---|---|---|---|---|---|
| Erdős-Rényi | 50 | 519 | 0.191 | 0.077 | 0.138 | 0.15, 0.09, 0.11 | 0.6 s |
| Erdős-Rényi | 100 | 2,111 | 0.122 | 0.048 | 0.086 | 3.43, 2.37, 2.33 | 11.5 s |
| Barabási-Albert | 50 | 139 | 0.488 | 0.161 | 0.076 | 0.01, 0.02, 0.00 | 0.1 s |
| Barabási-Albert | 100 | 291 | 0.496 | 0.152 | 0.039 | 0.03, 0.09, 0.00 | 0.9 s |
| Barabási-Albert | 200 | 575 | 0.511 | 0.150 | 0.019 | 0.13, 0.49, 0.00 | 3.8 s |
| Barabási-Albert | 500 | 1,450 | 0.517 | 0.145 | 0.008 | 3.07, 3.13, 0.01 | 50.2 s |
| Watts-Strogatz | 50 | 125 | 0.361 | 0.193 | 0.071 | 0.03, 0.06, 0.00 | 0.3 s |
| Watts-Strogatz | 100 | 250 | 0.364 | 0.189 | 0.035 | 0.14, 0.45, 0.00 | 2.9 s |
| Watts-Strogatz | 200 | 497 | 0.368 | 0.188 | 0.018 | 1.55, 10.63, 0.00 | 154.5 s |

IS/n, DS/n and Clique/n are mean optimum divided by n (`A_datasets.csv` also has the standard deviations). Vertex Cover is n minus Independent Set in every graph.

**What this means for the size tests.**
- In Barabási-Albert and Watts-Strogatz graphs, IS/n and DS/n stay almost the same when the graphs grow. A model that learned these ratios can transfer them.
- In Erdős-Rényi graphs all three ratios fall as n grows, because the edge probability is fixed and the graphs get denser in absolute terms. Clique/n falls towards zero in all families. There a model has to extrapolate to ratios it has never seen.
- The window of k is always opt-2 to opt+2. At 500 vertices this is 0.4% of n on each side, so the decision becomes much finer than at 18 to 25 vertices, where one step is about 5% of n.
