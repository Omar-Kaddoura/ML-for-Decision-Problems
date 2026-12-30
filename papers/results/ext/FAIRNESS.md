# Is the FastMap comparison fair? Results from the PC

Run on 2026-12-30 for the task in `HANDOFF.md`. The paper has not been edited. Line numbers refer to `papers/merged/main.tex` at commit `25449cd`.

## Short answer

1. **The main claim holds in a weaker form.** With the same readout and the same d, FastMap is never more than 1.2 points behind the best learned embedding, at any d from 8 to 64 and on any family.
2. **"Level with Node2Vec" is not robust on Watts-Strogatz graphs.** FastMap is behind Node2Vec by 0.6 ±0.4 and behind DeepWalk by 0.5 ±0.3 (mean of three embedding seeds). The paper's seed happens to be the most favourable one there.
3. **FastMap's lead over Node2Vec on Barabási-Albert graphs with Shape comes entirely from its 13 extra radius features.** With the same 43 features the two tie (-0.0 ±0.6).
4. **The Graph2Vec leakage is real on Erdős-Rényi graphs:** 3.0 of the 3.4 points come from seeing the test graphs. On Barabási-Albert graphs only about half is leakage; the rest is a larger corpus.
5. **More dimensions do not rescue the baselines on Erdős-Rényi graphs**, but on Barabási-Albert graphs FastMap's lead over Graph2Vec is significant only at d = 8.
6. **FastMap is much faster, but the exact factor depends on the implementation.** Skip-gram training without walks and thread overhead still costs about 26 times as much as all of FastMap on this PC.

## How to read the numbers

- Accuracy in %, averaged over 4 problems, 4 classifiers and 10 splits. Differences are in points, with the Nadeau-Bengio corrected 95% interval (`ci_nb`) and the number of 16 problem-classifier cells won. **Bold** means the interval excludes zero.
- The full tables hold about 340 differences (some repeated), without correction for multiple testing, so some bold entries are expected by chance. Entries that barely exclude zero should not carry a claim alone.
- All tables use runs from this PC only. Full tables: `out/tables.md`, made by `analyze_fair.py`.

**Checks.** `check_data.py` reports all three datasets identical to the paper's. The smoke test passed and no script needed a fix. At d = 8 and seed 42, the results match the paper's to within 0.07 points for every embedding fitted without test graphs. Transductive Graph2Vec is fitted once per split here and once overall in the paper, and differs by up to 0.5.

**Library versions differ from the laptop:** numpy 2.5.5 (laptop 2.4.6), scikit-learn 1.10.0 (1.9.0), networkx 3.7 (3.6.1), scipy 1.18.1 (1.17.1). gensim 4.4.0 is the same. Python 3.12.10, Windows 11, Xeon w3-2435.

## 1. Dimensions

NN-Graph for the vertex embeddings, inductive Graph2Vec (Shape is in `out/tables.md`):

| Family | Embedding | d=8 | d=16 | d=32 | d=64 |
|---|---|---|---|---|---|
| Erdős-Rényi | FastMap | 92.2 | 91.9 | 91.9 | 91.9 |
| | Node2Vec | 92.1 | 91.8 | 91.9 | 92.0 |
| | DeepWalk | 91.4 | 91.3 | 91.6 | 91.7 |
| | Graph2Vec | 88.5 | 89.1 | 89.4 | 87.8 |
| Barabási-Albert | FastMap | 89.2 | 89.6 | 89.4 | 89.4 |
| | Node2Vec | 90.2 | 90.3 | 90.6 | 90.4 |
| | DeepWalk | 89.0 | 89.1 | 89.1 | 89.2 |
| | Graph2Vec | 86.8 | 87.6 | 87.9 | 88.3 |
| Watts-Strogatz | FastMap | 93.6 | 93.6 | 93.3 | 93.3 |
| | Node2Vec | 94.0 | 94.3 | 94.2 | 94.2 |
| | DeepWalk | 93.9 | 94.0 | 93.9 | 94.0 |
| | Graph2Vec | 94.3 | 94.3 | 94.3 | 94.4 |

FastMap minus baseline, same d:

| Family | Baseline | d=8 | d=16 | d=32 | d=64 |
|---|---|---|---|---|---|
| Erdős-Rényi | Node2Vec | +0.16 ±0.42 | +0.06 ±0.66 | +0.01 ±0.42 | -0.09 ±0.64 |
| | DeepWalk | **+0.86 ±0.26** | +0.59 ±0.71 | +0.30 ±0.86 | +0.17 ±0.69 |
| | Graph2Vec | **+3.72 ±2.38** | **+2.77 ±2.11** | +2.59 ±2.62 | **+4.07 ±2.33** |
| Barabási-Albert | Node2Vec | **-1.04 ±0.67** | **-0.74 ±0.72** | **-1.16 ±0.88** | -0.94 ±0.96 |
| | DeepWalk | +0.22 ±0.47 | +0.51 ±0.95 | +0.36 ±0.93 | +0.27 ±0.81 |
| | Graph2Vec | **+2.40 ±0.80** | +1.98 ±2.32 | +1.50 ±2.14 | +1.17 ±1.83 |
| Watts-Strogatz | Node2Vec | -0.43 ±0.60 | **-0.71 ±0.71** | **-0.85 ±0.44** | **-0.83 ±0.59** |
| | DeepWalk | -0.33 ±0.53 | -0.46 ±0.49 | **-0.56 ±0.41** | -0.63 ±0.69 |
| | Graph2Vec | **-0.69 ±0.57** | **-0.74 ±0.68** | **-1.00 ±0.55** | **-1.05 ±0.59** |

**Does a baseline overtake FastMap with more dimensions?**
- Erdős-Rényi: no.
- Barabási-Albert: no new one does. Node2Vec is already ahead at d = 8. Graph2Vec closes part of the gap but stays behind on average.
- Watts-Strogatz: Node2Vec and DeepWalk go from not significantly ahead to significantly ahead (Node2Vec from d = 16, DeepWalk at d = 32 only).
- If FastMap stays at d = 8 while the baseline grows, its largest deficit is 1.42 ±0.65, to Node2Vec with d = 32 on Barabási-Albert graphs.

NN-Graph is insensitive to d (FastMap changes by at most 0.4 points from d = 8). Shape is not: FastMap loses 2.1, 1.6 and 1.4 points at d = 64 on the three families.

## 2. Graph2Vec: how much is leakage?

| Family | Effect | d=8 | d=16 | d=32 | d=64 |
|---|---|---|---|---|---|
| Erdős-Rényi | larger corpus | +0.15 ±1.48 | -0.72 ±1.51 | -0.43 ±1.47 | +0.34 ±2.32 |
| | **seeing the test graphs** | **+2.98 ±1.94** | **+3.31 ±1.94** | **+2.88 ±2.55** | **+3.56 ±2.04** |
| | fitted, not inferred, vectors | +0.23 ±0.45 | **+0.35 ±0.33** | **+0.34 ±0.28** | **+0.37 ±0.26** |
| | total | **+3.36 ±2.58** | **+2.94 ±2.11** | **+2.78 ±2.34** | **+4.27 ±1.96** |
| Barabási-Albert | larger corpus | **+1.14 ±1.03** | +0.67 ±1.47 | +0.95 ±1.03 | +0.84 ±1.10 |
| | **seeing the test graphs** | **+1.28 ±1.18** | +1.23 ±1.42 | +1.00 ±1.54 | +0.75 ±1.32 |
| | fitted, not inferred, vectors | -0.12 ±0.60 | -0.06 ±0.25 | -0.01 ±0.33 | +0.05 ±0.35 |
| | total | **+2.30 ±1.04** | +1.85 ±1.98 | **+1.95 ±1.92** | +1.64 ±1.76 |
| Watts-Strogatz | larger corpus | -0.00 ±0.28 | -0.01 ±0.27 | -0.01 ±0.35 | -0.07 ±0.27 |
| | **seeing the test graphs** | **-0.36 ±0.19** | -0.42 ±0.46 | **-0.54 ±0.37** | **-0.63 ±0.59** |
| | fitted, not inferred, vectors | +0.12 ±0.20 | +0.15 ±0.23 | +0.21 ±0.33 | **+0.29 ±0.27** |
| | total | -0.24 ±0.46 | -0.28 ±0.46 | -0.34 ±0.41 | -0.42 ±0.43 |

- **Erdős-Rényi:** about 3.0 of the 3.4 points are leakage. The intervals are wide, so the size is uncertain, but the effect is there at every d.
- **Barabási-Albert:** 1.3 of 2.3 points at d = 8. Another 1.1 come from the larger corpus, which is a legitimate gain. Leakage is not significant at d ≥ 16.
- **Watts-Strogatz:** seeing the test graphs *lowers* accuracy slightly. We have no explanation.

## 3. Shape without the 13 radius features (d = 8)

| Difference | Erdős-Rényi | Barabási-Albert | Watts-Strogatz |
|---|---|---|---|
| 43 features minus 56 features (FastMap) | **-1.30 ±0.46** | **-1.31 ±0.68** | **-0.63 ±0.33** |
| FastMap minus Node2Vec, 56 vs 43 (as in the paper) | +0.48 ±0.89 | **+1.27 ±0.85** | -0.36 ±0.64 |
| FastMap minus Node2Vec, 43 vs 43 | -0.83 ±0.83 | -0.04 ±0.60 | **-0.99 ±0.69** |
| FastMap minus DeepWalk, 56 vs 43 (as in the paper) | **+2.14 ±0.76** | **+1.85 ±0.84** | **+2.46 ±0.61** |
| FastMap minus DeepWalk, 43 vs 43 | +0.84 ±0.87 | +0.54 ±0.54 | **+1.83 ±0.74** |
| FastMap: NN-Graph minus 43-feature Shape | **+2.98 ±0.62** | **+1.40 ±0.91** | **+2.33 ±0.65** |

The radius features read the graph's edges, and only FastMap has them. On equal features FastMap never leads Node2Vec under Shape. The -0.83 and +0.54 intervals only just include zero.

The last row suggests an answer to the open question in line 232, why NN-Graph does not help FastMap on Barabási-Albert graphs. It does help, by 1.4 points, once FastMap's Shape has no edge information either.

## 4. Embedding seeds (NN-Graph, d = 8)

| Family | Pair | seed 42 (paper) | seed 43 | seed 44 | mean of three |
|---|---|---|---|---|---|
| Erdős-Rényi | FastMap - Node2Vec | +0.16 ±0.42 | **-0.28 ±0.24** | +0.09 ±0.29 | -0.01 ±0.19 |
| | FastMap - DeepWalk | **+0.86 ±0.26** | +0.24 ±0.52 | +0.38 ±0.60 | **+0.49 ±0.26** |
| Barabási-Albert | FastMap - Node2Vec | **-1.04 ±0.67** | -0.44 ±0.92 | **-0.66 ±0.39** | **-0.71 ±0.54** |
| | FastMap - DeepWalk | +0.22 ±0.47 | +0.65 ±0.70 | +0.24 ±0.58 | +0.37 ±0.47 |
| Watts-Strogatz | FastMap - Node2Vec | -0.43 ±0.60 | **-0.75 ±0.32** | **-0.75 ±0.55** | **-0.64 ±0.36** |
| | FastMap - DeepWalk | -0.33 ±0.53 | **-0.56 ±0.43** | **-0.62 ±0.59** | **-0.50 ±0.33** |

The mean column averages the accuracies of the three seeds. Its interval covers the choice of split, not the choice of seed. Seed 42 is FastMap's best seed on Erdős-Rényi and Watts-Strogatz graphs and its worst against Node2Vec on Barabási-Albert graphs. **The paper should report the mean of several seeds.**

## 5. Random vertex numbering (d = 8)

| Family | Embedding | Shape | NN-Graph |
|---|---|---|---|
| Erdős-Rényi | FastMap | +0.17 ±0.47 | -0.15 ±0.47 |
| | Node2Vec | +0.23 ±0.49 | -0.18 ±0.62 |
| | DeepWalk | -0.17 ±0.74 | +0.28 ±0.55 |
| Barabási-Albert | FastMap | -0.16 ±0.79 | +0.01 ±0.77 |
| | Node2Vec | **-0.62 ±0.43** | -0.39 ±0.73 |
| | DeepWalk | +0.50 ±0.75 | +0.12 ±0.56 |
| Watts-Strogatz | FastMap | -0.21 ±0.62 | -0.24 ±0.38 |
| | Node2Vec | -0.07 ±0.83 | +0.07 ±0.73 |
| | DeepWalk | -0.45 ±0.85 | +0.01 ±0.52 |

(Relabelled minus original.) **We find no sign that FastMap profits from the vertex numbering.** One of 18 differences is significant, about what chance gives, and it concerns Node2Vec. With NN-Graph the ranking is the same on all three families. With Shape, Node2Vec and DeepWalk swap places on Barabási-Albert graphs. Renumbering also redraws the random walks, so these differences include seed noise. On the relabelled Watts-Strogatz graphs FastMap is again significantly behind Node2Vec (-0.74 ±0.52) and DeepWalk (-0.58 ±0.39).

## 6. Time without walk generation

Milliseconds per Erdős-Rényi graph, embedding only, without the readout:

| | FastMap | DeepWalk | Node2Vec |
|---|---|---|---|
| Total (`timing_walks.py`) | 0.74 | 168.1 (226×) | 203.3 (274×) |
| Skip-gram call inside the pipeline (`fit_only_ms`) | | 112.3 (151×) | 115.5 (155×) |
| Same calls back to back, 50 graphs (`timing_check.py`) | 0.69 | 56.8 (82×) | 56.5 (82×) |
| **Training kernel alone, 50 graphs** | 0.69 | **18.1 (26×)** | **18.1 (26×)** |

**Do not use the 151× or 226×.** The laptop needs about 21 ms for all of DeepWalk, readout included, so this PC's figures look inflated. The same skip-gram calls took 112 ms inside the pipeline and 57 ms on their own; I did not find the cause of that factor. gensim also starts worker threads in each of the 20 epochs. `timing_check.py`, which I added, calls gensim's compiled kernel directly without them, and the time drops to 18 ms.

What can be said: even with free walks and no thread overhead, skip-gram training costs about 26 times as much as FastMap on this PC. Adding the same readout to both sides would lower the ratio. For the paper, run `timing_walks.py` and `timing_check.py` on the laptop, where the published times come from. They take one to two minutes with one busy core.

## Claims in the paper

### Contradicted

| Line | Claim | Result |
|---|---|---|
| 29, 43 | FastMap is level with Node2Vec on Watts-Strogatz graphs | Behind by 0.64 ±0.36 over three seeds; also significant at d = 16, 32, 64 and after relabelling |
| 43 | Never significantly behind DeepWalk | Behind on Watts-Strogatz graphs: 0.50 ±0.33 over three seeds, and at d = 32 |
| 232 | Walk-based training yields no significant gain on two families | Only on Erdős-Rényi graphs |

### Weakened

These reproduce in the paper's own setup (d = 8, seed 42) but not, or only partly, beyond it.

| Line | Claim | Result |
|---|---|---|
| 115 | Not significantly behind Node2Vec or DeepWalk on Watts-Strogatz graphs | Significantly behind both with seeds 43 and 44 |
| 45, 113 | NN-Graph changes nothing for FastMap on Barabási-Albert graphs | Significant gain against the 43 features, and against the full Shape at d = 16, 32, 64 |
| 29, 44, 236 | On Barabási-Albert graphs, the readout turns a FastMap lead into a deficit; the usual readout names the wrong winner | The lead comes from 13 features only FastMap gets. With equal features Shape gives a tie, not a FastMap win. Line 113 already hints at this; the abstract does not |
| 109 | Ahead of DeepWalk on Erdős-Rényi graphs (0.9 ±0.4) | Three-seed mean 0.49 ±0.26; not significant for seeds 43 and 44, at d ≥ 16, or after relabelling |
| 111, 113 | FastMap's leads with Shape | Smaller with equal features and no longer significant, over DeepWalk on both families and over Graph2Vec on Barabási-Albert graphs (+1.00 ±1.47) |
| 29, 43, 113, 232 | Beats Graph2Vec on two families | Firm on Erdős-Rényi graphs. On Barabási-Albert graphs significant only at d = 8 |
| 117 | The largest significant deficit is 1.0 point | 1.2 at equal d (Barabási-Albert, d = 32); 1.4 if FastMap stays at d = 8 |
| 29, 43, 113, 117, 232, 244 | 1.0 point behind Node2Vec on Barabási-Albert graphs | 0.71 ±0.54 over three seeds. This one is in FastMap's favour |
| 147 | Effect of training on test graphs, Barabási-Albert: 1.8 points | Only about half is due to the test graphs |
| 29, 43, 137, 244 | 33 to 52 (or 89) times faster | Direction firm, factor depends on the implementation. State the lower bound as well |

### Supported

| Line | Claim | Result |
|---|---|---|
| 87 to 102 | Accuracies in Table 1 | Reproduced to within 0.07 points (transductive Graph2Vec to within 0.5) |
| 29, 43, 109, 244 | Level with Node2Vec on Erdős-Rényi graphs | -0.01 ±0.19 over three seeds; holds at every d |
| 29, 43, 117, 244 | Within about one point of the best learned embedding | At most 1.2 points at equal d |
| 29, 43, 115, 244 | 0.7 points behind Graph2Vec on Watts-Strogatz graphs | 0.7 to 1.05 across d |
| 44, 147 | Training on test graphs inflates Graph2Vec by 3.4 points on Erdős-Rényi graphs | 3.0 of 3.4 points are leakage |
| 147 | On Erdős-Rényi graphs this shortcut would rank Graph2Vec first instead of last | Reproduced: 91.9 against 90.5 for the best Shape result; 88.5 when fitted fairly |
| 113 | DeepWalk is level with FastMap on Barabási-Albert graphs | Not significant for any seed or d |
| 147 | No gain from it on Watts-Strogatz graphs | Confirmed; if anything it hurts |
| 45, 111, 180 | NN-Graph improves every embedding on Erdős-Rényi graphs | Significant at every d; largest at d = 64 |
| 180, 236 | The dimension hardly matters with NN-Graph | At most 0.4 points from d = 8 to 64. Not true for Shape |
| 236 | Node2Vec with NN-Graph is the safer choice for accuracy | Strengthened: ahead on two families, level on the third |
| 238 | A faster walk sampler would narrow the time gap | Yes, but training alone still costs far more than FastMap |

Not tested here: everything about GNNs, the readout controls in Table 3, and Graph2Vec's running time.

## A version of the main claim that these results support

> With the same readout, FastMap is level with the best learned embedding on Erdős-Rényi graphs and 0.6 to 0.7 points behind it on Barabási-Albert and Watts-Strogatz graphs, without any training and at a small fraction of the cost of walk-based methods.
