| Method | Overall | VC | IS | DS | Clique |
|---|---|---|---|---|---|
| GIN + rwse | 94.8 ± 0.3 | 94.4 ± 0.5 | 94.3 ± 0.6 | 96.4 ± 0.4 | 94.0 ± 0.3 |
| GIN + random | 94.5 ± 0.4 | 94.0 ± 0.7 | 94.0 ± 0.7 | 96.5 ± 0.3 | 93.7 ± 0.4 |
| GPS + rwse | 94.5 ± 0.4 | 94.3 ± 0.6 | 94.1 ± 0.6 | 95.8 ± 0.4 | 93.7 ± 0.5 |
| GPS + lappe | 94.3 ± 0.4 | 93.9 ± 0.4 | 94.0 ± 0.5 | 95.8 ± 0.3 | 93.8 ± 0.5 |
| GIN + fastmap_aug | 94.3 ± 0.4 | 93.8 ± 0.7 | 93.7 ± 0.6 | 95.9 ± 0.4 | 93.8 ± 0.4 |
| GIN + none+stats | 94.3 ± 0.4 | 93.5 ± 0.5 | 93.4 ± 0.5 | 96.3 ± 0.4 | 94.0 ± 0.5 |
| GIN + none | 94.2 ± 0.4 | 93.5 ± 0.7 | 93.6 ± 0.6 | 96.3 ± 0.2 | 93.6 ± 0.5 |
| GPS + random | 94.2 ± 0.4 | 93.6 ± 0.5 | 93.5 ± 0.5 | 96.0 ± 0.4 | 93.9 ± 0.4 |
| GIN + lappe | 94.2 ± 0.4 | 93.6 ± 0.6 | 93.8 ± 0.6 | 96.0 ± 0.3 | 93.5 ± 0.5 |
| GPS + fastmap_aug | 94.2 ± 0.4 | 93.5 ± 0.7 | 93.4 ± 0.6 | 95.7 ± 0.4 | 94.0 ± 0.3 |
| GPS + none | 94.1 ± 0.3 | 93.3 ± 0.4 | 93.4 ± 0.5 | 95.8 ± 0.4 | 94.0 ± 0.4 |
| GIN + rwse [threshold head] | 94.0 ± 0.3 | 92.6 ± 0.5 | 93.6 ± 0.5 | 95.9 ± 0.4 | 93.8 ± 0.5 |
| graph_stats+fastmap_nn_b (CV-selected clf) | 94.0 ± 0.2 | 93.2 ± 0.4 | 93.2 ± 0.4 | 95.4 ± 0.4 | 94.0 ± 0.3 |
| graph_stats (CV-selected clf) | 93.6 ± 0.3 | 92.4 ± 0.4 | 92.4 ± 0.4 | 95.6 ± 0.5 | 94.0 ± 0.4 |
| graph_stats (mean of 4 clf) | 93.6 ± 0.3 | 92.4 ± 0.4 | 92.5 ± 0.4 | 95.4 ± 0.4 | 94.0 ± 0.4 |
| GIN + lappe [threshold head] | 93.5 ± 0.3 | 92.0 ± 0.4 | 93.0 ± 0.5 | 95.7 ± 0.3 | 93.4 ± 0.4 |
| GIN + none [threshold head] | 93.4 ± 0.4 | 91.8 ± 0.5 | 92.7 ± 0.6 | 95.8 ± 0.5 | 93.5 ± 0.4 |
| graph_stats+fastmap_nn_b (mean of 4 clf) | 93.2 ± 0.1 | 92.0 ± 0.3 | 92.1 ± 0.3 | 94.9 ± 0.4 | 93.5 ± 0.1 |
| fastmap_nn_b (CV-selected clf) | 92.9 ± 0.4 | 92.2 ± 0.6 | 92.2 ± 0.5 | 95.1 ± 0.4 | 92.2 ± 0.4 |
| GIN + fastmap | 92.4 ± 0.3 | 91.9 ± 0.5 | 91.9 ± 0.4 | 94.1 ± 0.3 | 91.9 ± 0.3 |
| fastmap_nn_b (mean of 4 clf) | 92.2 ± 0.2 | 91.2 ± 0.4 | 91.3 ± 0.4 | 94.6 ± 0.3 | 91.7 ± 0.2 |
| GPS + fastmap | 91.9 ± 0.3 | 91.2 ± 0.3 | 91.1 ± 0.4 | 93.6 ± 0.3 | 91.6 ± 0.5 |
| GIN + fastmap [threshold head] | 91.8 ± 0.3 | 90.2 ± 0.5 | 91.5 ± 0.4 | 94.1 ± 0.2 | 91.6 ± 0.4 |
| nk_only (CV-selected clf) | 73.0 ± 0.6 | 68.4 ± 0.9 | 68.0 ± 1.0 | 81.1 ± 0.9 | 74.4 ± 0.9 |
| nk_only (mean of 4 clf) | 72.8 ± 0.5 | 68.2 ± 0.8 | 68.3 ± 0.7 | 80.9 ± 0.6 | 73.9 ± 0.6 |

| Contrast (overall accuracy, points) | Diff | 95% CI | corrected CI | seeds won |
|---|---|---|---|---|
| GIN + none vs GIN + lappe | +0.01 | ±0.23 | ±0.55 | 4/10 |
| GIN + none vs GIN + rwse | -0.53 | ±0.33 | ±0.81 | 1/10 |
| GIN + none vs GIN + random | -0.31 | ±0.14 | ±0.34 | 0/10 |
| GIN + none vs graph_stats (CV-selected clf) | +0.65 | ±0.35 | ±0.85 | 9/10 |
| GIN + none vs fastmap_nn_b (CV-selected clf) | +1.31 | ±0.41 | ±1.01 | 10/10 |
| GIN + random vs GIN + none | +0.31 | ±0.14 | ±0.34 | 10/10 |
| GIN + random vs GIN + lappe | +0.31 | ±0.17 | ±0.42 | 9/10 |
| GIN + random vs GIN + rwse | -0.22 | ±0.36 | ±0.87 | 3/10 |
| GIN + random vs graph_stats (CV-selected clf) | +0.96 | ±0.41 | ±0.99 | 10/10 |
| GIN + random vs fastmap_nn_b (CV-selected clf) | +1.62 | ±0.38 | ±0.92 | 10/10 |
| GIN + lappe vs GIN + none | -0.01 | ±0.23 | ±0.55 | 6/10 |
| GIN + lappe vs GIN + rwse | -0.54 | ±0.33 | ±0.79 | 1/10 |
| GIN + lappe vs GIN + random | -0.31 | ±0.17 | ±0.42 | 1/10 |
| GIN + lappe vs graph_stats (CV-selected clf) | +0.64 | ±0.38 | ±0.93 | 9/10 |
| GIN + lappe vs fastmap_nn_b (CV-selected clf) | +1.30 | ±0.38 | ±0.92 | 10/10 |
| GIN + rwse vs GIN + none | +0.53 | ±0.33 | ±0.81 | 9/10 |
| GIN + rwse vs GIN + lappe | +0.54 | ±0.33 | ±0.79 | 9/10 |
| GIN + rwse vs GIN + random | +0.22 | ±0.36 | ±0.87 | 7/10 |
| GIN + rwse vs graph_stats (CV-selected clf) | +1.18 | ±0.32 | ±0.78 | 10/10 |
| GIN + rwse vs fastmap_nn_b (CV-selected clf) | +1.84 | ±0.50 | ±1.21 | 10/10 |
| GIN + fastmap vs GIN + none | -1.79 | ±0.31 | ±0.75 | 0/10 |
| GIN + fastmap vs GIN + lappe | -1.79 | ±0.29 | ±0.71 | 0/10 |
| GIN + fastmap vs GIN + rwse | -2.32 | ±0.30 | ±0.72 | 0/10 |
| GIN + fastmap vs GIN + random | -2.10 | ±0.30 | ±0.72 | 0/10 |
| GIN + fastmap vs graph_stats (CV-selected clf) | -1.14 | ±0.32 | ±0.78 | 0/10 |
| GIN + fastmap vs fastmap_nn_b (CV-selected clf) | -0.48 | ±0.28 | ±0.67 | 1/10 |
| GIN + fastmap_aug vs GIN + none | +0.07 | ±0.15 | ±0.37 | 6/10 |
| GIN + fastmap_aug vs GIN + lappe | +0.08 | ±0.22 | ±0.52 | 5/10 |
| GIN + fastmap_aug vs GIN + rwse | -0.46 | ±0.29 | ±0.70 | 1/10 |
| GIN + fastmap_aug vs GIN + random | -0.23 | ±0.17 | ±0.41 | 1/10 |
| GIN + fastmap_aug vs graph_stats (CV-selected clf) | +0.72 | ±0.38 | ±0.91 | 10/10 |
| GIN + fastmap_aug vs fastmap_nn_b (CV-selected clf) | +1.38 | ±0.44 | ±1.08 | 10/10 |
| GIN + none+stats vs GIN + none | +0.06 | ±0.23 | ±0.55 | 5/10 |
| GIN + none+stats vs GIN + lappe | +0.07 | ±0.27 | ±0.65 | 5/10 |
| GIN + none+stats vs GIN + rwse | -0.47 | ±0.20 | ±0.50 | 1/10 |
| GIN + none+stats vs GIN + random | -0.25 | ±0.28 | ±0.68 | 2/10 |
| GIN + none+stats vs graph_stats (CV-selected clf) | +0.71 | ±0.31 | ±0.77 | 10/10 |
| GIN + none+stats vs fastmap_nn_b (CV-selected clf) | +1.37 | ±0.45 | ±1.10 | 10/10 |
| GIN + none [threshold head] vs GIN + lappe [threshold head] | -0.10 | ±0.13 | ±0.32 | 3/10 |
| GIN + none [threshold head] vs GIN + rwse [threshold head] | -0.55 | ±0.20 | ±0.48 | 0/10 |
| GIN + none [threshold head] vs graph_stats (CV-selected clf) | -0.15 | ±0.36 | ±0.88 | 4/10 |
| GIN + none [threshold head] vs fastmap_nn_b (CV-selected clf) | +0.51 | ±0.39 | ±0.95 | 8/10 |
| GIN + lappe [threshold head] vs GIN + none [threshold head] | +0.10 | ±0.13 | ±0.32 | 6/10 |
| GIN + lappe [threshold head] vs GIN + rwse [threshold head] | -0.45 | ±0.26 | ±0.63 | 1/10 |
| GIN + lappe [threshold head] vs graph_stats (CV-selected clf) | -0.05 | ±0.33 | ±0.82 | 4/10 |
| GIN + lappe [threshold head] vs fastmap_nn_b (CV-selected clf) | +0.61 | ±0.31 | ±0.76 | 10/10 |
| GIN + rwse [threshold head] vs GIN + none [threshold head] | +0.55 | ±0.20 | ±0.48 | 10/10 |
| GIN + rwse [threshold head] vs GIN + lappe [threshold head] | +0.45 | ±0.26 | ±0.63 | 9/10 |
| GIN + rwse [threshold head] vs graph_stats (CV-selected clf) | +0.40 | ±0.36 | ±0.88 | 8/10 |
| GIN + rwse [threshold head] vs fastmap_nn_b (CV-selected clf) | +1.06 | ±0.39 | ±0.94 | 10/10 |
| GIN + fastmap [threshold head] vs GIN + none [threshold head] | -1.60 | ±0.32 | ±0.78 | 0/10 |
| GIN + fastmap [threshold head] vs GIN + lappe [threshold head] | -1.70 | ±0.30 | ±0.74 | 0/10 |
| GIN + fastmap [threshold head] vs GIN + rwse [threshold head] | -2.15 | ±0.25 | ±0.60 | 0/10 |
| GIN + fastmap [threshold head] vs graph_stats (CV-selected clf) | -1.75 | ±0.32 | ±0.78 | 0/10 |
| GIN + fastmap [threshold head] vs fastmap_nn_b (CV-selected clf) | -1.09 | ±0.43 | ±1.04 | 0/10 |
| GPS + none vs GPS + lappe | -0.24 | ±0.20 | ±0.48 | 2/10 |
| GPS + none vs GPS + rwse | -0.37 | ±0.33 | ±0.79 | 4/10 |
| GPS + none vs GPS + random | -0.12 | ±0.11 | ±0.26 | 3/10 |
| GPS + none vs graph_stats (CV-selected clf) | +0.52 | ±0.28 | ±0.67 | 9/10 |
| GPS + none vs fastmap_nn_b (CV-selected clf) | +1.18 | ±0.43 | ±1.05 | 9/10 |
| GPS + random vs GPS + none | +0.12 | ±0.11 | ±0.26 | 7/10 |
| GPS + random vs GPS + lappe | -0.12 | ±0.24 | ±0.57 | 3/10 |
| GPS + random vs GPS + rwse | -0.24 | ±0.33 | ±0.81 | 4/10 |
| GPS + random vs graph_stats (CV-selected clf) | +0.65 | ±0.36 | ±0.88 | 9/10 |
| GPS + random vs fastmap_nn_b (CV-selected clf) | +1.31 | ±0.49 | ±1.19 | 9/10 |
| GPS + lappe vs GPS + none | +0.24 | ±0.20 | ±0.48 | 8/10 |
| GPS + lappe vs GPS + rwse | -0.13 | ±0.41 | ±0.99 | 3/10 |
| GPS + lappe vs GPS + random | +0.12 | ±0.24 | ±0.57 | 7/10 |
| GPS + lappe vs graph_stats (CV-selected clf) | +0.76 | ±0.36 | ±0.87 | 10/10 |
| GPS + lappe vs fastmap_nn_b (CV-selected clf) | +1.42 | ±0.35 | ±0.84 | 10/10 |
| GPS + rwse vs GPS + none | +0.37 | ±0.33 | ±0.79 | 6/10 |
| GPS + rwse vs GPS + lappe | +0.13 | ±0.41 | ±0.99 | 7/10 |
| GPS + rwse vs GPS + random | +0.24 | ±0.33 | ±0.81 | 6/10 |
| GPS + rwse vs graph_stats (CV-selected clf) | +0.89 | ±0.34 | ±0.83 | 10/10 |
| GPS + rwse vs fastmap_nn_b (CV-selected clf) | +1.55 | ±0.56 | ±1.36 | 9/10 |
| GPS + fastmap vs GPS + none | -2.21 | ±0.34 | ±0.82 | 0/10 |
| GPS + fastmap vs GPS + lappe | -2.45 | ±0.36 | ±0.88 | 0/10 |
| GPS + fastmap vs GPS + rwse | -2.58 | ±0.45 | ±1.10 | 0/10 |
| GPS + fastmap vs GPS + random | -2.33 | ±0.38 | ±0.94 | 0/10 |
| GPS + fastmap vs graph_stats (CV-selected clf) | -1.69 | ±0.38 | ±0.93 | 0/10 |
| GPS + fastmap vs fastmap_nn_b (CV-selected clf) | -1.03 | ±0.32 | ±0.77 | 0/10 |
| GPS + fastmap_aug vs GPS + none | +0.05 | ±0.19 | ±0.47 | 7/10 |
| GPS + fastmap_aug vs GPS + lappe | -0.18 | ±0.19 | ±0.46 | 3/10 |
| GPS + fastmap_aug vs GPS + rwse | -0.31 | ±0.29 | ±0.71 | 2/10 |
| GPS + fastmap_aug vs GPS + random | -0.07 | ±0.22 | ±0.53 | 4/10 |
| GPS + fastmap_aug vs graph_stats (CV-selected clf) | +0.58 | ±0.35 | ±0.84 | 9/10 |
| GPS + fastmap_aug vs fastmap_nn_b (CV-selected clf) | +1.24 | ±0.41 | ±0.99 | 10/10 |
| graph_stats+fastmap_nn_b (CV-selected clf) vs graph_stats (CV-selected clf) | +0.36 | ±0.23 | ±0.56 | 8/10 |
