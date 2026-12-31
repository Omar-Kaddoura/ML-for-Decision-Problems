# Part E: paired comparisons

First method minus second, same test pairs (points). * = 95% interval excludes 0.

**Set swap**

| comparison | IS | DS | Clique | mean |
|---|---|---|---|---|
| pair_fastmap minus pair_shuffled | +2.9 ± 2.2 * | +6.5 ± 3.4 * | +3.3 ± 4.6 | +4.2 ± 3.0 * |
| pair_fastmap minus pair_node2vec | +5.6 ± 3.0 * | +4.5 ± 4.9 | -1.1 ± 7.2 | +3.0 ± 3.8 |
| pair_fastmap minus pair_deepwalk | +7.2 ± 2.2 * | +5.4 ± 6.3 | +7.2 ± 4.3 * | +6.6 ± 3.2 * |
| pair_fastmap minus gin | -25.9 ± 3.3 * | -21.8 ± 6.0 * | +3.5 ± 3.2 * | -14.7 ± 2.2 * |
| pair_fastmap minus gin_rwse | -34.7 ± 3.1 * | -24.5 ± 6.3 * | -18.3 ± 4.7 * | -25.8 ± 3.1 * |
| pair_fastmap minus nng | +6.6 ± 3.1 * | +5.8 ± 6.1 | +7.8 ± 2.1 * | +6.7 ± 2.9 * |
| gps_rwse minus gin_rwse | +2.0 ± 1.4 * | -0.5 ± 3.0 | +6.7 ± 2.5 * | +2.7 ± 1.6 * |

**Set regular**

| comparison | IS | DS | Clique | mean |
|---|---|---|---|---|
| pair_fastmap minus pair_shuffled | +1.8 ± 3.2 | -0.3 ± 3.8 | +3.7 ± 5.8 | +1.7 ± 2.7 |
| pair_fastmap minus pair_node2vec | +14.2 ± 1.6 * | +6.9 ± 2.8 * | -26.6 ± 5.6 * | -1.9 ± 2.6 |
| pair_fastmap minus pair_deepwalk | +13.8 ± 4.5 * | +8.8 ± 4.0 * | -15.0 ± 5.7 * | +2.5 ± 3.8 |
| pair_fastmap minus gin | +23.0 ± 2.4 * | +11.2 ± 2.5 * | +6.8 ± 4.0 * | +13.7 ± 2.0 * |
| pair_fastmap minus gin_rwse | -12.2 ± 1.1 * | -11.8 ± 3.3 * | -27.5 ± 3.8 * | -17.2 ± 1.8 * |
| pair_fastmap minus nng | +20.0 ± 3.9 * | +7.5 ± 6.1 * | +10.3 ± 10.4 | +12.6 ± 4.3 * |
| gps_rwse minus gin_rwse | -0.4 ± 2.4 | +1.4 ± 3.0 | +5.3 ± 4.0 * | +2.1 ± 1.8 * |
