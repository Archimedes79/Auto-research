# lane_center champions

Written by the research system (`research adopt` and `register`) from `champions.json`, the `network.json` files and the runs'
records. Not edited by hand.
The code of a network is `../../problems/lane_center/` as its snapshot tag holds it; its weights are in the runs root of the machine file.
Its settings are in `<network>/network.json`; `research tests` compares the base config with the champion's. Weights "imported":
its runs took them from stored runs through the named settings, so no run here shows that the base config trains them.

| role | network | experiment | snapshot tag | decision | how | date | weights |
|---|---|---|---|---|---|---|---|
| champion | `E503.memory` | [E503](../../problems/lane_center/experiments/E503_delivered_memory/experiment.md) | `lane_center/E503` | review (ar-critic) | verdict KEEP, review accept | 2026-12-25 20:25 | imported (`import_weights`) |
| comparison | `E477.forkall` | [E477](../../problems/lane_center/experiments/E477_fork_all/experiment.md) | `lane_center/E477` | D231 | by hand: TIE on topo F1 (+0.0056, -0.0011 .. +0.0121), no guard broken, junction F1 +0.06, the mechanism (turn ways connected) shown on both seeds, no flag; the own lane does not gain; the owner's yes (D231), the every-branch loss is the standard (D223) | 2026-12-07 08:45 | its runs trained them |
| comparison | `E472.skipgap` | [E472](../../problems/lane_center/experiments/E472_champion_soft_layers/experiment.md) | `lane_center/E472` | D222 | verdict KEEP, review doubt | 2026-12-06 01:37 | imported (`import_weights`) |
| comparison | `E467.rand` | [E467](../../problems/lane_center/experiments/E467_one_run_from_random/experiment.md) | `lane_center/E467` | D219 | verdict KEEP, review doubt | 2026-12-04 22:25 | its runs trained them |
| comparison | `E441.curves` | [E441](../../problems/lane_center/experiments/E441_link_curves_on_lane/experiment.md) | `lane_center/E441` | D182 | by hand: the owner adopts despite the broken junction F1 guard (-0.0102, band 0.01); the champion review says doubt | 2026-11-30 02:01 | imported (`stage2.head_run`) |
| comparison | `E435.champ` | [E435](../../problems/lane_center/experiments/E435_adopted_champion/experiment.md) | `lane_center/E435` | D167 | registered as champion | 2026-11-29 00:20 | imported (`import_weights`) |
| comparison | `E396.champ` | [E396](../../problems/lane_center/experiments/E396_champion_measured/experiment.md) | `lane_center/E396` | D120 | registered as champion | 2026-11-27 00:56 | imported (`import_weights`) |
| comparison | `E324.s` | E324 | `v1` | D183 | listed by hand (D183): the champion before the token champion; numbers of its own earlier evaluator, not comparable; never run by the research system, code in the tag v1 | 2026-11-30 09:14 | imported (`b_net`, `maps`) |

## Numbers

Numbers of different evaluators or splits are not comparable; times only between quiet runs.

| network | seed | split | frames | evaluator | graph.topo_F1 | graph.junction_F1 | graph.F1@1.0 | graph.lanes_found | graph.dup_frac | graph.vert100_dp | cost.ms_median | cost.ms_p90 | cost.peak_MB | cost.params_M | cost.quiet |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `E503.memory` | 0 | val | 873 | 28e6878b464e | 0.8281 | 0.6569 | 0.9096 | 0.809 | 0.008753 | 11.62 | 14.94 | 15.22 | 81.04 | 2.968 | 1 |
| `E503.memory` | 1 | val | 873 | 28e6878b464e | 0.8254 | 0.6514 | 0.9111 | 0.8054 | 0.006524 | 11.42 | 14.95 | 15.2 | 81.04 | 2.968 | 1 |
| `E477.forkall` | 0 | val | 873 | 28e6878b464e | 0.7841 | 0.5149 | 0.879 | 0.7564 | 0.01198 | 13.68 | 26.62 | 36.82 | 94.42 | 2.323 | 0 |
| `E477.forkall` | 1 | val | 873 | 28e6878b464e | 0.7807 | 0.524 | 0.8783 | 0.757 | 0.01131 | 13.32 | 22.07 | 29.25 | 94.42 | 2.323 | 1 |
| `E472.skipgap` | 0 | val | 873 | 28e6878b464e | 0.7774 | 0.4602 | 0.8759 | 0.7475 | 0.01103 | 13.09 | 41.52 | 56.27 | 94.42 | 2.323 | 0 |
| `E472.skipgap` | 1 | val | 873 | 28e6878b464e | 0.7762 | 0.4525 | 0.8757 | 0.7489 | 0.01114 | 13.23 | 45.28 | 60.22 | 94.42 | 2.323 | 0 |
| `E467.rand` | 0 | val | 873 | 518b1fbe4116 | 0.7597 | 0.3967 | 0.8751 | 0.7422 | 0.02155 | 14.93 | 20.99 | 32.99 | 94.52 | 2.323 | 1 |
| `E467.rand` | 1 | val | 873 | 518b1fbe4116 | 0.7526 | 0.3861 | 0.8748 | 0.7435 | 0.01882 | 15.41 | 20.25 | 38.35 | 94.52 | 2.323 | 1 |
| `E441.curves` | 0 | val | 873 | bf49712e5977 | 0.7022 | 0.3164 | 0.8523 | 0.7097 | 0.0618 | 17.14 | 50.17 | 67.22 | 95.33 | 2.323 | 0 |
| `E441.curves` | 1 | val | 873 | bf49712e5977 | 0.7072 | 0.3085 | 0.8587 | 0.7234 | 0.06772 | 17.76 | 30.98 | 49.27 | 95.33 | 2.323 | 0 |
| `E435.champ` | 0 | val | 873 | bf49712e5977 | 0.7007 | 0.3289 | 0.8518 | 0.7104 | 0.06129 | 17.14 | 21.37 | 46.58 | 95.33 | 2.323 | 1 |
| `E435.champ` | 1 | val | 873 | bf49712e5977 | 0.7038 | 0.3165 | 0.8555 | 0.7173 | 0.06273 | 17.75 | 21.03 | 38.74 | 95.33 | 2.323 | 1 |
| `E396.champ` | 0 | val | 873 | b6fc206766be | 0.6682 | 0.2538 | 0.8459 | 0.7232 | 0.06281 | 23.81 | - | - | - | - | - |
| `E396.champ` | 1 | val | 873 | b6fc206766be | 0.6813 | 0.2481 | 0.8476 | 0.7214 | 0.06458 | 24.12 | - | - | - | - | - |
| `E324.s` | 0 | val | 873 | - | 0.6912 | 0.3038 | 0.8777 | 0.7653 | 0.1897 | 19.21 | - | - | - | - | - |
| `E324.s` | 1 | val | 873 | - | 0.6948 | 0.305 | 0.8786 | 0.7648 | 0.1592 | 19.84 | - | - | - | - | - |
