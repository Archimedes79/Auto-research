# HANDOVER - lane_center (rewritten, at most 3 KB; the master chat keeps it)

**State 2026-12-23, 16:25.** Champion `champions/lane_center/E477.forkall/` (D231): VAL topo F1 0.784 / 0.781, junction F1
0.515 / 0.524, 21.2 ms. Base v2 (D228, `E479.a`): 0.802 / 0.802, 0.549 / 0.554, 13.3 ms (E488). The tracer's graph
(a diagnostic, E492 `tok2`): 0.842 / 0.678 with its own forks (`LANE_OWN`). **New, two seeds each: the carried state (E499, HELPS)
0.828 / 0.825, 0.619 / 0.595; the two-sided wiring (E498, HELPS) 0.804 / 0.806, 0.597 / 0.589.**

**Who holds what.** One chat per path: its state is in its PLAN file and experiments, its questions are asked there. This file
and the owner's questions: the master chat ("Auto Research Spurmitte Masterchat").
| path | chat | where | now |
|---|---|---|---|
| bottom-up lanes | "Bottom up lane center graph generation" | `lane/open-ends` | E490: open-end cut, waits for its merge |
| top-down tracer | "Bottom up top down lane center graph generation" | `lane/top-down`, `lane/tracer-iii` | E494: TIE, stopped |
| road level, map | "Bottom up lane center graph and road graph generation" | `lane/true-road-tokens` | E496: gate not met; rests |
| one network | the master chat | `lane/one-network` (holds E498, E499) | E501 seed 0 trains (to 20:00) |
| nuScenes protocols | "Plan a nuScenes protocol comparison" | `lane/nuscenes-protocol` | waits for a quiet 2 h |

**GPU order (D241: the agents choose).** E501 seed 0 (state + wiring + own-fork lines in one training), E500 seed 0
(E499's control: the present frame in the state's place), E501 seed 1. Then a quiet window: `lane/open-ends` first.

**Found 2026-12-23.** E499 leans on its state (empty: 0.788); ordinary odometry errors cost nothing, a constant turn
error most of the gain. With E490's layer, no training: 0.828 / 0.660 (seed 0).

**Open with the owner.**
- The road path: close it, or OSM? E493's next step?
- Champion: base v2 with E490's cut (0.802, 0.598 / 0.604), or wait for E500 / E501 (advised)?
- The tracer's graph as a run's prediction (protected `evaluation/adapter.py`).
- `problem.json` (protected): 13 test modules in neither test list.
- Three TEST-touch records; six overtaken questions; `.private_patterns`; `temp/from_old_checkout/`.

**Know.**
- VAL: 22 scenes; 669 of 873 frames within 10 m of a TRAIN frame. A junction F1 difference below 0.03 is scene noise.
- One training on the GPU at a time; 15.5 GB RAM. Beside a training, without asking: one light job at a time over all chats
  (3 GB RAM, 0 loader workers, 4 GB GPU, 15 min; start at 7 GB MemAvailable, stop below 4); heavier ones ask the master chat.
  Keep a WSL session attached and the PC awake. Times compare only between quiet runs. TEST is not touched.
- A run starts from its branch after the fast tests, its changed tests and the anchor. The mutants of `test_jlive_train`
  (1.5 - 2 h, by hand), `--all` and the merge follow its verdict, in a quiet window.
- Scratch: `research rm` only (D233); `git worktree` only with WSL git. `main` pushed up to 2026-12-19, the tags since not.
