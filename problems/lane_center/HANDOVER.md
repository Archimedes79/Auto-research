# HANDOVER - lane_center (rewritten, not appended; at most 3 KB; kept by the master chat)

**State 2026-12-20, 20:40.** Champion `champions/lane_center/E477.forkall/` (D231): VAL topo F1 0.784 / 0.781, junction F1
0.515 / 0.524, 21.2 ms. Base v2 (D228, `E479.a`): 0.802 / 0.802, 0.549 / 0.554, 13.3 ms replayed (E488). The tracer's graph
(a diagnostic): about 0.84 / 0.65, 41 ms replayed.

**Who holds what.** One chat per technical path; its state is its PLAN file and experiments, its technical questions are asked
there. This file and the owner's questions: the master chat ("Auto Research Spurmitte Masterchat").
| path | chat | where | now |
|---|---|---|---|
| bottom-up lanes | "Bottom up lane center graph generation"; "Experiment III" | `lane/pull-train`, `lane/open-ends` | `train_pull` (the pull to the lane centre in training; may become the base of all); E490: open-end cut +0.04 - 0.05 junction F1; E493 written |
| top-down tracer | "Bottom up top down lane center graph generation"; "Experiment I" | `lane/top-down`, `lane/tracer-iii` | E492 `land2_s0` to resume; E494's line read-out 0.837 / 0.609 on VAL (a diagnostic) |
| road level, map | "Bottom up lane center graph and road graph generation"; "Experiment II" | `PLAN_road_tokens.md` 14 - 23 | oracle +0.07 junction F1 from true road turns; R16 asked |
| nuScenes protocols | "Plan a nuScenes protocol comparison" | `lane/nuscenes-protocol` | scoring |

**GPU order (D235; the master chat gives the slots).** E492 `land2_s0` (resumed by Experiment I), E495 `train_pull`, the tests of
`lane/nuscenes-protocol` (2 h, nothing beside; two failed by RAM / time on 2026-12-20), E492's second seeds, E493, E496, E494.

**Open with the owner.**
- Champion: base v2 with E490's cut (0.802, junction F1 0.598 / 0.604); a record's time replayed (E488)?
- The tracer's graph as a run's prediction (protected `evaluation/adapter.py`; the tracer chat prepares it).
- `problem.json` (protected): 13 test modules in neither test list (Q-2026-12-02u names them).
- `DECISIONS.md`, Open: three TEST-touch records (a `TEST_LOG.md` row?); six overtaken questions to close.
- `.private_patterns`: the whole list? `temp/from_old_checkout/`: its place.

**Know.**
- VAL: 22 scenes; 669 of 873 frames lie within 10 m of a TRAIN frame.
- One training on the GPU at a time; 15.5 GB RAM (`land2_s0` died beside mutants on 2026-12-20). Beside a training, without asking:
  one light job at a time over all chats (at most 3 GB RAM, 0 loader workers, 4 GB GPU, 15 min; start at 7 GB MemAvailable, stop
  below 4). Anything heavier (tests, mutants, many processes) asks the master chat. Keep a WSL session attached. Times compare only between quiet runs. TEST is not touched. Evaluator files are hashed into every result.
- After a `.py` change the mutants of `test_jlive_train` take 1.5 - 2 h: run them by hand before `research tests --all`.
- Scratch: `research rm` only (D233); `git worktree` only with WSL git. `main` pushed up to 2026-12-19, the tags since not.
- The text before the rewrite of 2026-12-20: `git show ff8d0396:problems/lane_center/HANDOVER.md`.
