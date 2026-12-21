# HANDOVER - lane_center (rewritten, not appended; at most 3 KB; kept by the master chat)

**State 2026-12-21.** Champion `champions/lane_center/E477.forkall/` (D231): VAL topo F1 0.784 / 0.781, junction F1
0.515 / 0.524, 21.2 ms. Base v2 (D228, `E479.a`): 0.802 / 0.802, 0.549 / 0.554, 13.3 ms replayed (E488). The tracer's graph
(a diagnostic): about 0.84 / 0.65, 41 ms replayed.

**Who holds what.** One chat per path: its state is in its PLAN file and experiments, its questions are asked there. This file
and the owner's questions: the master chat ("Auto Research Spurmitte Masterchat").
| path | chat | where | now |
|---|---|---|---|
| bottom-up lanes | "Bottom up lane center graph generation" | `lane/pull-train`, `-pick`, `open-ends` | E495 closed by its seed-1 rule (0.782 vs 0.802, no verdict); E497 behind gate M0 (GPU at E493's slot); E493: task 6 open; E490: open-end cut |
| top-down tracer | "Bottom up top down lane center graph generation" | `lane/top-down`, `lane/tracer-iii` | E492 `tok2_s1` trains since 04:51, then `land2_s1` (about 07:50; land2_s0 passed its gate); E494 checked |
| road level, map | "Bottom up lane center graph and road graph generation" | `lane/true-road-tokens` | E496 ready |
| nuScenes protocols | "Plan a nuScenes protocol comparison" | `lane/nuscenes-protocol` | tests, then merge and push |

**GPU order (D235, D238: all trainings back to back; the chat whose run ends tells the next).** E492's second seeds
(now), E493 (if not ready: E496 first), E496, E494, E497 (M0 and the owner's go); then the quiet test block (`lane/nuscenes-protocol`, 2 h).

**Open with the owner.**
- Champion: base v2 with E490's cut (0.802, junction F1 0.598 / 0.604); a record's time replayed (E488)?
- The tracer's graph as a run's prediction (protected `evaluation/adapter.py`; the tracer chat prepares it).
- `problem.json` (protected): 13 test modules in neither test list (Q-2026-12-02u), `test_road_truth` at E496's merge.
- `DECISIONS.md`, Open: three TEST-touch records (a `TEST_LOG.md` row?); six overtaken questions to close.
- `.private_patterns`: the whole list? `temp/from_old_checkout/`: its place.

**Know.**
- VAL: 22 scenes; 669 of 873 frames lie within 10 m of a TRAIN frame. A junction F1 difference below about 0.03 is in the
  scene noise alone.
- One training on the GPU at a time; 15.5 GB RAM. Beside a training, without asking: one light job at a time over all chats
  (at most 3 GB RAM, 0 loader workers, 4 GB GPU, 15 min; start at 7 GB MemAvailable, stop below 4). Heavier jobs ask the master
  chat. Keep a WSL session attached. Times compare only between quiet runs. TEST is not touched.
- A run starts from its branch after the fast tests, its changed tests and the anchor. The mutants of `test_jlive_train`
  (1.5 - 2 h, by hand), `--all` and the merge follow its verdict, in a quiet window.
- Scratch: `research rm` only (D233); `git worktree` only with WSL git. `main` pushed up to 2026-12-19, the tags since not.
- The text before the rewrite of 2026-12-20: `git show ff8d0396:problems/lane_center/HANDOVER.md`.
