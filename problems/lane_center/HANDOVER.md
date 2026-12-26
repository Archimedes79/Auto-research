# HANDOVER - lane_center (rewritten, at most 3 KB; the master chat keeps it)

**State 2026-12-26, 23:55: champion `champions/lane_center/E503.memory/` (D242)**: the memory network with the end-piece cut. VAL topo F1 0.828 / 0.825, junction F1
0.657 / 0.651, 14.9 ms replayed. **The GPU's night:** E505's second teaching (full splats), then E510, then E508 (6.5 h).

**Who holds what.** One chat per path: its state is in its PLAN file and experiments, its questions are asked there. This file
and the owner's questions: the master chat ("Auto Research Spurmitte Masterchat").
| path | chat | where | now |
|---|---|---|---|
| bottom-up lanes | "Bottom up lane center graph generation" | on main | rests |
| top-down tracer | "Bottom up top down lane center graph generation" | `lane/top-down`, `lane/tracer-iii` | E494: TIE; b80b9c74 goes in with the next merge |
| road level, map | "Bottom up lane center graph and road graph generation" | `lane/true-road-tokens` | E496: gate not met; rests |
| one network | the master chat | `lane/smooth-loss`, `lane/more-scenes` | below |
| nuScenes protocols | "Plan a nuScenes protocol comparison" | `lane/nuscenes-protocol` | waits for quiet 2 h |

**Next (D241 - D244). The owner, 2026-12-25: "in doubt start a training".** All on `lane/more-scenes`.
1. E506 (183 more drives): TIE on both seeds; in rain far better (F1@0.5 +0.11), junctions on known roads worse. E508: 40,000 steps, by its rule; then the owner decides on the drives (rain).
2. E505, half pictures: the taught encoder (124 ms) costs 0.055 F1@0.5 once the memory comes from it too: E509 not started. Second teaching with `--splats 1`, rule at step 3,000.
   Front network 387 -> 201 ms by half precision + compile (lanes unchanged), not built in.
3. E510 (D245: a tie goes to the simpler system): the champion without the map snap; no training, quiet GPU.
4. The merge: `lane/more-scenes` + b80b9c74, after the mutants of `test_jlive_train` and `--all` (main's `test_lane_train` fails until then).

**Open with the owner.**
- E493's next step? The tracer's graph as a run's prediction (protected `evaluation/adapter.py`).
- `PROBLEM.md` still names one frame as the input (exact edit to come). `problem.json`: 13 test modules in no test list.
- Three TEST-touch records; six old questions; `.private_patterns`; `temp/from_old_checkout/`.

**Know.**
- VAL: 22 scenes; 669 of 873 frames within 10 m of a TRAIN frame. A junction F1 difference below 0.03 is scene noise.
- One training on the GPU at a time; 15.5 GB RAM. Beside it one light job of all chats (3 GB RAM, 15 min); heavier ones ask the master chat.
  No file-heavy job deep in a run (ENOMEM; `resume --failed`). Keep WSL attached, the PC awake. Times compare only between quiet runs. TEST is not touched.
- A run starts from its branch after the fast tests, its changed tests and the anchor. The mutants of `test_jlive_train`
  (2 h, by hand), `--all` and the merge follow its verdict, when quiet.
- Scratch: `research rm` only (D233); `git worktree` only with WSL git. `main` pushed up to 2026-12-19.
