# HANDOVER - lane_center (rewritten, at most 3 KB; the master chat keeps it)

**State 2026-12-26, 13:00: champion `champions/lane_center/E503.memory/` (D242)**: the memory network with the end-piece cut. VAL topo F1 0.828 / 0.825, junction F1
0.657 / 0.651, 14.9 ms replayed. **E506.more_s0 trains** (since 12:52, about 3 h; its card's rules say what follows).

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
1. E506: 183 of the 216 unused scenes in TRAIN against E499.carried; read by `probe/roads.py`; seed 1 by its rule.
2. E505, half pictures: the camera encoder taught by its own maps (`probe/half_pictures.py`, 17,000 steps, 4 h, 9 GB), then `front_speed.py --student`. Next on the GPU.
   Front network 375 -> 189 ms by half precision + compile (lanes unchanged), not built in yet.
3. E504 closed: the direction loss as a length stays out (sway -0.09 deg, junction F1 on its bar). The map snap costs topo F1; loss + no snap is a new card if E506 helps. E507 closed unread.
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
