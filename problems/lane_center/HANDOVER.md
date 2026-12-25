# HANDOVER - lane_center (rewritten, at most 3 KB; the master chat keeps it)

**State 2026-12-25, 16:00: nothing trains (the owner's video program has the GPU). `lane/memory-merge` is on main (efc246f9), anchors exact.** Champion
`champions/lane_center/E477.forkall/` (D231): VAL topo F1 0.784 / 0.781, junction F1 0.515 / 0.524, 11.5 ms replayed. **To follow it (D242): the memory
network with the end-piece cut (E499 + E490), 0.828 / 0.825, 0.660 / 0.650.**

**Who holds what.** One chat per path: its state is in its PLAN file and experiments, its questions are asked there. This file
and the owner's questions: the master chat ("Auto Research Spurmitte Masterchat").
| path | chat | where | now |
|---|---|---|---|
| bottom-up lanes | "Bottom up lane center graph generation" | `lane/open-ends` | rests; is on main |
| top-down tracer | "Bottom up top down lane center graph generation" | `lane/top-down`, `lane/tracer-iii` | E494: TIE; b80b9c74 goes in with the next merge |
| road level, map | "Bottom up lane center graph and road graph generation" | `lane/true-road-tokens` | E496: gate not met; rests |
| one network | the master chat | `lane/smooth-loss`, `lane/front-open` | below |
| nuScenes protocols | "Plan a nuScenes protocol comparison" | `lane/nuscenes-protocol` | waits for quiet 2 h |

**Next (D242, D243; the agents choose the order, D241).**
1. E503 on a quiet machine: the time difference goes to the owner BEFORE any switch; then the critic, `research adopt`.
2. E504 (`smooth-loss`): smooth lanes by the loss (`--dir-loss`); card accepted, its mutants run; starts after E503.
3. E505 (`front-open`): fuser and decoder are needed; most of the TRAIN / VAL gap is the lane network's. Asked of the owner: 216 unused scenes into TRAIN. Then the lane loss into both.

**Found.** E500: the gain is the past's. E502: TIE; headings turned late on seed 1: cause open.

**Open with the owner.**
- The 216 scenes (E505)? E493's next step? (No map work now, D243.)
- The tracer's graph as a run's prediction (protected `evaluation/adapter.py`).
- `problem.json` (protected): 13 test modules in no test list.
- Three TEST-touch records; six old questions; `.private_patterns`; `temp/from_old_checkout/`.

**Know.**
- VAL: 22 scenes; 669 of 873 frames within 10 m of a TRAIN frame. A junction F1 difference below 0.03 is scene noise.
- One training on the GPU at a time; 15.5 GB RAM. Beside it, without asking: one light job of all chats
  (3 GB RAM, 0 loader workers, 4 GB GPU, 15 min; start at 7 GB MemAvailable, stop below 4); heavier ones ask the master chat.
  No commit, no file-heavy job deep in a run (ENOMEM; `resume --failed`). Keep WSL attached, the PC awake. Times compare only between quiet runs. TEST is not touched.
- A run starts from its branch after the fast tests, its changed tests and the anchor. The mutants of `test_jlive_train`
  (1.5 - 2 h, by hand), `--all` and the merge follow its verdict, when quiet.
- Scratch: `research rm` only (D233); `git worktree` only with WSL git. `main` pushed up to 2026-12-19, the tags since not.
