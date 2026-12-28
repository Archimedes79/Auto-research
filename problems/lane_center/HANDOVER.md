# HANDOVER - lane_center (rewritten, at most 3 KB; the master chat keeps it)

**State 2026-12-28, 22:40: champion `champions/lane_center/E503.memory/` (D242)**: the memory network with the end-piece cut. VAL topo F1 0.828 / 0.825, junction F1
0.657 / 0.651, 14.9 ms replayed. One queue runs overnight: E513.lean_s0, E514.bare_s0 / _s1, E512.owner_s0; WSL stays up.

**Who holds what.** One chat per path: its state is in its PLAN file and experiments, its questions are asked there. This file
and the owner's questions: the master chat ("Auto Research Spurmitte Masterchat").
| path | chat | where | now |
|---|---|---|---|
| bottom-up lanes | "Bottom up lane center graph generation" | on main | rests |
| top-down tracer | "Bottom up top down lane center graph generation" | `lane/top-down`, `lane/tracer-iii` | E494: TIE (records 32759df1); rests |
| road level, map | "Bottom up lane center graph and road graph generation" | `lane/true-road-tokens` | E496: gate not met; rests |
| one network | the master chat | `lane/more-scenes` | below |
| nuScenes protocols | "Plan a nuScenes protocol comparison" | on main (f6a45909) | VAL scored; stage B: owner |

**Next: the fast head made simple first (D246, D245).** The queues start from `lane/more-scenes`: no edit, no rebase there.
1. E511 (closed): only the map snap can go; the other four rules are needed. E510 judges it (quiet GPU, no training).
2. E513: no helper maps' loss, no tracer's loss (89 % of the loss). Then E512: what the four rules do, learned (one owner per lane point).
3. E505, half pictures: second teaching paused at step 11,000 of 17,000 (`_scratch/E505/half_splats/last.pt`). E508 (40,000 steps) last. A larger teacher only after this and with the owner's yes to the download.
4. On main (43c36a60): `--more train183`, `--one-owner`, both off. Only on `lane/more-scenes` (tag it first): half pictures (E509), `--dir-loss`.

**Open with the owner.**
- E493's next step? May the unused old code go (stages 0 / 1, map assignment, 4 m context)?
- `PROBLEM.md` still names one frame as the input (exact edit to come). `problem.json`: 13 test modules in no list.
- `main` pushed 2026-12-28 (f6a45909); probe logs now in `<runs>/lane_center/_kept/E<n>/` (D247); the owner undoes `gitio.py`.
- Three TEST-touch records; six old questions; `.private_patterns`; `temp/from_old_checkout/`.

**Know.**
- VAL: 22 scenes; 669 of 873 frames within 10 m of a TRAIN frame. A junction F1 difference below 0.03 is scene noise.
- One training on the GPU at a time; 15.5 GB RAM. Beside it one light job of all chats (3 GB RAM, 15 min); heavier ones ask the master chat.
  No file-heavy job deep in a run (ENOMEM; `resume --failed`). Keep WSL attached, the PC awake. Times compare only between quiet runs. TEST is not touched.
- A run starts from its branch after the fast tests, its changed tests and the anchor. The mutants of `test_jlive_train`
  (2 h, by hand, at most 6 at once: ENOMEM), `--all` and the merge follow its verdict, when quiet.
- Scratch: `research rm` only (D233); `git worktree` only with WSL git.
