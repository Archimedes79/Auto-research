# HANDOVER - lane_center (at most 3 KB; the master chat keeps it)

**State 2026-12-30, 02:59: champion `champions/lane_center/E503.memory/` (D242)**; VAL topo F1 0.828 / 0.825, junction F1
0.657 / 0.651, 14.9 ms replayed. D248: all paths go on; in doubt a bottom-up simplification (structure, losses) first.

**Who holds what.** One chat per path: its state is in its PLAN file and experiments. This file, the GPU and the owner's questions: the master chat.
| path | chat | where | now |
|---|---|---|---|
| bottom-up lanes | "Bottom up lane center graph generation" | `lane/pixel-lines` | E523 reads NO, not calm: repeat E524 queued |
| top-down tracer | "Bottom up top down lane center graph generation" | `lane/chunk-lines` | E518: four points a look; seed 0 queued |
| road level | "Bottom up lane center graph and road graph generation" | `lane/road-pointers` | E519 no; E522, the road head on the champion's pyramid, queued |
| one network | the master chat | `lane/more-scenes` | below |
| nuScenes protocols | "Plan a nuScenes protocol comparison" | on main | VAL scored; stage B: owner |

**The GPU queue** (`_scratch/queue/list14.txt`): E526.maps_s1 runs, then E518, E522, E516, E520, E517, E524. No shutdown (owner).
`more-scenes`, `queue-*`, `chunk-lines`, `road-pointers`: no edit of code, no rebase meanwhile.
E515 (no tracer loss): TIE, junction F1 -0.0156, seed 1 not calm: E526 repeats it, the pair decides (`pooled.py`). E521 (three parts out): TIE, junction F1 -0.0106 (guard 0.0100), smoother: UNDECIDED, its singles run; E525 closed.
Read: E510 TIE without the map snap; E513 MISSED; E512 NO. A second seed must stand in the card's `seeds`.
Evaluator hash: main b8ba58557f38, the runs since E510 4b40ee062fee; `lane/tokcache-place` (343bb74b) mends it: cherry-pick it, merge after `--all`.
What holds is trained together, two seeds; then ONE question to the owner (champion, recipe).
Later: E505 half pictures (paused at 11,000 of 17,000), E508 (40,000 steps). A larger teacher only with the owner's yes to the download.

**Open with the owner.**
- Is E521 good enough for the simpler recipe (a yes spares the singles)?
- May the unused old code go (stages 0 / 1, map assignment, 4 m context)?
- `PROBLEM.md` still names one frame as the input (exact edit to come). `problem.json`: 13 test modules in no list.
- Commits since ee8ef55b are not pushed. Three TEST-touch records; six old questions; `.private_patterns`; `temp/from_old_checkout/`.

**Know.**
- VAL: 22 scenes; 669 of 873 frames within 10 m of a TRAIN frame. One run's junction F1 has a noise of about 0.01.
- One training at a time; 15.5 GB RAM. Beside it ONE CPU job of all chats: `flock /tmp/lane_light.lock nice -n 10 ...`, 3 GB, 15 min.
  Keep WSL attached, the PC awake (sleeps after 15 min). ms compare only quiet and like for like (replayed or eager). TEST is not touched.
- Mutants of `test_jlive_train` (2 h, at most 6 at once) and `--all` when quiet, before a merge.
- Scratch: `research rm` only (D233); what a card names goes to `_kept/E<n>/` (D247); `git worktree` only with WSL git.
