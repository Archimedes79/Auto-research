# HANDOVER - lane_center (rewritten, at most 3 KB; the master chat keeps it)

**State 2026-12-29, 07:15: champion `champions/lane_center/E503.memory/` (D242)**: the memory network with the end-piece cut. VAL topo F1 0.828 / 0.825, junction F1
0.657 / 0.651, 14.9 ms replayed. D248: all paths go on; in doubt a bottom-up simplification (structure, losses) first.

**Who holds what.** One chat per path: its state is in its PLAN file and experiments. This file, the GPU and the owner's questions: the master chat.
| path | chat | where | now |
|---|---|---|---|
| bottom-up lanes | "Bottom up lane center graph generation" | `lane/pixel-lines` | E523: the training targets follow the tokens |
| top-down tracer | "Bottom up top down lane center graph generation" | `lane/chunk-lines` | E518: four points a look; seed 0 by hand after the bottom-up runs |
| road level | "Bottom up lane center graph and road graph generation" | `lane/road-pointers` | E519 no: the lanes do not replace the road head; next: that head on the champion's pyramid |
| one network | the master chat | `lane/more-scenes` | below |
| nuScenes protocols | "Plan a nuScenes protocol comparison" | on main | VAL scored; stage B: owner |

**The GPU queue** (`_scratch/queue/list.txt`, only the master chat writes it): E523.follow_s0 (runs), E515.maps_s1 (no tracer loss; seed 0 passed), E521.three_s0 (E516, E520,
E517 in one; the singles after a miss). **Then the PC is shut down (owner)**: start nothing. After it, by hand: E518, E522 (road head on the champion). `more-scenes`, `queue-*`: no edit, no rebase meanwhile.
Read: E510 TIE without the map snap; E513 MISSED (no pixel, no tracer loss); E512 NO (the doubles are good points between two GT points).
Evaluator hash: main b8ba58557f38, the runs since E510 4b40ee062fee; `lane/tokcache-place` (343bb74b) mends it: cherry-pick it, merge after `--all`.
If several ties hold: one combined run, two seeds, then ONE question to the owner (champion, recipe).
Later: E505 half pictures (paused at 11,000 of 17,000), E508 (40,000 steps). A larger teacher only with the owner's yes to the download.

**Open with the owner.**
- May the unused old code go (stages 0 / 1, map assignment, 4 m context)?
- `PROBLEM.md` still names one frame as the input (exact edit to come). `problem.json`: 13 test modules in no list.
- Commits since ee8ef55b are not pushed. Three TEST-touch records; six old questions; `.private_patterns`; `temp/from_old_checkout/`.

**Know.**
- VAL: 22 scenes; 669 of 873 frames within 10 m of a TRAIN frame. One run's junction F1 has a noise of about 0.01.
- One training at a time; 15.5 GB RAM. Beside it ONE CPU job of all chats: `flock /tmp/lane_light.lock nice -n 10 ...`, 3 GB, 15 min.
  Keep WSL attached, the PC awake. ms compare only quiet and like for like (replayed or eager). TEST is not touched.
- Mutants of `test_jlive_train` (2 h, at most 6 at once) and `--all` when quiet, before a merge.
- Scratch: `research rm` only (D233); what a card names goes to `_kept/E<n>/` (D247); `git worktree` only with WSL git.
