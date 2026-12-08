# HANDOVER - lane_center (rewritten, not appended)

**State 2026-12-08.** The champion is `champions/lane_center/E477.forkall/` (D231): VAL topo F1 0.7841 / 0.7807 (seed 0 / 1), junction F1
0.515 / 0.524, 2.323 M parameters. `training/configs/base.json` holds its settings.

**Base v2** (D228: a take-over, not a champion) = the champion's recipe plus `stage2.node_d` 128, `head_d` 128, `head_ffn` 256,
`ctx_append` "4,8" (E479 `a`): topo F1 0.8017 / 0.8017, junction F1 0.549 / 0.554, 2.950 M. Not in `base.json`: a card sets it. Its cost
is not settled (no quiet side-by-side timing). Today's pyramid stays (D229). The outline form of the lane labels does **not** enter the
base (E483: topo F1 ties, junction F1 0.370 / 0.357, own-lane forks worse).

**The repository was deleted on 2026-12-08 about 04:13 and restored the same day** (a command of another project's agent: in Git Bash a
glob beside a stray folder `C:` became `C:/`, the root of the drive). Restored from GitHub (main of 12-07), a bundle of 12-07 08:55 (the
other branches and tags) and a run's code snapshot (D232, the E479 / E482 results, the E483 card).
- **Not restored:** `verdict.json` and ledger rows of E483 (its run records are committed again, from the run root on D:); the snapshot tags
  `lane_center/E479`, `E482`, `E483` (`research judge` refuses those experiments; E484 was started again under a new tag); `temp/` work after
  12-07 08:55 and the source of that day's report; `.private_patterns`.
- Every chat's notes: `D:\Auto-research\archive\repo_loss_2026-12-08\notes\`. Keep `runs/lane_center/_code/` from any clean-up.

**Next.**
1. E484 (outline labels without stop / exit nodes inside intersections; is that where the extra forks come from?): the first start was cut
   off by the loss; started again on 2026-12-08 and training. Code and card are on branch `lane/e484`, not on main.
2. The lane tracer probe (a Catmull-Rom tracer; branch `lane/tracer`, being rebuilt, never trained).
3. E481 (the fixed step in `forward`; card on main): not started, one seed, about 3.7 GPU h.
4. The largest measured room is the sideways position of the nodes: +0.044 / +0.048 topo F1 as an oracle (headroom study of 12-07; its
   scripts are lost). Stay bottom-up: road-graph joining tied (E473), and OpenStreetMap as a link filter gains nothing.

**Open with the owner.** Whether base v2 becomes champion; a push (`main`, the open lane branches and the newest tags are ahead of
GitHub; `.private_patterns` is lost, so `push-check` does not look for private text); `problem.json` "tests" additions
(`lane_center.tools.tests.test_take_over`, `lane_center.tools.tests.test_own_lane`; `lane_center.net.tests.test_road_nodes` when the
road-node code of tag `archive/lane/road-joint` comes back).

**Git.** Every finished experiment's records are on `main` (E461 - E476 came over from side branches on 2026-12-08). Open branches:
`lane/e484`, `lane/tracer`. Retired ones are tags `archive/lane/<name>` (`autoresearch/REFERENCE.md`, "Git refs"). A bundle of all refs
is in `D:\Auto-research\archive\git_backup_2026-12-08\`: `git clone <bundle> <folder>` restores code and records from it.

**Know.**
- VAL has 22 scenes: the judge warns that a scene bootstrap below about 30 scenes is narrow.
- The evaluator files (`adapter.py` `EVALUATOR_FILES`) are hashed into every result: a change, even of a comment, makes old runs
  incomparable.
- TEST is not touched.
- One training on the GPU at a time. `git worktree` add / remove / prune only with WSL git.
- Never remove a stray folder named `C:` with a Git Bash command or a glob: `C:/` is the whole drive.
