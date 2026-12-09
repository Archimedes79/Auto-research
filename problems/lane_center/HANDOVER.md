# HANDOVER - lane_center (rewritten, not appended)

**State 2026-12-09, night.** The champion is `champions/lane_center/E477.forkall/` (D231): VAL topo F1 0.7841 / 0.7807 (seed 0 / 1),
junction F1 0.515 / 0.524, 2.323 M parameters. `training/configs/base.json` holds its settings.

**Base v2** (D228: a take-over, not a champion) = the champion's recipe plus `stage2.node_d` 128, `head_d` 128, `head_ffn` 256,
`ctx_append` "4,8" (E479 `a`): topo F1 0.8017 / 0.8017, junction F1 0.549 / 0.554, 2.950 M. Not in `base.json`: a card sets it. No quiet
timing yet. Today's pyramid stays (D229).

**The lane labels stay the stored ones.** Outline form (E483): junction F1 -0.188, own lane worse. E484: its extra false forks inside
intersections come from the stop / exit nodes there; without them they are at the base's level (0.29 a frame against 0.26), topo F1 ties
(-0.008), junction F1 -0.011 breaks its guard, and fewer own-lane forks have every branch (0.81 against 0.91).

**Next.**
1. E481 (the fixed step in `forward`): **running** since 2026-12-09 about 01:45 (`E481.geo_s0`, one seed; about 6 h at E484's 1 s a step).
   Then `research judge lane_center E481 --write` and the card's reading. A read of D: may kill it (ENOMEM): `research resume`.
2. The lane tracer (Catmull-Rom; branch `lane/tracer`, not merged; `PLAN_lane_tracer.md` there): one seed, under the problem's scorer on
   VAL topo F1 0.824 against E477.forkall seed 0's 0.784 (+0.040, +0.028 .. +0.052), but junction F1 0.41 against 0.51 (too many junctions)
   and 556 ms a frame against 44. Its joining is hand-written rules (an end-to-end gap). Open: junction precision, its time, a second
   seed, and its loss in the one training run.
3. The largest measured room is the sideways position of the nodes: +0.044 / +0.048 topo F1 as an oracle (12-07; scripts lost). Stay
   bottom-up: road-graph joining tied (E473), OpenStreetMap as a link filter gains nothing.

**Open with the owner.** Whether base v2 becomes champion; `.private_patterns` to be written again (lost, so `push-check` does not look for
private text); `problem.json` "tests" additions (`lane_center.tools.tests.test_take_over`, `...test_own_lane`; the road-node test when the
code of tag `archive/lane/road-joint` is back).

**GitHub.** Pushed on 2026-12-08 at the owner's "Push now" (chat III): `main`, `lane/e484`, `lane/tracer`, the new `archive/lane/*` and
`autogt/*` tags and `lane_center/E484`.

**Repository.** Deleted and restored on 2026-12-08. Not restored: E483's `verdict.json` and ledger rows, the tags `lane_center/E479`,
`E482`, `E483` (`research judge` refuses those), `temp/` work, `.private_patterns`. Notes:
`D:\Auto-research\archive\repo_loss_2026-12-08\notes\`. Keep `runs/lane_center/_code/` from any clean-up. Records of every finished
experiment are on `main`; open branch `lane/tracer`; retired ones are tags `archive/lane/<name>` (`autoresearch/REFERENCE.md`, "Git refs").
A bundle of all refs is in `D:\Auto-research\archive\git_backup_2026-12-08\`.

**Know.**
- VAL has 22 scenes: a scene bootstrap below about 30 is narrow.
- The evaluator files (`adapter.py` `EVALUATOR_FILES`) are hashed into every result: even a comment change makes old runs incomparable.
- TEST is not touched. One training on the GPU at a time; much reading from D: beside it can kill it (`OSError: [Errno 12]`).
- `git worktree` add / remove / prune only with WSL git.
- Never remove a stray folder named `C:` with a Git Bash command or a glob: `C:/` is the whole drive.
