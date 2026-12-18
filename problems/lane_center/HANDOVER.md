# HANDOVER - lane_center (rewritten, not appended)

**State 2026-12-15, morning.** The champion is `champions/lane_center/E477.forkall/` (D231): VAL topo F1 0.7841 / 0.7807 (seed 0 / 1),
junction F1 0.515 / 0.524, 2.323 M parameters. `training/configs/base.json` holds its settings.

**Base v2** (D228: a take-over, not a champion) = the champion's recipe plus `stage2.node_d` 128, `head_d` 128, `head_ffn` 256,
`ctx_append` "4,8" (E479 `a`): topo F1 0.8017 / 0.8017, junction F1 0.549 / 0.554, 2.950 M. Not in `base.json`: a card sets it. No quiet
timing yet. Today's pyramid stays (D229).

**The lane labels stay the stored ones.** Outline form (E483): junction F1 -0.188, own lane worse. E484: its extra false forks inside
intersections come from the stop / exit nodes there; without them they are at the base's level (0.29 a frame against 0.26), topo F1 ties
(-0.008), junction F1 -0.011 breaks its guard, and fewer own-lane forks have every branch (0.81 against 0.91).

**Next.**
1. E481 (the fixed step inside the forward), two seeds, judged 2026-12-09: **TIE, not adopted**. Topo F1 +0.0143 (0.7824 to 0.7967,
   interval +0.0105 .. +0.0181; seed 0 +0.0138, seed 1 +0.0148), but the junction F1 guard broke: 0.5194 to 0.5091 (-0.0103 against a
   limit of 0.01; seed 0 alone was -0.002). By the card's wording that is refuted at the guard. Nothing enters the base. The loss is in
   junction precision (0.479 to 0.432; recall rose 0.567 to 0.620), not in real junctions removed. The owner said "Yes, code it" (2026-12-09)
   to the learned layer: coded on branch `lane/learned-nms` (default off, `token_nms_learn`, `net/model/qlearn.py`, not merged; card E485
   there). A critic and a CPU probe (`experiments/E485_learned_close_token_step/probe/` on the branch) say the head's loss gives it no
   detectable gradient (a random walk around the fixed step; a straight-through variant drifts to suppress GT tokens), so **E485 is not
   started**; the owner decides: drop it (the code is archived with a tag), or code a layer with a supervised signal (a keep term for
   GT-assigned tokens, or a duplicate-merge target from the GT assignment) for D228 1a / 1b.
2. The lane tracer (Catmull-Rom; merged into `main` on 2026-12-09, tip d182c425e, off by default: `road.graph` "lane";
   `PLAN_lane_tracer.md`): one seed, under the problem's scorer on VAL topo F1 0.8237 against E477.forkall seed 0's 0.7841, but junction
   F1 0.409 against 0.515 (too many junctions); the read-out takes 83.5 ms with the lanes against 27 ms for the lanes alone (quiet GPU,
   VAL, batch 1, medians). Its joining is hand-written rules (an end-to-end gap). Second seed: the same (topo F1 0.8215, junction F1 0.408).
   **E486** (2026-12-15, merged into `main` on 2026-12-18, option `stage2.tracer_weight`, off by default): the tracer's head learns in the
   champion's one run, its loss reaching the pyramid. **TIE, kept**: topo F1 +0.0058 [+0.0014, +0.0096], junction F1 0.519 to 0.541, no
   guard broken. The tracer's own graph: topo F1 0.8383 / 0.8321 and junction F1 0.435 / 0.425 (seed 0 / 1), against the frozen probe only
   +0.014 / +0.017 on junctions (under the bar 0.02), and still 0.08 / 0.10 behind the champion's junction F1: the gap is mostly not the
   pyramid's. Open: the clean test (road_train on the frozen tracer-arm networks), and the junctions of the read-out; the owner decides
   whether either is worth it, or whether the tracer line rests.
3. The largest measured room is the sideways position of the nodes: +0.044 / +0.048 topo F1 as an oracle (12-07; scripts lost). The
   road level's graph joining tied (E473) and OpenStreetMap as a link filter gains nothing; the tracer is a top-down read-out of bottom-up maps.

**Open with the owner.** What follows E486 (above); whether base v2 becomes champion; E481 (TIE, junction guard broken by 0.0003): leave the fixed step, or code the learned layer (D228 1a / 1b); `.private_patterns` to be written again (lost, so `push-check` does not look for
private text); `problem.json` "tests" additions (`lane_center.tools.tests.test_take_over`, `...test_own_lane`; the road-node test when the
code of tag `archive/lane/road-joint` is back).

**GitHub.** Pushed on 2026-12-08 ("Push now", chat III) and 2026-12-09 ("push new versions to main", the lead): `main`, the tags
(`archive/lane/*`, `autogt/*`, `lane_center/E484`, `E481`) and `lane/tracer` to its 12-08 tip. Not pushed: the tracer's 12-09 commits (now
on `main`), E481's two-seed verdict, records and conclusion (commits since `e2d904789`), E486's code, card, verdict and conclusion,
and the reproduction kit (`problems/lane_center/reproduce/`). Rebuilding a PC: `autoresearch/env/REBUILD.md`.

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
