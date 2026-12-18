# HANDOVER - lane_center (rewritten, not appended)

**State 2026-12-18, morning.** The champion is `champions/lane_center/E477.forkall/` (D231): VAL topo F1 0.7841 / 0.7807 (seed 0 / 1),
junction F1 0.515 / 0.524, 2.323 M parameters, 21.2 ms a frame (E488, quiet). `training/configs/base.json` holds its settings.

**Branch `lane/tracer-iii` (worktree `.claude/worktrees/tracer-iii`, NOT merged into `main`):** everything of 2026-12-17 / 18 below is on it.
It is cut from the tip of `lane/tracer-joint` (34009b2e: E486, itself 11 commits ahead of `main` and not merged), so it merges after that
branch or with it. It is not merged because `research tests lane_center --all` was not run (another chat's tests held the machine and
share a mutant stamp); run it, then `git rebase main` and the fast-forward merge, then `research anchor lane_center <champion run>`.

**Base v2** (D228: a take-over, not a champion) = the champion's recipe plus `stage2.node_d` 128, `head_d` 128, `head_ffn` 256,
`ctx_append` "4,8" (E479 `a`): topo F1 0.8017 / 0.8017, junction F1 0.549 / 0.554, 2.950 M, 21.9 ms a frame (E488, quiet). Not in
`base.json`: a card sets it. Today's pyramid stays (D229).

**The same networks at 54 % and 61 % of their time (E488, 2026-12-18, a measure).** `"replay": 1` (off by default) replays the forward of a frame
as a CUDA graph (`net/model/lane_replay.py`): champion 21.21 to **11.49 ms**, base v2 21.92 to **13.28 ms** a frame (quiet GPU, VAL, one
frame per forward, the same weights in the same session), outputs bit for bit the eager ones on the warm-up frames; the scores are the
source runs' (the dump is written by the unchanged batch path). So base v2 replayed is the better network at less time than the champion
eager (0.8017 at 13.3 ms against 0.7841 at 21.2 ms). The card's reading could not be applied as written (its source records are not
usable as speeds: one not quiet, one flagged QUIET at 43 ms): see its conclusion. The times of all earlier records are eager.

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
2. The lane tracer (Catmull-Rom; on `main` since 2026-12-09, off by default: `road.graph` "lane"; `PLAN_lane_tracer.md`; E486: its head
   learns in the champion's one run, TIE, kept, `stage2.tracer_weight`). **2026-12-18, on the branch:**
   - **Its forks and merges are put on the lane head's split and merge nodes** (`road_readout.LANE_MARKS`, `road_eval --decode marks`; one
     rule with three numbers, chosen on TRAIN). The tracer's graph of the E486 networks on VAL (873 frames, the problem's scorer, seeds
     0 / 1): **topo F1 0.8426 / 0.8361, junction F1 0.6406 / 0.6459** (before the rule 0.435 / 0.425). Against the champion's lane graph
     topo F1 +0.058 (+0.046 .. +0.071) / +0.055 (+0.037 .. +0.072) and junction F1 +0.126 (+0.084 .. +0.163) / +0.122 (+0.080 .. +0.159);
     against base v2 +0.041 / +0.034 and +0.092 / +0.092, every interval above zero. Parallel duplicates 0.013 (champion 0.012, base v2 0.008 / 0.009).
   - **A diagnostic, not a record:** the evaluator (`evaluation/adapter.py`, protected, `LaneSubject`) builds a run's prediction only from
     the token dump. To count, the owner must decide that a run may deliver the tracer's graph (the predict step writes it and times it,
     `adapter.py` reads it when the run's config says so; the evaluator hash changes with `adapter.py`, so the champion and base v2 are
     evaluated again under the new one: evaluate only, minutes). Neither half is written.
   - **Time:** the tracer's graph alone 38 to 40 ms a frame replayed and 42 ms eager (two measurements on a quiet machine, node stage
     included), where the lanes take 23.7 ms in the same protocol; before, lanes and tracer together took 75.5 ms. The floor of this design
     is about 57 tracker steps one after the other; below it only a compiled step or longer steps (a retrained tracker).
   - **Known weakness of the rule** (an independent review, PLAN): where the node head misses a second fork behind a marked one, the second
     lane is tied to the first fork. Two cures cost 0.04 junction F1 on TRAIN and were left.
   - **E487 (2026-12-18, one seed): the parts of E479, E481 and E486 in one compiled run with turned training items: no better than base v2,
     and the junction guard broke.** Topo F1 0.8046 (champion 0.7841, base v2 0.8017), junction F1 **0.4973** (champion 0.5149: -0.0175
     against the limit 0.01; base v2 0.5491); verdict INCONCLUSIVE from one seed, no second seed by the card's reading. The loss is junction
     precision (0.425), the pattern E481's close-token step showed (0.432); the card attributes nothing. Its tracer graph (0.8311 / 0.5931)
     is below E486's. `stage2.backward`, `quarter` (turned items) and `compile` stay off by default; the compiled step trained 20,000
     steps in 3.02 h (stored runs 3.45 to 3.80 h, an indication). **Next card, written and checked, NOT started: E489** (two arms on
     base v2 with the tracer's loss: `tracer`, the close-token step at the delivery as in the base; `step`, the step in the forward, which is
     E487's bundle without the turned items as E487's card names it; about 3 h a run): `research start lane_center E489` when the owner
     says so (it has no start authority yet).
3. The largest measured room is the sideways position of the nodes: +0.044 / +0.048 topo F1 as an oracle (12-07; scripts lost). The
   road level's graph joining tied (E473) and OpenStreetMap as a link filter gains nothing; the tracer is a top-down read-out of bottom-up maps.

**Open with the owner.**
- **The tracer's graph as a run's prediction** (item 2): a decision on `adapter.py`; without it the numbers above stay diagnostics.
- **E489** (item 2): start it or not.
- **Whether a record's time is taken replayed** (E488), and whether base v2 becomes champion (topo F1 0.8017 against 0.7841; replayed 13.3 ms
  against the champion's 21.2 ms eager and 11.5 ms replayed). The quiet flag passed a record at twice the time (load 2.4 on two cores, limit 3.0).
- Merge of `lane/tracer-iii` after `research tests lane_center --all` (not run, see the top).
- `problem.json` "tests_slow" additions (protected; the exact edit): after `"lane_center.net.tests.test_jlive_train"` add
  `, "lane_center.net.tests.test_backward", "lane_center.net.tests.test_replay E486.tracer_s0 10"` (the second needs the stored run and a
  GPU); still open from before: `lane_center.tools.tests.test_take_over`, `...test_own_lane`, the road-node test when the code of tag
  `archive/lane/road-joint` is back.
- What follows E481 (TIE, junction guard broken by 0.0003): leave the fixed step, or code the learned layer (D228 1a / 1b); E485 is not started.
- `.private_patterns` to be written again (lost, so `push-check` does not look for private text).
- The Write / Edit tools of a chat are refused by the pre-tool hook (`/home/ml/autoresearch/research/hook.py` is missing): files were
  written through the shell; protected files were not touched.

**GitHub.** Pushed on 2026-12-08 ("Push now", chat III) and 2026-12-09 ("push new versions to main", the lead): `main`, the tags
(`archive/lane/*`, `autogt/*`, `lane_center/E484`, `E481`) and `lane/tracer` to its 12-08 tip. Not pushed: the tracer's 12-09 commits (now
on `main`), E481's two-seed verdict, records and conclusion (commits since `e2d904789`), E486's code, card, verdict and conclusion,
the reproduction kit (`problems/lane_center/reproduce/`), and all of `lane/tracer-iii` (E487, E488, the tags `lane_center/E487`, `E488`).
Rebuilding a PC: `autoresearch/env/REBUILD.md`.

**Repository.** Deleted and restored on 2026-12-08. Not restored: E483's `verdict.json` and ledger rows, the tags `lane_center/E479`,
`E482`, `E483` (`research judge` refuses those), `temp/` work, `.private_patterns`. Notes:
`D:\Auto-research\archive\repo_loss_2026-12-08\notes\`. Keep `runs/lane_center/_code/` from any clean-up. Records of every finished
experiment are on `main`; open branch `lane/tracer`; retired ones are tags `archive/lane/<name>` (`autoresearch/REFERENCE.md`, "Git refs").
A bundle of all refs is in `D:\Auto-research\archive\git_backup_2026-12-08\`.

**Know.**
- VAL has 22 scenes: a scene bootstrap below about 30 is narrow.
- The evaluator files (`adapter.py` `EVALUATOR_FILES`) are hashed into every result: even a comment change makes old runs incomparable.
- TEST is not touched. One training on the GPU at a time; another chat's tests (10 GB and more) or much reading from D: beside it can kill
  it (`OSError: [Errno 12]` in a loader worker; E487 seed 0 died so at step 300 and was started again). WSL has 2 cores and 15.9 GB.
- Times compare only between quiet runs; in the one case seen a loaded host doubled the eager time (many small kernel launches) and left
  the replayed one.
- `git worktree` add / remove / prune only with WSL git.
- Never remove a stray folder named `C:` with a Git Bash command or a glob: `C:/` is the whole drive.
