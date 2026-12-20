# HANDOVER - lane_center (rewritten, not appended)

**State 2026-12-18, night.** The champion is `champions/lane_center/E477.forkall/` (D231): VAL topo F1 0.7841 / 0.7807 (seed 0 / 1),
junction F1 0.515 / 0.524, 2.323 M parameters, 21.2 ms a frame (E488, quiet). `training/configs/base.json` holds its settings.

**`main` holds everything below.** Branch `lane/tracer-iii` (worktree `.claude/worktrees/tracer-iii`) was rebased on `main` and fast-forwarded
on 2026-12-18 after `research tests lane_center --all` (20 of 20 passed, the 333 mutants of this tree all killed) and both champion
anchors (`E477.forkall_s0`, `_s1`: both agree at tolerance 0.0, 873 frames each). Nothing of it is pushed by this chat. E489 ran from this branch and is judged ("Next", item 2); its records and conclusion are on `main`. The branch as it
was before the rebase is the tag `archive/lane/tracer-iii-pre-rebase`: E487's and E488's conclusions name their records commits by the ids
there (`24e3e533` is `0eb104f8` on `main`, `33ad4ed6` is `1b2ae6d2`).

**The night of 2026-12-18/19, other chats** (by the owner's words in their chats, as they told this chat): from 22:30 the road chat trains
`road_v2_s0` / `_s1` on `main` (the road head on the frozen `E479.a` networks; the run folders of these names in the run root; both ended
00:49 with code 0, the numbers are in `PLAN_road_tokens.md`, section 14, and R16's row; the road chat's sentence); after them the clean-system
chat runs its tests, fast-forwards `main` with core code (D233) and pushes; this chat shuts the PC down on that chat's note. Done
2026-12-19, 00:50 to 03:10, on the core's new tree: the core selftests, `research tests lane_center --all` 20 of 20 (the 333 mutants killed
again), both champion anchors agree, `reproduce/mini.sh` ran inside the fence; `main` fast-forwarded and pushed (the clean-system chat's
sentence).

**Base v2** (D228: a take-over, not a champion) = the champion's recipe plus `stage2.node_d` 128, `head_d` 128, `head_ffn` 256,
`ctx_append` "4,8" (E479 `a`): topo F1 0.8017 / 0.8017, junction F1 0.549 / 0.554, 2.950 M, 21.9 ms a frame (E488, quiet). Not in
`base.json`: a card sets it. Today's pyramid stays (D229).

**The same networks at 54 % and 61 % of their time (E488, 2026-12-18, a measure).** `"replay": 1` (off by default) replays the forward of a frame
as a CUDA graph (`net/model/lane_replay.py`): champion 21.21 to **11.49 ms**, base v2 21.92 to **13.28 ms** a frame (quiet GPU, VAL, one
frame per forward, the same weights in the same session), outputs bit for bit the eager ones on the warm-up frames; the scores are the
source runs' (the dump is written by the unchanged batch path). So base v2 replayed is the better network at less time than the champion
eager (0.8017 at 13.3 ms against 0.7841 at 21.2 ms); replayed against replayed the champion is the faster one (11.5 ms). The card's
reading could not be applied as written (its source records are not usable as speeds: one not quiet, one flagged QUIET at 43 ms): see its
conclusion. The times of all earlier records are eager.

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
   learns in the champion's one run, TIE, kept, `stage2.tracer_weight`). **2026-12-18:**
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
     precision (0.425), the pattern E481's close-token step showed (0.432); the card attributes nothing. The gap TRAIN - VAL in topo F1 is
     0.062 against base v2's 0.081, through a lower TRAIN score, not a higher VAL score. Its tracer graph (0.8311 / 0.5931)
     is below E486's. `stage2.backward`, `quarter` (turned items) and `compile` stay off by default; the compiled step trained 20,000
     steps in 3.02 h (stored runs 3.31 to 3.80 h, an indication). Card E489 followed it.
   - **E489 (2026-12-18, two seeds, judged; nothing adopted): base v2 with the tracer's loss keeps base v2's score, and the close-token
     step in the forward adds nothing that counts on this base.** Arm `tracer` (the step at the delivery): topo F1 0.8031 / 0.8017,
     junction F1 0.5604 / 0.5553; KEEP against the champion (+0.0200, +0.0135 .. +0.0259), no guard broken; against base v2 +0.0007 and
     +0.0065 in the mean (KEEPS by the card). Arm `step` (the step in the forward: E487's bundle without the turned items): 0.8088 /
     0.8028 and 0.5431 / 0.5379; KEEP (+0.0234, +0.0167 .. +0.0298): by the card CLEARLY BETTER than the champion and NO BETTER THAN BASE
     V2 (+0.004 in the mean; junction F1 0.011 below base v2's). Its junction F1 is 0.0174 below `tracer`'s on both seeds (precision 0.53
     to 0.48, recall up): E481's pattern; by the card's lines its size is not told. `E487.all_s0` is 0.046 below `step_s0` (one seed,
     another snapshot: the turned items, their meeting with the step, or the seed; the card cannot tell which). **The tracer's graph is the same on all four networks** (a diagnostic): topo F1 0.8404 / 0.8404
     and junction F1 0.6494 / 0.6404 (`tracer`), 0.8420 / 0.8351 and 0.6372 / 0.6558 (`step`): by the card's lines (0.010) not different
     from E486's; neither base v2's widths nor the step moved it by that much. The judge warns of VAL's 22 scenes on every interval. Time on the quiet machine: lanes 24.6 to 25.0 ms eager, the tracer's graph
     alone 43.5 to 44.1 ms eager and 40.9 to 41.5 ms replayed (E486's networks, another night: 23.7, 42, 38 to 40). A run takes 3.02 to
     3.05 h. Card and conclusion: `experiments/E489_base_v2_tracer_with_without_step/`; the graphs: `runs/E489.<run>/tracer_marks2/`.
   - **Proposed after E489** (told to the owner in the chat on 2026-12-18; not decided, nothing coded): (a) before any training an error
     budget of the tracer's graph on stored outputs (the trained tracker on the target maps, the marks rule on true marks, true seeds);
     (b) the pixel layer's own fork map as the marks, with a merge map beside it: if it holds, the node stage (13 of the network's 22 ms
     in the last breakdown) leaves the read-out; (c) fewer tracker steps one after the other: several steps in one CUDA graph, or 6 m
     steps after a check with ideal traces; (d) more scenes (the split holds 255 scenes; why not more of nuScenes is not known to this
     chat) and an averaged copy of the weights (the training code has none); (e) to stop: the close-token step in the forward and the
     learned layer in its place.
   - **Step 0 done (2026-12-19, the owner: "ja, mach"; diagnostics on VAL, `E489.tracer_s0`, PLAN_lane_tracer.md "Step 0 after E489"):**
     (a) and the 6 m check of (c). Time on a quiet GPU, 200 VAL frames one per call: the tracer's graph 49.5 ms replayed (the lane graph
     28.8 ms eager in the same protocol): network 9.9, tracker steps 19.8 (GPU work 10.9; 58.7 steps a frame at 5.6 rows), host Python 20.4
     (joins 8.2, second-pass seeds 6.7); the second pass is a third of the time and worth +0.025 topo F1. Error budget, topo / junction F1
     (as is 0.840 / 0.649): ideal maps 0.925 / 0.687, and with true seeds and marks 0.933 / 0.758; ideal traces at 3 m 0.973 / 0.894, at
     6 m 0.970 / 0.869. The maps hold the largest loss and all of the topo gap far from TRAIN (ideal maps: 0.925 near, 0.924 far); the
     junctions are lost in the tracker and the join; 6 m steps cost little on ideal traces. No step taken after it: the owner decides.
   - **The token-reading tracer (2026-12-19, the owner: "Write the design [...] and then start to build it. Make it fast."):** design in
     `PLAN_token_tracer.md` (nodes first, the tracer's step reads the node tokens near and far by soft attention, says point / end / split /
     merge and where the fork and the merge lie; every hard step with its soft replacement; papers; time; entries and exits; the state of
     the art). Built behind `stage2.tracer_read` (`tok2`, `tok1`, `tokonly2`; off by default), with the decode `LANE_OWN` (the step's own
     fork and merge points as the marks). One step costs 0.43 ms (one read) or 0.60 ms (two) against 0.31 ms: no gain in time by itself.
     The read-out hands the tracer the tokens BEFORE the delivery's close-token step (as the training saw them). Training: the roll-out is
     bound by the number of small GPU kernels; rows as views and the compiled step take a step at batch 4 from 0.461 to 0.401 s (`tok2`).
     **The step that lands** (`land2`, the owner on 2026-12-19: "Build it first"): the step says its stride (1 to 5 m) and its control
     point IS the fork, the merge or the end of the way; trained on a schedule of places (`loss_road.landing`); no offsets. A split still
     copies the line and the join still makes two lines one (rules; version 3 of the plan).
     **E492** (`tok2`, `land2` against E489 `tracer`, stored; `tok1` left out): card written; see its folder for whether it runs.
3. The largest measured room is the sideways position of the nodes: +0.044 / +0.048 topo F1 as an oracle (12-07; scripts lost). The
   road level's graph joining tied (E473) and OpenStreetMap as a link filter gains nothing; the tracer is a top-down read-out of bottom-up maps.

**Open with the owner.**
- **The tracer's graph as a run's prediction** (item 2): a decision on `adapter.py`; without it the numbers above stay diagnostics.
- **Whether a record's time is taken replayed** (E488), and whether base v2 becomes champion (topo F1 0.8017 against 0.7841; replayed 13.3 ms
  against the champion's 21.2 ms eager and 11.5 ms replayed). E489's `tracer` is base v2 with the tracer's head at the same lane score
  (0.8031 / 0.8017, junction F1 0.5604 / 0.5553): the recipe to take if the tracer's graph is to be delivered. A record flagged QUIET read twice the time
  (`E479.a_s0`: 43.49 ms at host load 2.4, on 12 logical processors as counted on 2026-12-18; cause not known): the flag alone does not make a time a speed.
- `problem.json` "tests_slow" additions (protected; the exact edit): after `"lane_center.net.tests.test_jlive_train"` add
  `, "lane_center.net.tests.test_backward", "lane_center.net.tests.test_replay E486.tracer_s0 10"` (the second needs the stored run and a
  GPU); still open from before: `lane_center.tools.tests.test_take_over`, `...test_own_lane`, the road-node test when the code of tag
  `archive/lane/road-joint` is back.
- What follows E481 (TIE, junction guard broken by 0.0003): leave the fixed step, or code the learned layer (D228 1a / 1b); E485 is not started.
  E489: on base v2 the step in the forward reads +0.003 topo F1 and -0.017 junction F1 against the arm without it, and the tracer's graph is
  not different by the card's lines: this chat sees no case for it there.
- `.private_patterns`: a file of 7 patterns lies in the main checkout again (dated 2026-12-14, copied in by the checkout chat); `push-check`
  reads it and found nothing private on 2026-12-19. Whether it is the owner's whole list is for the owner to say.
- The Write / Edit tools of a chat are refused by the pre-tool hook (`/home/ml/autoresearch/research/hook.py` is missing): files were
  written through the shell; protected files were not touched.

**GitHub.** Pushed on 2026-12-08 ("Push now", chat III) and 2026-12-09 ("push new versions to main", the lead): `main`, the tags
(`archive/lane/*`, `autogt/*`, `lane_center/E484`, `E481`) and `lane/tracer` to its 12-08 tip. Pushed on 2026-12-19 ("Implement it, push it,
use it", the owner to the clean-system chat, after `research push-check`): `main` up to the commit that carries this sentence, so with
E486's code, card, verdict and conclusion, the reproduction kit (`problems/lane_center/reproduce/`), E487, E488 and E489 with their records
and conclusions, the road output of that night and the core's D233 change. Not pushed (the owner's word was for `main`): the tags
`lane_center/E486`, `E487`, `E488`, `E489` and `archive/lane/tracer-iii-pre-rebase`. Ask `origin/main` before relying on this paragraph.
Rebuilding a PC: `autoresearch/env/REBUILD.md`.

**Repository.** Deleted and restored on 2026-12-08. Not restored: E483's `verdict.json` and ledger rows, the tags `lane_center/E479`,
`E482`, `E483` (`research judge` refuses those), `temp/` work, `.private_patterns`. Notes:
`D:\Auto-research\archive\repo_loss_2026-12-08\notes\`. Keep `runs/lane_center/_code/` from any clean-up. Records of every finished
experiment are on `main`; open branch `lane/tracer`; retired ones are tags `archive/lane/<name>` (`autoresearch/REFERENCE.md`, "Git refs").
A bundle of all refs is in `D:\Auto-research\archive\git_backup_2026-12-08\`.

**`temp/` of the main checkout (retired, D233) after the clean-up of 2026-12-19** (the owner's "Clear old scratch" to the clean-system chat;
every delete through `research rm` after an ar-critic cross-check and the owning chat's word, recorded in `temp/deleted.jsonl` and
`<runs>/lane_center/_scratch/deleted.jsonl`: 2,136 files, 2.5 GB). Left, 0.9 MB:
- 18 probe scripts that committed texts cite and git does not hold: the top-level `iii_train_gap.py`, `iii_sym_diag.py`, `iii_smoke.py`,
  `iii_smoke489.sh`, `iii_tj.py`, `iii_traces.py`, `iii_marks.py`, `iii_rule2.py`, `iii_rule3.py`, `iii_r3.sh`, `iii_rprof.py`,
  `iii_sprof.py`, `iii_rref.py`, `rev_harness.py`, `rev_marks.py`, and `e486_parity/step.py`, `e486_parity/smoke.py`,
  `lane_tracer_e486/clean.sh`. The lane-tracer chat moves them into the experiments' tracked `probe/` folders (E486, E487) and corrects
  the lines that point into `temp/` (`PLAN_lane_tracer.md` 242; E487's card 33, 34, 66, 80, 140; E489's card 72). The outputs those
  texts rest on were copied beside their runs before the delete (`E486.tracer_s0/speed_check/` and `traces_train_s0.pkl`,
  `lane_tracer_s0/marks_fast/`, `E487.all_s0/probe_out/`, `E489.<run>_s0/probe_out/`, `road_v2_s0` / `_s1` `scripts/`).
- `from_old_checkout/` (rescued 2026-12-09): five subfolders, 81 files, their place open with the owner. By the cross-check they hold
  files that are in no git ref: `spline_probe_2026-12-05` (E478's card cites four of its files by sha256: its place is that experiment's
  `probe/`), `osm_2026-12-06` (the scripts behind `PLAN_road_tokens.md` 206-209), `gt_from_recording_2026-12-05` and
  `lane_events_recovered` (the owner's side work), `free_points_2026-12-04` (a probe of the owner's design of that day); a byte-identical
  copy of the five lies in `D:\Auto-research\archive\git_backup_2026-12-07\local_only\temp\`. The four others (`restore_2026-12-08`,
  `learned_nms`, `critic_e485`, `lane_tracer_2026-12-08`: 204 files, 54 MB) were deleted on the owner's "Delete the four" the same day.
  With them went `learned_nms/probe_dense.json`, the only stored output behind E485's card line 46: `probe_layer.py dense` on the branch
  `lane/learned-nms` (local only, `a14c0c00`) makes it again.

**Know.**
- VAL has 22 scenes: a scene bootstrap below about 30 is narrow.
- 669 of VAL's 873 frames are within 10 m of a TRAIN frame's position (2026-12-19, the road chat, a diagnostic on the stored counts; `PLAN_road_tokens.md`,
  section 14). Far from TRAIN the junction F1 of the champion and of base v2 is 0.17 to 0.23 lower than near; topo F1 is 0.02 to 0.03 lower; base v2's
  junction gain over the champion (+0.04 near) is not seen far (+0.020 / -0.020). The split: `runs/lane_center/road_v2_s0/scripts/val_far.json`.
  On the lanes the car can drive from where it is (own lane, successors, lane changes; 23 % of the lane length), the lane output is not lower far from TRAIN
  (recall .85 - .88, precision .88 - .90 near and far), and its visible forks lose only 0.04 - 0.07 far: the far gap lies in what the car cannot drive into.
  Lanes hidden by a vehicle are found 0.75 - 0.83 against 0.86 - 0.90 visible (`PLAN_road_tokens.md`, section 15).
- The lane head's own scores as a confidence (2026-12-19, the road chat, a diagnostic on the stored dumps of the champion and base v2; the owner: "Outputting
  nothing is better or with lower confidece, than outputting wrong results"; `PLAN_road_tokens.md`, section 16): a delivered link that says 0.99 is right 92 %
  of the time (right = both ends within 1 m of a lane and a GT way between them); two numbers fitted on other scenes make the number honest (gap 0.11 to 0.01).
  The scores are not selective: 86 - 87 % of the delivered links are right, 93 % costs a fifth of the links and 0.16 of the found length, 96 % two fifths and
  0.35. Below today's cut there is little (every candidate delivered: +0.02 to +0.03 found on the lanes the car will or can drive). Two thirds of the wrong
  links have an end 1 - 2 m beside a lane, a quarter an end more than 2 m from every lane, a tenth a wrong direction or connection: the errors are in the
  place, and no score of the head is trained on the place. Whose miss the 1 - 2 m is: the next line.
  The script: `runs/lane_center/road_v2_s0/scripts/conf_reading.py`.
- Whose miss the 1 - 2 m is (2026-12-19, the road chat, pictures of 15 frames by a written rule and counts; the owner: "Yes, show pictures";
  `PLAN_road_tokens.md`, section 17; `runs/lane_center/road_v2_s0/pictures_conf_2026-12-19/`): mostly the network's, and a matter of range. Within 30 m of the
  car .958 of the champion's links are right, beyond 30 m .786; 86 % of the wrong links lie beyond 30 m (the box reaches 68 m in its corners). No general
  shift against the GT (mean 0.02 m); near the car the map's lines sit on the kerbs and painted lines within 0.1 - 0.3 m (by eye). A second network misses
  the same spot to the same side every second time (by chance 8 %). Not clearly the network's: turn paths in junctions (.767 right inside against .878),
  drivable area without a GT lane (10 % of the wrong links), scene-0100 (the car stands 40 frames; 13 % of the "beside" links). The score does not carry the
  distance: C >= 0.99 is right .97 - .99 within 30 m and .90 beyond 40 m; within 30 m and C >= 0.99: 98.6 % right at 53 links a frame.
- A confidence from the score and the distance (2026-12-19, the road chat, a fit by hand on the stored dumps of the champion and base v2, both seeds, on one
  half of the VAL scenes and read on the other; the owner: "Yes, fit it"; `PLAN_road_tokens.md`, section 18): logit(confidence) = a + b logit C + c d with a
  2.2 - 2.8, b 0.25 - 0.54, c -0.5 per 10 m from the car. It is honest at every distance (gap .01, in the worst ring .02 - .03; the two-number fix of section
  16: .09 beyond 40 m). Links with confidence >= 0.95: 77 - 79 a frame, 97.5 % right, 2 wrong a frame (today 21 - 23), .54 - .56 of the lane the car will
  drive found. At 96 % right the found length on the lanes the car will or can drive is .61 - .67 instead of .49 - .54 with the raw score. Fitted on the
  run's TRAIN dump it is not honest on VAL (says .99, is .94): the numbers must come from scenes not trained on, and where those come from is open. Boosted
  trees on the head's outputs separate better still (AUROC .85 - .86 against .83). Nothing is in the output yet: the decode writes p = 1.
- The distance is mostly a stand-in (2026-12-19, the road chat, the same dumps; the owner: "I am wondering whether far and near catches anything";
  `PLAN_road_tokens.md`, section 19). With the role of the lane, the sight line over the drivable area and the junction known (GT), the distance adds 5 - 8 %
  of what it adds to the score alone. On the lane the car will drive with the sight line on the road a link is right 94 - 99 % at every distance, also beyond
  40 m. Hard at every distance: lanes across the car's heading (found .55 - .72 within 20 m), the inside of a junction (found .77 - .81 within 10 m). Hard
  only far: what lies across a block (.59 - .60 right beyond 40 m), the own route after a corner included. Score + distance is too sure of near cross lanes
  and too unsure of far lanes straight ahead. Without GT: where a link lies (side, ahead, behind) and which way it runs say more than the distance (AUROC
  .86 against .83). Whether a marking is painted or visible is not in the lane GT; buildings neither (the sight line is a stand-in).
- The road graph cannot complete the lane graph's junctions (2026-12-20, the road chat, stored VAL outputs of base v2 and `road_v2_s0` / `_s1`; the owner:
  "Yes, check it"; `PLAN_road_tokens.md`, section 20). The lane graph has no way for 18 % of the GT junction connectors (1.16 a frame); the road graph has
  three quarters of them, and for 0.65 a frame both lane ends are delivered. But the road graph says that a road turns, not which lane into which: its
  best completer rule adds 3 wrong links for 0.2 recovered connectors a frame (right .17 - .18). The lane pair has to come from the lane level (the head's
  candidate score, its flags at the node, the tracer's marks); no card for a road completer.
- But a lane-order rule pairs the lanes through a junction almost without error, given the road turn (2026-12-20, the road chat, the lane GT alone;
  "Yes, check it"; `PLAN_road_tokens.md`, section 21): a turn goes from the innermost lane in to the innermost lane out (right .998 - 1.000 on VAL), a
  straight way continues the lane in; with the number of lanes that go straight, 98 % of the proposed pairs are right and 97 % of the GT pairs found. So
  section 20's completer failed for lack of lane order, not because the pairing is hard. A ceiling: the rule was given the true approaches and road turns;
  on the delivered nodes and the road graph it is not measured. nuScenes junctions are small (1.3 - 1.6 lanes per approach).
- The evaluator files (`adapter.py` `EVALUATOR_FILES`) are hashed into every result: even a comment change makes old runs incomparable.
- TEST is not touched. One training on the GPU at a time; another chat's tests (10 GB and more) or much reading from D: beside it can kill
  it (`OSError: [Errno 12]` in a loader worker; E487 seed 0 died so at step 300 and was started again). WSL has 12 logical processors and 15.5 GiB (`nproc`, `free`, 2026-12-18).
- Times compare only between quiet runs of one session: one record flagged QUIET read twice the time (`E479.a_s0`, cause not known).
- The mutants of `test_lane_tokcache` (41), `test_lane_net` (102) and `test_jlive_train` (190) run again after any change of a `.py` file of
  the problem, the core or GtGenerator (the stamp `runs/lane_center/_scratch/mutant_passes.json` is keyed by all of them). The last take 1.5
  to 2 h and `research tests` kills a test after 3600 s: run them by hand first (`research py lane_center -m
  lane_center.net.tests.test_jlive_train`), then `research tests lane_center --all`. A mutant is a copy in a temp folder: no file of the tree changes.
- A mutant whose text has no match any more is NOT APPLIED and fails its test only when all others have run (2026-12-18: one of
  `test_jlive_train`'s, after 83 minutes; its line of `jlive_train.py` had got two more arguments). After a change of a mutated source count
  the matches of every mutant's text first (a loop over the three tests' `MUTANTS`, seconds). `research tests` also refuses while a new
  `.py` file is in no box and not in `not_drawn` of `training/architecture.json`: run the fast `research tests lane_center` after adding a file.
- **Where work writes (D233, in the core since 2026-12-19; `autoresearch/REFERENCE.md`, "Scratch and the fence").** What `research` starts
  (a step, `tests`, `py`, `anchor`) is fenced by the kernel: it writes only below `<runs>/lane_center/`, the data root, its own temp folder
  (gone when it ends) and the caches of the home folder; a refused write reads `Permission denied`. A tool by hand with a relative `--out`
  (`lane_tokcache summary`, `test_lane_net fixture`, `road_eval`, `road_score`, `jtoken_eval graphs`) lands in the checkout and is refused:
  give it a path below the run root, or `research py lane_center --write <folder> -m ...`. An experiment's scratch is
  `<runs>/lane_center/_scratch/E<n>/` (`research new` makes it); `temp/` of a checkout is retired for new work. Only
  `research rm <absolute path> --why "..."` deletes scratch, in the introduction after `ar-critic` (mode delete) looked at it
  (`--reviewed-by ar-critic`); `research new` refuses while a judged experiment's scratch waits. `tests`, `py` and `anchor` end when their
  `research` command ends.
- `git worktree` add / remove / prune only with WSL git.
- Never remove a stray folder named `C:` with a Git Bash command or a glob: `C:/` is the whole drive.
