# Champion review: E443.e2e against E441.curves (control E442.champ). Verdict: doubt

No number of the experiment failed my checks and no guard is broken. The doubt is about what the numbers do not decide: the candidate is 8 ms per
frame slower for a stage that assigns no more accurately than the geometry with three re-tuned numbers, and whose output is not part of the delivered
graph.

## Numbers

**Looked at:** the E443 card, conclusion and `verdict.json`; `result.json`, `run.json`, `config.json` of the four E443 runs and the two control
runs; `champions/lane_center` and E441.curves' `network.json`; `DESIGN.md`, `PROBLEM.md`, `problem.json`, both `DECISIONS.md` (D171, D184, D185,
D191 - D197, the Open table); the stored dumps; the stage-2 logs and `status.json`; `assign_eval*.json`; `lateral_eval.json` (read, not run again); the timing script
and its 8 rows. Own scripts and logs: `C:\Auto-research\temp\_session_scratch_adopt443\critic\` (scratch, not in git; CPU, no GPU job).

**Comparability:** VAL, 873 frames, 22 scenes, seeds 0 and 1; one evaluator (bf49712e5977), one ground-truth signature (5a92e34113f3), one engine.
The control is the registered champion: the same `model.pt` hashes (4d516b0cb4c0ba0c, 2315c9d67e5056fa) and delivered graphs bit-equal to
E441.curves' on 873 of 873 frames on both seeds. The candidate's config differs in `assign_map 1`, `assign_detach 0`, `head_run e373_cb_s{seed}`
(stored stage-1 weights, as the champion's own training), stage-0 worker counts (stage 0 off) and keys of removed switches. I re-scored all six dumps
on the CPU: 18 numbers per run equal `result.json` to within 3e-14. TEST not used.

**Score and guards**, e2e minus champion, paired scene bootstrap (2000 draws, seed 0; my own run: the topo F1 differences and intervals equal
`verdict.json` in every digit):

| metric | pooled [95 %] | seed 0 / seed 1 | guard: margin left |
|---|---|---|---|
| topo F1 (0.7048 to 0.7057) | +0.0009 [-0.0002, +0.0023] | +0.0009 / +0.0010 | score, band 0.010: TIE |
| junction F1 (0.3123 to 0.3104) | -0.0018 [-0.0050, +0.0023] | +0.0003 / **-0.0038 [-0.0073, -0.0005]** | max drop 0.01: 0.0082 |
| junction precision | -0.0019 [-0.0044, +0.0012] | -0.0005 / -0.0031 [-0.0057, -0.0005] | no guard |
| F1@0.5 | +0.0012 [+0.0006, +0.0022] | +0.0013 / +0.0012 | no guard |
| F1@1.0 | +0.0007 [-0.0001, +0.0019] | +0.0010 / +0.0004 | holds: 0.0107 |
| lanes found | +0.0017 [-0.0003, +0.0042] | +0.0027 / +0.0007 | holds: 0.0117 |
| duplicates (lower better) | -0.0030 [-0.0061, -0.0003] | -0.0020 / -0.0040 | holds: 0.0130 |
| vertices per 100 m (lower better) | +0.064 [-0.035, +0.178] | +0.066 / +0.063 | max rise 1.0: 0.94 |
| heading error, deg (lower better) | -0.036 [-0.142, +0.084] | +0.030 / -0.098 | no guard |

Every difference of a quality share is inside the band of 0.010; the few intervals that leave zero (F1@0.5, duplicates, junction F1 of seed 1) are
a tenth to a half of the band and count as no effect (22 scenes, many metrics). The retrain `spec` differs from the champion by
+0.0000 [-0.0003, +0.0004] in topo F1. `e2e` minus `spec`: +0.0010 [-0.0009, +0.0034] / +0.0009 [+0.0000, +0.0019], as the card states.

**Behind the mean** (mean of both seeds, 22 scenes): topo F1 worse in 9, none by more than 0.003 (worst 39 and 42, -0.0027; best 13, +0.013).
Junction F1 worse in 14 (8 on both seeds, 5 better on both); worse by more than 0.01 in scene 21 (-0.034 / -0.011), 29 (-0.002 / -0.028) and 41
(-0.021 / -0.005); better in 31 (+0.067 / +0.013) and 23 (+0.034 / +0.033). Lanes found: scene 5 -0.012 / -0.018. Heading error: scene 31 +0.40 /
+0.44 deg. False junction points: +126 / +174 over the champion's 9635 / 11066 (`spec`: -10 / -8): more on both seeds, small. Per frame topo F1:
436 better, 412 worse, 5 % / 95 % at -0.024 / +0.030 (`spec`: -0.009 / +0.009). For scale: against E435.champ, the champion before D182 (champions table,
same evaluator: junction F1 0.3289 / 0.3165), the candidate (0.3167 / 0.3047) is -0.012; a guard compares with the current champion only, and this
step's share, -0.0018, is inside its interval.

**The card's conditions** (re-read, all met): the six centre-line measures show no cost; junction F1 within 0.006 of `spec` (pooled -0.0023, seeds
+0.0001 / -0.0046); no guard broken; learned minus geometric assignment not below `spec`'s (-0.0013 / +0.0002 against -0.0020 / -0.0016); dustbin
recall 0.732 / 0.733, precision 0.025 / 0.018 below the geometric one (limit 0.03); node types within 0.02 of the champion's same seed (re-run;
largest: fork precision +0.018, seed 0); parity of `spec` at step 100 within 0.0003; skipped 0, rollbacks 0, no resume, `clip_head` 1.0.

**Cost** (today's quiet measurement: the predict step's own `measure_cost`, idle RTX 3060, batch 1, VAL 873 frames, champion and candidate in turn,
two passes, the second in reverse order; all 8 rows QUIET; script `temp\_session_scratch_adopt443\time_cost.py` checked, no change to `net/` or
`evaluation/` since the runs' snapshot):

| | champion (4 measurements) | candidate (4) | candidate minus champion |
|---|---|---|---|
| ms per frame, median | 22.2 / 23.7, 23.2 / 24.9 (mean 23.5) | 30.1 / 32.5, 29.8 / 34.1 (mean 31.6) | **+8.1 ms, +35 %** (pairs +6.6 to +9.2) |
| ms, p90 (mean) | 42.1 | 55.5 | +13.4 |
| ms, fastest frame (mean) | 19.6 | 26.5 | +7.0 |
| peak memory, MB | 89.4 | 90.0 | +0.5 |
| parameters, M | 2.323 | 2.447 | +0.124 (+5.3 %) |

The map's batch is built and copied to the GPU before the clock starts, so the map input's own preparation is not in these figures. The `cost.*`
numbers in the runs' `result.json` and in the champions table are mostly from a busy machine (`cost.quiet` 0) and are not used. For scale: R4
records that an arm with +0.007 topo F1 was not taken, partly for +2 ms (D138). `DESIGN.md` R3 and `PROBLEM.md` prefer, of two systems alike in
quality, the simpler and faster one; D184 allows this base at a TIE. The owner said yes to the review (D196) before this number existed.

**The graph the candidate delivers** is not the champion's up to training noise: matched one to one within 1 m, 96.8 / 96.9 % of the champion's links
are in the candidate's graph (a plain retrain, `spec`: 99.6 / 99.6 %), 1.6 / 1.5 % of its nodes have no partner (spec 0.2 %), and 28 / 38 frames have
the same node set and wiring (spec 326 / 337). So training the assignment end to end does change the delivered graph (R15 / D192 allow
it), with no measured gain or loss on the centre lines.

**Interface:** `LaneNet.graph(x)`, the network's documented one-call path from features to the delivered graph, **fails for the candidate**
(`KeyError: 'map_pos'`; the champion delivers 240 nodes, 210 links on the same frame). `net/model/lane_net.py:259` calls `self(x)` without maps and
`net/model/jtoken.py:275` reads the map keys unconditionally; `graph` takes no map argument at all. The scored path works (the predict step reads the
map store). As the code stands the adopted network does not run on camera + radar alone, although its delivered graph does not read the map. No test
covers this.
The problem's by-hand champion check on the GPU (`evaluation/tests/test_champion_gpu.py:70`, named in the problem's README) takes that same call, so it
would stop with this error on the new champion (read in the code and reproduced as the call on the CPU; the GPU check itself was not run).

**The added stage: what the assignment gives** (`assign_eval`, VAL; candidate `e2e`, seed 0 / seed 1):

| reading | lane accuracy | dustbin recall | dustbin precision | purity |
|---|---|---|---|---|
| learned (what the candidate adds) | 0.9519 / 0.9535 | 0.7325 / 0.7327 | 0.9253 / 0.9296 | 0.9578 / 0.9585 |
| geometry, three numbers re-tuned | 0.9560 / 0.9558 | 0.7373 / 0.7401 | 0.9279 / 0.9245 | 0.9607 / 0.9604 |
| geometry as it starts, untrained | 0.9532 / 0.9533 | 0.6411 / 0.6434 | 0.9498 / 0.9478 | 0.9619 / 0.9614 |

The learned assignment is below the re-tuned geometry in lane accuracy, dustbin recall and purity on both seeds (the same on both `spec` runs and on
all four E439 runs) and level with or below the untrained geometry in lane accuracy. Its one gain over the untrained geometry, dustbin recall, the
three numbers give too. The card expected at most +0.002 from the learned term; it is negative on every run: as delivered, the learned stage is no gain over three re-tuned numbers.

**The same-input control the card lacks** (my scratch). The learned distributions are made at the head's input positions, the baselines above at the
delivered ones, which the map snap moved (median 0.21 m, p90 0.64 m). I ran the head's assignment without its learned term at the head's own inputs
(all valid tokens, weights 1 - p_none, trained sigma, lambda, c_bin; B' forward on the CPU, tokens put into the dump's order by cell; every 3rd frame,
291 per seed; on 12 frames per seed the CPU head gives the dumped distribution to within 0.026 / 0.012). Same frames and nodes, seed 0 / seed 1:

| reading, 291 frames | lane accuracy | dustbin recall | dustbin precision | purity |
|---|---|---|---|---|
| learned | 0.9479 / 0.9495 | 0.7055 / 0.7133 | 0.9131 / 0.9228 | 0.9585 / 0.9593 |
| three tuned numbers, the same input positions | 0.9498 / 0.9503 | 0.7258 / 0.7315 | 0.9063 / 0.9062 | 0.9525 / 0.9576 |
| three tuned numbers, delivered positions | 0.9519 / 0.9517 | 0.7123 / 0.7225 | 0.9145 / 0.9120 | 0.9598 / 0.9607 |

The input positions explain half to two thirds of the lane-accuracy gap. At equal inputs the learned term is still not more accurate (-0.0019 /
-0.0008) and sends fewer of the nodes that belong in the dustbin there (recall -0.020 / -0.018); it is higher in dustbin precision (+0.007 / +0.017)
and purity (+0.006 / +0.002). It trades one kind of error for another; no lane accuracy comes from it.

**Limits and what an adoption carries.** Two seeds, 22 scenes (the bootstrap is narrow below about 30). The assignment's map is a lane-level map with
lane geometry made from the lane ground truth with simulated errors (1 - 2 m shift, about 1 deg yaw, thinned shape, 5 % of the pieces dropped; E439's
card: "it tests the mechanism, not yet the product's map"), not R9's logical road graph; a wrong map was not tested (the delivered graph is the same
under another frame's map: checked on 12 frames of each seed). The map store holds VAL only (`map_store/9ad1d4ce30_m1/val.pkl`): a TEST check of such a champion would first need TEST
maps made from the TEST lane ground truth. Types and assignment are neither in the delivered graph nor in the score (named in D184; the delivered
graph still carries B''s flags, precision 0.25 - 0.48). Training reserves 5.0 / 4.8 GB against 4.6 GB (inside `gpu_mb` 6000). The arm takes stored
stage-1 weights (`stage2.head_run`), so the champion's recipe stays open as it is today. Open rows of the problem's Open table: Q-2026-11-28a,
Q-2026-11-28b, Q-2026-11-29a, Q-2026-11-30b (the last one touches D184).

**Why doubt and not reject:** nothing in the records is wrong, no guard or card condition fails, and the extra time is the price of a stage the owner
ordered (D184). **Why not accept:** the price was unknown when the owner said yes (D196), it works against R3, the stage does not yet earn it in accuracy, the
network's one-call path breaks, and an open question touches the base. That is the owner's choice.

## Pictures
Rules written before any per-frame number was read (`temp\_session_scratch_adopt443\critic\picture_rules.txt`); champion left, candidate right,
same frames, drawn from the stored VAL predictions. All in `C:\Auto-research\temp\_session_scratch_adopt443\critic\pictures\`. In the graph
pictures blue = a link both graphs hold, red = champion only, magenta = candidate only; green / red marks = junction points right / false.

| picture | frames (scene, frame, seed): topo F1 champion to candidate | what differs |
|---|---|---|
| `A_seeded_sample_s0.png` | (19, 385, 0) 0.698 to 0.696 | same lanes; the candidate has more false junction points on the left arm (11 against 7) |
| | (7, 150, 0) 0.615 to 0.628 | same lanes; the long links through the crossing differ both ways; one junction more, four false points more |
| | (41, 830, 0) 0.789 to 0.772 | same lanes; the candidate loses one junction and adds redundant links on the straight arms (15 false points against 6) |
| | (3, 56, 0) 0.791 to 0.895 | a gap closed on the other lane: the champion bridges the left lane, the candidate the right one |
| `A_seeded_sample_s1.png` | (19, 385, 1) 0.538 to 0.570; (7, 150, 1) 0.642 to 0.670 | single gap and crossing links; the false points of frame 385 now fewer in the candidate (19 against 22) |
| `B_largest_frame_loss_and_gain.png` | loss (17, 352, 1) 0.771 to 0.701 | other long links through a large crossing, both tangled; 39 false points against 34; a loss on seed 0 too (0.731 to 0.698) |
| | loss (3, 61, 1) 0.914 to 0.810 | the candidate adds redundant links on the straight ego lanes (7 false points against 3); on seed 0 no loss (0.765 to 0.770) |
| | gain (3, 56, 0) 0.791 to 0.895 | the frame of the sample above; on seed 1 it is 0.792 to 0.845 |
| | gain (15, 286, 0) 0.594 to 0.746 | the candidate closes a gap in the right lane; on seed 1 no gain (0.679 to 0.681) |
| `C_scene_loss_and_gain_s0.png` | scene 39 (largest scene loss, -0.003), frame 773: 0.647 to 0.716; scene 13 (largest gain, +0.013), frame 257: 0.647 to 0.677 | single links switch; scene 39's loss does not show in its middle frame (that frame gains); in scene 13 the candidate closes one gap in the right lane |

Seen: the two graphs follow the same lanes with the same node placement. The differences are single links that switch on or off (gap bridges, long
links through crossings, extra links beside a straight lane), in both directions and mostly not repeated on the other seed. **The +0.0009 of topo F1
does not show, and neither does a loss.** The extra links on straight lanes fit the slightly higher count of false junction points.

**The assignment pictures** (candidate only, seed 0; learned left, tuned geometry right; frames by rule D):

| picture | frames (scene, frame): lane accuracy learned / tuned | what differs |
|---|---|---|
| `D_assignment_largest_loss_and_gain_s0.png` | loss (15, 301) 0.740 / 0.930; (23, 439) 0.810 / 0.970 | a lane the map does not hold: the geometry correctly sends its nodes to the dustbin, the learned term puts a long run of them onto a neighbouring piece |
| | gain (23, 461) 1.000 / 0.863; (11, 231) 0.582 / 0.451 | where the displaced map crosses the lanes (a split; a wide junction) the learned term keeps more nodes on their own piece |
| `D_assignment_seeded_sample_s0.png` | (19, 385) 0.948 / 0.935; (7, 150) 0.895 / 0.915; (41, 830) 0.981 / 1.000; (3, 56) 0.993 / 1.000 | nearly the same nodes right in both; errors sit at crossings and where the map's shift reaches the next lane |

Over the 873 frames of seed 0 the learned assignment is better than the tuned geometry on 260 frames, worse on 437, equal on 176.

## Questions for the owner
1. **Speed against the spec base.** Is +8.1 ms per frame (23.5 to 31.6 ms, +35 %) and +0.12 M parameters a price you accept for a map assignment that
   is not in the delivered graph or the score and today assigns no more accurately than the geometry with three re-tuned numbers, at a TIE of the graph? The choices
   as I see them: (a) adopt `e2e` now as the base D184 describes; (b) keep E441.curves until the assignment is faster, part of the output or better
   than the tuned geometry; (c) order a base that assigns with the tuned geometry alone (no map encoder, no learned term): a new arm, its time not
   measured yet.
2. **Which map.** The assignment reads a lane-level map with lane geometry made from the lane ground truth with simulated errors, not the logical road
   graph of `DESIGN.md` R9, and no wrong map was tested. Is that the map the base should be built on, and may the champion need it as an input at all?
   (If the champion shall still run from camera and radar alone, `LaneNet.graph` and the head need a path without a map first.)
3. Still open and touched by this base (Q-2026-11-30b): does "the map never sets or corrects geometry" (D184) also cover the snap of the delivered
   nodes onto B''s own pixel map? The candidate keeps the snap, as the champion does.
