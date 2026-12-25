# E503 `memory` (E499.carried delivered with the open-end layer and the start rule) as lane champion in place of E477.forkall: accept

The gain is four times the band, holds on both seeds, breaks no guard, and no scene falls in topo F1 on both seeds. The pictures show it. Its price is 3.4 ms a frame, inside the line the card drew before the numbers. The owner decided the switch for this case (D242). What an adoption still needs is under "For the lead"; two of those points are conditions of the card.

## Numbers
VAL, 873 frames, 22 scenes (the judge warns: narrow below about 30), seeds 0 / 1. TEST not touched. All eight runs: snapshot f59e44f3, evaluator 28e6878b464e, `graph_gt_val.pkl` 5a92e34113f3. I scored the six dumps of `champ`, `memory`, `plain` again from the stored predictions: every headline number is the record's. Intervals below are my paired scene bootstrap (400 draws, both seeds pooled); the judge's for topo F1 is +0.0326 .. +0.0535.

| number | champion | memory | difference (95 %) | seed 0 / 1 |
|---|---|---|---|---|
| topo F1 (score) | 0.7824 | 0.8268 | +0.0444 (+0.033 .. +0.054) | +0.0441 / +0.0446 |
| topo precision / recall | .827 / .742 | .863 / .794 | +.035 / +.052, both above 0 | |
| junction F1 (guard) | 0.519 | 0.654 | +0.135 (+0.111 .. +0.160) | +0.142 / +0.127 |
| junction precision / recall | .479 / .567 | .703 / .612 | +.224 / +.045 (+.021 .. +.074) | recall +.058 / +.032 |
| F1@1.0 (guard) | 0.879 | 0.910 | +0.032 (+0.023 .. +0.040) | +0.031 / +0.033 |
| F1@0.5 | 0.704 | 0.754 | +0.050 (+0.035 .. +0.060) | +0.050 / +0.050 |
| lanes found (guard) | 0.757 | 0.807 | +0.051 (+0.034 .. +0.064) | +0.053 / +0.048 |
| duplicates (guard, lower) | 0.0116 | 0.0076 | -0.0040 (-0.0066 .. -0.0005) | -0.003 / -0.005 |
| vertices per 100 m (guard, lower) | 13.50 | 11.52 | -1.98 (-2.63 .. -1.50) | -2.06 / -1.90 |
| heading error, deg (lower) | 8.26 | 6.73 | -1.53 (-2.01 .. -1.12) | -1.54 / -1.51 |

Every guard moves the good way, so no margin is used up. The worst `memory` seed (0.8254) is 0.041 above the best champion seed (0.7841).

**The card's validity rules: all met.** `champ` = E477.forkall and `plain` = E499.carried in every `graph.*` number and every scene, to the last digit. `memory` against the diagnostic: topo F1 0.8281 / 0.8254 (read: 0.8277 / 0.8253), junction F1 0.6569 / 0.6514 (0.6601 / 0.6501): inside 0.003 and 0.010. The dumps name the read: `carried_v1_g90_look` for `memory` and `start`, `carried_v1_g90` for `plain`, none for `champ`. `replay_checked` 20 in all eight. Reading (2), `memory` - `plain`: topo F1 +0.0004 / +0.0003 (bar -0.003), junction F1 +0.038 / +0.056 (bar +0.025).

**Time: the first session counts.** The four runs of `champ` and `memory` are quiet (GPU 0 %, no other process, load 1.0 to 2.5 of 3.0), the champion reads 11.52 / 11.52 ms (11.5 +- 1.0 asked).

| replayed, batch 1 | champion s0 / s1 | memory s0 / s1 | difference |
|---|---|---|---|
| median ms | 11.52 / 11.52 | 14.94 / 14.95 | +3.42 / +3.43 (+30 %) |
| p90 ms | 11.60 / 11.61 | 15.22 / 15.20 | +3.61 / +3.60 |
| peak MB / parameters | 55.8 / 2.323 M | 81.0 / 2.968 M | +45 % / +28 % |

No surprise by the card's line (16.2 ms); the budget of a composed base (+2.0 ms) is missed, as the card expected. `state_ms` is no usable number: the same step reads 5.90 / 5.91 (`memory`) and 2.82 / 2.30 (`plain`), probably because it is timed alone, after a pause. The step is inside the total, which is what counts. `plain_s1` and `start_s1` were not quiet; no rule needs them.

**Does it lose where the champion is good?**
- Scenes, topo F1: up on both seeds in 19 of 22, down on both seeds in none. Mixed: 15 (+0.006 / -0.059), 3 (-0.040 / +0.043), 42 (-0.022 / +0.012).
- Lanes found falls on both seeds in these three: scene 3 -0.093 / -0.037, 15 -0.059 / -0.070, 42 -0.037 / -0.027. **Scene 15 (narrow road, following a bus) is the one real weak spot**: ground truth covered within 30 m ahead .889 / .892 -> .813 / .852, own-lane recall at 30 m .83 / .80 -> .78 / .73. There the memory itself costs: the same network without it reads .785 / .755, with it .747 / .703 (E489.tracer, E499.carried). Not the bus as such: scene 13 follows one too and gains +0.061 / +0.041. In scenes 3 and 42 the 30 m ahead hold on the mean of the seeds (.962 -> .961, .941 -> .951), the own lane too (recall at 30 m .960 -> .947, .860 -> .908); what is lost is farther ahead or behind.
- Frames (mean of seeds): better by more than 0.02 in 506, worse in 115; worse by more than 0.1 in 13, better in 110. Ground truth that the champion covers on both seeds and `memory` on neither: 1.2 %; the reverse 2.6 %.
- Quarters of a drive: +0.036, +0.052, +0.048, +0.043. Quarters of the picture and every distance ring: recall and precision up in all.
- State's age: 0-1 keyframes +0.020 (+0.004 .. +0.036), 2-5 +0.035 (+0.021 .. +0.048), 6 and more +0.047 (+0.036 .. +0.059). The first frame alone (22 frames) +0.018 (+0.004 .. +0.031). Junction recall is lower at the start, not shown: -0.046 (-0.125 .. +0.034) at 0-1, with junction F1 +0.082 (-0.006 .. +0.150).
- Far from TRAIN (204 frames, over 10 m) +0.060 (+0.030 .. +0.090), near (669) +0.041 (+0.029 .. +0.049): the gain is not one of known places.
- Forks and merges: maneuvers realised 7469 / 7484 -> 8227 / 8062 of 10991. On the own lane 142 / 158 -> 142 / 152 of 174 forks complete: -0.017 (-0.083 .. +0.043), no loss shown, no gain either.
- Own lane (D202's tool, no flag): recall 15 m .916 -> .934, 30 m .873 -> .905; precision 30 m .923 -> .937; false forks a frame .049 -> .036. Whole in the champion and broken within 15 m in `memory`: 23 / 15 frames, the reverse 31 / 33; on both seeds one frame (k764).
- Open ends cut too early: no. Against `start` (same weights, same nodes) the layer removes 0.95 / 1.18 of 163 links a frame, adds none, and uncovers 294 / 306 of 945,753 ground-truth points (0.03 %), at most 27 points (13 m) in a frame. No own lane falls by it. Its price is junction recall -0.007.

**Recipe: it is what the weights were trained with, and it delivers what was measured.** Base config plus `--recipe` against the configs of E499.carried_s0 / _s1: one difference, `deliver_layers` skipgapends for skipgap, which is the delivery. The 306 tensors equal E499.carried's; the args differ in `deliver_layers` and `open_ends`, the b_args in the name of the read. `jlive_train.export` writes the same names. A dry call of the adoption's own check takes the recipe.

**Rules**
- R1, the loss reaches every module: held. On two TRAIN frames the token loss, behind the delivered layers, reaches every tensor of the token head, the node head and the pyramid, the state's entrance included (`lines05` excepted by design), on both seeds. The third soft layer is what the owner said yes to (D242). The start rule is a hard switch, but on an input without a parameter (the gradient ends at the state as at the features), so it cuts nothing off. It must be named in R1. It moves topo F1 by +0.0003 / -0.0000 over all frames (`start` - `plain`).
- R2: held. The past enters only as the recursion S(t) from S(t-1) and x(t-1); a frame's read is made before its own features enter; the stored states hold VAL and TRAIN rows only, no TEST row. New at run time: the network needs the car's motion. By E499's probe (seed 0) ordinary random errors cost next to nothing, a constant turn error of 0.4 deg/s takes most of the memory's gain.
- R3 / R4: 11.5 vertices per 100 m (at most 14.3); clearly better at under 16.2 ms.

**What the numbers do not say.** VAL was read often, the layer's form was found on VAL frames, and the start rule's weight was fixed on half of VAL seed 0. Neither can carry 0.044: together they move topo F1 by 0.0004. The gain is base v2's and the memory's (E479, E499, E500).

## Pictures
24 frames by a rule written before any per-frame difference was computed (`PICTURE_RULE.md`), drawn by `tools/viz/qual_frames.py` from the stored dumps: champion s0, memory s0, champion s1, memory s1. Folder: `/mnt/c/Linux/auto-research-data/runs/lane_center/_scratch/E503/critic/pictures/`. I looked at all of them. The gain shows, mostly in and behind junctions; the losses are local.

The gain:
- `B_best_scene37_k725.png`: the large junction just passed. The champion misses crossing lanes and draws two false roads to the left; `memory` draws nearly all, no false road (topo F1 .51 / .57 -> .80 / .77, maneuvers 9 / 11 -> 18 / 18 of 21).
- `D1_scene11_k220.png`: a bus hides the junction; 24 / 18 drawn junction points become 7 / 7, the lanes behind the car are whole. The crossing itself is still incomplete in both. `D2_scene9_k174.png`: the four lanes behind, orange and tangled before, lie on the truth.
- The random six (`E_*`: k215, k226, k235, k357, k615, k622): four better on both seeds, one mixed, one slightly worse; fewer false lines in most.

The losses:
- `A_worst_scene15_k286.png` (-.14 / -.22): false side branches left behind the car, and the oncoming lane broken for some metres beside them, on both seeds. The own lane is whole, and the side lane at the lower right, which the champion misses, is drawn. `A_median_scene15_k302.png`: the own lane stops at the junction 30 m ahead on seed 0.
- `C1_scene42_k843.png` (-.17 / -.23): the same graph, its far arms 1 to 2 m off (orange). `C2_scene1_k19.png`: side road off by over 1 m, the own lane whole where the champion's was broken. `C3_scene13_k270.png`: a loop road and a stretch of lane behind the car missing.
- `I1_scene9_k184.png`: **the own lane does not carry on past the merge right at the car, on both seeds** (recall at 30 m .87 / 1.00 -> .00 / .07), already so without the layer. `I2_scene39_k764.png`: the same at a right turn, on seed 0 only with the start rule.
- `F_worst_scene42_k833.png`, `E_scene19_k357.png` (first frames): the second loses 30 m of own lane behind the car on both seeds, which the champion draws. `F_random_scene11_k198.png`: better on both.
- `G_all_scene39_k756.png`: 9 / 10 junction points hit become 3 / 2 at about equal topo F1 (keyframe 2). `J_scene11_k233.png`: the crossing road 40 m ahead off to one side.
- `H1_scene11_k223.png`, `H2_scene39_k779.png` (chosen for the delivery's largest loss against `plain`): lanes missing inside the junction. The layer alone takes at most 13 m in any frame, so this is the start rule's doing, in single frames; both frames are still better than the champion.

## For the lead
Conditions of the card, before `adopt`:
1. The owner is told of the start rule AND of the ms. You say the time was told; I found no row that holds it, and the start rule is named only in the master chat's reading of D242. Tell it in one line and record both.
2. The Conclusion is empty: `state_ms`, `replay_checked`, the reading by age and all ms go there, with the word that `state_ms` is no measure.

With the adoption:
3. `champions/lane_center/README.md` will show 14.9 ms beside the old champion's 26.6 / 22.1 ms: replayed beside eager. That reads as faster; like for like it is 3.4 ms slower. Say it in the adoption's `how`.
4. R1 names `test_e2e_reach` "on the champion's files". The test loads `e372_s4_s0`, and its `output_loss` stops on this network (KeyError `ctxa`: it calls `head_inputs`, not `LN.head_batch`). My check above stands in for it once; the test needs the fix.
5. A run of the new base config needs the stored states, which no step makes. `PROBLEM.md` (protected) still says one frame is the input: the exact edit is the owner's.
6. Worth a card: scene 15 and the own lane at a merge (k184, k764).

Not checked by me: `research tests`, the mutants, the anchor (`adopt` runs it), eager times, TEST. My scratch: `_scratch/E503/critic/` (rule, pictures, counts); this report cites its pictures.
