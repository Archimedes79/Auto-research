# E492 The tracer's step reads the node tokens near and far, and lands on its splits and merges

The card is the json block below: `research check lane_center E492` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, typed in the chat on 2026-12-19, after the agent had asked whether to build the design as the next experiment
with a card and two seeds: "Write the design, refine it from top paper code and research (btw, are we above SOA on Nuscenes on the problem?)
and then start to build it. Make it fast. Do I need entries and exists, or just nodes everywhere with splits and merge?", and later the same
day: "write the card but optimize training speed and answer both questions and explain more more details about the architecture". That is
the word for the design, the build and this card. The landing arm: the owner asked on 2026-12-19 "Why is placing a new node and a split a
separate process?"; the agent answered that a step whose control point lands on the split was not built and asked "Start E492 as written
and build the split-as-a-node step as the next card?"; the owner chose "Build it first". The agent then put it into this card as the arm
`land2` in the place of `tok1` (the agent's choice of arms, not the owner's word). The runs: on 2026-12-19, after the report on the
landing step (which named `land2` in `tok1`'s place and the true end as a target point as the agent's choices), the agent asked "Start
E492's runs (tok2, then land2) once the tests pass and the GPU is free?"; the owner chose "Start them". That is the go for the runs of
this card, in that order, under those two conditions. The design is `PLAN_token_tracer.md`; the owner's sentences it is built from are
quoted there.

```json card
{
 "id": "E492",
 "title": "The tracer's step reads the node tokens near and far, and lands on its splits and merges",
 "question": "on VAL, against base v2 with the tracer as stored (E489 `tracer`): (1) does the lane graph keep its score when the tracer's step also reads the node tokens by attention and its loss reaches the node head through the node token? (2) is the tracer's own graph better with the read, with its forks and merges on the node head's marks as before (`LANE_MARKS`) and on the points the step itself reports (`LANE_OWN`)? (3) is it better again when the step says its stride and its control point IS the fork, the merge or the end of the way (`land2` against `tok2`)? (4) what does a frame of the tracer's graph cost with the read, and with the landing step?",
 "hypothesis": "(1) the lane graph KEEPS: the tracer's gradient reaches the node head only through the node token (128 wide), not through existence, flags or places; E486 and E489 showed that the tracer's loss in the run costs the lanes nothing. (2) the tracer's graph gains at forks and crossings: a far read shows the step the split and merge nodes and the exits ahead, a near read the node head's place of the lane; step 0's budget (E489.tracer_s0, VAL): the pixel maps hold the larger part of the topo F1 missing (+0.085 with ideal maps), the tracker and the join hold +0.040 topo F1 and +0.136 of the 0.351 junction F1 missing (ideal traces against ideal maps with true seeds and marks); this card works on the second part only, and a learned step can take a part of it. Expected with `LANE_MARKS`: junction F1 +0.01 to +0.03, topo F1 +0.005 to +0.015; with `LANE_OWN` within 0.02 junction F1 of `LANE_MARKS` on the same network (a guess: its three numbers are not tuned for this source). (3) the landing step: no measured budget says what the 3 m lattice costs. On ideal traces with true marks the read-out reaches 0.894 junction F1, and there the rule already puts every junction on its true mark; so a gain can come only from the sharper label (one step IS the fork or merge, instead of any step within 1.5 m of it), from the branch leaving at a control point, and from the end of a way being a control point. A guess: with `LANE_OWN`, junction F1 of `land2` +0.01 to +0.03 above `tok2`'s and topo F1 the same; with `LANE_MARKS` no difference (the marks are the node head's). It can also be worse: uneven control points under a uniform spline, a read-out whose reaches count spline points, a constant-curvature prediction that does not know the stride. (4) a step costs 0.29 ms more with two reads (measured on untrained heads): +12 to +18 ms a frame if the number of steps stays; a landing trace takes about as many steps as one with a fixed stride (on the schedule of places +0.01 to +0.05 steps per fork, merge or end: a critic's count on random events; a trained step may differ)",
 "prediction": 0.0,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "base": {"from": "E489.tracer", "note": "the control: base v2 with the tracer's loss as stored; its step reads the pixel maps only"},
  "tok2": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap", "tracer_weight": 1.0, "tracer_start": 6000, "tracer_ramp": 2000, "tracer_ego": 0.15, "tracer_read": "tok2", "compile": 1}, "gpu_mb": {"stage2": 8000, "predict": 2000}},
           "note": "E489 `tracer`'s settings plus the token read: the pixel maps and two reads of the node tokens a step (the second from the corrected point)"},
  "land2": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap", "tracer_weight": 1.0, "tracer_start": 6000, "tracer_ramp": 2000, "tracer_ego": 0.15, "tracer_read": "land2", "compile": 1}, "gpu_mb": {"stage2": 8000, "predict": 2000}},
           "note": "`tok2` whose step lands: it says its stride (1 to 5 m) and its control point is the fork, the merge or the end of the way; trained on the schedule of places `loss_road.landing`; no offsets"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}, {"metric": "gt_cov", "after_step": 8000, "below": 0.87}, {"metric": "n_valid", "after_step": 12000, "below": 150}, {"metric": "tr_t_curve", "after_step": 14000, "above": 2.0}],
 "note": "READING, written before the numbers. QUESTION 1 is the judge's verdict, each arm against `base` (E489 `tracer`: topo F1 0.8031 / 0.8017, junction F1 0.5604 / 0.5553), pooled over two seeds: KEEPS = no guard broken AND topo F1 not more than 0.010 below `base` AND junction F1 not more than 0.010 below it, seed against seed; LOST = either is further below or a guard is broken. A gain of the lane graph is not expected (prediction 0.000); the judge's KEEP / TIE / CUT is read by these lines. One seed is an indication, two are the answer. QUESTION 2, a diagnostic beside the verdict (the tracer's graph is no record until the owner decides that a run may deliver it): the tracer's graph of each run under the problem's scorer (`road_eval --decode marks --replay`, `road_score`), against `base`'s two seeds with `LANE_MARKS` (topo F1 0.8404 / 0.8404, junction F1 0.6494 / 0.6404): a number is UP above `base`'s better seed plus 0.010 (topo F1 0.8504, junction F1 0.6594), DOWN below its worse seed minus 0.010 (0.8304, 0.6304), else the same; BETTER = one UP and none DOWN on both seeds, WORSE = one DOWN and none UP on both seeds, else not different. The lower half of the expected gain (junction F1 +0.01, topo F1 +0.005) lies inside these lines: NOT DIFFERENT does not refute the hypothesis, it says a gain is smaller than two seeds can show; only WORSE refutes it. Read twice per run: with `LANE_MARKS` (the read-out is `base`'s: this is the comparison; the network differs in the step AND, through the tracer's loss on the node token, in the node head whose split and merge marks this read-out uses, so a change can come from the marks: the node gate's rows at the last step and the lane graph's own junction F1, which rest on the same node head, are read beside it) and with `LANE_OWN` (the step's own fork and merge points instead of the node head's marks; `tol` and `reach` are LANE_MARKS' values, not tuned for this source: a number DOWN here says the untuned read-out or the points, not which). `LANE_MARKS`' three numbers were chosen on TRAIN traces of E486.tracer_s0, a head of the old step: a lean towards `base` that this reading carries. QUESTION 3, a diagnostic as question 2: `land2` against `tok2` on the tracer's graph with `LANE_OWN` (each arm's own points: the comparison) and with `LANE_MARKS` (beside it), by question 2's kind of line with `tok2`'s two seeds in the place of `base`'s: a number of a `land2` seed is UP above `tok2`'s better seed plus the margin, DOWN below `tok2`'s worse seed minus the margin, else the same. The margin is 0.010, or the distance between `tok2`'s two seeds in that number with that decode where it is larger: how far two seeds of one arm lie apart under `LANE_OWN` has never been measured (`base`: 0.009 junction F1 under `LANE_MARKS`), and `tok2`'s two seeds are read first. LANDING HELPS = junction F1 with `LANE_OWN` UP on both seeds and topo F1 DOWN on no seed with either decode; LANDING HURTS = topo F1 or junction F1 with `LANE_OWN` DOWN on both seeds and neither UP on any seed; anything else, a gain with one decode beside a loss with the other included, is NOT DIFFERENT: a difference is smaller than two seeds can show. An arm with one seed (the SEEDS rule) gives question 3 no reading, an indication only. What a seed pairs: a `land2` head and a `tok2` head of one seed start from the same weights (tested: the output layer is as wide, one output of `land2` is not read) and see the frames in the same order; nothing more, so the lines are those of unpaired runs. `land2` differs from `tok2` in the stride, in the schedule of places its labels sit on, in the `at` term (a distance in the plane to the fork, merge or end instead of an offset along the way) and in the first read's point (it also pays along the way): the four come together and this card does not part them. Nor does it part the step from the read-out, which was made for a 3 m stride: LANDING HURTS can be the join (its reaches count points of the spline: 18 points are 3.6 to 13.5 m of a landing trace instead of 9; its merge rule asks for two control points in a row on another line: 1.2 m of common way at short strides instead of 3) or the step's map samples and first read at fixed distances; and a gain under `LANE_OWN` holds a rule of the read-out: the line that leaves at a fork starts on a control point, so an offset of `tok2` that points back cannot move its junction there (read from the code, not run), while `land2`'s fork IS that control point. QUESTION 4: `road_eval`'s timing block on a quiet machine (the tracer's graph alone, replayed; `base` read 41.1 / 40.9 ms on 2026-12-18) and the steps a frame: COSTS = more than 3 ms above `base` read the same hour; the read PAYS ITS TIME only if question 2 reads BETTER; the landing step's steps a frame are read against `tok2`'s. SEEDS: seed 0 of both arms first (`tok2` before `land2`); seed 1 of an arm when its seed 0 KEEPS and its tracer graph with `LANE_MARKS` is not WORSE than `base`'s (one seed, by question 2's lines; `LANE_OWN` is no gate: a number down there can be the read-out). WHAT THIS CARD DOES NOT TEST: one read a step (`tok1`, built and timed: it asks what the second read is worth, after it is known that the read is worth anything), tokens alone without the pixel maps (`tokonly2`, built), 6 m steps, the second pass off, all 2,500 cells, nodes inside crossings: named in PLAN_token_tracer.md as the cards after this one. The arms differ from `base` in the step AND in three new loss terms (merge, the place of the fork and merge, the first read's point); `base`'s snapshot is E489's, the arms' is this branch: the default path of the changed files is tested to be the old one, and that is a test, not the same snapshot. VAL was read often: a gain is a result on frames read before. TEST is not touched"
}
```

## Why these two arms
- The owner's design is one sentence: "Read in the tracer tokens near and far, and potentially iterate one round with 2 ca... and then
  generate a new control point end or a split or merge". `tok2` is its first half: the read with the one more round, on the step of
  before (a control point every 3 m, a fork reported as an offset). `land2` is the whole sentence: the same read, and the step's control
  point is the plain point, the end, the split or the merge. Both keep the pixel maps in the step.
- Two comparisons: `tok2` against the stored control (the read, with its three loss terms), `land2` against `tok2` (the landing: four
  changes that come together, named in the reading; the same snapshot, the same hours, the same start weights at one seed).
- The control is stored (E489 `tracer`, two seeds, 2026-12-18): the same recipe without `tracer_read`. No run is spent on it.
- One read a step (`tok1`) was an arm of this card's first draft. It is built, tested and timed, and left out: it asks what the second
  read is worth, which matters once the read is worth something. Three arms would be 19 hours of training instead of 13.
- Tokens alone (`tokonly2`: no pixel-map samples in the step) is built and tested but not in this card: it changes two things at once
  against the control, and whether the step can do without the maps is asked best once it is known that the read works.

## Validity
- New code behind the default-off setting `stage2.tracer_read` (`jlive_tracer.READS`): the step's token read and its three more outputs
  (`net/model/road.py`), the merge target of a training path (`net/prep/road_targets.py`, `mpos`), the loss terms `merge`, `at`, `first`
  (`net/loss/loss_road.py`), the trainer's option and the token batch handed to the tracer's loss (`training/train/jlive_train.py`,
  `jlive_tracer.py`), the read-out (`road_readout.py`: the stepper carries the tokens, the traces carry the step's own fork and merge
  points, the decode `LANE_OWN`), `LaneNet.roads`, `lane_replay.Roads`, `road_eval --decode own`.
- Without the setting the head is the head of before, parameter for parameter (`test_jlive_tracer`: no `read` in its args, no new
  tensor, 8 outputs). A training path carries one more array (`mpos`); no random number is drawn for it.
- The landing step (`land2`; `road.READ` land, `road.SBOUND`, `loss_road.landing`, `NEAR`, `FAR`, `LOW`, `HIGH`): one more key of the
  read's args; the output layer as wide as `tok2`'s (11; a landing head reads 10 of them, so at one seed it starts from `tok2`'s
  weights); the stride in `_moved` and in the first read's point; in the loss the schedule of places, the labels on it, `progress`, `at`
  and `first` as PLAN_token_tracer.md says ("The step that lands"). A head with a fixed stride takes the code of before the landing step
  in every one of these places: the head of before, `tok2`, `tok1` and `tokonly2` have the start weights, the loss, every loss part,
  every logged number and every gradient of the commit before it (34ac9b8c; it was f1c3fd83 before the branch was rebased on `main`)
  bit for bit on the CPU, with and without the start noise (a piped script, run again after the last change of the loss; in no file). The read-out is not changed: a landing step reports the
  offsets 0, so its marks are its new control points; what the read-out assumes of a 3 m stride is listed in the plan.
- The landing loss is tested against a second, independent making of its labels (`test_a_step_that_lands`): a made-up trace that
  stands on the schedule's places and gives the right answers has no `on`, `branch`, `merge`, `progress`, `at` or `first` loss (below
  0.001) on a lane that splits and on two that merge; one that walks a place every 3 m has the `at` loss; one that answers a step late
  has the branch or merge loss; the way each step is asked with (its intent) against a second making of it. On ways made by hand, with
  the answers written out: three forks within 1.8 m (two places; the labels of the second are its own fork's only), a merge, a true end;
  a place 5 m off for a stride that reaches 4.8 m (the numbers of `progress`, `at`, `first` and `tr_at_error` to 1e-4); the start
  shifted along the way. `landing` itself on six hand-made cases. A critic showed that the first form of this test passed with four
  wrong losses (the intent never switching, a first-read target 2 m off, the curve's stretch shifted, a label window reaching back);
  of 15 changes of the loss made on purpose after that, 13 fail the test now; the two that pass: 4.2 m in the place of FAR (a case was
  added after) and the curve's stretch shifted one step on, which is NOT tested (it changes which samples count near a path's end).
- The read-out gives the tracer the node tokens as the training gave them: before the close-token step of the delivery (`deliver_nms`),
  which the trained network never ran and which takes 14.7 % of the tokens with existence above 0.5 below it (E489.tracer_s0, 12 VAL
  frames). The marks of `LANE_MARKS` are read after that step, as in `base` (`LaneNet.roads`, `lane_replay.road_forward`;
  `test_road.test_network`, `test_lane_net`). A critic found the mismatch on 2026-12-19, before any run. A training WITH the step in the
  forward (`token_nms`) is refused together with `tracer_read`.
- The run says whether the read does what it is for: at the first step with the tracker's loss the trainer logs the norm of that loss's
  gradient on the node head and stops the run if it is zero. On an untrained network (step 20 of the timing runs): 0.0008 to 0.0017
  in the four runs of the first timing, 0.0021 to 0.0029 in the nine later ones (0.0029 with the code as committed, `land2`),
  against 14.4 from the token head's loss at step 4: the tracer's pull on the node head through the token is weak there. The run's own
  line at step 6000 is the number that counts.
- Tests on this code (2026-12-19): the selftests of `road`, `road_targets` (the merge target on a known join), `road_readout` (a reading
  head's traces, `LANE_OWN`, the refusals); `test_jlive_tracer` (every form of the read: the loss, the gradient reaches the node token and
  nothing the node head answers, the windows against their definition, no token of another frame is read; the faster row layout gives the
  same loss bit for bit on the CPU and the same gradients to rounding, for every kind of head. That test asked the gradients bit for
  bit until a critic ran it in fresh processes: it failed 2 of 13 times, for the head of before and for `tok1`, and the committed test of
  that commit 1 of 6 times; the difference is 1e-7 of the largest entry, 3e-16 in float64, and either layout twice in one process gives the
  same bits. The cause was not found; the reason this card's draft gave for the landing head alone was wrong); on the GPU the replayed
  read-out against the eager one for the three fixed-stride forms and both decodes on VAL frames (no frame differs; before the token
  fix above), and for the landing head on the network of a 150-step run (12 VAL frames, both decodes: the network part replayed against
  eager, node for node; the step as a CUDA graph against the step run eagerly; a piped script, in no file; the numbers are in "Plan";
  such a network's strides lie near 3 m, so the long strides of a trained head are not in this check: the first run's
  `road_eval --replay` checks its first batch again).
  `research tests lane_center --all`: see "Plan".
- The evaluator files are untouched (`road_eval.py` is not one of them); the delivery of both arms is base v2's.

## Design delta
- R1 / R16 (the tracer's rule steps are an open end-to-end gap): the SOURCE of one rule step becomes learned. With `LANE_OWN` the forks
  and merges are put on points the step itself reports, learned by a loss, instead of on the node head's split and merge nodes. The rule
  that puts a junction on a mark (`road_readout.marked` with `tol` and `reach`) stays, and a lane that the second pass adds (a fork the
  step did not open) has no fork point from a step. Seeds, the stop, the second pass and the join stay rule steps
  (PLAN_token_tracer.md, "What is differentiable").
- R1 / R16, the landing step: the fixed 3 m between control points was a rule too (a lattice the forks do not lie on). `land2` learns
  the stride. Still rules after it: a split copies the line, and two lines that run together become one in the join.
- R5 (softmax wherever a selection can be one): the read is a softmax over all tokens of the frame and a none slot; no neighbour list, no top-k.
- R14 (the GT gives lines, no target points): the new term `at` IS a target point, for forks and merges only, along the line and within
  1.5 m of a control point. It follows the owner's sentence of 2026-12-19: "points on each line sit close to the center, not that control
  points are right, with the exception that splits and merges should be close to splits and merges". The lines keep having none.
  In `land2` the target point is the control point itself (its distance in the plane to the fork or merge), and the TRUE END of a way is
  a target point as well. The end goes beyond the owner's sentence, which names splits and merges; it follows their "generate a new
  control point end or a split or merge". Ends at the border of the 100 m window count as ends, as they did for "goes on".
- Named stop-gradients of the read: the tokens' places and headings (R14), their existence and flags (the node GT has no node inside a
  crossing; a gradient from a line that runs there would raise nodes the lane graph counts as false).
- R2, R11: untouched (one frame; no change of the node ground truth).

## Readings beside the verdict (diagnostics, no record)
The tracer's graph of each run with `LANE_MARKS` and with `LANE_OWN` (`road_eval --decode marks|own --replay`, `road_score`) against
`base`'s and the run's own lane graph; `road_eval`'s turns found; junction precision and recall; the timing block on a quiet machine;
the logged `tr_merges_found`, `tr_at_error`, `tr_forks_found`. `tr_at_error` is not the same number in the two arms: for `tok2` the error
of the reported offset along the way (m, at most 1.5 by its bound), for `land2` the distance in the plane from a control point to the
fork, merge or end it is to stand on (m, capped at 12; it holds the trace's sideways error too, so it says little of the stride). What
says whether `land2` learned its stride: `tr_stride_error` (at a step that is to land: the stride said against the way that was left;
a stride that stays at 3 m reads 0.5 to 0.8 m), `tr_stride_hit` and `tr_stride_plain` (the mean stride at a step that is to land and at
any other: a stride stuck at a bound reads 1 or 5 m). Also for `land2`: the control point spacing of the read-out's traces and the steps
a frame, against `tok2`'s (a piped script on `run_tracker`'s traces).

### Readings so far (2026-12-21; VAL, 873 frames; `tok2` and `land2`, seeds 0 and 1; diagnostics, no record)
| run | lane graph topo / junction F1 | tracer graph, `LANE_MARKS` topo / junction F1 | `LANE_OWN` topo / junction F1 | turns found, marks / own (of 717) |
|---|---|---|---|---|
| `base` (E489 `tracer_s0`; `tracer_s1` in the line below) | 0.8031 / 0.5604 | 0.8404 / 0.6494 | not read | not read |
| `tok2_s0` | 0.7986 / 0.5698 | 0.8418 / 0.6523 | 0.8427 / 0.6785 | 0.622 / 0.626 |
| `tok2_s1` | 0.8004 / 0.5469 | 0.8414 / 0.6561 | 0.8421 / 0.6765 | 0.637 / 0.639 |
| `land2_s0` | 0.7994 / 0.5542 | 0.8409 / 0.6436 | 0.8412 / 0.6452 | 0.642 / 0.644 |
| `land2_s1` | 0.7971 / 0.5356 | 0.8416 / 0.6471 | 0.8418 / 0.6515 | 0.671 / 0.671 |

(`base`'s second seed: lane graph 0.8017 / 0.5553, tracer graph with `LANE_MARKS` 0.8404 / 0.6404.)
- SEEDS gate of `land2` seed 1: `land2_s0`'s lane graph is 0.0037 (topo F1) and 0.0062 (junction F1) below `base`'s seed 0, inside 0.010
  (the guards are the judge's); its tracer graph with `LANE_MARKS` is DOWN on neither number (lines 0.8304 / 0.6304): not WORSE.
  The gate passes; `land2_s1` follows `tok2_s1` (D238).
- Question 3, an indication from one seed: with `LANE_OWN` `land2_s0` is 0.0015 below `tok2_s0` in topo F1 and 0.0333 below in junction F1
  (the hypothesis guessed +0.01 to +0.03); with `LANE_MARKS` 0.0009 and 0.0087 below. Turns found are higher for `land2_s0` by 0.020
  (marks) and 0.018 (own). `tok2`'s two seeds lie 0.0004 / 0.0038 (marks) and 0.0006 / 0.0020 (own) apart in topo / junction F1, so
  the margin of question 3 stays 0.010. `land2_s0` is then DOWN in junction F1 with `LANE_OWN` (0.6452 against the line 0.6665, `tok2`'s
  worse seed minus 0.010) and the same in the other three numbers (junction F1 with `LANE_MARKS` 0.6436 is 0.0013 above its line 0.6423).
  `land2_s1` is DOWN there too (0.6515 against 0.6665; topo F1 with `LANE_OWN` 0.8418 and both numbers with `LANE_MARKS`, 0.8416 and
  0.6471, are the same), and neither seed is UP in any number: LANDING HURTS by the card's line (junction F1 with `LANE_OWN`).
  `land2` finds more turns (0.642 / 0.671 with marks, `tok2` 0.622 / 0.637) at a lower junction precision (0.6074 / 0.6143 with marks,
  `tok2` 0.6297 / 0.6387): more junctions found, more of them wrong. Question 2 for `land2` with both seeds (`LANE_MARKS`): topo F1
  0.8409 / 0.8416 and junction F1 0.6436 / 0.6471 are inside `base`'s lines: NOT DIFFERENT.
- Question 1, the lane graph (my read, the judge's verdict stands): `land2_s1` is 0.0046 (topo F1) and 0.0197 (junction F1) below
  `base`'s seed 1, junction beyond 0.010; pooled over two seeds `land2` is 0.0042 and 0.0130 below `base`, `tok2` 0.0029 below
  and 0.0005 above. So `land2` loses on the lane graph's junction F1 and `tok2` keeps (guards: the judge).
- Question 2 for `tok2` with both seeds (`LANE_MARKS`, against `base`'s lines): topo F1 0.8418 / 0.8414 (lines 0.8304 / 0.8504) and
  junction F1 0.6523 / 0.6561 (lines 0.6304 / 0.6594) are inside the lines on both seeds: NOT DIFFERENT, which does not refute the
  hypothesis (the lower half of the expected gain lies inside the lines). `tok2_s1`'s lane graph is 0.0013 (topo F1) and 0.0084
  (junction F1) below `base`'s seed 1, inside 0.010 (the guards are the judge's). `tok2_s1` and `land2_s0` were read at batch 4.
- Read beside a training, so not as a quiet read: `land2_s0` with `--workers 0 --bs 4` (a first try at batch 8 took the GPU total
  to 10.7 GB and the guard stopped it; `tok2_s0` was read at batch 8, so a difference in the last decimals is possible). The replayed
  read-out's first batch was checked against the eager path (`road_eval`'s assert, batch of 4) and passed. The timing block of that
  read (replayed tracer graph 108 ms, lane path 55 ms; `tok2_s0`'s road_val.json shows 67.6 and 29 ms, its conditions not recorded)
  was taken while `tok2_s1` trained and is no number for question 4.
- `tok2_s1` was read beside `land2_s1`'s training, `land2_s1` beside E493's (batch 4, 0 workers, GPU total peak 10.2 and 9.4 GB,
  E493's step at most 0.506 s): their timing blocks are no numbers for question 4.
- Files: `runs/E492.<run>/tracer_marks/`, `tracer_own/` (`road_val.json`, `road_val.pkl`), `score_vs_<run>.json` and `score_vs_E489.tracer_s<n>.json`
  (and `score_vs_E492.tok2_s0.json` for `land2_s0`, `score_vs_E492.land2_s0.json` for `land2_s1`); the logs are
  `probe/<run>_scoring.log`, with the GPU and memory watched beside each read in `probe/<run>_scoring.guard` (the peaks quoted above; `tok2_s0` has neither).

## Time a frame
The lane path is base v2's (13.3 ms replayed, E488): no arm changes it. The tracer's graph alone read 41 ms replayed for `base`. One
step of 8 lines as a CUDA graph on untrained heads, 2026-12-19: 0.31 ms (`base`), 0.43 ms (`tok1`), 0.60 ms (`tok2`). `land2`'s step is
`tok2`'s with a stride in the place of the two offsets (the same kernels within 2 %: 9,273 against 9,074 launches for a whole roll-out,
forward and backward, counted before the critic's changes of the landing loss); it was not timed as a CUDA graph. No arm is expected
to make a frame faster; what could is listed in PLAN_token_tracer.md, "Make it fast".

## Training time (D189)
Reviewed and timed on 2026-12-19. A step of the roll-out is some hundred small GPU kernels, each about 20 us of host time, 12 steps a
batch and as many again backwards: the roll-out is bound by the number of kernels, not by arithmetic. Two changes, neither changes a
result of a run that exists (no run has a reading head): (1) a batch whose frames all have their paths (9 of 10) spreads and gathers its
rows as views instead of indexed writes and reads, and the maps a step samples are made once a roll-out (the same loss bit for bit on
the CPU and the same gradients to rounding, see "Validity"; this part also serves the head of before); (2) with `compile` 1 the
tracker's step of a reading head is compiled.

| real training steps, batch 4, compiled, median s a step at roll-out 12 | before | after |
|---|---|---|
| `tok2` | 0.461 | 0.401 |
| `tok1` | 0.395 | 0.347 |
| the same runs before the tracker's loss starts | 0.246 | 0.248 |

What these numbers rest on: the four runs' logs are kept in `probe/` (`time_<arm>_<before|after>.train.log`). The trainer's own clock
line over steps 51 to 100 reads `tok2` 0.457 -> 0.390 and `tok1` 0.396 -> 0.354 s a step, within 3 % of the table. The medians of the
table, the row before the tracker's loss and the kernel counts and the ms table of PLAN_token_tracer.md ("Training speed") were taken
by scripts piped into the chat (a hook on the optimiser's step; a profiler) and are in no file. "Before" was the same commit with the
grid layout and the compiled step switched off in the piped script: no committed state runs it again.

`land2`, timed against `tok2` in the same hour (2026-12-19 20:22 to 20:32, the same script: 150 steps, batch 4, compiled, the tracker's
loss from step 20; two runs each, taken in turn):

| median s a step, steps 65 to 148 (roll-out 12) | first run | second run | after the critic's changes (21:13) | the trainer's clock line, steps 51 to 100 |
|---|---|---|---|---|
| `tok2` | 0.413 | 0.422 | 0.425 | 0.417, 0.432, 0.414 |
| `land2` | 0.435 | 0.419 | 0.403 | 0.443, 0.413, 0.407 |

The landing step costs what `tok2` costs, within the 3 to 5 % two runs of one arm differ by that hour (the machine was not quiet:
`tok2` read 0.401 earlier the same day). The third column is the code as committed: the landing loss with the place asked as far as the
stride reaches and the stride logged (one more projection and one more look-up of the path a roll-out). The tracker's loss alone on
8 frames x 24 paths, forward and backward, before those changes: eager 189 / 191 ms (`tok2`) against 192 / 187 ms (`land2`), with the
compiled step 167 against 154 ms; 9,074 against 9,273 kernel launches. The six logs are in `probe/` (`time_<arm><c|d|e>.train.log`);
the medians and the loss-alone numbers were printed by piped scripts and are in no file. Three runs before these (20:11 to 20:20,
logs `probe/time_land2.train.log`, `time_tok2.train.log`, `time_land2b.train.log`) read 0.494 (`land2`), 0.424 (`tok2`) and 0.556
(`land2` again) on the clock line: two `land2` runs slower than `tok2`. Both were slow over steps 11 to 50 as well, where the step is
compiled (2.29 and 1.63 s a step, against 1.11 to 1.23 in the seven other runs), which points at the machine and proves nothing; the
three pairs above did not repeat the gap, and the loss alone shows none. The runs `land2`, `land2b`, `land2c` and `land2d` ran the
landing code before the critic's changes (a head of 1,254,531 parameters; as committed 1,254,692): that code is in no commit.
`probe/time_land2e.config.json` holds the full arguments of such a run; the script that timed them was piped and is in no file.

Peak GPU memory at batch 4: 3.26 GB (both arms). Batch 8 could not be timed: another program of the owner held 7 GB of the GPU. Estimated
for batch 8 from the tracker's loss alone on 8 frames x 24 paths (forward and backward; the head of before 135 ms, `tok1` 183 -> 127 ms,
`tok2` 231 -> 168 ms) and E489's logged 0.53 to 0.54 s a step: `tok2` and `land2` about 0.57 s a step, 3.2 h a run. An estimate until the
first run's log says it. Not done, named: the window bias folded into the query-key product (no fewer kernels); a warm start
from E489's trained network with a control trained the same way (about half the time, a different experiment).

## Plan
- Before the start: `research tests lane_center --all`; `research check`; free GPU memory (a run reserves 8,000 MiB).
- Done: the step timed (D189, above); a critic's read of the card and the code (2026-12-19, verdict REVISE; its seven findings are
  worked into this card and the code: the token mismatch at the read-out, the node head as a second difference in question 2, the
  quote of step 0, what NOT DIFFERENT says, what `LANE_OWN` replaces, the logged gradient, the bound of the offset targets).
- Done for the landing step (2026-12-19): its tests and the fixed-stride forms against the commit before it (both in "Validity").
  A second critic's read, of the landing code, its test and this card's reading (verdict REVISE; no defect found in `landing`, the
  labels, the loss terms, the stride or the fixed-stride path). Worked in: the row-layout test asks the gradients to rounding for every
  head (it failed by chance); question 3 is read by unpaired lines with a margin that grows with `tok2`'s own spread, names its
  decode in the seeds' gate, has a reading for one seed and for mixed outcomes, and says what of a difference is the read-out; the
  test fails for wrong losses it passed before; a step is asked for its place only as far as its stride reaches, from where the trace
  stood (the clamp the fixed form has for its offsets was missing); the first read's point is asked for the same place as the step; the
  stride is logged; `land2` starts from `tok2`'s weights; the sentences on "behind", on the steps a frame and on what the 150-step runs
  show are corrected.
- 150 steps through the real trainer with the code as committed (`probe/time_land2e.train.log`, batch 4, the tracker's loss from step
  20): it runs and its terms fall between step 100 and 150 (single batches): `tr_t_at` 3.9 -> 1.7, `tr_at_error` 4.3 -> 2.0 m,
  `tr_stride_error` 2.1 -> 1.2 m, `tr_lateral` 2.2 -> 0.9 m; `tr_stride_hit` 2.89 -> 2.94 and `tr_stride_plain` 2.89 -> 2.95 m. That is
  a trace finding its lane (the sideways error falls alike in `tok2`: 1.7 -> 0.9 m): it does NOT show that the stride learns to land.
  What shows that so far is the test alone (the stride gets a gradient; a trace on the places has no loss). The run's own
  `tr_stride_error` says it: about 0.5 to 0.8 m if the stride stays at 3 m, lower if it lands.
- The replayed read-out against the eager one on that network (the piped script loaded `time_land2e`'s `model.pt` and printed its
  head's 1,254,692 parameters; that file was kept until `land2_s0`'s `road_eval --replay` had
  repeated the check (2026-12-21) and was deleted with the scratch on 2026-12-23; that assert repeats the network half only, the step as a CUDA graph against the eager step was compared on this network
  alone; 12 VAL frames, both decodes, about 2,270 nodes a frame):
  the network part replayed against eager, no frame differs node for node; the step as a CUDA graph against the step run eagerly,
  the same edges in every frame, nodes within 8 mm. Its control points lie 2.2 to 3.0 m apart (median 2.95): the long strides of a trained head are
  not in this check.
- Runs: 20,000 compiled steps, batch 8, as E489 (3.02 to 3.05 h a run there). Seed 0 of `tok2`, then of `land2`; the second seeds by the
  card's rule. One training at a time.

## Conclusion
Judged 2026-12-21 (`research judge lane_center E492 --write`, commit b3d485a1 on `lane/tracer-iii`; VAL, 873 frames, 22 scenes, topo F1,
control `base` = E489 `tracer`, two seeds each, scene bootstrap of the pooled seeds, band 0.01). The warning of the judge: 22 scenes
are too few for a scene bootstrap, so the intervals are narrower than they should be.

- **Question 1, the lane graph:** `tok2` TIE, gain -0.0029 (interval -0.0081 .. +0.0031), no guard broken (junction F1 0.5583
  against 0.5579), prediction 0.000 hit: KEEPS. `land2` TIE, gain -0.0041 (interval -0.0090 .. -0.0004), guard `graph.junction_F1`
  broken (0.5448 against 0.5579, -0.0131 > 0.010): LOST by the card's line, seed 1 alone 0.0197 below. Neither arm is a KEEP.
- **Question 2, the tracer's graph with `LANE_MARKS` against `base`'s lines:** `tok2` topo F1 0.8418 / 0.8414, junction F1 0.6523 /
  0.6561; `land2` 0.8409 / 0.8416 and 0.6436 / 0.6471; all inside the lines (0.8304 .. 0.8504, 0.6304 .. 0.6594): NOT DIFFERENT for both.
  The mean junction F1 of `tok2` is 0.0093 above `base`'s two seeds (topo F1 0.0012): the lower end of the expected gain
  (+0.01 junction F1) and below the expected topo F1, inside what two seeds can show. With `LANE_OWN` `tok2` reads 0.8427 / 0.8421 and
  0.6785 / 0.6765, 0.020 to 0.024 of junction F1 above its `LANE_MARKS` graph (the guess was within 0.02); `base` has no `LANE_OWN` reading.
- **Question 3, `land2` against `tok2`:** junction F1 with `LANE_OWN` 0.6452 / 0.6515 against `tok2`'s 0.6785 / 0.6765, DOWN on both
  seeds (line 0.6665), neither seed UP in any number: LANDING HURTS. The other three numbers are the same. `land2` finds more turns
  (0.642 / 0.671 with marks, `tok2` 0.622 / 0.637) at a lower junction precision (0.607 / 0.614, `tok2` 0.630 / 0.639), and its lane graph
  loses junction F1 (-0.013 against `base`, `tok2` +0.0005); the cause is not parted (the arms differ in what the tracer's loss asks of the node token).
- **Question 4, time:** not read. The reads of the tracer's graph ran beside a training (`tok2_s1`, `land2_s0`, `land2_s1`) or under
  conditions that were not recorded (`tok2_s0`); question 4 waits for a quiet machine and does not hold the verdict. The logged `tr_*`
  terms and the steps a frame of `land2` against `tok2` were not read either.
- **Learned:** a tracer step that reads the node tokens (`tok2`) keeps the lane graph and its tracer graph is not different from
  `base`'s; the gain on junctions is about 0.01 at most, below what two seeds show. Landing the step on forks and merges (`land2`) hurts
  both: it finds more turns, more of its junctions are wrong, and the lane graph loses junction F1. Which of the four changes of `land2`
  (stride, schedule, `at` term, first read's point) or which part of the read-out made for a 3 m stride does it, stays unparted.
- **Follows (the master's call, 2026-12-21):** no code merge and no adopt; the champion and base v2 stay. D176 (4): the switch of `land2`
  leaves the code; `tok2`'s switch stays while E494 (the top-down lines, whose arm is `tok2`'s settings plus `tracer_read: lines`)
  builds on it, and goes with E494's verdict if E494 is not adopted. The change goes through the fast tests in a quiet window after the
  trainings. Question 4 is read in that window.

**Logs (D247, 2026-12-28).** The `.log` outputs that were below `probe/` are out of git: 16 files, unchanged and under the same names, in
`<runs>/lane_center/_kept/E492/`.
