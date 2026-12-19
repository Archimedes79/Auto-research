# E492 The tracer's step reads the node tokens near and far

The card is the json block below: `research check lane_center E492` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, typed in the chat on 2026-12-19, after the agent had asked whether to build the design as the next experiment
with a card and two seeds: "Write the design, refine it from top paper code and research (btw, are we above SOA on Nuscenes on the problem?)
and then start to build it. Make it fast. Do I need entries and exists, or just nodes everywhere with splits and merge?", and later the same
day: "write the card but optimize training speed and answer both questions and explain more more details about the architecture". That is
the word for the design, the build and this card. The runs start on the owner's go in the chat, asked for when the card, the tests and the
timing stood; it is added here when it is given. The design is `PLAN_token_tracer.md`; the owner's sentences it is built from are quoted
there.

```json card
{
 "id": "E492",
 "title": "The tracer's step reads the node tokens near and far",
 "question": "on VAL, against base v2 with the tracer as stored (E489 `tracer`): (1) does the lane graph keep its score when the tracer's step also reads the node tokens by attention and its loss reaches the node head through the node token? (2) is the tracer's own graph better, with its forks and merges on the node head's marks as before (`LANE_MARKS`) and on the points the step itself reports (`LANE_OWN`)? (3) what does a frame of the tracer's graph cost with one read a step and with two?",
 "hypothesis": "(1) the lane graph KEEPS: the tracer's gradient reaches the node head only through the node token (128 wide), not through existence, flags or places; E486 and E489 showed that the tracer's loss in the run costs the lanes nothing. (2) the tracer's graph gains at forks and crossings: a far read shows the step the split and merge nodes and the exits ahead, a near read the node head's place of the lane; step 0's budget (E489.tracer_s0, VAL): the pixel maps hold the larger part of the topo F1 missing (+0.085 with ideal maps), the tracker and the join hold +0.040 topo F1 and +0.136 of the 0.351 junction F1 missing (ideal traces against ideal maps with true seeds and marks); this card works on the second part only, and a learned step can take a part of it. Expected with `LANE_MARKS`: junction F1 +0.01 to +0.03, topo F1 +0.005 to +0.015; with `LANE_OWN` within 0.02 junction F1 of `LANE_MARKS` on the same network (a guess: its three numbers are not tuned for this source). (3) a step costs 0.12 ms more with one read and 0.29 ms more with two (measured on untrained heads): +5 to +8 ms and +12 to +18 ms a frame if the number of steps stays",
 "prediction": 0.0,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "base": {"from": "E489.tracer", "note": "the control: base v2 with the tracer's loss as stored; its step reads the pixel maps only"},
  "tok2": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap", "tracer_weight": 1.0, "tracer_start": 6000, "tracer_ramp": 2000, "tracer_ego": 0.15, "tracer_read": "tok2", "compile": 1}, "gpu_mb": {"stage2": 8000, "predict": 2000}},
           "note": "E489 `tracer`'s settings plus the token read: the pixel maps and two reads of the node tokens a step (the second from the corrected point)"},
  "tok1": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap", "tracer_weight": 1.0, "tracer_start": 6000, "tracer_ramp": 2000, "tracer_ego": 0.15, "tracer_read": "tok1", "compile": 1}, "gpu_mb": {"stage2": 8000, "predict": 2000}},
           "note": "the same with one read a step: what the second read is worth, and the cheaper step"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}, {"metric": "gt_cov", "after_step": 8000, "below": 0.87}, {"metric": "n_valid", "after_step": 12000, "below": 150}, {"metric": "tr_t_curve", "after_step": 14000, "above": 2.0}],
 "note": "READING, written before the numbers. QUESTION 1 is the judge's verdict, each arm against `base` (E489 `tracer`: topo F1 0.8031 / 0.8017, junction F1 0.5604 / 0.5553), pooled over two seeds: KEEPS = no guard broken AND topo F1 not more than 0.010 below `base` AND junction F1 not more than 0.010 below it, seed against seed; LOST = either is further below or a guard is broken. A gain of the lane graph is not expected (prediction 0.000); the judge's KEEP / TIE / CUT is read by these lines. One seed is an indication, two are the answer. QUESTION 2, a diagnostic beside the verdict (the tracer's graph is no record until the owner decides that a run may deliver it): the tracer's graph of each run under the problem's scorer (`road_eval --decode marks --replay`, `road_score`), against `base`'s two seeds with `LANE_MARKS` (topo F1 0.8404 / 0.8404, junction F1 0.6494 / 0.6404): a number is UP above `base`'s better seed plus 0.010 (topo F1 0.8504, junction F1 0.6594), DOWN below its worse seed minus 0.010 (0.8304, 0.6304), else the same; BETTER = one UP and none DOWN on both seeds, WORSE = one DOWN and none UP on both seeds, else not different. The lower half of the expected gain (junction F1 +0.01, topo F1 +0.005) lies inside these lines: NOT DIFFERENT does not refute the hypothesis, it says a gain is smaller than two seeds can show; only WORSE refutes it. Read twice per run: with `LANE_MARKS` (the read-out is `base`'s: this is the comparison; the network differs in the step AND, through the tracer's loss on the node token, in the node head whose split and merge marks this read-out uses, so a change can come from the marks: the node gate's rows at the last step and the lane graph's own junction F1, which rest on the same node head, are read beside it) and with `LANE_OWN` (the step's own fork and merge points instead of the node head's marks; `tol` and `reach` are LANE_MARKS' values, not tuned for this source: a number DOWN here says the untuned read-out or the points, not which). `LANE_MARKS`' three numbers were chosen on TRAIN traces of E486.tracer_s0, a head of the old step: a lean towards `base` that this reading carries. QUESTION 3: `road_eval`'s timing block on a quiet machine (the tracer's graph alone, replayed; `base` read 41.1 / 40.9 ms on 2026-12-18) and the steps a frame: COSTS = more than 3 ms above `base` read the same hour; the read PAYS ITS TIME only if question 2 reads BETTER. `tok2` against `tok1`: the second read is WORTH IT when `tok2` is UP in a number where `tok1` is not, on both seeds. SEEDS: seed 0 of both arms first (`tok2` before `tok1`); seed 1 of an arm when its seed 0 KEEPS and its tracer graph is not WORSE (one seed, read by the same lines). WHAT THIS CARD DOES NOT TEST: tokens alone without the pixel maps (`tokonly2`, built), 6 m steps, the second pass off, all 2,500 cells, nodes inside crossings: named in PLAN_token_tracer.md as the cards after this one. The arms differ from `base` in the step AND in three new loss terms (merge, the fork and merge offsets, the first read's point); `base`'s snapshot is E489's, the arms' is this branch: the default path of the changed files is tested to be the old one, and that is a test, not the same snapshot. VAL was read often: a gain is a result on frames read before. TEST is not touched"
}
```

## Why these two arms
- The owner's design is one sentence: "Read in the tracer tokens near and far, and potentially iterate one round with 2 ca... and then
  generate a new control point end or a split or merge". `tok1` is the read, `tok2` the read with the one more round. Both keep the pixel
  maps in the step, so that the one thing that changes against E489 `tracer` is what the step reads and says.
- The control is stored (E489 `tracer`, two seeds, 2026-12-18): the same recipe without `tracer_read`. No run is spent on it.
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
- The read-out gives the tracer the node tokens as the training gave them: before the close-token step of the delivery (`deliver_nms`),
  which the trained network never ran and which takes 14.7 % of the tokens with existence above 0.5 below it (E489.tracer_s0, 12 VAL
  frames). The marks of `LANE_MARKS` are read after that step, as in `base` (`LaneNet.roads`, `lane_replay.road_forward`;
  `test_road.test_network`, `test_lane_net`). A critic found the mismatch on 2026-12-19, before any run. A training WITH the step in the
  forward (`token_nms`) is refused together with `tracer_read`.
- The run says whether the read does what it is for: at the first step with the tracker's loss the trainer logs the norm of that loss's
  gradient on the node head and stops the run if it is zero. On an untrained network (step 20 of the timing runs): 0.0008 to 0.0017,
  against 14.4 from the token head's loss at step 4: the tracer's pull on the node head through the token is weak there. The run's own
  line at step 6000 is the number that counts.
- Tests on this code (2026-12-19): the selftests of `road`, `road_targets` (the merge target on a known join), `road_readout` (a reading
  head's traces, `LANE_OWN`, the refusals); `test_jlive_tracer` (every form of the read: the loss, the gradient reaches the node token and
  nothing the node head answers, the windows against their definition, no token of another frame is read; the faster row layout gives the
  same loss and gradients bit for bit on the CPU, for the head of before and every reading head); on the GPU the replayed read-out
  against the eager one for the three forms and both decodes on VAL frames (no frame differs; before the token fix above).
  `research tests lane_center --all`: see "Plan".
- The evaluator files are untouched (`road_eval.py` is not one of them); the delivery of both arms is base v2's.

## Design delta
- R1 / R16 (the tracer's rule steps are an open end-to-end gap): the SOURCE of one rule step becomes learned. With `LANE_OWN` the forks
  and merges are put on points the step itself reports, learned by a loss, instead of on the node head's split and merge nodes. The rule
  that puts a junction on a mark (`road_readout.marked` with `tol` and `reach`) stays, and a lane that the second pass adds (a fork the
  step did not open) has no fork point from a step. Seeds, the stop, the second pass and the join stay rule steps
  (PLAN_token_tracer.md, "What is differentiable").
- R5 (softmax wherever a selection can be one): the read is a softmax over all tokens of the frame and a none slot; no neighbour list, no top-k.
- R14 (the GT gives lines, no target points): the new term `at` IS a target point, for forks and merges only, along the line and within
  1.5 m of a control point. It follows the owner's sentence of 2026-12-19: "points on each line sit close to the center, not that control
  points are right, with the exception that splits and merges should be close to splits and merges". The lines keep having none.
- Named stop-gradients of the read: the tokens' places and headings (R14), their existence and flags (the node GT has no node inside a
  crossing; a gradient from a line that runs there would raise nodes the lane graph counts as false).
- R2, R11: untouched (one frame; no change of the node ground truth).

## Readings beside the verdict (diagnostics, no record)
The tracer's graph of each run with `LANE_MARKS` and with `LANE_OWN` (`road_eval --decode marks|own --replay`, `road_score`) against
`base`'s and the run's own lane graph; `road_eval`'s turns found; junction precision and recall; the timing block on a quiet machine;
the logged `tr_merges_found`, `tr_at_error`, `tr_forks_found`.

## Time a frame
The lane path is base v2's (13.3 ms replayed, E488): no arm changes it. The tracer's graph alone read 41 ms replayed for `base`. One
step of 8 lines as a CUDA graph on untrained heads, 2026-12-19: 0.31 ms (`base`), 0.43 ms (`tok1`), 0.60 ms (`tok2`). No arm is expected to
make a frame faster; what could is listed in PLAN_token_tracer.md, "Make it fast".

## Training time (D189)
Reviewed and timed on 2026-12-19. A step of the roll-out is some hundred small GPU kernels, each about 20 us of host time, 12 steps a
batch and as many again backwards: the roll-out is bound by the number of kernels, not by arithmetic. Two changes, neither changes a
result of a run that exists (no run has a reading head): (1) a batch whose frames all have their paths (9 of 10) spreads and gathers its
rows as views instead of indexed writes and reads, and the maps a step samples are made once a roll-out (the same loss and gradients bit
for bit on the CPU; this part also serves the head of before); (2) with `compile` 1 the tracker's step of a reading head is compiled.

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

Peak GPU memory at batch 4: 3.26 GB. Batch 8 could not be timed: another program of the owner held 7 GB of the GPU. Estimated for batch 8
from the tracker's loss alone on 8 frames x 24 paths (forward and backward; the head of before 135 ms, `tok1` 183 -> 127 ms, `tok2`
231 -> 168 ms) and E489's logged 0.53 to 0.54 s a step: `tok1` about 0.53 s, `tok2` about 0.57 s a step, 3.0 and 3.2 h a run. An estimate
until the first run's log says it. Not done, named: the window bias folded into the query-key product (no fewer kernels); a warm start
from E489's trained network with a control trained the same way (about half the time, a different experiment).

## Plan
- Before the start: `research tests lane_center --all`; `research check`; free GPU memory (a run reserves 8,000 MiB).
- Done: the step timed (D189, above); a critic's read of the card and the code (2026-12-19, verdict REVISE; its seven findings are
  worked into this card and the code: the token mismatch at the read-out, the node head as a second difference in question 2, the
  quote of step 0, what NOT DIFFERENT says, what `LANE_OWN` replaces, the logged gradient, the bound of the offset targets).
- Runs: 20,000 compiled steps, batch 8, as E489 (3.02 to 3.05 h a run there). Seed 0 of `tok2`, then of `tok1`; the second seeds by the
  card's rule. One training at a time.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
