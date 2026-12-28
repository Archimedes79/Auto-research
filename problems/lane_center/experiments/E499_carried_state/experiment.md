# E499 The carried state: what the earlier frames said about every place, moved with the car, enters the pyramid at its 1 m stem

The card is the json block below: `research check <problem> E499` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** D241 (the owner in the master chat, 2026-12-23: end-to-end differentiable, simple, elegant; the GPU busy through the night). The choice of
this approach is the agent's.

**Rule R2 and what came before.** R2 (one frame and one radar scan per step, the past only as a recursive state at feature level; the owner's D91) is kept as it is
written: S(t) reads S(t-1) and x(t-1) alone. The owner asked for a recursive fusion once before (D103, 2026-11-15). Unlike D103 (2), no gradient runs through time
here: the state is a fixed sum of frozen features (0.9 and 0.05 set by hand), an input like them. R2 lists the state as tried without gain: three trainings, E354
+0.0018 / +0.0036, E368 +0.0042 / +0.0023, E387 seed 0 +0.0051 topology F1; E384 was closed at its step 0 (one keyframe back adds +0.002 AP on the network's own
logit). What is new, R2's "new mechanism for the nodes the single frame misses": (i) the place: the raw features enter before a pyramid and a node head that train
in the same run; E354 sat behind a frozen node network, E368 / E387 behind the nodes, so none could add a node; (ii) a fixed sum that needs no training through
time; the earlier states were trained on 3 keyframes, though read over whole scenes. The prior is against it.

```json card
{
 "id": "E499",
 "title": "The carried state: what the earlier frames said about every place, moved with the car, enters the pyramid at its 1 m stem",
 "question": "on VAL: does the lane graph of base v2 with the tracer in its run (E489.tracer) get better when its pyramid also reads a recursive state of the camera + radar features of the EARLIER frames (a running mean per place, about 5 s long, moved with the car, one zero-initialised convolution into the 1 m stem)?",
 "hypothesis": "a small probe on the frozen features (not the network: four layers, AP of the 2 m lane cells) reads other TRAIN scenes as well as its own and VAL 0.05 lower (`probe/gap_probe.txt`): that points at the frozen features, whose own training is a possible cause, and does not exclude a gap of the network itself; six disturbances of the training features did not help the probe (`gap_aug.txt`). Earlier frames saw the same places from nearer and past other cars. The same probe on 220 VAL frames, two seeds, reads 0.807 / 0.805 from the present frame, 0.811 / 0.806 with the previous keyframe besides, 0.822 / 0.816 with a running mean of about 1.5 s and 0.822 / 0.820 with one of about 5 s; on 12 other TRAIN scenes +0.008 (`gap_state.txt`). More than one keyframe is needed; that 5 s beats 1.5 s is not shown (0.9 is best on the TRAIN scenes, by 0.003). OPEN: the probe starts from 0.81, the network's own existence logit from about 0.92 AP (E384's measure, an older network), so the network may have part of this already",
 "prediction": 0.01,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": [
  "stage2",
  "predict",
  "evaluate"
 ],
 "arms": {
  "base": {
   "from": "E489.tracer",
   "note": "the control: base v2 with the tracer's loss in its run, compiled, as stored; topo F1 0.8031 / 0.8017, junction F1 0.5604 / 0.5553"
  },
  "carried": {
   "set": {
    "stage1": {
     "fork_loss": "all"
    },
    "stage2": {
     "fork_loss": "all",
     "node_d": 128,
     "head_d": 128,
     "head_ffn": 256,
     "ctx_append": "4,8",
     "deliver_layers": "skipgap",
     "tracer_weight": 1.0,
     "tracer_start": 6000,
     "tracer_ramp": 2000,
     "tracer_ego": 0.15,
     "compile": 1,
     "carried": 1
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "E489.tracer's settings plus `carried` 1: one switch"
  }
 },
 "rule": {
  "max_seed_spread": 0.01
 },
 "kill": [
  {
   "metric": "nll_s",
   "after_step": 10000,
   "above": 0.5
  },
  {
   "metric": "curve",
   "after_step": 12000,
   "above": 0.8
  },
  {
   "metric": "gate_node_prec_2m",
   "after_step": 8000,
   "below": 0.5
  },
  {
   "metric": "gate_node_rec_2m",
   "after_step": 8000,
   "below": 0.3
  },
  {
   "metric": "gt_cov",
   "after_step": 8000,
   "below": 0.87
  },
  {
   "metric": "n_valid",
   "after_step": 12000,
   "below": 150
  }
 ],
 "note": "READING, written before the numbers; the judge's verdict on topology F1 stands beside it. `carried` against `base`, seed against seed and pooled, paired scene bootstrap: HELPS = topology F1 pooled at least 0.010 higher with its 95 % interval above 0 AND higher on each seed AND no guard of the problem broken; GAIN WITH A BROKEN GUARD = the same but for a guard: a question for the owner, with the guard's own noise beside it (junction differences below about 0.03 are scene noise); LOSS = topology F1 pooled 0.010 or more lower; INSIDE THE BAND = anything between: the network without the state stays, the switch goes unless the owner keeps it. WHOSE GAIN, on the trained networks, no training (`probe/state_off.py`: the same network with the state as it is, `still` = the state built without the car's motion, `other` = the state of another scene, `empty`): THE GAIN IS THE MEMORY'S only if on the 741 VAL frames that are at least 6 keyframes into their scene `carried` is above `base`, and `state` above `still` and above `other`, each with a paired scene interval above 0; otherwise: a gain, its source not shown. `state` minus `empty` is a dependence (what a restart costs), not the gain; the gain by the age of the state (44 / 88 / 741 frames at 0-1, 2-5, 6 and more keyframes) is reported and decides nothing: networks without a memory differ by up to 0.011 on those small groups. WHAT R2 ASKS FOR, the nodes the single frame misses: topology recall, lanes found and the share of ground-truth nodes with a valid token near, against `base`; R2's clause is met only if these rise, a gain in precision alone does not meet it. BEFORE A HELPS CHANGES R2: one trained control with the same switch and the present frame in the state's place (the same parameters, no past). TASKS beside it, no label: the tracer's graph against E489.tracer's (`road_eval --decode marks`); the gain near, far and behind the car; what the state adds on top of the stored network's own existence logit (E384's question, a light CPU job, not a gate: the training answers directly); a drift of the poses, after a HELPS. SEEDS: the card starts with seed 0; seed 1 is added to `seeds` and started from a seed-0 topology F1 of 0.8081 on (`base`'s 0.8031 plus half of what HELPS asks; below it seed 1 alone would have to bring more than 0.015); without it the card closes as INSIDE THE BAND (or LOSS) ON ONE SEED. COST: the record's ms leaves out the state's own step (the features to 1 m, one warp of 40 channels, one division); it is timed apart in a quiet window and added. VAL was read often, 22 scenes make the bootstrap narrow, the probe read 220 of the 873 frames. TEST is not touched: the stored states hold TRAIN and VAL rows only; no champion change without the owner"
}
```

## The change
Today the network sees the 39 features (camera + radar, frozen) of the present frame. New: a state S, W per 1 m cell, recursive, without a parameter
(`net/prep/carried.py`): S(t) = move(0.9 S(t-1) + x(t-1)), W(t) = move(0.9 W(t-1) + 1), move = the car's motion between the two keyframes, bilinear, nothing from
outside the window. Read as the weighted mean M = S / W and the weight W: 40 channels at 1 m. The present frame is not in it.
- Entrance: s = stem(x) + conv3x3([M, W]), the convolution zero at its start and drawn apart from the run's random numbers: at step 0 the network is E489.tracer's own start, tensor for
  tensor (the first code missed that for the node head; the code review found it), and every map, the node grid and
  the tracer read the sum. 17,328 parameters (0.6 % of the network). Nothing else changes: losses, labels, thresholds, decode.
- Differentiable from the state's read to the graph; the gradient ends at the state, as it ends at the features (both are frozen inputs).
- Data: the reads are made once for the TRAIN and VAL rows (float16, <data>/b123/feats/carried_v1_g90/, 7.4 GB) and travel behind the features in one tensor
  (a pixel shuffle, 49 channels). The checkpoint names its state (`b_args['carried']`); another one is refused.
- `carried` 0 (default): the old network, bit for bit.

## Files
`net/prep/carried.py` the recursion, the stored reads, its self-test (`build`, `check`); `net/model/pyramid.py` the entrance.
`probe/gap_probe.*` where the TRAIN / VAL gap sits; `gap_aug.*` disturbed training features; `gap_past.*` two fixed past frames; `gap_state.*` how long the
state must remember. All on the CPU, diagnostics, no verdicts.
`probe/cpu_step.py` one training step off (606 gradients as on main, bit for bit) and on (the same loss and old gradients at the zero start); `probe/standin.py` the
predict step through the new input; `probe/state_off.py` whose gain it is, after the training.

## Design delta
- R1: the gradient ends at the state, as it ends at the frozen features; everything from the state's read to the graph trains.
- R2: on HELPS (and after the control named in the note) it reads "the past as a recursive mean of the features, E499"; on anything else E499 joins its list of
  what was tried. "Not in the chain: ... a past state" changes only at an adoption by the owner.
- R3: one convolution (17,328 parameters) and one warp a frame; the added ms is measured apart.
`DESIGN.md` changes only at an adoption.

## Seed 0 (2026-12-23, VAL, 873 frames, `research compare` against E489.tracer_s0, a diagnostic)
Topology F1 0.8277 against 0.8031 (+0.0246, +0.0135 .. +0.0342), junction F1 0.6186 / 0.5604, lanes found 0.8090 / 0.7706, F1@1.0 0.9088 / 0.8868, dup_frac 0.0087 /
0.0076, vert100_dp 12.19 / 12.81: no guard broken. The seed line (0.8081) is met: seed 1 is added to `seeds`. Whose gain it is: `probe/state_off_s0.txt`.

Whose gain (`probe/state_off.py`, the same 873 frames through both networks on the GPU; `probe/state_off_s0.txt`), topology F1 by the state's age in keyframes:

| read | all 873 | age 0-1 (44) | age 2-5 (88) | age 6+ (741) |
|---|---|---|---|---|
| `base` (E489.tracer_s0) | 0.8031 | 0.7992 | 0.8165 | 0.8017 |
| `carried`, its state | 0.8277 | 0.7865 | 0.8294 | 0.8302 |
| ... built without the car's motion | 0.5988 | 0.6960 | 0.5652 | 0.5960 |
| ... of another scene | 0.1552 | 0.1631 | 0.1447 | 0.1560 |
| ... empty | 0.7878 | 0.7783 | 0.7980 | 0.7871 |

Age 6+: `carried` - `base` +0.0285 (+0.0158 .. +0.0401), state - still +0.234 (+0.178 .. +0.283), state - other +0.674 (+0.633 .. +0.712): on this seed the note's
condition for "the gain is the memory's" is met. It grows with the age and is not there in a scene's first second (-0.013, 44 frames, the interval holds 0). `still`
and `other` are far from what the network was trained on: they say that it leans on the place of the past, not how much a small pose error costs.
What R2 asks for: topology recall 0.7969 against 0.7665, lanes found 0.8088 / 0.7708, ground-truth nodes with a valid token near 0.9034 / 0.8902: all three rise.
A restart (an empty state) costs 0.040 (0.028 .. 0.051) and reads 0.015 below `base`: the network leans on its memory; a drop-out of the state in training is
not tried. One seed; the label waits for seed 1.

The tracer's graph of the same network (`road_eval --decode marks`, `road_score` against the run's own lane graph; `probe/tracer_s0_score.log`; beside a training, its
times are no measure): topology F1 0.8590, junction F1 0.6674, lanes found 0.8491, F1@0.5 0.7839, heading error 6.08 deg, dup_frac 0.0089. E489.tracer_s0's reads 0.8404 /
0.6494 (E492's card). Against the run's lane graph +0.031 (+0.018 .. +0.043) and +0.049 (+0.011 .. +0.082). A diagnostic.
Seed 1 (`probe/tracer_s1_score.log`): topology F1 0.8633, junction F1 0.6579, lanes found 0.8546, F1@0.5 0.7840, heading error 5.95 deg, dup_frac 0.0086; against the run's lane graph +0.038 (+0.026 .. +0.049)
and +0.063 (+0.029 .. +0.094). E489.tracer_s1's reads 0.8404 / 0.6404: the memory lifts the traced lines by 0.019 / 0.023 topology F1 and 0.018 / 0.018 junction F1.

How well the car must know its motion (`probe/pose_error.py`, `probe/pose_error_s0.txt`; the trained network, the state rebuilt with a wrong motion: every step from one keyframe to the next is wrong by
its own draw, the errors add up along the memory; one draw a level, VAL, a diagnostic):

| error of every step: share of the way, turn | topology F1 | against the right motion | against `base` |
|---|---|---|---|
| none (the state rebuilt: the stored one, bit for bit) | 0.8277 | | +0.0246 |
| 1 %, 0.05 deg | 0.8268 | -0.0009 (-0.0027 .. +0.0008) | +0.0237 (+0.0119 .. +0.0342) |
| 3 %, 0.2 deg | 0.8248 | -0.0029 (-0.0057 .. +0.0002) | +0.0217 (+0.0094 .. +0.0339) |
| 10 %, 0.5 deg | 0.7988 | -0.0289 (-0.0377 .. -0.0209) | -0.0043 (-0.0181 .. +0.0101) |
| the turn wrong by 0.2 deg in every step, the same way | 0.8087 | -0.0190 (-0.0335 .. -0.0084) | +0.0056 (-0.0157 .. +0.0228) |

Random errors of an ordinary odometry cost next to nothing; a turn rate that is off by 0.4 deg/s all the time takes most of the gain, errors of 10 % and 0.5 deg all of it. The network never saw a wrong
motion in training; training with such errors is not tried.

E490's open-end layer on this network, no training (E501's `probe/read_net.py`, `read_memory_s0.txt`): junction F1 0.6601 against 0.6188 (+0.041, +0.031 .. +0.054) at the same topology F1 0.8277.
On seed 1 (`read_memory_s1.txt`): 0.6501 against 0.5950 (+0.055, +0.041 .. +0.071), topology F1 0.8253 against 0.8249. Memory and layer against the base with the layer: junction F1 +0.053 (+0.020 .. +0.086) and
+0.048 (+0.027 .. +0.069), topology F1 +0.024 on both.

A memory that weighs a look by the distance it was taken from (`probe/gap_near.py`, `gap_near.txt`; the small probe on the frozen features, 3 seeds, CPU): AP of the 2 m lane cells on VAL 0.8291 with the
plain mean, 0.8311 / 0.8304 with near looks counting more (20 m / 10 m), 0.8306 with a memory of 15 s besides; on other TRAIN scenes the sign changes from seed to seed. The state itself was worth +0.015 on
this probe. Not worth a training; the plain mean stays.

## Both seeds (2026-12-23, VAL, 873 frames, `research judge`: KEEP)
| | `base` s0 / s1 | `carried` s0 / s1 | pooled |
|---|---|---|---|
| topology F1 | 0.8031 / 0.8017 | 0.8277 / 0.8251 | +0.0240 (+0.0153 .. +0.0318) |
| junction F1 | 0.5604 / 0.5553 | 0.6186 / 0.5951 | +0.049 |
| lanes found | 0.7706 / 0.7734 | 0.8090 / 0.8071 | +0.036 |

Seed 1 alone +0.0234 (+0.0156 .. +0.0307). No guard broken. By the note: **HELPS**. The trained control with the present frame in the state's place is E500, before R2 changes.

Whose gain on seed 1 (`probe/state_off_s1.txt`), topology F1: `base` 0.8016, the state 0.8249, without the car's motion 0.5955, of another scene 0.1587, empty 0.7872 (seed 0: 0.7878). Age 6+:
`carried` - `base` +0.0258 (+0.0160 .. +0.0353), state - still +0.234 (+0.175 .. +0.286), state - other +0.665 (+0.623 .. +0.705). With seed 0 the note's condition is met on both seeds: **THE GAIN IS THE
MEMORY'S**. By age: -0.002 (0-1 keyframes), +0.017 (+0.005 .. +0.027; 2-5), +0.026 (6+). What R2 asks for rises here too: topology recall 0.7895 / 0.7643, lanes found 0.8070 / 0.7735, ground-truth nodes with a
valid token near 0.9002 / 0.8875. An empty state costs 0.038 and reads 0.014 below `base`: the same dependence as on seed 0, the question of E502.

### A start without a past: the present frame is the first look (no training)
A training with empty states (a share of the items) was planned and withdrawn: a rule of the read does it. Where the state knows nothing (W <= W_MIN), it reads as if it had seen the present frame ONCE:
M = the present features at 1 m, C = 0.1, what the second frame of a parked car has. `probe/state_off.py --rows ...`: `look` = no past anywhere, `filled` = the state as it is with this rule for its empty places.
The rule and its weight were fixed on every second frame of seed 0 (`start_s0_half.txt`), then read on all frames of seed 1 (`start_s1.txt`); topology F1:

| read | seed 0, 437 frames | seed 1, 873 frames |
|---|---|---|
| `base` | 0.8028 | 0.8016 |
| empty state, zeros (today) | 0.7861 | 0.7872 |
| empty state, the rule (`look`) | 0.8009; - `base` -0.002 (-0.012 .. +0.009) | 0.8025; - `base` +0.001 (-0.003 .. +0.004) |
| the state, zeros where nothing is known (today) | 0.8264 | 0.8249 |
| the state, the rule (`filled`) | 0.8273; +0.001 (-0.000 .. +0.002) | 0.8251; +0.000 (-0.001 .. +0.001) |

The price of a restart is gone and a full state loses nothing. The weight 1 (`parked`) reads the same as 0.1. Not all of it is even: at 2-5 keyframes of seed 1 (88 frames) the rule costs 0.005 (0.000 .. 0.010).
It belongs into `carried.read` when the state is merged (one line, a new VERSION; the stored states stay: the rule needs only the read and the present frame). A diagnostic, VAL.

**Logs (D247, 2026-12-28).** The `.log` outputs that were below `probe/` are out of git: 4 files, unchanged and under the same names, in
`<runs>/lane_center/_kept/E499/`.
