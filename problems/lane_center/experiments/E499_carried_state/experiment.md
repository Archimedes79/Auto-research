# E499 The carried state: what the earlier frames said about every place, moved with the car, enters the pyramid at its 1 m stem

The card is the json block below: `research check <problem> E499` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** D241 (the owner in the master chat, 2026-12-23: end-to-end differentiable, simple, elegant; the GPU busy through the night). The choice of
this approach is the agent's. **Rule R2** (one frame and one radar scan per step, the past only as a recursive state at feature level; the owner's D91) is kept as
it is written. It lists the state as tried without gain (E354, E368, E387) and re-opens it for "a new mechanism for the nodes the single frame misses": the new
fact is the length of the memory (the hypothesis below), the new place is the network's entrance.

```json card
{
 "id": "E499",
 "title": "The carried state: what the earlier frames said about every place, moved with the car, enters the pyramid at its 1 m stem",
 "question": "on VAL: does the lane graph of base v2 with the tracer in its run (E489.tracer) get better when its pyramid also reads a recursive state of the camera + radar features of the EARLIER frames (a running mean per place, about 5 s long, moved with the car, one zero-initialised convolution into the 1 m stem)?",
 "hypothesis": "the network is as good on unseen TRAIN scenes as on its own ones, and weaker on VAL: what is missing is in the frozen features of the one frame, and six disturbances of the training features did not help (`probe/gap_probe.txt`, `gap_aug.txt`). Earlier frames saw the same places from nearer and past other cars. A small probe on the frozen features (AP of the 2 m lane cells, 220 VAL frames of 22 scenes, two seeds) reads 0.807 / 0.805 from the present frame, 0.811 / 0.806 with the previous keyframe alone, 0.822 / 0.816 with a memory of 1.5 s and 0.822 / 0.820 with one of 5 s; on 12 other TRAIN scenes +0.008 (`probe/gap_state.txt`). So the length of the memory is what counts, and one keyframe back gives next to nothing: the earlier attempts read the previous keyframe or its tokens, late in the network (E354 +0.004, E368 / E387 at most +0.005).",
 "prediction": 0.01,
 "kind": "compare",
 "control": "base",
 "seeds": [
  0
 ],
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
 "note": "READING, written before the numbers; the judge's verdict on topology F1 stands beside it. `carried` against `base`, seed against seed and pooled, paired scene bootstrap of topology F1 and junction F1: HELPS = topology F1 pooled at least 0.010 higher with its 95 % interval above 0 AND higher on each seed AND no guard of the problem broken; SMALL GAIN = topology F1 pooled 0.005 to 0.010 higher, higher on each seed, no guard broken (kept as an option, no base of further work); NO GAIN = anything else. MECHANISM, on the trained network, no training (`probe/state_off.py`), no label of its own: (a) the same network with the state EMPTY, and with the state of ANOTHER scene: how much of the result hangs on the state, and what a restart of the system costs; (b) the gain per age of the state: the first two frames of a scene (no or little past) should gain nothing, the frames from 3 s on the most; (c) the gain by distance and by side: behind and beside the car, where the past saw better, against far ahead, which nobody saw yet; (d) the tracer's graph against E489.tracer's. If (b) shows no slope, the gain is not the memory's (more parameters: 17,328), whatever its size. WHAT THE STATE IS NOT: no window of frames and no second image in the step (D91: one camera frame and one radar scan per step, the past only recursively at feature level); no ground truth and no later frame enters it; it is not trained (the features are frozen; the network learns only how to read it). LIMITS: the poses are the localisation of nuScenes, better than odometry over 5 s would be a problem only for the length of the memory, and a drift test follows a HELPS; standing scenes gain less by nature; the step costs one warp of 40 channels at 1 m, measured in a quiet window. SEEDS: the card starts with seed 0; seed 1 is added to `seeds` and started unless seed 0 has topology F1 below 0.8031, `base`'s own (then HELPS would need +0.02 of the second seed alone); without it the card closes as NO GAIN ON ONE SEED. VAL was read often and 22 scenes make the bootstrap narrow; the probe read 220 of the 873 frames. TEST is not touched: the stored states hold TRAIN and VAL rows only; no champion change without the owner"
}
```

## The change
Today the network sees the 39 features (camera + radar, frozen) of the present frame. New: a state S, W per 1 m cell, recursive, without a parameter
(`net/prep/carried.py`): S(t) = move(0.9 S(t-1) + x(t-1)), W(t) = move(0.9 W(t-1) + 1), move = the car's motion between the two keyframes, bilinear, nothing from
outside the window. Read as the weighted mean M = S / W and the weight W: 40 channels at 1 m. The present frame is not in it.
- Entrance: s = stem(x) + conv3x3([M, W]), the convolution zero at its start: at step 0 the network is E489.tracer's own start, and every map, the node grid and
  the tracer read the sum. 17,328 parameters (0.6 % of the network). Nothing else changes: losses, labels, thresholds, decode.
- Differentiable from the state's read to the graph; the gradient ends at the state, as it ends at the features (both are frozen inputs).
- Data: the reads are made once for the TRAIN and VAL rows (float16, <data>/b123/feats/carried_v1_g90/, 7.4 GB) and travel behind the features in one tensor
  (a pixel shuffle, 49 channels). The checkpoint names its state (`b_args['carried']`); another one is refused.
- `carried` 0 (default): the old network, bit for bit.

## Files
`net/prep/carried.py` the recursion, the stored reads, its self-test (`build`, `check`); `net/model/pyramid.py` the entrance.
`probe/gap_probe.*` where the TRAIN / VAL gap sits; `gap_aug.*` disturbed training features; `gap_past.*` two fixed past frames; `gap_state.*` how long the
state must remember. All on the CPU, diagnostics, no verdicts.
