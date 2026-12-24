# E500 The memory's control: the present frame in the place of the carried state

The card is the json block below: `research check <problem> E500` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** D241 (the owner in the master chat, 2026-12-23: the choice of the approach is the agents', the GPU busy through the night). E499's card asks
for this run: "BEFORE A HELPS CHANGES R2: one trained control with the same switch and the present frame in the state's place (the same parameters, no past)".

```json card
{
 "id": "E500",
 "title": "The memory's control: the present frame in the place of the carried state",
 "question": "on VAL: how much of E499.carried's gain over E489.tracer is there when the same entrance (one zero-initialised convolution, 17,328 parameters, into the 1 m stem) reads the PRESENT frame's own features at 1 m with the weight 1 everywhere, instead of the earlier frames'?",
 "hypothesis": "nothing of it: the present frame is the network's input already, and a second look at it through one convolution adds no information. E499's reads on the trained network (`E499_carried_state/probe/state_off_s0.txt`: the state built without the car's motion, of another scene, empty) say that the network leans on the moved past; they do not say what the same parameters bring without a past, because the network was not trained that way",
 "prediction": 0.0,
 "kind": "compare",
 "control": "base",
 "seeds": [0],
 "steps": [
  "stage2",
  "predict",
  "evaluate"
 ],
 "arms": {
  "base": {
   "from": "E489.tracer",
   "note": "E499's control: base v2 with the tracer's loss in its run, as stored; topo F1 0.8031 / 0.8017, junction F1 0.5604 / 0.5553"
  },
  "present": {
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
     "carried": 2
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "E499.carried's settings with `carried` 2 for 1: the entrance reads the present frame"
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
 "note": "READING, written before the numbers. The numbers that decide are not the judge's alone: D = topology F1 of E499.carried minus E500.present, G = topology F1 of E500.present minus `base`, each on the same 873 VAL frames with the paired scene bootstrap (`research compare`). ON ONE SEED only one label can be given: THE MEMORY'S = D at least 0.015 with its 95 % interval above 0 for `present_s0` against E499.carried_s0 AND against E499.carried_s1 (seed 0 of E499 had to pass a seed line, so it alone would flatter D) AND G below 0.005 on seed 0: E499's gain needs the past, the condition of E499's card before a change of R2 is met. ANYTHING ELSE asks for seed 1, and the label is read pooled over the two seeds, seed against seed: THE MEMORY'S = D at least 0.015 with its interval above 0 AND G below 0.005; BOTH = D at least 0.010 with its interval above 0 AND G at least 0.010 with its interval above 0: the past helps and so does the second look, the memory's effect is quoted as D, not as E499's gain over `base`, and R2's condition is met with that number; THE ENTRANCE'S = D below 0.010 AND G at least 0.010 with its interval above 0: the second look helps, not the past; R2 stays, E499's state goes, the present frame's entrance is the simpler network to keep; NOT SEPARATED = anything else: R2 stays, the owner is told that the source of the gain is open. Noise: the two seeds of one recipe differ by 0.0014 (E489.tracer) to 0.0060 (E489.step). Beside it, no label: topology F1 by the state's age in keyframes (0-1, 2-5, 6 and more) for `present`, `base` and E499.carried (`state_off.py E500.present_s0` and `state_off_s0.txt`; its rows `still` and `other` feed this network a past it never saw and are ignored), junction F1 of the three. COST: this arm has no state and no pose; its ms is `base`'s plus one convolution. START: only if E499 closes as HELPS on two seeds; otherwise there is no gain to explain and the card is withdrawn. It is a control: no champion candidate unless THE ENTRANCE'S. TEST is not touched; no file of states is read"
}
```

## The change
`--carried 2` (`net/prep/carried.py`, `Present`): behind the 39 features of an item stand the same 39 features at 1 m (the mean of 2 x 2 cells, what the recursion adds
to its state) and a weight of 1, packed as the carried state is. The pyramid, the entrance, its zero start, the losses and the decode are E499's; the file of states
is not opened. The checkpoint names it (`b_args['carried']` = `present_v1`), so whatever reads the run feeds it the same way.

The weight is 1, as the state's is where a place was seen for a long time; with a constant channel the entrance has one bias more, nothing else.

## Files
`net/prep/carried.py` (`Present`, `store`), `training/train/jlive_train.py` (the option's third value). Tests: `test_qgraph.carried_state`, `test_jlive_train`,
`test_lane_train`.

## After it
The option's value 2 goes when this card closes, whatever it says, unless the label is THE ENTRANCE'S (D176).

## The run
Seed 0 started 2026-12-23 19:57. It stopped at 21:14, step 7689: a loader worker got ENOMEM on a read over the Windows drive (`page allocation failure: order:4`, the fourth of the day; 10 GB were free, in
small pieces), while a light job of the master chat read its frames beside it. Resumed at 21:20 from the checkpoint of step 7500 (`research resume --failed`): another batch order from there on, the
same recipe. The card compares scores, not steps, so the reading stands.

## Seed 0: THE MEMORY'S (2026-12-23, 23:32)
VAL, 873 frames, 22 scenes, paired scene bootstrap (`research compare`, stored in `probe/`):

| network (seed 0) | topology F1 | junction F1 |
|---|---|---|
| `base` (E489.tracer) | 0.8031 | 0.5604 |
| `present` (this card) | 0.8053 | 0.5447 |
| E499.carried | 0.8277 | 0.6186 |

- G = `present` - `base` = +0.0022 (-0.0031 .. +0.0085): below 0.005, as the label asks.
- D = E499.carried - `present` = +0.0224 (+0.0104 .. +0.0330) for its seed 0 and +0.0197 (+0.0097 .. +0.0281) for its seed 1: both above 0.015, both intervals above 0.

Both conditions of the one-seed label hold, so by the card no seed 1 is asked for. The prediction was 0.0.

## Conclusion
The same entrance with the same 17,328 parameters brings nothing when it reads the present frame once more. E499's gain needs the past: E499's condition before a change of R2 is met, and E502 may start.

What it does not say: it is one seed, and G's interval reaches to +0.0085, so a small share of the entrance is not excluded. The junction F1 of `present` is 0.016 below `base`'s; that is within the scene noise
of this measure and no finding.

By the state's age (`probe/state_age_s0.txt`), topology F1, `present` - `base`: +0.011 (-0.008 .. +0.032) at 0-1 keyframes, +0.002 (-0.010 .. +0.014) at 2-5, +0.002 (-0.004 .. +0.007) at 6+. Flat, as it
must be for a state without a past; E499's gain grows with the age (+0.026 at 6+).

**Open:** the option's value 2 goes from the code at the merge (D176).

## Where the code is (2026-12-24)
The control's option (`--carried 2`, `present_v1`) went from the code before the merge (D176): the tag `lane_center/E500` keeps it, and E500.present is read with that tag's code. The CPU check of the control's
start is kept beside this card: `probe/cpu_off.json` and `probe/cpu_present.json` (`E499 probe/cpu_step.py`): the same loss on both steps, the 303 gradients of before equal, only the two tensors of the entrance new.
