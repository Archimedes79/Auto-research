# E504 Smooth, stable and clean lanes by the loss

The card is the json block below: `research check <problem> E504` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E504",
 "title": "Smooth, stable and clean lanes by the loss",
 "question": "on VAL: does the memory network (E499) give lanes that sway less and point the right way when a wrong direction is paid in proportion to its angle (`dir`), and does it need the close-token step less as an afterthought when it is trained with that step inside its forward (`clean`), without losing the lane graph?",
 "hypothesis": "`dir`: today both direction terms (the node head's, and the one along the links' curves) are 1 - cos a. Its pull is sin a: at 4 deg it is 7 % of its largest, so a lane that sways about the true line pays next to nothing, and at 180 deg it is zero, so a heading that has turned round is hardly called back; on the raw vector of the node head it is divided by the vector's length as well (median 9 in the trained networks). The new form is the length of the difference of the two directions: its pull is the same at 5 and at 180 deg, and on the raw vector the length becomes the certainty. Expected: a lower heading error (E499.carried 6.74 / 6.84 deg, as `read_net.py` reads it), a smaller share of headings more than 90 deg off (0.0168 / 0.0170), the lane graph the same or slightly better (F1@0.5 first, because it asks for the exact place). NOT KNOWN: how much of the 6.8 deg is sway and how much is the place of the nodes; whether a mean-seeking loss was useful where the direction is open (E501's short trial on a broken network: the vector form left 0.0148 wrong against 0.0158 of 1 - cos after 300 steps, and a slightly larger median angle, 2.2 against 2.0 deg: no clear winner there, so this is one arm and not the known fix). `clean`: the close-token step is a hand-set rule put on the output; the network never sees what it does. With the step in the forward the head learns on the thinned tokens. Read three times without the memory, each time a little more topology F1 and a little less junction F1: E481 +0.014 and -0.010, E489 `step` +0.004 and -0.011, E493 `steprule` (with another label rule) +0.007 and -0.008. So `clean` is expected near `dir`, a little up on the first and down on the second; it is trained because the owner asks for the clean-up inside the network, and equal is enough for that. The open-end layer, which now cuts what costs junctions, did not exist in two of the three",
 "prediction": 0.003,
 "kind": "compare",
 "control": "memory",
 "seeds": [
  0
 ],
 "steps": [
  "stage2",
  "predict",
  "evaluate"
 ],
 "arms": {
  "memory": {
   "from": "E499.carried",
   "note": "the control: the memory network as stored; topo F1 0.8277 / 0.8251, junction F1 0.6186 / 0.5951, heading error 6.74 / 6.84 deg, share of headings more than 90 deg off 0.0168 / 0.0170"
  },
  "dir": {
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
     "carried": 1,
     "dir_loss": "chord"
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "E499.carried's settings plus one switch, `dir_loss` chord (both direction terms)"
  },
  "clean": {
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
     "carried": 1,
     "dir_loss": "chord",
     "token_nms": "dir14",
     "deliver_nms": null
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "`dir` with the close-token step in the training's forward instead of only at the delivery"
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
   "above": 1.0
  },
  {
   "metric": "gate_node_prec_2m",
   "after_step": 8000,
   "below": 0.5
  },
  {
   "metric": "gt_cov",
   "after_step": 8000,
   "below": 0.8
  },
  {
   "metric": "n_valid",
   "after_step": 12000,
   "below": 150
  },
  {
   "metric": "tr_t_curve",
   "after_step": 14000,
   "above": 2.0
  }
 ],
 "note": "READING, written before the numbers. The judge's verdict on topology F1 stands beside it (a TIE is expected and is no refutation). Against `memory`, seed against seed, paired scene bootstrap over the 22 VAL scenes. NOT LOST = topology F1 at most 0.005 lower and junction F1, with E490's open-end layer on both (`E501 probe/read_net.py`), at most 0.010 lower. SMOOTHER = heading error (the scorer, `read_net.py`, as delivered) at least 0.4 deg lower (the two seeds of a network lie 0.1 to 0.2 apart: 6.74 / 6.84, 7.77 / 7.92, 7.78 / 7.98). STABLE = the share of headings more than 90 deg off (`E501 probe/directions.py --step 4`) at most 0.013 (today 0.0168 / 0.0170), and in the training's log `b_dir` (the mean of 1 - cos in both forms) after step 14000 never above 0.05 for 500 steps on end. CLEAN, read on `clean` against `dir` = NOT LOST, and dup_frac not more than 0.002 higher. SEEDS: seed 0 of `dir`, then of `clean`; an arm whose seed 0 is NOT LOST gets seed 1 (`seeds` becomes [0, 1], nothing else changes), when neither is, the card ends at one seed. WHAT FOLLOWS, on both seeds: `dir` NOT LOST and (SMOOTHER or STABLE): `dir_loss` chord goes into the recipe of the next trainings and is proposed to the owner with the next champion. `clean` CLEAN: the step moves from the delivery into the network, the same way. Neither SMOOTHER nor STABLE: the loss form is not the cause; the next place to look is where the nodes stand (they get no position loss of their own). TIME: neither arm adds a layer or a step at run time (`clean` moves one), so no timing here."
}
```

**Start authority:** D243 (the owner, 2026-12-25: the unstable training, the clean-up and the smooth lines should "make it somehow into the network, maybe with a loss"); D241 (order and choice of trainings are the agents').
**Before the start:** `lane/memory-merge` is on main, E503 has read its times, the code review of the loss is accepted.

## The change
`--dir-loss chord` (default off: the old losses, bit for bit). One function, `loss_qgraph.chord`: the length of a difference of two directions, sqrt(d^2 + 0.05^2) - 0.05 (the rounding keeps the tip, below about 3 deg, from jittering).
- `loss_qgraph.node_loss`: 0.5 |raw - t| on the node head's raw direction vector, in place of 0.5 (1 - cos). At a sure place the vector becomes the unit direction, where two directions are open it becomes short.
- `curves.lane_cost`: DIR_W 2 sin(a / 2) at every sample of a link's curve, in place of DIR_W (1 - cos a): both reach 2 DIR_W at 180 deg; at 4 deg the old one costs 0.0012, the new one 0.018 (about 15 times).
- No layer, no parameter, no time per frame. The gradient reaches the same places as before.

What it costs at a small angle a (DIR_W = 0.5): 2 deg 0.0003 -> 0.0055; 4 deg 0.0012 -> 0.018; 8 deg 0.0049 -> 0.049; 60 deg 0.25 -> 0.48; 180 deg 1.0 -> 0.98.

## Design delta
- The node head's and the curves' direction terms: "the length of the difference of the two directions" in place of "1 - cos" (on WHAT FOLLOWS, with an adoption by the owner only).
- `clean`: step 3b (close tokens) "acts in the training as well".

## Plan
Code: done on `lane/smooth-loss` (losses, option, 6 mutants, the known values of the term). Before the start: the mutant suites of the changed files, a CPU step with the option off (E499.carried's step, bit for bit) and one with it on, 200 steps on the GPU.
Budget: about 3.3 h a run, two runs, four if both go on. The readers after each seed: `read_net.py`, `directions.py`, about 10 minutes.

## Conclusion
Open.
