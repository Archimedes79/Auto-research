# E513 The lane losses alone: no helper maps, no second head

The card is the json block below: `research check <problem> E513` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E513",
 "title": "The lane losses alone: no helper maps, no second head",
 "question": "on VAL: does the champion's recipe need the losses that train things it does not deliver: the pixel maps (centre lines, events, lines, road) and the lane tracer's head?",
 "hypothesis": "Of the 3.77 that the total loss ends at (E499.carried_s0, step 20,000) 2.12 are the pixel maps and 1.23 the tracer's head: 89 % by size (not a share of the gradient), about 21 of 32 single terms. What the graph is made of (points, connections, curves on the lane) is 0.42. The tracer's loss brought the lanes +0.0007 on the network before the memory (E489 against E479). The pixel maps were stage 0's reason to be; in the one run (E467) nobody has asked for them. AGAINST IT: the node head reads three of the maps (centre line, road, and the six event maps with the splits and merges, `net/model/qnodes.py`); without their loss these are free features. If something is lost, it shows at the junctions first. They may also be a guide in the first thousand steps, when points and links say little about where a lane lies.",
 "prediction": -0.005,
 "kind": "compare",
 "control": "nosnap",
 "seeds": [
  0
 ],
 "steps": [
  "stage2",
  "predict",
  "evaluate"
 ],
 "arms": {
  "nosnap": {
   "from": "E510.nosnap",
   "note": "the champion's weights delivered without the map snap: the snap's map learns nothing without the pixel loss, so both arms go without it and the two losses are the only difference"
  },
  "lean": {
   "set": {
    "stage2": {
     "tracer_weight": 0.0,
     "pixel_weight": 0.0,
     "output_snap": null
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "the champion's recipe (base config: TRAIN, 20,000 steps) without the tracer's loss and without the pixel loss; delivered with the other four rules"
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
   "metric": "b_dir",
   "after_step": 8000,
   "above": 0.3
  }
 ],
 "note": "Runs after E510 (its `nosnap` is the control, measured on this code). Two losses go at once: a miss does not say which one was needed. READING below, written before the run."
}
```

**Start authority:** D241 (the order of the trainings is the agents'); the owner, 2026-12-27: "what about simplifying the network first?", "many losses, training steps, and rules in between".
**Review** (`ar-critic`, 2026-12-27, before any run): revise; in are: the control without the snap in place of a sentence that could argue a miss away, the third map, the junctions named, the road level as an open check, the roll-back, the
calm rule, the wider bar for seed 1, the design delta.

## Reading (written before the run)
- **Seed 1 starts** when seed 0 is at most 0.015 lower in topology F1 and at most 0.030 lower in junction F1 (one seed's junction F1 moves by about 0.02 between seed twins), no other guard broken.
- **HOLDS** (two seeds, the judge): TIE or better, no guard broken. Then the pixel loss, the tracer's loss and its head leave the lane recipe (D245), as one question to the owner together with E510's answer.
- **MISSED:** anything else. Then `tracer_weight` 0 alone is the next run (E489 says it is free), with the pixel loss in place.
- **CALM:** no logged row of `b_dir` above 0.03 after step 15,000 (the champion's seeds: at most 0.010). A run that is not calm, or with a roll-back (`rollbacks_at`; the guard reads the total loss, which is nine times smaller here and so
  relatively rougher), is repeated ONCE, with the guard off; the repeat is read whatever it does.
Beside it: junction precision and recall, the nodes' distance across the lane, sway (E504 `probe/sway.py`), seconds a step and memory (the champion's run: 0.59 s, 7.0 GB).
**Before the recipe changes:** the road-level output (D199) is a head trained on this network's frozen pyramid, which the pixel loss has shaped. It is trained once on the new pyramid and read by `road_eval` against the present one. The
tracer's head is also what the top-down path builds on: its code and its plan stay, only the lane recipe stops training it.
**What goes with the tracer's head:** it is no mere helper. The lines it traces on the memory network score higher than the delivered graph (a diagnostic, E499: topology F1 0.859 / 0.863 against 0.834 for the champion's best delivery on every
3rd frame, junction F1 0.667 / 0.658 against 0.657), at about twice the time (38 to 42 ms against 24 in the same protocol) and with a dozen thresholds of its own (seeds, stop, join, marks). Whether the delivered graph should be the lines is the
owner's open question. If they say yes, this card's result does not hold for that recipe: only the pixel loss could then go.

## Design delta (only with the owner's yes)
The losses' row loses stage 0's pixel loss and the tracer's; step 6 (map snap) goes; R6 loses "stage 0's pixel loss" and `output_snap`; R14's open point "the pixel maps still learn points" is closed, because nothing learns points any more.

## Conclusion
Open.
