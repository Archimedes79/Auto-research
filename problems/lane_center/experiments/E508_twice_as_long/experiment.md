# E508 The additional drives with twice the steps

The card is the json block below: `research check <problem> E508` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E508",
 "title": "The additional drives with twice the steps",
 "question": "E506 trained the memory network on twice as many frames with the steps of the smaller set: every frame seen half as often, the nodes on TRAIN 0.086 m off in place of 0.069, a tie on VAL (seed 0). Does it put its nodes nearer to the lane on VAL than today's network when it sees every frame as often as that one did (40,000 steps)?",
 "hypothesis": "On VAL E506's arm gained 0.046 F1@0.5 where only an additional drive passes (147 frames) and lost 0.020 (-0.041 .. -0.001) where only a TRAIN drive passes (308 frames), whose roads it saw half as often. If the passes bring that loss back and the gain stays, the whole of VAL reads about +0.011 F1@0.5: BELOW the gate of 0.015, so a missed gate is the expected outcome, a passed one the news. Topology F1 has no such loss to win back (+0.001 on those frames): about +0.008 as in E506. The split by roads was made after E506's reading, on one seed. AGAINST IT: the loss on TRAIN's roads may be roads learned by heart that fade among others; the control's node gate on VAL is flat from 9.5 passes on; the miss on `holland` was not shown to improve in E506 (+0.0025 m, -0.0065 .. +0.0176); a third of the added frames are rain, which VAL has none of",
 "prediction": 0.008,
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
   "from": "E503.start",
   "note": "the control of E506: E499.carried's weights (TRAIN, 20,000 steps, 19 passes) with the start rule, without the open-end layer"
  },
  "more40": {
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
     "output_snap": "map",
     "more": "train183",
     "steps": 40000
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "E506.more with 40,000 steps (20 passes over the 15,761 frames): one switch against E506.more, `steps`. The cosine and its warm-up of 5 % stretch with it. The tracer's start (6,000) and ramp (2,000) stay, so its loss acts for 85 % of the steps in place of 70 % and enters near the peak of the lr; its roll-out grows with the length (about 8,040 / 11,100 / 16,200 in place of 6,900 / 8,100 / 10,200)"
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
  },
  {
   "metric": "b_dir",
   "after_step": 8000,
   "above": 0.3
  }
 ],
 "note": "START: E506's rule (its card, UNDERTRAINED) asks for this length; its seed 1 runs first, and this card starts when UNDERTRAINED holds on both seeds pooled (the median miss on every 40th TRAIN frame above 0.084 m, the miss on `holland` and on VAL lower by less than 0.005 m). Seed 0 is 0.002 m above that bar and a neutral switch moved the miss by 0.004, so noise can decide it; it decides what the night is spent on, not the reading. If it fails, this card is not started, and the split by roads (made after the reading) is no reason to start it anyway. THE PAIR IN TWO CARDS: E506 asks for `more` and the control, both at 40,000 steps. The arm runs first, against the control we have, because drives that do not better today's network are of no use on VAL whatever a longer control does; the control of the same length is the next card, with this run as its arm, and only when the gate is passed. READING, written before any number, by E506's readers (`probe/roads.py score` / `read`, `probe/parts.py`), as the runs deliver; the judge's verdict on topology F1 stands beside it (on one seed it can say TIE or INCONCLUSIVE, no KEEP). GATE: F1@0.5 on the 873 VAL frames at least 0.015 higher than `memory` with its interval above 0. MISSED: the additional drives do not better today's network on VAL, and by E506's rule the scenes are closed as a means to that, for this network. It does not say that they would not help against a control of the same length: that comparison is given up with it. What they do in rain is a question of its own, for the owner. PASSED: the card of the pair (control `memory40`, TRAIN alone at 40,000 steps, about 6.5 h; arm this run) asks E506's closing question: F1@0.5 at least 0.015 above the control of the same length with its interval above 0. This run was then chosen on the same 873 frames: seed twins move F1@0.5 by at most 0.004, so the choice can flatter it by a few thousandths; seed 1 of both is therefore also read alone, with its own sign and size, before anything is adopted. GUARD: junction F1 more than 0.010 lower is a question for the owner with the noise beside it (the control's seeds differ by 0.022), as in E506. REPORTED without a bar: `holland`, `rain`, TRAIN and the additional training frames, more40 against E506.more_s0 (what the steps alone do to the same drives), VAL by whose roads, the miss on TRAIN (back at 0.069 m?), `resumed_at` (a resume draws the batches in a new order). RAIN: if F1@0.5 on `rain` is more than 0.03 below E506.more_s0's, the longer training forgets there, and that is said beside the gate. NOT READ: TEST; the 39 official validation scenes. No word on new roads from this card alone: two seeds of one recipe differ on `holland` by 0.02 in F1@0.5 and 0.05 in topology F1."
}
```

**Start authority:** D244 (the owner, 2026-12-25: "Yes, use them"); D241 (the order of the trainings is the agents'). E506's card asked for this length before its first number.
**Review** (`ar-critic`, 2026-12-26, before any run): revise; the changes are in: one arm a card (the judge compares with the control alone and closes no card with an arm not started), no KEEP and no door by topology F1
in the gate, the prediction from the parts, the tracer's clock, the choice on VAL named.

## What is known before it (E506, seed 0; `../E506_more_scenes/probe/read_s0.txt`)
- `more` at 20,000 steps against the control: a tie on VAL (topology F1 +0.008, F1@0.5 +0.004), +0.11 F1@0.5 on `rain`, +0.012 on `holland`, the miss on TRAIN 0.069 -> 0.086 m.
- Passes over the frames: control 19, `more` 10, `more40` 20.

**The start condition holds** (2026-12-26, 23:45, both seeds of E506 pooled, `../E506_more_scenes/probe/read_pooled.txt`): the miss on TRAIN 0.0862 m (0.0861 / 0.0864; the bar 0.084), on `holland` 0.0008 m lower and on VAL 0.0019 m lower (both
below 0.005). So this card starts, after the second teaching of E505 has left the GPU.
**What seed 1 changes in the expectation, said before the run:** the loss where only a TRAIN drive passes is smaller on both seeds together (F1@0.5 -0.008, -0.019 .. +0.003, in place of -0.020 on seed 0), so there is less to win back: with it gone and
the other three groups as they are, the whole of VAL reads +0.009 F1@0.5, further below the gate of 0.015 than the +0.011 written above. The gate, the rule and the prediction stay as they are. What the run still decides: whether the price on
the known roads (junction F1 -0.057 there, -0.105 .. -0.010) goes away with the passes. The owner needs that for the question whether the drives join TRAIN for the sake of rain.

## Design delta
- None in the network. If this card and the one after it say so, the recipe of later trainings: the larger set and 40,000 steps, about 6.5 h a run on this PC.

## Plan
No new code: `--steps` and `--more` exist. Budget: one run of 6.5 h; the readers about 10 minutes. The scratch of the readers: `_scratch/E508/`.

## Conclusion
Open.
