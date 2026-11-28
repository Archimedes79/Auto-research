# E431 stage 2 trained with a reachability loss through junctions

The card is the json block below: `research check <problem> E431` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E431",
 "title": "stage 2 trained with a reachability loss through junctions",
 "question": "on VAL: does the champion's stage 2, trained with an added loss on which junction exits each entry reaches along the predicted links, deliver a better graph than the same stage 2 without it?",
 "hypothesis": "the per-source successor likelihood scores single links; at junctions the errors are chains (a wrong turn, a lost exit: TRAIN perfect wiring would give junction F1 0.94 against 0.39); a loss on the probability that each true entry reaches each true exit, and no false one, teaches whole paths and raises junction F1 and topo F1",
 "prediction": 0.01,
 "kind": "compare",
 "control": "snap",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "snap": {"from": "E428.snap", "note": "the champion with the output snap: stage 2 without the loss (E429.retrain repeats it on this commit)"},
  "reach": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "output_snap": "map", "reach_weight": 0.02}}, "note": "weight 0.02: the loss's gradient about 0.4 x the head loss's at the champion (TRAIN, 96 frames)"},
  "reach5": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "output_snap": "map", "reach_weight": 0.1}}, "note": "weight 0.1: the loss's gradient about 2 x the head loss's"}
 },
 "rule": {},
 "kill": [],
 "note": "step 4 of the chain the owner asked for on 2026-11-28 ('Mach alles'); the weight is not selected on VAL: both weights are reported, an arm counts only if the standard rule says so for it; no adoption without the owner"
}
```

## The loss (`net/loss/reach.py`)
Per frame the entries are the tokens labelled entry, the exits those labelled exit; an exit's group is its token and the tokens within 1.5 m
that the labels accept as the same successor. The truth walks the label links from an entry to the first exit group. The prediction walks the
head's link probabilities (both classes) for 24 steps, the mass reaching an exit group is absorbed: R[entry, exit]. Loss: for every exit the
truth reaches, -log(1 - product over its true entries of (1 - R)); for every pair the truth does not connect, -log(1 - R); the two means
added. On the champion (TRAIN, 96 frames, seed 0): loss 0.89, mean R of the true exits 0.65, of the false pairs 0.010, 19 exits per batch.

## Plan
- Checks: `test_jlive_train` (the loss by hand with its gradient, two training steps), `test_lane_train`.
- Runs: stage 2 of both seeds and weights, predict, evaluate; at most two at a time. TEST is not touched.

## Prediction and what would refute it
VAL against `snap`: topo F1 +0.01, junction F1 +0.05 for the better weight. Refuted: neither weight raises junction F1 by 0.01 on both seeds.

## Design delta
Losses: a path loss through junctions beside the token likelihood (R1: the loss reaches the head and B''s node head).

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
