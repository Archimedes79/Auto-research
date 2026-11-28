# E431 stage 2 trained with a path loss through junctions

The card is the json block below: `research check <problem> E431` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E431",
 "title": "stage 2 trained with a path loss through junctions",
 "question": "on VAL: does the champion's stage 2, trained with an added loss on the paths from before each stop line to behind each junction exit, deliver a better graph than the same stage 2 without it?",
 "hypothesis": "the successor likelihood scores single links; a loss on whole paths through junctions weights the weakest link of a connected path and punishes the probability that leaks to an unconnected exit, which raises junction F1 and lanes found a little",
 "prediction": 0.003,
 "kind": "compare",
 "control": "retrain",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "retrain": {"from": "E429.retrain", "note": "the same stage 2 without the loss, on the trainer's commit"},
  "reach": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "output_snap": "map", "reach_weight": 0.03}}, "note": "the same stage 2 with the loss at weight 0.03: its gradient about half the head loss's at the champion (TRAIN)"}
 },
 "rule": {},
 "kill": [],
 "note": "step 4 of the chain the owner asked for on 2026-11-28 ('Mach alles'), in the form the critic's rejection of the first version asked for; the expected gain is small and the card says why; no adoption without the owner"
}
```

## The loss (`net/loss/reach.py`)
STOP / EXIT tokens are those whose ground-truth node carries the flag (also where it is a fork or a merge). Sources lie 2 label links before a
stop, targets 2 links behind an exit (with the tokens of the same node), so the junction's fork and merge lie inside the paths. The truth walks
the label links; the prediction walks the head's links (both classes, a row's sum capped at 1) for 24 steps, the mass absorbed at the targets:
R[source, target]. Loss: mean -log R over the connected pairs + mean -log(1 - R) over the unconnected pairs of the frame.

## Why the expectation is small (said before the run)
Where a path does not branch, -log R is the sum of the link likelihoods the loss already has; the new information is the weighting by paths and
the penalty on the leak to unconnected exits, and the champion's unconnected pairs already get little mass. The first version of this card
(rejected) scored mostly single links.

## TRAIN (scratch)
Champion seed 0, 32 frames: loss 2.46; 24.8 connected pairs per frame, mean R of them 0.31 (the way through a junction is mostly lost
somewhere), of the unconnected pairs 0.004; gradient norm on the trained tensors 26.5 against the head loss's 1.64, so weight 0.03 gives
about half of it.

## Plan
- Checks: `test_jlive_train` (the loss by hand with its gradient and the normalisation, two training steps).
- Runs: stage 2 of both seeds, predict, evaluate; after E429.retrain. TEST is not touched.

## Prediction and what would refute it
VAL against `retrain`: topo F1 +0.003, junction F1 +0.01. Refuted: junction F1 not higher on both seeds.

## Design delta
Losses: a path loss through junctions beside the token likelihood (R1: it reaches the head and B''s node head).

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
