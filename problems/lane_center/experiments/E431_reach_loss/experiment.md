# E431 stage 2 trained with a path loss through junctions

The card is the json block below: `research check <problem> E431` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E431",
 "title": "stage 2 trained with a path loss through junctions",
 "question": "on VAL: does the champion's stage 2, trained with an added loss on the paths from before each stop line to behind each junction exit, deliver a better graph than the same stage 2 without it?",
 "hypothesis": "the successor likelihood scores single links, while the champion loses about two thirds of the probability on connected paths through junctions; a loss on those paths weights their weakest links and the leak to unconnected exits, which raises junction F1 and lanes found a little",
 "prediction": 0.003,
 "kind": "compare",
 "control": "retrain",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "retrain": {"from": "E429.retrain", "note": "the same stage 2 without the loss"},
  "reach": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "output_snap": "map", "reach_weight": 0.03}}, "note": "the same stage 2 with the loss at weight 0.03: its gradient about half the head loss's at the champion (TRAIN)"}
 },
 "rule": {},
 "kill": [],
 "note": "step 4 of the chain the owner asked for on 2026-11-28 ('Mach alles'), in the form two critic rounds asked for; the weight is set on TRAIN once; a gain inside the band is read as descriptive only (TIE = not adopted); no adoption without the owner"
}
```

## The loss (`net/loss/reach.py`)
The truth lives on the tokens that have a ground-truth node of their own (links contracted over nodes without a token). STOP / EXIT tokens are
those whose node carries the flag, also where it is a fork or a merge. Sources lie 2 links before a stop, targets 2 links after an exit, so the
junction's fork and merge lie inside the paths. Connected: over links the head may form; a pair connected only over a link outside the gate is
left out. The prediction is the soft reach r_i = 1 - prod_j (1 - p_ij r_j) towards each target, 24 rounds over the head's links (a pair's own
class), so a fork does not split it. Loss: mean -log R over the connected pairs + mean -log(1 - R) over the unconnected pairs of the frame.

## What the expectation rests on (said before the run)
Where a path does not branch, -log R is the sum of link likelihoods the loss already has; the new information is the weighting by paths and the
penalty on the leak to unconnected exits. The two earlier forms of this card were rejected or revised by the critic (they scored mostly single
links, tokens without a node, and split the probability at forks).

## TRAIN (scratch)
Champion seed 0, 32 frames on the CPU: loss 2.06; 23.4 connected pairs per frame, mean R of them 0.31, of the unconnected pairs 0.019; gradient
norm on the trained tensors 29.0 against the head loss's 1.64, so weight 0.03 gives about half of it.

## Plan
- Checks: `test_jlive_train` (the token graph, the truth with a cut link and a bridged node, the soft reach with a two-class fork, the gradient,
  two training steps).
- Runs: stage 2 of both seeds, predict, evaluate; after E429.retrain. TEST is not touched.

## Prediction and what would refute it
VAL against `retrain`: topo F1 +0.003, junction F1 +0.01. Refuted unless junction F1 is higher on both seeds.

## Design delta
Losses: a path loss through junctions beside the token likelihood (R1: it reaches the head and B''s node head).

## Conclusion
**Verdict** (`research judge`, 2026-11-28, `verdict.json`): `reach` **TIE** against `retrain`: topo F1 0.6851 -> 0.6811, -0.0041 [-0.0103,
+0.0030] (seeds -0.0025 / -0.0056); the duplicates guard broken. The prediction is **refuted**: junction F1 is not higher on both seeds
(0.246 / 0.245 against 0.252 / 0.247). VAL 873 frames in 22 scenes; nothing adopted.

- Means of the seeds, retrain -> reach: lanes found 0.721 -> 0.752 (+0.031, both seeds), junction recall 0.640 -> 0.759, precision 0.155 ->
  0.147, F1@0.5 0.685 -> 0.694, F1@1.0 0.855 -> 0.866, heading error 9.10 -> 10.02 deg, duplicates 0.068 -> 0.102, vertices 21.56 -> 21.87.
  Times not compared (runs shared the GPU).
- Training (means of the last 1000 steps' logs, seeds 0 / 1): mean R of the connected pairs 0.56 / 0.57 (champion on TRAIN 0.31), of the
  unconnected 0.037 / 0.034 (champion 0.019); head's likelihood 0.402 / 0.376 against 0.372 / 0.368.
- Run notes: `reach_s0` was stopped once (two of these trainings side by side filled the card and ran 4x slower) and resumed at step 755, and
  resumed once more after a GPU error; its batch order after step 755 differs from an unbroken run's.
- Learned: the loss teaches the paths (more true lanes, higher junction recall) and spends it on duplicate branches. The close-token step
  removes duplicates: the combination is E433, chosen after this VAL read.
