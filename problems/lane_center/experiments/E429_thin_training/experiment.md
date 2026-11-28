# E429 stage 2 trained with random thinning of the tokens

The card is the json block below: `research check <problem> E429` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E429",
 "title": "stage 2 trained with random thinning of the tokens",
 "question": "on VAL, with all tokens present: does the champion's stage 2, trained with the tokens thinned at a random spacing (0 - 3 m) in every step (labels made on the table contracted to the nodes with a token), deliver a graph no worse than the same stage 2 without thinning? Whether it wires a thinned token set better is E430's question",
 "hypothesis": "random spacings in training do not take away the dense wiring: with all tokens present topo F1 stays within the band and lanes found and junction F1 within 0.01",
 "prediction": 0.0,
 "kind": "compare",
 "control": "retrain",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "retrain": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "output_snap": "map"}}, "note": "the champion's stage 2 on this commit with the output snap kept: the control, and the check that stage 2 repeats (its weights must be the champion's)"},
  "thin": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "output_snap": "map", "thin_max": 3.0}}, "note": "the same stage 2 with random thinning up to 3 m (3000 steps)"}
 },
 "rule": {},
 "kill": [],
 "note": "step 2 of the chain the owner asked for on 2026-11-28 ('Mach alles'); both arms deliver with the output snap of E428; no adoption without the owner"
}
```

## Why
A sparser set of tokens would remove duplicates and false forks (TRAIN, the champion with three soft wiring layers, a hard step before the
head at 1.75 m: junction F1 +0.13, lanes found -0.036), but the head wires only the spacing it saw (a hard 1.9 m step: lanes found -0.044).
Random thinning in training is the cheapest way to a head that wires any spacing; the old `token_drop` (removed D117) dropped the targets
with the token instead of bridging them. Here the table of every thinned step is first contracted to the nodes that have a token of their own
(`lane_live_data.assigned_tables`), then labelled (`lane_tokcache.label_frame`): a ground-truth link goes on to the next node with a token.
Without that contraction a node within reach of a token assigned elsewhere lost its link and the token before it learned a false end (found
by the critic; TRAIN, 601 frames: 3.1 % of the assigned tokens with a downstream node under thinning, 0.25 % unthinned).

## The augmentation (`net/model/qthin.random_thin`, only in training)
Per step and frame a spacing r ~ U(0, 3) m; in the order existence + U(0, 1) a token is dropped when a kept token of its direction (cosine >
0.5) lies within the ellipse r along and min(r, 1.5) m sideways. Seeded by (head seed, step, frame). The delivered path is unchanged.

## Plan
- Checks: `test_lane_net` (thinning), `test_jlive_train` (two steps with the options, the draw per step, mutants), `test_lane_train`.
- Runs: stage 2 of both seeds and arms, predict, evaluate; at most two at a time. TEST is not touched.

## What is read
First the check: `retrain` stage-2 weights equal the champion's `e372_s4_s{seed}` bit for bit (script); if not, `thin` is compared with
`retrain` all the same (both are this commit's), and the difference to the champion is reported. Then the standard rule on topo F1 with the
guards. Reported: junction F1 / P / R, lanes found, vertices, the training's link likelihood, and B''s node loss with its offset part of both
arms (the output snap moves the delivered positions and could hide damage to the node head). The output snap stays only if E428 does not
refute it.

## Prediction and what would refute it
VAL `thin` against `retrain`: topo F1 within +-0.005. Refuted: topo F1 lower by more than 0.010, or lanes found or junction F1 lower by more
than 0.01 (the head lost the dense wiring). The standard rule's verdict TIE alone does not confirm the hypothesis: these guards are read
beside it.

## Design delta
R6: stage 2 of the recipe would thin the tokens at random during training. No change of the delivered path.

## Conclusion
**Verdict** (`research judge`, 2026-11-28, `verdict.json`): `thin` **TIE** against `retrain`: topo F1 0.6851 -> 0.6762, -0.0089 [-0.0141,
-0.0033] (seeds -0.0056 / -0.0121); guards broken: junction F1, duplicates, vertices. The hypothesis is **refuted** (junction F1 down by
more than 0.01). VAL 873 frames in 22 scenes; nothing adopted.

- Means of the seeds, retrain -> thin: junction F1 0.249 -> 0.225 (precision 0.155 -> 0.135, recall 0.640 -> 0.683), duplicates 0.068 ->
  0.079, vertices per 100 m 21.56 -> 23.61, lanes found 0.721 -> 0.718, F1@0.5 0.685 -> 0.686. Times not compared (runs shared the GPU).
- Check: `retrain` stage-2 weights (head and B') equal the champion's `e372_s4_s{0,1}` bit for bit.
- Training (means of the last 1000 steps' logs, seeds 0 / 1): B''s offset loss 0.448 / 0.459 against retrain's 0.443 / 0.459 (no damage); the
  head's loss on its thinned tokens 0.523 / 0.504 against 0.372 / 0.368 (a harder task).
- Two runs hit GPU errors on the shared desktop card: `retrain_s1` at step 217, before any checkpoint (started again, weights equal to the
  champion's); `thin_s0` at step 2105, resumed from step 2000 (its batch order after that differs from an unbroken run).
- Learned: with all tokens present, the head trained on random spacings makes more duplicate branches. Whether it keeps lanes better once
  tokens are covered is E430's `thinnms` against `nms`.
