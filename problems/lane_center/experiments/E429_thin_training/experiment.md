# E429 stage 2 trained with random thinning of the tokens

The card is the json block below: `research check <problem> E429` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E429",
 "title": "stage 2 trained with random thinning of the tokens",
 "question": "on VAL: does the champion's stage 2, trained with the tokens thinned at a random spacing (0 - 3 m) in every step and the labels bridged over the removed ones, deliver a graph at least as good as the same stage 2 without thinning, with all tokens present?",
 "hypothesis": "the head learned to wire neighbours about 2 m apart, so any sparser token set breaks its chains (TRAIN: a hard 1.9 m thinning before the head lost 0.044 lanes found); trained on random spacings it wires any spacing; with all tokens present the graph stays about the same, and the gain shows once tokens are thinned (E430)",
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
A sparser set of tokens would remove duplicates and false forks (TRAIN: thinning before the head raised junction F1 by up to 0.13), but the
head wires only the spacing it saw. Random thinning in training is the cheapest way to a head that wires any spacing; the old `token_drop`
(removed D117) dropped the targets with the token instead of bridging them. Here the labels are made of the kept tokens
(`lane_tokcache.label_frame` -> `lane_tok_data.sub_table`: a ground-truth link through an uncovered node goes to the next covered one).

## The augmentation (`net/model/qthin.random_thin`, only in training)
Per step and frame a spacing r ~ U(0, 3) m; in the order existence + U(0, 1) a token is dropped when a kept token of its direction (cosine >
0.5) lies within the ellipse r along and min(r, 1.5) m sideways. Seeded by (head seed, step, frame). The delivered path is unchanged.

## Plan
- Checks: `test_lane_net` (thinning), `test_jlive_train` (two steps with the options, the draw per step, mutants), `test_lane_train`.
- Runs: stage 2 of both seeds and arms, predict, evaluate; at most two at a time. TEST is not touched.

## What is read
First the check: `retrain` stage-2 weights equal the champion's `e372_s4_s{seed}` bit for bit (script); if not, `thin` is compared with
`retrain` all the same (both are this commit's), and the difference to the champion is reported. Then the standard rule on topo F1 with the
guards. Reported: junction F1 / P / R, lanes found, vertices, the training's link likelihood.

## Prediction and what would refute it
VAL `thin` against `retrain`: topo F1 within +-0.005. Refuted: topo F1 lower by more than 0.010 (the head lost the dense wiring).

## Design delta
R6: stage 2 of the recipe would thin the tokens at random during training. No change of the delivered path.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
