# E446 P1: the champion's two stages trained on the GT with its splits at the parting points

The card is the json block below: `research check <problem> E446` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E446",
 "title": "P1: the champion's two stages trained on the GT with its splits at the parting points",
 "question": "on VAL, against the score GT with its splits at the parting points: do the champion's stages trained on that GT (token cache, stage 1, stage 2) beat the same stages retrained on the GT as stored?",
 "hypothesis": "the split and merge nodes then sit where the lanes part, apart from the entry and exit nodes at the joint, so the type softmax and the wiring learn two events instead of one place with a priority: junction F1 rises far above the control's against the parted GT (the control places its junctions at the joint), topo F1 gains about 0.01, the lanes between the junctions are unchanged",
 "prediction": 0.01,
 "kind": "compare",
 "control": "retrain",
 "seeds": [0, 1],
 "steps": ["tokens", "stage1", "stage2", "predict", "evaluate"],
 "arms": {
  "retrain": {"set": {"tokens": {"enabled": 1}, "score_gt": "parting"}, "note": "the control: token cache of the stored B' with the stored GT's labels, stage 1 as the base config, stage 2 the champion's recipe on its own stage 1; scored against the parted score GT"},
  "parted": {"set": {"tokens": {"enabled": 1}, "gt_splits": "parting"}, "note": "the change: the same with the labels of the parted GT (token cache, stage 2's tables and centre lines); scored against the parted score GT"},
  "champ": {"from": "E445.champ", "note": "reference, no candidate: the champion of D182 scored against the parted score GT"}
 },
 "rule": {},
 "kill": [{"metric": "curve", "after_step": 500, "above": 0.8}, {"metric": "total", "after_step": 500, "above": 2.6}],
 "note": "D186 - D190 (the owner, 2026-12-01): P1 of PLAN_split_spline.md. The bar is smooth and approximately right (D188); the verdict is the standard rule on topo F1 with the guards, parted against retrain. Read and reported beside it: the champion on both GTs (E445), junction numbers, split / merge recall and precision within 3 m (delivered junction nodes and the parting of delivered curves: evaluation/split_eval.py, to be written before the conclusion), node types against the GT each arm learned, pictures. Gate before the training of `parted`: its tokens/*/meta.json hold gt_splits parting"
}
```

## Why
`PLAN_split_spline.md` P1. Scratch of 2026-12-01 (no record): against the parted GT the champion keeps its topo F1 (0.706, stored GT 0.702) and loses
its junction F1 (0.114, stored GT 0.316); with the GT's own links on the champion's tokens junction F1 would be 0.754, on the tokens the champion keeps
only 0.386: its node selection drops the nodes at the parting points. The pixel map's split heat answers the joint (recall within 2 m 0.48, 0.14 at
the parting points).

## Design delta
At an adoption only: a new rule R16 "a split or a merge lies where two branches are 0.5 m apart; entry and exit stay at the lane - connector joint
(D188)". R12: results against the parted score GT do not compare with earlier records; the parted score GT holds VAL only (a TEST evaluation would need
its TEST rows under a decision); the base config would make `gt_splits: parting` the GT of later experiments.

## Plan
- Code (committed before the start, `research tests lane_center --all` on the branch): `net/prep/lane_parting.py`, the switches `gt_splits` and
  `score_gt`, the evaluator's loader (D188 grant).
- Speed check of stage 1 and stage 2 before the start (D189).
- Runs: tokens, stage 1 (about 40 minutes a seed), stage 2 (about 25 minutes), predict, evaluate: about 75 minutes per seed and arm, 4 runs. TEST is
  not touched.

## Prediction and what would refute it
`parted` minus `retrain`, pooled: topo F1 +0.01; junction F1 +0.1 or more; F1@1.0 and lanes found not more than 0.01 below. Refuted: topo F1 below
-0.01, junction F1 less than +0.05, or a guard broken.

## Conclusion
No verdict. Stopped on 2026-12-01 before stage 2 (a shared GPU, then D195: no training before the ground truth is clean); its labels (the parting's
first form and today's table) are not the GT of D198. Superseded by E452; not to be resumed.
