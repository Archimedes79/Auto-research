# E451 the champion on the parted and the stored score GT, with this evaluator

The card is the json block below: `research check <problem> E451` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E451",
 "title": "the champion on the parted and the stored score GT, with this evaluator",
 "question": "on VAL: what does today's champion (E441.curves' networks) score against the parted score GT (E445's copy) and against the stored score GT with the evaluator of the commit E452 runs on?",
 "hypothesis": "the same score GT files and the same weights as E445, and an evaluator whose change since E445 touches only how a token cache is built: both arms repeat E445.champ and E445.joint to the last digit",
 "kind": "measure",
 "seeds": [0, 1],
 "steps": ["predict", "evaluate"],
 "arms": {
  "champ": {"set": {"import_weights": "runs/E441.curves_s{seed}", "score_gt": "parting"}, "note": "the champion's networks byte for byte, predicted now and scored against graph_gt_val_parting.pkl (E445's copy, bf069d768c99)"},
  "joint": {"set": {"import_weights": "runs/E441.curves_s{seed}"}, "note": "the same, scored against the stored graph_gt_val.pkl"}
 },
 "note": "D188 / D198 (the owner, 2026-12-01). The parted score GT stays E445's copy: a newer copy (p4, 39d4d181b2e2, kept beside as graph_gt_val_parting_p4.pkl) replaces it only on the owner's word (D195: a change of the evaluation is asked), and not while E452 runs. No metric, tolerance or guard changes. Read beside it: evaluation/split_eval.py on these runs, the split numbers E452 is compared with"
}
```

## Design delta
None: a measurement.

## Plan
- Runs: predict and evaluate of both arms and seeds, on the commit E452 starts on. TEST is not touched.

## Conclusion
After the runs.
