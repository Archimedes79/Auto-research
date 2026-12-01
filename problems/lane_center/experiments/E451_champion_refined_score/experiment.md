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
`research judge` 2026-12-01 (measure, snapshot 9ec6f051): VAL 873 frames, 2 seeds; TEST not touched. **The hypothesis holds:** all 43 numbers of
each arm and seed equal E445's (parted copy bf069d768c99 / stored 5a92e34113f3, evaluator now e731a6ff80e4). Beside the record,
`evaluation/split_eval.py` repeats E445's split numbers: on the parted score GT the champion's junction nodes find 0.17 / 0.19 of the splits within
3 m (precision 0.06), the parting of its curves 0.23 / 0.25; on the stored GT 0.50 / 0.52 and 0.09 / 0.09. These are E452's references (forks with
every branch delivered, as in E445: 0.24 / 0.27 parted, 0.44 / 0.45 stored).
