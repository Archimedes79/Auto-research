# E445 the champion against the score GT with its splits at the parting points

The card is the json block below: `research check <problem> E445` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E445",
 "title": "the champion against the score GT with its splits at the parting points",
 "question": "on VAL: what does today's champion (E441.curves' networks) score against the score GT whose splits and merges lie where the branches are 0.5 m apart (D188), beside its score against the stored GT with the same evaluator?",
 "hypothesis": "the champion learned its junctions at the map's joint, a median 4.75 m from the parting points along the branches: against the parted GT its junction F1 (3 m) falls below 0.2 (0.316 / 0.309 against the stored GT); topo F1, F1@1.0 and lanes found stay within 0.02 of the stored-GT numbers, because the lanes move by at most 0.36 m",
 "kind": "measure",
 "seeds": [0, 1],
 "steps": ["predict", "evaluate"],
 "arms": {
  "champ": {"set": {"import_weights": "runs/E441.curves_s{seed}", "score_gt": "parting"}, "note": "the champion's networks byte for byte, predicted now and scored against graph_gt_val_parting.pkl"},
  "joint": {"set": {"import_weights": "runs/E441.curves_s{seed}"}, "note": "the same, scored against the stored graph_gt_val.pkl with this evaluator: reproduces the champion's record and pairs with champ"}
 },
 "note": "D188 / D190 (the owner, 2026-12-01). The parted score GT: net/prep/lane_parting.py val (VAL rows only, sha256 bf069d768c99), 4491 of 4792 junction points moved, 283 left (their parting lies beyond the window), 16 never part within 30 m, 2 at gaps of the map. No metric, tolerance or guard changes; the evaluator hash changes with the loader (D188 grant), so the stored records are measured again here"
}
```

## Design delta
None: a measurement. The score GT is a run setting (`score_gt`, else `gt_splits`), default the stored GT.

## Plan
- Code: `net/prep/lane_parting.py` with `test_lane_parting` (run by `test_sections`), the switches `gt_splits` (base config, token cache, stage 2)
  and `score_gt`, `evaluation/adapter.py` loads the parted score GT for a run that names it.
- Runs: predict and evaluate of both arms and seeds. TEST is not touched.

## What would refute the hypothesis
The `joint` arm not at the champion's record (topo F1 0.7022 / 0.7072, junction F1 0.316 / 0.309) within 0.001; a junction F1 of `champ` above 0.2;
topo F1, F1@1.0 or lanes found of `champ` more than 0.02 from `joint`.

## Conclusion
After the runs.
