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
`research judge` 2026-12-01 (measure, snapshot 1a3592f4): VAL 873 frames in 22 scenes, 2 seeds; TEST not touched. **The hypothesis is not
refuted.** Seeds 0 / 1:

| metric | `joint` (stored GT, 5a92e34113f3) | `champ` (parted GT, bf069d768c99) |
|---|---|---|
| topo F1 | 0.7022 / 0.7072 | 0.7058 / 0.7101 |
| topo precision | 0.7388 / 0.7282 | 0.7443 / 0.7326 |
| topo recall | 0.6691 / 0.6874 | 0.6711 / 0.6889 |
| junction F1 | 0.3164 / 0.3085 | 0.1137 / 0.1168 |
| junction precision | 0.2183 / 0.2061 | 0.0783 / 0.0779 |
| junction recall | 0.5747 / 0.6135 | 0.2073 / 0.2332 |
| F1@0.5 | 0.6821 / 0.6880 | 0.6786 / 0.6842 |
| F1@1.0 | 0.8523 / 0.8587 | 0.8508 / 0.8569 |
| lanes found | 0.7097 / 0.7234 | 0.6951 / 0.7099 |
| heading error (deg) | 8.55 / 8.93 | 8.71 / 9.09 |

- `joint` repeats the champion's record: the loader change of the adapter moved no number.
- On the parted GT the champion loses 0.20 junction F1 (precision and recall both fall to about 0.37 times theirs), as predicted: its junctions sit at the joint.
  Topo F1 is 0.003 higher, lanes found 0.014 - 0.015 lower, the position and heading numbers within 0.004 and 0.17 deg.
- Follows: the parted score GT measures what D188 asks; a system trained on the parted GT has to win the junctions there (E446).
