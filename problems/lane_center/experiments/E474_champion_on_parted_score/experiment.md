# E474 the champion scored on the parted GT

The card is the json block below: `research check <problem> E474` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner's order of 2026-12-05, about 00:05, in chat III: "ok, train on the new gt the champion and then the new one". Read: the new GT is the
parted lane GT (D188 / D198). This card is the starting point of E475: today's champion, trained on the stored GT, scored on the parted score GT. No training.

```json card
{
 "id": "E474",
 "title": "the champion scored on the parted GT",
 "question": "on VAL against the parted score GT: what does today's champion (E467 rand, trained on the stored GT) score?",
 "hypothesis": "the champion learned splits and merges at the map's joint, the parted GT puts them where two branches are 0.5 m apart: junction F1 falls to about a third and topo F1 stays about level, as for the former champion (E445: junction F1 0.31 -> 0.12, topo +0.003, lanes found -0.014)",
 "kind": "measure",
 "arms": {
  "stored": {"set": {"import_weights": "runs/E467.rand_s{seed}", "score_gt": "parting", "gpu_mb": {"predict": 2000}}, "note": "E467 rand's networks byte for byte, predicted again and scored against the parted score GT (copy p2, as E445 - E453)"}
 },
 "seeds": [0, 1],
 "kill": [],
 "note": "measure only: no verdict, no adoption, TEST not touched. The parted score GT is the copy p2; the training GT of E475 is the GT tool's p4 (the open item Q-2026-12-02r (i), as in E453)"
}
```

## Why
E475 trains on the parted GT. Without this measure its champion arm could not be set against today's champion on the same score.

## Design delta
None.

## Plan
No code change beyond the branch's. Two predict + evaluate runs.

## Conclusion
Judged 2026-12-05 (`research judge lane_center E474 --write`, records commit c628929f): MEASURED. VAL (873 frames, 22 scenes), 2 seeds, TEST not used. Means of
the seeds, the same predictions scored twice:

| metric | `rand` on the stored score GT (E467) | `rand` on the parted score GT (copy p2) |
|---|---|---|
| topo F1 | 0.756 | 0.761 |
| topo precision / recall | 0.803 / 0.715 | 0.812 / 0.717 |
| junction F1 | 0.391 | 0.116 |
| junction precision / recall | 0.303 / 0.555 | 0.089 / 0.165 |
| F1@1.0 | 0.875 | 0.873 |
| lanes found | 0.743 | 0.733 |
| vertices per 100 m / duplicates | 15.2 / 0.020 | 15.2 / 0.020 |

The hypothesis holds: the champion puts its junctions at the map's joint, and on the parted score GT junction F1 falls to under a third; topo F1 is about level
(+0.005), lanes found 0.010 lower. This is the reference for E475.
