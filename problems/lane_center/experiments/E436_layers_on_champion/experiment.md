# E436 the soft output layers on the adopted champion (snap and close-token step)

The card is the json block below: `research check <problem> E436` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E436",
 "title": "the soft output layers on the adopted champion (snap and close-token step)",
 "question": "on VAL: do the soft skip-link and gap-closing layers (E399, E420), alone and with the soft fork gate (E423), give a topo F1 gain on the adopted champion (E435: map snap and close-token step) without breaking a guard?",
 "hypothesis": "the layers remove redundant jump links (skip), lift one weak link between two open ends (gap) and weaken second successors where the type softmax sees no fork (fork gate); the two adopted steps act on tokens and node positions, so most of the layers' topo F1 gain of E420 stays on the adopted champion; it comes from fewer false and duplicate links, not from the missing junction connectors",
 "prediction": 0.025,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "arms": {
  "champ": {"set": {"import_weights": "runs/e430_nms_s{seed}"}, "note": "the adopted champion (E435's networks), predicted and scored now"},
  "skipgap": {"set": {"import_weights": "runs/e436_skipgap_s{seed}"}, "note": "the candidate: the same weights and steps with skip_suppress and close_gaps"},
  "fork": {"set": {"import_weights": "runs/e436_fork_s{seed}"}, "note": "attribution: the same with skip_suppress, close_gaps and fork_gate"}
 },
 "rule": {},
 "kill": [],
 "note": "ordered by the owner in chat on 2026-11-29 (investigate where the problems are, look at the results, find improvements in simplification, runtime and quality, run experiments overnight). The layers' settings are those stored in jtoken.OUTPUT_LAYERS (chosen on TRAIN for E399 / E420 / E423), the decode stays 0.3 / 0.2 / 0.6. The candidate is skipgap, named before the runs (TRAIN; the simpler of the two). The layer set was shaped by earlier VAL reads on these frames (E399, E422, E423): a KEEP shows that the gain carries over to the adopted champion on the same frames, not on new data. No adoption without the owner"
}
```

## Why
- The adopted champion's VAL topo F1 is 0.701 / 0.704. The layers of E420 gave +0.039 topo F1 on the former champion (E420: KEEP, never
  adopted); D167 adopted the map snap and the close-token step only. The layers and the two steps were never measured together.
- A diagnosis of the champion's stored VAL dump (scratch script, no record, seed 0; delivered nodes matched to the training GT's nodes):
  of the GT links between delivered nodes, lane links up to 3 m are delivered at 97.8 % (3 - 8 m: 80.6 %), junction connectors up to 3 m at
  90.9 %, longer connectors (38 % of the connectors) at 44 / 60 / 43 % (3 - 8, 8 - 20, over 20 m); 22 % of the delivered links touch a node
  off every GT node or a second node of one place, 3 % join nodes wrongly.
- What the layers can and cannot do: they act on false and duplicate links and on single open ends. 72 - 77 % of the missed long connectors
  have a probability below 0.05, below the gap layer's floors, so the layers are not expected to recover them.

## TRAIN (291 frames, every 3rd frame of the TRAIN sample, means of seeds 0 / 1; scratch script, no record)
| variant | topo F1 | junction F1 | junction P | junction R | F1@0.5 | F1@1.0 | lanes found | heading deg | duplicates | vertices / 100 m |
|---|---|---|---|---|---|---|---|---|---|---|
| champion | 0.758 | 0.431 | 0.322 | 0.652 | 0.791 | 0.914 | 0.803 | 7.83 | 0.044 | 18.2 |
| + skip | 0.774 | 0.481 | 0.447 | 0.519 | 0.787 | 0.911 | 0.794 | 7.70 | 0.016 | 16.1 |
| + gap | 0.768 | 0.434 | 0.325 | 0.653 | 0.793 | 0.918 | 0.818 | 8.10 | 0.044 | 17.9 |
| + skip + gap | 0.787 | 0.484 | 0.451 | 0.521 | 0.789 | 0.915 | 0.809 | 8.00 | 0.017 | 15.8 |
| + skip + gap + fork | 0.788 | 0.523 | 0.545 | 0.503 | 0.789 | 0.914 | 0.802 | 7.72 | 0.013 | 15.1 |
| snap only (no close-token step, no layer) | 0.740 | 0.339 | 0.223 | 0.705 | 0.796 | 0.918 | 0.813 | 7.79 | 0.054 | 22.4 |
| snap only + skip + gap | 0.779 | 0.391 | 0.294 | 0.582 | 0.792 | 0.918 | 0.816 | 8.05 | 0.022 | 19.5 |
| snap only + skip + gap + fork | 0.780 | 0.429 | 0.349 | 0.557 | 0.793 | 0.917 | 0.809 | 7.79 | 0.019 | 18.5 |

Chosen on this sample: the layer settings are unchanged; the arms without the close-token step are not run (against the same layers with
the step: topo F1 -0.008, junction F1 -0.093 / -0.094). **The junction F1 gain is bought with junction recall** (0.652 -> 0.521 / 0.503;
precision 0.32 -> 0.45 / 0.54); junction recall is a named gap of the problem.

Not run: the position layer (E424: about 6 ms per frame); E423's follow-up tau 0.005 of the fork gate (not the stored setting; no setting is
re-tuned here). Training through the layers was cut (E425, -0.019): these layers are delivery-only steps, the training stays as it is.

## Imported networks
`<runs root>/lane_center/e436_skipgap_s{0,1}` (model.pt sha256 89082938100d33f5 / f287ce89a4cc6748) and `e436_fork_s{0,1}`
(94a0280da77a3b7e / 1ffa2f4debd191de): `e430_nms_s{0,1}` (736418d07d3c4e1c / a11129b46335dfd5, E435's weights) with the layers' settings
added to the args; every tensor equal to the source's (asserted by the writing script; `import.json` in each folder).

## Prediction and what would refute it
VAL against `champ`, pooled over the seeds:
- `skipgap`: topo F1 +0.025; junction F1 +0.04 (precision +0.08, recall -0.10); lanes found not below -0.005; duplicates down.
- `fork`: topo F1 +0.025; junction F1 +0.07 (precision +0.14, recall -0.12); lanes found about -0.008 (near the guard's 0.010).
- Both: F1@0.5 within -0.005 and the heading error within +0.3 deg (the chord blend of the output snap reads the link probabilities after
  the layers, so the delivered headings move too); the share of missed long connectors does not fall.
Refuted for an arm: a topo F1 gain below 0.010. A pass or fail of the lanes-found guard within 0.003 of its bound is an edge result and is
named so. Lanes found is also reported against the former champion (0.7223; the adopted one is already 0.008 lower, the guard sees only the
step from `champ`).

## Validity checks (before any verdict is used)
- `champ` repeats E435.champ's graph numbers and per-scene scores exactly (topo F1 0.700721 / 0.703830); else stop and anchor (the predict
  step changed after E435, commit bea27340).
- Per frame, the node positions, p_none, node type probabilities and kept nodes of both layered arms equal `champ`'s bit for bit.

## How the verdict is read
The standard rule per arm against `champ` with the problem's guards. Only `skipgap` can be proposed for an adoption; `fork` is reported
beside it (topo F1, junction F1, precision and recall, lanes found). Cost limit: an arm that adds more than 3 ms per frame or 300 MB of
peak memory is not proposed (E422's limit). KEEP: a candidate; the owner decides an adoption.
Beside it, diagnostics (no records): the link diagnosis on the three arms' dumps, and the layers' time per frame measured on an idle GPU,
per frame interleaved with the champion's head (seed 0). The runs' own `cost.ms_median` counts only where `cost.quiet` = 1.

## Design delta
R1: two or three fixed soft layers on the wiring (`jtoken.skip_suppress`, `close_gaps`, `fork_gate`), no parameter, not learned; the skip
layer holds a hard top-8 successor search inside the forward (`jtoken.py`), and R1 allows hard selection only on the output: whether this
satisfies R1 is the owner's call at an adoption. R7: the read-out's thresholds are then also inside the forward. R3: the layers' time per frame
is measured before an adoption. R6: the training is unchanged (E425). DESIGN.md changes only at an adoption.

## Plan
- No code change: the layers, the snap and the step are on main. Imports written as above.
- Runs: predict and evaluate of the three arms, both seeds (6 runs). TEST is not touched.

## Conclusion
(after the verdict)
