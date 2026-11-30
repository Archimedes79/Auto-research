# E442 the soft output layers on the champion of D182 (link curves)

The card is the json block below: `research check <problem> E442` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E442",
 "title": "the soft output layers on the champion of D182 (link curves)",
 "question": "on VAL: do the soft skip-link and gap-closing layers of E436 give a topo F1 gain on the champion of D182 (E441.curves) without breaking a guard, and do they take back the junction F1 that its curve training cost against the former champion?",
 "hypothesis": "E441's champion lost junction F1 (-0.010) while it delivers more redundant jump links (a to c beside a to b to c: 4831 / 5487 on VAL against 4271 / 4775); with those links removed in a scratch diagnostic both champions had the same junction F1. The skip layer damps exactly such links, so the layers gain at least as much topo F1 here as on the former champion (E436: +0.036) and the two layered champions end with the same junction F1",
 "prediction": 0.035,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "arms": {
  "champ": {"set": {"import_weights": "runs/E441.curves_s{seed}"}, "note": "the champion of D182 (its networks byte for byte), predicted and scored now"},
  "skipgap": {"set": {"import_weights": "runs/e442_skipgap_s{seed}"}, "note": "the candidate: the same weights and delivery steps with skip_suppress and close_gaps"},
  "fork": {"set": {"import_weights": "runs/e442_fork_s{seed}"}, "note": "attribution: the same with skip_suppress, close_gaps and fork_gate"},
  "old": {"from": "E436.champ", "note": "reference, no candidate: the former champion (E435's networks), stored runs of 2026-11-29"},
  "oldskipgap": {"from": "E436.skipgap", "note": "reference, no candidate: the former champion with the two layers, stored runs of 2026-11-29"}
 },
 "rule": {},
 "kill": [],
 "note": "ordered by the owner in chat on 2026-11-30 (measure the layers on the champion of D182 and keep the former champion beside it). E436's arms repeated with the weights of D182, so without a round of the card critic. Candidate skipgap, named before the runs. The layers' settings are those stored in jtoken.OUTPUT_LAYERS (chosen on TRAIN for the former champion's heads), not re-tuned; the decode stays 0.3 / 0.2 / 0.6. The VAL frames were read often and the hypothesis rests on a VAL diagnostic of E441: a KEEP is a result on the same frames, not on new data. No adoption without the owner"
}
```

## Why
- D182 made E441.curves the champion by hand: topo F1 TIE (+0.0025), the junction F1 guard broken (-0.0102, band 0.01), the review said doubt.
- A scratch diagnostic of the stored VAL dumps (`no record`): the new champion delivers more redundant jump links (champion before 4271 / 4775,
  new 4831 / 5487 for seeds 0 / 1) and more false junction points (8988 -> 9635, 10214 -> 11066). With those links removed, junction F1 was
  0.3811 / 0.3755 for the former and 0.3803 / 0.3776 for the new champion.
- The soft layers of E399 / E420 gave +0.036 topo F1 and +0.055 junction F1 on the former champion (E436: KEEP, never adopted).

## Imported networks
`<runs root>/lane_center/e442_skipgap_s{0,1}` (model.pt sha256 1be55cf8db3623aa / 04294cb759a41237) and `e442_fork_s{0,1}`
(929a8d3df1c35736 / 63ab7ad0967a9a93): `E441.curves_s{0,1}` (4d516b0cb4c0ba0c / 2315c9d67e5056fa, the champion's weights) with the layers'
settings added to the args; every tensor equal to the source's (asserted by the writing script; `import.json` in each folder).

## Prediction and what would refute it
VAL, means of the seeds:
- `skipgap` against `champ`: topo F1 +0.035; junction F1 +0.06 (precision about +0.10, recall about -0.13); lanes found between -0.005 and
  +0.010; F1@0.5 not below -0.006; heading error not above +0.45 deg; duplicates and vertices per 100 m fall.
- `skipgap` against `oldskipgap` (read beside the verdict from the result files): junction F1 within 0.01, topo F1 within 0.006.
- `fork` against `champ`: topo F1 +0.035, junction F1 +0.085, lanes found about -0.008.
Refuted: a topo F1 gain of `skipgap` below 0.010. The explanation of the junction cost is refuted when `skipgap`'s junction F1 stays more than
0.01 below `oldskipgap`'s.

## Validity checks (before any verdict is used)
- `champ` repeats E441.curves exactly (graph numbers and per-scene scores, both seeds); else stop and find what changed (the predict step's
  code changed after E441: D176).
- Per frame, the node positions, p_none, node type probabilities and kept nodes of both layered arms equal `champ`'s bit for bit.

## How the verdict is read
The standard rule per arm against `champ` with the problem's guards. Only `skipgap` can be proposed for an adoption; `fork` is attribution,
`old` and `oldskipgap` are references (their verdicts against `champ` say how the former champion compares, nothing else). Cost is not measured
anew: E436 measured +2.07 ms per frame for the two layers on a head of the same shape on an idle GPU, and the GPU trains E440 beside these
runs (their own times are not quiet). An adoption would need that measurement on the champion first.

## Design delta
As E436: R1: two fixed soft layers on the wiring (`jtoken.skip_suppress`, `close_gaps`), no parameter, not learned; the skip layer holds a hard
top-8 successor search inside the forward, and R1 allows hard selection only on the output: whether this satisfies R1 is the owner's call at
an adoption. R7: the read-out's thresholds are then also inside the forward. R3: the layers' time per frame. R6: the training is unchanged.
DESIGN.md changes only at an adoption.

## Plan
- No code change: the layers are on main. Imports written as above.
- Runs: predict and evaluate of `champ`, `skipgap`, `fork`, both seeds (6 runs); `old` and `oldskipgap` reuse stored runs. The steps wait for
  a GPU slot beside E440. TEST is not touched.

## Conclusion
**Verdicts** (`research judge`, 2026-11-30, `verdict.json`) against `champ`: `skipgap` **KEEP**, topo F1 +0.0364 [+0.0294, +0.0448] (seeds
+0.0357 / +0.0372); `fork` **KEEP**, +0.0353 [+0.0280, +0.0439]; no guard broken. The references: `oldskipgap` KEEP (+0.0332), `old` TIE
(-0.0025). VAL 873 frames in 22 scenes (scene bootstrap, 2000 draws; fewer than 30 scenes: the interval is likely too narrow). TEST not
touched. Nothing adopted. A reboot of the PC at 09:07 came before any run had a GPU slot; the six were resumed.

| metric (means of the seeds) | champ | skipgap | fork | old | oldskipgap |
|---|---|---|---|---|---|
| topo F1 | 0.7047 | 0.7412 | 0.7401 | 0.7023 | 0.7379 |
| topo precision / recall | 0.734 / 0.678 | 0.802 / 0.689 | 0.817 / 0.677 | 0.734 / 0.673 | 0.797 / 0.687 |
| junction F1 | 0.312 | 0.377 | 0.401 | 0.323 | 0.378 |
| junction precision / recall | 0.212 / 0.594 | 0.326 / 0.446 | 0.388 / 0.415 | 0.223 / 0.586 | 0.324 / 0.452 |
| lanes found | 0.7166 | 0.7239 | 0.7110 | 0.7139 | 0.7204 |
| F1@0.5 / F1@1.0 | 0.685 / 0.856 | 0.681 / 0.856 | 0.679 / 0.853 | 0.682 / 0.854 | 0.678 / 0.854 |
| heading error deg | 8.74 | 9.09 | 8.74 | 8.99 | 9.35 |
| duplicates | 0.065 | 0.018 | 0.013 | 0.062 | 0.018 |
| vertices per 100 m | 17.4 | 14.6 | 14.0 | 17.4 | 15.0 |

- **Validity:** `champ` repeats E441.curves exactly (18 graph numbers, the 22 per-scene scores, both seeds). Of the layered arms' dumps the
  node positions, p_none, type probabilities, kept nodes and cells equal `champ`'s on all 873 frames; only the delivered headings differ (the
  output snap's chord blend reads the link probabilities after the layers), as in E436.
- **Predictions:** `skipgap` topo F1 +0.036 (predicted +0.035), junction F1 +0.064 (+0.06), junction precision +0.114 (+0.10), lanes found
  +0.007 (inside -0.005 .. +0.010), F1@0.5 -0.0043 (bound -0.006), heading +0.35 deg (bound +0.45), duplicates and vertices down. Junction
  recall fell more than predicted (-0.148 against -0.13). `fork`: topo F1 +0.035, junction F1 +0.088, lanes found -0.0055 (about -0.008).
- **The junction cost of D182** (the card's explanation, not refuted): `skipgap` against `oldskipgap` junction F1 -0.001 and topo F1 +0.003,
  both inside the predicted bands. With the layers the two champions end level.
- **Jump links** (a to c beside a to b to c; diagnostic on the stored VAL predictions, seeds 0 / 1): `champ` 4831 / 5487 (3.1 / 3.5 % of the
  links), `skipgap` 169 / 145, `fork` 63 / 46; the former champion 4271 / 4775, with the layers 141 / 127. False junction points `champ` 9635 /
  11066, `skipgap` 4186 / 4466; found junction points 2690 / 2872 against 2070 / 2108.
- **Cost:** not measured in this experiment (the GPU trained E440 beside the runs, `cost.quiet` is not claimed). E436 measured +2.07 ms for the
  two layers on a head of the same shape.
- **Candidate per the card:** `skipgap`. It stays 0.3 above the R3 bar of 14.3 vertices per 100 m; `fork` meets it, with lanes found 0.006 under
  `champ` and the lower junction recall.
- Learned: the layers carry over to the champion of D182 at the same size, and they remove the jump links that its curve training added. They
  buy junction precision with junction recall (0.59 to 0.45), which is the problem's first named gap. Why the training makes the jump links is
  open.
- Follows: the owner's call on an adoption (R1: fixed soft steps behind the loss; R3: time to be measured on the champion first; D171: a
  review).
