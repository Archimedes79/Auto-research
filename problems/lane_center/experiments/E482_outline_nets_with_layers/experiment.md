# E482 the outline-trained networks of E475 and E476 read with today's soft layers

The card is the json block below: `research check <problem> E482` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, 2026-12-07, D230 ("Mache alle Experimente weiter") and, the same morning in the lead chat, "please continue on your own ...
Make the experiments". Card 01m of `temp/cards_base_v2_2026-12-06/01_base_v2.md`.

```json card
{
 "id": "E482",
 "title": "the outline-trained networks of E475 and E476 read with today's soft layers",
 "question": "on VAL (stored score GT): what do the stored outline-trained networks of E475 (`champ`, `wide`) and E476 (`mapnodes`) score with the soft skip and gap layers delivered, and what does the own lane (D202) say, against E472.skipgap (the same recipe on the stored labels) and today's champion E477.forkall?",
 "hypothesis": "topo F1 near E472.skipgap (E475 / E476 tied `rand` without the layers: 0.759 / 0.754 against 0.756) and own-lane fork readings worse than on the stored labels (precision at 30 m 0.82 - 0.84 against 0.88, false forks 0.37 / 0.24 against 0.15 without the layers)",
 "prediction": 0.0,
 "kind": "measure",
 "seeds": [0, 1],
 "arms": {
  "champ": {"from": "E472.skipgap", "note": "reference: the same recipe on the stored labels, no fork loss (the fair pair for the outline-trained networks)"},
  "forkall": {"from": "E477.forkall", "note": "reference: today's champion (D231)"},
  "o475champ": {"set": {"import_weights": "runs/e482_o475champ_skipgap_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E475.champ_s{seed}'s weights byte for byte, args as the source plus E472's skip_suppress and close_gaps; a script writes the folders and asserts every tensor equal"},
  "o475wide": {"set": {"import_weights": "runs/e482_o475wide_skipgap_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E475.wide_s{seed}, the same"},
  "o476mapnodes": {"set": {"import_weights": "runs/e482_o476mapnodes_skipgap_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E476.mapnodes_s{seed}, the same"}
 },
 "rule": {},
 "kill": [],
 "note": "no training: predict and evaluate of stored networks, not beside a training. The networks carry E475 / E476's confounds (compiled steps, an earlier snapshot, `wide` seed 0 had a CUDA failure): a reading, never a verdict. The own-lane reading goes with the take-over question of 01d to the owner; it does not stop the 01d run (the owner's 'continue on your own' of 2026-12-07; D230 keeps the flag for the take-over). TEST is not touched"
}
```

## Design delta
None: it measures stored networks with today's delivery.

## Plan
`temp/bv2_02_probe/make_import_01m.py` writes the import folders (every tensor asserted equal, only the two layer args added). Needs the card-01a code on
main (E475.wide loads with node_d / ctx_append). Predict and evaluate, 2 seeds; own-lane reading with the tool of branch `lane/bv2-tools`.

## Conclusion
**Reading, no verdict (2026-12-07; VAL, 873 frames; stored score GT; soft skip and gap layers delivered; own lane: mean of both seeds, 174 fork places).**

| network (training labels) | topology F1 s0 / s1 | junction F1 s0 / s1 | lanes found | own lane, 30 m: precision / recall | forks with every branch | false forks a frame | vertices per 100 m |
|---|---|---|---|---|---|---|---|
| E472.skipgap (stored) | 0.7774 / 0.7762 | 0.460 / 0.452 | 0.748 / 0.749 | 0.915 / 0.872 | 0.865 | 0.048 | 13.1 / 13.2 |
| E477.forkall, champion (stored) | 0.7841 / 0.7807 | 0.515 / 0.524 | 0.756 / 0.757 | 0.923 / 0.873 | 0.862 | 0.049 | 13.7 / 13.3 |
| E475 `champ` (outline) | 0.7849 / 0.7867 | 0.320 / 0.343 | 0.770 / 0.772 | 0.889 / 0.846 | 0.698 | 0.091 | 14.1 / 13.7 |
| E475 `wide` (outline) | 0.7963 / 0.7906 | 0.350 / 0.353 | 0.781 / 0.776 | 0.895 / 0.850 | 0.684 | 0.085 | 13.8 / 13.8 |
| E476 `mapnodes` (outline stop / exit flags, map node places) | 0.7804 / 0.7773 | 0.470 / 0.466 | 0.765 / 0.766 | 0.880 / 0.867 | 0.882 | 0.093 | 14.3 / 14.4 |

**What was learned**
- With today's layers the E475 networks score above the same recipe on the stored labels (E472.skipgap): `champ` about +0.009, `wide` about +0.017 topology
  F1 (means of two seeds; no interval, a `measure` card). They find more lanes (+0.02 to +0.03).
- The price stays: junction F1 falls from 0.46 to 0.33 - 0.35, and on the own lane precision, recall, forks with every branch (0.87 -> 0.69) and false forks
  (0.05 -> 0.09 a frame) are all worse. The layers do not remove E475's extra forks. The tool's flag (precision at 30 m more than 0.02 below the control) is
  raised for all three outline-trained arms, against both references.
- `mapnodes` keeps the own-lane forks and most of the junction F1, gains little topology F1 (+0.002) and is also flagged for precision.
- Against the hypothesis: topology F1 is above E472.skipgap rather than near it; the worse own-lane forks hold for the E475 arms, not for `mapnodes`
  (precision only).
- These are E475 / E476's stored networks with their confounds (compiled steps, an earlier snapshot, one resumed seed) and without the every-branch loss.
  Predict and evaluate of four of the six runs ran beside E479's training (the card said not beside a training): scores are not affected by that, the
  inference times are not used.

**What follows**
- 01d (outline labels on the new base, with the every-branch loss) runs as planned. Its question for the owner is now concrete: more lanes found and a higher
  topology F1 against worse junctions and own-lane forks. Whether the every-branch loss changes this trade is what 01d shows.
