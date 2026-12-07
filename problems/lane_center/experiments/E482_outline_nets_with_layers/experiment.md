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
After the runs: the table, the own-lane reading, what follows for 01d.
