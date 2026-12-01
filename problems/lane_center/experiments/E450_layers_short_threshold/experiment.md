# E450 the soft output layers on the champion of D182 with the short-link threshold at 0.3 or 0.4

The card is the json block below: `research check <problem> E450` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E450",
 "title": "the soft output layers on the champion of D182 with the short-link threshold at 0.3 or 0.4",
 "question": "on VAL, through the system's runs and judge, on the champion of D182: do the layered systems gain topo F1 without breaking a guard when the short-link threshold is 0.3 (layers and read-out), 0.4 in the read-out only, or 0.4 in the layers and the read-out, and what does each trade against the others?",
 "hypothesis": "the two soft layers of E436 / E442 remove jump links (skip suppression) and lift weak links of open ends to their own short threshold (gap closing). A read-out at 0.4 drops short links between 0.3 and 0.4: fewer false junction points (higher junction precision and F1), but fewer junctions, forks and lanes found. With the read-out alone at 0.4 most of the gap layer's lifts to 0.3 fall away again; with the layers at 0.4 as well the lifted links pass, so that system keeps more lanes found and topo F1 for a little less junction F1",
 "prediction": 0.035,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "arms": {
  "champ": {"set": {"import_weights": "runs/E441.curves_s{seed}"}, "note": "the control: the champion of D182, predicted and scored again at the delivered read-out D115 (short 0.3, long 0.2, keep 0.6, no none gate)"},
  "skipgapt04": {"set": {"import_weights": "runs/e450_skipgap_t04_s{seed}", "decode": {"link_thr": 0.4}}, "note": "one threshold: the champion with skip_suppress and close_gaps at t_short 0.4, read out with the short-link threshold 0.4. Not read on VAL before"},
  "skipgap": {"set": {"import_weights": "runs/e442_skipgap_s{seed}"}, "note": "the layers at the delivered thresholds (E442's arm again)"},
  "skipgap04": {"set": {"import_weights": "runs/e442_skipgap_s{seed}", "decode": {"link_thr": 0.4}}, "note": "the layers at 0.3, the read-out at 0.4 (the read-out of the lane chat III's diagnostic)"},
  "champ04": {"set": {"import_weights": "runs/E441.curves_s{seed}", "decode": {"link_thr": 0.4}}, "note": "attribution, never proposed: the threshold without the layers"}
 },
 "rule": {},
 "kill": [],
 "note": "ordered by the owner in chat on 2026-12-01 (continue the experiments, also those of the lane chat III, whose open question was a card for the layers with the threshold 0.4). No training: predict and evaluate of stored networks, so D195 (a clean ground truth before further training steps) is not touched. The base is the standing champion E441.curves: the adoption of E443.e2e (D196) is open. See 'What was seen before': four of the five arms were read on these VAL frames before, a KEEP is a result on frames read before, not on new data. No arm is picked by a rule; the layered systems go to the owner with their numbers. No adoption without the owner (R1, R7). Revised after the card review of 2026-12-01 (mechanism, choice rule, figures)"
}
```

Card review (`ar-critic`, 2026-12-01): first revise (the mechanism, a pick rule set with VAL in view, wrong and missing figures); then, with
the base on E441.curves and the arm `skipgapt04`, accept with four text corrections, made.

## Why
- E442 (2026-11-30): the layers on the champion of D182 are a KEEP (topo F1 +0.0364, junction F1 +0.064, no guard broken), not adopted.
- A diagnostic of 2026-12-01 (lane chat III, scratch `temp/linker_check_2026-12-01/`; no run record) read the stored dumps of E442 out with
  other thresholds. Of the read-outs that stayed inside the guards on held-out TRAIN frames, short 0.4 had the largest topo F1 + junction F1.
- The card review found that this read-out leaves the layers at 0.3, so most of the gap layer's short lifts do nothing; `skipgapt04` is the
  consistent system.

## What was seen before (this experiment is not blind)
- **How the 0.4 read-out was chosen** (`decode.py`, `decode_choose_guard.py`): on **seed 0 only**, 155 held-out TRAIN frames the networks
  have seen (as for D115). One threshold at a time from D115 (keep 0.5 / 0.7 / 0.8, short 0.2 / 0.4, long 0.1 / 0.3) and the best of each
  together, so 0.4 is the edge of the short grid. First by topo F1 + junction F1 without the guards: the layered system then picked short 0.4
  with long 0.1, the champion keep 0.5 with short 0.4. On VAL the layered choice broke the duplicates guard (0.087 / 0.090 against the
  delivered champion's 0.062 / 0.068). The choice was then repeated from the same TRAIN reads inside the guards, each system against its own
  D115, and read on VAL a second time. The second choice was made after the first VAL look.
- **`skipgapt04` on the same TRAIN frames** (`temp/_session_scratch_e450/train_t04.py`, 2026-12-01, seed 0, CPU, no record; the first two rows
  from the diagnostic above):

| layers / read-out | topo F1 | junction F1 | junction recall | lanes found | duplicates | vertices per 100 m |
|---|---|---|---|---|---|---|
| 0.3 / 0.3 (D115) | 0.7980 | 0.5266 | 0.515 | 0.8138 | 0.011 | 15.0 |
| 0.3 / 0.4 | 0.7893 | 0.5484 | 0.495 | 0.8068 | 0.012 | 14.5 |
| 0.4 / 0.4 | 0.7967 | 0.5426 | 0.505 | 0.8131 | 0.012 | 14.6 |
| 0.4 / 0.3 (read too, no arm; sum below D115's) | 0.7988 | 0.5235 | 0.525 | 0.8147 | 0.012 | 15.2 |

  Fixed before the read: the arm enters only inside the guards and with a larger topo F1 + junction F1 than 0.3 / 0.4. It passed by +0.0015,
  which on 155 frames is no difference; what it shows is the other trade (topo F1 +0.0074, junction F1 -0.0059).
- **VAL on E441.curves' weights**, seeds 0 / 1; `skipgapt04` was not read on VAL. Rows 1 and 3 are E442's records (their `result.json`), rows 2
  and 4 the diagnostic (`decode_val_guard.json`):

| | topo F1 | junction F1 | junction recall | F1@1.0 | lanes found | duplicates | vertices per 100 m |
|---|---|---|---|---|---|---|---|
| champion as delivered (E442.champ) | 0.702 / 0.707 | 0.316 / 0.309 | 0.575 / 0.614 | 0.852 / 0.859 | 0.710 / 0.723 | 0.062 / 0.068 | 17.1 / 17.8 |
| champion, short 0.4 | 0.698 / 0.705 | 0.345 / 0.337 | 0.551 / 0.586 | 0.852 / 0.859 | 0.704 / 0.718 | 0.063 / 0.070 | 16.2 / 16.7 |
| layers, short 0.3 (E442.skipgap) | 0.738 / 0.744 | 0.379 / 0.375 | 0.442 / 0.450 | 0.853 / 0.858 | 0.719 / 0.728 | 0.016 / 0.019 | 14.4 / 14.8 |
| layers 0.3, read-out 0.4 | 0.730 / 0.740 | 0.398 / 0.397 | 0.419 / 0.430 | 0.852 / 0.858 | 0.711 / 0.722 | 0.018 / 0.020 | 13.9 / 14.2 |

- **Forks and connections** (the same diagnostic, `exits3.json`, seeds 0 / 1): forks found completely 0.51 / 0.54 (champion), 0.32 / 0.34
  (layers), 0.31 / 0.32 (layers, read-out 0.4). A jump link beside a path counts as a found fork, so this goes with false forks per frame
  (`steps.log`, seed 0, D115): champion 10.6, layers 4.8. GT entry-exit pairs joined 0.55 / 0.57, 0.57 / 0.58, 0.56 / 0.57; right among the
  joined 0.50 / 0.48, 0.48 / 0.47, 0.50 / 0.48.
- **What the 0.4 read-out does to the gap layer at 0.3** (the card critic's diagnostic: CPU, stored E442 dumps, VAL, seeds 0 / 1, no record):
  3443 / 3200 short links are delivered by the layers at 0.3 and not by the champion at 0.3; 1177 / 1166 of them (34 / 36 %) survive 0.4. Of
  the short links 0.4 removes from the layered graph (3565 / 3447), 64 / 59 % are such lifted links.

So `champ`, `champ04`, `skipgap` and `skipgap04` put known numbers into run records; the new reading is `skipgapt04`.

## Imported networks
| folder under `<runs root>/lane_center/` | what | model.pt sha256, seeds 0 / 1 |
|---|---|---|
| `E441.curves_s{0,1}` | the champion of D182 | `4d516b0cb4c0ba0c` / `2315c9d67e5056fa` |
| `e442_skipgap_s{0,1}` | the same weights with the two layers (E442) | `1be55cf8db3623aa` / `04294cb759a41237` |
| `e450_skipgap_t04_s{0,1}` | the layers' `t_short` 0.4 (`temp/_session_scratch_e450/make_import_e450.py`: every tensor equal to E441.curves', only that setting differs; seed 0 equals the network read on TRAIN) | `751a1a1434463f21` / `65d0d1eb60d20d54` |

## Prediction and what would refute it
VAL, means of the seeds:
- `skipgapt04` against `champ`: topo F1 +0.035 (+0.025 .. +0.043); junction F1 +0.08 (+0.06 .. +0.09); junction recall about -0.16; lanes found
  within +-0.008; duplicates and vertices per 100 m fall.
- `skipgapt04` against `skipgap`: topo F1 -0.001 (-0.006 .. +0.003); junction F1 +0.015 (+0.005 .. +0.025); junction recall -0.012; lanes
  found -0.002.
- `champ`, `champ04`, `skipgap`, `skipgap04`: every ratio of the table above to within 0.001 (same weights, same frames; in full in E442's
  `result.json` files and in `decode_val_guard.json`).
Refuted: a topo F1 gain of `skipgapt04` over `champ` below 0.010, or its junction F1 not above `skipgap`'s.

## Validity checks (before any verdict is used)
- `champ` repeats E442.champ's graph numbers and per-scene scores exactly and `skipgap` those of E442.skipgap, both seeds; else stop and find
  what changed.
- `champ04` and `skipgap04` agree with the diagnostic's VAL numbers to within 0.001; a larger difference is explained before the verdict is
  used.
- Per frame the node positions, p_none, node types and kept nodes of the layered arms' dumps equal `champ`'s.
- The candidate links of `champ04`'s dump equal `champ`'s and those of `skipgap04` equal `skipgap`'s bit for bit; each run's `config.json`
  holds the intended `decode`.

## How the verdict is read
The standard rule per arm against `champ` with the problem's guards: the only verdict. **No rule picks among the layered systems:** which one,
if any, is wanted is the owner's trade-off. Reported with the verdict, every layered arm and both seeds: topo F1, junction F1, precision and
recall, lanes found, duplicates, vertices per 100 m (R3's bar is 14.3), `research compare` of `skipgapt04` and of `skipgap04` against
`skipgap` per seed, and as diagnostics without a record forks found completely, false forks per frame and entry-exit pairs. Cost is not
measured here (E436: +2.07 ms per frame for the layers); an adoption needs it on an idle GPU (R3) and a review (D171). If E443.e2e becomes
champion before an adoption of layers, the layered system is measured on it first.

## Design delta
At an adoption only. R1: two fixed soft layers on the wiring (`jtoken.skip_suppress`, `close_gaps`), no parameter, not learned; the skip
layer holds a hard top-8 successor search inside the forward, and R1 allows hard selection only on the output: the owner's call. R7: the
layers put the read-out's thresholds inside the forward. `skipgapt04` changes D115's short threshold from 0.3 to 0.4 in both places;
`skipgap04` leaves one threshold with two values (the layers 0.3, the read-out 0.4). The training is unchanged. DESIGN.md changes only at an
adoption.

## Plan
- No code change. The imports are written (above).
- Runs: predict and evaluate of the five arms, both seeds (10 runs, no training). Predict uses the GPU: no run beside a timing measurement.
  TEST is not touched.

## Conclusion
**Verdicts** (`research judge`, 2026-12-01, `verdict.json`) against `champ`: `skipgap` **KEEP**, topo F1 +0.0364 [+0.0294, +0.0448] (seeds
+0.0357 / +0.0372); `skipgapt04` **KEEP**, +0.0351 [+0.0281, +0.0433] (+0.0344 / +0.0359); `skipgap04` **KEEP**, +0.0304 [+0.0234, +0.0388]
(+0.0282 / +0.0326); `champ04` TIE, -0.0032; no guard broken. VAL 873 frames in 22 scenes (scene bootstrap, 2000 draws; fewer than 30 scenes:
the interval is likely too narrow). TEST not touched. Nothing adopted.

| metric (means of the seeds) | champ | skipgap | skipgapt04 | skipgap04 | champ04 |
|---|---|---|---|---|---|
| topo F1 | 0.7047 | 0.7412 | 0.7399 | 0.7351 | 0.7016 |
| topo precision / recall | 0.734 / 0.678 | 0.802 / 0.689 | 0.805 / 0.684 | 0.809 / 0.674 | 0.742 / 0.666 |
| junction F1 | 0.312 | 0.377 | 0.394 | 0.397 | 0.341 |
| junction precision / recall | 0.212 / 0.594 | 0.326 / 0.446 | 0.360 / 0.435 | 0.374 / 0.424 | 0.244 / 0.568 |
| lanes found | 0.7166 | 0.7239 | 0.7226 | 0.7168 | 0.7111 |
| F1@0.5 / F1@1.0 | 0.685 / 0.856 | 0.681 / 0.856 | 0.681 / 0.856 | 0.681 / 0.855 | 0.685 / 0.855 |
| heading error deg | 8.74 | 9.09 | 9.01 | 8.84 | 8.59 |
| duplicates | 0.065 | 0.018 | 0.020 | 0.019 | 0.067 |
| vertices per 100 m | 17.45 | 14.63 | 14.21 | 14.07 | 16.47 |
| forks found completely (diagnostic) | 0.525 | 0.330 | 0.323 | 0.316 | 0.506 |
| false forks per frame (diagnostic) | 11.40 | 4.93 | 4.15 | 3.82 | 9.11 |
| GT entry-exit pairs joined / right among the joined (diagnostic) | 0.561 / 0.488 | 0.576 / 0.478 | 0.574 / 0.482 | 0.565 / 0.490 | 0.555 / 0.495 |

- **Validity:** all checks passed. `champ` repeats E442.champ and `skipgap` E442.skipgap exactly (18 numbers, the 22 per-scene scores, both
  seeds); `champ04` and `skipgap04` equal the diagnostic's VAL numbers (differences below 0.000001); of the layered arms' predictions node
  positions, p_none, node types, kept nodes and cells equal `champ`'s on all 873 frames (candidate links, links, the none shares of the
  sources and the delivered headings differ); `champ04`'s and `skipgap04`'s predictions equal `champ`'s and `skipgap`'s in everything but the
  times; every run holds its intended `decode`. The diagnostics: `temp/_session_scratch_e450/` (`validity.py`, `diag.py`; not in git, no
  record).
- **Against `skipgap`** (`research compare`, a diagnostic, seeds 0 / 1): `skipgapt04` topo F1 -0.0013 / -0.0013, junction F1 +0.020 / +0.015;
  `skipgap04` topo F1 -0.0075 / -0.0046, junction F1 +0.019 / +0.022 (each topo interval below 0).
- **Predictions:** every band holds. `skipgapt04` against `champ`: topo F1 +0.035 (+0.035), junction F1 +0.081 (+0.08), junction recall -0.159
  (-0.16), lanes found +0.006 (within +-0.008); against `skipgap`: topo F1 -0.0013 (-0.001), junction F1 +0.017 (+0.015), junction recall
  -0.011 (-0.012), lanes found -0.0013 (-0.002). Nothing refuting was found.
- Learned: the gain comes from the layers (topo F1 +0.030 to +0.036); the threshold alone gives nothing (`champ04` TIE) and moves precision
  against recall. With one threshold of 0.4 (`skipgapt04`) the layered system keeps nearly the topo F1 of 0.3 and most of the junction F1 of
  the 0.4 read-out, and it loses less than `skipgap04` in topo F1 and lanes found. The differences among the three layered systems are small
  beside the difference to the champion. Its vertices per 100 m meet R3's 14.3 as the mean (seeds 14.03 / 14.38).
- Against it: every layered system buys junction precision with junction recall (0.59 to 0.42 - 0.45) and finds forks completely far less
  often (0.53 to 0.32 - 0.33); junction recall is the first named gap of `PROBLEM.md`.
- Follows: the owner's call. If a layered system is wanted: R1 / R7 (see "Design delta"), the time per frame on an idle GPU (R3) and a
  champion review (D171). `skipgapt04` is the one with a single threshold. E443.e2e was not adopted (review: doubt), so the base stays
  E441.curves.
