# E468 the one-run network of E457 flat with the soft output layers

The card is the json block below: `research check <problem> E468` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E468",
 "title": "the one-run network of E457 flat with the soft output layers",
 "question": "on VAL: do the soft skip-link and gap-closing layers of E450 add topo F1 on the one-run network of E457 `flat` without breaking a guard, at the delivered thresholds (0.3) or with the threshold 0.4 in the layers and the read-out?",
 "hypothesis": "the layers damp jump links (a to c beside a to b to c) and lift weak links of open ends. `flat` already delivers about half the duplicates of the champion (0.034 against 0.065), so there is less to remove: a gain, but smaller than the +0.036 on the champion, bought again with junction recall",
 "prediction": 0.02,
 "kind": "compare",
 "control": "flat",
 "seeds": [0, 1],
 "arms": {
  "flat": {"set": {"import_weights": "runs/E457.flat_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "the control: E457 flat's networks byte for byte, predicted and scored again"},
  "skipgap": {"set": {"import_weights": "runs/e468_flat_skipgap_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "primary, named before the runs: the same weights with skip_suppress and close_gaps at E442's settings (t_short 0.3)"},
  "skipgapt04": {"set": {"import_weights": "runs/e468_flat_skipgap_t04_s{seed}", "decode": {"link_thr": 0.4}, "gpu_mb": {"predict": 2000}}, "note": "the layered system of E450 with the threshold 0.4: layers at t_short 0.4, read out at 0.4"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [],
 "note": "ordered by the owner in chat on 2026-12-03 (D217). No training: predict and evaluate of stored networks. The layers' settings are those of E442 / E450 (chosen on TRAIN for the former champion's heads), not re-tuned for this head. VAL was read often: a gain is a result on frames read before. No adoption without the owner"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

Card review: none. The arms are E450's, repeated on another network's weights (as E442 repeated E436's without a round).

## Why
- E457 `flat` and the champion with the soft layers (E450 `skipgap`) are level on VAL, topo F1 0.741, with different strengths. Whether the two gains add is
  not measured.

## Imported networks
`<runs root>/lane_center/e468_flat_skipgap_s{0,1}` (model.pt sha256 c8b92fe1a79845cf / b804bec3aa3dd0bb) and `e468_flat_skipgap_t04_s{0,1}`
(e9fef41369249897 / cc43b48e47520c5d): `E457.flat_s{0,1}` (3283c904d4543bf1 / aad179da419a7f4a) with the layers' two settings added to the args, every
tensor equal to the source's (asserted by the writing script; `import.json` in each folder).

## Validity checks (before any verdict is used)
- `flat` repeats E457.flat's stored graph numbers (topo F1 0.7417 / 0.7411); else stop and find what differs.
- Per frame, the node positions, p_none, node type probabilities and kept nodes of both layered arms equal `flat`'s.

## Design delta
As E442: R1: two fixed soft layers on the wiring (`jtoken.skip_suppress`, `close_gaps`), no parameter, not learned; whether the hard top-8 successor search
inside the skip layer satisfies R1 is the owner's call at an adoption. R7: the read-out's thresholds are then also inside the forward. R3: the layers' time per
frame. DESIGN.md changes only at an adoption.

## Plan
- No code change: the layers are on main. Imports written as above.
- Runs: predict and evaluate of the three arms, both seeds (6 runs), beside E461's trainings (predict reserves 2000 MiB). Times are not quiet. TEST is not
  touched.

## Conclusion
Judged 2026-12-03 (`research judge lane_center E468 --write`, records commit 4486013a; snapshot 5c1a30803082). Score `graph.topo_F1`, split VAL (873 frames, 22 scenes:
the judge warns that a scene bootstrap is narrow below about 30 scenes), 2 seeds, 2000 draws, band 0.010, control `flat`. TEST not used.

**`skipgap` KEEP**: topo F1 0.7676 against 0.7414, +0.0263 [+0.0223, +0.0307] (seeds +0.0259 / +0.0266). **`skipgapt04` KEEP**: 0.7670, +0.0256 [+0.0216, +0.0302]
(+0.0250 / +0.0263). No guard broken. The prediction (+0.02) is hit.

Means of the seeds; `champ` (E466) and `champ + layers` (E450 `skipgap`, an older evaluator that gives the champion the same numbers) are read beside:

| metric | `flat` | `skipgap` | `skipgapt04` | `champ` | `champ + layers` |
|---|---|---|---|---|---|
| topo F1 | 0.741 | 0.768 | 0.767 | 0.705 | 0.741 |
| topo precision / recall | 0.782 / 0.705 | 0.822 / 0.720 | 0.825 / 0.717 | 0.734 / 0.678 | 0.802 / 0.689 |
| junction F1 | 0.349 | 0.419 | 0.439 | 0.312 | 0.377 |
| junction precision / recall | 0.249 / 0.585 | 0.372 / 0.479 | 0.415 / 0.468 | 0.212 / 0.594 | 0.326 / 0.446 |
| F1@0.5 / F1@1.0 | 0.698 / 0.869 | 0.695 / 0.869 | 0.696 / 0.869 | 0.685 / 0.856 | 0.681 / 0.856 |
| lanes found | 0.737 | 0.743 | 0.742 | 0.717 | 0.724 |
| duplicates | 0.034 | 0.014 | 0.015 | 0.065 | 0.018 |
| vertices per 100 m | 16.5 | 14.1 | 13.6 | 17.4 | 14.6 |
| heading error (deg) | 8.43 | 8.63 | 8.54 | 8.74 | 9.09 |

**Validity.** `flat` repeats E457.flat: on both seeds the stored VAL dumps are equal in every field on all 873 frames except the timing, and the scores are the same.
The layered arms differ from `flat` only in the link candidates and link records, the wiring's none probability and the delivered headings (the output snap's chord
blend reads the link probabilities, as in E442); positions, existence, node types and kept nodes are equal. Times are not quiet (E461 trained beside): no cost claim.

**Read.** The two gains largely add: the layers give +0.026 on `flat` against +0.036 on the champion. Per frame (seed 0, a scratch count, no record) `skipgap` beats
`flat` by more than 0.02 frame topo F1 in 485 of 873 frames and loses in 12. The layers still buy junction precision with junction recall (0.585 -> 0.479). Their
settings were chosen for the former champion's heads and not re-tuned here.

**Follows.** Nothing is adopted. The adoption of `flat` is asked again after E467 (D215); an adoption with the layers also needs the owner's call on the hard top-8
search inside the skip layer (R1) and the time per frame on an idle GPU (R3).
