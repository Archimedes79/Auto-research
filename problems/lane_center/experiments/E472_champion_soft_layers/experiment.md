# E472 the champion of D219 with the soft output layers

The card is the json block below: `research check <problem> E472` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E472",
 "title": "the champion of D219 (one run from random weights) with the soft output layers",
 "question": "on VAL: do the soft skip-link and gap-closing layers of E450 add topo F1 on the networks of E467 `rand` without breaking a guard, at the delivered thresholds (0.3) or with the threshold 0.4 in the layers and the read-out?",
 "hypothesis": "a gain, smaller than the +0.026 on E457 `flat` (E468): `rand` already delivers fewer duplicates (0.020 against 0.034) and fewer vertices (15.2 against 16.5 per 100 m), so there is less to remove; bought again with junction recall",
 "prediction": 0.018,
 "kind": "compare",
 "control": "rand",
 "seeds": [0, 1],
 "arms": {
  "rand": {"set": {"import_weights": "runs/E467.rand_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "the control: E467 rand's networks byte for byte, predicted and scored again"},
  "skipgap": {"set": {"import_weights": "runs/e472_rand_skipgap_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "primary, named before the runs: the same weights with skip_suppress and close_gaps at E442's settings (t_short 0.3)"},
  "skipgapt04": {"set": {"import_weights": "runs/e472_rand_skipgap_t04_s{seed}", "decode": {"link_thr": 0.4}, "gpu_mb": {"predict": 2000}}, "note": "the layered system of E450 with the threshold 0.4: layers at t_short 0.4, read out at 0.4"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [],
 "note": "ordered by the owner in chat on 2026-12-04 (D220). No training: predict and evaluate of stored networks. The layers' settings are those of E442 / E450 (chosen on TRAIN for the former champion's heads), not re-tuned for this head. VAL was read often: a gain is a result on frames read before. No adoption without the owner"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

Card review: none. The arms are E468's, repeated on another network's weights.

## Why
- E468 (E457 `flat` with the layers, topo F1 0.768) is the highest VAL number on record, E467 `rand` (0.756) the best network without them. Whether
  the layers' gain also adds on `rand` is not measured; D219 names this gap.

## Imported networks
`<runs root>/lane_center/e472_rand_skipgap_s{0,1}` (model.pt sha256 7c14ee6593f5dadd / 0a3c091d6af37b26) and `e472_rand_skipgap_t04_s{0,1}`
(7b940d9d42bb66b3 / 01dbbcf068db194c): `E467.rand_s{0,1}` (4e5b52d090b672c3 / 7c8115de03be0680) with the layers' two settings added to the args, every
tensor equal to the source's (asserted by the writing script; `import.json` in each folder).

## Validity checks (before any verdict is used)
- `rand` repeats E467.rand's stored graph numbers (topo F1 0.7597 / 0.7526, there under evaluator 518b1fbe4116); else stop and find what differs.
- Per frame, the node positions, p_none, node type probabilities and kept nodes of both layered arms equal `rand`'s.

## Design delta
As E468: R1: two fixed soft layers on the wiring (`jtoken.skip_suppress`, `close_gaps`), no parameter, not learned; whether the hard top-8 successor search
inside the skip layer satisfies R1 is the owner's call at an adoption. R7: the read-out's thresholds are then also inside the forward. R3: the layers' time per
frame. DESIGN.md changes only at an adoption.

## Plan
- No new code: branch lane/e472 on top of lane/adopt-rand (f08ec7ed, the code of D219 on today's main; evaluator 28e6878b464e). Imports written as above.
- Runs: predict and evaluate of the three arms, both seeds (6 runs; predict reserves 2000 MiB). TEST is not touched.

## Conclusion
Not run.
