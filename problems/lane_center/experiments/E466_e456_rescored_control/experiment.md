# E466 E456's one run against the champion scored by the current evaluator

The card is the json block below: `research check <problem> E466` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Ready to start; no training, no code. Start authority: the owner's order of 2026-12-02 in chat III ("Plane die Trainings und führe sie nacheinander durch") and the rule of `autoresearch/REFERENCE.md` ("run the control again instead of reusing it"). The starter is `research start`, run by this chat's chain.**

```json card
{
 "id": "E466",
 "title": "E456's one run against the champion scored by the current evaluator",
 "question": "on VAL: how far is the one run of E456 (random token head on live tokens, B''s node head trained, no stage 1, 15000 steps) from the champion of D182 when both are scored by the same evaluator? E456's own judge ended INVALID because its control was scored by the evaluator of before D206.",
 "hypothesis": "the champion's networks give the same numbers under the evaluator 518b1fbe4116 as under bf49712e5977 (D206 recorded the champion's anchor as bit-equal), so the control scores 0.7022 (seed 0) and 0.7072 (seed 1) again and the gain of `live15k` is +0.0111 and +0.0051, a mean of +0.0081: inside the band of 0.010, a TIE by the judge's rule.",
 "prediction": 0.008,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "arms": {
  "champ": {"set": {"import_weights": "runs/E441.curves_s{seed}"}, "note": "the control: the champion of D182 (E441.curves' networks), predicted and scored again, exactly as E450's arm `champ` (delivered read-out D115: short 0.3, long 0.2, keep 0.6, no none gate), now by the current evaluator"},
  "live15k": {"from": "E456.live15k", "note": "E456's one run of 15000 steps, both seeds, stored (evaluator 518b1fbe4116); nothing is run for this arm"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [],
 "note": "No training: predict and evaluate of the stored networks of E441.curves, as in E450. The only change against E456's card is the control's evaluation; the arm is E456's stored one. E456's own judge (2026-12-02 17:19) said INVALID: 'evaluator differs: bf49712e5977 against 518b1fbe4116'; the evaluator changed with D206 (the pixel maps and the sparse map in the GT tool) between E450 and E456. E454 and E455 are in the same position against `E450.champ`; their controls are runs of their own cards."
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
- E456's judge cannot compare arms scored by different evaluators. The stored numbers give +0.0111 (seed 0: 0.7133 against 0.7022) and +0.0051 (seed 1: 0.7124 against 0.7072) by hand, which is a reading, not a verdict. The paired interval over the 22 scenes and the guards need the control scored alike.
- E465 and E463 take `E456.live15k` as their control (the same evaluator as their runs), so they are not affected; E466 is the card that closes E456's own question.

## What was seen before
- E450 scored `champ` with the evaluator bf49712e5977: topo F1 0.7022 / 0.7072. D206 changed the evaluator to 518b1fbe4116 and recorded the champion's anchor as bit-equal (`gt-pixel-maps-in-tool`, 2026-12-02).
- E456 (stored, judged INVALID): `live15k` 0.7133 / 0.7124 under 518b1fbe4116.

## Prediction and what would refute it
Topo F1 of `live15k` against `champ`: +0.008 (+0.003 .. +0.013). Refuted: a control that does not come out at 0.7022 / 0.7072 (then the evaluator change was not bit-equal for the champion and the stored E450 numbers are not comparable to anything scored since: a finding of its own, to the owner), or a gain beyond +0.015 or below 0.

## Validity checks (before any verdict is used)
- `champ` scores 0.7022 / 0.7072 (the anchor: the E450 numbers), else say so before anything else.
- The `evaluation` blocks of `champ` and of `live15k` agree (evaluator 518b1fbe4116, gt_signature 5a92e34113f3, engine 56f4fe59f85ced30, 873 frames), no kill, no guard broken.
- The judge's `control_check` has no problem (seed spread 0.005).

## How the verdict is read
The standard rule: |gain| < 0.010 is a TIE; a KEEP needs the gain beyond the band with both seeds on the same side and the interval above 0. Reported with the interval, the per-seed gains and the own-lane reading of D202 for both arms. A KEEP would go to the D171 review and be asked, never adopted by this chat; the standard of the owner is a network from scratch in one run, and E456 rests on the stored B' (its pyramid frozen), so it is a screening of the one-run head either way.

## Design delta
None.

## Plan
`research check lane_center E466`, `research start lane_center E466` (4 steps of predict and evaluate for two runs; the champion's predict is the same as E450's, about 10 min a run), `research judge lane_center E466 --write`.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
