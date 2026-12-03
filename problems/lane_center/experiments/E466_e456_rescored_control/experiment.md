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
Judged 2026-12-02 (`research judge lane_center E466 --write`, records commit ac19310c). Score `graph.topo_F1`, split VAL (873 frames, 22 scenes: the judge warns that a scene bootstrap is
narrow below about 30 scenes), 2 seeds, 2000 draws, band 0.010, control `champ` (E441.curves' networks predicted and scored again). `champ` ran on both seeds (predict and evaluate, about 7 min a run, no kill).

**Verdict: `live15k` TIE.** Pooled topo F1 0.7048 -> 0.7128, gain **+0.0081**, interval [+0.0042, +0.0117]; seed 0 0.7022 -> 0.7133 (+0.0111, [+0.0049, +0.0194]), seed 1 0.7072 -> 0.7124 (+0.0051, [-0.0022, +0.0107]).
The prediction (+0.008) is hit. By the judge's rule the gain is inside the band (|gain| < 0.010), so it is a TIE, not a KEEP; the interval lies above 0 pooled, on seed 0, and on seed 1 it includes 0.

- Validity: the control scores 0.70224 / 0.70724, the numbers E450 stored under the evaluator bf49712e5977, so the evaluator change of D206 (to 518b1fbe4116) did not change the champion's score; the evaluation blocks of both arms agree
  (gt_signature 5a92e34113f3, engine 56f4fe59f85ced30, 873 frames); the control's seed spread is 0.0050; no kill, no guard broken.
- Guards (pooled, control -> `live15k`): junction F1 0.3123 -> 0.3097 (-0.0026), F1@1.0 0.8556 -> 0.8594, lanes found 0.7166 -> 0.7221, duplicates 0.0648 -> 0.0556, vertices per 100 m 17.451 -> 17.452.
- Own-lane reading (D202, 873 frames with a start, champion decode; scratch `temp/_session_scratch_e454/ego_diag455.py`): recall / precision at 15 m 0.865 / 0.877 (seed 0) and 0.866 / 0.871 (seed 1) against 0.850 / 0.868 and 0.873 / 0.860 for the champion; at 30 m
  0.819 / 0.800 and 0.807 / 0.796 against 0.786 / 0.786 and 0.825 / 0.783. Forks complete 0.833 and 0.684 against 0.828 and 0.741, branches found 0.856 and 0.739 against 0.850 and 0.810, false forks per frame 0.314 and 0.344 against 0.281 and 0.363. The own lane is on a par with the champion;
  seed 1 finds fewer forks and branches (-0.057 / -0.071), a size that seeds of E455's arms also scatter by (forks complete 0.707 - 0.787), so two seeds cannot tell noise from a pattern.

What was learned: the one run of E456 (random token head, live tokens, B''s node head trained, no cache and no stage 1) reaches the champion's score on VAL and lies slightly above it (+0.008); it is not worse by any measure read here. This answers the card's question
for the stored B' with the pyramid frozen: the cache and stage 1 are not needed for the score. It is a screening, not a design claim: B' and its pyramid are the stored `e292_a`, the GT is the stored one, the interval rests on 22 scenes and two seeds, and
seed 1 of E456 was interrupted and resumed (see E456). The standard of the owner (one network from scratch in one run) is E457's.

What follows: nothing is adopted and the champion does not change (a TIE is no KEEP). E465 takes `E456.live15k` as its control (the same evaluator as its runs). E456's own verdict stays INVALID by the evaluator hash and points to this card.
