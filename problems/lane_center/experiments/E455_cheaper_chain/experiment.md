# E455 the same champion with less time: halved stages

The card is the json block below: `research check <problem> E455` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E455",
 "title": "the same champion with less time: stage 1 at a half and a third of its steps",
 "question": "on VAL: does the token head trained from the stored token cache for 6000 or 4000 steps instead of 12000 (stage 1 of the base config, then stage 2 as the champion's) stay within the noise band of the champion, so that every later card's chain can be shorter?",
 "hypothesis": "stage 1 is 39 - 40 min of a chain of 148 - 165 min (E447) and is GPU-bound at 0.18 - 0.20 s a step. Its loss falls slowly late in the run (total 0.402 at step 6000, 0.366 at 12000, seed 0 of E447) but the cosine schedule contributes much of that fall: a run planned for 6000 steps decays its learning rate by step 6000 and reaches a lower loss than step 6000 of the long run. Whether the head's later quality (stage 2 follows and repairs part of it) loses anything is the question. The arms are not a pure rescale: the head's internal switch at 1000 training forwards (`jtoken.py`) does not scale with the steps, it is 1/12, 1/6 and 1/4 of stage 1 for s1full, s1half and s1third. A TIE is the wanted result: it is the time saving (read as in 'How the verdict is read').",
 "prediction": -0.003,
 "kind": "compare",
 "control": "s1full",
 "seeds": [0, 1],
 "steps": ["stage1", "stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E450.champ", "note": "reference, no candidate: the champion of D182 (E441.curves' networks), predicted and scored in E450 (the current evaluator). Its head e373_cb is stage 1 of 12000 steps"},
  "s1full": {"set": {"stage2": {"node_pos": "none", "curve_weight": 1.0}},
             "note": "the control: the base config's stage 1 (12000 steps, bs 8, lr 1e-3, on the stored cache e292_a), stage 2 as E441.curves from that run's own head. Same code and the same stage 2 as the arms; the only difference is the length of stage 1. It may reproduce e373_cb bit for bit (stage 1 is seeded): then it is also a reproducibility check"},
  "s1half": {"set": {"stage1": {"steps": 6000}, "stage2": {"node_pos": "none", "curve_weight": 1.0}},
             "note": "stage 1 for 6000 steps (the cosine schedule and the warm-up scale with the steps), the rest as s1full"},
  "s1third": {"set": {"stage1": {"steps": 4000}, "stage2": {"node_pos": "none", "curve_weight": 1.0}},
              "note": "stage 1 for 4000 steps"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 2000, "above": 0.5}, {"metric": "curve", "after_step": 500, "above": 1.5}],
 "note": "D204 and the owner's order of 2026-12-02 to find out how far such a training can be made cheaper. Time is the second result: seconds per step and wall minutes of every stage are read from the logs and labelled with the load of the machine (E447's timings were taken on a shared one; its alone rates are 0.15 s a step for stage 1, 0.33 s for stage 2). Stage 2's length (20 min) is not an arm: halving it saves 10 min a run and is not worth a card. The GT is the stored one"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
- The chain costs 148 - 165 min per seed (E447): stage 0 71 - 77 min, token cache 5, stage 1 39 - 40, stage 2 20 - 39, predict and evaluate 6 - 11.
  Stage 0 is covered by D189 and E447; stage 1 is the next largest part and the one a card can shorten without new code.
- Every later card that trains from stage 1 on (the refined GT of E453, the road tokens of D200) pays it again. Stage 1 alone runs at 0.15 s a step (about
  30 min for 12000 steps; the 39 - 40 min of E447 are the rate of two stage 1 side by side, 0.20 s), so a halved stage 1 saves 10 - 20 min a run.

## What was seen before
- E447 (seed 0 / 1): stage 1 12000 steps, 39 / 40 min, 0.179 / 0.202 s a step on average, 2.1 GB of GPU. Seed 0 ran alone at 0.148 - 0.151 s a step for its
  first steps and at 0.195 - 0.206 s once seed 1's stage 1 ran beside it (34 min of overlap): a pair of stage 1 costs each about 30 % more, so two side by side
  give about 1.5 times the throughput, not 2. A stage 2 beside a stage 1 ran at 0.65 s against 0.33 s alone (no gain). Loss `total` at step 2000 / 4000 / 6000 / 12000: 0.490 / 0.439 / 0.402 / 0.366 (seed 0).
- `nll_s` at step 1000 / 2000 / 3000: 0.14 / 0.20 / 0.10 (seed 0), 0.15 / 0.12 / 0.13 (seed 1): the kill (0.5 after 2000) is about 2.5 times the observed.

## Prediction and what would refute it
Topo F1 against the control `s1full`: `s1half` -0.003 (-0.010 .. +0.005); `s1third` -0.006 (-0.015 .. +0.003); junction F1 and lanes found within 0.01. `s1full`
against `champ` (reference): +0.003 (+/-0.010, the retraining noise of E447: +0.0055). Refuted: `s1half` more than 0.010 below `s1full` with its paired interval also below 0 (the judge's CUT; with an interval that includes 0 the judge says INCONCLUSIVE and a third seed decides). If `s1half` passes and `s1third` is a TIE whose interval's lower end is below -0.010, `s1third` is reported and not adopted. The `champ` arm is read by the judge as `champ` minus `s1full`, the opposite sign of the line above.

## Validity checks (before any verdict is used)
- `s1full` within 0.010 of `champ` on both seeds (reported; it is no gate of the verdict, the verdict is against `s1full`).
- Every run's `stage1/config.json` holds the arm's step count and the cache `e292_a` (the stored one); stage 2's `head_run` is the run's own stage 1.
- The seeds of `s1full` within 0.010 (`max_seed_spread`).

## How the verdict is read
The standard rule per arm against `s1full` with the problem's guards: the only verdict. The judge calls |gain| < 0.010 a TIE whatever the interval, so a TIE is
the band, not a test of non-inferiority. The wanted result is read from the record by the owner: a TIE whose paired interval's lower end lies above -0.010
and no broken guard. Reported: that interval per arm, wall minutes and seconds per step of stage 1 and stage 2, the own-lane reading of D202 for both seeds
once its tool exists (until then the scratch script `ego_diag.py`), and the loss at the end of stage 1 per arm.

## Design delta
None at an adoption of a shorter schedule except the base config's `stage1.steps` (one number) and the text of R6 that names the three stages' lengths
(it does not name them today).

## Plan
- No code. After the plan is committed: `research check lane_center E455`; `research start lane_center E455`. At most two GPU jobs at once (PROBLEM.md); the
  scheduler pairs a stage 1 (2600 MiB) with a stage 2 (6000) or another stage 1.
- D205: this chat starts the card right after E454, before E453. D189 timing step (2026-12-02, about 200 steps, load 4 - 16 from other chats, no code changed): stage 1 0.14 - 0.19 s a step, 2.14 GB allocated, 2.28 GB reserved; no waste found that can be removed bit for bit.
- Budget at the alone rates (stage 1 0.15 s, stage 2 0.33 s a step): s1full about 55 min, s1half about 40, s1third about 36 per seed, about 4.5 GPU hours for
  both seeds; the wall time depends on the pairing (a stage 2 beside a stage 1 ran at twice its alone step time in E447).

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
