# E465 the one run of E456 at 8000 steps instead of 15000

The card is the json block below: `research check <problem> E465` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Ready after E456's seed 1 is scored (the control is E456's stored `live15k` runs). Code: none, the options of E456 (`head_init`, `none_weight`, `node_lr_mult`, `curve_ramp`, `guard_ratio`) are in main.**

```json card
{
 "id": "E465",
 "title": "the one run of E456 at 8000 steps instead of 15000",
 "question": "on VAL: does the one run of E456 (random token head on live tokens, B''s node head trained, no stage 1) keep its score when its schedule is cut from 15000 to 8000 steps, so that it costs about 50 min instead of 95 - 190 min?",
 "hypothesis": "E456 seed 0 reached its low losses early and kept them: `curve` 0.2802 at step 1000, 0.2765 at 8000, 0.2925 at 15000; `nll_s` 0.069 at 8000, 0.096 at 15000 (single logged rows, noisy, the learning rate is still 0.5e-3 at 8000 and decays to 0 at 15000). The cosine schedule of a run planned for 8000 steps decays earlier and may reach what the long run reaches late, as stage 1 of E455 did for its half. A run that costs half as much is the cheapest way to find out how far one-run training can be made cheaper (the owner's question of 2026-12-02: 'not optimisable?'). The arm is not a pure rescale: the head's internal switch at 1000 training forwards (`jtoken.py`) does not scale with the steps (1/8 of the run instead of 1/15), and the curve ramp is scaled with the steps (5000 -> 2700).",
 "prediction": -0.004,
 "kind": "compare",
 "control": "live15k",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "live15k": {"from": "E456.live15k", "note": "the control: E456's one run of 15000 steps (both seeds, stored, judged in E456), the same code and the same B', head seed and labels as the arm"},
  "live8k": {"set": {"stage2": {"head_init": "random", "none_weight": 0.25, "steps": 8000, "lr": 0.001, "node_lr_mult": 0.1, "curve_weight": 1.0, "curve_ramp": 2700, "guard_ratio": 1.5, "node_pos": "none"}, "gpu_mb": {"stage2": 5300}},
             "note": "E456's recipe at 8000 steps: the cosine schedule and its warm-up scale with the steps, the curve ramp 0 -> 1 over the first 2700 steps (a third, as 5000 of 15000), everything else as `live15k`. gpu_mb 5300 instead of 6000: E456's peak was 4.13 GB allocated and 4.64 GB reserved (a scheduling value, not part of the result)"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 800, "above": 0.5}, {"metric": "nll_s", "after_step": 1600, "above": 0.35}, {"metric": "curve", "after_step": 4300, "above": 0.8}],
 "note": "D204 and the owner's question of 2026-12-02 about how far the training can be made cheaper. The kill levels are E456's (nll_s 0.5 after 1500, 0.35 after 3000, curve 0.8 after 8000) scaled to the 8000 steps (x 8000/15000, rounded); E456 seed 0's rows were far below them (nll_s 0.154 at 1500, 0.135 at 3000, curve 0.2765 at 8000). The GT is the stored one; B' is the stored e292_a with its pyramid frozen, so this is a screening of a shorter schedule, not the from-scratch network (E457 is)"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
- The owner asked on 2026-12-02 whether the training time cannot be optimised. The measured picture: the step is 0.33 - 0.39 s alone and 0.56 - 1.04 s on the shared box, the profile has no bit-equal waste, stage 1 of the staged chain was halved in E455 (TIE -0.0061, not shown free). The number of steps of the one run is the one lever not yet tried, and E456 seed 0's loss curves flatten from about step 8000.

## What was seen before
- E456 seed 0 (`E456.live15k_s0`): VAL topo F1 0.7133 against the champion's 0.7022; s per step 0.96 (step 500) falling to 0.56 (step 15000) under varying load.
- E455: a half stage 1 (6000 of 12000 steps) cost 0.006 (lower end of the interval -0.0118), a third cost 0.017 with `lanes_found` broken.

## Prediction and what would refute it
Topo F1 of `live8k` against `live15k`: -0.004 (-0.015 .. +0.005). Refuted: below -0.010 (the shorter run loses what the long one has) or a kill on both seeds.

## Validity checks (before any verdict is used)
- `live15k` is E456's stored two seeds; the seeds of the control within 0.010 (`max_seed_spread`).
- Every run's `stage2/config.json` holds `steps` 8000, `curve_ramp` 2700 and `head_init` random; `curve_w` in `log.jsonl` is 0.5 near step 1350 and 1.0 from step 2700.
- No ROLLBACK in `train.log`.

## How the verdict is read
The standard rule against `live15k` with the problem's guards. The judge calls |gain| < 0.010 a TIE whatever the interval; as in E455 the wanted result is read from the record: a TIE whose paired interval's lower end lies above -0.010 and no broken guard. Reported: that interval, wall minutes and seconds per step labelled with the machine's load, the own-lane reading of D202 (both seeds).

## Design delta
None; at an adoption only the step count of the one-run recipe.

## Plan
- No code. `research check lane_center E465`, the critic's card review, then `research start lane_center E465` once E456's seed 1 is scored. Budget: 2 runs x about 50 min alone (8000 x 0.39 s) + predict and evaluate 6 - 11 min.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
