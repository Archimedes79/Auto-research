# E465 the one run of E456 at 8000 steps instead of 15000

The card is the json block below: `research check <problem> E465` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Starts after E456's seed 1 is scored (the control is E456's stored `live15k` runs). E456 seed 1 FAILED at step 3760 (`OSError` host RAM in a loader worker) and was resumed from its step-3500 checkpoint; it waits for 6000 MiB of GPU memory behind E453, so the start date is open. Start authority: the owner's order of 2026-12-02 in chat III ("Plane die Trainings und führe sie nacheinander durch"); the starter is `research start`, run by this chat's chain script, one run after another. Code: none, the options of E456 (`head_init`, `none_weight`, `node_lr_mult`, `curve_ramp`, `guard_ratio`) are in main.**

```json card
{
 "id": "E465",
 "title": "the one run of E456 at 8000 steps instead of 15000",
 "question": "on VAL: does the one run of E456 (random token head on live tokens, B''s node head trained, no stage 1) keep its score when its schedule is cut from 15000 to 8000 steps, so that it costs about 53 min at the quiet rate of 0.40 s/step (E456 seed 0, steps 6000 - 15000) instead of 100 min? E456 seed 0 took 140 min under load (0.74 - 1.0 s/step in steps 1 - 5000). A 4000-step arm shows where the edge lies.",
 "hypothesis": "E456 seed 0's logged losses are nearly flat from about step 5000: the mean of the ten rows per 1000 steps is `curve` 0.356 (steps 3000 - 4000), 0.343 (7000 - 8000), 0.333 (14000 - 15000) and `nll_s` 0.111, 0.105, 0.099 (single rows scatter 0.18 - 0.53 and 0.03 - 0.19; 0.2765 and 0.069 at step 8000 are minima). The learning rate is 0.49e-3 at step 8000 and the last 1000 steps with the rate falling to 0 show no gain in `curve`. A run planned for 8000 steps anneals earlier, but E455 did not find that a shorter cosine reaches the long run: its half stage 1 ended at a higher loss (total 0.409 / 0.438 against 0.363 / 0.376) and at -0.0061. A run that costs half as much is the cheapest way to find out how far one-run training can be made cheaper (the owner's question of 2026-12-02: not optimisable?). The arms are not a pure rescale: the head's internal switch at 1000 training forwards (`jtoken.py`) does not scale with the steps (1/8 of the run instead of 1/15), and the curve ramp is scaled with the steps (5000 -> 2700 -> 1350).",
 "prediction": -0.008,
 "kind": "compare",
 "control": "live15k",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "live15k": {"from": "E456.live15k", "note": "the control: E456's one run of 15000 steps (both seeds, stored, judged in E456), the same code and the same B', head seed and labels as the arm"},
  "live8k": {"set": {"stage2": {"head_init": "random", "none_weight": 0.25, "steps": 8000, "lr": 0.001, "node_lr_mult": 0.1, "curve_weight": 1.0, "curve_ramp": 2700, "guard_ratio": 1.5, "node_pos": "none"}, "gpu_mb": {"stage2": 5300}},
             "note": "E456's recipe at 8000 steps: the cosine schedule and its warm-up scale with the steps, the curve ramp 0 -> 1 over the first 2700 steps (a third, as 5000 of 15000), everything else as `live15k`. gpu_mb 5300 instead of 6000: E456's peak was 4.13 GB allocated and 4.64 GB reserved (a scheduling value, not part of the result)"},
  "live4k": {"set": {"stage2": {"head_init": "random", "none_weight": 0.25, "steps": 4000, "lr": 0.001, "node_lr_mult": 0.1, "curve_weight": 1.0, "curve_ramp": 1350, "guard_ratio": 1.5, "node_pos": "none"}, "gpu_mb": {"stage2": 5300}},
             "note": "the same at 4000 steps (curve ramp 1350, a third of the run): a second point, so that a CUT at 8000 still shows where the edge lies, as E455's third did; about 27 min a run at the quiet rate"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 800, "above": 0.5}, {"metric": "nll_s", "after_step": 1600, "above": 0.35}, {"metric": "curve", "after_step": 4300, "above": 0.8}],
 "note": "D204 and the owner's question of 2026-12-02 about how far the training can be made cheaper. The kill levels are E456's (nll_s 0.5 after 1500, 0.35 after 3000, curve 0.8 after 8000) with the after_step values scaled x 8000/15000 and the levels unchanged (a kill reads every logged row from its after_step on, not one); the largest single rows of E456 seed 0 after those steps are nll_s 0.222 / 0.194 and curve 0.527, so a healthy run does not fire them. The trainer's fixed-step kills (H_LATE 1500 - 2000, B_RISE, COV_DROP, NACT_RISE) are not scaled and were silent in E456 seed 0. For `live4k` the `curve` kill (after step 4300) cannot fire. The GT is the stored one; B' is the stored e292_a with its pyramid frozen, so this is a screening of a shorter schedule, not the from-scratch network (E457 is)"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
- The owner asked on 2026-12-02 whether the training time cannot be optimised. The measured picture: the step is 0.33 - 0.39 s alone and 0.56 - 1.04 s on the shared box, the profile has no bit-equal waste, stage 1 of the staged chain was halved in E455 (TIE -0.0061, not shown free). The number of steps of the one run is the one lever not yet tried, and E456 seed 0's loss curves flatten from about step 8000.

## What was seen before
- E456 seed 0 (`E456.live15k_s0`): VAL topo F1 0.7133 against the champion's 0.7022. Time: `s_per_step` in the log is a running mean over the whole run (0.56 at step 15000 is the whole-run mean, 8366 s = 140 min); from the row timestamps the run took 0.74 - 1.0 s/step in steps 1 - 5000 under load and 0.39 - 0.44 s/step in steps 6000 - 15000. Cost is read only between runs that had a quiet box.
- E455: a half stage 1 (6000 of 12000 steps, so 9000 head steps against 15000) cost 0.006 (lower end of the interval -0.0118), a third (7000 head steps) cost 0.017 with `lanes_found` broken; 8000 live steps lies between them (interpolation about -0.011), 4000 below.
- E456 seed 1 was interrupted at step 3760 (host RAM) and resumed from its step-3500 checkpoint; the loader reshuffles on a resume, so it is not an uninterrupted seed twin of seed 0.

## Prediction and what would refute it
Topo F1 against `live15k`: `live8k` -0.008 (-0.018 .. +0.002), `live4k` -0.025 (-0.045 .. -0.010); the prediction is calibrated on E455's step curve (head steps 15000 / 9000 / 7000 gave 0 / -0.0061 / -0.0168). Refuted: `live8k` within 0.003 of `live15k` on both seeds (then the schedule is shorter for free and E457's step count is worth cutting), or below -0.020 (then the edge lies above 8000). Readings: gain at or above -0.010, interval lower end at or above -0.010 and no guard broken = passes; gain inside the band but the lower end below -0.010 = TIE, not shown free (as E455's `s1half`); gain below -0.010 with the interval below 0 = CUT; an interval that includes 0 with a gain beyond the band = INCONCLUSIVE, which needs a seed 2 of both arms (`E456.live15k_s2` does not exist: the card then ends there). The control's seed spread is the noise reference and both per-seed gains must lie inside the band.

## Validity checks (before any verdict is used)
- `live15k` is E456's stored two seeds; the seeds of the control within 0.010 (`max_seed_spread`).
- Every run's `stage2/config.json` holds `steps` 8000 (4000), `curve_ramp` 2700 (1350) and `head_init` random; `curve_w` in `log.jsonl` is 0.037 at step 100, 0.4815 at 1300, 0.5185 at 1400, 1.0 at 2700 and later (`live4k`: 1.0 from 1350).
- No ROLLBACK in `train.log`.
- The judge does not check the commit of a `from` run: `git diff 92ed7ab6..<E465 snapshot> -- problems/lane_center/net problems/lane_center/training problems/lane_center/evaluation problems/lane_center/data autoresearch/research` shows nothing on the stage-2 path without `--ctx` (the changes since E456's commit are `context.py` and E463's `--ctx` assert and logging in `jlive_train.py`).
- The `evaluation` block of the control's `result.json` (evaluator 518b1fbe4116, gt_signature 5a92e34113f3, engine 56f4fe59f85ced30, 873 frames) equals that of E465's runs; otherwise the judge says INVALID.
- E456's run folders stay until E465 is judged: `compute` reads their stored predictions.

## How the verdict is read
The standard rule against `live15k` with the problem's guards. The judge calls |gain| < 0.010 a TIE whatever the interval; as in E455 the wanted result is read from the record: a TIE whose paired interval's lower end lies above -0.010 and no broken guard. Reported: that interval, wall minutes and seconds per step labelled with the machine's load, the own-lane reading of D202 (both seeds).

## Design delta
None; at an adoption only the step count of the one-run recipe.

## Plan
- No code. `research check lane_center E465`, the critic's card review (REVISE 2026-12-02, its edits are in this text; the `live4k` arm is the critic's optional suggestion), then `research start lane_center E465 --arms <arm> --seeds <n>` for one run at a time (order: `live8k` seed 0, `live4k` seed 0, `live8k` seed 1, `live4k` seed 1), started by this chat's chain script when the run before it is finished. The start authority is the owner's order of 2026-12-02 (see the status line); the date is open until E456 seed 1 has run.
- Budget at the quiet rate (0.40 s/step): `live8k` 53 min, `live4k` 27 min a run, so about 2.7 h for both arms and both seeds, plus predict and evaluate 6 - 11 min a run; a side-by-side run at two jobs ran at about 0.65 s/step in E447. The loader may fail again for host RAM (E456 seed 1 did): the chain script resumes a failed run twice.

## Conclusion
Judged 2026-12-03 (`research judge lane_center E465 --write`, records commit 4a2648c1). Score `graph.topo_F1`, split VAL (873 frames, 22 scenes: the judge warns that a scene bootstrap is narrow below about 30 scenes), 2 seeds, 2000 draws, band 0.010, control `live15k` (E456's stored runs).

| arm | pooled topo F1 | gain | interval | seed 0 | seed 1 | verdict |
|---|---|---|---|---|---|---|
| `live15k` | 0.7128 | | | 0.7133 | 0.7124 | control |
| `live8k` | 0.7046 | -0.0082 | [-0.0115, -0.0048] | 0.7055 (-0.0078, [-0.0150, -0.0018]) | 0.7038 (-0.0086, [-0.0141, -0.0026]) | TIE |
| `live4k` | 0.6919 | -0.0210 | [-0.0306, -0.0107] | 0.6962 (-0.0171, [-0.0258, -0.0082]) | 0.6876 (-0.0248, [-0.0375, -0.0095]) | CUT |

**`live8k`: TIE, not shown free** (the card's reading): the gain is inside the band and no guard is broken, but the interval's lower end lies below -0.010, and the whole interval lies below 0: half the steps cost a small, real amount on both seeds.
**`live4k`: CUT**, and the guard `graph.lanes_found` is broken (0.7221 -> 0.7068, worse by 0.0152).
Prediction: `live8k` -0.008 is hit; `live4k` -0.021 lies inside the text's range (-0.045 .. -0.010) near its -0.025 (the judge's `prediction_hit` false for `live4k` compares with the card's one `prediction` field, which is `live8k`'s). Neither refutation of the card applies.

- Validity: the control's seeds differ by 0.0009; every run's `stage2/config.json` holds its steps, ramp and `head_init` random; `curve_w` reads as the card says; no ROLLBACK, no resume, no kill; the code since E456's commit 92ed7ab6 changed only the `--ctx` path (`context.MapFuse` keeps its delta in a variable, the assert and the logging of E463); the evaluation blocks of the control and the arms agree (evaluator 518b1fbe4116, gt_signature 5a92e34113f3, engine 56f4fe59f85ced30).
- Guards (pooled, control -> `live8k` / `live4k`): junction F1 0.3097 -> 0.3118 / 0.3061, F1@1.0 0.8594 -> 0.8566 / 0.8501, lanes found 0.7221 -> 0.7189 / 0.7068, duplicates 0.0556 -> 0.0590 / 0.0569, vertices per 100 m 17.45 -> 17.52 / 17.73.
- Time (stage 2, one run at a time on the GPU unless said): `live8k` 50.5 / 48.9 min (0.38 / 0.36 s/step; seed 0 had two probe runs of E457 beside it for about 12 min), `live4k` 22.6 / 27.2 min (0.33 / 0.40 s/step; seed 1 ran partly beside E459). E456's 139.9 / 95.4 min were measured under heavier load (seed 1 also resumed), so the halving is read from the steps and s/step, not from these two numbers. Peak GPU memory reserved 4.64 GB.
- Own-lane reading (D202, 873 frames with a start, champion decode, mean of the two seeds; scratch `temp/_session_scratch_e454/ego_diag455.py`), control / `live8k` / `live4k` / champion: recall at 15 m 0.866 / 0.871 / 0.872 / 0.862 and at 30 m 0.813 / 0.815 / 0.820 / 0.806; precision at 15 m 0.874 / 0.858 / 0.861 / 0.864 and at 30 m 0.798 / 0.781 / 0.781 / 0.785; false forks per frame 0.329 / 0.361 / 0.389 / 0.322 (more with fewer steps on both seeds). Forks complete 0.759 / 0.721 / 0.719 / 0.785 scatter between seeds by more (0.68 - 0.83) than between the arms. So the shorter runs keep the own lane's recall and lose precision.

What was learned: the loss curves of E456 flattening from about step 5000 did not mean the score had settled; the schedule cannot be cut for free. 8000 steps are a trade of about -0.008 topo F1 (and more false forks) for half of the stage-2 time, which may suit screening runs; 4000 steps are too few.

What follows: nothing is adopted and the champion does not change. The one-run recipe keeps 15000 steps; E457 keeps its 20000. A screening on the stored B' with its pyramid frozen, not a claim about the from-scratch network.
