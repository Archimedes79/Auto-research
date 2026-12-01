# E454 the pyramid also trained by stage 2's losses: E393's arm on today's recipe

The card is the json block below: `research check <problem> E454` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E454",
 "title": "the pyramid also trained by stage 2's losses: E393's arm on today's recipe",
 "question": "on VAL: with the link curve loss of D182 and no node position loss, does a stage 2 that also trains the pyramid of B' (train_pyr 1, pyr_lr_mult 0.1, as E393's arm p) hold the champion (topo F1 inside the band, no guard broken), and does it bring the link curves closer to the lane lines?",
 "hypothesis": "E393 (2026-11-25, tag v1, summarised in training/architecture.md) trained the pyramid in stage 2 on the recipe of then (with the node position loss): p minus the matched control +0.0016 topo F1 on seed 0 (seed 1 void, a resume), the token loss alone +0.0012 / -0.0004, verdict 'stays frozen'; the pyramid's output moved 2.7 - 2.9 %; the pyramid's gradient at step 50 was 3.345 in total against 0.641 from the head's loss, so B''s own node loss, not the token loss, moves it. What is new since: the link curve loss of D182 and no node position target (the curves move the nodes and headings), and D204 (the owner wants one differentiable training). A gain above the band is not expected after E393. The honest question is non-inferiority: does the pyramid in the loss break nothing, so that E456 may use it? The new mechanism a repeat can show is the curves: the delivered link curves lie 0.234 m from the line, the node head's 0.274 m (E441, lateral_eval); the pyramid's maps and features could pull the node head's positions closer. That reading can be falsified; the topo F1 prediction mostly cannot.",
 "prediction": 0.002,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E450.champ", "note": "reference, no candidate: the champion of D182 (E441.curves' networks) as predicted and scored in E450 (the current evaluator)"},
  "base": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "node_pos": "none", "curve_weight": 1.0}, "gpu_mb": {"stage2": 6000}},
           "note": "the control: the champion's stage 2 (E441.curves' recipe: the stage-1 head e373_cb, no node position loss, the link curve loss, snap and close-token step at delivery) trained again, the pyramid frozen. Same code and time as the arm, so the retraining noise is in the control"},
  "pyr01": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "node_pos": "none", "curve_weight": 1.0, "train_pyr": 1, "pyr_lr_mult": 0.1}, "gpu_mb": {"stage2": 6000}},
            "note": "as base, the pyramid trained with a tenth of the stage-2 learning rate (1e-5), its own clip group; E393 measured +22 / +37 % per step and 5.27 GB reserved against 4.63 GB, so gpu_mb 6000 holds (peak reserved x 954 + 400 = about 5400)"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "curve", "after_step": 500, "above": 1.5}, {"metric": "total", "after_step": 500, "above": 2.6}],
 "note": "D204 (the owner, 2026-12-02: differentiable and trainable end to end in one step). What each outcome triggers: TIE or KEEP = E456 may add a pyramid arm; CUT = the pyramid stays frozen in the one-run cards. The GT is the stored one (the champion's labels; D195 is asked in PLAN_one_step.md section 7); the same arms repeat on the refined parted GT once E453 has decided its chain. Outside the loss, as in the champion (D167): the map snap, the close-token step, the soft layers and every hard step (R1, named). The trainer's own kills (GT-node coverage, active cells, B rise) stay on"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
- D204: one differentiable training from the cached BEV features to the graph. This is its smallest step; the pyramid is the one trainable module the
  stage-2 loss does not reach. E393 said "stays frozen" on an older recipe; D204 asks again with the curve loss, and the answer decides whether the
  one-run cards (E456, E457) may let the pyramid move.
- Cost of the question is small: stage 2 only, no new code, no new stage 0 or stage 1.

## What was seen before
- E393 (tag v1: `bev_fusion_lane_center/experiments/E393_pyramid-trained-by-the-token-loss`; `training/architecture.md`, the row "B' pixel stage pyramid, frozen"):
  topo F1 +0.0012 / -0.0004 for the token loss alone against the same recipe frozen (intervals include 0); arm p +0.0016 [+0.0003, +0.0029] on seed 0, seed 1 void;
  pyramid output moved 2.7 - 2.9 %; step time +22 % / +37 %; 5.27 GB reserved.
- E372 / R6: stage 2 (head + node head) not worse than B' frozen, no gain shown.
- E441: the delivered link curves lie 0.234 m from the lane line (the node head alone 0.274 m).
- Time (E447): stage 2 at 0.33 s a step alone (steps 600 - 1900), 0.39 at the end, 0.65 beside the other seed's stage 1; 20 / 39 min for 3000 steps.

## Prediction and what would refute it
Topo F1 of `pyr01` over `base`: +0.002 (-0.010 .. +0.008). Link-curve distance to the line (`lateral_eval`) 0.234 m -> 0.22 m or lower (-0.02 .. 0.0). Step time
+20 to +40 %, peak GPU about 5.3 GB reserved. Refuted: `pyr01` 0.010 or more below `base` (the drift reading: CUT, the pyramid stays frozen), or the curve distance not
below `base`'s while topo F1 is flat (then the pyramid brings nothing the curves can use).

## Validity checks (before any verdict is used)
- `net/tests/test_e2e_reach.py` green on the files of the snapshot (with `train_pyr 1` the token loss reaches the pyramid's tensors, `lines05` excepted by design).
- `base` repeats the champion: topo F1 within 0.010 of `champ` on both seeds (E447's retrain: +0.0055, TIE); the seeds of `base` within 0.010.
- In `base` the pyramid tensors of the written `b_state` equal the stored B''s bit for bit; in `pyr01` they differ by a few percent (E393: 2.7 - 2.9 %).
- The log shows the pyramid's gradient norm above 0 from the first step in `pyr01`; no ROLLBACK in `train.log` of either arm.

## How the verdict is read
The standard rule against `base`, with the problem's guards. Reported with the verdict: every ratio of E450's table, the link-curve distance to the line
(`evaluation/lateral_eval.py` on each run's dump, as E441), the own-lane reading (D202) for both seeds once its tool exists (until then the scratch script
`temp/steps_explain_2026-12-01/ego_diag.py`), seconds per step and peak GPU memory, and the node gate numbers of B' before and after stage 2.

## Design delta
At an adoption only. R1's last sentence ("today GaussianCaR and the pyramid are frozen (train_pyr 0)") and R6 ("stage 2 head and B' node head together")
change. Inference is unchanged (R3).

## Plan
- No code. After the plan is committed: `research check lane_center E454`; `research start lane_center E454 --seeds 0` first (a pair of runs), then seed 1.
  The GPU slots are shared; the stage-0 chat's runs (E453, about 10 - 12 h) come first when the owner starts them.
- Budget: two trained arms x two seeds x (stage 2 25 - 40 min + predict 3 + evaluate 3) = about 2.5 - 3 GPU hours.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
