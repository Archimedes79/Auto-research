# E460 the sigma chain with the new pyramid: 4 m context and a pixel scale in an extra stage 0 part, then the back half, against the same chain without them

The card is the json block below: `research check <problem> E460` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E460",
 "title": "the sigma chain with the new pyramid: 4 m context and a pixel scale in an extra stage 0 part, then the back half, against the same chain without them",
 "question": "on VAL: when the stored B' is trained one more part (stage 0 part e293: first 1500 steps that train only the additions, one round of self-attention on the 4 m level of the pyramid (`ctx4`) and a Laplace scale across the line at every 1 m pixel (`pix_sigma`), then E292's phases 3 4 5 6 9 on the changed maps), and the run's own token cache, stage 1 and stage 2 follow with the back half of the sigma chain (token scale, fusion, Laplace NLL, anchor), are the delivered lines more accurate (F1@0.5, heading error, vertices per 100 m) without losing topo F1, than after the same extra stage 0 part without the additions and the same chain without the back half; and does the new pyramid add to the back half (E459)?",
 "hypothesis": "(1) Topo F1 does not move (predicted chain_x minus ctrl0 about 0.00; a loss of more than 0.01 is a CUT): the additions start as the stored maps (the output projection of the attention is zero, the pixel scale a bias of 0.3 m on a zero-weight conv: the maps of the changed pyramid equal the stored ones bit for bit before phase 10), and the node head is re-trained on the changed maps by the same E292 phases in both arms. ctrl0 is the right control: E447 showed a chain from random weights within the band of the champion (TIE), so the extra part itself may move the numbers, and only a control with the same extra steps and the same own cache, stage 1 and stage 2 separates that from the additions. (2) Geometry, pre-registered (PLAN_sigma_chain.md section 4): F1@0.5 up (the champion 0.68 - 0.69: the aim is +0.02), the heading error down (8.6 degrees: the aim -0.5 degrees), vertices per 100 m not more than before (17.3), lanes found and F1@1.0 not more than 0.01 below the control's. The 4 m context lets a token see the road around it (25 x 25 cells), the pixel scale gives every token a certainty read from the maps (the token scale head reads it as an input, `tok_sigma` 2 with `pix_sigma` on). (3) Does the pyramid add to the back half: D = (chain_x - ctrl0) - (chain_a - ctrl2) on topo F1 and on F1@0.5, from E459's chain_a and ctrl2, with its interval (the scene bootstrap of the judge): the lower end above 0 says the new pyramid adds, the upper end below +0.010 says at most a little; anything else is not resolved by 22 scenes and 2 seeds (the likely outcome). (4) Calibration as in E459 (`calib_eval`, a pass: mean |r| / b in [0.8, 1.25] outside the intersections and Spearman >= 0.3 there) and, for chain_x, the pixel scale's z1 (mean r / b1 on 150 VAL frames). (5) Cost: +93,528 parameters (+4.0 % of 2.323 M: ctx4 93,412, logb1 49, the scale head with the pixel input 66, the common scale 1), about +0.7 - 1.2 ms per frame (an estimate from the shapes), against the bars of +0.3 M and +3 ms; measured by the predict step on a quiet GPU only",
 "prediction": 0.0,
 "kind": "compare",
 "control": "ctrl0",
 "seeds": [0, 1],
 "steps": ["stage0", "tokens", "stage1", "stage2", "predict", "evaluate"],
 "arms": {
  "ctrl0": {"set": {"stage0": {"enabled": 1, "e271_from": "runs/e271_a_s{seed}", "e292_from": "runs/e292_a_s{seed}", "e293": {"phases": [3, 4, 5, 6, 9], "steps": [3000, 2500, 1000, 750, 1000]}}, "tokens": {"enabled": 1}},
            "note": "the control: the stored B' (runs/e292_a_s{seed}) trained the extra part e293 WITHOUT additions (E292's phases 3 4 5 6 9 and steps again, from the stored model.pt; the E271 grid head is the stored one, the gates read it), then the run's own token cache, stage 1 and stage 2 (the champion's recipe on its own head), no scale"},
  "chain_x": {"set": {"stage0": {"enabled": 1, "e271_from": "runs/e271_a_s{seed}", "e292_from": "runs/e292_a_s{seed}", "e293": {"phases": [10, 3, 4, 5, 6, 9], "steps": [1500, 3000, 2500, 1000, 750, 1000], "ctx4": 1, "pix_sigma": 1}}, "tokens": {"enabled": 1},
                      "stage2": {"tok_sigma": 1, "fuse": 1, "nll": 1, "anchor_weight": 0.3}, "gpu_mb": {"stage2": 6500}},
              "note": "the change: the same extra part with the additions: phase 10 first (1500 steps at lr 1e-3, only pyr.ctx4.* and pyr.logb1.* train, the pixel loss + the pixel NLL), then E292's phases on top of the changed maps; the same own cache and stage 1; stage 2 with the back half of E459's chain_a (tok_sigma, fuse, nll, anchor_weight 0.3); the scale head reads the pixel scale at the token (derived from the B' that has pix_sigma); gpu_mb.stage2 6500 until the smoke run says otherwise"}
 },
 "rule": {},
 "kill": [{"metric": "curve", "after_step": 500, "above": 1.0},
          {"metric": "curve_lat", "after_step": 500, "above": 0.9},
          {"metric": "total", "after_step": 500, "above": 2.1},
          {"metric": "e293.p10.gate_centre_f1", "after_step": 0, "below": 0.89},
          {"metric": "e293.p3.gate_node_f1", "after_step": 0, "below": 0.73},
          {"metric": "e293.p3.gate_node_prec_2m", "after_step": 0, "below": 0.87},
          {"metric": "e293.p3.gate_node_rec_2m", "after_step": 0, "below": 0.85}],
 "note": "ordered by the owner in chat on 2026-12-02 (the chain of the owner's drawing with the new pyramid, in detail, executable overnight; PLAN_sigma_chain.md); not a decided row of DECISIONS.md yet. THE START OF ITS RUNS WAITS FOR THE OWNER'S WORD (`research start` is not run by the coder). The verdict is the standard rule on topo F1 with the guards, chain_x against ctrl0 (the pyramid and the back half together against the same extra stage 0 part, cache, stage 1 and stage 2 without them). The card does not depend on E459 (its queue place only follows it); E459's arms and the champion (E451.champ, E442.champ numbers on file) are references read by script, no verdicts; the difference of the two effects D is read beside the verdict. e271_from / e292_from take the stored grid head and B' of the seed (imported weights, named in _weights_from): the parts e271 - e292 are not trained, only e293. The kill rules: the three of E459 (stage 2; see there for their reasons), and the four of stage 0 on e293's own rows (a rule whose metric is not in a row is skipped, so one list serves both arms: ctrl0 has no phase 10): the centre-F1 gate of phase 10 (the gate's pass line is E271's 0.916 minus 0.02; the stored pyramid reads 0.910 - 0.915 and phase 10 must not lower it: below 0.89 kills), and E447's node gates of phase 3 (healthy runs 0.785 / 0.919 / 0.909 node F1 / precision / recall within 2 m; thresholds 0.73 / 0.87 / 0.85 sit 0.05 below). Not rules, read from the logs: the norm of pyr.ctx4.proj.weight at the end of phase 10 (below 1e-2: ctx4 not engaged), fuse_share (zero for the whole run: the fusion never engaged), curve_z. A ctx4 on the 4 m level is the same idea as the road chat's context block (PLAN_road_tokens.md block 5): a network with both has two 4 m attention rounds, the two cards must not be combined without a decision, and a road head trained on the champion's pyramid is not valid on chain_x. A chain_x run is read afterwards with calib_eval (the control has no scale)"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
E459 asks the back half of the sigma chain on the stored pyramid. The owner's drawing asks for more: the pyramid itself should carry context and an
uncertainty (PLAN_sigma_chain.md section 2, stages 2 - 4): one round of self-attention on the 4 m decoder level (25 x 25 cells, a learned relative position bias,
the output projection zero), and one more map, the log of a Laplace scale across the line at every 1 m pixel, trained by a pixel NLL on the pixels where the lane
target is (its residual detached: it trains the scale, never an offset). Both are warm-started from the stored B' (E292), so that what the stored pyramid knew
stays and a short stage 0 part trains the additions and the node head on the changed maps. This costs a stage 0 part, so the control must pay the same: ctrl0
trains the same part without the additions (E447 trained the chain from random weights to the champion's level, TIE; the extra part may move the numbers by itself).
- Time (one GPU slot, a quiet box; stage 0 reserves 8100 MiB and stage 2 6000 MiB, so they never overlap): the extra part about 19 min (chain_x) / 16 min (ctrl0) with
  its gates (phase 10 about 3 min at 0.12 s a step, then E292's phases 15 min), the cache 5 min, stage 1 40 min, stage 2 30 min, predict + evaluate 10 min: about
  2 h a run, 4 runs 8 h. E460 needs a night of its own; E459 alone fits any night.
- A cheaper part, if it must shrink (the node gate decides, both arms alike): phases [10, 3, 9], steps [1500, 1500, 1000] (not this card).

## Design delta
The rules of DESIGN.md this experiment touches (all switches default off; with every switch off the base config is the champion):
- **R1** (end to end, hard steps named): as E459 (the parent index of the fusion, `fuse_window`, `fuse_thr`, `COS_MIN`, `LAT_MAX`, named; the values differentiable; `fuse_rounds` 1: rounds > 1 is not used, it does not converge); the
  attention on the 4 m level and the pixel scale are soft maps (no hard step); the pixel NLL and the output loss reach the additions.
- **R14** (the GT gives lines, no target points): the NLL across the line only, in the output curve loss, the token anchor and the pixel loss (the pixel residual is
  the lateral one of `pos="lateral"`, D175); the anchor and the pixel NLL train the scale only (residual and position detached): no term besides the curve loss moves
  a node position, the pixel offsets keep their own L_off.
- **R3** (simple, cheap, fast): the bars +0.3 M parameters and +3 ms per frame over the champion; chain_x +93,528 parameters (+0.094 M), about +0.7 - 1.2 ms (estimate),
  measured by the predict step on a quiet GPU. The additions are not free of stage 0 time: the extra part is 16 - 19 min per seed.
- **R6** (three-stage training): stage 0 gets a part after e292, `stage0.e293` (off while its phases are empty), with a new phase 10 that trains only the additions
  (`pyr.ctx4.*`, `pyr.logb1.*`; the stored pyramid frozen), and `stage0.e292_from`, a finished B' run that replaces the parts e271 - e292 (needs e271_from; the gates read the E271 head).
  The changed text of R6 at an adoption (not from this card): "stage 0 ... then, optionally, one part on the pyramid's additions (context, pixel scale) with the stored B' as its start".

## Plan
- Code, default off, with its tests (PLAN_sigma_chain.md 6.3 - 6.6): as E459, plus `net/model/pyramid.py` (`CtxAttn`, `logb1`, `added_params`), `qgraph.py` (phase 10),
  `net/loss/losses.py` and `loss_qgraph.py` (`lateral_residual`, the pixel NLL), `training/train/qgraph_train.py` (the options `ctx4`, `pix_sigma`, `pix_nll_weight`,
  `nll_beta`; phase 10), `qgates.py` (the gate of phase 10), `lane_train.py` (`e293`, `e292_from`). Tests: `test_qgraph` (zero init: the maps of the changed pyramid equal the stored ones
  bit for bit, also under bf16; the attention; the pixel NLL; phase 10 trains exactly the additions), `test_qgraph_train`, `test_lane_train`, `test_calib`.
- Before the start: `research tests lane_center` and `--all` on the merged branch; `research anchor lane_center E441.curves_s0`; `research check lane_center E460`; the 20-step GPU
  smoke of e293 (`qgraph_train --smoke --phases 10 3 --ctx4 1 --pix-sigma 1 --resume-from runs/e292_a_s0/model.pt`, a scratch name) and the 300-step stage-2 smoke (as E459); D189's timing;
  the code and card critics (`ar-critic`).
- After the runs: `research judge lane_center E460 --write`; the geometry numbers read from the records; D = (chain_x - ctrl0) - (chain_a - ctrl2) with its interval by
  `Evaluation.stats.bootstrap_scenes` (the judge's function, 2000 draws, seed 0) on the `per_scene` of the four arms' `result.json` (E459's two and these two), the script kept in `temp/`
  and named in the conclusion; `calib_eval` for the two chain_x runs (the pixel scale z1 included); the cost of the predict step with `cost.quiet`; the node gates and the norm of
  `pyr.ctx4.proj.weight` of e293 from the logs. TEST is not touched. No push, no adoption without the champion review and the owner (D171, D184, D196).

## Prediction and what would refute it
Pre-registered (PLAN_sigma_chain.md section 4); `chain_x` minus `ctrl0`, pooled over the seeds:
- **Judge:** topo F1 about 0.00 (the prediction_hit is |gain - prediction| within the band 0.010). A loss of more than 0.01 is a CUT. The node gates of e293 are the first
  evidence: phase 10 must not lower the centre F1 below 0.89, and the node gates of phase 3 stay at E447's healthy level.
- **Geometry (beside the verdict):** F1@0.5 +0.02 or more, the heading error -0.5 degrees or better, vertices per 100 m not more than the control's, lanes found and F1@1.0
  not more than 0.01 below the control's.
- **Does the pyramid add:** D on topo F1 and on F1@0.5, always stated with its interval and per seed; a point estimate decides nothing. The lower end above 0: the new pyramid adds
  to the back half (the size is D); the upper end below +0.010: at most a small part; anything else: not resolved by 22 scenes and 2 seeds (the likely outcome), and the owner decides
  between a third seed and a smaller question.
- **Calibration:** as E459, and the pixel scale: z1 (mean r / b1 on 150 VAL frames, a calibrated Laplace: 1) between 0.8 and 1.25; a z1 far from 1 says the pixel scale is not what the
  token scale head is fed with.
- **Cost:** +3 ms or +0.3 M over the champion fails the chain; the estimate (+0.094 M, +0.7 - 1.2 ms) is far inside.
- **Kill rules** (the note): stage 2's three and e293's four; `ctx4` not engaged (the norm of its projection below 1e-2 after phase 10) or `fuse_share` zero: 'not engaged', no refutation.
A KEEP (more than +0.01) is a candidate, needs the champion review and the owner; TIE or CUT: the owner decides. An INCONCLUSIVE (a gain beyond the band with the interval through 0):
a third seed, asked of the owner first.

## Conclusion
Not started.
