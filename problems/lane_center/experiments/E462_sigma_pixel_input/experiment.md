# E462 the pixel scale as an input of the token scale head: the same chain, the same files, with and without it

The card is the json block below: `research check <problem> E462` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E462",
 "title": "the pixel scale as an input of the token scale head: the same chain, the same files, with and without it",
 "question": "on VAL: when chainx of E460 (the stored B' trained one short part for the pixel scale `logb1`, its own token cache and stage-1 head, then stage 2 with the back half of the sigma chain whose token scale head reads the pixel scale at the token) is taken as it is and its stage 2 is trained again from the same files with the head WITHOUT the pixel scale as input (`tok_sigma_pix` 0: the 65-parameter head of E459's chaina), is the token scale better calibrated with the pixel input (calib_eval: Spearman of the scale with the miss, mean |r| / b, on the pre-snap curve) and are the delivered lines no worse (topo F1, F1@0.5, heading error, vertices per 100 m)?",
 "hypothesis": "(1) Topo F1 does not move (predicted chainy minus chainx about 0.00; a loss of more than 0.01 with the interval below 0 is a CUT of the arm chainy, which here means: the pixel input is worth more than 0.01 to the graph, read as a gain of chainx): both arms train stage 2 from one B', one token cache and one stage-1 head; the only difference is one input of a 66-parameter head, so the contrast carries none of the retrain noise of E460's contrast with chaina (the files are the same, the stage-2 trajectory noise remains: E459's ctrl2b minus ctrl2 measures it). (2) Calibration, the primary reading (pre-registered as an aim, no pilot behind it): chainx's Spearman correlation of the scale with the miss, outside the intersections on the pre-snap curve, exceeds chainy's by 0.05 or more at the same or a better mean |r| / b; chainy's own calibration (the head without the pixel input) is read against E459's chaina (the retrain noise of the calibration: chainy minus chaina). (3) Geometry as in E459 (the delivered position is snapped, so a difference below +0.01 on F1@0.5 is not expected). (4) Cost: the pixel input is one parameter and one lookup of a 1 m map at the token position: chainx minus chainy about 0.1 ms (an estimate from the shapes), measured by the predict step on a quiet GPU only",
 "prediction": 0.0,
 "kind": "compare",
 "control": "chainx",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "chainx": {"from": "E460.chainx", "note": "the control: E460's chainx, both seeds (its own stage 0 part e293 with phase 10, token cache, stage-1 head and stage 2, the head reading the pixel scale); the judge compares the two cards' runs only when E460's runs exist and carry the same evaluator hash, engine, torch / CUDA, GT signature, seeds and stage-2 steps (see the note)"},
  "chainy": {"set": {"from_run": "E460.chainx_s{seed}",
                      "stage2": {"tok_sigma": 1, "tok_sigma_pix": 0, "fuse": 1, "fuse_window": 3.0, "fuse_thr": 0.3, "fuse_rounds": 1, "nll": 1, "nll_beta": 0.5, "anchor_weight": 0.3}},
             "note": "the change: stage 2 only, from E460.chainx_s{seed}'s B' (the stored pyramid with logb1), token cache and stage-1 head (`from_run`: the stage-1 head and, through its token cache, the B' are that run's), the switches of chainx's stage 2 with `tok_sigma_pix` 0: the scale head reads the token's last-layer feature only (sigma 1), `logb1` is neither looked up nor trained; gpu_mb.stage2 as E459 (the problem's 6000)"}
 },
 "rule": {"max_seed_spread": 0.02},
 "kill": [{"metric": "curve", "after_step": 500, "above": 1.0},
          {"metric": "curve_lat", "after_step": 500, "above": 0.9},
          {"metric": "total", "after_step": 500, "above": 2.1},
          {"metric": "bhit", "after_step": 500, "above": 0.5}],
 "note": "the follow-up of E460 (PLAN_sigma_chain.md section 10): E460's contrast chainx against chaina carries the retrain of the cache and stage 1 (chainx has its own, chaina the stored ones), so a difference of the calibration there cannot be attributed to the pixel scale; this card takes chainx's own files and trains only stage 2 again without the pixel input: chainx minus chainy is the pixel scale (the verdict and the calibration reading of this card), chainy minus chaina (E459) the retrain noise of the calibration. NOT STARTABLE until E460's chainx runs are complete (both seeds: `from_run` needs their stage-1 head and token cache). Start conditions as for E459 / E460 (D205: the critic accepted, `research check` clean, the code merged with the tests green, the D189 timing read); the start commit holds the evaluator files and the stage-2 code of E460's snapshot (the option `tok_sigma_pix` is part of the stage-2 code of E459's snapshot already, default 1: E459's, E460's and chainx's runs execute it with the value 1, which is the code path of before it). The verdict is the standard rule on topo F1 with the guards, chainy against chainx (the control's runs are E460's: all runs of the contrast are scored under one evaluator hash, so E462 starts from a commit with the evaluator files of E460's snapshot, else chainx is scored again). The kill rules are E459's four (their reasons are in E459's note: a collapsed or inflated scale, a diverged fit). Not rules, read from the logs: fuse_share and curve_z as in E459. A chainy run is read afterwards with calib_eval (its head has no pixel input, so no pixel-scale group), the control's runs the same way and with the pixel scale's z1. Cost: 2 runs of stage 2 + predict + evaluate, about 40 minutes each on a quiet slot. TEST is not touched, no push, no adoption (D171, D184, D196)."
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
E460 asks whether a pixel scale (a Laplace scale across the lane line at every 1 m pixel, read at the token) helps the token scale head. Its contrast with E459's chaina is confounded: chainx is a retrained chain
(its B' has one more conv, so it has its own token cache and stage-1 head), chaina is the stored one. This card removes the confound for the one thing it is about: the same B', cache and stage-1 head, two stage-2 trainings, the head
with and without the pixel input. It is cheap (stage 2 only) and it is the attribution that E460's primary reading needs.

## Design delta
The rules of DESIGN.md this experiment touches are those of E460 (R1, R14, R3, R6), with one more option, `stage2.tok_sigma_pix` (default 1: the head reads the pixel scale whenever B' has one, as before; 0: it does not).
With `tok_sigma_pix` 1 and every other switch as before the run is E460's chainx.

## Plan
- Code: the option `tok_sigma_pix` of `jlive_train` (RECIPE key with the default 1, the refusal without `tok_sigma`, the test in `test_jlive_train`), part of the branch before E459 starts.
- Before the start: E460's chainx runs are complete; `research check lane_center E462`; the card critic; the D189 timing read (the stage-2 step is the same as chainx's).
- After the runs: `research judge lane_center E462 --write`; calib_eval for the four runs (chainx, chainy, both seeds); the geometry numbers by the paired scene bootstrap as in E459's Plan (chainy against chainx and chainy against E459's chaina); the cost of the predict step with `cost.quiet`.

## Prediction and what would refute it
Pre-registered; `chainy` minus `chainx`, pooled over the seeds:
- **Judge:** topo F1 about 0.00 (the prediction_hit is |gain - prediction| within the band 0.010). The control's seeds may not be further apart than 0.02.
- **Calibration (the primary reading):** chainx's Spearman correlation of the scale with the miss outside the intersections (pre-snap) is higher than chainy's by 0.05 or more (an aim; refuted: not higher) at the same or a better mean |r| / b.
- **Geometry (beside the verdict):** as E459, two-seed means side by side.
- **Cost:** about 0.1 ms and one parameter; the bars are +0.3 M and +3 ms.
A KEEP or a CUT here is a statement about the pixel input only; neither makes the chain a champion (E459's and E460's verdicts decide that, with the champion review and the owner).

## Conclusion
Not started.
