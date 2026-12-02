# E462 the pixel scale as an input of the token scale head: the same chain, the same files, with and without it

The card is the json block below: `research check <problem> E462` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E462",
 "title": "the pixel scale as an input of the token scale head: the same chain, the same files, with and without it",
 "question": "on VAL: when chainx of E460 (the stored B' trained one short part for the pixel scale `logb1`, its own token cache and stage-1 head, then stage 2 with the back half of the sigma chain whose token scale head reads the pixel scale at the token) is taken as it is and its stage 2 is trained again from the same files with the head WITHOUT the pixel scale as input (`tok_sigma_pix` 0: the 65-parameter head of E459's chaina), is the token scale better calibrated with the pixel input (calib_eval: Spearman of the scale with the miss, mean |r| / b, on the pre-snap curve) and are the delivered lines no worse (topo F1, F1@0.5, heading error, vertices per 100 m)?",
 "hypothesis": "(1) Topo F1 does not move (predicted chainy minus chainx about 0.00; a loss of more than 0.01 with the interval below 0 is a CUT of the arm chainy, which here means: the pixel input is worth more than 0.01 to the graph, read as a gain of chainx): both arms train stage 2 from one B', one token cache and one stage-1 head; the only difference is one input of a 66-parameter head, so the contrast carries none of the retrain noise of E460's contrast with chaina (the files are the same; what remains is the stage-2 trajectory noise, GPU nondeterminism and the extra weight in the head's clip group: chainz minus chainx measures it for topo F1 and the calibration, E459's ctrl2b minus ctrl2 for the geometry). (2) Calibration, the primary reading (pre-registered as an aim, no pilot behind it), per seed on `pre.outside` (the group of `calib_eval.passes`, the fused curve before the snap): MET if chainx's Spearman correlation of the scale with the miss minus chainy's is at least +0.05 on both seeds and larger than |chainz minus chainx| of that seed (chainz, the twin of chainx with another stage-2 data order, measures the stage-2 noise of this very number; E459's ctrl2b has no scale and cannot); REFUTED if the pooled difference is 0 or below or the two seeds differ in sign; else UNRESOLVED, the numbers are reported. The mean |r| / b is read beside it against E459's constant-0.3 m null (it counts only if the null's z_abs lies outside [0.8, 1.25]) and is no attribution of the pixel scale's information: the input is a raw logit with a non-zero mean that also acts as a second bias. chainy's own calibration is read against E459's chaina (chainy minus chaina: the retrain of the cache and stage 1 is mixed into it, systematically or by chance, two seeds cannot tell which). (3) Geometry as in E459 (the delivered position is snapped, so a difference below +0.01 on F1@0.5 is not expected). (4) Cost: the pixel input is one parameter and one lookup of a 1 m map at the token position: chainx minus chainy about 0.1 ms (an estimate from the shapes), measured by the predict step on a quiet GPU only",
 "prediction": 0.0,
 "kind": "compare",
 "control": "chainx",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "chainx": {"from": "E460.chainx", "note": "the control: E460's chainx, both seeds (its own stage 0 part e293 with phase 10, token cache, stage-1 head and stage 2, the head reading the pixel scale); the judge compares the two cards' runs only when E460's runs exist and carry the same evaluator hash, engine, torch / CUDA, GT signature, seeds and stage-2 steps (see the note)"},
  "chainy": {"set": {"from_run": "runs/E460.chainx_s{seed}",
                      "stage2": {"tok_sigma": 1, "tok_sigma_pix": 0, "fuse": 1, "fuse_window": 3.0, "fuse_thr": 0.3, "fuse_rounds": 1, "nll": 1, "nll_beta": 0.5, "anchor_weight": 0.3}},
             "note": "the change: stage 2 only, from E460.chainx_s{seed}'s B' (the stored pyramid with logb1), token cache and stage-1 head (`from_run`: the stage-1 head and, through its token cache, the B' are that run's), the switches of chainx's stage 2 with `tok_sigma_pix` 0: the scale head reads the token's last-layer feature only (sigma 1), `logb1` is neither looked up nor trained; gpu_mb.stage2 as E459 (the problem's 6000)"},
  "chainz": {"set": {"from_run": "runs/E460.chainx_s{seed}",
                      "stage2": {"tok_sigma": 1, "fuse": 1, "fuse_window": 3.0, "fuse_thr": 0.3, "fuse_rounds": 1, "nll": 1, "nll_beta": 0.5, "anchor_weight": 0.3, "head_seed": 11}},
             "note": "the control's twin: chainx's stage 2 again, WITH the pixel input (tok_sigma_pix stays 1), another data order of stage 2 (head_seed 11 for both seeds, as E459's ctrl2b); chainz minus chainx is the stage-2 noise of the calibration reading and of topo F1 (E459's ctrl2b has no scale, so it measures the noise of the geometry only). Read beside the verdict, never a result about the pixel scale"}
 },
 "rule": {"max_seed_spread": 0.02},
 "kill": [{"metric": "curve", "after_step": 500, "above": 1.0},
          {"metric": "curve_lat", "after_step": 500, "above": 0.9},
          {"metric": "total", "after_step": 500, "above": 2.1},
          {"metric": "bhit", "after_step": 500, "above": 0.5}],
 "note": "the follow-up of E460 (PLAN_sigma_chain.md section 10): E460's contrast chainx against chaina carries the retrain of the cache and stage 1 (chainx has its own, chaina the stored ones), so a difference of the calibration there cannot be attributed to the pixel scale; this card takes chainx's own files and trains only stage 2 again without the pixel input: chainx minus chainy is the pixel scale (the verdict and the calibration reading of this card), chainy minus chaina (E459) the retrain noise of the calibration. NOT STARTABLE until E460's chainx runs are complete (both seeds: `from_run` needs their stage-1 head and token cache); the system does not enforce it (`research check` never looks for the runs, an early `research start` freezes the snapshot tag and queues runs that then fail on the missing `runs/E460.chainx_s{seed}/stage1/model.pt`), so the checks of the Plan are the lead's before the start. Start conditions as for E459 / E460 (D205 names E459 and E460 only; E462 starts under the lead's reading that the sigma chain's cards are the cards D205 lets the chat start, which the owner may read otherwise: the critic accepted, `research check` clean, the code merged with the tests green, the D189 timing read); the start commit holds the evaluator files and the stage-2 code of E460's snapshot (the option `tok_sigma_pix` is part of the stage-2 code of E459's snapshot already, default 1: E459's, E460's and chainx's runs execute it with the value 1, which is the code path of before it). The verdict is the standard rule on topo F1 with the guards, chainy against chainx (the control's runs are E460's: all runs of the contrast are scored under one evaluator hash, so E462 starts from a commit with the evaluator files of E460's snapshot, else chainx is scored again). The kill rules are E459's four (their reasons are in E459's note: a collapsed or inflated scale, a diverged fit). Not rules, read from the logs: fuse_share and curve_z as in E459. A chainy run is read afterwards with calib_eval (its head has no pixel input, so no pixel-scale group), the control's runs the same way and with the pixel scale's z1. Cost: 4 runs (chainy and chainz, both seeds) of stage 2 + predict + evaluate, about 40 minutes each on a quiet slot (about 1.3 h on two slots). The kill rules apply to chainy and chainz alike (chainx's runs are E460's). TEST is not touched, no push, no adoption (D171, D184, D196)."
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
- Code: the option `tok_sigma_pix` of `jlive_train` (RECIPE key with the default 1, the refusal without `tok_sigma`, the test in `test_jlive_train`; `calib_eval` asks for the pixel group only of a head that reads the pixel scale) and `lane_train.source` formatting `{seed}` in `from_run` (a value `runs/E460.chainx_s{seed}`; test in `test_lane_train.test_from_run`), part of the branch before E459 starts, so E459's snapshot holds both (default behaviour unchanged: E459's and E460's `from_run` is empty).
- Before the start (the lead's checks, the system enforces none of them):
  1. `research status lane_center`: `E460.chainx_s0` and `_s1` are `ok` (not killed, not failed); `runs/E460.chainx_s{0,1}/stage0/.done`, `stage1/.done` and `tokens/` exist; both `result.json` hold the evaluator hash that `adapter.evaluator_now()` gives at the E462 start commit.
  2. The code of the stage-2 path has not moved since E460's snapshot: `git diff lane_center/E460 HEAD --stat -- problems/lane_center/training problems/lane_center/net problems/lane_center/evaluation autoresearch` shows tests only. Rule: no merge or rebase of main into lane/sigma-chain from the start of E459 until E462 has started (a merge moves the evaluator hash and the stage-2 code under the control's runs; the judge refuses a contrast across hashes and does not check the commit).
  3. `python -P -m lane_center.net.tests.test_calib` by hand (it is not in problem.json's tests: the owner's edit is pending) and `research check lane_center E462`.
  4. The composed config of a chainy run, through `lane_train.stage_args(cfg, "stage2")`, equals chainx's argv except `--tok-sigma-pix 0` and `--name` (chainz: `--head-seed 11`); the card critic; the D189 timing read (the stage-2 step is chainx's).
- Run-time checks (the lead, after the first logged rows): `E462.chainy_s*/stage2/config.json` against `E460.chainx_s*/stage2/config.json`: equal `b_sha256`, `head_sha256`, `ident`, `head_seed`, `steps`; `sigma_pix` 0 against 1; the head's parameter count 65 against 66 (plus `sigma_common`); the `step 1 frames` line of `train.log` equal (the pairing). Not made by the judge: the stage-2 `steps` of the two cards' runs and the commit of the control's runs.
- After the runs: `research judge lane_center E462 --write`; calib_eval for the eight runs the card reads (chainx, chainy, chainz, both seeds; chainx's from E460), `calib_eval.passes(res['pre']['outside'])` by hand for each and the Spearman of `pre.outside` per seed; the geometry numbers by the paired scene bootstrap as in E459's Plan (chainy against chainx and chainz against chainx; chainy against E459's chaina); the cost of the predict step with `cost.quiet`.

## Prediction and what would refute it
Pre-registered; `chainy` minus `chainx`, pooled over the seeds:
- **Judge:** topo F1 about 0.00 (the prediction_hit is |gain - prediction| within the band 0.010). The control's seeds may not be further apart than 0.02.
- **Calibration (the primary reading), per seed on `pre.outside`:** MET if chainx's Spearman of the scale with the miss minus chainy's is at least +0.05 on both seeds and larger than |chainz minus chainx| of that seed; REFUTED if the pooled difference is 0 or below or the seeds differ in sign; else UNRESOLVED, numbers reported. The mean |r| / b is read beside it, against E459's constant-0.3 m null (it counts only if the null's z_abs lies outside [0.8, 1.25]); it is no attribution of the pixel scale's information.
- **Geometry (beside the verdict):** as E459, two-seed means side by side.
- **Cost:** about 0.1 ms and one parameter; the bars are +0.3 M and +3 ms.
A KEEP or a CUT here is a statement about the pixel input only; neither makes the chain a champion (E459's and E460's verdicts decide that, with the champion review and the owner).

## Conclusion
Not started.
