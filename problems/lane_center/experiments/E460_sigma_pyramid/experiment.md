# E460 the sigma chain with a pixel scale: the token scale head reads a Laplace scale across the line from the pyramid, against the chain without it

The card is the json block below: `research check <problem> E460` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E460",
 "title": "the sigma chain with a pixel scale: the token scale head reads a Laplace scale across the line from the pyramid, against the chain without it",
 "question": "on VAL: when the stored B' is trained one short extra part (stage 0 part e293, phase 10: 1500 steps that train only a new conv `logb1`, the log of a Laplace scale across the lane line at every 1 m pixel, by a pixel NLL on the lane pixels; the rest of the pyramid and every map stay the stored ones) and the run's own token cache, stage 1 and stage 2 follow with the back half of the sigma chain, the token scale head reads that pixel scale at the token as an input: is the token scale better calibrated (calib_eval: Spearman of the scale with the miss, mean |r| / b) and the delivered lines no worse (topo F1, F1@0.5, heading error, vertices per 100 m) than in E459's chaina, which has the same back half without the pixel scale?",
 "hypothesis": "(1) Topo F1 does not move (predicted chainx minus chaina about 0.00; a loss of more than 0.01 with the interval below 0 is a CUT): the pixel scale is one more input of a 66-parameter head, the maps are the stored ones bit for bit (phase 10 trains only logb1, every other tensor is frozen; the node head of chainx is E292's, as chaina's). The contrast carries the confound of a retrained chain: chainx has its own token cache and its own stage 1 (a changed B' file fails the stored cache's sha256 check), chaina has the stored ones; E447 retrained the whole chain from random weights to +0.0055 [+0.0000, +0.0104] topo F1 over the champion, so a difference of the size of that noise (per seed topo F1 about 0.005, F1@0.5 about 0.005; the pooled two-seed means differ by 0.0001) is not resolved by this card, and a pixel scale of 116 parameters is not expected to add more. (2) Calibration, the primary reading (pre-registered as an aim, no pilot behind it): chainx's Spearman correlation of the scale with the miss, outside the intersections, exceeds chaina's by 0.05 or more at the same or a better mean |r| / b; the pixel scale's own z1 (mean r / b1 on 150 VAL frames, calibrated: 1) lies in [0.8, 1.25]. Without the arm chainy (below) a difference of the Spearman between chainx and chaina cannot be attributed to the pixel scale (the retrain of the cache and stage 1 is mixed into it), so it is reported as a description, and nothing is 'refuted' by it. (3) Geometry as in E459 (F1@0.5 +0.02 over the control is not expected; the delivered position is snapped), read beside it with the two seeds side by side. (4) Cost: +116 parameters (logb1 49, the scale head with the pixel input 66, the common scale 1) over the champion's 2.323 M, a few tenths of a millisecond (an estimate from the shapes), measured by the predict step on a quiet GPU only",
 "prediction": 0.0,
 "kind": "compare",
 "control": "chaina",
 "seeds": [0, 1],
 "steps": ["stage0", "tokens", "stage1", "stage2", "predict", "evaluate"],
 "arms": {
  "chaina": {"from": "E459.chaina", "note": "the control: E459's chaina (the stored B', the stored token cache and stage-1 head e373_cb, the back half of the sigma chain), both seeds; the judge compares the two cards' runs only when E459's runs exist and carry the same evaluator hash, engine, torch / CUDA, GT signature, seeds and stage-2 steps (see the note)"},
  "chainx": {"set": {"stage0": {"enabled": 1, "e271_from": "runs/e271_a_s{seed}", "e292_from": "runs/e292_a_s{seed}", "e293": {"phases": [10], "steps": [1500], "pix_sigma": 1, "gate_phases": [10]}}, "tokens": {"enabled": 1},
                     "stage2": {"tok_sigma": 1, "fuse": 1, "fuse_window": 3.0, "fuse_thr": 0.3, "fuse_rounds": 1, "nll": 1, "nll_beta": 0.5, "anchor_weight": 0.3}},
              "note": "the change: the stored B' (runs/e292_a_s{seed}, imported weights named in _weights_from) with logb1 trained by phase 10 (1500 steps at lr 1e-3, only pyr.logb1.* train, the pixel NLL, weight 0.1, its residual detached: it trains the scale, never an offset); the E271 grid head is the stored one (the gates read it); then the run's own token cache, stage 1 (e373_cb's recipe on it) and stage 2 with E459's chaina switches; the scale head reads the pixel scale at the token (derived from the B' that has pix_sigma); gpu_mb.stage2 as E459 (the problem's 6000 until its smoke measured a peak)"}
 },
 "rule": {"max_seed_spread": 0.02},
 "kill": [{"metric": "curve", "after_step": 500, "above": 1.0},
          {"metric": "curve_lat", "after_step": 500, "above": 0.9},
          {"metric": "total", "after_step": 500, "above": 2.1},
          {"metric": "bhit", "after_step": 500, "above": 0.5},
          {"metric": "e293.p10.gate_centre_f1", "after_step": 0, "below": 0.89}],
 "note": "ordered by the owner in chat on 2026-12-02 (the chain of the owner's drawing with the new pyramid, in detail, executable overnight; PLAN_sigma_chain.md); the 4 m attention of that drawing (`ctx4`) was taken out of this chain by the owner's correction (D200, sketch_v2: it is the road tokens' block 5), what remains of the new pyramid is the pixel scale. D205 names this card and lets the chat that holds it start it, after E459 in the queue and only once E459 has a verdict and its calibration is read: if chaina's scale is no uncertainty (calib_eval fails outside the intersections) this card asks about a pixel input to a scale that is none and is not started (a decision for the chat then, noted in the conclusion); otherwise the same conditions as E459 (critic accepted, `research check` clean, code merged with the tests green, D189 timing done). The verdict is the standard rule on topo F1 with the guards, chainx against chaina (the control's runs are E459's: all runs of the contrast are scored under one evaluator hash, so E460 starts from a commit with the evaluator files of E459's snapshot, else E459's chaina is scored again). The kill rules: stage 2's four as E459 (their reasons are there); the centre-F1 gate of phase 10 is only a loading check now (centre1 is the stored map, the gate's pass line is E271's 0.916 minus 0.02, the stored pyramid reads 0.910 - 0.915: below 0.89 means the stored B' did not load). Not rules, read from the logs: the pixel loss of phase 10 (falling), fuse_share and curve_z as in E459. A chainx run is read afterwards with calib_eval (the pixel scale's z1 included), the control's runs the same way. NOT STARTABLE YET (second card review): the confound of the retrained cache and stage 1 needs an arm `chainy` (the stored B', the same phase 10, the same own cache and stage 1, the head WITHOUT the pixel input: chainx minus chainy is the pixel scale, chainy minus chaina the retrain noise of the calibration), and that arm needs a stage-2 option that does not exist yet (the head reads the pixel scale whenever B' has `pix_sigma`; an option `tok_sigma_pix` 0 would switch it off, default as today). The option is coded, tested and the arm added to this card only when E459's calibration has passed; until then this card is not started, whatever the queue says. What must be equal in E459's and E460's runs for the judge: the Evaluation engine hash, torch / CUDA, the GT signature 5a92e34113f3, the split and frames, the seeds [0, 1], the 3000 steps of stage 2, and the code chaina executes (training/, net/, evaluation/ files: other chats merge into jtoken.py, lane_net.py, lane_train.py and base.json), so E460 starts from E459's snapshot commit or a commit whose evaluator files and stage-2 code equal it; if the evaluator hash differs the judge refuses the contrast (INVALID) and the control has to be run again. The centre-F1 gate of phase 10 stops the stage (`gate_phases` [10]: qgraph_train exits 3, the run is INCOMPLETE); the quoted 0.910 - 0.915 are E447's retrained pyramids, the stored e292_a pyramids' centre F1 is unmeasured, the gate's pass line is 0.896: it is read on e292_a_s0 / s1 (150 frames, no training) before the start and written here"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
E459 asks the back half of the sigma chain on the stored pyramid. The owner's drawing also had the pyramid carry an uncertainty: a Laplace scale across the line at every
1 m pixel, trained by a pixel NLL on the pixels where the lane target is. What is left of the drawing's "new pyramid" after D200 is this one map: the 4 m
context moved to the road tokens. The pixel scale is warm-started (zero weights, a bias that gives 0.3 m), a phase of 1500 steps trains only it (about 3 min), and the token scale head
reads it at the token: a certainty that comes from the map's own evidence, not only from the token's last-layer feature.
- The stored cache checks the sha256 of B'. A B' with one more conv is another file, so chainx makes its own cache and its own stage 1: five minutes and 40 minutes more than E459's arms, and
  the noise of a retrained chain (E447) in the contrast. That is why the primary reading is the calibration of the two scales on the same VAL frames, which the retrain noise touches less than the F1.
- Time (one GPU slot, a quiet box; stage 0 reserves 8100 MiB and stage 2 6000 MiB, so they never overlap): phase 10 about 3 - 5 min with its gate, the cache 5 min, stage 1 40 min, stage 2 30 min,
  predict + evaluate 10 min: about 1.6 h a run, 2 runs 3.2 h on one slot; the box is loaded, so 1.5 - 2 times that.
- A larger design was dropped: the first plan trained two stage 0 parts (the extra E292 phases on the changed maps, in both arms) for 8 h of runs; with `ctx4` gone the maps do not change, so those phases would only
  retrain the node head twice and add the GPU noise of two stage 0 trainings to the contrast (code review, E460 finding 7).

## Design delta
The rules of DESIGN.md this experiment touches (all switches default off; with every switch off the base config is the champion):
- **R1** (end to end, hard steps named): as E459; the pixel scale is a soft map (no hard step); its pixel NLL reaches it in phase 10 only: in stage 2 `train_pyr` is 0, the pyramid runs under no_grad, and the token scale head reads its value as an input (the output loss does not reach `logb1`).
- **R14** (the GT gives lines, no target points): the pixel NLL is across the line (the pixel residual is the lateral one of `pos="lateral"`, D175) and trains the scale only (the residual is detached; the pixel offsets keep their own L_off); the lookup of the
  pixel scale at a token takes the token's position detached, so no scale loss moves a node position.
- **R3** (simple, cheap, fast): chainx +116 parameters (+0.005 % of 2.323 M), a few tenths of a millisecond (estimate), measured by the predict step on a quiet GPU; the bars are +0.3 M and +3 ms.
- **R6** (three-stage training): stage 0 gets a part after e292, `stage0.e293` (off while its phases are empty), with a phase 10 that trains only the addition (`pyr.logb1.*`; everything else frozen), and `stage0.e292_from`, a stored B' run
  that replaces the parts e271 - e292 (needs e271_from; the gates read the E271 head). The changed text of R6 at an adoption (not from this card): "stage 0 ... then, optionally, one part on the pyramid's additions (the pixel scale) with the stored B' as its start".

## Plan
- Code, default off, with its tests (PLAN_sigma_chain.md 6.3 - 6.6): as E459, plus `net/model/pyramid.py` (`logb1`, `added_params`), `qgraph.py` (phase 10), `net/loss/losses.py` and `loss_qgraph.py` (`lateral_residual`, the pixel NLL),
  `training/train/qgraph_train.py` (the options `pix_sigma`, `pix_nll_weight`, `nll_beta`; phase 10; the check that exactly logb1's two tensors are missing from the resumed checkpoint), `qgates.py` (the gate of phase 10),
  `lane_train.py` (`e293`, `e292_from`, which accepts a stored B' run that holds a model.pt only). Tests: `test_qgraph` (zero init: the maps with and without the addition are equal bit for bit, also under bf16; the pixel NLL;
  phase 10 trains exactly the addition), `test_qgraph_train`, `test_lane_train`, `test_calib`, `test_lane_net` (the head with the pixel input).
- Before the start: E459 has run and its calibration is read (see the note); `research tests lane_center` and `--all` on the merged branch; `research anchor lane_center E441.curves_s0`; `research check lane_center E460`; the 20-step GPU
  smoke of e293 (`qgraph_train --smoke --phases 10 --pix-sigma 1 --resume-from runs/e292_a_s0/model.pt`, a scratch name: the log has the phase, the centre gate is read, only logb1 has a gradient); D189's timing; the card and code critics (`ar-critic`).
  The pixel-input path of stage 2 on a real B' with logb1 is first exercised by the first chainx run itself (the kill rules and the log at step 500 are its smoke; the unit tests cover the head with the pixel input).
- After the runs: `research judge lane_center E460 --write`; the geometry numbers (F1@0.5, heading error, vertices per 100 m, lanes found, F1@1.0) read from the two arms' records, two seeds side by side; `calib_eval` for the two chainx runs
  (the pixel scale's z1 included) and for E459's chaina runs; the cost of the predict step with `cost.quiet`; the loss of phase 10 and its centre gate from the log. The geometry numbers by the same paired scene bootstrap as E459's Plan (`python -m research.compute` on the per-frame counts of `eval/results/<id>/frames/*.npz`). TEST is not touched.
  No push, no adoption without the champion review and the owner (D171, D184, D196).

## Prediction and what would refute it
Pre-registered; `chainx` minus `chaina`, pooled over the seeds:
- **Judge:** topo F1 about 0.00 (the prediction_hit is |gain - prediction| within the band 0.010). A loss of more than 0.01 with the interval below 0 is a CUT; a gain above +0.01 would be a surprise worth a note. The control's seeds may not be further apart than 0.02 (`max_seed_spread`).
- **Calibration (the primary reading):** chainx's Spearman correlation of the scale with the miss outside the intersections is higher than chaina's by 0.05 or more (an aim; refuted: not higher), the mean |r| / b stays in [0.8, 1.25]; the pixel scale's z1 in [0.8, 1.25].
- **Geometry (beside the verdict):** as E459 (two-seed means, side by side; the retrain noise of F1@0.5 is about 0.005 per seed, so less than +0.01 is not distinguishable from it).
- **Cost:** +3 ms or +0.3 M over the champion fails the chain; the estimate (+116 parameters, a few tenths of a millisecond) is far inside.
- **Kill rules** (the note): stage 2's four and the loading check of phase 10; `fuse_share` zero for the whole run is 'not engaged', no refutation.
A KEEP (more than +0.01) is a candidate, needs the champion review and the owner; TIE or CUT: the owner decides whether the calibration gain, if any, is worth a stage 0 part.

## Conclusion
Not started.
