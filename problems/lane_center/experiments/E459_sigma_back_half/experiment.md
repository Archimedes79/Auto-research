# E459 the sigma chain's back half: a lateral scale per token, the fusion to the more certain neighbour, a Laplace NLL on the output curve

The card is the json block below: `research check <problem> E459` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E459",
 "title": "the sigma chain's back half: a lateral scale per token, the fusion to the more certain neighbour, a Laplace NLL on the output curve",
 "question": "on VAL: when the champion's stage 2 (the stored B' and the stored stage-1 head e373_cb, 3000 steps) gives every token a scale across its lane line (`tok_sigma`), fuses a token's lateral offset with that of its more certain neighbour along the short links (`fuse`), trains the curve of a link by a Laplace negative log-likelihood across the GT lane centre in place of its distance term (`nll`) and anchors the scale on the token's own miss (`anchor_weight`), are the delivered lines more accurate (F1@0.5, heading error, vertices per 100 m) without losing topo F1, and is the scale a calibrated uncertainty (`calib_eval`)?",
 "hypothesis": "(1) Topo F1 does not move: the chain is a change of geometry, the wiring architecture, the types and the node set are the champion's (the NLL replaces the distance term of the curve loss, and with beta 0.5 its gradient on a position is the distance term's: the sign of the miss, whatever the scale is; the `b log b` part of the NLL is weighted by the detached link probability, so the NLL gives the wiring no push of its own; the fusion gate is the short-link probability, so the output loss does reach the short-link logits through the fusion, as R1 asks). Predicted: chaina minus ctrl2 about 0.00; a loss of more than 0.01 is a CUT. (2) Geometry, read beside the verdict and written down before the runs (PLAN_sigma_chain.md section 4): F1@0.5 up (the E441 champion's two-seed means: F1@0.5 0.685, heading error 8.74 degrees, 17.45 vertices per 100 m; the aims +0.02 and -0.5 degrees are aims, not derived from a pilot), vertices per 100 m not more than the control's plus 1.0 (the guard), lanes found and F1@1.0 not more than 0.01 below the control's. Prior art and why the prior is weak: E424 (a smoothing layer on the positions) gave F1@0.5 +0.010 and heading -1.3 degrees at +7 ms on a weaker baseline (a TIE on topo F1); E438 and E441 moved the node head 0.011 - 0.015 m closer to the line and the delivered nodes not at all (DESIGN.md R14: the map snap reads the pixel map and passes only a small part of a shift). The delivered position here is snap(fuse(position)), and the NLL is trained on the pre-snap fused positions: a probe of the code review moved a token 0.4 m by the fusion and the snap delivered it 0.02 m from where it was when a confident map line was near, so a gain below +0.01 on the delivered geometry is the likely outcome (a TIE by construction wherever the pixel map is confident); it refutes the geometry aim, not the scale. For that reason the calibration is read on the pre-snap curve (what the NLL trains) when the live dump holds it, and on the delivered one beside it; a miss on the delivered curve alone is not read as 'the scale is no uncertainty'. The mechanism claim (a sure token pulls an unsure neighbour onto the line, information form: the fused offset is the certainty-weighted mean; the output NLL trains the scale to the token's real miss, the Laplace fixed point b = |r|) is tested by the third arm chainb (the scale, the NLL and the anchor without the fusion): chaina minus chainb is what the fusion adds, chainb minus ctrl2 what the scale and the NLL add. (3) Calibration (`evaluation/calib_eval.py`, on the delivered links of VAL): mean |r| / b between 0.8 and 1.25 outside the GT intersection polygons and a rank correlation of b with |r| of at least 0.3 there is a pass; a fail says the scale is not an uncertainty, whatever the topo F1. Inside the intersections the scale is expected too small: one Gaussian per link cannot say which entry / exit pair a connector joins (the association stays in the wiring softmax; its entropy is reported). (4) Cost: +66 parameters, about +0.4 - 0.7 ms per frame (an estimate from the shapes), against the bars of +0.3 M and +3 ms over the champion (2.323 M, 21 ms quiet); measured by the predict step on a quiet GPU only",
 "prediction": 0.0,
 "kind": "compare",
 "control": "ctrl2",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "ctrl2": {"set": {"stage2": {"head_run": "e373_cb_s{seed}"}},
            "note": "the control: the champion's stage 2 again (the recipe of E441.curves: the stored stage-1 head e373_cb of the seed, B' stored, 3000 steps, bs 8, lr 1e-4, curve loss weight 1, the map snap and the close-token step), no scale"},
  "chaina": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "tok_sigma": 1, "fuse": 1, "fuse_window": 3.0, "fuse_thr": 0.3, "fuse_rounds": 1, "nll": 1, "nll_beta": 0.5, "anchor_weight": 0.3}},
              "note": "the change, one switch group: tok_sigma (the scale head, bounds 0.1 - 4 m, start 0.3 m, zero weights), fuse (window 3.0 m, link threshold 0.3, 1 round: the constants are fixed here, not tuned on VAL), nll (the Laplace NLL on the link curve, beta 0.5, replaces the distance term: curve_weight stays 1), anchor_weight 0.3 (the token's own NLL; trains the scale only); gpu_mb.stage2 stays the problem's 6000 until the 300-step smoke run measures a peak (peak reserved GB x 954 + 400; E441 reserved 4.63 GB), then the measured value is set in all three arms"},
  "chainb": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "tok_sigma": 1, "nll": 1, "nll_beta": 0.5, "anchor_weight": 0.3}},
              "note": "the attribution arm: chaina without the fusion (the scale head, the Laplace NLL and the anchor; the delivered positions are the champion's); chaina minus chainb is what the fusion adds, chainb minus ctrl2 what the scale and the NLL add. Not the verdict arm (the control's verdict is chaina against ctrl2); read beside it"}
 },
 "rule": {},
 "kill": [{"metric": "curve", "after_step": 500, "above": 1.0},
          {"metric": "curve_lat", "after_step": 500, "above": 0.9},
          {"metric": "total", "after_step": 500, "above": 2.1},
          {"metric": "bhit", "after_step": 500, "above": 0.5}],
 "note": "ordered by the owner in chat on 2026-12-02 (plan the chain of the owner's drawing in detail, executable overnight, coded; PLAN_sigma_chain.md is the plan); D205 names this card and lets the chat that holds it start it: after E454 + E455, E453 and E458 in the queue, once the critic has accepted it, `research check` is clean, the code is merged with the tests green and the timing rule of D189 is done (`research start` is the lead's, not the coder's). The verdict is the standard rule on topo F1 with the guards, chaina against ctrl2 (same B', same stage-1 head, same stage-2 recipe, no stage 0 here: one change; chainb gets its verdict against ctrl2 too and is read beside chaina). The judge's rule restated: CUT needs a gain of -0.01 or less with the interval below 0, KEEP a gain above +0.01 with the interval above 0, anything else TIE or INCONCLUSIVE; the guards (junction F1, duplicate share, vertices per 100 m with its allowance of 1.0) apply as always. The runs run from the snapshot, so all of them are scored under the evaluator hash of the start commit (e731a6ff80e4 on lane/e453, the base of this branch; main's bf49712e5977 differs: E441, E447, E454.base and E442.champ were scored under it and are no references of this card; E451.champ is scored on the parted score GT and is none either). ctrl2 is the control; if D206 changes the hash before the start, the card starts from a commit after it, with all three arms alike. A run killed by the trainer's own `sigma pinned` rule exits non-zero and is INCOMPLETE for the judge; the worker rule on `bhit` below is the same limit with a reason on record. The kill list: the NLL changes the scale of the loss. curve: a healthy chain run is about -0.05 .. +0.1 (the NLL form), D182 runs 0.21 - 0.55 (ctrl2: mean 0.35, max 0.55 in 312 rows), +0.79 means a scale of 1.4 m (inflation), so 1.0 catches an inflated scale and a diverged fit with 1.8 x the D182 maximum as margin for ctrl2; curve_lat is the distance itself (same meaning in both forms, max 0.447 in the 312 rows); total is the mean of the last 100 steps, D182 runs 1.71 - 1.78 (max 1.88, E443 1.96), the chain is expected at 1.3 - 1.6, 2.1 leaves 0.2 over the largest control value. bhit (the share of kept tokens whose scale sits at a bound; logged from the first step, absent in ctrl2, so the rule skips the control) above 0.5 from step 500 is a collapsed or inflated scale (the trainer's own `sigma pinned` is the same limit on a mean of the last steps). The bounds are derived, not measured: the smoke run sets or confirms them before the start (Plan). Not a rule, read from the log: fuse_share (zero for the whole run: the fusion never engaged, the card says 'not engaged', no refutation), curve_z (near 1: calibrated) and btok_mean (a calibrated scale is about 0.3 - 0.5 m outside the intersections; above 1 m is a miscalibrated scale, read in the calibration, not a reason to stop a run whose other numbers are wanted). A chaina run is read afterwards with calib_eval (the control has no scale)"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
The owner's drawing of the road-token network and the chat of 2026-12-01/02 (PLAN_sigma_chain.md): a token should know how well it knows the lane centre,
a sure token should pull an unsure neighbour, and the output curve should be trained as a likelihood so that the scale is an uncertainty and not a free number.
This card is the back half of that chain alone, on the stored pyramid: the same B' and the same stage-1 head as the champion, only stage 2 changes. It asks
the question without the pyramid's additions, so that E460 (the pyramid with a pixel scale, a new stage 0 part; the 4 m context left the chain with the owner's
correction D200 and is the road tokens' block) can be read against it: does the pixel scale add to the back half.
- With an output MSE alone the absolute scale of a sigma is free (toy of the plan, Gaussian: z^2 0.27, coverage 93 % / 99 %); the NLL fixes it (the toy's z^2 about 0.98; for the Laplace used here a calibrated scale gives mean |r| / b = 1 and mean (r / b)^2 = 2, which is what `calib_eval` reports).
- The pull to the more certain neighbour is Quick Shift (Vedaldi and Soatto 2008) on the certainty; its lateral information-form fusion needs the
  direction-corrected neighbour offset (the slope term), or it adds a bias of slope x distance.
- The champion's links draw 0.27 m (median) off the GT line between the node head's positions (E441); a scale per token that tells the sure tokens from the
  unsure ones is the information a fusion needs.

## Design delta
The rules of DESIGN.md this experiment touches (all switches default off; the champion unchanged with every switch off, `research anchor` reproduces it):
- **R1** (end to end, hard steps named): the hard steps of the champion stay; the chain adds, each a mask or an index with differentiable values: the parent of a
  token in the fusion (the argmax of the certainty among its linked neighbours, no gradient through the choice, `qfuse.fuse`), `fuse_window` (3.0 m),
  `fuse_thr` (0.3, on the detached link probability), `COS_MIN` (0.5: the two headings within 60 degrees) and `LAT_MAX` (1.5 m: the parent's line within 1.5 m of
  the token). `fuse_rounds` stays 1 (rounds > 1 is not used: it does not converge). The scale bounds are a sigmoid (no hard step). The output loss reaches the scale head through the fused scales and the sample scale of the curve. R1 also says a candidate that adds a rule step is no solution: the fusion's one hard part is the parent index (named here as the Top-K is), the constants are fixed and not tuned on VAL, and every value is differentiable; whether an index of this kind is a rule step in R1's sense is the owner's call at the champion review, not decided by this card.
- **R14** (the GT gives lines, no target points): the NLL is across the line only (`r` = the lateral part; a sample beyond a line's end is no lateral miss and keeps
  the plain distance of D182); with beta 0.5 its gradient on a position is the distance term's (the sign of the miss) whatever the scale is; the token anchor takes the
  position detached and trains the scale only. No term beside the curve loss moves a node position, and no node keeps a target point.
- **R3** (simple, cheap, fast): the bars of the chain are +0.3 M parameters and +3 ms per frame over the champion (2.323 M, 21 ms quiet); chaina adds 66 parameters
  (`sigma_head` 65, `sigma_common` 1) and about 0.4 - 0.7 ms (estimate), to be measured by the predict step on a quiet GPU.
- **R6** (three-stage training): stage 0 gets a part (`stage0.e293`, a part after e292, off while its phases are empty; phase 10 trains only the additions of
  the pyramid). This card trains no stage 0 (the stored B'); the part is code of the same branch and is used by E460.
Changed text of R1 at an adoption (not from this card): the hard steps of the delivered graph are the champion's, plus the fusion's parent index and its four gates.

## Plan
- Code, default off, in four packages with their tests (PLAN_sigma_chain.md 6.3 - 6.6): `net/model/qfuse.py` (the fusion, its constants), `net/loss/laplace.py`,
  `net/loss/curves.py` (the NLL branch of `curve_loss`, `anchor_loss`); `jtoken.py` (the scale head), `lane_net.py` (`fused`, `delivered`), `jlive_train.py` (the 8 options of
  stage 2, the log keys, the `sigma pinned` kill), `lane_predict.py` (`btok`, `btok0` into the dump); the stage 0 part and the pyramid (E460's); `evaluation/calib_eval.py`
  and the base config's keys. Tests: `test_qfuse`, `test_jtoken`, `test_lane_net`, `test_jlive_train`, `test_qgraph`, `test_qgraph_train`, `test_lane_train`,
  `test_calib`, `test_e2e_reach`, `test_net_layering`.
- Before the start: `research tests lane_center` and `--all` on the merged branch; `research anchor lane_center E441.curves_s0` reproduces the champion with every switch
  off; `research check lane_center E459` refuses nothing; the 300-step stage-2 smoke of chaina by hand (a diagnostic, never a verdict: reads curve, curve_b, curve_z, bhit, btok_mean, fuse_share,
  the peak memory for `gpu_mb`, seconds per step against E441's 0.39 - 0.69 s); D189's timing; the code and card critics (`ar-critic`).
  What the smoke must show before the start (rows at steps 100, 200 and 300; the rules cannot be exercised by it, they start at step 500): no NaN row and no skipped step; `bhit` below 0.5 and
  falling or flat; `curve` below 1.0, `curve_lat` below 0.9 and `total` below 2.1 (the three bounds the kill list uses); `fuse_share` above 0 (the fusion engaged). A value beyond a bound re-derives that bound from the smoke
  rows (and the kill list changes, so the card is checked again) before any start; the bounds in the list are analytic (the NLL form is expected at -0.05 .. +0.1 for `curve`, `total` 1.3 - 1.6), no run has measured them.
- Before the long runs, a quiet per-frame time of the fused path (the predict step with `cost.quiet`, on a smoke checkpoint): E424's K x K layer measured 6 - 7 ms against an estimate from shapes, and the 0.4 - 0.7 ms
  here is also an estimate; a time from a loaded box (the stored runs show `cost.quiet` 0) is no number.
- Time (one GPU slot, a quiet box): 25 - 30 min of stage 2 + predict + evaluate 10 min = about 40 min a run, 6 runs (ctrl2, chaina, chainb; 2 seeds) 4 h on one slot, about 2 h on two; the box is at load 20 now
  and E454.base ran 0.59 s a step, so 1.5 - 2 times that. The stage 2 reserves the problem's 6000 MiB until the smoke measures a peak (the GPU is a 12288 MiB card: 6500 + 6000 would not fit side by side).
  No TEST, no push, no adoption without the champion review and the owner (D171, D184, D196).
- After the runs: `research judge lane_center E459 --write`; the geometry numbers (F1@0.5, heading error, vertices per 100 m, lanes found, F1@1.0) read from the two
  arms' records; `python -P -m lane_center.evaluation.calib_eval <run>` for both chaina runs (the control has no scale); the cost of the predict step with `cost.quiet`.

## Prediction and what would refute it
Pre-registered (PLAN_sigma_chain.md section 4); `chaina` minus `ctrl2`, pooled over the seeds:
- **Judge:** topo F1 about 0.00 (the prediction_hit of the judge is |gain - prediction| within the band 0.010). A loss of more than 0.01 is a CUT: the chain broke the
  graph. A gain above +0.01 would be a surprise worth a note, not the aim.
- **Geometry (beside the verdict; a TIE on topo F1 with these better is the aim):** F1@0.5 +0.02 or more, the heading error -0.5 degrees or better, vertices per 100 m not more than the
  control's plus 1.0, lanes found and F1@1.0 not more than 0.01 below. The records hold no per-scene F1@0.5, heading or vertex counts, so these are two-seed means with the seeds side by side, no
  interval: an aim is met when both seeds are on the aim's side of the control's own seed, refuted when both are at or below the control, and anything between is reported as 'inconclusive, no verdict'.
  The retrain noise of F1@0.5 between two runs of the same recipe is about 0.005 (E441 against E447), so a gain below +0.01 is not distinguishable from it.
- **Attribution (chainb):** chaina minus chainb = what the fusion adds; chainb minus ctrl2 = what the scale, the NLL and the anchor add alone (the fusion path also gives the scale a gradient that is not the
  Laplace fixed point, so a calibration failure of chaina that chainb does not show is the fusion's).
- **Calibration:** a pass is mean |r| / b in [0.8, 1.25] outside the intersections and Spearman >= 0.3 there. A fail (the scale inflated, collapsed to a bound, or
  unrelated to the miss) refutes the claim that the scale is an uncertainty, whatever the topo F1 and the geometry say; coverage of one and two scales (0.632 and
  0.865 for a calibrated Laplace), inside against outside the intersections and near against far from the GT forks are read beside it.
- **Cost:** +3 ms or +0.3 M over the champion fails the chain; the estimate is far inside.
- **Kill rules** (the note): the four rules of the list (`curve`, `curve_lat`, `total`, `bhit`); `fuse_share` zero for the whole run is 'not engaged', not a refutation.
KEEP (more than +0.01) is a candidate, needs the champion review and the owner; TIE or CUT: the owner decides whether the geometry numbers are worth the switches.
No adoption from this card.

## Conclusion
Not started.
