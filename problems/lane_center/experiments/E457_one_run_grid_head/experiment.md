# E457 one run from the E271 grid head: pyramid, node head and token head trained together

The card is the json block below: `research check <problem> E457` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Draft, on hold. Needs code (PLAN_one_step.md W4 - W6) and a new step `onestep` in `problem.json` (a protected file: the owner's edit or a grant: `"dir": "onestep"`
(the kill rules read `onestep/log.jsonl`), a `gpu_mb`, the same step shape as `stage2`; the trainer writes the run-level `model.pt` as `lane_train.stage2` does,
or `predict` fails). `research check` refuses until both exist. W4 - W6 are not coded before E456's probe has shown that a combined loss trains.**

```json card
{
 "id": "E457",
 "title": "one run from the E271 grid head: pyramid, node head and token head trained together",
 "question": "on VAL: does ONE run that starts from the E271 grid head (the pyramid's start of stage 0, 14 min) and trains the pyramid, the pixel-stage and node losses of B' and the token and curve losses of the head together, with the token losses ramped in and the pyramid shielded from them for the first steps, reach the champion that needs stage 0 (71 - 77 min), a token cache, stage 1 and stage 2?",
 "hypothesis": "D204 asks for one training from the BEV features to the graph. Stage 0 trains B' in phases (E273 phases 2 - 7, E292 phases 3 4 5 6 9) on its own losses so that the tokens the head sees are good; the phases were found by measurement and each fixes something (E271 - E292). A single run with every loss at once has to find the same order by itself: the pixel maps first, the nodes next, the tokens and links last. The ramp of the token losses and the shield around the pyramid (the token loss reaches the pyramid only after a set number of steps) are the two named devices that put that order back. The hard part is not the code but whether the combined loss trains at all from the grid head; `flat` (no ramp, no shield) is the ablation that tells whether the devices matter.",
 "prediction": -0.03,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["onestep", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E450.champ", "note": "the control: the champion of D182, predicted and scored in E450"},
  "ramp": {"set": {"onestep": {"enabled": 1, "init": "e271", "e271_from": "runs/e271_a_s{seed}", "steps": 20000, "lr": 0.0005, "node_lr": 0.0005, "token_ramp": 4000, "pyr_shield": 4000, "curve_weight": 1.0, "node_pos": "none"}, "gpu_mb": {"onestep": 9000}},
           "note": "all losses of stage 0's last parts (nodes, node type and flags, direction, lateral position; the pixel maps: centre, direction, offset) and the head's losses (link likelihood with none, type, handle scales, curves) in one run of 20000 steps; the head's losses ramp 0 -> 1 over the first 4000 steps; the head's losses do not reach the pyramid for the first 4000 steps while B''s node and pixel losses do (the head's branch reads a second pass of the node stage on the detached pyramid output, `node_stage(P.detach())`; a single detach of the pyramid output would block B''s node loss too)"},
  "flat": {"set": {"onestep": {"enabled": 1, "init": "e271", "e271_from": "runs/e271_a_s{seed}", "steps": 20000, "lr": 0.0005, "node_lr": 0.0005, "token_ramp": 0, "pyr_shield": 0, "curve_weight": 1.0, "node_pos": "none"}, "gpu_mb": {"onestep": 9000}},
           "note": "the ablation: every loss from step 0, no ramp, no shield"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [],
 "note": "D204. Not before E454 and E456 (they say what the pyramid in the loss and a random head on live tokens do) and not before the owner's word for the GPU time (2 arms x 2 seeds x about 2.5 - 3 h = 10 - 12 GPU hours, a guess). Batch size 8, 20000 steps = 160 thousand samples (stage 0: 31750 steps at batch 4 - 8). The kill rules are set from a probe of seed 0 to step 5000: the gate metrics of stage 0 (`gate_node_f1`, `gate_node_prec_2m`, `gate_node_rec_2m`, written by the trainer to `onestep/log.jsonl` from `qgates.gate_nodes` on a VAL slice every 1000 steps) at steps 1000 / 3000 / 5000 against E447's stage-0 values at the same fraction of training; until then `kill` is empty. The GT is the stored one (D195 is asked in PLAN_one_step.md section 7); on the refined parted GT the same card follows E453 (settings gt_splits / gt_table of that branch). Outside the loss, as in the champion (D167): the map snap, the close-token step, the soft layers and every hard step (R1, named)"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
- D204. This is the card that would make R6's three stages one. It is the largest step and the one with the least evidence: nothing in this checkout trained
  B' and the head together from the grid head; stage 0's phases are there because single losses did not train alone (E271 - E292 are the record).
- If it works the chain becomes: E271 grid head (14 min) + one run (about 2.5 - 3 h) against 148 - 165 min today. It saves no time by itself; what it
  gives is one schedule, one loss, no cache, and the way to put new modules (road tokens, spline tracer, D200) in without a new stage 0 per module.

## What was seen before
- E447: stage 0 71 - 77 min by phase (seed 0, min): E271 p1 14, E273 p2 8 / p3 11 / p4 10 / p5 4 / p6 3 / p7 8, E292 p3 4 / p4 4 / p5 2 / p6 1 / p9 3. Peak
  GPU 2.95 GB allocated; the step reserves 8100 MiB.
- The live stage-2 step (B' float32 + head bf16 + labels) is 0.33 s alone at batch 8 (E447; 0.39 at the end of the run); the nearest measured joint phase of stage 0,
  E273 p7 (all of its losses after phases 2 - 6), ran at 0.257 s a step; a one-run step adds the pixel losses' labels. The estimate of 2.5 - 3 h is a guess from these.
- No card of this checkout tried all losses at once from the grid head; the phases were found one by one (E271 - E292, E273 p7 is the joint end of them), so how
  hard "all at once" is has no measured evidence yet, which is why E456's probe comes first.
- D191 / E324 s: an end-to-end system with five rule steps existed (tag v1); the champion replaced them with the token head.

## Prediction and what would refute it
Topo F1 against `champ`: `ramp` -0.030 (-0.080 .. +0.005), `flat` -0.060 (-0.150 .. 0.0). Refuted: `ramp` within 0.010 of `champ` on both seeds (then the
three-stage training is a history, not a need); `flat` above `ramp` (then the devices are no help and the code is simpler than the plan).

## Validity checks (before any verdict is used)
- Default off: with `onestep.enabled 0` nothing of the stage trainers changes (the tests of the existing stages unchanged and green).
- The losses of stage 0's parts and of the head are the same functions as in the stages (imported, not copied); a test pins that at one seeded batch the
  one-run loss equals the sum of the parts' losses with the ramp at 1 and the shield off.
- At step 0 the pyramid equals the E271 head's weights; the head and the node head are the seeded random init.
- The shield: the pyramid's gradient from the token loss is exactly 0 before `pyr_shield` steps and above 0 after (logged).

## How the verdict is read
The standard rule per arm against `champ` with the problem's guards, the own-lane reading (D202, both seeds), and the stage-0 gates of the final B'. Wall
time and peak memory per arm. A KEEP is not an adoption: a run that is TIE with the champion and simpler is a base candidate for the owner's decision.

## Design delta
At an adoption only: R6 (three-stage training) is replaced by "grid head, then one run", R1 stays, and the stage-0 phases move to the history of the problem. The one
run replaces stage 0, which also trains B''s link, section, map-encoder and assignment heads (E273 p4 - p6, p9). The delivered path does not use them, but
`b_state` carries them and D184 / E443 start the map assignment from the map encoder: in this card they are dropped (not trained, not delivered), so the assignment
of E443 cannot be started from this B' without them; said in the verdict.

## Plan
- Code (PLAN_one_step.md W4 - W6) on top of the stage-0 branch's code (the parted GT and the refined table are its settings), in a worktree, default off:
  the `onestep` trainer, the combined loss, the ramp and the shield, a loader that yields B' labels and live token labels for the same batch; tests as in
  the checks above; the problem.json step `onestep` (the owner's edit).
- Before the start: the seed-0 probe to step 5000 sets the kill rules; `research tests lane_center --all`.
- Budget: 2 arms x 2 seeds x (2.5 - 3 h + 6 min) = 10 - 12 GPU hours.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
