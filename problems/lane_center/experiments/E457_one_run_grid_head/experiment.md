# E457 one run from the E271 grid head: pyramid, node head and token head trained together

The card is the json block below: `research check <problem> E457` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Code in `main` since 2026-12-02 (cb5915c7, from branch `lane/e457-onestep`); no new step and no `problem.json` edit: the one run is five default-off options of the stage-2 trainer (`b_init`, `e271_from`, `pixel_weight`, `token_ramp`, `pyr_shield`; `jlive_train`, `lane_train.stage_args`, `base.json`), so the steps are `stage2`, `predict`, `evaluate` as in E456 and the kill rules read `stage2/log.jsonl`. The W4 - W6 rows of PLAN_one_step.md (a trainer `onestep_train.py` and a step `onestep`) are superseded by this option design. Start authority: the owner's order of 2026-12-02 in chat III ("Plane die Trainings und führe sie nacheinander durch", after D204), one run after another, started by this chat's chain script; the GPU order was settled by the lead at 15:05 (the card runs go before the pyramid lab's scratch jobs).**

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
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E466.champ", "note": "the control: the champion of D182 (E441.curves' networks), predicted and scored by the current evaluator in E466 (0.7022 / 0.7072, the numbers of E450). Changed before the first start: E450's scoring used the evaluator of before D206, which would end this card's judge INVALID as E456's did"},
  "ramp": {"set": {"stage2": {"head_init": "random", "none_weight": 0.25, "b_init": "e271", "e271_from": "runs/e271_a_s{seed}/model.pt", "train_nodes": 1, "train_pyr": 1, "steps": 20000, "bs": 8, "lr": 0.001, "node_lr_mult": 1.0, "pyr_lr_mult": 0.2, "pixel_weight": 1.0, "token_ramp": 4000, "pyr_shield": 4000, "curve_weight": 1.0, "guard_ratio": 1.5, "node_pos": "none"}, "gpu_mb": {"stage2": 9400}},
           "note": "all losses of stage 0's last parts (nodes, node type and flags, direction, lateral position; the pixel maps: centre, direction, offset) and the head's losses (link likelihood with none, type, handle scales, curves) in one run of 20000 steps; the head's losses ramp 0 -> 1 over the first 4000 steps; the head's losses do not reach the pyramid for the first 4000 steps while B''s node and pixel losses do (the head's branch reads a second pass of the node stage on the detached pyramid output, `node_stage(P.detach())`; a single detach of the pyramid output would block B''s node loss too)"},
  "flat": {"set": {"stage2": {"head_init": "random", "none_weight": 0.25, "b_init": "e271", "e271_from": "runs/e271_a_s{seed}/model.pt", "train_nodes": 1, "train_pyr": 1, "steps": 20000, "bs": 8, "lr": 0.001, "node_lr_mult": 1.0, "pyr_lr_mult": 0.2, "pixel_weight": 1.0, "token_ramp": 0, "pyr_shield": 0, "curve_weight": 1.0, "guard_ratio": 1.5, "node_pos": "none"}, "gpu_mb": {"stage2": 9400}},
           "note": "the ablation: every loss from step 0, no ramp, no shield"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}],
 "note": "D204. The owner's order of 2026-12-02 starts it after E456 seed 1 and E465 (one run after another). Memory and time were measured before the first start by a probe of 200 steps at batch 8 (not a run of the card): 7.60 GB allocated, 9.40 GB reserved, 0.80 - 0.90 s/step with the GPU otherwise free and 2 loader workers, so 2 arms x 2 seeds x about 4.5 - 5 h = about 19 GPU hours (the earlier guess was 10 - 14); `gpu_mb` 9400 = reserved x 954 + 400 (the rule of base.json). Batch size 8, 20000 steps = 160 thousand samples (stage 0: 31750 steps at batch 4 - 8). The learning rates are stage 0's own (`qgraph_train.LR`: the node head 1e-3 in phase 3, the pyramid 2e-4 in the joint phases 7 and 9): head 1e-3, node head x 1.0, pyramid x 0.2. The kill list is conservative and set from scales that are known, not from a seed-0 probe (a probe to step 5000 would cost 45 - 60 GPU minutes on a card whose slots are scarce): `nll_s` and `curve` are E456's healthy scales with the largest single rows 0.22 and 0.53, the levels sit at 0.5 and 0.8 from steps 10000 and 12000 (the head's losses are at full weight from step 4000 and the node head has had 6000 steps); the stage-0 node gate (`gate_node_prec_2m` 0.75 and `gate_node_rec_2m` 0.5 are stage 0's own thresholds at its phase 3) is read every 1000 steps by the trainer and killed below 0.5 and 0.3 from step 8000; the trainer's own rules of this mode (no valid token in 1000 steps, B''s node loss rising, LabelOverflow, a non-finite loss, the frozen tensors) stay on. The first run is also the probe: it is read at its gate rows (steps 1000 - 5000) and stopped by hand, with the decision recorded, if it is broken; the kill levels are not tightened afterwards. The GT is the stored one (D195 is asked in PLAN_one_step.md section 7); on the refined parted GT the same card follows E453. Outside the loss, as in the champion (D167): the map snap, the close-token step, the soft layers and every hard step (R1, named)"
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
  hard "all at once" is has no measured evidence yet. E456 seed 0 (VAL topo F1 0.7133, random token head on live tokens, the stored B' with only its node head moving) shows that a random head learns on moving tokens; it says nothing about the pyramid and a random node head trained with it.
- A fresh node head makes no valid token at first (its existence starts at sigmoid(-4) = 0.018, the bar `P_ACTIVE` is 0.05): the head's loss is an empty sum until B''s own losses have lifted some cell (the coder's CPU probe of the first step on real frames: 0 valid tokens, node loss 12.15, pixel loss 5.70). How many steps that takes is not measured; the trainer kills a run that has no valid token at step 1000.
- D191 / E324 s: an end-to-end system with five rule steps existed (tag v1); the champion replaced them with the token head.
- A probe of the code before the first start (2026-12-02, 22:11 - 22:39, after the prediction was written; it is unchanged): 1000 steps at batch 4 and 200 at batch 8 with the ramp and the shield cut short (400 and 80 steps), seed 0's start, not runs of the card and nothing judged from them. A first try at batch 8 under a cap of 6.15 GiB ran out of memory. Both runs went to the end and wrote and re-read `model.pt`: the first valid token at step 17 / 8, no overflow, no roll-back, the node gate (150 VAL frames) F1 0.81, precision 0.91, recall 0.89 - 0.90 at step 1000 / 200.

## Prediction and what would refute it
Topo F1 against `champ`: `ramp` -0.030 (-0.080 .. +0.005), `flat` -0.060 (-0.150 .. 0.0). Refuted: `ramp` within 0.010 of `champ` on both seeds (then the
three-stage training is a history, not a need); `flat` above `ramp` (then the devices are no help and the code is simpler than the plan).

## Validity checks (before any verdict is used)
- Default off: with the five options unset nothing of the stage trainers changes (the recorded numbers of the stage-2 selftest, the QData items and `collate` bit-equal on real frames; `research tests lane_center --all` green before the merge).
- The losses of stage 0's parts and of the head are the same functions as in the stages (imported, not copied); a test pins that at one seeded batch the
  one-run loss equals the sum of the parts' losses with the ramp at 1 and the shield off.
- At step 0 the pyramid equals the E271 head's weights (the loaded-key count is logged and asserted); the head and the node head are the seeded random init.
- The shield: the pyramid's gradient from the head's loss is exactly 0 up to `pyr_shield` steps and above 0 after (logged at the first step with a valid token; `shield` in the row is 1 while it holds).
- The start state: `<run>/start/model.pt` (the run's own start B', sha256 in the recipe) is what the evaluation's `check_b` compares the exported B' with; a stale start file is refused at a resume.
- In `log.jsonl`: `head_w` 0 -> 1 over the first 4000 steps (`ramp`), the gate rows `gate_node_f1` / `gate_node_prec_2m` / `gate_node_rec_2m` at steps 1000, 2000, ... and at the last step (the row of step i is B' after i - 1 updates), `gn_pyr`, `clip_pyr` and `pshare` over steps 4000 - 4500 (the shield ends and the head's gradient joins the pyramid in one step; the pyramid's clip group then scales B''s own share).
- `rollbacks_at` empty or reported (fit's loss-spike guard reads the total including the ramped head terms; `guard_ratio` 1.5); no kill; the trainer's own rules of this mode did not fire.
- A resumed run is reported as such: a resume gives a new batch order (`resumed_at`), so the state is exact only for the same batches.

## How the verdict is read
The standard rule per arm against `champ` with the problem's guards, the own-lane reading (D202, both seeds), and the stage-0 gates of the final B'. Wall
time and peak memory per arm. A KEEP is not an adoption: a run that is TIE with the champion and simpler is a base candidate for the owner's decision.

## Design delta
At an adoption only: R6 (three-stage training) is replaced by "grid head, then one run", R1 stays, and the stage-0 phases move to the history of the problem. The one
run replaces stage 0, which also trains B''s link, section, map-encoder and assignment heads (E273 p4 - p6, p9). The delivered path does not use them, but
`b_state` carries them and D184 / E443 start the map assignment from the map encoder: in this card they are dropped (not trained, not delivered), so the assignment
of E443 cannot be started from this B' without them; said in the verdict. The pixel loss is stage 0's (`pos l1`, the champion's setting); R14 asks for the lateral position loss on the pixel centre map in every stage that trains it, and this mode has no option for it: said in the verdict. R1 (the pixel loss reaches `lines05`) and R6 (a one-run option exists, off by default) are touched by the code, not edited.

## Plan
- Code: done on `lane/e457-onestep` (commits 50f80162 and the critic's follow-up): the five options of `jlive_train`, a live loader with the pixel targets, the start file, the gate rows; tests in `test_jlive_train`, `test_lane_train`, `test_e2e_reach`. The critic's code review (2026-12-02) found no defect in the default-off path or the loss composition and asked for: the overflow step keeps B''s own terms, two kill rules of the mode, a test and mutant for the overflow branch, the count of the loaded E271 keys, the refusal with `stage0.enabled`.
- Before the start: `git rebase main`, `research tests lane_center --all`, the fast-forward merge into `main` (no push), `research anchor lane_center E450.champ`; then `research check lane_center E457` and the start of one run at a time: `ramp` seed 0, `flat` seed 0, `ramp` seed 1, `flat` seed 1 (the chain script of this chat; a failed run is resumed twice).
- The owner's word of 2026-12-02, 21:00 in chat III ("alles einreihen und laufen lassen"): all four runs are queued and follow each other without a hand step. The first run's gate rows are still read (steps 1000 - 5000) while the chain goes on; a run stopped by a card kill or by the trainer's own rule is a result and the chain goes on to the next one, a run that crashes three times or is stopped by hand ends the chain.
- Budget: 2 arms x 2 seeds x (4.5 - 5 h + 6 - 11 min), about 19 - 21 GPU hours, from the probe's 0.80 - 0.90 s/step; `gpu_mb` 9400 fits beside no other training step: the run waits until the GPU is otherwise free.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
