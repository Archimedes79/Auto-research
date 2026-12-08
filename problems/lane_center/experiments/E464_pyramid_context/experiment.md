# E464 no-8-m pyramids with 4 m attention against the stored structure, and the stage-2 context, lab recipe

The card is the json block below: `research check <problem> E464` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Prepared 2026-12-03 by the chat "Spurmitte Experiments II" on the owner's order of that day ("Bereite die Experimente vor, dass nur ausgeführt werden muss"). Not started. A start needs the owner's explicit decision, as a row in `DECISIONS.md`, on four points (D208 asks for the owner's word, D209 says "E464 waits", D205 does not name this card):** (1) the card does not wait for the merge of `lane/pyramid`: it runs from the branch `lane/e464` (main plus that branch), which this card does not merge into main; (2) E461 has not concluded: `p4` takes the pyramid chat's candidate `no8n144x2`; (3) the six B' files are scratch of the pyramid lab (`PLAN_road_tokens.md` sections 12, 13: not pinnable), pinned here by sha256 only; (4) every number rests on partial trainings (a lab pixel run, node phases with the node head started from the stored B', then stage 2).

**Decided 2026-12-03 (D210 of `problems/lane_center/DECISIONS.md` in main):** the owner said "Starten" to these four points; the arms were not named, read as this card as it stands. The start script was called the same day and **held minutes later on the owner's word (D211), before any run**.

**Dropped 2026-12-03 (D213 of `problems/lane_center/DECISIONS.md` in main):** the owner dropped E464; it is not run and no run of it was started. The text below is the card as it was prepared.

```json card
{
 "id": "E464",
 "title": "pyramid structure and stage-2 context, lab recipe",
 "question": "on VAL, through the system's runs and judge, under the pyramid chat's lab recipe: does the structure without an 8 m level and with a 4 m neck that carries self-attention (p4: no8n144x2, two rounds; p1: no8n144x1, one round) give the lane graph more or less than the stored structure (p0)? And on the stored structure: does the stage-2 context of E463 (p0ctx: --ctx attn, one round) add to it?",
 "hypothesis": "a TIE in all three arms. Where measured, the structure did not move the pixel maps by more than 0.003 F1 nor the node decode (e293 phase-3 gate: node F1 .783 for ref, .784 / .784 for no8n144x2 at two seeds; no8n144x1 is not measured). E463 added a related but not identical block in stage 2 on the stored full-length pyramid and got +0.0050 topo F1 [+0.0023, +0.0079], inside the band. Expected against p0: p4 0.000 (range -0.015 to +0.010), p1 0.000 (-0.015 to +0.010), p0ctx +0.003 (-0.010 to +0.010).",
 "prediction": 0.0,
 "kind": "compare",
 "control": "p0",
 "seeds": [0, 1],
 "steps": ["tokens", "stage2", "predict", "evaluate"],
 "arms": {
  "p0": {"set": {"stage0": {"enabled": 0}, "tokens": {"enabled": 1}, "stage1": {"ident": "e464_ref"},
                 "stage2": {"head_init": "random", "none_weight": 0.25, "steps": 15000, "lr": 0.001, "node_lr_mult": 0.1, "curve_weight": 1.0, "curve_ramp": 5000, "guard_ratio": 1.5, "node_pos": "none"},
                 "gpu_mb": {"tokens": 1200, "stage2": 6000}},
         "note": "the control: the stored structure retrained in the lab (ref), E456's one-run recipe on top"},
  "p4": {"set": {"stage0": {"enabled": 0}, "tokens": {"enabled": 1}, "stage1": {"ident": "e464_x2"},
                 "stage2": {"head_init": "random", "none_weight": 0.25, "steps": 15000, "lr": 0.001, "node_lr_mult": 0.1, "curve_weight": 1.0, "curve_ramp": 5000, "guard_ratio": 1.5, "node_pos": "none"},
                 "gpu_mb": {"tokens": 1200, "stage2": 6000}},
         "note": "no8n144x2: no 8 m level (e3, d2 gone), a 4 m neck of 144 channels, a 3 x 3 token embedding, two rounds of self-attention with a Mix-FFN, a 1 x 1 convolution back to 144; 1.47 M parameters against 2.10 M and 9,273 against 9,354 MFLOP, the savings from the dropped 8 m level"},
  "p1": {"set": {"stage0": {"enabled": 0}, "tokens": {"enabled": 1}, "stage1": {"ident": "e464_x1"},
                 "stage2": {"head_init": "random", "none_weight": 0.25, "steps": 15000, "lr": 0.001, "node_lr_mult": 0.1, "curve_weight": 1.0, "curve_ramp": 5000, "guard_ratio": 1.5, "node_pos": "none"},
                 "gpu_mb": {"tokens": 1200, "stage2": 6000}},
         "note": "no8n144x1: the same with one round"},
  "p0ctx": {"set": {"stage0": {"enabled": 0}, "tokens": {"enabled": 1}, "stage1": {"ident": "e464_ref"},
                    "stage2": {"head_init": "random", "none_weight": 0.25, "steps": 15000, "lr": 0.001, "node_lr_mult": 0.1, "curve_weight": 1.0, "curve_ramp": 5000, "guard_ratio": 1.5, "node_pos": "none", "ctx": "attn", "ctx_rounds": 1},
                    "gpu_mb": {"tokens": 1200, "stage2": 6500}},
            "note": "p0 plus E463's context module (one round over the 4 m level, linear embedding, plain feed-forward, a zero-initialised projection added to feat2), trained by the head, B' node and curve losses"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 1500, "above": 0.5}, {"metric": "nll_s", "after_step": 3000, "above": 0.35}, {"metric": "curve", "after_step": 8000, "above": 0.8}],
 "note": "kill levels as E456 (untested on lab bodies). Every number is read under the lab recipe, never against the stored B', E456, E463 or the champion. Lab recipe: the pyramid trained from random weights for 11000 steps at batch 4 on 3000 TRAIN frames with the dense pixel loss, then the node parts 3 4 5 6 9 with the node head started from the stored B'; all of these parts and stage 2 keep the pyramid frozen, so no graph loss reaches the blocks built into p4 / p1. Never ctx on a pyramid with rounds built in. The B' files are copied to runs/e464_{ref,x2,x1}_s{seed}/model.pt; their sha256 and node gates stand in the section 'The six B' files', written by the start script before the card is frozen. The GT is the stored one."
}
```

## Why
- The owner pursues this card although E463 is a TIE (D208). `PLAN_road_tokens.md` section 13: attention at 4 m has two homes, in the pyramid and as an add-on of stage 2. The pyramid chat chose `no8n144x2` by simplicity, not by a pixel gain; whether the lane graph holds under it is not measured.

## What was seen before
- E463: the add-on on the stored pyramid, TIE +0.0050 topo F1 (seeds +0.0077 / +0.0022), engaged, no gain where the hypothesis looked.
- Pyramid chat (PLAN_pyramid 5d, 5e): pixel maps from scratch within 0.003 F1 across the measured structures; under the same phase-3 run the lab pyramids decode a little worse than the stored one (node F1 .780 / .781 against .788; the .783 / .784 of the hypothesis are the gates at the end of the node parts, not to be read against .788).
- `p4` / `p1` and the add-on are not the same block (section 13): token embedding, feed-forward, place of insertion, losses. `p1` against `p0ctx` compares two designs, not one block in two places.

## Prediction and what would count
Per arm against `p0` (ranges in the hypothesis). The judge's rule: KEEP = pooled gain of at least 0.010 with an interval above 0, both seeds positive, no guard broken.
- **TIE** (expected): the arm is not shown better or worse by 0.010 under the lab recipe; the interval is reported.
- **`p4` or `p1` loses at least 0.010 on both seeds:** the no-8-m structure costs lane score under the lab recipe; the choice by simplicity is open again before any full chain.
- **KEEP of `p4` or `p1`:** the structure as a whole gains under the lab recipe; it says nothing about attention alone and is no champion claim.
- **KEEP of `p0ctx`:** contradicts E463's TIE on the weaker base.

## Validity checks (before any verdict is used)
- All eight runs scored; `p0`'s seeds within 0.01; no rollback or resume (or named); the evaluator hash equal over the arms.
- Same recipe, same data: the composed configs differ in `name`, `stage1.ident`, `ctx`, `ctx_rounds`, `gpu_mb` only; per seed equal frame lines for steps 1 - 5 and equal start sha256 of the random head.
- Per seed, `p0` and `p0ctx` read the same B' file: their token caches are bit-equal and their first losses are equal.
- Every run's args `b_sha256` is its line in "The six B' files".
- Node gate of every body (e293 phase-3 gate, 150 VAL frames): node F1 at least 0.77 (the three existing bodies: .783, .784, .784), precision / recall within 2 m at least 0.75 / 0.5; the lab recipe fields equal. The start script refuses otherwise.
- `p0ctx` engaged as E463 defines it (`fuse_delta`). `p4` / `p1` have no engagement gate: their blocks are frozen before the card starts; the card critic's check of the two `no8n144x2` bodies on 8 VAL frames: switching the block off changes `feat2` by 33 % / 30 %. `no8n144x1` is not checked.

## Read beside the verdict (diagnostics, no verdict)
- As E463: far nodes (35 - 50 m), junction F1, lanes found, F1@0.5, own-lane numbers, node coverage.
- Cost: parameters, MFLOP and ms per frame (quiet GPU) per arm.
- Noise is unequal: `p0ctx` against `p0` is paired on the same B' file per seed; `p4` / `p1` against `p0` also carry the noise of different lab pyramid trainings, which the scene bootstrap does not see.

## Design delta
- **R1:** in `p4` / `p1` no graph loss reaches the new block (frozen from the lab pixel run on). **R6:** as E456 and E463, with a stage 0 that is itself two partial lab trainings. **R3 / R4:** `p4` / `p1` are cheaper than the stored structure, `p0ctx` adds about 8 % of the pyramid's FLOPs. **R16:** as E463. `DESIGN.md` changes only after a KEEP and the owner's decision.

## Plan
- Code: branch `lane/e464`, worktree `.claude/worktrees/e464` = main plus the merge of `lane/pyramid` (06760982: `pyr_top.py`, the pyramid's structure options, `--pyr`, the pixel review); no other code change. Two `not_drawn` entries in `training/architecture.json` for the two new modules.
- Checked 2026-12-03: `research tests lane_center --all` on the branch (76 min): all ok but the drawing check, which did not know the two new modules; with the two entries the drawing check is ok. The self-tests of `net.model.pyramid`, `net.model.pyr_top` and `evaluation.tests.test_pyramid_review` by hand (not in `problem.json`): ok; `research check` clean; end-to-end smoke of `p4`'s body (no ctx): `tokens` on TRAIN and VAL, 20 steps of stage 2 with the export read-back, `predict` on VAL, the dump read with `read_dump` / `check_b`: ok; the evaluation step was not run (it reads that dump).
- Start: after the owner's decision, `temp/b_pyr_2026-12-02/run_e464.sh` (scratch): waits for waiting card runs, trains the missing lab bodies with the pyramid chat's `run_rest_later.sh` (`ref` seed 1, `no8n144x1` seeds 0 and 1), copies the six files, checks the gates and recipe fields, writes the section below, commits, `research check`, `research start`.
- Until the bodies are built nobody changes the `pyramid` worktree, the lab scripts or main's pyramid and loss modules (the lab chain imports them).
- Budget: `tokens` about 10 min a run on a busy box and 3 GB of cache each (24 GB); stage 2 1.5 - 4 h a run; 8 runs about 14 - 30 GPU hours wall; the missing lab bodies about 3 h before that. At most two GPU slots, the scheduler keeps the memory slots.

## What speaks against it
Neither the pixel maps nor the node decode moved with the structure. The lab recipe is about one F1 point under the stored B', so a gain here is not a gain over the champion. `p0`'s two seeds are two different lab pyramids: a spread above 0.01 makes the whole card INVALID after all the GPU hours (starting `--arms p0` first would show it at a quarter of the cost; the script does not do that). About 20 GPU hours for a predicted TIE.

## The six B' files
(written by the start script before the start)

## Conclusion
