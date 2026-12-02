# E464 the 4 m context built into the pyramid against added in stage 2, under the lab recipe

The card is the json block below: `research check <problem> E464` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Prepared 2026-12-03 by the chat "Spurmitte Experiments II" on the owner's order of that day ("Bereite die Experimente vor, dass nur ausgeführt werden muss"). Not started: D208 asks for the owner's word before the start, D205 does not name this card. Two things differ from the gate of `PLAN_road_tokens.md` section 13 and a start accepts them: (1) E461 has not concluded, the arm `P4` takes the pyramid chat's candidate `no8n144x2` (PLAN_pyramid 5d); (2) the code of `lane/pyramid` is not in main (D209: it follows `lane/sigma-chain`): the card runs from the branch `lane/e464` = main + `lane/pyramid`, which is not merged into main by this card.**

```json card
{
 "id": "E464",
 "title": "the 4 m context in the pyramid or in stage 2, lab recipe",
 "question": "on VAL, through the system's runs and judge, under the pyramid chat's lab recipe: does the 4 m attention of the owner's drawing give the lane graph more than the stored structure does, either built into the pyramid (stage 0, trained by the pixel and node losses: no 8 m level, a 4 m neck of 144 channels, two rounds `P4` or one round `P1`) or added in stage 2 on the stored structure (`--ctx attn`, one round, trained by the lane loss, `P0ctx`)?",
 "hypothesis": "a TIE in all three arms. No structure moved the pixel maps by more than 0.003 F1 or the phase-3 node F1 (PLAN_pyramid 5d, 5e), and E463 added the same attention in stage 2 on the stored pyramid and got +0.0050 topo F1 [+0.0023, +0.0079], inside the band. What the pixel numbers cannot show is context for the node decisions: the lane head reads the 2 m features, which the attention changes in all three arms. Expected: P4 0.000, P1 0.000, P0ctx +0.003, each against P0.",
 "prediction": 0.0,
 "kind": "compare",
 "control": "P0",
 "seeds": [0, 1],
 "steps": ["tokens", "stage2", "predict", "evaluate"],
 "arms": {
  "P0": {"set": {"stage0": {"enabled": 0}, "tokens": {"enabled": 1}, "stage1": {"ident": "e464_ref"},
                 "stage2": {"head_init": "random", "none_weight": 0.25, "steps": 15000, "lr": 0.001, "node_lr_mult": 0.1, "curve_weight": 1.0, "curve_ramp": 5000, "guard_ratio": 1.5, "node_pos": "none"},
                 "gpu_mb": {"tokens": 1200, "stage2": 6000}},
         "note": "the control: the lab reference pyramid (the stored structure, retrained from scratch in the lab, then the node parts 3 4 5 6 9), E456's one-run recipe on top"},
  "P4": {"set": {"stage0": {"enabled": 0}, "tokens": {"enabled": 1}, "stage1": {"ident": "e464_x2"},
                 "stage2": {"head_init": "random", "none_weight": 0.25, "steps": 15000, "lr": 0.001, "node_lr_mult": 0.1, "curve_weight": 1.0, "curve_ramp": 5000, "guard_ratio": 1.5, "node_pos": "none"},
                 "gpu_mb": {"tokens": 1200, "stage2": 6000}},
         "note": "the lab pyramid no8n144x2 (two rounds at 4 m built in): 1.47 M parameters against 2.10 M, 9,273 MFLOP against 9,354; the same recipe line by line"},
  "P1": {"set": {"stage0": {"enabled": 0}, "tokens": {"enabled": 1}, "stage1": {"ident": "e464_x1"},
                 "stage2": {"head_init": "random", "none_weight": 0.25, "steps": 15000, "lr": 0.001, "node_lr_mult": 0.1, "curve_weight": 1.0, "curve_ramp": 5000, "guard_ratio": 1.5, "node_pos": "none"},
                 "gpu_mb": {"tokens": 1200, "stage2": 6000}},
         "note": "the lab pyramid no8n144x1 (one round built in): the arm with the same number of rounds as P0ctx"},
  "P0ctx": {"set": {"stage0": {"enabled": 0}, "tokens": {"enabled": 1}, "stage1": {"ident": "e464_ref"},
                    "stage2": {"head_init": "random", "none_weight": 0.25, "steps": 15000, "lr": 0.001, "node_lr_mult": 0.1, "curve_weight": 1.0, "curve_ramp": 5000, "guard_ratio": 1.5, "node_pos": "none", "ctx": "attn", "ctx_rounds": 1},
                    "gpu_mb": {"tokens": 1200, "stage2": 6500}},
            "note": "P0 plus E463's context module (one round of self-attention over the 4 m level, zero-initialised projection added to feat2), trained by the lane loss"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 1500, "above": 0.5}, {"metric": "nll_s", "after_step": 3000, "above": 0.35}, {"metric": "curve", "after_step": 8000, "above": 0.8}],
 "note": "the kill levels are E456's. Every number is read under the lab recipe (lab pyramids: 3000 TRAIN frames, 11000 steps at batch 4 with the dense loss from scratch, then the node parts 3 4 5 6 9 with the node head initialised from the stored B'), never against the stored B', E456 or the champion. Never `ctx` on a pyramid with rounds built in (round budget of two). The B' files are scratch of the pyramid chat, copied to runs/e464_{ref,x2,x1}_s{seed}/model.pt before the start; each run records the sha256 of its B' (args b_sha256). Known at card time: e464_ref_s0 83c75c00c564e147cc88a8ac6950b7f1726c6dfbd1d3aef6ab5ec14f65ea6b7a, e464_x2_s0 0b983f060b5d8cce1edf9cd2703cd384b4c16823b8c745f5c8a4258281ba1bd6, e464_x2_s1 e427ba7fb45b01763a9bef66b1097a8122797e618252eec022ec002bcb8a3cac; e464_ref_s1 and e464_x1_s0 / s1 are trained by the lab chain before the start. The GT is the stored one."
}
```

## Why
- The owner pursues this card although E463 is a TIE (D208). `PLAN_road_tokens.md` section 13: the add-on of stage 2 and the attention inside the pyramid are one block in two homes; E463 tested the add-on on the stored pyramid, this card puts both homes on the same lab base.
- At equal score the built-in form is the cheaper one (no 738 MFLOP, 30 % fewer parameters).

## What was seen before
- E463: the add-on, TIE +0.0050 topo F1 (seeds +0.0077 / +0.0022), engaged, no gain where the hypothesis looked, quiet-GPU ms not measured.
- Pyramid chat (PLAN_pyramid 5d, 5e): from scratch no structure moves the maps by more than 0.003 F1; phase-3 node F1 .780 (ref) against .781 (no8n144x2); the lab pyramids are about one F1 point behind the stored B' (.788).
- The route executed on 4 TRAIN and 4 VAL frames (PLAN_road_tokens 13): the `tokens` step builds from a lab body, stage 2 and the predict step find that body through the cache; peak 0.47 GB.

## Prediction and what would count
P4 and P1 0.000, P0ctx +0.003 topo F1 against P0. A KEEP is the judge's rule (pooled gain of at least 0.010, interval above 0, both seeds positive, no guard broken). A KEEP of `P4` or `P1` says the built-in attention helps under the lab recipe; it is not a champion claim: that needs the same pyramid from a full stage 0 (the owner's one-run standard) and the owner's decision.

## Validity checks (before any verdict is used)
- All eight runs scored; `P0`'s seeds within 0.01; no rollback or resume (or named); the evaluator hash equal over the arms.
- Same recipe, same data: the composed configs differ in `name`, `stage1.ident`, `ctx`, `ctx_rounds`, `gpu_mb` only; equal frame lines for steps 1 - 5 per seed; equal start sha256 of the random head per seed.
- The B' of every run is the file named above (args `b_sha256`); each lab B' passed the lab's node gate (within 2 m precision 0.75, recall 0.5).
- `P0ctx` engaged as E463 defines it (`fuse_delta`).

## Read beside the verdict (diagnostics, no verdict)
- As E463: far nodes (35 - 50 m), junction F1, lanes found, F1@0.5, own-lane numbers, node coverage; P1 against P0ctx at equal rounds.
- Cost: parameters and MFLOP per arm; ms per frame in a quiet-GPU session.

## Design delta
- **R6** (stage 0, then one live run): attacked as in E456 and E463; here stage 0 is itself two partial lab trainings. **R3 / R4:** `P4` / `P1` are cheaper than the stored structure, `P0ctx` adds about 8 % of the pyramid's FLOPs. **R16:** as in E463. `DESIGN.md` changes only after a KEEP and the owner's decision.

## Plan
- Code: branch `lane/e464`, worktree `.claude/worktrees/e464` = main plus the merge of `lane/pyramid` (06760982: `pyr_top.py`, the pyramid's structure options, `--pyr`, the pixel review); no other change. Not merged into main (D209).
- Before the start: the card critic's acceptance, `research tests lane_center --all` on the branch, `research check lane_center E464` clean in the worktree, an end-to-end smoke of the attention arm (tokens, 20 steps of stage 2, predict; throw-away, not a record), the three missing lab bodies and the copies of all six (script `temp/b_pyr_2026-12-02/run_e464.sh`, scratch).
- Start: `research start lane_center E464` from the worktree, on the owner's word.
- Budget: 8 runs x (about 5 min of tokens + 15000 steps at 0.34 - 0.56 s + 6 min predict / evaluate) = 1.7 - 2.6 h each on a quiet box, about 14 - 21 GPU hours, plus about 3 h for the missing lab bodies. At most two GPU slots, the scheduler keeps the memory slots.

## What speaks against it
Neither the pixel maps nor the node decode moved with any structure. The lab recipe is about one F1 point under the stored B', so a gain here is not a gain over the champion. E461 has not declared a winner. Two partial trainings and their order sit under every number, so a result is an impression until the chain is repeated from scratch. About 20 GPU hours for a predicted TIE.

## Conclusion
