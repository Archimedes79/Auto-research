# E467 one run from random weights: E457 `flat` without the E271 grid head

The card is the json block below: `research check <problem> E467` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** D215 (the owner's "Ok" of 2026-12-03 in chat III to: build the option with which the run also learns its start, two runs once
E461 frees the GPU). Nothing is adopted by this card.

```json card
{
 "id": "E467",
 "title": "one run from random weights: pyramid, node head and token head with no stored network",
 "question": "on VAL: does ONE training that starts from random weights everywhere (pyramid, node head, token head; only the frozen GaussianCaR features come from outside) beat the champion, and how far is it from E457 flat, which starts from the stored E271 grid head?",
 "hypothesis": "the one run trains the pyramid on stage 0's pixel loss from step 1; the E271 pretraining (4000 steps) is a small part of the 20000 steps, so a pyramid at the full learning rate learns its maps inside the run",
 "prediction": 0.025,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E466.champ", "note": "the control: the champion of D182 (E441.curves' networks) as scored in E466"},
  "flat": {"from": "E457.flat", "note": "stored: the same one run with the pyramid from the E271 grid head (D215: the comparison)"},
  "rand": {"set": {"stage2": {"head_init": "random", "none_weight": 0.25, "b_init": "random", "e271_from": null, "train_nodes": 1, "train_pyr": 1, "steps": 20000, "bs": 8, "lr": 0.001, "node_lr_mult": 1.0, "pyr_lr_mult": 1.0, "pixel_weight": 1.0, "token_ramp": 0, "pyr_shield": 0, "curve_weight": 1.0, "guard_ratio": 1.5, "node_pos": "none"}, "gpu_mb": {"stage2": 9700}},
           "note": "E457 flat's settings with two changes: b_init random (no stored network) and pyr_lr_mult 1.0 (flat: 0.2, for a pyramid that came pretrained)"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}],
 "note": "Kill list and batch/steps as E457. The pyramid's learning rate is the head's (1e-3, as the E271 pretraining used); fit's warm-up (5 % = 1000 steps) is unchanged. gpu_mb 9700 = E457 flat's reserved peak 9.75 GB x 954 + 400. Started only after all E461 runs have ended (the pyramid chat's cards go first). The GT is the stored one, as in E457 (a comparison; to be repeated on the refined GT after E453)."
}
```

## Why
- D204 / the owner's standard of 2026-12-02: one network from scratch in one run. E457 `flat` beats the champion (+0.0366 [+0.0280, +0.0448]) but starts from the
  stored E271 grid head, trained 2026-11-03 outside the research system; the base config cannot make it (E457's champion review, `review_flat.md`: doubt).
- If `rand` holds, the chain is one command from random weights and a recipe the base config can hold.

## What was seen before
- E457 `flat` (seeds 0 / 1): topo F1 0.7417 / 0.7411; the first valid token at step 65 / 67; node gate at the end F1 0.815 / 0.816; stage 2 about 201 min a run (one run without a resume), 9.7 GB reserved.
- The E271 head itself: 4000 steps at batch 8, lr 1e-3, from random weights (VAL cov5 0.72, prec1 0.87 for seed 0): a pyramid learns centre maps from scratch in a short training.
- A probe of the code before the start (2026-12-03, CPU, 2 steps at batch 2 on real data, not a run of the card): every path ran, the gate was read without the E271 comparison; no valid token yet (expected: a fresh node head).

## Prediction and what would refute it
Topo F1 against `champ`: `rand` +0.025 (-0.030 .. +0.040), that is about 0.01 below `flat` (+0.037). Refuted: `rand` no better than `champ` (the stored start carries part of E457's gain),
or `rand` above `flat` (the E271 start costs something). Reading against `flat` (the card's own, the judge compares with `champ` only): pooled and per-seed difference `rand` - `flat`;
"holds" = the pooled difference is not below -0.010.

## Risks, named before the start
- From a random pyramid the node head may make no valid token for long: the trainer kills a run without one in the first 1000 steps (the warm-up's length). A kill there is a result of this card
  ("from random, as set, it does not start"), not a reason to change the card.
- 20000 steps may be too few without the pretraining.

## Validity checks (before any verdict is used)
- As E457's list; instead of its pyramid check: `train.log` says "no stored network", `e271_sha256` is null in the run's args, no `--e271-from` in the argv, the start file's pyramid is the seeded init.
- A resumed run is reported as such (`resumed_at`); roll-backs ("ROLL-BACK", `rollbacks_at`) and kills are reported.

## How the verdict is read
The standard rule per arm against `champ` with the problem's guards, the difference `rand` - `flat` as above, the own-lane reading (D202, both seeds), the node gate of the final B', wall time and
peak memory. A KEEP is not an adoption (D205: asked); the adoption question of Q-2026-12-03b is asked again with this card's result.

## Design delta
At an adoption only, as E457's: R6 becomes "one run from random weights"; B''s link, section, map-encoder and assignment heads are not trained; the pixel loss is stage 0's `pos l1` (R14 open).

## Plan
- Code: commits d995ff4a and ca72f4d4 on `lane/e467-start` (`--b-init random`, `qgates.NO_REF`, tests); `ar-critic` code review (no defect in the training code; its two test findings fixed); `test_lane_train`, `test_net_layering`, `test_jlive_train selftests` and a two-step probe on real data pass.
- **Run from the branch, not from `main`** (as E461 from its own): the sigma chain's merge of 2026-12-03 changes the same files and the evaluator (518b1fbe4116 -> 28e6878b464e), so running on the branch keeps `champ` and `flat` comparable without a re-scoring.
  The full tests (mutant passes included), `research anchor` and the merge into `main` follow after the runs, on the new `main`; **until then the mutant pass of this change has not run to its end**.
- `research check lane_center E467` in the work tree; after E461 and the pyramid chat's following lab job: `research start lane_center E467` from the work tree.
- Budget: 2 seeds x about 3.5 h, about 7 GPU hours.

## Conclusion
Judged 2026-12-04 (`research judge lane_center E467 --write`, records commit fd7fc3e0; both `rand` runs from the snapshot 6ce655cfe51c). Score `graph.topo_F1`, split VAL
(873 frames, 22 scenes: the judge warns that a scene bootstrap is narrow below about 30 scenes), 2 seeds, 2000 draws, band 0.010, control `champ` (E466.champ). TEST not used.

| arm | pooled topo F1 | gain | interval | seed 0 | seed 1 | verdict |
|---|---|---|---|---|---|---|
| `champ` | 0.7048 | | | 0.7022 | 0.7072 | control |
| `flat` (stored, E457) | 0.7414 | +0.0366 | [+0.0280, +0.0448] | 0.7417 | 0.7411 | KEEP |
| `rand` | 0.7561 | +0.0514 | [+0.0392, +0.0636] | 0.7597 (+0.0574, [+0.0454, +0.0715]) | 0.7526 (+0.0453, [+0.0285, +0.0622]) | KEEP |

`rand` - `flat` (the card's own reading; paired over the same frames with the core's compute step, 2000 draws, a diagnostic): pooled +0.0147 [+0.0085, +0.0218], seed 0
+0.0180 [+0.0115, +0.0243], seed 1 +0.0115 [+0.0025, +0.0210]. "Holds" (not below -0.010): yes.

**One training from random weights everywhere beats the champion on both seeds, and lies above the same run started from the E271 grid head.** No guard is broken.

Prediction and refutation:
- +0.025 (-0.030 .. +0.040) is missed upward (+0.051), and "about 0.01 below `flat`" is wrong in sign.
- The refutation "`rand` above `flat`" is met to the letter. It does **not** show that the E271 start costs something: `rand` differs from `flat` in two settings
  (`b_init`, and `pyr_lr_mult` 0.2 -> 1.0), and no arm separates them.

Numbers beside the score (mean of the seeds, `champ` / `flat` / `rand`):
- Guards: junction F1 0.3123 / 0.3494 / 0.3913, F1@1.0 0.8556 / 0.8693 / 0.8750, lanes found 0.7166 / 0.7373 / 0.7428, duplicates 0.0648 / 0.0339 / 0.0202,
  vertices per 100 m 17.45 / 16.52 / 15.17.
- Topo precision 0.734 / 0.782 / 0.803, topo recall 0.678 / 0.705 / 0.715; junction precision 0.212 / 0.249 / 0.302, **junction recall 0.594 / 0.585 / 0.555**
  (lower); heading error 8.74 / 8.43 / 8.02 deg; false length share 0.052 / 0.049 / 0.045.
- Scenes better (of 22): against `champ` 21 / 18 (seed 0 / 1), against `flat` 21 / 16. Scene 23 is worse than the champion on both seeds (-0.027 / -0.052).
- Own-lane reading (D202, 873 frames with a start, champion decode; scratch `temp/_session_scratch_e454/ego_diag455.py`): start found 0.970 / 0.985 / 0.988; recall
  at 15 m 0.862 / 0.879 / 0.894 and at 30 m 0.806 / 0.834 / 0.853; precision at 15 m 0.864 / 0.882 / 0.914 and at 30 m 0.785 / 0.833 / 0.877; false forks per frame
  0.322 / 0.245 / 0.149; complete forks (of 174) 0.785 / 0.845 / 0.842; branches found (of 353) 0.830 / 0.871 / 0.862.
- Node gate of the final B' (150 VAL frames, node existence at 2 m, step 20000; F1 / precision / recall): seed 0 0.817 / 0.933 / 0.932, seed 1 0.816 / 0.933 / 0.935
  (`flat`: 0.815 / 0.929 / 0.921 and 0.816 / 0.930 / 0.922). The start from random weights was no problem: valid tokens by step 50 (46 / 27 in the largest frame),
  gate F1 0.846 / 0.794 at step 1000.
- Wall time and memory (stage 2, 20000 steps, batch 8): seed 1 in one piece 183 min, seed 0 about 191 min in two pieces; 0.55 - 0.57 s/step; peak GPU memory
  allocated / reserved 7.1 / 9.75 GB: no other training fits beside it. As `flat`, **not cheaper** than the staged chain (E447: 148 - 165 min a seed). The delivered
  network has `flat`'s tensor names and shapes (273).
- Inference (the review's reading): 2.3231 M parameters and 94.52 MiB peak, as the champion; the `rand` runs were measured quiet at 21.0 / 20.3 ms median. The
  champion's own runs were not quiet, so there is no side-by-side time.

Validity:
- Evaluator, GT signature, engine and frames equal the control's in every run (518b1fbe4116, 5a92e34113f3, 56f4fe59f85ced30, 873), no warnings in the results.
- From random weights: `train.log` says "no stored network", `e271_from` and `e271_sha256` are null, no `--e271-from` in the argv; the reviewer rebuilt B' from
  each seed and found all 192 tensors equal to the start file. The run's settings differ from `flat`'s in `b_init`, `e271_from` and `pyr_lr_mult` only.
- No roll-back, no kill, no skipped step: largest `nll_s` from step 10000 0.138 / 0.159 (kill above 0.5), largest `curve` from step 12000 0.371 / 0.411 (0.8).
- Resumed: seed 0 once, from step 2500, after "CUDA error: unknown error" at step 2780 (seed 0 draws a new batch order from there).
- Code: the fast checks named in the Plan passed before the start; **the mutant pass of this change has not run to its end** (as the Plan says).

What this does not show:
- Which of the two changes (random start, the pyramid's learning rate) carries the gain over `flat`.
- Not from scratch in the strictest sense: the frozen GaussianCaR features still come from outside, as for every lane network.
- Trained and scored on the stored GT (D195 / D205: a comparison); to be repeated on the refined GT after E453. The newer evaluator on `main` (D218) was not used.
- The soft output layers are not measured on `rand`. E468 reads `flat` with them at 0.768 (junction recall 0.479), above `rand` without them (0.756, 0.555).

What follows: `rand` is the candidate, not `flat`. The champion is unchanged.

Champion review of `rand` (D171, `ar-critic`, `review_rand.md`, commit a758f1ee): **doubt**, with nothing found that is a reason to reject.
- Confirmed by the reviewer's own re-scoring: all `graph.*` numbers; against `flat` +0.0147 [+0.0081, +0.0214].
- Junction recall is traded for precision (lower in 17 of 22 scenes); the loss is off the own lane, and paths through forks and merges are found more often
  (the reviewer's diagnostic, not a number of the scorer: 0.719 `champ`, 0.759 `rand`).
- Pictures: fewer stray and doubled links in intersections; the losses are gaps and a false diagonal on the straight road of scene 23, and one frame (k796, seed 1)
  with about 35 m of the oncoming lane missing near the car.
- Why doubt: the decision is the owner's (D215); junction recall; the code is not merged and its mutant pass is open.
- For an adoption: merge `lane/e467-start` with the full tests onto the new `main`; the anchor there must reproduce the records' numbers; no `--recipe` is needed
  (the reviewer's read-only check of `champions.base_settings`); `training/architecture.svg` still draws the three-stage chain.
- As the Design delta says: B''s link, section, map-encoder and assignment heads are not trained (E443's assignment cannot start from this network), and R14's
  lateral loss has no option in this mode.

Nothing is adopted without the owner's decision.
