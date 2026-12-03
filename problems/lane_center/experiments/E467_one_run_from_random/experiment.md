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
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
