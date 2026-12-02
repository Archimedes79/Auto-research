# E456 one run from a random token head on live tokens: no token cache, no stage 1

The card is the json block below: `research check <problem> E456` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Ready to start after E454's answer (D205). The code (PLAN_one_step.md W1 - W3, default off) is in main since 2026-12-02 (bce5937e, 482fa530); `research check lane_center E456` passes there.**

```json card
{
 "id": "E456",
 "title": "one run from a random token head on live tokens: no token cache, no stage 1",
 "question": "on VAL: does ONE training run, in which the token head starts from random weights and learns on live tokens together with B''s node head (the pyramid frozen), with the link curve loss ramped in, reach the champion that needs a token cache, a stage 1 and a stage 2?",
 "hypothesis": "D204 asks for one differentiable training. Stage 1 exists to train the head on cached tokens at about half the cost of a live step (0.15 against 0.33 s alone) and on tokens that do not move; stage 2 then lets B''s node head and the curves in. The cache is an accelerator, not a need of the method. In one live run the head learns on tokens that move with the node head: harder at the start, but the labels are the live ones all along and no stage-1 head has to be 'repaired' by stage 2. The expected cost is about 85 - 110 min against 55 min for token cache + stage 1 + stage 2 at the alone rates, so a TIE here is no time saving; it is the first proof that one run does it, and the step towards E457. A pyramid arm is not in this card: E454 decides whether the pyramid may move, and a random head's gradient into the pyramid from step 0 would need the shield of E457.",
 "prediction": -0.01,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E450.champ", "note": "the control: the champion of D182 (E441.curves' networks), predicted and scored in E450"},
  "live15k": {"set": {"stage2": {"head_init": "random", "none_weight": 0.25, "steps": 15000, "lr": 0.001, "node_lr_mult": 0.1, "curve_weight": 1.0, "curve_ramp": 5000, "guard_ratio": 1.5, "node_pos": "none"}, "gpu_mb": {"stage2": 6000}},
              "note": "one run of 15000 steps: the token head random (stage 1's loss weights: none 0.25), absolute learning rates head 1e-3 and B''s node head 1e-4 (the trainer's per-group multiplier 0.1), one cosine schedule with warm-up, the curve loss ramped linearly from 0 to its weight over the first 5000 steps, fit's loss-spike guard at ratio 1.5 instead of 1.2 (the ramp lifts the 100-step mean loss: the coder's scratch estimate of a rollback at 1.2 is 6 - 40 %, 70 % or more after a bump when the head's key weights switch at forward 1000); B' (pyramid and node head) from the stored e292_a, the pyramid frozen; delivered with snap and close-token step as the champion"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 1500, "above": 0.5}, {"metric": "nll_s", "after_step": 3000, "above": 0.35}, {"metric": "curve", "after_step": 8000, "above": 0.8}],
 "note": "D204. Start only after E454 and after the owner's word for the GPU time (about 3.5 - 4.5 GPU hours for both seeds); a seed-0 probe to step 3000 (about 15 - 25 min) comes first. The GT is the stored one (D195 is asked in PLAN_one_step.md section 7). Outside the loss, as in the champion (D167): the map snap, the close-token step, the soft layers and every hard step (R1, named). The nll_s kill levels are 2 - 3.5 times the E447 stage-1 values (single logged rows reach 0.18 after step 3000 in runs that work, mean 0.105; at 1000 - 1500: 0.14 - 0.15); they fire on one logged row, so a later card may use a smoothed value"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
- D204: one training from the BEV features to the graph. The staged chain trains the head on a cache (stage 1), then lets B''s node head and the
  curves in (stage 2). This card removes the cache tensors and stage 1 and keeps everything else of the champion (the stored B', the labels, the delivery).
- Per step a live step costs 0.33 s alone (E447 stage 2, steps 600 - 1900; 0.39 at the end) against 0.15 s for a cached stage-1 step; the live step is B'
  forward in float32, the labels (0.046 s of it, overlapped) and the head. 15000 live steps are about 85 - 110 min against 30 (stage 1) + 5 (cache) + 20 (stage 2).

## What was seen before
- E447: stage 1 reaches `nll_s` 0.14 - 0.15 (step 1000), 0.12 - 0.20 (2000), 0.10 - 0.13 (3000), 0.08 - 0.12 (12000) on the cache; stage 2 starts at `nll_s` 0.107.
- jlive_train requires `--head-run`: a head of stage 1 (it also takes `ident`, `b_run`, `head_seed` and the head's sha from that run); no run has trained the head
  from random on live tokens in this checkout.
- D167: the champion delivers with the snap and the close-token step and trains without them; this card does not change that.
- The head has an internal switch at 1000 training forwards (`jtoken.py`): its key weights change from the input existence to its own p_none. The probe must
  show the loss across it.

## Prediction and what would refute it
Topo F1 against `champ`: `live15k` -0.010 (-0.030 .. +0.005). Wall time per run 85 - 110 min. Refuted: within 0.005 of `champ` on both seeds (then one run suffices
and E457 is worth its code), or a kill of both seeds (then a random head on moving tokens does not train at this schedule and the cache stays as a curriculum).
A CUT cannot be attributed to one cause: the arm differs from the champion in the random head, in a node head trained 15000 instead of 3000 steps, in the
ramp and in live tokens; the probe's loss curves and the trainer's own kills (GT-node coverage, active cells, B rise) are read with it.

## Validity checks (before any verdict is used)
- The code default off: with `head_init` unset the stage 2 of the base config reproduces its recorded losses at the seeded steps (the test of W3) and E454's `base`.
- The head's weights at step 0 are random (not the stage-1 head and not e373_cb's init): the head seed is the run's seed (0 / 1, `jtoken_train`'s own rule; the champion chain
  uses seed + 2, so `--head-seed 2` would reproduce e373_cb's init and the arm does not set it); `train.log`'s header gives the start state's `state_sha256` and head step 0, and the
  test pins the rebuilt e373 init (the log's hash is over the tensors, not the model.pt file hash).
- `curve_w` in `log.jsonl` (rows start at step 100) is 0.02 at step 100, 0.5 at 2500, 1.0 at 5000 and 10000; the optimiser's groups hold the head's 1e-3 and the node head's 1e-4.
- No ROLLBACK in `train.log` and `rollbacks_at` empty in `status.json` (the trainer rolls back, lr x 0.7, when a 100-step mean loss rises above `guard_ratio` x the best
  from step 600, the first checkpoint being at 500; the arm raises the ratio to 1.5; a longer ramp would not help, the best is a global minimum); if it fires anyway, the arm is re-run with a higher ratio, said in the verdict.
- The pyramid is unchanged (bit for bit against e292_a).

## How the verdict is read
The standard rule against `champ` with the problem's guards, the own-lane reading (D202, both seeds, once its tool exists). Reported: the loss curves (`head`, `b_loss`, `curve`, `nll_s`, not `total`, which includes the ramped term) against E447's
stage 1 and stage 2 at the same steps, wall minutes, peak GPU memory, and the gates of B''s node head after the run.

## Design delta
At an adoption only: R6 (three-stage training) becomes "stage 0, then one live run"; the token cache and stage 1 stay as tools. R1 gains nothing new (the loss
already reaches the head and B''s node head).

## Plan
- Code (PLAN_one_step.md W1 - W3), in a worktree, default off, with tests: `head_init random` in `jlive_train` and `lane_train` stage 2 (no `--head-run`: the
  ident, B' run, head seed and sha come from the config, the stage-1 path injected by `lane_train.stage_args` is skipped), `none_weight`, `ident`, `curve_ramp` and `guard_ratio` as
  stage-2 options (also in `RECIPE` / `RECIPE_DEFAULTS` so that resume and the mutation tests see them), `node_lr_mult` through the trainer's per-group multiplier. Done and merged
  into main as bce5937e and 482fa530 (2026-12-02; rebased onto the road-token code of D200 and D206, the conflicts resolved as the union of both sides; a critic accepted the code and,
  again, the merge; `research tests lane_center --all` ok on the final state; `--head-init random` with `--ctx` is refused, the pair is not tested).
  Tests: option plumbing, optimiser groups, ramp values, default-off equality, step-0 weights and the head's `step` buffer.
- Before the start: `research check`, `research tests lane_center --all`, a seed-0 probe to step 3000 with the kill levels.
- Budget: 1 arm x 2 seeds x (85 - 110 min + 6) = about 3.5 - 4 GPU hours.

## Conclusion
Judged 2026-12-02 17:5x (`research judge lane_center E456 --write`, records commit ecbcd939): **INVALID** - "the arms are not scored alike: evaluator differs" (the control `champ` is E450's stored run, scored by the evaluator `bf49712e5977`; E456's runs were scored after
D206 by `518b1fbe4116`; `autoresearch/REFERENCE.md`: run the control again instead of reusing it). The valid verdict is **E466** (the champion predicted and scored again by the current evaluator, E456's stored runs as the arm; records commit ac19310c): **`live15k` TIE, gain +0.0081
(interval [+0.0042, +0.0117])**, seed 0 +0.0111, seed 1 +0.0051, no guard broken, the control bit-equal to E450's (0.7022 / 0.7072). The numbers below are E456's own.

- Scores (`graph.topo_F1`, VAL 873 frames in 22 scenes): seed 0 0.7133, seed 1 0.7124 (control 0.7022 / 0.7072); the prediction (-0.010 (-0.030 .. +0.005)) is refuted upward: the one run is not worse than the champion, within +0.011 on both seeds. By the card's own words ("within 0.005 of `champ` on both seeds ...
  then one run suffices") the first part is met on seed 1 (+0.005) and just missed on seed 0 (+0.011, above the champion): no cut, no kill.
- Training: 15000 steps, `head_init random` with the seed of the run (head state sha 86acd8bd47e1 / 0aa41342fd09, head step 0), B' `e292_a` (sha 51728b33ec30 / 4293489b3b78), `train_pyr 0` (the trainer's frozen check holds the pyramid; a bit comparison against `e292_a` was not made), `curve_w` 0.02 at step 100, 1.0 from 5000.
  No ROLLBACK in either `train.log`, no kill rule of the card or of the trainer fired. Loss, mean of the logged rows per 1000 steps (seed 0 / seed 1): `curve` 0.463 / 0.485 (steps 1 - 1000), 0.381 / 0.427 (2000 - 3000), 0.343 / 0.320 (7000 - 8000), 0.333 / 0.338 (14000 - 15000);
  `nll_s` 0.365 / 0.380, 0.130 / 0.133, 0.105 / 0.092, 0.099 / 0.107; `total` at the end 1.551 / 1.580 (the ramp lifts it, as the card said). Both curves are flat from about step 5000; the best 1000-step mean of `curve` lies at 11000 - 12000 (0.309 / 0.333).
- Seed 1 was interrupted at step 3760 (`OSError: Cannot allocate memory` in a loader worker: host RAM, with E453 stage 0 and a pyramid-lab job on the 23 GB box) and resumed with `research resume lane_center E456 --failed` from its checkpoint at step 3500 (15:16, waited about 90 min for 6000 MiB of GPU memory);
  a resume draws a new batch order (`train.log`: "the pair with the twin arm is broken from here"), so seed 1 is not an uninterrupted twin of seed 0, and `log.jsonl` holds the rows of steps 3600 and 3700 twice (two processes). The resumed run reproduces the loss level of seed 0 at the same steps.
- Time: seed 0 took 137.6 min from the first to the last log row on a loaded box: 0.91 s a step in steps 100 - 3500, 0.73 in 3500 - 5000, **0.41 in 5000 - 15000** (min 0.33, max 0.68); seed 1: 0.47 s a step in steps 100 - 3500 and 0.48 after the resume (E456 and E453 / pyramid jobs beside it). The card's 85 - 110 min is the quiet-box number (0.33 - 0.39 s a step alone).
  Peak GPU memory 4.13 GB allocated, 4.64 GB reserved. The gates of B''s node head after the run were not read (this trainer logs none; E457's options log them).
- Own-lane reading: see E466 (the same runs: on a par with the champion on recall and precision, seed 1 weaker on forks and branches).

What was learned: a random token head trained on live tokens together with B''s node head, with the curve loss ramped in over 5000 steps and no stage 1 and no token cache, reaches the champion's topo F1 on VAL (E466: +0.008, a TIE inside the band). It is not cheaper in wall time: 15000 live steps take about 100 min at the quiet rate (140 min under load) against about 55 min for the staged chain's cache + stage 1 + stage 2 (D204's own note: one run is not faster); E465 asks how far the steps can be cut.
It rests on the stored B' with the pyramid frozen: it is a screening of the one-run head, not the from-scratch network (E457's). Nothing is adopted; the champion does not change. What follows: E465 (the same recipe at 8000 and 4000 steps, control = these runs) asks how cheap it can get; E463 (the road tokens as context) trains on this recipe; E457 asks the owner's question.
