# One differentiable training run, and cheaper training (D204)

Status: 2026-12-02, after one card review (`ar-critic`: REVISE for all four, taken in). Nothing is coded or trained. Cards E454 and E455 pass `research check` once this
plan is committed (the check wants committed code and docs); E456 and E457 are drafts that name the code they need (`research check` lists the missing options). Written in the
lane experiments chat III after the owner's wish: "E2E differenzierbar und trainierbar in einem Schritt von vorne bis hinten" and the order to prepare several
experiments for a training run and for a one-step training and to look at how far such a training can be made cheaper.

D205 (2026-12-02, main f303e40c): the owner lets the lane chats start their prepared training cards by themselves, in order: E454 and E455 first (this chat),
then E453, then the road-token and sigma cards; D195 is read as "training on the stored GT is allowed as a comparison with the champion, the same arms are
repeated later on the clean GT". The first question of section 7 is answered by it; E456's code (W1 - W3) is in main (bce5937e, 482fa530; 2026-12-02), so E456 can start the moment E454 has an answer; E457 stays on hold.
E454 answered (2026-12-02, records commit 7dc6393e): `pyr01` TIE, +0.0010 topo F1 [+0.0000, +0.0020] over the retrained control, no guard broken, link-curve distance unchanged
(0.230 / 0.227 m against 0.231 / 0.227 m), +17 % GPU memory and about +36 % step time: the pyramid in the loss is safe and brings nothing; E456 may add a pyramid arm, the data give no reason to.
E455 answered (2026-12-02, records commit 81c0188c): the stored-chain repeat `s1full` reproduces the champion within 0.0002; stage 1 at 6000 steps TIE -0.0061 [-0.0118, +0.0002] (saves 22 - 25 min a run, lower end below -0.010: not shown free), at 4000 steps CUT -0.0168 with `lanes_found` broken. Both are screening of a shortcut on stored parts (owner, 2026-12-02: shortcuts give an impression, the end product is one network from scratch in one run); the answer to the cost of stage 1 is E456, which removes it.
E456 answered (2026-12-02, E456's own judge INVALID by the evaluator hash, records commit ecbcd939; the valid verdict is E466, records commit ac19310c, the champion scored again): the one run of 15000 steps (random head, live tokens, no cache, no stage 1; B' stored, pyramid frozen) reaches 0.7133 / 0.7124 against the champion's 0.7022 / 0.7072: TIE +0.0081 [+0.0042, +0.0117], no guard broken, own lane on a par (seed 1 weaker on forks); wall time about 100 min at the quiet rate, not cheaper than the staged chain's 55 min. A screening on the stored B', not the from-scratch network; E465 answered the question of fewer steps (2026-12-03, records commit 4a2648c1): 8000 steps TIE -0.0082 [-0.0115, -0.0048] (not shown free, no guard broken), 4000 steps CUT -0.0210 with lanes found broken; 8000 steps take about 50 min of stage 2.
E457 answered (2026-12-03, records commit 49e43043): ONE run from the 14-min E271 grid head (pyramid, node head and token head together, 20000 steps; no stage-0 phases, no cache, no stage 1) beats the champion on VAL: `ramp` 0.7308 / 0.7308 (KEEP +0.0261 [+0.0171, +0.0351]), `flat` (no token ramp, no pyramid shield) 0.7417 / 0.7411 (KEEP +0.0366 [+0.0280, +0.0448]) against 0.7022 / 0.7072; no guard broken; the two devices are not needed. Not cheaper: about 3.5 h with the grid head against 148 - 165 min, 9.7 GB reserved (`flat`). Champion review of `flat`: doubt, nothing adopted; the owner's question is Q-2026-12-03b. Open towards the goal: the start itself (the E271 head) is still a separate training.

## 1. The ground truth, and what the cards use
- The GT tool makes the lane GT, the parted GT (splits where two branches are 0.5 m apart, D188) and the refined table (D198); both are an algorithm with
  its data on the branch `lane/split-spline` (PLAN_clean_gt.md, PLAN_split_spline.md) and are not in the main checkout yet.
- E451 scored the champion on both score GTs, E452 trained the labels on the parted GT with the stored B': CUT (topo F1 -0.022). It found that the frozen
  B' (stage 0 on the stored GT) is part of the loss, so E453 (branch `lane/stage0-parted`) retrains stage 0 and everything after it on the parted GT. Its
  start (10 - 12 h of GPU) is the owner's call (D203 of that branch).
- So the GT is made clean and shown; the champion's networks are still trained on the stored one. The cards here use the stored GT: they change one thing
  against the champion. After E453 the same arms are repeated on the parted GT with its two settings (`gt_splits`, `gt_table`), no new card needed.
- **D195** ("before any further training step of D190 the ground truth is made clean ... then every step is checked") is restated as the condition of every
  training step in D204. The owner wrote on 2026-12-02 that the GT should be clean; whether that means D195 is met for training on the stored GT, or only for
  the refined GT, is asked in section 7 and recorded before any start.

## 2. What exists today (facts from the code and the cards)
- The loss reaches: token head, B''s node head (stage 2) and, with `train_pyr 1`, the pyramid's tensors except the auxiliary `lines05` (`net/tests/test_e2e_reach.py`;
  R1). The champion runs `train_pyr 0`. **The pyramid in the loss was measured once:** E393 (2026-11-25, tag v1; `training/architecture.md`): the token loss alone
  +0.0012 / -0.0004 topo F1 against the same recipe frozen, arm p (`--train-pyr 1 --pyr-lr-mult 0.1`) +0.0016 on seed 0, seed 1 void; the pyramid's output moved
  2.7 - 2.9 %; the gradient into the pyramid came mostly from B''s own node loss; "stays frozen". E454 repeats it on today's recipe (curve loss, no position loss).
- No gradient: the GaussianCaR features (a cached input; training back to the cameras is not planned), B''s link / map-encoder / assignment heads (stage 0 only).
- Hard steps, all named (R1): top-K 512 and `valid`, the close-token cut at 0.05, the allowed-pair gate with the 8 m split, the read-out settings. The
  two soft layers, the map snap and the close-token step at delivery are differentiable but **outside the loss** (D167; E425: trained through the layers CUT,
  -0.019). D204's "differentiable" therefore means: soft until the output, the loss on the head's output before delivery, hard steps named.
- The chain: stage 0 (E271 grid head, E273 phases 2 - 7, E292 phases 3 4 5 6 9), token cache, stage 1 (head on the cache), stage 2 (head + node head live).

## 3. The experiments
| card | question | new code | cost (GPU h, both seeds) | when |
|---|---|---|---|---|
| E454 | E393's arm again on today's recipe: the pyramid also trained by stage 2's losses (`train_pyr 1`, multiplier 0.1) against the same stage 2 frozen; non-inferiority and the link-curve distance | none | 2.5 - 3 | first |
| E455 | stage 1 at 6000 / 4000 instead of 12000 steps, against the base config's own 12000 (the time saving) | none | about 4.5 | beside E454 |
| E456 | ONE run from a random head on live tokens, no cache tensors, no stage 1 (pyramid frozen) | W1 - W3 | 3.5 - 4 | after E454 |
| E457 | ONE run from the E271 grid head: pyramid, node head, token head together, with a token-loss ramp and a pyramid shield. **Code done on `lane/e457-onestep` (2026-12-02), card rewritten; queued behind E465 and E459 (the owner's words of 2026-12-02)** | W4 - W6 as options of the stage-2 trainer (see below), no `problem.json` step | about 19 (a probe at batch 8 before the start: 0.80 - 0.90 s/step) | run 2026-12-03 (above) |

Order: E454 and E455 can start the day the GPU is free (no code); the owner's word for the GPU time comes first, and the stage-0 chat's E453 takes the GPU
when started. E456 needs E454's answer (a TIE lets a later pyramid arm in) and a seed-0 probe. E457 needs E456's probe; W4 - W6 are not coded before it. A
road-token network (D200, PLAN_road_tokens.md, another chat) changes the network the one-run trainers train: W1 - W3 are small and general, W4 - W6 should be
written against whatever network that card leaves; its arms are stage-2 runs on a frozen pyramid and are not in conflict.

## 4. The one-run design (E456 first, E457 after)
- **One schedule, one optimiser, no cache tensors.** Live tokens in every step (B' float32, the head bf16, labels live), one cosine schedule with warm-up, per-group
  clip as today. (The live loader still reads the stored cache's `frames.json` and checks its signature against B'.)
- **E456 (head from random).** Absolute lrs: the head 1e-3 (stage 1's), B''s node head 1e-4 (stage 2's); the head's loss weights as stage 1 (none weight 0.25);
  the curve loss ramped linearly to its weight over the first third; the pyramid frozen. The head sees moving tokens from the start; the ramp keeps the curves
  (which move the nodes) out until the head can wire. A pyramid arm waits for E454 and needs a shield (a random head's gradient into the pyramid from step 0).
  The trainer's loss-spike guard (rollback at 1.2 x the best 100-step mean from step 400) can trip while the ramp lifts the loss: the card checks `rollbacks_at`.
  The head has an internal switch at 1000 forwards (its key weights): the probe reads the curve across it.
- **E457 (grid head).** All losses of stage 0's last parts (node existence, type, flags, direction, lateral position; pixel maps) and the head's losses
  together. Two named devices put stage 0's order back: the head's losses ramp in (`token_ramp`) and the head's losses do not reach the pyramid for the first
  steps while B''s own losses do (`pyr_shield`: the head's branch reads a second node-stage pass on the detached pyramid output). `flat` (both 0) is the
  ablation. The pixel stage keeps its supervision all the way, so the maps stay maps. B''s link, section, map-encoder and assignment heads are dropped.
- **Kill rules.** E456 from the E447 curves: nll_s above 0.5 after 1500 and above 0.35 after 3000 (single logged rows; 2 - 3.5 times the observed), curve above 0.8
  after 8000; E457 from a seed-0 probe to step 5000 against stage 0's gate values.
- **Outside the loss, as in the champion:** the map snap, the close-token step, the soft layers and every hard step. Not in the design: training back to the
  cameras; the layers in the loss (E425: needs learned settings or a loss before them, a later card).

## 5. Work packages (code in a worktree, default off, with tests; D174)
| W | what | files | tests |
|---|---|---|---|
| W1 | `stage2.head_init` ("stage1" default, "random") and the options the head run supplies today: `none_weight`, the ident, B' run and head seed from the config; `parse_args` and `lane_train.stage_args` without `--head-run` / `<run>/stage1` for a random head; the new keys in `RECIPE` / `RECIPE_DEFAULTS` (resume, mutation tests) | `training/train/jlive_train.py`, `lane_train.py`, `training/configs/base.json` | option plumbing; random head differs from stage 1's and from e373_cb's init; the head's `step` buffer is 0; default off equals the recorded stage 2 |
| W2 | `stage2.node_lr_mult` (the trainer already has a per-group multiplier) and `stage2.curve_ramp` (linear ramp of the curve weight) | `jlive_train.py` | groups hold the arm's lrs; ramp values at the steps; the per-group clip unchanged |
| W3 | the default-off equality as a test against recorded numbers (the champion's stage-2 losses at seeded steps) | `net/tests/test_lane_train.py` or the jlive test | as named |
| W4 | **Done as an option, not a new trainer (2026-12-02):** `jlive_train` `--b-init e271 --e271-from` (B' built as stage 0 builds it, the pyramid from the E271 head, a node head at the seeded init, the token head random) + `--pixel-weight` (stage 0's pixel loss; the live loader gets `pixels`); the start B' is written to `<run>/start/model.pt` so that the evaluation's `check_b` runs unchanged | `jlive_train.py`, `lane_gt_data.py`, `lane_live_data.py`, `lane_train.py`, `base.json` (commits 50f80162, 903ef23b on `lane/e457-onestep`) | loss equals the sum of the parts' losses at ramp 1, shield off, one seeded batch |
| W5 | **Done:** `--token-ramp` (all the head's terms 0 -> 1) and `--pyr-shield` (the head's branch reads a second node-stage pass on the detached pyramid output), gate rows every 1000 steps, the kill rules of the mode (no valid token in 1000 steps, B''s node loss blow-up, LabelOverflow bounds), an overflow step still trains B' on its own terms | `jlive_train.py` | shield: the head loss's gradient into the pyramid is exactly 0 up to N and above 0 after |
| W6 | **Not needed:** no step `onestep` and no `problem.json` edit: the steps are `stage2`, `predict`, `evaluate` as in E456 | `base.json` (five null keys under `stage2`, `e271_from` in `_weights_from`) | `research check` accepts the card; `research tests lane_center --all` |
Effort (a guess): W1 - W3 half to one day of a coder; W4 - W6 two to four days, the uncertain part being the combined loader. E457's code builds on the
stage-0 branch (its parted-GT settings), so it waits for that branch's merge or is written on top of it. The own-lane reading of D202 is a task of its own (a
module next to the evaluation, with a test; the scratch script is `temp/steps_explain_2026-12-01/ego_diag.py`); the cards use the scratch script until then.

## 6. Time: where it goes, and what can be saved
Measured (E447, seed 0 / 1, minutes): stage 0 77 / 70, token cache 5 / 5, stage 1 39 / 40, stage 2 20 / 39 (the second beside a foreign GPU job), predict 3 / 6,
evaluate 3 / 5; the chain 148 / 165. Stage 0 by phase (seed 0): E271 p1 14, E273 p2 8, p3 11, p4 10, p5 4, p6 3, p7 8.6, E292 p3 4, p4 4, p5 2, p6 1.5, p9 3.
Rates: stage 1 **alone 0.15 s a step** (0.20 beside another stage 1), 2.1 GB, 12000 steps; stage 2 **alone 0.33 s a step** (0.39 at the end, **0.65 beside a stage 1**), 4.1 GB
allocated, 4.6 reserved, 3000 steps; the labels 0.046 s of a stage-2 step, overlapped.
| lever | what it saves | evidence | status |
|---|---|---|---|
| Change the last stage only | an arm costs 25 - 40 min instead of 148 - 165 | measured (above) | the design of E454, E456 |
| Stage 1 at half / a third (E455) | 10 - 20 min a chain | loss curve of E447; the card tests it | card E455 |
| Two jobs side by side | a pair of stage 1: each +30 %, so about 1.5 times the throughput; a stage 2 beside a stage 1: no gain (0.65 against 0.33 s) | E447 logs | the scheduler pairs by `gpu_mb` (stage 1 2600, stage 2 6000); a stage-2 pair would fit the 12 GB card at about 4900 MiB each but is not measured; stage 0's 8100 MiB reservation against 2.95 GB allocated (reserved peak not logged) keeps two stage 0 apart, and the machine is shared (load 7 - 20) |
| B' in bf16 or TF32 during stage 2 | maybe 15 - 25 % of a step | inference bf16 perception was -27 % (E437 night); the stage-1 head was trained on float32 tokens | a measurement and a quality arm, not done |
| Early kills | the rest of a failing run | kill rules above; a probe to step 3000 is 15 - 25 min | in the cards |
| The token cache as an accelerator inside a one-run schedule | cached steps cost 0.15 s, live 0.33 s | stage 1 / 2 logs | it is the staged chain in one command; no card |
| Stage 0's E271 phase 1 reused with `e271_from` | 14 min a run | E453 card | exists on the stage-0 branch |
**What does not save time: the one-run trainings themselves.** A live step costs twice a cached one and a one-run needs 15000 - 20000 of them: 85 - 110 min
(E456) and 2.5 - 3 h (E457, a guess) against 55 min for cache + stage 1 + stage 2 and 148 - 165 for the whole chain on a shared machine. Their value is one schedule,
one loss and no stage logistics (the way to add modules without a new stage 0), not speed. The time is saved by the first four rows.

## 7. Open for the owner
- **D195:** is it met for training on the stored GT, or only on the refined parted GT (then E454 - E456 wait for E453)? Recorded as a decided row before any start.
- Start E454 and E455 when the GPU is free (no code, about 7 GPU hours together); E453 of the stage-0 chat takes the GPU first when started.
- Whether E456's code (W1 - W3, under one day) is built now or after E454; E457's code (W4 - W6) is on hold until E456's probe.
- `problem.json` gets no step `onestep` (W6): the one run is options of the stage-2 trainer.
- The own-lane reading of D202 as a module with a test (a worktree), before the cards report it automatically.
