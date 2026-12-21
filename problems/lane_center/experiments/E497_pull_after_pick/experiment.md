# E497 does moving only the picked tokens onto the lane centre (the head reads moved tokens, the merge and the pick do not) help base v2 where E495's pull on every cell did not?

The card is the json block below: `research check <problem> E497` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**GATED TWICE: (1) the forward-only mechanism test M0 (section 'Plan', step 1; its criteria are written in the card's note before any number of it exists) decides whether the code is written; (2) the two trainings (about 7.2 GPU h) need the owner's go after M0: D235 covered E495's two runs and D238 lists E495, E492, E493, E496 and E494, not this card.
A failed M0 closes the card without a training and without a verdict, as E458 was closed, and E495's branch (`lane/pull-train`, unmerged) is tagged `archive/lane/e495` and dropped (D176).
Revised 2026-12-21, twice, after the critic's cards reviews (both REVISE). First: the code site was wrong (the live path is `LaneNet.tokens`, not `LinkHead`), and the first gate (a junction-F1 gain at delivery on stored weights) asked for the
opposite of what E428 and E444 measured (moving tokens before an unretrained head lowered junction F1 by 0.09), so it would have closed the card by default. Second: M0's `merge` variant needs E495's code, which exists on `lane/pull-train` only, so M0 runs from that checkout;
the unmoved quantities that the card claims to read (`lateral_eval`'s 'node head' row, the close-token step) read the moved tokens unless the moved ones are kept apart; the node gates are NOT moved tokens; the evidence for 'coverage does not follow the token count' holds against control seed 0 only; and the cost, the refusals, R6 and the adoption odds were missing.**

```json card
{
 "id": "E497",
 "title": "does moving only the picked tokens onto the lane centre (the head reads moved tokens, the merge and the pick do not) help base v2 where E495's pull on every cell did not?",
 "question": "on VAL (stored score GT, the soft layers delivered): is base v2 (E479 `a`) at least as good when the tokens that the token head, the labels and the curve loss read are the moved ones (`pick_pull` map: the delivery's own move `snap_pos` / `snap_dirv` that `LaneNet.tokens` computes from the picked tokens every step, sigma 1 m, half 1, mass0 0.1, heading 1, becomes the tokens' position and direction as the last step of `tokens`, the unmoved ones are kept as `pos_raw` / `dirv_raw`), while the node head, the Matrix-NMS merge, the top-K pick, the close-token step (dir14) and the context look-ups (`ctxa`, `logb_pix`) still read the unmoved ones?",
 "hypothesis": "a tie most likely, a small gain possible. E495 (closed after seed 0, no verdict, the card in main) moved every cell's node before the merge (`train_pull`) and lost coverage of the GT nodes by tokens (gt_cov 0.976 against 0.992 / 0.989 at step 20000), valid tokens (312 against 320 / 321) and with them lanes found (-0.049), junction F1 (-0.046, mostly precision) and topo F1 (-0.019), while the same move at delivery alone had given junction F1 +0.037 / +0.040 (that gain was precision: 0.520 -> 0.624 and 0.519 -> 0.637, recall 0.581 -> 0.553 and 0.594 -> 0.557, dup_frac and vertices per 100 m down: it looks like suppression of junction predictions). THREE rivals explain E495's loss, and E497 can separate only some of them: (1) the merge: Matrix-NMS (1.75 m, no direction) compares moved nodes, two lanes closer than its radius lose a node; E495's own timing saw 287 against 323 valid tokens (-11.1 %) on the control's stored weights and 2.5 % / 3.7 % fewer after training (312 against 320 / 324, last window means); (2) the label geometry and along-line clustering: gt_cov is measured on the MOVED tokens (a GT node within 1.5 m, cos >= 0.5, greedy: `lane_tokcache.label_frame`, read in `jlive_train.py` as n_gt_assigned / n_gt), and the pulled tokens sit closer (nn_min of the last window 0.68 against 0.73 / 0.76); (3) position starvation: the node head's position gets only the share (1 - c) of the head's gradient through the move (0.04 - 0.2 near the line), yet Matrix-NMS reads those positions. WHAT THE LOGS SAY about (1) against (2), window means of 2500 steps, E495.pull_s0 against the two stored controls: the gt_cov gap is -0.020, -0.020, -0.018, -0.018, -0.016, -0.018, -0.017, -0.016 against seed 0 and -0.026, -0.020, -0.017, -0.016, -0.013, -0.013, -0.013, -0.013 against seed 1 (the mean of both: -0.023 -> -0.015); the valid-token gap is -15, -23, -18, -15, -16, -11, -9, -8 against seed 0 (it shrinks) and -10, -17, -14, -15, -15, -14, -13, -12 against seed 1 (it stays between -12 and -17 after the first window): so the coverage gap never closes while the token gap closes against one control and not the other; two controls cannot decide which rival it is, and the card does not claim one. E497 keeps the merge and the pick on unmoved nodes, so n_valid and nact_mean stay at the control's level almost by construction (a weak sign), and logs gt_cov and nn_min on the UNMOVED tokens as well (every 10th step). PRIOR, against the idea: E428 (card, TRAIN probe) and E444 record that moving the tokens before the stored, unretrained head lowered junction F1 by 0.09, and a `token_snap` switch for it was added (e5e2da870) and removed as a rejected arm (219b95b4e, D176); no trained arm of this kind exists in the tree or in the tag v1: the trained arm and the move after the pick are new (PLAN_bottom_up.md row 5, 'pull again', is the nearest). The head must learn to read tokens on the line; whether it does is what the two trainings answer, and delivery on stored weights cannot. Against it also: the token's 3 x 3 pixel window follows `floor` of its detached position (a hard step in the forward, as in E495), and the move changes R6's row (the output snap was trained without it; the earlier attacks that moved delivery steps into the forward: E425 CUT, E481 broke the junction guard by 0.0103). Refuted = pooled topo F1 more than 0.010 below `base`, with its interval below 0 (the judge's CUT), or a guard broken (E495 broke four of five). Guesses before the numbers: P(KEEP) 0.15, P(TIE) 0.50, P(CUT or a guard broken) 0.35; junction F1 0.000 (-0.030 .. +0.030)",
 "prediction": 0.0,
 "kind": "compare",
 "control": "base",
 "seeds": [
  0,
  1
 ],
 "steps": [
  "stage2",
  "predict",
  "evaluate"
 ],
 "arms": {
  "base": {
   "from": "E479.a",
   "note": "the control: base v2 as stored (the champion's recipe plus node_d 128, head_d 128, head_ffn 256, ctx_append 4,8), eager; VAL topo F1 0.8017 / 0.8017, junction F1 0.549 / 0.554"
  },
  "pickpull": {
   "set": {
    "stage1": {
     "fork_loss": "all"
    },
    "stage2": {
     "fork_loss": "all",
     "node_d": 128,
     "head_d": 128,
     "head_ffn": 256,
     "ctx_append": "4,8",
     "deliver_layers": "skipgap",
     "pick_pull": "map"
    },
    "gpu_mb": {
     "stage2": 10600,
     "predict": 2000
    }
   },
   "note": "base v2's settings plus `pick_pull` map (new, default off; refused when `output_snap` is null, with the fusion `chain`, with `refine_positions`, with the road and tracer heads and with the CUDA-graph replay of the predict path unless that one is tested equal): the tokens the head, the labels and the curve loss read are the delivery's own moved tokens (the settings of `output_snap` without its chord blend); the delivery moves nothing a second time and only blends the directions with the chords (as E495's `train_pull` did); eager like the control"
  }
 },
 "rule": {
  "max_seed_spread": 0.01
 },
 "kill": [
  {
   "metric": "nll_s",
   "after_step": 10000,
   "above": 0.5
  },
  {
   "metric": "curve",
   "after_step": 12000,
   "above": 0.8
  },
  {
   "metric": "gate_node_prec_2m",
   "after_step": 8000,
   "below": 0.5
  },
  {
   "metric": "gate_node_rec_2m",
   "after_step": 8000,
   "below": 0.3
  },
  {
   "metric": "gt_cov",
   "after_step": 8000,
   "below": 0.87
  },
  {
   "metric": "n_valid",
   "after_step": 12000,
   "below": 150
  }
 ],
 "note": "Why: E495 (closed after seed 0 by its own seed-1 rule, no verdict; the card in main) and the owner's wish, 2026-12-20, that the pull to the lane centre be part of the training ('a really important change', 'maybe the base for all other chats'); the master chat's ruling of 2026-12-21 that this follow-up is carded behind a gate. THE OWNER'S GO: D235 covered E495's two runs and D238 lists E495, E492, E493, E496 and E494; this card's two trainings (about 3.6 GPU h each) are in neither, so after M0 the chat sends M0's numbers to the master chat and the owner, and queues the runs behind E494 only on a go. READING, written before the numbers: `pickpull` becomes the base only when the judge says KEEP, with no guard broken and no flag of the own lane (`tools/own_lane`, E479.a against `pickpull`; D202, D230). A TIE (D228's rule would take a tie over when no guard is broken; this card does not let the chat decide a change of what every later experiment trains: a TIE goes to the owner with the numbers, and with the stated odds above P(TIE) is the most likely verdict), an INCONCLUSIVE or an own-lane flag goes to the owner with the numbers. A CUT or a broken guard: the stored base stays and the conclusion names what broke. Seed 0 runs first (`start --seeds 0`); if its topo F1 is more than 0.010 below the control's seed 0 (0.8017), seed 1 is not started. THE KILL LIST is E495's: it never fired there and could not have stopped E495's path (gt_cov 0.970 - 0.977 after step 12000 against the 0.87 line; no threshold on a single logged value separates it from the control's seed 1, whose gt_cov dips to 0.974). THE MANUAL CHECK, written here before the numbers: at step 12500 the window mean over steps 10001 - 12500 of `gt_cov_raw` (the coverage of the UNMOVED tokens, logged every 10th step; for `base` the key `gt_cov` is the same quantity) is read against 0.980 (the controls' same window: 0.9865 / 0.9839, standard deviation of a window mean about 0.0009; E495.pull_s0's `gt_cov`, where its tokens are the pulled ones: 0.9709); below it the chat reports to the master chat, who decides whether the run is stopped (this saves about 1.3 h of 3.6 h); a stop by this check closes the arm with no verdict and the owner is told. THE GATE M0, before any code (the criteria are fixed here, 2026-12-21, before M0 was coded or run). WHERE: forward only, no training, on the checkout of `lane/pull-train` (`.claude/worktrees/pull-train/autoresearch`, `research py lane_center <script>`; `merge` is E495's code, which `lane/pull-pick` does not hold), the script `probe/mech_forward.py` of this card's folder, built from `probe/e495_deliv.py` (a byte copy of E495's scratch `deliv.py`; `probe/e495_cpu_step.py` is the byte copy of `cpu_step.py`, which E493 carried on as `step_parity.py`). WEIGHTS AND FRAMES: the stored E479.a_s0 and E479.a_s1 (the criteria), E495.pull_s0 as a diagnostic (its own `train_pull` args); VAL, 873 frames, batches of 8 as the trainer, the tables `gt_splits joint` and `gt_intersections map` as E479's config.json. VARIANTS: `none` (the stored base v2, the move at delivery only), `merge` (E495's move: every cell's node before the merge, set as `deliv.py` does), `pick` (a wrapper of `LaneNet.tokens` that keeps the call's `pos` / `dirv` as `pos_raw` / `dirv_raw` and makes `snap_pos` / `snap_dirv` the tokens' `pos` / `dirv`: `valid`, `cell`, `e_p`, n_valid are those of `none` by construction, asserted). SELF-CHECKS of the probe (no criteria, a failed one is a probe error to fix): `none` reproduces the stored delivery within 2 % of the nodes on 8 frames (`deliv.py`'s check); `merge` has at least 8 % fewer valid tokens than `none` (E495's own timing: 287 against 323, -11.1 %), else the variant is not built. MEASURED per variant, with the close-token step OFF (the training's definition) and again with it on (the delivery's): n_valid a frame; gt_cov by the trainer's own `labelled` (n_gt_assigned / n_gt) on the moved and on the unmoved tokens (for `merge` the unmoved positions are those before the move, recorded by a wrapper of `snap_grid`); nn_min as the trainer logs it (the minimum over a batch of 8 frames, the mean over the 109 full batches of VAL); the lateral distance of the unmoved nodes to the centre line; and the delivery scores (topo F1, junction F1 with precision and recall, F1@1.0, lanes found, dup_frac, vert100_dp) as a diagnostic. GO only if, on both control seeds: (i) `merge` lowers gt_cov (moved) by at least 0.010 against `none` (E495's training signature was 0.013 - 0.026), and (ii) `pick` lowers it by at most 0.005. If either fails, the claim of this card is unsupported and the card is closed. THE ODDS OF THE GATE: (i) will almost surely pass (the merge already costs 11 % of the valid tokens on stored weights, lanes found -0.015), and (ii) will probably pass because moving the picked tokens onto the line can only bring them nearer to GT nodes, so P(GO) is about 0.85; M0's work is to catch a probe or code error (a `merge` that is not active, a `pick` that changes the pick) and a `pick` that loses coverage on stored weights, not to select the idea. NO DELIVERY SCORE IS A CRITERION: E428's prior says a stored head scores lower with moved tokens (about -0.09 junction F1); they are reported. THE READING OF THE UNMOVED NUMBERS (stated before the numbers, not a stop): if `merge` also lowers the UNMOVED gt_cov by at least 0.005 against `none`, the merge loses GT nodes (rival 1 is visible); if the unmoved gt_cov stays within 0.005 and only the moved one falls by 0.010 or more, the label geometry (rival 2) explains it on these weights. Rival (3), the starvation of the node head's position, is not visible on stored weights at all: it needs a training, and the node gates (below) are its free read there. A stop of M0 does not refute the trained arm (the head cannot have learned to read moved tokens on stored weights); it says that E495's signature is not tied to the merge order on stored weights, which is this card's reason to exist. The owner may order the trainings after a failed M0. WHEN: M0 is a GPU job (about 2 GB at the delivery batch of 4; the guess is 30 - 40 minutes for three weights and three variants, measured on its first run) and does not run beside a stage-2 training under the 10.5 GB total rule (a stage-2 run reserves about 10.2 GB): at the start of E493's slot, before E493's D189 timing (D238 point 3, the master chat's answer of 2026-12-21), or earlier only as the one side job of all chats, with a guard that stops it at a GPU total over 10.5 GB or MemAvailable below 4 GB, and only after asking the master chat (30 - 40 minutes is over the light-job cap). BESIDE THE VERDICT, both arms: n_valid, gt_cov (moved) and the new gt_cov_raw (unmoved), nn_min and the new nn_min_raw, nact_mean, px_centre of the training log (control at step 20000: n_valid 320 / 321, gt_cov 0.992 / 0.989, nact_mean 329.5 / 327.1, px_centre 1.282 / 1.319); junction precision and recall, F1@0.5, heading error; `split_eval`; the node gates `gate_node_f1` and `pos_err_lat_med` (they run `model(b, upto='nodes')`, the node stage alone, which reads no moved token in either arm: they are comparable to the control and are the free read of rival 3); `lateral_eval`'s rows 'node head' (read from `pos_raw` in `pickpull`) and 'after snap'; quiet ms a frame of both, side by side. `curve`, `curve_lat`, the head's logged losses, `nn_min`, `gt_cov` and `pos_grad_max` read moved tokens in `pickpull` and unmoved ones in `base`: no comparison. TEST is not touched. VAL was read often: a gain is a result on frames read before."
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Design delta
- Module 6 (map snap, D167) moves for `pickpull`: not a new move but a new READER. `LaneNet.tokens` already computes the delivery's move of the picked tokens every step (`snap_pos`, `snap_dirv`
  from `QS.snap(tk["pos"], tk["dirv"], P["centre1"], out_snap keys)`, after the close-token step, `ctxa` and `logb_pix`; the delivery reads it after the head). With `pick_pull` the last step of
  `tokens` keeps the unmoved `pos` / `dirv` as `pos_raw` / `dirv_raw` and makes the moved ones the tokens' `pos` and `dirv`: the token head's inputs (`head_inputs`), the labels (`labelled`, `pair_gate`: the host side takes the DETACHED tokens of the same forward), the curve loss
  (`jlive_train.py` about line 895) and the delivered graph read the moved tokens. The node head, the Matrix-NMS merge, the top-K pick (`live_tokens`), `ctxa` and `logb_pix` read the unmoved ones, as in base v2: `valid`, `act` and `cell` are those of the unmoved forward, value for value (a test asserts it on the CPU; M0 asserts only what one `tokens()` call gives by construction).
  THE READERS THAT NEED THE UNMOVED TOKENS (found by the second review): `LaneNet.thinned` (the close-token step, dir14, applied at delivery after `tokens(nms=False)`; the champion trains without it, `deliver_nms`) reads `pos_raw` / `dirv_raw` when they exist, so its 'value for value' contract holds; `evaluation/lateral_eval.py`'s 'node head' row and 'curves node head' (the file is not an evaluator file and not in the protected list) read them too, so `snap_along` stays the shift of the delivery's move. Refused with `pick_pull`, with a test each: the fusion `chain`, `refine_positions`, `road_*` / `tracer_weight` (`JTR.loss(..., tk)` and `mark_tokens` read tokens), and the CUDA-graph replay of the predict path (`lane_replay`: `thinned(raw)`) unless a test shows its graphs equal to the eager ones. `nn_min` and `pos_grad_max` (logged in `jlive_train.py` from `tk["pos"]`) now read moved tokens: their meaning changes, the card says so beside the verdict.
  Delivery moves nothing a second time: `delivered` reads the tokens' own `pos` and only blends the directions with the chords. The stage-2 path does not go through `qlinks.LinkHead`: `LaneNet.tokens` calls `node_stage` and `live_tokens` (the pick); `LinkHead` is called by the gates and stage 0 only (the first version of this card put the move there, which would have built a no-op).
- R1: the same hard step as E495 (which 3 x 3 pixels a token reads: `floor` of its detached position), now on tokens.
- R6 (one training from random weights; the network 'delivers with the two steps of D167 ... all trained without them') changes its row: the output snap's move is trained with, its chord blend is not. The recorded attacks that moved a delivery step into the forward: E425 (CUT), E481 (the junction guard broken by 0.0103); this card's falsifier in R6's sense is a CUT or a broken guard.
- R14: no target point and no position loss are added. New gradient paths: the head's link, type and curve losses reach the pixel map (`centre1`) and the node head's position through the move
  (the position only by the share 1 - c, 0.04 - 0.2 near the line). The existing path of `ctxa` (the coarse maps read at the token's graph position, `PY.context_at`) is unchanged: it reads the unmoved position before the move.
- A token keeps its cell (`cell`, `act`) while its position can move up to about 1.5 m from the cell centre; nothing that gates on the cell is changed.
- THE COST: the move itself is in the control's step already (base v2 computes it for the delivery); the new LOG numbers are not free: `gt_cov_raw` needs a second `label_frame` loop, and `label_s` is 0.056 - 0.081 s of a 0.62 s step (+10 - 13 % if every step), so `gt_cov_raw` and `nn_min_raw` are computed on every 10th step only (about +1 %, timed apart in a new `label_raw_s`; the `label_s` key keeps its meaning).
- Grounds: E495 (its reading), E428:39 and E444:51 - 55 (the prior), E428 (the snap at the output), E438, E481 and E425 (delivery steps moved into the forward), `PLAN_bottom_up.md` rows 3 and 5.

## Plan
Branch `lane/pull-pick` (worktree `.claude/worktrees/pull-pick`), cut from main (5910fe7d), independent of E495's unmerged code except for M0, which runs from `lane/pull-train`'s checkout. The evaluator files are not touched (`test_evaluator_hash`).

1. **M0, the forward-only mechanism test (GPU, a probe in this card's folder, no repo code):** `probe/mech_forward.py`, built on `probe/e495_deliv.py`; the variants, the self-checks, the measured numbers and the GO criteria are in the card's note (the criteria are fixed there before the probe is written). It runs from `.claude/worktrees/pull-train/autoresearch` (`research py lane_center <path of the script in lane/pull-pick>`), because `merge` needs `QGraph.pull` / `qsnap.snap_grid`, which only that branch holds; the run says which commit it ran (the tip of `lane/pull-train`). It does not run beside a stage-2 training under the 10.5 GB rule (see the note: WHEN). A GO opens step 2, a stop step 4. Run first, before any code, so that a stop saves the coder's work.
2. **Code and tests (CPU; the coder, then `ar-critic` code mode), only after a GO and the owner's go for the trainings:** `net/model/lane_net.py` (`LaneNet(pick_pull=)`; `tokens`: the move as its last step with `pos_raw` / `dirv_raw`; `thinned` reads them; `delivered`: no second move; `pick_pull` of a checkpoint's args; the refusals of the Design delta), `evaluation/lateral_eval.py` as the 'node head' row reads, `training/train/jlive_train.py` (`--pick-pull`; the new logged numbers `gt_cov_raw`, `nn_min_raw` every 10th step, `label_raw_s`: new keys only), `training/configs/base.json` (`pick_pull: null`: the champion-recipe test counts a non-null key the champion lacks as a change). Tests: `test_lane_net` (`_t_pick_pull`: option off bit for bit the old forward; on: `pos` / `dirv` of the tokens are the old `snap_pos` / `snap_dirv`, `valid`, `act`, `cell` equal the unmoved forward's, the labels and the curve loss read the moved ones (a test per reader), `ctxa`, `logb_pix` and `thinned` read the unmoved; gradients reach the map and the node head's position; the refusals; the replay's graphs equal the eager ones where it is allowed). Mutants (each must fail a test): the move placed before `soft_nms`; `logb_pix` reading the moved position; `ctxa` reading the moved ones; `thinned` reading the moved tokens; a second move at delivery; the labels reading the unmoved tokens; the direction not moved; `lateral_eval`'s 'node head' row reading moved positions. (The first draft's mutant 'the move reads the moved position for the pick' is dropped: the pick reads `e` only, so it cannot fail.) Also `test_jlive_train`, `test_lane_train`.
3. **Before the start (after a GO and the owner's go):** (a) parity of the control (D227): `pick_pull` null, this branch against main's `5910fe7d`, a batch with E479.a_s0's weights in float32: loss, the logged numbers (the new keys are the only additions) and gradients bit for bit (E493's `probe/step_parity.py` on its branch, or `probe/e495_cpu_step.py` here, which has failed on a known difference first: here `pick_pull` map); (b) the fast `research tests lane_center`, the new and changed mutants, the anchor `research anchor lane_center E477.forkall_s0`, the drawing check; (c) D189's timing, 20 steps of `pick_pull` map against off on the free GPU, with the review for waste and the peak GPU memory against the `gpu_mb` 10600. Then the full `--all` before a merge.
4. **If M0 says stop:** the card is closed as E458 was (a bold line at the top, the Conclusion with M0's numbers, no verdict), E495's branch is tagged `archive/lane/e495` and dropped (D176), this branch has nothing to merge but the card (the card reaches main without the code, as E495's did).

Budget: M0 on the GPU (measured on its first run, the guess is 30 - 40 minutes for three weights and three variants); code and tests on the CPU; if M0 says go and the owner agrees: two runs of about 3.6 GPU hours, queued behind E494, the first seed alone first, with the manual check at
step 12500. A retrained control is not planned (the stored E479.a_s0 / s1 are the control, as in E495, whose step-1 parity was bit for bit).

## Trial of the M0 script (2026-12-21; the probe's test, NOT M0's result)
`probe/mech_forward.py` was written after the criteria above and ran end to end on the CPU on the FIRST 8 VAL frames (E479.a_s0 and E495.pull_s0, batches of 2, no scores, 24 s; log `_scratch/E497/m0_trial/`). Those 8 frames are the busiest of VAL (506 - 512 valid tokens without the
close-token step against about 370 as the mean of frames: active cells of 8 frames spread over VAL, 228 - 586), so they say nothing about the pre-registered numbers; they show what the script measures, on E479.a_s0:
coverage `gt_cov` none 0.956 (the delivery's own move applied to the same tokens: 0.919), `merge` 0.895 (unmoved positions of its tokens 0.918), `pick` 0.919; valid tokens 511 / 427 (-16 %) / 511; `nn_min` 0.775 / 0.616 / 0.242 m; the median lateral distance across the line 0.55 / 0.47 / 0.49 m.
WHAT THIS CHANGES, written before M0 runs: the sentence 'P(GO) about 0.85 ... because moving the picked tokens onto the line can only bring them nearer to GT nodes' in the note is WITHDRAWN: the move also shifts tokens along the line (the closest pair of tokens falls to 0.24 m) and the coverage measured on the moved tokens
fell by 0.037 on these frames, so criterion (ii) may well fail on VAL; the odds are now P(GO) about 0.3. THE CRITERIA ARE NOT CHANGED. If (ii) fails on VAL, the card is closed as the note says, and the number reads as rival 2 (the label geometry of moved tokens) explaining at least part of E495's coverage gap, since E497 labels on moved tokens too.
The script's other checks are in place: `none` against the stored delivery (8 frames, 2 %), `merge` with at least 8 % fewer valid tokens than `none`, `pick`'s valid / cell / existence equal to `none`'s from the same call.

## Conclusion
After M0 (and, if it says go and the owner agrees, `research judge`): M0's numbers with split and denominator, the verdict or the closure, what was learned, what follows.
