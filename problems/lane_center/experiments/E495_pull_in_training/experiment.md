# E495 is base v2 at least as good when the pull to the lane centre is part of the training forward?

The card is the json block below: `research check <problem> E495` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**CLOSED after seed 0 (2026-12-21) by its own pre-registered seed-1 rule (written before the numbers): no verdict; `research judge` says INCOMPLETE ("E495.pull_s1 (not started)"). Seed 0's topo F1 is 0.7823 against the control's 0.8017, more than 0.010 below, so seed 1 was not started; a reading of seed 0 against `E479.a_s0` (section 'Conclusion', not a record) breaks four of five guards, and the stored base v2 stays. The scratch files this card names (`<runs>/lane_center/_scratch/E495/`) were deleted after a delete review (2026-12-21, D240, D233): the ones that hold a result or a script it cites are byte copies in `probe/` of this folder (`read_s0.py`, `read_s0.log`, `read_s0b.json`, `read_s0b.log`, `time_c1.json`, `time_c1_train.log` = the `train.log` of `time_c1/`, `gpu_time.py`, `mutant_subset.py`, `mutant_one.py`, `ktime.py`, `ktime2.py`); `deliv.py` and `cpu_step.py` are in `E497_pull_after_pick/probe/` (`e495_deliv.py`, `e495_cpu_step.py`); the rest (timing runs, `start/model.pt` copies, the CPU step runs, `deliv_recs_*.pkl`) is re-creatable and quoted in the text. `read_s0.py` still names the removed `pull-train` worktree as its root. The code (branch `lane/pull-train`, default off) is not merged and is not in main (D240: archived as the local tag `archive/lane/e495`, a2f9572b, and the branch dropped); the snapshot tag keeps what ran. The text below is the card as it was written and reviewed.**

```json card
{
 "id": "E495",
 "title": "is base v2 at least as good when the pull to the lane centre is part of the training forward?",
 "question": "on VAL (stored score GT, the soft layers delivered): is base v2 (E479 `a`) with the pull to the lane centre inside the training forward (`train_pull` map: every cell's node is moved right after the node head, before the merge, the token pick, the head, the labels and the curve loss) at least as good as base v2, which moves only what it delivers?",
 "hypothesis": "a small gain or a tie. The merge, the head and the curve loss then read nodes on the line instead of beside it, the pixel map gets a gradient from the curve loss through the move, and two nodes that fall on the same place of a line are damped by the merge before the pick. Against it: where two lanes run closer than the merge radius (1.75 m, no direction) a pulled node can damp the other lane's node, and the node head's own position gets almost no curve gradient any more (the move takes about 0.95 of the way). Refuted = pooled topo F1 more than 0.010 below `base`, with its interval below 0 (the judge's CUT), or a guard broken. Junction F1 guess: -0.005 (-0.020 .. +0.015); the guard is the likely failure (E481 broke it by 0.0103)",
 "prediction": 0.004,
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
  "pull": {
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
     "train_pull": "map"
    },
    "gpu_mb": {
     "stage2": 10600,
     "predict": 2000
    }
   },
   "note": "base v2's settings plus `train_pull` map (new): the snap settings of the delivered move (sigma 1 m, half 1, mass0 0.1, heading 1) on every cell's node in the forward; delivery moves nothing a second time and only blends the directions with the chords; eager like the control"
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
 "note": "Why: the owner, 2026-12-20: 'Add the pull to lane centre to the training if not there btw... that is a really important change' and 'maybe the base for all other chats'. READING, written before the numbers. 'The base' = the settings later cards build on and the runs they take as control (base.json stays the champion's recipe). `pull` becomes the base when the judge says KEEP, or TIE with a pooled gain of at least 0, with no guard broken and no flag of the own lane (`tools/own_lane`, E479.a against `pull`; D202, D230). A TIE with a negative gain, an INCONCLUSIVE or an own-lane flag goes to the owner with the numbers. A CUT or a broken guard: the stored base stays and the conclusion names what broke. That D228's rule, given for the parts of base v2, applies to this switch is this card's assumption. Seed 0 runs first (`start --seeds 0`); if its topo F1 is more than 0.010 below the control's seed 0 (0.8017), seed 1 is not started. DELIVERY REFERENCE `deliv`, before any training: E479.a_s0 / _s1 as stored with `train_pull` set for delivery alone, scored on VAL (a diagnostic, no record). `deliv` - `base` is the effect of the order (pull before the merge and the close-token step), `pull` - `deliv` what training adds; if `deliv` already holds the gain, no retraining is needed for it and the owner hears that. BESIDE THE VERDICT, both arms: n_valid, gt_cov, nact_mean, px_centre of the training log (they show whether the merge damps pulled nodes; control at step 20000: n_valid 320 / 321, gt_cov 0.992 / 0.989); junction precision and recall, F1@0.5, heading error; `split_eval`; `lateral_eval` 'after snap' rows only (the delivered distance to the line, the point of the pull); quiet ms a frame of both, side by side (R3: the pull runs on 2500 cells, not 512 tokens). The node gates, `curve`, `curve_lat` and the head's logged losses read moved nodes in `pull` and unmoved ones in `base`: no comparison. TEST is not touched. VAL was read often: a gain is a result on frames read before."
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Design delta
- Module 6 (map snap, D167) moves for `pull`: the same move, without the chord blend, on every cell's node right after the node head, so the
  Matrix-NMS merge, the top-K pick, the token head, the labels and the curve loss read the moved nodes; delivery then only blends the
  directions with the link chords, and its close-token step (`dir14`, thresholds chosen on unmoved nodes) reads moved ones. R6 reads "the pull
  is in the forward".
- R1, one more named hard step in the training path: which 3 x 3 pixels a node reads (`floor` of its detached position). The forward jumps
  where a node crosses a pixel border (a review probe on a straight line: at 1.2 m off the line a node is pulled or left by 1 mm).
- R14: no target point is added and no node position loss. New gradient paths into the pixel map, beside the pixel loss and the curve loss
  (which measure across the line): the token head's link and type losses (through the positions and directions it reads), the look-up of the
  appended context, and the node existence loss through the merge overlaps. Those are not across-the-line terms.
- The node head's own offset gets little gradient once the move takes over (0.04 - 0.2 of it passes near the line): the B' of a `pull` run places
  its nodes poorly without the move, so every warm start from it keeps `train_pull`.
- Matrix-NMS compares neighbour cells only; a moved node can lie 1.5 m from its cell centre, so some close pairs are not compared.
- Grounds: E428 (the snap at the output), E438 (a node's place is decided by the map the snap reads), E481 and E425 (delivery steps moved
  into the forward), `PLAN_bottom_up.md` row 3.

## Plan
Code (in this branch): `net/model/qsnap.py` (`snap_grid`), `net/model/qgraph.py` (`QGraph.pull`, `node_stage`), `net/model/lane_net.py`
(`LaneNet(pull=)`, the tokens' directions, no second move, `train_pull` of a checkpoint; refused with the fusion and `refine_positions`),
`training/train/jlive_train.py` (`--train-pull`, refused with `--fuse`), `training/configs/base.json` (`train_pull: null`). Tests:
`test_lane_net._t_pull`, `test_jlive_train`, `test_lane_train`, their mutants. The evaluator files are untouched (`test_evaluator_hash`).
`ar-critic` has read the diff and this card (both findings taken in).

Before the start, in this order. Steps 1 and 2 may run beside another training only as the master chat allowed on 2026-12-20: one at a
time, `nice`, 2 threads, no loader workers, started with at least 7 GB of memory available, a watcher stopping the job below 4 GB.
Steps 3 and 4 need the machine and the GPU to themselves (right after E492.land2_s0).
1. Parity of the control (D227; the script of E479 died with `temp/`, the new one stays in `<runs>/lane_center/_scratch/E495/` and its
   result is cited in the conclusion): with `train_pull` null, this branch against `63ffb9efc` (main just before E479's start), a batch
   of 8 with E479.a_s0's weights in float32: loss, logged numbers and gradients bit for bit, and the frames of steps 1 - 5 equal the
   control's `stage2/train.log`. Before a PASS counts, the script is shown to FAIL on a known difference (`train_pull` map against
   null). A difference is named; if it matters, the control is trained again (two more runs of about 3.6 GPU hours) and the owner is
   asked first, because D235 gives E495's two runs only.
   **Read 2026-12-20: PASS.** At batch 2, 3 steps, no update (batch 8 needs about 7 GB on the CPU, beyond the guard beside land2_s0 - a
   deviation from D227's batch of 8): the batches (7 tensors), the loss, 38 logged numbers (not `label_s`, the seconds of the label step)
   and 276 gradients a step are bit for bit those of `63ffb9efc`; the same code twice is equal; with `train_pull` map the loss (step 1:
   3.354 -> 3.492) and the gradients differ, so the script can fail. At batch 8 the first 5 batches of both codes (frames and every tensor)
   are equal, and their frames are those of E479.a_s0's `stage2/train.log`. Script, logs, results: `<runs>/lane_center/_scratch/E495/cpu_step*`;
   the detached checkout `.claude/worktrees/parity-e479` (at `63ffb9efc`) was made for it.
2. The delivery reference `deliv` (above), about 6 minutes a seed. Seed 0 read 2026-12-20, after the prediction was written: junction F1
   +0.037 [+0.024, +0.049], topo F1 -0.006 [-0.007, -0.004], lanes found -0.015 [-0.019, -0.011] (beyond the guard), so it is no free
   change of delivery and the training arm stays needed. Seed 1 (run under the master chat's memory guard): junction F1 +0.040
   [+0.021, +0.059], topo F1 -0.003 [-0.006, -0.001], lanes found -0.016 [-0.020, -0.012]: the same reading. Script, logs and results:
   `<runs>/lane_center/_scratch/E495/` (`deliv.py`, `deliv_E479.a_s?.log`, `deliv_E479.a_s?_873.json`).
3. The tests, as the master chat reads D235 (2026-12-20): the fast `research tests lane_center`, and the new and changed mutants of
   `test_lane_net` and `test_jlive_train` (about 14: 9 new and 1 changed there, 3 new and 1 changed there; 2 workers; 15 - 35 minutes,
   not timed before; a driver in `_scratch/E495/` calls the modules' own `one` on them), right after E492.land2_s0 ends; then
   `research check`. The full `research tests lane_center --all` comes before the merge into main, after E495's verdict, in a quiet
   window of about 2 h that the master chat schedules. The drawing check (`reporter/archdraw.py check training/architecture.json`, part of
   the tests) was run on the branch 2026-12-20: ok; the branch adds no module under `net/` (it changes `qsnap.py`, `qgraph.py`,
   `lane_net.py`, `qmnms.py` only), and the drawing shows the champion, which keeps `train_pull` off.
4. D189 (README, "Before a long training"): 20 steps after warm-up on the free GPU with the arm's settings (`train_pull` map); a review of the
   training code for waste (at most 0.5 h; no change of results, no evaluator file); the tests of step 3; the same 20 steps again; both
   timings are reported. One more timing of 20 steps with `train_pull` off gives the cost of the pull a step. Each timing also reports the
   peak GPU memory (the control: 8.90 GB allocated, 10.19 GB reserved of the stage's `gpu_mb` 10600: the margin is small).
   *Review part 1, read 2026-12-20 beside land2_s0 (reading only, no profile):* the control's step takes 0.62 s, of which the label step
   `label_s` 0.08 s (13 %, queued after the head's GPU work already); the added code is `snap` on 2500 cells (B, 2500, 9 pixels, 5
   channels: about 40 small kernels, a few MB of tensors) and moves a step by 1 - 2 % at most, no waste worth a change there. A review of
   the rest of the step needs the first timing's profile: part 2 happens in the quiet window.
   **Read 2026-12-21 (the quiet window, GPU and machine free; scripts and JSONs in `<runs>/lane_center/_scratch/E495/`: `gpu_time.py`,
   `time_*.json`, `mutant_subset.py`, `mutant_one.py`).** Tests: the fast `research tests lane_center` 14 of 14 in 60 s, twice (before and
   after the change of one test line); the 14 mutants: 13 killed at once, one ("the pull does not reach the node stage") ended in a
   `KeyError: 'dirv_pull'` instead of an assertion, which the test counts as CRASHED: a loud failure, not a silent miss; its test line now
   names that crash text as the sigma-chain mutant's does (commit a01e0f65) and it is killed (alone, 42 s). Timings (median s a step, the
   real stage-2 trainer, bs 8, 4 loader workers, no `--compile` as the control; `gpu_time.py` times the steps after a warm-up):
   - from the run's own random-init start (20 steps after 20; few valid tokens, so they understate the cost): pull map 0.512 (before the
     tests) and 0.550 (after), pull off 0.533; peak GPU 8.69 / 9.69 GB allocated / reserved (off: 8.67 / 9.69);
   - with the control's trained weights (30 steps after 25; the control's late steps are about 320 valid tokens): pull map 0.647 and
     0.636 (287 valid tokens), pull off 0.683 and 0.607 (323); peak 8.67 / 9.26 GB (off: 8.66 / 9.21). The control's own step: 0.62 s.
   So the pull costs no step time that two runs of the same setting (spread about 0.04 s) would show, and its memory is the same; the
   control's weights give the pulled net about 12 % fewer valid tokens (287 against 323; the cause is not looked at: the pull moves the
   nodes before the grid merge).
   Review for waste: nothing worth a change in the pull's code (about 40 small kernels on 2500 cells) or in the step. One more timing for
   information, `--compile 1` (not in the control's recipe, a change of the numerics beyond bit equality): 0.544 s, no gain, reserved
   10.77 GB beyond the stage's `gpu_mb` 10600, 89 s for its first step: not used. No code changed by the review. The anchor, `research
   anchor lane_center E477.forkall_s0` from the branch: agree, no difference at tolerance 0 (873 frames, 73 s).
Budget: two runs of about 3.6 GPU hours (D235's go). A retrained control (step 1 fails) is two more and needs the owner's word first.
`base` is stored.

## Conclusion
**There is no verdict: the card was closed after seed 0 by its own seed-1 rule, which was written into this card before the numbers were seen; `research judge` says INCOMPLETE ("E495.pull_s1 (not started)"). No `judge --write`, no `--rule-changed`. Read 2026-12-21; the numbers below are a reading of seed 0 against `E479.a_s0` by the judge's own computation (22 scenes, boot 2000), not a record.**
`pull` is not the base; the stored base v2 stays (the card's reading: a broken guard or a CUT keeps the stored base and the conclusion names what broke).

*What ran.* `E495.pull_s0`, stage 2 from 01:08:53 to 04:45:51 (20000 steps; 0.60 - 0.65 s a step in the quiet stretches, slowed to 0.8 - 1.5 s a step
for about 1.5 hours by a foreign Windows process and by this chat's CPU side jobs), predict, evaluate: topo F1 **0.7823** on the 873 VAL frames against
the control's seed 0 **0.8017**, so 0.0194 below it; the rule "more than 0.010 below the control's seed 0: seed 1 is not started" holds, and D238 ("unless
its card's rule stops it") lets the next training go: seed 1 was not started.

*Seed 0 against the control's seed 0* (pull - control; the judge's own computation `research.judge._compute` on the stored evaluations, bootstrap over the 22 VAL
scenes, 2000 draws, one seed so "pooled" is seed 0; a reading, not a record; scratch `read_s0.py`, `read_s0.log` (its output; an earlier text of this card named a `read_s0.json` that was never kept), `read_s0b.json` in `<runs>/lane_center/_scratch/E495/`, kept in `probe/` of this folder):

| metric | control | pull | pull - control [interval] | guard (max drop 0.01; `vert100_dp` 1.0) |
|---|---|---|---|---|
| topo F1 (the score) | 0.8017 | 0.7823 | -0.0194 [-0.0267, -0.0114] | band 0.01: below it, interval below 0 |
| junction F1 | 0.5491 | 0.5028 | -0.0463 [-0.0687, -0.0200] | broken |
| F1@1.0 | 0.8868 | 0.8710 | -0.0158 [-0.0208, -0.0097] | broken |
| lanes found | 0.7737 | 0.7244 | -0.0493 [-0.0619, -0.0333] | broken |
| vert100_dp (lower is better) | 13.018 | 14.550 | +1.532 [+0.942, +2.134] | broken (worse by 1.53 against 1.0) |
| dup_frac (lower is better) | 0.0084 | 0.0068 | -0.0017 [-0.0039, +0.0001] | kept |
| junction precision | 0.5204 | 0.4605 | -0.0598 [-0.0851, -0.0282] | beside the verdict |
| junction recall | 0.5811 | 0.5535 | -0.0276 [-0.0617, +0.0067] | beside the verdict |

The hypothesis's own refutation test is met on seed 0 (topo F1 more than 0.010 below `base` with the interval below 0, and guards broken: four of five). The
prediction was +0.004; the guard was named as the likely failure (junction F1 guess -0.005). Not read: heading error, F1@0.5, `split_eval`,
`lateral_eval`, quiet ms a frame (they belong to a verdict that does not exist; each needs a GPU or a longer CPU job).

*Beside the verdict, from the training logs (the card's list; windows of 2500 steps, mean of the logged values).*
- gt_cov of the pull run is 0.859 / 0.957 / 0.965 / 0.969 / 0.971 / 0.973 / 0.975 / 0.976; the control's seeds: 0.879 / 0.977 / 0.983 / 0.987 / 0.987 / 0.991 / 0.992 / 0.992
  (seed 0) and 0.885 / 0.977 / 0.982 / 0.985 / 0.984 / 0.986 / 0.988 / 0.989 (seed 1). At step 20000: pull 0.976, control 0.992 / 0.989.
- n_valid: 437 / 390 / 366 / 349 / 335 / 324 / 315 / 312 against 452 / 413 / 384 / 364 / 351 / 335 / 324 / 320 (seed 0) and 447 / 407 / 380 / 364 / 350 / 338 / 328 / 324
  (seed 1); at step 20000 312 against 320 / 321. nact_mean at step 20000: 319.0 against 329.5 / 327.1. px_centre: 1.294 against 1.282 / 1.319 (no difference).
- The node gate's F1 (0.8239 against 0.8152 / 0.8143), `curve`, `curve_lat` and the loss read moved nodes in `pull` and unmoved ones in `base`: no comparison (the card's rule).
- The label step `label_s` of the pull run is 0.068 - 0.081 s (the control 0.056 - 0.081 s), except steps 2501 - 5000 (0.147 s): that window is the foreign process and this chat's side jobs on
  the host, not the pull.

*What it says.* (1) The shortfall is the pulled training, not a noisy or late run: the pulled run's coverage of the ground-truth nodes by tokens is 0.014 - 0.02 below the control's in
every window from the start, and it holds 3 - 5 % fewer valid tokens, while the control's two seeds track each other within 0.004 in coverage and 4 tokens; the control's seeds agree
on topo F1 to 0.00001, against a gap of 0.0194. One seed cannot exclude a seed effect formally; a seed effect of this size would be twice the `max_seed_spread` of 0.01 the card allows.
(2) The junction loss is mostly precision (more wrong junctions, -0.060), the recall change reaches zero within its interval; lanes found falls by 0.049, vert100_dp rises by 1.5: more
missing lanes and more vertices on what is delivered. (3) Training with the pull is worse than only delivering with it: the delivery-only reference (above, on the control's own weights)
gave junction F1 +0.037 / +0.040, topo F1 -0.006 / -0.003, lanes found -0.015 / -0.016; training with it turns the junction gain into a loss and triples the loss of lanes found.
(4) The mechanism is not tested. The signature (fewer valid tokens, lower coverage from the first window on) fits the card's own "against" case: the pull moves every cell's node before the
merge (Matrix-NMS radius 1.75 m, no direction) and the pick, so two lanes that run closer than the radius lose a node to the merge more often. The delivery-only reference, which also
pulls before the merge and also loses lanes found, points the same way. **Hedged 2026-12-21 after the critic's cards review of E497, which found two things in these same logs:** (a) the merge
explains the valid tokens but not obviously the coverage: against control seed 0 the gt_cov gap stays 0.016 - 0.020 in every 2500-step window (-0.020, -0.020, -0.018, -0.018, -0.016, -0.018, -0.017,
-0.016) while the valid-token gap shrinks from -23 to -8 (window means); against control seed 1 the gt_cov gap goes -0.026, -0.020, -0.017, -0.016, -0.013, -0.013, -0.013, -0.013 and the valid-token gap stays at
-10 ... -17: the coverage gap never closes, the token gap closes against one control and not the other, so two controls cannot say whether coverage follows the token count; and gt_cov is measured on the MOVED tokens (a GT node within 1.5 m, cos >= 0.5, greedy), so the
label geometry and along-line clustering (the pulled tokens sit closer: nn_min 0.68 against 0.73 / 0.76 in the last window) and the starved position of the node head (it keeps only the share 1 - c of
the head's gradient through the move, while the merge reads that position) are rivals; (b) the delivery-only junction F1 gain was precision (0.520 -> 0.624 and 0.519 -> 0.637) with recall falling
(0.581 -> 0.553 and 0.594 -> 0.557), dup_frac and vertices per 100 m down: it looks like suppression of junction predictions, not like better junctions, and E428 (TRAIN probe) and E444 had found
that moving tokens before the stored head lowers junction F1 by 0.09. E497's card (`E497_pull_after_pick`) is built on these: its first test M0 separates the rivals by a forward pass on stored weights.

*What follows.* Nothing is adopted; `base.json` keeps `train_pull: null` and the champion's recipe. The switch stays in the branch `lane/pull-train` (default off, bit equal to the
champion's step with it off; the fast tests 14 of 14 and the 14 new and changed mutants killed; the full mutant runs of `test_lane_net` and `test_jlive_train` and `--all` are not
run: they belong to a merge, which is not decided). The branch is not merged. A follow-up that tests the mechanism is cheap and not built: the same move after the
merge and the pick (on the 512 tokens, not the 2500 cells), which keeps what the merge sees unpulled; its delivery-only test is about 6 minutes a seed on the GPU, its training two runs of about 3.6 h.
The master chat's ruling (2026-12-21): the follow-up is carded behind a gate written before its numbers (its delivery-only test must show a gain on junction F1 without the lanes-found
loss; only then its two trainings run, after E494); `lane/pull-train` stays unmerged until then; if the follow-up fails, the branch is tagged `archive/lane/e495` and dropped (D176). This card
reaches main without the code; the code merge waits.

**Logs (D247, 2026-12-28).** The `.log` outputs that were below `probe/` are out of git: 3 files, unchanged and under the same names, in
`<runs>/lane_center/_kept/E495/`.
