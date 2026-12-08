# E479 base v2 part 1: the champion with token width 128 and the 4 m / 8 m maps read at the tokens, on the stored labels

The card is the json block below: `research check <problem> E479` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, 2026-12-07, D230 ("Mache alle Experimente weiter"), after the second critic review (`temp/cards_base_v2_2026-12-06/critic_review_2.md`). The run waits for E478's last run to end, for the code port of `eaf62b29` (default off) and its unit tests, and for the test window of the plan (`temp/cards_base_v2_2026-12-06/README.md`); never beside a training.

```json card
{
 "id": "E479",
 "title": "base v2 part 1: the champion with token width 128 and the 4 m / 8 m maps read at the tokens, on the stored labels",
 "question": "on VAL (stored GT, stored score GT, the soft layers delivered): is the champion E477.forkall (D231) with node and token width 128 and the pyramid's 4 m / 8 m maps read at each token (the owner's two-change bundle, D228 1 / E475 `wide`: no attribution to one of the two) taken over by the D228 rule (README: the judge's verdict TIE or better against the control, no guard broken), and what does it cost?",
 "hypothesis": "a small gain at most, no harm. E475 `wide` (the same two changes, on the outline labels, without the soft layers, both arms compiled) gained +0.0097 [+0.0052, +0.0142] on its control (seeds +0.0149 / +0.0044) with 2.95 M parameters against 2.32 M and +0.76 ms quiet (21.00 -> 21.76 ms). The layers' own gain shrank from +0.039 to +0.021 as the base improved (E436 -> E472), so the transfer to the layered champion on the stored labels is a guess of half of E475's gain. Refuted = pooled topo F1 more than 0.010 below `champ` (the judge's CUT), or a guard broken",
 "prediction": 0.004,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E477.forkall", "note": "the control: the champion of D231 as stored (the every-branch fork loss, delivered with the soft output layers), eager, trained on the stored labels, 2.323 M parameters, the stored seeds 0.7841 / 0.7807; no centre_width"},
  "a": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap"}, "gpu_mb": {"stage2": 10600, "predict": 2000}},
        "note": "E475 `wide`'s settings on the champion's recipe (D231), EAGER like the control (no `compile`); delivery as the base config (output_snap map, deliver_nms dir14, deliver_layers skipgap); fork_loss all as the control (D223), no centre_width"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}],
 "note": "kill list as E475 / E477. A bundle: width and context are one arm, the card does not say which carries the effect. Seed 0 runs first; if its topo F1 is more than 0.010 below the control's seed 0 (0.7841) seed 1 is not started (saves about 3.6 h) and the card ends 'NOT TAKEN OVER, seed 0 alone' (the judge reads one seed, CUT or INCONCLUSIVE; the conclusion names the numbers and that seed 1 was skipped). TEST is not touched. VAL was read often: a gain is a result on frames read before. The control is E477.forkall since D231 (the owner adopted E477 before this card's start; README rule a). E478 is not part of it"
}
```
**Verdict reading, written before the numbers:** taken over = the judge's verdict on this card is TIE or better (INCONCLUSIVE with a positive gain counts as better; a gain of -0.010 or worse is not taken over; in between the lead decides and reports the numbers: README rule b) and `guards_broken` is empty (D228 (1), confirmed by D230). The budget tool (README) prints this line by default (`--rule d228`) and, as named readings only, the stricter lines of the earlier draft and the cost lines: information, not a gate. A take-over is D228's, not a KEEP. Under D228 0d ("a tie with slight improvements, lets do it") a part that ties, even with a negative point estimate, and costs +0.63 M parameters and about +0.8 ms is taken over although R3 ("inside the band the simpler and faster wins") would refuse it: the owner's override; **the report shows the sign of the point estimate**.
**Prediction (guesses):** topo F1 +0.004 (-0.006 .. +0.012); junction F1 -0.01 .. +0.02; P(taken over by the D228 rule) 0.8 (made for the stricter reading of revision 2; D228's rule is easier to meet, so it is a floor).
**Read beside, flags first (they never veto alone):** junction precision / recall (control E477.forkall seeds 0.472 / 0.566 and 0.486 / 0.568), D202 own-lane numbers at 15 / 30 m (control at 30 m precision 0.932 / 0.913, recall 0.874 / 0.872, false forks a frame 0.044 / 0.054, E477's conclusion), `split_eval`, F1@0.5, heading error, vertices per 100 m (cap 14.3). Own-lane flag (levels are guesses): precision at 30 m more than 0.02 below the control, or false forks a frame more than 0.05 above it. **A flag = the lead asks the owner with the numbers; never a silent veto, never a silent pass.**

## Design delta, validity, code (default off, no evaluator file touched)
**Delta (Design rules named):** R10 (heads keep 64 channels) -> 128 / ffn 256 (the owner's D228 instruction; D99's table is the old evidence); R16 / module 3 (lanes read 0.5 - 2 m) -> the head also reads the 4 m and 8 m maps at each token (E463's attack); R3 +0.63 M parameters and about +0.8 ms (E475), owner's override D228 0d. **R14:** with `ctx_append` the token loss reaches the node positions through the lookup gradient of `context_at(P, tk["pos"])` (the sigma chain detached exactly this: "the position is only an address", review N3). The head already reads `pos` as an input, so it is not a new class; E475 `wide` behaves the same; I keep it (so `a` = E475's mechanism) and a unit test names it. D223 / D227 respected: `fork_loss` all in the treatment arm because the control was trained with it (D231), no `centre_width`; the CPU step is the first check.
**Validity (D227 first):** (1) the CPU step (`temp/fork_all_2026-12-05/cpu_step.py`: batch of 8, `E467.rand_s0`'s weights, float32) with every new key off equals the champion's code bit for bit (batch, loss, logged numbers, gradients); (2) with the keys on: finite loss, a gradient on every new tensor after 2 steps (the zero-initialised context projection first), `train.log` names "widths (E469)" and "appended context (E469)", the delivered model's args hold the keys and `deliver_layers`; (3) a smoke run of a few hundred steps: peak reserved <= `gpu_mb` (E475's probe: 6.1 GiB for `wide` compiled, plain champion 8.0 GiB; `gpu_mb` 10600 is the critic's figure for `wide` eager); (4) the evaluator hash 28e6878b464e unchanged (`test_evaluator_hash`); (5) **the control is E477.forkall (D231, the owner's adoption of 2026-12-07)**; E478 does not enter this card; a card not yet started is revised, never one after `research start`; (6) the control's seeds are 0.0034 apart (0.7841 / 0.7807).
**Code (port by cherry-pick, not by merging the branch; from `git log main..lane/w128`):** `eaf62b29` (widths and context: `pyramid.py` `CONTEXT` / `context_at` / `feat8`, `jtoken.py`, `lane_net.py`, `qgraph.py`, `lane_predict.py` `live_source`, `jlive_train.py`, `base.json`) with the E469-option cases of the test follow-up inside `178be191` (split it: leave the `--compile` cases); `f3241e46` and `869f241a` only if the recipe needs them (check). **Not ported: `3d63cf1e` (`--compile`) and `net/loss/losses.py`'s compile edits.** For 01d: **`ade1d577` only** (`gt_intersections outline`); `b732b64c` (the GtGenerator outline form) is already in main as `51ade4d6` (`git diff main lane/w128 -- GtGenerator` is empty, critic); not `be4e280a`. New modules, where a card has them, are not exported through `net/model/__init__.py` (hashed). Conflicts with D222's `deliver_layers` and E478's `centre_width` in `jlive_train.py`, `lane_train.py`, `base.json`, `test_lane_train.py`, `test_jlive_train.py`. None of these files is in `adapter.EVALUATOR_FILES` (critic's check of every file). Tests: `test_lane_net`, `test_jtoken`, `test_lane_train`, `test_jlive_train`, `test_evaluator_hash`; **beside a training only unit tests at 2 threads and 2 GB** (`test_jlive_train` about 10 GB and `research tests --all` killed E461 `ref_s1` and E476 `mapnodes_s0` by out-of-memory); the full suite, `test_jlive_train` and `research anchor lane_center E472.skipgap_s0` run in the explicit test window of README, with the GPU idle.

## Cost (guesses from the cited numbers)
Eager step: E467 0.55 - 0.56 s, E477 0.68 s on a loaded box; `wide` is +9 % over the champion in E475's compiled probes (525 against 481 ms), so about 0.60 - 0.74 s eager: **a run 3.3 - 4.1 h, an arm of two seeds about 7.3 h** (plan with 3.6 h a run), 20,000 steps (E467 card). 01a 7.3 h; 01m 0.4 h; 01d 7.3 h (+0.1 h predict / evaluate each); quiet cost session afterwards (champion, `a`, `d`; about 0.5 h, in card 04's plan). `compile` is out of every arm: it is a result-changing second change (E475: "later a compiled run is its own draw"); if card 04 later wants it, `champc` (the champion compiled, two seeds, about 5 h) becomes a second control. `research check` must say: keys `node_d head_d head_ffn ctx_append gt_intersections` known, the control stored with the same evaluator hash, memory slots free. Sources: E475 / E476 / E477 / E478 / E461 / E463 / E467 cards, `champions/lane_center/README.md`, `critic_review.md`, `critic_review_2.md`, `temp/h5_roundtrip_2026-12-06/out/*`.

## Conclusion
**Taken over into base v2 (D228 as confirmed by D230): the judge's verdict is KEEP and no guard is broken.** Pooled topo F1 **+0.0193 [+0.0127, +0.0255]** against `champ` (E477.forkall), seeds +0.0176 / +0.0210; VAL, 873 frames, 22 scenes (the judge warns that a scene bootstrap is too narrow below about 30 scenes). This is a part of the base, not a champion: the champion stays E477.forkall. The prediction (+0.004, range -0.006 .. +0.012) was missed upwards. The arm is a bundle (width 128 and the context at the tokens): the card does not say which carries the effect.

| VAL, seeds 0 / 1 | `champ` (E477.forkall) | `a` (width 128 + 4/8 m context) |
|---|---|---|
| topo F1 | 0.7841 / 0.7807 | 0.8017 / 0.8017 |
| topo precision, recall | 0.830, 0.743 / 0.825, 0.741 | 0.844, 0.764 / 0.843, 0.764 |
| junction precision, recall | 0.472, 0.566 / 0.486, 0.568 | 0.520, 0.581 / 0.518, 0.594 |
| junction F1 | 0.515 / 0.524 | 0.549 / 0.554 |
| F1@0.5 | 0.704 / 0.705 | 0.717 / 0.709 |
| lanes found | 0.756 / 0.757 | 0.774 / 0.769 |
| heading error (degrees) | 8.27 / 8.25 | 7.78 / 7.98 |
| vertices per 100 m (cap 14.3) | 13.7 / 13.3 | 13.0 / 13.1 |
| own lane, recall / precision at 30 m | 0.874, 0.932 / 0.872, 0.913 | 0.898, 0.925 / 0.890, 0.923 |
| own lane, forks with every branch | 0.816 / 0.908 | 0.914 / 0.897 |
| own lane, false forks a frame | 0.044 / 0.054 | 0.045 / 0.054 |
| split nodes within 3 m, recall / precision (`split_eval`, joint) | 0.453, 0.498 / 0.462, 0.516 | 0.472, 0.566 / 0.487, 0.570 |
| GT forks with every branch reached (`split_eval`) | 0.595 / 0.606 | 0.646 / 0.626 |
| parameters | 2.323 M | 2.950 M |

- **Own lane (D202): no flag.** Pooled over the seeds, precision at 30 m +0.002, false forks a frame +0.001, recall at 30 m +0.021, forks with every branch +0.043 (174 forks ahead in VAL).
- **Cost: not settled.** Seed 1 was delivered at 22.68 ms median per frame against 22.07 ms of the champion's seed 1; seed 0 reads 43.49 ms, twice seed 1 of the same code, so it is not used as a speed (the champion's seed 0 reads 26.62 ms and is marked not quiet). No side-by-side timing on an idle machine yet: the budget tool's cost line is pending. Training 0.62 - 0.64 s a step at 8.9 GB (log), reservation 10.6 GB.
- **One run was interrupted.** `a_s1` stopped at step 4602 with a CUDA "unknown error" (nothing else of mine on the GPU) and was resumed from its step-4500 checkpoint. A new process draws a new batch order (`train.log` says so): seed 1 is not one run from scratch. Its result equals seed 0's to three digits.
- VAL was read often; TEST was not used.
- **Follows:** card 01d (E483, the outline form of the lane labels) runs with `a` as its control.
