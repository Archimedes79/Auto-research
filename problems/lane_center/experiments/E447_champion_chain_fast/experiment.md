# E447 the champion's chain from random weights on the faster stage 0 (D189)

The card is the json block below: `research check <problem> E447` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E447",
 "title": "the champion's chain from random weights on the faster stage 0 (D189)",
 "question": "on VAL: does the base config, trained from random weights through the whole chain (stage 0, the run's own token cache, stage 1, stage 2) on the faster stage 0 of cf003837, give the champion of D182 (E441.curves, whose head was imported from e373_cb), and how long does the chain take now?",
 "hypothesis": "cf003837 changed no computation of a step (the GPU distances of the cell targets bit for bit, the fitted scales read from a file instead of fitted per item, more loader workers; phases 3 and 4 gave the same losses to the last digit; phases 1, 2 and 7 vary run to run on the GPU already with the old code). (1) No change: stage 0's last gate equals E440.retrain's (the same stage 0 on the old code) within 0.005 (node F1 0.788 / 0.790, node precision within 2 m 0.922 / 0.920, recall within 2 m 0.907 / 0.906) and the token cache covers as there (TRAIN 0.988, VAL 0.962, within 0.005); a value outside refutes it. (2) Time: with both seeds side by side as the scheduler runs them (E440.retrain: stage 0 3.4 / 3.9 h beside another stage 0), stage 0 takes at most 2.2 h per seed; more than 2.5 h refutes the speed claim (load of the machine recorded). (3) Numbers: as good as the champion (E398's reading): TIE, no broken guard and each seed within 0.01 of the champion's topo F1; a KEEP says the one-go chain is better than the imported head (E440.retrain was +0.0055 [+0.0002, +0.0104] on its control), a junction F1 guard can break on seed noise alone (E440.retrain 0.301 / 0.331 against 0.329 / 0.317)",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage0", "tokens", "stage1", "stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E442.champ", "note": "the champion of D182 (E441.curves' networks), predicted and scored on 2026-11-30 (evaluator bf49712e5977, as now)"},
  "retrain": {"set": {"stage0": {"enabled": 1}, "tokens": {"enabled": 1}},
              "note": "the base config from random weights: stage 0 (E271 grid head, E273 phases 2 - 7, E292 phases 3 4 5 6 9), the run's own token cache, stage 1 on it (e373_cb's recipe), stage 2 from that stage 1 (the base's head_run is null: the run's own) with the champion's link curve loss, map snap and close-token step"}
 },
 "rule": {},
 "kill": [{"metric": "e292.p3.gate_node_f1", "after_step": 0, "below": 0.73},
          {"metric": "e292.p3.gate_node_prec_2m", "after_step": 0, "below": 0.87},
          {"metric": "e292.p3.gate_node_rec_2m", "after_step": 0, "below": 0.85}],
 "note": "the owner's order of 2026-12-01 (typed in this chat: optimise the system on its own, before running experiments if needed, and run the experiments again much faster) and D189 (a speed check before a long training). No code change of its own; nothing to adopt. The kill rules are E440's (the node gate of stage 0's last part)"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
The champion of D182 is E441.curves: its stage 2 started from the stored head e373_cb, so no run shows that the base config trains it
(champions README: weights imported). The speed check of 2026-12-01 (D189) found stage 0 spending 85 % of a phase-1 step on one
distance call and its later phases waiting half the time on the data loader (a grid-search fit per item); cf003837 removed both without
changing a computation. This experiment trains the whole chain once on that code: the times per stage against E440 (same chain,
2026-11-29/30: stage 0 3.4 h per seed) and whether the chain from random weights reaches the champion.

## Design delta
None: the base config as it is; the arm only switches on the steps that train B' and the token cache.

## Plan
No code. `research check`, `research start lane_center E447` (the GPU slots are shared: the scheduler queues the steps), then
`research judge --write`; the times of each stage from the logs against E440.retrain_s0 / _s1, labelled with the load of the machine.

## Conclusion
`research judge` (2026-12-01): **retrain TIE** against the champion (E442.champ). VAL, 873 frames, 22 scenes, 2 seeds: topo F1 0.7103 against 0.7048,
+0.0055 [+0.0000, +0.0104] (seeds 0.7123 / 0.7082); no guard broken (junction F1 0.309 / 0.312, F1@1.0 0.858 / 0.856, lanes found 0.719 / 0.717,
duplicates 0.061 / 0.065, variant / control). Only 22 scenes: the interval is narrow.

The three parts of the hypothesis:
1. **Stage 0's gates: refuted for seed 1.** Token coverage at K 512 is as in E440.retrain (TRAIN 0.988 / 0.988 against 0.988 / 0.988; VAL 0.961 / 0.964
   against 0.962 / 0.962). The node gate is not within 0.005 on seed 1. The card's figures are E440's phase-3 gate of the E273 part: there node F1 is
   0.785 / 0.783 against 0.788 / 0.790 (precision and recall within 2 m within 0.005). At stage 0's last gate (E292 part): seed 0 within (0.785
   against 0.787), seed 1 outside (node F1 0.783 against 0.795, recall within 2 m 0.903 against 0.910). E440's own two seeds differ by 0.008 there and
   phases 1, 2 and 7 vary run to run already with the old code, so 0.005 was tighter than the seed noise; one run per seed cannot tell more.
2. **Time: much faster, the card's side-by-side figure does not apply.** Stage 0 took 77 / 70 min per seed (E440.retrain: 206 / 234 min). The seeds
   did not run side by side: with `gpu_mb` 8100 two stage-0 steps do not fit on the 12 GB card (the worker fix b9f8f8d3 lets the second wait without
   holding a slot). Both stage 0 were done after 2.5 h of wall time (E440: 3.9 h). Minutes per step, seed 0 / seed 1 (E440.retrain): stage0 77 / 70
   (206 / 234), tokens 5 / 5 (6 / 5), stage1 39 / 40 (39 / 39), stage2 20 / 39 (24 / 25), predict 3 / 6 (2 / 2), evaluate 3 / 5 (2 / 2); sum 148 / 165
   (280 / 308). All of it beside other jobs on a shared machine (load 7 - 20; a foreign GPU job about 08:00 - 10:00; seed 1's stage 2, predict and
   evaluate fell into that window and into CPU checks of the ground truth). From 05:31 to 09:49 both seeds were complete.
3. **Numbers: as predicted** (TIE, guards held). Seed 0 lies 0.0101 above the champion's seed 0, just outside the card's 0.01; seed 1 0.0010 above.

What follows: the base config trains the whole chain from random weights to the champion's level; nothing to adopt. The time left per seed is stage 0
(one at a time on this card) and stage 1 (GPU-bound).
