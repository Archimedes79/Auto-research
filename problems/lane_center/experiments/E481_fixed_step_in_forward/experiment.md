# E481 on VAL: does the champion trained with the directional close-token step in its forward lose against the champion that delivers the step without training with it?

The card is the json block below: `research check <problem> E481` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, 2026-12-07, D230 ("Mache alle Experimente weiter"), after the second critic review and the CPU probe. The chain: E480 (the step taken away at delivery) runs first; this card starts if E480 says NEEDED or IN BETWEEN (the probe expects NEEDED), after E478's last run has ended, never beside a training. It needs no code (`stage2.token_nms` exists with its test).

```json card
{
 "id": "E481",
 "title": "the fixed close-token step inside the training forward, on the champion recipe, one seed",
 "question": "on VAL: does the champion trained with the directional close-token step in its forward (and delivered with it, no separate delivery step) lose against the champion that delivers the step without training with it?",
 "hypothesis": "the head sees at training time what it is delivered; the risk is E425 / E429 / E430 `thinnms`: a thinned set is a harder task (E429: head loss on thinned tokens 0.52 against 0.37) and a steep layer in the forward trains a worse wiring",
 "prediction": -0.006,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E477.forkall", "note": "the champion of D231, seed 0 only; eager"},
  "geo": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "token_nms": "dir14", "deliver_nms": null, "deliver_layers": "skipgap"}, "gpu_mb": {"stage2": 10200, "predict": 2000}}, "note": "existing switch `--token-nms` (jlive_train asserts token_nms and deliver_nms are not both set); the layers stay delivery-only as in the control; fork_loss all as the control (D223); no `compile`"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}, {"metric": "gt_cov", "after_step": 8000, "below": 0.87}, {"metric": "n_valid", "after_step": 12000, "below": 150}],
 "note": "one seed is a GATE: it never takes a part over. 'Does not lose' = the judge's verdict TIE, or INCONCLUSIVE with a positive gain (with one seed the judge turns a KEEP into INCONCLUSIVE, `seed_check`; README rule b), and `guards_broken` empty; the seed's gain is also printed against the earlier floor -0.006 as a named reading (information). Refuted = a CUT (gain -0.010 or worse with an interval below 0), a kill, or a guard broken. Prior: P(does not lose) 0.35 (guess made for the -0.006 floor; D228's rule is easier to meet, so it is a floor). The control is E477.forkall seed 0 (D231; no centre_width: README rule a). TEST is not touched. gpu_mb 10200 is the critic's figure; the smoke run decides"
}
```
**Kill levels (CPU probe of 2026-12-07, `temp/bv2_02_probe/REPORT.md`, 200 TRAIN frames, the champion's network E472.skipgap seeds 0 / 1 with dir14 applied, TRAIN only, in-sample):** `gt_cov` as `jlive_train` logs it is the one-to-one assignment (`n_gt_assigned / n_gt`), not "a valid token within 1.5 m": with the step 0.8959 / 0.8969 against 0.9917 / 0.9893 without it (the step costs 0.096 / 0.092 by construction; the near coverage falls only 0.011 / 0.013). The rule 'probe minus 0.02' gives 0.876 / 0.877, but a healthy run reads about 0.888 / 0.890 at step 8000, so the kill is set at **0.87** (margin 0.018 - 0.02) and only catches a disaster. `n_valid` below **150** after step 12000 is a sentinel (with the step the final network reads 224 / 215; the floor with full coverage is 180: below 180 an assigned token is gone); the `gt_cov` kill carries the protection. No 'merges nothing' kill here: the step is fixed. 'Does not lose' reads the judge on one seed; the numbers above are measurements on the stored network, not tested in a training.

If 02g loses: stop, report with the numbers (the layer in the forward is the harm, E425's lesson), `learn` is not coded. If it does not lose: `learn` is coded and run (below); the lead may ask the owner whether the fixed step in the forward (no code, a second seed 3.7 h) already answers 1a / 1b (the owner trigger of README).

## Design delta
None: the switch exists. If the fixed step in the forward does not lose, the lead asks the owner whether it already answers D228 1a / 1b or the learned layer (card 02b) is coded.

## Plan
One seed, the champion recipe, eager (no `compile`), about 3.7 GPU h (guess; 20,000 steps at 0.55 - 0.74 s). Validity: the evaluator hash 28e6878b464e unchanged; the smoke / first logged steps carry the keys `gt_cov` and `n_valid`.

## Conclusion
Judged 2026-12-09 (VAL, 873 frames, 22 scenes, two seeds, control `champ` = E477.forkall seeds 0 and 1; the judge warns that 22 scenes make a scene bootstrap narrow). **TIE, not adopted: the fixed close-token step inside the training forward gains +0.0143 topo F1 (interval [+0.0105, +0.0181]) and both seeds agree in sign, but the junction F1 guard broke (worse by 0.0103 against a limit of 0.01).** The first judgment, on seed 0 alone, was INCONCLUSIVE with a positive gain; the second seed confirms the gain and brings the junction loss.

| arm (pooled over both seeds) | topo F1 | gain [interval] | junction F1 | F1@1.0 | lanes found | dup_frac | vertices / 100 m |
|---|---|---|---|---|---|---|---|
| `champ` (E477.forkall, seeds 0 / 1) | 0.7824 | - | 0.5194 | 0.8787 | 0.7567 | 0.0116 | 13.50 |
| `geo` (the step in the forward) | 0.7967 | +0.0143 [+0.0105, +0.0181] | 0.5091 | 0.8838 | 0.7732 | 0.0138 | 14.11 |

| seed | control topo F1 | `geo` topo F1 | gain [interval] |
|---|---|---|---|
| 0 | 0.7841 | 0.7979 | +0.0138 [+0.0074, +0.0193] |
| 1 | 0.7807 | 0.7955 | +0.0148 [+0.0067, +0.0211] |

- By the card's reading ("Refuted = a CUT, a kill, or a guard broken"; 'does not lose' needs `guards_broken` empty) the step is **refuted at the junction guard**, although the topo F1 gain is solid: the pooled junction F1 falls from 0.5194 to 0.5091 (-0.0103, 0.0003 over the line). No CUT and no kill.
- Where the drop comes from: seed 0 alone had junction F1 0.513 against 0.515 (-0.002), so most of the pooled drop is seed 1's (an inference from the pooled and the seed-0 figures; the judge prints no junction F1 per seed). The guard's own interval is not computed, and 22 scenes are few: the junction loss is small and close to the line, not a measured collapse.
- The other guards hold: F1@1.0 +0.005, lanes found +0.017; `dup_frac` (0.0116 to 0.0138) and vertices per 100 m (13.50 to 14.11) rise a little, inside their limits. The risk the card names (E425 / E429 / E430: a thinned set is a harder task, a steep layer in the forward trains a worse wiring) did not show in topo F1.
- The prediction -0.006 did not hit (the gain is +0.0143). The champion's own two seeds differ by 0.0034 on topo F1, so the gain is about four times the seed noise.
- Seed 1 ran in one piece (about 3.3 h, 0.54 - 0.67 s a step, no resume, GPU free beside it). Seed 0 had been stopped by read errors on D: three times and by a WSL shutdown once, so its data order differs from an unbroken run: another reason to read the two seeds with care.

What follows: nothing enters the base (a broken guard makes a KEEP a TIE; it is a take-over candidate only if the owner takes it over by hand). The question for the owner stays D228 1a / 1b ("merge very close nodes, E2E clustering"): the fixed step is a +0.014 topo F1 for about -0.010 junction F1, which is the price of a hand-set rule; the learned layer (card 02b, `learn`) would try to keep the gain without that price. It is not coded.
