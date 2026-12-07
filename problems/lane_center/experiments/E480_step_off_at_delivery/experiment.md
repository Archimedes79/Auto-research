# E480 what the close-token step still buys on today's champion

The card is the json block below: `research check <problem> E480` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, 2026-12-07, D230 ("Mache alle Experimente weiter"), after the second critic review (`temp/cards_base_v2_2026-12-06/critic_review_2.md`). The run waits for E478's last run to end, for the import script that writes the arm folders (asserting every tensor equal), and for the test window of the plan (`temp/cards_base_v2_2026-12-06/README.md`); never beside a training.

```json card
{
 "id": "E480",
 "title": "what the close-token step still buys on today's champion",
 "question": "on VAL: does the champion E477.forkall (D231) delivered without the directional close-token step (the same weights, args without token_nms) lose topo F1 against the same weights delivered with it, and which guard moves?",
 "hypothesis": "less than E430's +0.017 but not nothing: E430's gain came through vertices per 100 m and junction precision, and the step still removes about 30 % of the valid tokens; the soft layers overlap with it only in part (false forks 7.1 -> 3.6 a frame, E472). 'Dead weight' is not the likely outcome",
 "prediction": -0.010,
 "kind": "compare",
 "control": "repred",
 "seeds": [0, 1],
 "arms": {
  "champ": {"from": "E477.forkall", "note": "the stored champion (D231): only the validity reference, not the control"},
  "repred": {"set": {"import_weights": "runs/E477.forkall_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "the control of this card: E477.forkall's own model.pt (args with deliver_layers skipgap, output_snap map, deliver_nms dir14, t_short 0.3), predicted again with today's code. Must equal `champ` per frame (anchor tolerance 0 on the same GPU); if not, the difference is this card's noise floor and nothing is read below it"},
  "nonms": {"set": {"import_weights": "runs/e480_forkall_nonms_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E477.forkall_s{seed}'s weights byte for byte, args as `repred`'s but without token_nms (`LaneNet.from_state` reads `nms=a.get('token_nms')`: no step at delivery); a script writes the folders and asserts every tensor equal, as E472's imports did"},
  "nonmst04": {"set": {"import_weights": "runs/e480_forkall_nonms_t04_s{seed}", "decode": {"link_thr": 0.4}, "gpu_mb": {"predict": 2000}}, "note": "its OWN folder (E472's `skipgapt04` pattern: the layers hold their thresholds in the args, DESIGN R7): `nonms` with the layers at t_short 0.4 in the args and the read-out at 0.4. The thresholds (link 0.3 / 0.2 / 0.6) were tuned WITH the step; 0.4 is named before the run, not tuned on VAL"},
  "randnonms": {"set": {"import_weights": "runs/e480_forkall_nolayers_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "TABLE ONLY, not read as a verdict (two changes against `repred`: no step and no layers): E477.forkall with neither step nor layers"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [],
 "note": "no training: predict and evaluate of stored networks (about 2 min each, E475's `result.json` seconds 118). `min_effect` stays at the problem's band 0.010, so the judge's verdict is D228's rule (TIE or better, no guard broken; INCONCLUSIVE with a positive gain counts as better, README rule b); the NEEDED / DEAD WEIGHT readings below are the card's own, printed by the budget tool from `numbers.pooled` (information that steers the chain, not the take-over rule). The control is E477.forkall's networks (D231, README rule a). The prediction -0.010 and the CPU probe were made on E472.skipgap's networks: on E477's they are a guess. It does NOT run beside a training (D228 last sentence; a 2000 MiB predict beside a 9.5 - 10 GB training on a 12 GB card is a risk the queue does not need). TEST is not touched. Replace `e480` in the folder names by the real id (lower case) at `research new`"
}
```
**Design delta (module 3b, R1):** 02a changes no rule: it measures. If DEAD WEIGHT is taken over (below), module 3b loses its delivery step (`deliver_nms dir14`) and R1 one named hard step; the table of the 2 x 2 goes into the module's evidence.
**Stacked networks:** "drop the step" is read on E477's weights (the champion's). On the networks of the base v2 (01a `a`, 01d `d`) the answer is not transferred by assumption: a re-predict of the stored base without the step, 2 seeds, about 0.2 GPU h, is the last line of the chain before the step is dropped from the base.
**Reading, written before the numbers** (gain G = `nonms` minus `repred`, pooled, both seeds; one-sided, the intervals of this family are +-0.0035 to +-0.0045, so a two-sided "inside +-0.003" can never be met):
- **NEEDED:** the upper end of G below 0 and G <= -0.003. The chain goes on.
- **DEAD WEIGHT:** the lower end of G >= -0.003 **and** no guard broken, in particular vertices per 100 m (guard 1.0: control 13.16 + 1.0 = 14.16; DESIGN R3 caps the system at 14.3). "Drop the step" is then proposed as a part of base v2: it is taken over when the D228 rule holds on this card (the judge's verdict on `nonms` against `repred` TIE or better, INCONCLUSIVE with a positive gain counting as better, `guards_broken` empty) **and** the reading is DEAD WEIGHT (my condition, not the owner's: the drop has no gain of its own, and R3 lets the simpler system win only at equal performance); 02g and 02b are not started. If the D228 rule holds but the reading is NEEDED or IN BETWEEN, the step stays and the chain goes on; the lead reports G with its interval.
- **IN BETWEEN:** the chain goes on; prior TIE.
- `nonmst04` is read the same way and shows how much of a loss is only a threshold; `repred` against `champ` is the validity line; the 2 x 2 table (`randnonms` read as a table only) shows whether step and layers overlap.
**Prediction (guesses; the old one rested on a wrong inference):** topo F1 -0.010 (range -0.020 .. -0.004), set after the CPU probe of 2026-12-07 (`temp/bv2_02_probe/REPORT.md`, 200 TRAIN frames, in-sample, frame-level bootstrap, not the judge's: the same weights without the step lose 0.0138 [0.009, 0.018] / 0.0117 [0.007, 0.016] topo F1, vertices per 100 m 17.1 / 18.6 against 13.3, junction precision -0.26 / -0.30; the earlier guess was -0.006 with vertices above the guard at probability 0.5); vertices per 100 m above 14.16 (the guard) with probability 0.9; junction precision down; DEAD WEIGHT is not expected. The old argument "the one-run training halved the duplicates (0.065 -> 0.020)" compared two networks that both deliver with the step; E430 measured the step's own effect on duplicates as small (0.068 -> 0.062).



## Conclusion
Judged 2026-12-07 (VAL, 873 frames, 22 scenes, two seeds, control `repred`; the judge warns that 22 scenes make a scene bootstrap narrow). **The step is NEEDED.**

| arm | topo F1 | gain [interval] | junction F1 | vertices / 100 m | dup_frac | lanes found |
|---|---|---|---|---|---|---|
| `repred` (step and layers, the champion again) | 0.7824 | - | 0.519 | 13.50 | 0.012 | 0.757 |
| `nonms` (no step) | 0.7691 | -0.0133 [-0.0171, -0.0100], seeds -0.0154 / -0.0111: CUT | 0.364 | 18.12 | 0.019 | 0.765 |
| `nonmst04` (no step, threshold 0.4) | 0.7664 | -0.0160 [-0.0202, -0.0123]: CUT | 0.395 | 17.22 | 0.021 | 0.765 |
| `randnonms` (no step, no layers; table only) | 0.7431 | -0.0393 [-0.0459, -0.0335] | 0.290 | 21.46 | 0.031 | 0.763 |

- Validity line: `repred` equals the stored champion `champ` in every number (gain 0.0000).
- By the card's reading (upper end of the gain below 0 and at most -0.003): NEEDED. The guards junction F1 and vertices per 100 m break without the step. A higher link threshold does not recover the loss, so it is not a threshold matter.
- The soft layers do not replace the step: without both, the loss is three times as large.
- What follows: the step stays in the delivery; it remains a hard rule step and an end-to-end gap. The chain of the plan goes on to E481 (the fixed step inside the forward during training).
