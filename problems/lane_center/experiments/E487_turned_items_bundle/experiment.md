# E487 the parts of E479, E481 and E486 in one compiled run, its training items partly turned

The card is the json block below: `research check lane_center E487` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, 2026-12-17 (typed in the chat): "Bitte mache mit dem Research über Nacht mit Fable power weiter. Gib mir ein deutlich
besseres Modell bei weniger Rechenzeit."

```json card
{
 "id": "E487",
 "title": "the parts of E479, E481 and E486 in one compiled run, its training items partly turned",
 "question": "on VAL: is the bundle of everything that has helped apart (E479 width and context, E481 the close-token step in the training forward, E486 the tracer's loss) plus turned training items, trained in one compiled run, clearly better than the champion E477.forkall: topo F1 at least 0.020 above it and no guard broken? And is it better than its strongest part alone, base v2 (E479.a)?",
 "hypothesis": "the parts add up at least partly: apart they gained +0.0193 (E479), +0.0143 (E481) and +0.0058 (E486), in full together about +0.039 (topo F1 about 0.822). The turned items are a motivated addition that THIS CARD DOES NOT TEST APART: a gain says nothing about them and a miss does not refute them. Their motive: the stored networks know the TRAIN scenes better than the road (topo F1 of seed 0 on 420 TRAIN frames 0.862 for the champion and 0.884 for E479.a, on VAL 0.784 and 0.802; junction F1 0.710 and 0.749 on TRAIN, 0.515 and 0.549 on VAL; part of that gap belongs to the frozen backbone, which was trained on the TRAIN scenes), and the features are nearly symmetric under eight exact turns of the grid",
 "prediction": 0.03,
 "kind": "compare",
 "control": "champ",
 "seeds": [0],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E477.forkall", "note": "the control: the champion of D231 as stored"},
  "v2": {"from": "E479.a", "note": "base v2 as stored: the strongest part alone, for reading beside"},
  "all": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "token_nms": "dir14", "deliver_nms": null, "deliver_layers": "skipgap", "tracer_weight": 1.0, "tracer_start": 6000, "tracer_ramp": 2000, "tracer_ego": 0.15, "backward": 0.5, "quarter": 0.25, "compile": 1}, "gpu_mb": {"stage2": 8000, "predict": 2000}},
             "note": "everything in one run, compiled; of the items 37.5 % as they are, 37.5 % back to front with the traffic reversed, 25 % turned by one, two or three quarter turns (half of those also back to front)"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.8}, {"metric": "curve", "after_step": 12000, "above": 1.2}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}, {"metric": "gt_cov", "after_step": 8000, "below": 0.8}, {"metric": "n_valid", "after_step": 12000, "below": 120}],
 "note": "A BUNDLE by choice (the owner wants a better model by morning): no part of the gain is attributed. READING, written before the numbers: CLEARLY BETTER = KEEP with a pooled gain of at least 0.020 and no guard broken, over two seeds; BETTER THAN BASE V2 = pooled topo F1 above 0.8017 by more than 0.010; a result between 0.8017 and 0.8117 is 'no better than its strongest part'. Seed 0 runs first; seed 1 is added to the card when seed 0 reads above 0.8017 with no guard broken. Otherwise the same bundle without the turned items is the next card. The tracer's own graph is read beside (road_eval, road_score), not part of the verdict. The kill levels on TRAIN batches (nll_s, curve, gt_cov, n_valid) are looser than E481's because turned items are harder; the gates read unturned VAL frames and keep E481's. VAL was read often: a gain is a result on frames read before. TEST is not touched"
}
```

## Why turned items
- **The gap** (diagnostic of 2026-12-17, `temp/iii_train_gap.py`, the VAL scorer on `graph_gt_train.pkl`, 420 TRAIN frames of 212 scenes against the records on VAL): see the hypothesis.
- **Which turns are allowed** (`temp/iii_sym_diag.py`, E479.a seed 0, 219 VAL frames; the features turned, the predicted graph turned back):

| turn | topo F1 | F1@1.0 | heading error |
|---|---|---|---|
| none | 0.801 | 0.886 | 7.7 deg |
| left - right mirror | **0.034** | 0.805 | **165.8 deg** |
| left - right mirror, traffic reversed | 0.669 | 0.805 | 14.2 deg |
| back to front, traffic reversed (`backward`) | 0.697 | 0.821 | 11.1 deg |
| back to front, traffic kept | 0.011 | 0.821 | 168.9 deg |
| half turn | 0.673 | 0.802 | 14.7 deg |
| quarter turn | 0.664 | 0.797 | 13.6 deg |

  A mirror alone makes right-hand traffic left-hand traffic; the network reads the direction of travel from the side of the road, so a plain mirror
  would teach wrong directions. With the traffic reversed too, the handedness stays. Quarter turns and `backward` together give the eight exact
  turns of the square that keep it; nothing is resampled.
- **Risks.** `backward` reverses the labels but not what is painted or parked on the road: arrows, stop lines and the headings of vehicles then contradict the
  direction. The table suggests the effect is small (0.697 against 0.664 - 0.673 for pure rotations, which contradict nothing). Quarter turns weaken the prior that the
  car's own road runs along y: their share is 0.25 for that reason (chosen without a measurement).

## Validity
- `net/tests/test_backward.py`: on a made-up graph and on real TRAIN frames the turned table, pixel maps and tracer targets are those that the GT
  tool makes of the graph turned by hand (24 frames x 4 turns: all nodes, 0.9999 of the links; centre points with their tangents). The car's own lane is found in a turned frame too
  (`road_targets.car_ahead`), so the tracer's paths that begin under the car keep their share.
- The shares at 0 and `compile` off: one CPU step of the champion's recipe bit for bit as on the control's code (D227).
- The evaluator hash 28e6878b464e is unchanged; nothing in the delivery differs from E479.a but the close-token step, which moves into the forward (E481).

## Design delta
R10, R16 and R3 as E479's card (width 128, the 4 m and 8 m maps at the tokens); R16 as E486's card (the tracer's loss trains the shared pyramid); the close-token
step in the forward as E481's. New: the training data are turned; no rule of DESIGN.md speaks of it.

## Readings beside the verdict (diagnostics, no record)
The tracer's graph of each run (`road_eval`, `road_score`) beside E486's (topo F1 0.8383 / 0.8321, junction F1 0.435 / 0.425); the gap TRAIN - VAL again with
`temp/iii_train_gap.py`; junction precision and recall; per city.

## Critic
2026-12-18, cards and code mode: REVISE (text only, the arm can stay). Taken over: the question asks for the bundle and names the turned items as untested apart; the additive
expectation; VAL numbers from the records; the risk of `backward`; the cost; the time a frame. Code findings fixed before the start: a resume was refused when an option
was off, quarter-turned items lost the tracer's paths under the car, the test compared the centre points of real frames by number only.

## Time a frame (the owner's second half: "bei weniger Rechenzeit")
The bundle's network is E479.a's in the lane path: 2.950 M parameters against 2.323 M; 22.68 ms (E479.a seed 1) against 22.07 ms (E477.forkall seed 1), not measured side by
side. This card makes a frame NOT faster by itself. What can: with the close-token step in the forward about half of the 512 token slots are empty, and the head
need not compute them (the same graphs; a delivery change, measured apart, quiet and side by side).

## Cost
One run 20,000 steps, batch 8. The step timed twice on 2026-12-18 (D189), 300 steps each from random weights with the tracer's loss on from step 20
(`temp/iii_smoke.py`), BOTH beside another chat's `research tests --all` on every core, so neither is a quiet timing:

| the bundle's step | s a step (steps 10 - 50, 50 - 100, 100 - 200) | peak GPU allocated / reserved |
|---|---|---|
| eager | 0.79, 0.88, 1.14 | 8.97 / 9.48 GB |
| compiled (`compile` 1) | 0.74, 0.81, 0.99 | 6.66 / 6.92 GB |

On a quiet box the eager parts ran at 0.60 - 0.67 s a step (E481, E486) and the compiled champion step at 0.48 s against 0.67 s eager (2026-12-05). Guess for this run:
0.50 - 0.65 s a step, **2.8 - 3.6 h a run, about 6.5 h for two seeds**. The waste the compiled step removes is the eager step's small kernels and its 2.3 GB more
of memory; no other waste was looked for (the half hour of D189 went into this). `gpu_mb` 8000: the compiled peak plus a margin.
The CPU parity step (D227, `temp/e486_parity/step.py`: 8 TRAIN frames, the champion's weights, every new option off) gives the control's loss, logged numbers and all 175
gradients bit for bit. Unit tests: `test_backward`, `test_lane_net`, `test_jtoken`, `test_lane_train`, `test_jlive_tracer`, `losses`, `road_targets` pass; `test_jlive_train`
(10 GB) waits for a free box. `road_readout`'s selftest fails in two of three tries on this branch AND on the branch it was cut from (a head with unseeded random
weights, traced alone and in a batch of two): a flaky test of before, not touched here.

## Conclusion
2026-12-18, judged with `research judge lane_center E487 --write` (the records commit `24e3e533`): **INCONCLUSIVE from one seed, and a guard
broke. By the card's reading: no second seed, and no better than its strongest part.** Seed 0 ran 20,000 steps without a kill or a rollback
(3.02 h, 02:48 to 05:50). A first start had died at step 300 (00:49, `OSError: [Errno 12]` in a loader worker: it ran beside another chat's
tests); nothing of it is kept, the run started again from step 0.

| VAL, 873 frames, 22 scenes, seed 0 | champion `E477.forkall` | base v2 `E479.a` | **E487 `all`** |
|---|---|---|---|
| topo F1 | 0.7841 | 0.8017 | **0.8046** |
| topo P / R | 0.830 / 0.743 | 0.844 / 0.764 | 0.840 / 0.772 |
| **junction F1 (guard)** | 0.5149 | 0.5491 | **0.4973** |
| junction P / R | 0.472 / 0.566 | 0.520 / 0.581 | 0.425 / 0.599 |
| lanes found | 0.756 | 0.774 | 0.781 |
| F1@1.0 | 0.879 | 0.887 | 0.887 |
| heading error (deg) | 8.27 | 7.78 | 8.12 |
| `vert100_dp` | 13.68 | 13.02 | 14.26 |
| parallel duplicates | 0.0120 | 0.0084 | 0.0112 |
| ms a frame (eager, quiet) | 21.21 (E488; its own record 26.62, not quiet) | 21.92 (E488; its own record 43.49, no speed) | 22.15 |

- **Against the champion:** topo F1 +0.0205, interval +0.0129 .. +0.0274, one seed; **the junction F1 guard broke: -0.0175 against a limit of
  0.01.** The judge marks the prediction 0.03 as hit; the hypothesis (the parts add up to about +0.039, topo F1 about 0.822) is missed on
  this seed.
- **Against base v2:** +0.003 on the same seed, inside the band 0.010; 0.8046 lies between 0.8017 and 0.8117, which the card calls "no
  better than its strongest part". Its junction F1 is 0.052 below base v2's.
- **Seed 1 is not added:** the card's condition was a reading above 0.8017 with no guard broken.
- **Time a frame:** 22.15 ms against 21.21 and 21.92 ms (eager, quiet): not faster, as the card said.
- **Where the junctions went:** into precision (0.425 against base v2's 0.520; recall 0.599 against 0.581). The close-token step in the
  training forward showed this pattern on the champion's recipe (`E481.geo_s0`: junction P 0.432, R 0.631, `vert100_dp` 14.28; here 0.425,
  0.599, 14.26). An indication of where to look, not an attribution: the card tests no part apart, and the turned items may have added to it: the
  precision drop against base v2 is 0.095, E481's against its control was 0.040 on seed 0 (0.0475 over two seeds).

**Side reading, the tracer's graph** (`road_eval --decode marks --replay` on the run's `model.pt`, all 873 VAL frames, the problem's scorer;
a diagnostic, no record; kept in `runs/E487.all_s0/tracer_marks2/`): topo F1 0.8311, junction F1 0.5931 (P 0.524, R 0.683), lanes found
0.824, heading error 9.01 deg, parallel duplicates 0.0185. Against the champion's lane graph +0.047 (+0.036 .. +0.059) and +0.078 (+0.038 ..
+0.119); against base v2's +0.029 (+0.020 .. +0.041) and +0.044 (+0.010 .. +0.077); against this run's own lane graph +0.027 (+0.017 ..
+0.036) and +0.096 (+0.065 .. +0.131). **On this seed it is below the tracer's graph of `E486.tracer_s0`** (0.8426 and 0.6406 with the same
rule: -0.011 and -0.048, one seed against one seed of another network, no interval): the bundle did not help the tracer either. Its time, `road_eval`'s medians over 100 frames on the quiet machine: lanes 24.2 ms, the tracer's
graph alone 49.3 ms eager and 46.9 ms replayed (E486's networks: 42 and 38 to 40).

**Cost.** `stage2` 3.02 h for 20,000 compiled steps (0.39 s a step at the start, 0.46 before the tracer's loss came in, 0.59 with it; peak
GPU 6.7 GB) with the tracer's loss and base v2's widths. The stored runs took 3.31 h (`E481.geo_s1`, the champion's widths with the close-token step in the forward
as here, no tracer's loss), 3.45 h (`E479.a_s0`, no tracer's loss), 3.73 h
(`E486.tracer_s0`, the champion's widths) and 3.80 h (`E477.forkall_s0`), not compiled, on a host whose load is not recorded: an
indication that the compiled step saves time, not a measurement.

**Readings the card announced.** Per city: not taken (the kit holds no table from scene to city). The gap TRAIN - VAL: taken after the run (`temp/iii_train_gap.py`: 300 TRAIN frames of 212 scenes under the VAL scorer, the lane graph, all four networks on the same frames, which are not the 420 of the card's earlier reading; a diagnostic). TRAIN topo F1 0.8666 and junction F1 0.6775
(champion 0.8645 / 0.7202, base v2 0.8823 / 0.7621, `E486.tracer_s0` 0.8701 / 0.7453). The gap TRAIN - VAL in topo F1 is 0.062, against
0.080, 0.081 and 0.081: smaller, but through a lower TRAIN score (0.016 below base v2's) at an equal VAL score, not through a higher VAL
score. Junction F1 is lower on TRAIN too (0.085 below base v2's; on VAL 0.052): the junction loss is not a matter of frames learned by heart.

**What follows.** The card names the next card: the same bundle without the turned items. The junction pattern suggests an arm beside it
without the close-token step in the forward too (base v2 plus the tracer's loss alone). Both are the arms of card E489, written and checked and not started: the owner decides (HANDOVER).
