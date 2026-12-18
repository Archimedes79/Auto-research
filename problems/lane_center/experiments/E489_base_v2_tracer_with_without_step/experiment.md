# E489 base v2 with the tracer's loss, with and without the close-token step in the forward (E487's bundle without the turned items)

The card is the json block below: `research check lane_center E489` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, typed in the chat on 2026-12-18 after the morning's report had named this card as the next step: "ja, starte den
nächsten Schritt nach dem Merge, lass mich mal ein paar Ergebnisse sehen, und die offenen Fragen, nach E489 fahre den Computer runter". Written
that morning as the card that E487's card names ("the same bundle without the turned items is the next card"), with one arm beside it.

```json card
{
 "id": "E489",
 "title": "base v2 with the tracer's loss, with and without the close-token step in the forward (E487's bundle without the turned items)",
 "question": "on VAL: (1) does base v2 (E479.a) keep its score when the tracer's head learns in its run (E486 showed that on the champion's recipe), and is the tracer's graph of that wider network better than E486's? (2) is E487's bundle without the turned items clearly better than the champion E477.forkall (topo F1 at least 0.020 above it, no guard broken) and better than base v2, or does its junction F1 fall as E487's did?",
 "hypothesis": "arm `tracer`: the lane head's graph stays at base v2's level (topo F1 0.80 to 0.81, junction F1 at least 0.54; E486: +0.006 on the champion's recipe, junction F1 up). Arm `step`: the close-token step in the forward adds less than E481's +0.014 topo F1 on this base (E487's parts did not add up) and costs junction precision (E481: junction F1 -0.010 over two seeds; E487 with it and the turned items: 0.4973 against base v2's 0.5491, precision 0.425 like E481.geo's 0.432). Against the champion: `tracer` +0.020, `step` +0.028",
 "prediction": 0.025,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E477.forkall", "note": "the control: the champion of D231 as stored"},
  "v2": {"from": "E479.a", "note": "base v2 as stored: the part both arms are built on, for reading beside"},
  "tracer": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap", "tracer_weight": 1.0, "tracer_start": 6000, "tracer_ramp": 2000, "tracer_ego": 0.15, "compile": 1}, "gpu_mb": {"stage2": 8000, "predict": 2000}},
             "note": "E479.a's settings plus E486's tracer loss, compiled; the close-token step at the delivery as in the base config"},
  "step": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "token_nms": "dir14", "deliver_nms": null, "deliver_layers": "skipgap", "tracer_weight": 1.0, "tracer_start": 6000, "tracer_ramp": 2000, "tracer_ego": 0.15, "compile": 1}, "gpu_mb": {"stage2": 8000, "predict": 2000}},
           "note": "the same with the close-token step in the training forward (E481): E487's arm `all` without `backward` and `quarter`"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}, {"metric": "gt_cov", "after_step": 8000, "below": 0.87}, {"metric": "n_valid", "after_step": 12000, "below": 150}],
 "note": "READING, written before the numbers. QUESTION 1, arm `tracer` against base v2 (E479.a: topo F1 0.8017 / 0.8017, junction F1 0.5491 / 0.5537), seed against seed, and pooled when both seeds are there: KEEPS = topo F1 not more than 0.010 below base v2's AND junction F1 not more than 0.010 below it (seed 0: at least 0.7917 and 0.5391); LOST = either is further below, or a guard against the champion is broken. One seed is an indication, two are the answer. The judge compares with the champion: its line for `tracer` is read beside. ITS TRACER GRAPH against E486's two seeds (topo F1 0.8426 / 0.8361, junction F1 0.6406 / 0.6459): a number is UP above E486's better seed plus 0.010 (topo F1 0.8526, junction F1 0.6559), DOWN below its worse seed minus 0.010 (0.8261, 0.6306), else the same (0.010 and not the two seeds' spread of 0.0065 and 0.0053: before the rule the same two networks differed by 0.010 in junction F1); BETTER = one UP and none DOWN, WORSE = one DOWN and none UP, else not different. `LANE_MARKS`' three numbers were chosen on TRAIN traces of E486.tracer_s0: a lean towards E486 that this reading carries. QUESTION 2, arm `step`: CLEARLY BETTER = KEEP with a pooled gain of at least 0.020 and no guard broken, over two seeds; BETTER THAN BASE V2 = pooled topo F1 above 0.8117 (base v2 plus the band 0.010); from 0.8017 to 0.8117 is 'no better than base v2', below 0.8017 'below base v2'; a broken guard is refuted at the guard. SEEDS: seed 0 of both arms first (`tracer` before `step`); seed 1 of `tracer` when its seed 0 KEEPS; seed 1 of `step` when its seed 0 reads above 0.8017 with no guard broken. READ TOGETHER, one seed each, an indication and no verdict: d = junction F1 of `step` minus junction F1 of `tracer`. FALLS = d below -0.030 (well beyond E481's -0.010 on the champion's recipe and beyond its seeds' spread); DOES NOT FALL = d above -0.010 (then the turned items, their meeting with the step, or the seed carry it: this card cannot tell which); between the two = not told from one seed (E481's two seeds differ by 0.017 in this same effect). E487.all minus `step` is the turned items given the step, from another snapshot, one seed each. PREDICTIONS against the champion, per arm: `tracer` +0.020, `step` +0.028, a hit within 0.010; the judge's hit mark uses the one number 0.025 for both arms and is not read (base v2 alone is +0.0176). `compile` is in both arms and in E487, not in E479.a and E486: a difference to those that this card does not test (one CPU step with compile off is the control's bit for bit, D227; E487 trained normally with it). The tracer's own graph is a diagnostic until the owner decides that a run may deliver it. VAL was read often: a gain is a result on frames read before. TEST is not touched"
}
```

## Why these two arms
- E487 (one seed) read topo F1 0.8046 and junction F1 0.4973: no better than base v2 and the junction guard broken. Its card names the same
  bundle without the turned items as the next card: that is the arm `step`.
- E487's junction loss is a loss of precision (0.425; recall 0.599), the pattern of E481's close-token step in the forward on the champion's
  recipe (`E481.geo_s0`: 0.432 and 0.631). If the step is the cause, `step` breaks the guard again and three more hours say little. The arm
  `tracer` leaves the step at the delivery: it is base v2 with the one addition that kept its score in E486, and it answers a question of its
  own: the tracer's graph with its forks on the lane head's nodes (`PLAN_lane_tracer.md`) reads topo F1 0.8426 / 0.8361 and junction F1
  0.6406 / 0.6459 on the E486 networks (the champion's widths); on E487's network it read 0.8311 and 0.5931 (WORSE by the reading above).
  What it reads on a base v2 network without the turned items is not known.
- The two arms differ in one switch only (`token_nms` in the forward against `deliver_nms` at the delivery), in one snapshot, with the
  same seed.

## Validity
- No new code: every setting is one of E479, E481, E486 or E487 (`compile`). The snapshot holds the branch `lane/tracer-iii` as it stands
  (read-out and replay code off by default). Against E487's snapshot the training path differs in one line of the close-token step
  (`qthin.soft_nms`: the flag pick without an index tensor made on the host), which gives the same values and gradients
  (`test_replay`'s `flags_as_before`); E488's four runs, on this code, gave every evaluate number of their source runs again.
- Tests on this code: by hand on 2026-12-18 after the last code commit (8e58cc8c on `main`, 7a23ea3b before the rebase): `road_readout`'s selftest, `test_road`, `test_lane_net` (it holds the
  close-token step's tests), `test_net_layering`, `test_replay E486.tracer_s0 10`, `test_evaluator_hash`: passed. `research tests lane_center --all`
  passed on the rebased branch on 2026-12-18 (20 of 20), after `test_jlive_train`'s 190 mutants for this tree had been run by hand (all
  killed). Before that one mutant's text and the drawing's file list were brought up to this code (`test_jlive_train.py`, `training/architecture.json`);
  no training or model code changed after 8e58cc8c.
- The evaluator hash 28e6878b464e is unchanged. The delivery of `tracer` is base v2's, of `step` E481's.

## Design delta
R10, R16 and R3 as E479's card; R16 as E486's card; the close-token step in the forward as E481's (arm `step`). Nothing new.

## Readings beside the verdict (diagnostics, no record)
The tracer's graph of each run with `LANE_MARKS` (`road_eval --decode marks --replay`, `road_score`) against the champion's, base v2's and
the run's own lane graph; junction precision and recall of the lane graph; `road_eval`'s timing block on a quiet machine.

## Time a frame
The lane path is base v2's: 21.9 ms eager and 13.3 ms replayed (E488), against the champion's 21.2 and 11.5 ms. No arm makes a frame
faster. The tracer's graph alone took 46.9 ms replayed on E487's network of the same widths (38 to 40 ms on the champion's widths).

## Cost
Two runs of 20,000 compiled steps, batch 8. E487's run (the arm `step` plus the turned items) took 3.02 h alone on the machine.
The step timed on 2026-12-18 (D189), 200 steps of each arm from random weights with the tracer's loss on from step 20 (`temp/iii_smoke.py`), alone on
the machine:

| arm | s a step (steps 100 - 200) | peak GPU allocated / reserved |
|---|---|---|
| `tracer` | 0.644 | 6.62 / 6.88 GB |
| `step` | 0.632 | 6.68 / 6.94 GB |

From random weights the head holds 450 to 510 valid tokens a step, a trained run 230 to 320: this is the slow end (E487's run averaged 0.54 s a
step and peaked at 6.73 GB). `tracer` keeps more tokens than `step` once trained (stored runs: 311 to 322 without the step in the forward, 230 to
258 with it) and may take a little longer. Guess: **3.0 to 3.5 h a run, 6 to 7 h for seed 0 of both arms**, as much again for the second seeds.
`gpu_mb` 8000: the peak plus a margin.
The kill levels are E481's and E486's; the stored runs stay clear of them with and without the step (`gt_cov` at least 0.905 against 0.87,
`n_valid` at least 230 against 150). One training at a time, nothing heavy beside it.

## Conclusion
2026-12-18, judged with `research judge lane_center E489 --write` (the records commit `a9b3e7ae`): **both arms KEEP against the champion over
two seeds, no guard broken. By the card's reading: (1) `tracer` KEEPS base v2's score, and its tracer graph is not different from E486's;
(2) `step` is CLEARLY BETTER than the champion (+0.0234; the line is 0.020) and NO BETTER THAN BASE V2 (mean topo F1 0.8058; the line is
0.8117); its junction F1 holds the guard against the champion, which E487's broke, and lies 0.0109 below base v2's in the mean.** Four runs of 20,000 compiled steps, none killed or rolled back, 3.02 to 3.05 h
each, one after the other from 10:06 to 22:15 (the last run's record closed at 22:19) in the order `step_s0`, `tracer_s0`, `step_s1`, `tracer_s1` (the card wished `tracer` first;
the wait for the GPU has no order; no number depends on it). The second seeds were started by the card's rule: `step_s1` at 13:14 after its seed 0 read
0.8088 with no guard broken, `tracer_s1` at 16:16 after its seed 0 KEPT. The card's `seeds` line went from [0] to [0, 1] at 13:14 (commit
`6d631aff`; the snapshot holds [0]), before `tracer_s0` had finished: a start adds a seed only if the card lists it.

| VAL, 873 frames, 22 scenes, seed 0 / 1 | champion `E477.forkall` | base v2 `E479.a` | **`tracer`** | **`step`** |
|---|---|---|---|---|
| **topo F1** | 0.7841 / 0.7807 | 0.8017 / 0.8017 | **0.8031 / 0.8017** | **0.8088 / 0.8028** |
| topo P | 0.830 / 0.825 | 0.844 / 0.843 | 0.843 / 0.843 | 0.840 / 0.837 |
| topo R | 0.743 / 0.741 | 0.764 / 0.764 | 0.766 / 0.764 | 0.780 / 0.771 |
| **junction F1 (guard)** | 0.5149 / 0.5240 | 0.5491 / 0.5537 | **0.5604 / 0.5553** | **0.5431 / 0.5379** |
| junction P | 0.472 / 0.486 | 0.520 / 0.518 | 0.531 / 0.527 | 0.475 / 0.478 |
| junction R | 0.566 / 0.568 | 0.581 / 0.594 | 0.593 / 0.587 | 0.634 / 0.615 |
| lanes found | 0.756 / 0.757 | 0.774 / 0.769 | 0.771 / 0.773 | 0.779 / 0.772 |
| F1@1.0 | 0.879 / 0.878 | 0.887 / 0.886 | 0.887 / 0.886 | 0.889 / 0.884 |
| heading error (deg) | 8.27 / 8.25 | 7.78 / 7.98 | 7.77 / 7.92 | 8.00 / 8.20 |
| `vert100_dp` | 13.68 / 13.32 | 13.02 / 13.07 | 12.81 / 12.97 | 13.57 / 13.36 |
| parallel duplicates | 0.0120 / 0.0113 | 0.0084 / 0.0089 | 0.0076 / 0.0090 | 0.0097 / 0.0098 |
| parameters (M) | 2.323 | 2.950 | 2.950 | 2.950 |

**The judge, against the champion, two seeds pooled (paired scene bootstrap, 2000 draws):**

| arm | verdict | gain in topo F1 | 95 % | seed 0 / 1 | guards broken |
|---|---|---|---|---|---|
| `v2` (base v2 as stored, read beside) | KEEP | +0.0193 | +0.0127 .. +0.0255 | +0.0176 / +0.0210 | none |
| `tracer` | KEEP | +0.0200 | +0.0135 .. +0.0259 | +0.0190 / +0.0210 | none |
| `step` | KEEP | +0.0234 | +0.0167 .. +0.0298 | +0.0247 / +0.0221 | none |

`verdict.json` warns for every arm: "only 22 scenes: a scene bootstrap is too narrow below about 30 scenes". The intervals above, and
those of the diagnostics below, are narrower than they should be; every label that rests on an interval carries that.

- **Question 1, `tracer` against base v2: KEEPS, on each seed and in the mean.** Topo F1 +0.0014 / -0.0000 (mean +0.0007), junction F1
  +0.0114 / +0.0016 (mean +0.0065); the card's lines were -0.010 for either. These are differences of the stored numbers: the judge
  compares with the champion, so there is no interval against base v2. The hypothesis (topo F1 0.80 to 0.81, junction F1 at least 0.54)
  holds on both seeds. The tracer's head learns in base v2's run without a cost to the lanes, as it did on the champion's recipe (E486).
- **Question 2, `step`: CLEARLY BETTER than the champion and NO BETTER THAN BASE V2.** KEEP with a pooled gain of +0.0234 and no guard
  broken, over two seeds: above the card's 0.020. The mean topo F1 0.8058 lies between 0.8017 and 0.8117: against base v2 +0.0071 /
  +0.0010, inside the band 0.010. Its junction F1 stays above the champion's on both seeds (+0.0282 / +0.0139), where E487's fell 0.0175
  below it. Against base v2 it is -0.0060 / -0.0158 (mean -0.0109): on seed 1 and in the mean further below than the 0.010 this card
  allows `tracer` against base v2 (the card sets no such line for `step`; its guards are against the champion).
- **Read together (the card: one seed each, an indication and no verdict):** d = junction F1 of `step` minus `tracer` is **-0.0174 on
  seed 0 and -0.0174 on seed 1**: on either seed between the card's two lines (-0.030 and -0.010), which it calls "not told from one
  seed"; neither FALLS nor DOES NOT FALL. The card has no rule for two seeds, and its zone was made so that a value there cannot be told
  from E481's size (-0.010 over two seeds, the seeds 0.017 apart) or from more. What the numbers show beside that: the difference is in
  precision (0.531 to 0.475, 0.527 to 0.478) while recall rises (0.593 to 0.634, 0.587 to 0.615), the pattern of E481 on the champion's
  recipe. For that the step in the forward reads +0.0057 / +0.0011 topo F1 over `tracer` (mean +0.0034, inside the band): the hypothesis
  ("adds less than E481's +0.014 on this base and costs junction precision") holds. `E487.all_s0` minus `step_s0` is -0.0042 topo F1
  and -0.0457 junction F1, one seed each, from another snapshot: the card names three carriers for it (the turned items, their meeting
  with the step, the seed) and cannot tell which.
- **Predictions against the champion** (a hit within 0.010): `tracer` +0.020, read +0.0200 (+0.0190 / +0.0210): hit. `step` +0.028,
  read +0.0234 (+0.0247 / +0.0221): hit, below the point. The judge's own hit marks use 0.025 for every arm and are not read.
- **Nothing is adopted.** No arm enters `base.json`; whether base v2, with or without the tracer's loss, becomes the champion is the
  owner's open point (HANDOVER).

**The tracer's graph of each run** (`road_eval --decode marks --replay` on the run's `model.pt`, all 873 VAL frames, the problem's scorer
through `road_score` against the delivered graphs of the same seed, the paired scene bootstrap; a diagnostic, no record; kept in
`runs/E489.<run>/tracer_marks2/`):

| | `tracer_s0` | `tracer_s1` | `step_s0` | `step_s1` | E486 s0 / s1 |
|---|---|---|---|---|---|
| **topo F1** | **0.8404** | **0.8404** | 0.8420 | 0.8351 | 0.8426 / 0.8361 |
| topo P / R | 0.858 / 0.823 | 0.857 / 0.824 | 0.858 / 0.826 | 0.852 / 0.819 | |
| **junction F1** | **0.6494** | **0.6404** | 0.6372 | 0.6558 | 0.6406 / 0.6459 |
| junction P / R | 0.630 / 0.671 | 0.626 / 0.655 | 0.614 / 0.663 | 0.628 / 0.686 | 0.614 / 0.669, 0.623 / 0.671 |
| lanes found | 0.818 | 0.819 | 0.822 | 0.814 | 0.820 / 0.812 |
| F1@1.0 | 0.907 | 0.908 | 0.908 | 0.905 | 0.910 / 0.905 |
| heading error (deg) | 7.17 | 7.25 | 7.14 | 7.32 | 7.50 / 7.23 |
| parallel duplicates | 0.0116 | 0.0126 | 0.0113 | 0.0115 | 0.0128 / 0.0127 |
| topo F1 minus the champion's lane graph | +0.056 (+0.043 .. +0.070) | +0.060 (+0.044 .. +0.075) | +0.058 (+0.044 .. +0.073) | +0.054 (+0.038 .. +0.069) | |
| junction F1 minus the champion's | +0.135 (+0.094 .. +0.173) | +0.116 (+0.090 .. +0.144) | +0.122 (+0.090 .. +0.157) | +0.132 (+0.094 .. +0.173) | |
| topo F1 minus base v2's lane graph | +0.039 (+0.029 .. +0.049) | +0.039 (+0.026 .. +0.049) | +0.040 (+0.029 .. +0.050) | +0.033 (+0.019 .. +0.045) | |
| junction F1 minus base v2's | +0.100 (+0.070 .. +0.132) | +0.087 (+0.068 .. +0.108) | +0.088 (+0.058 .. +0.117) | +0.102 (+0.073 .. +0.130) | |
| topo F1 minus the run's own lane graph | +0.037 (+0.026 .. +0.048) | +0.039 (+0.028 .. +0.048) | +0.033 (+0.022 .. +0.043) | +0.032 (+0.022 .. +0.042) | |
| junction F1 minus the run's own | +0.089 (+0.064 .. +0.113) | +0.085 (+0.068 .. +0.103) | +0.094 (+0.061 .. +0.126) | +0.118 (+0.081 .. +0.156) | |
| `road_eval`: all turns found (of 7200) | 0.800 | 0.791 | 0.798 | 0.792 | 0.795 / 0.802 |
| `road_eval`, the car's part: ways / turns found (of 717) | 0.887 / 0.669 | 0.882 / 0.657 | 0.894 / 0.661 | 0.883 / 0.646 | 0.882 / 0.642, 0.887 / 0.674 |

- **By the card's reading the tracer's graph of `tracer` is not different from E486's:** no number is UP (above 0.8526 or 0.6559) and none
  DOWN (below 0.8261 or 0.6306), on either seed. The same holds for `step`'s graph, read beside (its junction F1 on seed 1, 0.65577, is
  0.0001 under the UP line). The six graphs of three kinds of network (E486's two, these four) read topo F1 0.835 to 0.843 and junction
  F1 0.637 to 0.656. What that allows: the wider network and the step in the forward did not move the tracer's graph by 0.010 on two
  seeds; a smaller difference is not excluded. The comparison carries the lean towards E486 that the card names (`LANE_MARKS`' three
  numbers were chosen on TRAIN traces of `E486.tracer_s0`), and `compile`, which E486's runs did not have. E487's graph (0.8311 /
  0.5931, one seed, another snapshot) lies below all four.
- **It stays above every lane graph:** above base v2's by +0.033 to +0.040 topo F1 and +0.087 to +0.102 junction F1, above the
  run's own by +0.032 to +0.039 and +0.085 to +0.118, every interval above zero.

**Time a frame.** `road_eval`'s timing block for all four networks one after the other on the quiet machine (22:19 to 22:29, load 0.8 to
1.1, no other job on the GPU or the CPU but another chat's watcher of one `ps` and one `nvidia-smi` a minute; the graphs of this reading are byte for byte those of the first reading for the three runs that had one):

| ms a frame, median | `tracer_s0` | `tracer_s1` | `step_s0` | `step_s1` | E486 s0 / s1 (another night) |
|---|---|---|---|---|---|
| the lanes alone (eager) | 25.0 | 24.6 | 24.8 | 24.7 | 23.7 / 23.6 |
| the tracer's graph alone, eager | 43.7 | 43.9 | 44.1 | 43.5 | 42.3 / 41.7 |
| the tracer's graph alone, replayed | 41.1 | 40.9 | 41.5 | 40.9 | 37.6 / 40.3 |
| lanes and tracer in one call (eager) | 66.8 | 68.3 | 65.6 | 65.6 | 65.1 / 64.5 |

No arm makes a frame faster, as the card said. The wider networks read about 1 ms more for the lanes, and for the tracer's graph 1.2 to
2.4 ms more eager and 0.6 to 3.9 ms more replayed, than E486's networks did on another night: not a like-for-like comparison (HANDOVER, "Know"). The records' own `cost.ms_median` is a speed
only for `tracer_s1` (22.19 ms, quiet: the one predict step that ran alone; the champion 21.21 and base v2 21.92 ms in E488); the other
three predict steps ran beside the next training (48.4 to 51.7 ms, flagged not quiet).

**Cost.** `stage2` 10,860 to 10,970 s a run (3.02 to 3.05 h; the card guessed 3.0 to 3.5 h), peak GPU 6.66 to 6.73 GB allocated; predict
92 to 125 s, evaluate 97 to 113 s. The judge took 24 minutes (22:32 to 22:56) beside another chat's training.

**What this does not say.** VAL has 22 scenes (the judge's warning above). VAL was read often before, and the tracer's graph of each run was read on it once more here. `compile` is in
both arms and not in `E479.a` or E486: `tracer` against base v2 carries that difference too. `LANE_MARKS`' three numbers were chosen on
TRAIN traces of `E486.tracer_s0`. The differences against base v2 and between the two arms are differences of stored numbers without an
interval of their own. The tracer's graph is a diagnostic until the owner decides that a run may deliver it. TEST is not touched.

**What follows** (this chat's judgements and proposals, not results; the owner decides, HANDOVER):
- If the tracer's graph is to be delivered, `tracer` is a recipe that holds both in one run: base v2's lane score and the tracer's head.
  For the tracer's graph alone this card found no gain from the widths inside its 0.010 lines: E486's narrower networks read the same.
- The close-token step in the forward on this base: +0.003 topo F1 inside the band, junction F1 0.017 below `tracer`'s and below base
  v2's, no difference in the tracer's graph by the card's lines. This chat sees no case for it here, and less motive for a learned layer
  in its place (E485, not started).
- Neither the widths nor the step moved the tracer's graph beyond the card's lines; what limits it is not known. A next reading that
  costs no training: an error budget on stored outputs (the trained tracker on the target maps, the rule on true marks, true seeds);
  then the pixel layer's own fork map as the marks: if it holds, the node stage leaves the read-out.

**Critic of this conclusion** (an independent reader with the card, the verdict, the records and the diagnostics' files, 2026-12-18):
REVISE, all six findings taken in. (1) The headline said the junction F1 "does not fall as E487's did": d reads "not told" by the card,
and `step` is below base v2; now said so. (2) The read-together bullet named E481's size and the turned items as the cause; the card
cannot tell either. (3) "The widths do not reach the tracer's graph" and three lines of "What follows" claimed more than a null inside
0.010 on two seeds allows; reworded, with the lean towards E486 and `compile`. (4) The judge's warning on 22 scenes was missing. (5)
Seven digits and two ranges corrected. (6) The time of the card's seeds line was not said. Checked and found right: the judge's table, the
other entries of both tables and all 24 intervals, the question bullets' differences and predictions, the labels as the card words
them, the time table, the quoted numbers of E486, E487, E481 and E488, the cost, the run order. Not checkable from files: the host's
load during the quiet reading.
