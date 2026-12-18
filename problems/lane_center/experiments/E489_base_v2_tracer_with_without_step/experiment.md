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
