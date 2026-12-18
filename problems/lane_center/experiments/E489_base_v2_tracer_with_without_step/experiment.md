# E489 base v2 with the tracer's loss, with and without the close-token step in the forward (E487's bundle without the turned items)

The card is the json block below: `research check lane_center E489` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** none yet. Written on the morning of 2026-12-18 as the card that E487's card names ("the same bundle without the turned
items is the next card"), with one arm beside it. The owner's words of 2026-12-17 were for the night's runs; this card waits for the owner's start.

```json card
{
 "id": "E489",
 "title": "base v2 with the tracer's loss, with and without the close-token step in the forward (E487's bundle without the turned items)",
 "question": "on VAL: (1) does base v2 (E479.a) keep its score when the tracer's head learns in its run (E486 showed that on the champion's recipe), and is the tracer's graph of that wider network better than E486's? (2) is E487's bundle without the turned items clearly better than the champion E477.forkall (topo F1 at least 0.020 above it, no guard broken) and better than base v2, or does its junction F1 fall as E487's did?",
 "hypothesis": "arm `tracer`: the lane head's graph stays at base v2's level (topo F1 0.80 to 0.81, junction F1 at least 0.54; E486: +0.006 on the champion's recipe, junction F1 up). Arm `step`: the close-token step in the forward adds about +0.014 topo F1 (E481 on the champion's recipe) and costs junction precision (E481: junction F1 -0.010; E487 with it and the turned items: 0.4973 against base v2's 0.5491, precision 0.425 like E481.geo's 0.432). If `step` falls in junction F1 as E487 did, the step is where E487's junctions went; if it does not, the turned items are",
 "prediction": 0.025,
 "kind": "compare",
 "control": "champ",
 "seeds": [0],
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
 "note": "READING, written before the numbers, per arm: CLEARLY BETTER = KEEP with a pooled gain of at least 0.020 and no guard broken, over two seeds; BETTER THAN BASE V2 = pooled topo F1 above 0.8017 by more than 0.010; between 0.8017 and 0.8117 is 'no better than base v2'. Seed 0 of both arms runs first (`tracer` before `step`); seed 1 is added to an arm when its seed 0 reads above 0.8017 with no guard broken. READ TOGETHER, one seed each, an indication and no verdict: `step` minus `tracer` is the close-token step in the forward on this base; E487.all minus `step` is the turned items. `compile` is in both arms and in E487, not in E479.a and E486: a difference to those that this card does not test (one CPU step with compile off is the control's bit for bit, D227; E487 trained normally with it). The tracer's own graph is read beside (road_eval --decode marks, road_score) against E486's 0.8426 / 0.6406 and is not part of the verdict: it is a diagnostic until the owner decides that a run may deliver it. VAL was read often: a gain is a result on frames read before. TEST is not touched"
}
```

## Why these two arms
- E487 (one seed) read topo F1 0.8046 and junction F1 0.4973: no better than base v2 and the junction guard broken. Its card names the same
  bundle without the turned items as the next card: that is the arm `step`.
- E487's junction loss is a loss of precision (0.425; recall 0.599), the pattern of E481's close-token step in the forward on the champion's
  recipe (`E481.geo_s0`: 0.432 and 0.631). If the step is the cause, `step` breaks the guard again and three more hours say little. The arm
  `tracer` leaves the step at the delivery: it is base v2 with the one addition that kept its score in E486, and it answers a question of its
  own: the tracer's graph with its forks on the lane head's nodes (`PLAN_lane_tracer.md`) reads topo F1 0.8426 / 0.8361 and junction F1
  0.6406 / 0.6459 on the E486 networks (the champion's widths); on E487's network it read 0.8311 and 0.5931. What it reads on a base v2
  network without the turned items is not known.

## Validity
- No new code: every setting is one of E479, E481, E486 or E487 (`compile`). The snapshot holds the branch `lane/tracer-iii` as it stands
  (read-out and replay code off by default; the one changed line of the close-token step, `qthin.soft_nms`, gives the same values and
  gradients: `test_replay.flags_as_before`).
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
Two runs of 20,000 compiled steps, batch 8: E487's run of the same widths with the tracer's loss took 3.02 h alone on the machine, so about
**6 h for seed 0 of both arms** and as much again for the second seeds. One training at a time, nothing heavy beside it.
