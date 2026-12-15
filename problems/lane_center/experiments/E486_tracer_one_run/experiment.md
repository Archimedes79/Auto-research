# E486 the lane tracer's head in the champion's one run: its loss trains the pyramid too

The card is the json block below: `research check lane_center E486` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, 2026-12-14, "Mach mal weiter mit Research" (typed in the chat); the step is the open item of `PLAN_lane_tracer.md`
("the tracer's loss inside the one training run").

```json card
{
 "id": "E486",
 "title": "the lane tracer's head in the champion's one run: its loss trains the pyramid too",
 "question": "on VAL: does the champion's one run keep its own score (topo F1, no guard broken) when the lane tracer's head learns in it, its loss reaching the pyramid?",
 "hypothesis": "a guess, not shown by a measurement yet: the champion's pyramid was never asked for the forks and entries of lane pieces, so a head that only reads it frozen stays behind on junctions (junction F1 0.42 / 0.41 against the champion's 0.515 / 0.524). Learned in one run, the pyramid carries them; the lane head shares the pyramid and keeps its score, the added targets being lines and forks it needs too. The risk is the opposite: the second task takes capacity (or clipped gradient) from the lane head",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E477.forkall", "note": "the control: the champion of D231 as stored"},
  "tracer": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "deliver_layers": "skipgap", "tracer_weight": 1.0, "tracer_start": 6000, "tracer_ramp": 2000, "tracer_ego": 0.15}, "gpu_mb": {"stage2": 10000, "predict": 2000}},
             "note": "the champion's recipe plus one thing: the road head on the lane pieces, levels 1 and 2 m (as lane_tracer_s0), on the pyramid of the training step; its pixel loss from step 1, the tracker's loss from step 6000; weight 1.0, no tuning"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}, {"metric": "gt_cov", "after_step": 8000, "below": 0.87}, {"metric": "n_valid", "after_step": 12000, "below": 150}],
 "note": "READING OF THE VERDICT (on the lane head's graph, the run's prediction): KEPT = the judge says TIE or KEEP, no guard is broken and the lower bound of the pooled gain is above -0.010; REFUTED = CUT, a broken guard or a kill; anything else = not shown (no new seeds without the owner). KEPT adopts nothing: whether the champion changes, and whether the tracer's graph is ever delivered, is the owner's. The tracer's graph is NOT part of the verdict: it is read on the side (road_eval + road_score on each run's model.pt), beside lane_tracer_s0 / s1 (head on the frozen champion: topo F1 0.8243 / 0.8215, junction F1 0.421 / 0.408; champion 0.7841 / 0.7807 and 0.515 / 0.524). VAL was read often: a gain is a result on frames read before. The kill levels are E481's"
}
```

## Why
- The tracer reads better than the champion on the problem's score, both seeds (topo F1 +0.040), and fails only on junctions (F1 -0.09 to -0.12
  against a guard of 0.01). Its head was trained on a frozen champion. (The junction F1 of 0.57 on TRAIN in PLAN_lane_tracer.md is scored
  against the lane pieces, the 0.41 on VAL against the score GT: the two do not say how much is generalisation.)
- R1 (end to end): a head that only reads a frozen network is not part of the one training run.

## Readings beside the verdict (diagnostics, no record)
| reading | from | what it says |
|---|---|---|
| the tracer's junction F1 and topo F1 of each run, with the interval against the champion | `road_eval`, `road_score` | against `lane_tracer_s0` / `s1` (0.421 / 0.408, 0.8243 / 0.8215): better only if above by more than 0.02 on both seeds |
| the same against the champion | `road_score` | within 0.01 of the champion's junction F1: only then could the tracer's graph be thought of as the delivered one |
| the clean test of the hypothesis: the probe's head trained again (`road_train`, the settings of `lane_tracer_s0`) on the frozen networks of the tracer arm | `road_train`, `road_score` | the pyramid is then the only difference to `lane_tracer_s0` / `s1` |
| `clip_pyr`, `gn_pyr`, `gn_tracer` in the log, beside the champion's `clip_pyr` / `gn_pyr` | logs | whether the tracer's gradient shrinks the lane losses' step on the pyramid (its clip group is the pyramid's) |

The joint head and the frozen-head probe differ in more than the pyramid (20,000 steps at batch 8 against 18,500 at 16, 14,000 against
12,500 steps with the tracker, the champion's learning rate 1e-3 against 1.5e-3 / 1.2e-3 / 6e-4; the decode's `part` and `stub` were chosen on
the probe's TRAIN traces). So a joint head that reads no better is **not shown**, not refuted, unless the clean test says the same.

## Design delta
R16 says that the second output "changes nothing of the lanes". In this arm it does: the lane tracer's head (the road head on the lane pieces,
levels 1 and 2 m) trains in the one run and its loss trains the pyramid the lanes read. The lanes' own output is still the champion's chain.
R1: the tracer's graph is not delivered; its read-out (seeds, second pass, joining, placing of forks, stubs) is the hand-written part that would
be an end-to-end gap if it were. R16's text changes only if the arm is taken over, which is the owner's.

## Plan
Code (default off, `stage2.tracer_weight` null): `training/train/jlive_tracer.py` (the head, its schedule and loss), `jlive_train` (option, group with
its own clip, loss, export with `road_state` as `road_train` writes it), `lane_live_data` (targets per frame), `road_targets.frame_targets`;
tests `net/tests/test_jlive_tracer.py` and `tracer_run` in `net/tests/test_jlive_train.py`. Before the start: one CPU step with the tracer off
against the control's code (`b5c0c6881b`), bit for bit (the check of D227, `temp/e486_parity/step.py`), and ~20 steps timed on a free GPU (D189),
with the peak memory against `gpu_mb`.
CPU step, done 2026-12-14: loss 2.7199552059173584 on both, 39 logged numbers and 175 gradients bit for bit the same (`PARITY`).
GPU probe, done 2026-12-15 (120 steps, the champion's recipe with the tracer, the tracker's loss from step 20, scratch run): 0.80 s/step over steps
11 to 50, 0.94 to 0.97 s/step at the full roll-out (the champion: 0.78); peak allocated 6.96 GB, reserved 8.76 GB, about 8.5 GB of the card by
`nvidia-smi` (the champion: 6.92 / 9.46 GB); the tracer's loss reaches the pyramid (gradient norm 2.05 at step 4). So `gpu_mb` 10000 as the
champion's (an idle card has 11.1 GB free: a larger claim waits forever).
Budget: about 2 x 5.3 h GPU, one seed after the other.

## Conclusion
2026-12-15, judged with `research judge lane_center E486 --write` (the records commit `311e91d6`): **TIE, which the card's reading calls KEPT.**
Both seeds ran 20,000 steps without a kill, a rollback or a failure (about 3.8 h a seed, 7.5 h for both).

| VAL, 22 scenes, the lane head's graph | champion | with the tracer | |
|---|---|---|---|
| topo F1, both seeds pooled | 0.7824 | 0.7882 | +0.0058, interval +0.0014 .. +0.0096; seed 0 +0.0053, seed 1 +0.0063 |
| junction F1 (guard) | 0.5194 | 0.5413 | no guard broken; F1@1.0, lanes found, duplicates, vertical error all as good or better |

The prediction 0.0 was hit. The lane head keeps its score when the tracer's head learns in the one run; the +0.006 lies inside the band 0.01,
so it is no gain. Cost on the pyramid: its gradient norm is about twice the champion's (`gn_pyr` 5.6 / 3.6 against 2.5 / 2.4 over steps 12000 to
20000, seed 0 / 1) and the joint clip at 3.0 bites more (`clip_pyr` 0.79 / 0.87 against 0.97 / 0.98); the lane losses at the end are the same
or lower (`curve` 0.215 / 0.208 against 0.230 / 0.236).

**Side reading, the tracer's graph** (`road_eval` on each run's `model.pt`, all 873 VAL frames, the problem's scorer, `road_score`; the
champion's lane graph of the same seed, and the frozen-head probe `lane_tracer_s<seed>` with stub 12):

| | topo F1 s0 / s1 | junction F1 s0 / s1 |
|---|---|---|
| champion's lane graph | 0.7841 / 0.7807 | 0.5149 / 0.5240 |
| probe on the frozen champion | 0.8243 / 0.8215 | 0.4211 / 0.4076 |
| **head learned in the one run** | **0.8383 / 0.8321** | **0.4350 / 0.4250** |
| against the champion | +0.054 [+0.042, +0.066] / +0.051 [+0.034, +0.067] | -0.080 [-0.135, -0.025] / -0.099 [-0.138, -0.062] |
| against the probe | +0.014 / +0.011 | +0.014 / +0.017 |

By the readings laid down before the start: the joint head reads a little better than the probe on both seeds, but under the bar of 0.02 on
both measures, so "better than the probe" is **not shown**; and the junction F1 stays 0.08 / 0.10 behind the champion's (guard 0.01), so the
tracer's graph is no replacement for the lane head's. The clean test (the probe head trained again on the frozen tracer-arm networks) was not
run: the probe took about 4.6 h on a shared GPU, and nothing waits on it yet.

What this says, and what not: if the pyramid had been missing the forks and entries of the lane pieces, asking for them should have closed
more than 0.014 / 0.017 of a gap of 0.09 / 0.12, so most of the junction gap is not the pyramid's information (one recipe, two seeds; the
clean test would confirm it). The tracer's surplus of junctions (11.6 a frame against 7.6 true, TRAIN, `PLAN_lane_tracer.md`) sits in the
hand-written read-out, which this run did not touch. Nothing is adopted: `stage2.tracer_weight` stays off in `base.json`; taking it into the
champion, delivering the tracer's graph, or working on the junctions of the read-out is the owner's call.
