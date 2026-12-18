# E488 the lane path of a frame replayed as a CUDA graph: the time a frame of the stored networks

The card is the json block below: `research check lane_center E488` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, 2026-12-17 (typed in the chat): "Bitte mache mit dem Research über Nacht mit Fable power weiter. Gib mir ein deutlich
besseres Modell bei weniger Rechenzeit." No training: predict and evaluate of stored networks.

```json card
{
 "id": "E488",
 "title": "the lane path of a frame replayed as a CUDA graph: the time a frame of the stored networks",
 "question": "on a quiet GPU, one frame per forward (the record's protocol, `lane_predict.measure_cost`): how many ms a frame do the champion E477.forkall and base v2 E479.a take when the forward (tokens, head, delivery) is replayed as a CUDA graph, against the same weights run eagerly in the same session? And are the delivered graphs untouched (every number of the evaluate step equal to the source run's)?",
 "hypothesis": "the eager forward is bound by the launch of several hundred small kernels, not by the GPU's work: on a loaded host the replay took 11.5 - 13.2 ms against 40 - 42 ms eager (60 VAL frames, bf16, 2026-12-17). On a quiet GPU the eager path is the records' 22 ms; the replay at most half of it. The outputs are bit for bit the eager ones (asserted on the warm-up frames before the timing), and the dump is written by the unchanged batch path: the scores cannot move",
 "prediction": 0.0,
 "kind": "measure",
 "seeds": [0],
 "arms": {
  "champ": {"from": "E477.forkall", "note": "reference: the champion of D231 as stored (its record's time: eager, as measured then)"},
  "v2": {"from": "E479.a", "note": "reference: base v2 as stored"},
  "champeager": {"set": {"import_weights": "runs/E477.forkall_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "the champion's weights byte for byte, timed eagerly in this session: the like-for-like 'before'"},
  "champreplay": {"set": {"import_weights": "runs/E477.forkall_s{seed}", "replay": 1, "gpu_mb": {"predict": 2000}}, "note": "the same weights, the timed forward replayed as a CUDA graph"},
  "v2eager": {"set": {"import_weights": "runs/E479.a_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "base v2's weights byte for byte, timed eagerly in this session"},
  "v2replay": {"set": {"import_weights": "runs/E479.a_s{seed}", "replay": 1, "gpu_mb": {"predict": 2000}}, "note": "the same weights, the timed forward replayed"}
 },
 "rule": {},
 "kill": [],
 "note": "no training: predict and evaluate of stored networks, NOT beside a training or another chat's tests (times compare only between quiet runs; a run whose cost says quiet = false is run again). READING, written before the numbers: the replay counts as faster when its median ms a frame is below the eager arm's of the same weights by more than the spread between the two eager arms and their source records; 'at most half' is the hypothesis. The evaluate numbers of an eager and a replayed arm must equal their source run's to the last digit: any difference is a fault of this card's code, not a result. A measure: a reading, never a verdict, and no change of the champion. TEST is not touched"
}
```

## What is replayed
- `net/model/lane_replay.py`: the forward of one frame (`LaneNet.tokens`, the token head, `LaneNet.delivered`: the path `measure_cost` times) is
  captured once as a CUDA graph and launched again by one call per frame. The kernels and their order are the eager ones.
- One line of the close-token step had to change for a capture (`qthin.soft_nms` picked its split and merge flag by an index list, which is made on the
  host and copied over): `torch.maximum` of the two columns gives the same values and gradients, ties included (`test_replay.flags_as_before`).
- Off by default (`"replay": null` in `training/configs/base.json`). The dump that the evaluator reads is written by the batch path as before; the
  replay only stands in the timed loop.

## Validity
- `net/tests/test_replay.py`: for E477.forkall, E479.a, E481.geo and E486.tracer (seed 0, 10 - 12 VAL frames each, bf16 and float32) every output
  tensor of the replayed path equals the eager one bit for bit; another frame gives another output, the same frame the same.
- `lane_predict.measure_cost` asserts the same on its warm-up frames in every run of this card before it times, and writes `replay` and
  `replay_checked` into the cost.
- The evaluator hash 28e6878b464e is unchanged (`test_evaluator_hash`); `lane_cost.py` reads `ms`, `peak_MB`, `params_M` and `quiet` as before.

## What this card does not say
- Nothing about quality: the weights are stored ones. The numbers of the evaluate step are a check, not a result.
- Nothing about a batch of frames or about another GPU; the peak memory of a replay holds the graph's private pool and is reported as measured.
- The tracer's read-out has its own replay (`lane_replay.Roads`) and its own timing (`road_eval`, a diagnostic); it is not part of this card.

## Cost
Four runs of predict and evaluate, about 4 minutes each on the quiet GPU; no training.

## Conclusion
2026-12-18, judged with `research judge lane_center E488 --write` (the records commit `33ad4ed6`): **DONE, a measure.** Four runs, each alone on
the GPU, 02:22 to 02:35; every cost says QUIET (host load 0.9 to 1.4 against a limit of 3.0, GPU idle before and after).

| ms a frame, median (p90); VAL, 873 frames, one frame per forward | eager | replayed | |
|---|---|---|---|
| champion `E477.forkall` (seed 0's weights) | 21.21 (27.66) | **11.49** (11.58) | -9.71 ms: 54 % of the eager time |
| base v2 `E479.a` (seed 0's weights) | 21.92 (24.01) | **13.28** (13.37) | -8.64 ms: 61 % |
| peak memory of the timed forward (MB), champion / base v2 | 94.4 / 139.7 | 55.8 / 61.8 | |

- **Faster, by the reading written before the numbers.** The spread it is held against is 1.5 ms: the two eager arms (21.21, 21.92) and the
  quiet source records (22.07 `E477.forkall_s1`, 22.69 `E479.a_s1`; seed 0's source records were not taken on a quiet host: 26.62 and 43.49).
  The replay lies 8.6 to 9.7 ms below the eager arm of the same weights.
- **The hypothesis "at most half" is missed:** 54 % and 61 %. The loaded-host figures it came from (11.5 to 13.2 ms against 40 to 42 ms)
  overstated the gain: the replayed time is the same on a loaded and on a quiet host, the eager time is not.
- **The delivered graphs are untouched.** Every number of the evaluate step of all four arms equals its source run's to the last digit (the
  numbers of the record, the score and the per-scene numbers; evaluator 28e6878b464e), and each replayed run asserted its outputs bit for
  bit against the eager ones on its 20 warm-up frames before it timed (`replay_checked` 20 in the dump's cost).
- The tail goes with the launches: p90 27.7 to 11.6 ms and 24.0 to 13.4 ms.

**What it gives.** The same network at about half the time, with no retraining and no change of a score. Put beside the stored quality: base
v2 replayed takes 13.3 ms a frame and scores topo F1 0.8017 / 0.8017 and junction F1 0.549 / 0.554 (seeds 0 / 1); the champion as recorded
takes 21.2 to 22.1 ms and scores 0.7841 / 0.7807 and 0.515 / 0.524. That sentence compares two things at once (the network and the way it
is run); like for like the champion replayed takes 11.5 ms.

**Not said.** One seed's weights per network were timed. Nothing about a batch of frames, another GPU, or the tracer's read-out (its own
replay and timing: `PLAN_lane_tracer.md`). No champion changes and `"replay"` stays `null` in `base.json`: whether a record's time is taken
replayed from now on is the owner's decision (the time of every earlier record is eager).
