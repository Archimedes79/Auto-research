# E503 The memory network as it would be delivered, against the champion

The card is the json block below: `research check lane_center E503` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** D242, the owner, 2026-12-24 (typed in the master chat): "Yes, prepare it". No training: predict and evaluate of stored networks.

```json card
{
 "id": "E503",
 "title": "The memory network as it would be delivered (carried state, start rule, open-end layer) against the champion, scored and timed in one session",
 "question": "on VAL: is E499.carried (base v2 with the tracer's loss and the carried state), delivered with E490's open-end layer and with the start rule (a place without a past reads the present frame as its first look), better than the champion E477.forkall by the problem's rule on both seeds, and what does a frame of it cost on the quiet machine, the state's own step inside the clock?",
 "hypothesis": "the parts were read one by one: the carried state topo F1 0.8277 / 0.8251 against 0.8031 / 0.8017 of the same network without it (E499), its gain the past's (E500); the open-end layer junction F1 +0.05 at the same topo F1 (E490 on base v2; on E499.carried a diagnostic of E502: 0.6601 / 0.6501); the start rule nothing on the frames with a past, and an empty state then reads like the network without a memory (E499's card, no record). None of the three touches the same frames or links as another, so the sum is expected: topo F1 about 0.825, junction F1 about 0.65, against the champion's 0.7841 / 0.7807 and 0.5149 / 0.5240",
 "prediction": 0.043,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "arms": {
  "champ": {"set": {"import_weights": "runs/E477.forkall_s{seed}", "replay": 1, "gpu_mb": {"predict": 2000}}, "note": "the control: the champion's weights byte for byte, predicted, scored and timed again on this code"},
  "memory": {"set": {"import_weights": "runs/e503_memory_s{seed}", "replay": 1, "gpu_mb": {"predict": 2000}}, "note": "the candidate: E499.carried's weights byte for byte; its args name the open-end layer (`deliver_layers` skipgapends), its b_args the read with the start rule"},
  "plain": {"set": {"import_weights": "runs/E499.carried_s{seed}", "replay": 1, "gpu_mb": {"predict": 2000}}, "note": "the same weights as E499 delivered them, without the layer and the start rule: what the two add"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [],
 "note": "No training. READING, written before the numbers. `memory` against `champ`, the judge's rule (topo F1 pooled at least 0.010 higher with its interval above 0, no guard broken): KEEP is needed on this card, whatever the parts said. `memory` against `plain` (`research compare`): the two delivery parts must cost nothing: topo F1 at most 0.003 lower and junction F1 at least 0.025 higher on each seed; if not, the part that costs is named and the owner is asked. TIME, read only from runs whose cost says quiet = true, all six predicted in one session: a run that is not quiet is made again as a run of its own with the same settings, never repaired. The time is NO SURPRISE when the median ms a frame of `memory`, its state's step included, is at most 16.2 (R4's bar for the whole path) on each seed; expected about 15: base v2 13.3 (E488, quiet), the layer about 1.2 (E490, not quiet), the state's step below 0.5 (not measured). The budget of a composed base (at most 2.0 ms above the champion, `tools/take_over.py`) will probably be missed; it is information (D230) and is told to the owner with the numbers. THEN (D242): `ar-critic`'s champion review of `memory`, and `research adopt` only on KEEP, accept and no surprise. TEST is not touched"
}
```

## The network
Three parts, each measured before on its own; nothing here is trained.
- **The weights**: E499.carried, seeds 0 and 1 (one run from random weights each: base v2, the tracer's loss, the carried state read by one zero-initialised convolution at the 1 m stem).
- **The open-end layer** (E490, `jtoken.open_ends`): a short open end beside a chain is cut softly. Its settings are E490's; the delivery that holds it is `jtoken.DELIVER_LAYERS["skipgapends"]`.
- **The start rule** (`net/prep/carried.py`, `first_look`): where the state has no past (the first frame of a drive, the strip that has just come into the window), the network reads the present
  frame's own features with the weight of one look. `b_args["carried"]` names this read (`carried_v1_g90_look`); a training reads the stored states as they are, and `jlive_train.export` writes the
  delivered name, as it writes the delivery layers.

`probe/deliver.py` writes `runs/e503_memory_s<seed>/model.pt` from E499.carried_s<seed>: the two names added, every tensor the same (checked after reading it back).

## Validity (before any verdict is used)
- `champ` gives E477.forkall's numbers and `plain` E499.carried's, to the last digit (the dump is written by the batch path; the replay stands only in the timed loop). Any difference is a fault of
  this branch's code, not a result.
- Every run: `replay_checked` 20, `quiet` true, the same GPU state; the cost of `memory` and `plain` holds `state_ms`.

## Design delta (on KEEP, with the adoption)
- **R2**: "One frame and one radar scan per step; the past only as a recursive state at feature level: the champion carries one (E499: the running mean of the earlier frames' features per place, moved with
  the car, about 5 s long, no parameter; one convolution reads it at the 1 m stem)". Reason: D90, D91; E499 (KEEP on two seeds), E500 (the gain is the past's, not the entrance's), E503. Tried before without a
  gain: E354, E368, E387.
- "Not in the chain": the past state goes from that sentence; the chain's text and the drawing name the state and its start rule.
- **R6**, delivery: the soft output layers of D222 and the open-end layer (E490); the start rule; all trained without them.

## Recipe (what a run of the base config needs instead of the import)
E499.carried's settings with the new delivery: `stage2` node_d 128, head_d 128, head_ffn 256, ctx_append "4,8", deliver_layers "skipgapends", tracer_weight 1.0, tracer_start 6000, tracer_ramp 2000,
tracer_ego 0.15, compile 1, carried 1.

## Conclusion
