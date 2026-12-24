# E503 The memory network as it would be delivered, against the champion

The card is the json block below: `research check lane_center E503` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** D242, the owner, 2026-12-24 (typed in the master chat): "Yes, prepare it". No training: predict and evaluate of stored networks.

```json card
{
 "id": "E503",
 "title": "The memory network as it would be delivered (carried state, start rule, open-end layer) against the champion, scored and timed in one session",
 "question": "on VAL: is E499.carried (base v2 with the tracer's loss and the carried state), delivered with E490's open-end layer and with the start rule (a place without a past reads the present frame as its first look), better than the champion E477.forkall by the problem's rule on both seeds, and what does a frame of it cost on the quiet machine, the state's own step inside the clock?",
 "hypothesis": "the parts were read before: the carried state topo F1 0.8277 / 0.8251 against 0.8031 / 0.8017 of the same network without it (E499), its gain the past's (E500); the open-end layer junction F1 +0.05 at the same topo F1 (E490 on base v2). State and layer were read together on E499.carried by a diagnostic (`E501 probe/read_memory_s0.txt`, `_s1.txt`): topo F1 0.8277 / 0.8253, junction F1 0.6601 / 0.6501; both act on the same links, so only that reading of the two together counts. The start rule was read alone (`E499 probe/start_s0_half.txt`, half of the frames, and `start_s1.txt`): over all frames +0.001 or less; by the state's age at 2 to 5 keyframes -0.0045 (-0.0100 .. -0.0004) on seed 1 and +0.0013 on seed 0, at 6 and more within 0.0005; an empty state then reads like the network without a memory. Only the start rule on top of the layer is unread. Expected: topo F1 about 0.827 and junction F1 about 0.655 against the champion's 0.7841 / 0.7807 and 0.5149 / 0.5240",
 "prediction": 0.043,
 "kind": "compare",
 "control": "champ",
 "seeds": [
  0,
  1
 ],
 "arms": {
  "champ": {
   "set": {
    "import_weights": "runs/E477.forkall_s{seed}",
    "replay": 1,
    "gpu_mb": {
     "predict": 2000
    }
   },
   "note": "the control: the champion's weights byte for byte, predicted, scored and timed again on this code"
  },
  "memory": {
   "set": {
    "import_weights": "runs/e503_memory_s{seed}",
    "replay": 1,
    "gpu_mb": {
     "predict": 2000
    }
   },
   "note": "the candidate: E499.carried's weights byte for byte; its args name the open-end layer (`deliver_layers` skipgapends), its b_args the read with the start rule; written by `probe/deliver.py`"
  },
  "plain": {
   "set": {
    "import_weights": "runs/E499.carried_s{seed}",
    "replay": 1,
    "gpu_mb": {
     "predict": 2000
    }
   },
   "note": "the same weights as E499 delivered them, without the layer and the start rule. Its clock holds the start rule all the same (`carried.advance` always applies it), so `memory` minus `plain` in ms is the layer alone"
  },
  "start": {
   "set": {
    "import_weights": "runs/e503_start_s{seed}",
    "replay": 1,
    "gpu_mb": {
     "predict": 2000
    }
   },
   "note": "E499.carried's weights with the start rule alone (`probe/deliver.py ... start`): `start` against `plain` = the rule, `memory` against `start` = the layer"
  }
 },
 "rule": {
  "max_seed_spread": 0.01
 },
 "kill": [],
 "note": "No training. ORDER: one run at a time (`research start lane_center E503 --arms A --seeds S`), the next only when the one before is evaluated and the 1-minute load is below 1.5; champ, memory, plain, start on seed 0, then the same on seed 1; nothing else on the machine, the GPU free. READING, written before the numbers. (1) `memory` against `champ`, the judge's rule (topo F1 pooled at least 0.010 higher with its interval above 0, no guard broken): KEEP is needed on this card, whatever the parts said. (2) `memory` against `plain` (`research compare`): the delivery must cost nothing: topo F1 at most 0.003 lower and junction F1 at least 0.025 higher on each seed; if not, `start` says which of the two parts costs, and the owner is asked. (3) `memory` against `champ` by the state's age (0-1, 2-5, 6 and more keyframes), reported without a bar. TIME. A session counts when the four runs of `champ` and `memory` say quiet = true AND `champ` reads 11.5 +- 1.0 ms on both seeds (E488: 11.49; a quiet flag alone does not make a time, E488). The first session that counts is the one used. Otherwise `champ` and `memory` are timed again, both seeds together, as a new card; every session's numbers are reported, none is dropped. NO SURPRISE = the median ms a frame of `memory`, the state's step included, is at most 16.2 on each seed (this card's own line, the time of the champion of v1; it is not a bar of R4). Reported beside it, and first in the message to the owner: `memory` minus `champ`, both replayed in this session, never against the eager 21.2; the p90 of both; `state_ms`. Expected 14 to 15.5: base v2 13.3 replayed (E488), the layer +1.6 to +1.8 eager on base v2 (E490; replayed not measured, probably less), the state's step not measured on a quiet machine. So the network is expected to be about 3 ms a frame SLOWER than the champion. Outside the clock in all arms: the camera-radar features (about 0.4 s a frame), the copy to the GPU, the read-out into a graph on the host; outside it for the networks with the state alone: the source of the car's motion. The budget of a composed base (at most 2.0 ms above the champion, `tools/take_over.py`) will probably be missed; it is information (D230) and is told to the owner with the numbers. THEN (D242): `ar-critic`'s champion review of `memory`, and `research adopt` only on KEEP, accept and no surprise. TEST is not touched"
}
```

## The network
Three parts, each measured before; nothing here is trained.
- **The weights**: E499.carried, seeds 0 and 1 (one run from random weights each: base v2, the tracer's loss, the carried state read by one zero-initialised convolution at the 1 m stem).
- **The open-end layer** (E490, `jtoken.open_ends`): a short open end beside a chain is cut softly. Its settings are E490's; the delivery that holds it is `jtoken.DELIVER_LAYERS["skipgapends"]`.
- **The start rule** (`net/prep/carried.py`, `first_look`): where the state has no past (the first frame of a drive, the strip that has just come into the window), the network reads the present
  frame's own features with the weight of one look. `b_args["carried"]` names this read (`carried_v1_g90_look`); a training reads the stored states as they are, and `jlive_train.export` writes the
  delivered name, as it writes the delivery layers.

`probe/deliver.py` writes `runs/e503_memory_s<seed>/model.pt` (and `e503_start_s<seed>`: the start rule alone) from E499.carried_s<seed>: the names added, every tensor the same (checked after reading
it back). sha256 of the four files: e503_memory_s0 `c57a464e34436160`, e503_memory_s1 `7e640e267776fd71`, e503_start_s0 `82b0da15e995738b`, e503_start_s1 `c34bbd8cd477ecdd`.

## Before the start
- The code is the merged one (D242: merged first, then timed).
- `research judge lane_center E499 --write` and the same for E500: both verdicts are in git (the delta of R2 cites them, `plain` is checked against E499's records).
- `test_replay` passed on `e503_memory_s0` (the live step gives the stored states, the clock holds the step: its calls are counted), its output kept in `probe/`.

## Validity (before any verdict is used)
- `champ` gives E477.forkall's numbers and `plain` E499.carried's, every `graph.*` number to the last digit (the dump is written by the batch path; the replay stands only in the timed loop; the
  `cost.*` numbers differ by design, the source runs were timed eager). Any difference is a fault of this branch's code, not a result.
- `memory` lies within 0.003 topo F1 and 0.010 junction F1 of what the diagnostic read: 0.8277 / 0.8253 and 0.6601 / 0.6501. Otherwise the delivery is not the one that was read: stop and find why.
- The dump's meta names the read the frames came with (`carried`): `carried_v1_g90_look` for `memory` and `start`, `carried_v1_g90` for `plain`, none for `champ`; the predict step refuses a mismatch.
- Every run: `replay_checked` 20, the same GPU state; the four runs of `champ` and `memory`: `quiet` true; the cost of `memory`, `start` and `plain` holds `state_ms`. `state_ms` and `replay_checked` are not in `result.json`, only in the
  dump's meta `cost`: they are copied into the Conclusion.

## Design delta (on KEEP, with the adoption)
- **R1**: two more fixed steps at the delivery, both named: the open-end layer (soft, E490) and the start rule (a hard switch on the state's weight, W <= 0.05). No training sees either; the gradient ends at
  the state, which has no parameter.
- **R2**: "One frame and one radar scan per step; the past only as a recursive state at feature level: the champion carries one (E499: the running mean of the earlier frames' features per place, moved with
  the car, about 5 s long, no parameter; one convolution reads it at the 1 m stem)". Reason: D90, D91; E499, E500 (the gain is the past's, not the entrance's), E503. Tried before without a
  gain: E354, E368, E387.
- **R3**: the ms of this card, replay against replay.
- **R6**, delivery: the soft output layers of D222 and the open-end layer (E490); the start rule; all trained without them.
- **R6**, training, and the row "Losses (training)": the one run also carries the lane tracer's loss (`tracer_weight` 1, from step 6000, ramp 2000, `tracer_ego` 0.15; E489: it keeps base v2's score). Its
  head is in the model file and not in the delivered path; the traced lines are no output of the champion.
- **R7**: one more hand-set value of the layer (`flag` 0.5, chosen on TRAIN, E490). The start rule's weight (0.1 = one look) was fixed after a reading on half of seed 0's VAL frames.
- **R10**: the node token and the token head are 128 wide, the head reads the 4 m and 8 m maps (base v2, D228, E479).
- "Not in the chain": the past state goes from that sentence; module 4b holds three layers; the chain's text and the drawing name the state and its start rule.
- The owner is told of the start rule and of the ms against the replayed champion before `adopt` (D242's "Said before it" names the memory and the layer; the rule is the master chat's reading).

## Recipe (what a run of the base config needs instead of the import)
E499.carried's settings with the new delivery; `replay` is set back, because the arms' `replay` 1 would otherwise enter the base config (how a record is timed is the owner's to decide, E488):

    --recipe '{"replay": null, "stage2": {"node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgapends", "tracer_weight": 1.0, "tracer_start": 6000,
               "tracer_ramp": 2000, "tracer_ego": 0.15, "compile": 1, "carried": 1}}'

The run also needs the stored states (`python -P -m lane_center.net.prep.carried build`), which no step of `problem.json` makes. They hold no TEST row, so a TEST check of this champion first needs them built.

## Conclusion
