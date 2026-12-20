# E496 a ceiling for the road-lane exchange: true road tokens, read by the lane tokens in joint attention layers

The card is the json block below: `research check <problem> E496` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Written for the owner, 2026-12-20, chat "Bottom up lane center graph and road graph generation". Not coded, not started.** The owner asked
for a target in which the road level and the lanes exchange information inside the established bottom-up chain (joint self-attention,
`PLAN_road_tokens.md` section 23). E473 built that exchange with a predicted road level and tied. Before it is built again this card asks
the question under it: **if the road tokens were perfect, would the lanes get better by reading them?**

**The arms read the road-level ground truth at prediction time. No arm is a candidate, none may be registered as a champion or a
comparison network.**

```json card
{
 "id": "E496",
 "title": "a ceiling for the road-lane exchange: true road tokens, read by the lane tokens in joint attention layers",
 "question": "on VAL: does the lane wiring of the token head get better when the lane tokens read road tokens made from the true road level, and is it the turns and the lanes per direction that do it, more than the road's position?",
 "hypothesis": "the head picks a successor per token; at a lane end before a crossing it lacks which exit lane belongs to its turn and its place from the left. On stored outputs the true turns with a lane-order convention added 0.07 junction F1, and neither the turns nor the order alone did (PLAN_road_tokens sections 22 and 24). Road tokens that hold turns and lanes per direction, read in joint attention, should let a head trained with them reach a part of that",
 "prediction": 0.03,
 "kind": "measure",
 "seeds": [0, 1],
 "steps": ["tokens", "stage2", "predict", "evaluate"],
 "arms": {
  "blocked": {"set": {"tokens": {"enabled": 1}, "gpu_mb": {"stage2": 8000}, "stage1": {"ident": "E496bp"}, "stage2": {"b_init": null, "train_nodes": 0, "train_pyr": 0, "pixel_weight": 0.0, "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "steps": 12000, "road_truth": "blocked"}},
              "note": "the reference: base v2's B' frozen, a new token head of base v2's widths and context trained live on it, beside true road tokens and two joint layers in which every lane-road pair is blocked"},
  "geom": {"set": {"tokens": {"enabled": 1}, "gpu_mb": {"stage2": 8000}, "stage1": {"ident": "E496bp"}, "stage2": {"b_init": null, "train_nodes": 0, "train_pyr": 0, "pixel_weight": 0.0, "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "steps": 12000, "road_truth": "geom"}},
           "note": "the control for the content: the pairs open, the road tokens hold the true road's place and heading and nothing else"},
  "full": {"set": {"tokens": {"enabled": 1}, "gpu_mb": {"stage2": 8000}, "stage1": {"ident": "E496bp"}, "stage2": {"b_init": null, "train_nodes": 0, "train_pyr": 0, "pixel_weight": 0.0, "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "steps": 12000, "road_truth": "full"}},
           "note": "as geom, and the road tokens also hold the node type, the lanes of that direction, the turns ahead and behind, and which roads lead into which"}
 },
 "rule": {},
 "kill": [{"metric": "nll_s", "after_step": 6000, "above": 0.5}]
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

ar-critic (cards), 2026-12-20: REVISE on the first form (a fourth arm `direct` took the lanes' attributes by the label matching; the head was
trained on a token cache without base v2's pyramid context; base v2's `model.pt` was refused as B'; the gate had no guard and no interval).
This form answers it; it has not been read by a critic again.

## What is read, and what follows (fixed before the start)

A measurement: the judge makes no verdict. The numbers are the graph metrics of the runs' own records, VAL (873 frames, 22 scenes), both
seeds. **Prediction: `full` - `geom`, junction F1, +0.03** (mean of the seeds).

**The gate.** `full` - `geom` meets all of:
1. junction F1 at least +0.03 in both seeds, and the lower 95 % end of a paired scene bootstrap of the mean difference above 0 (2000 draws,
   by hand from the per-frame numbers);
2. topo F1 not lower by more than the problem's band (0.010), junction precision not lower by more than 0.01 (junction F1 alone also rises
   with many wrong links, section 22 (c));
3. `full`'s junction F1 not below base v2's own, seed for seed (0.549 / 0.554).

**Met:** next card, the same exchange with a predicted road level (E473's road branch on base v2). **Not met:** nothing is built on the
exchange; the owner gets the three arms' numbers.

Read beside, not gated: `geom` - `blocked` (what the road's position alone brings), junction recall, forks with every branch delivered, false
forks, F1@1.0, junction F1 near and far from TRAIN (`dist_m` of 10 m and more), the attention share the lane tokens give the road tokens.

**What a pass would not show:** that a predicted road level is good enough (today's road head finds 0.54 of the turns far from TRAIN), that
the gain survives base v2's one-run training, or that the lanes can know their order without help: on stored outputs, the true turns with
lane ends and order taken from the delivered graph gave only +0.022 / +0.025 (section 24, a rule completer). **What a fail would not show:**
that no exchange works with the pyramid trained along (B' is frozen here), or that the same facts would not help as a direct input.

## Design delta

- **R1 / R16:** the arms read ground truth and are no candidates; nothing of a delivered system changes. R16 (the road level changes nothing
  of the lanes) is what a later candidate would attack.
- **R4 (one token set), attacked** in the measurement: a second token set (road nodes) beside the lane tokens, as E473.
- **R6 (one training from random weights), set aside for the measurement:** base v2's B' and pyramid are frozen and only the token head is
  trained, so that six runs cost hours and not days.
- **R10:** widths as base v2 (node token 128, head 128 / 256).
- **No file of the evaluator is edited** (`evaluation/adapter.py`, `EVALUATOR_FILES`): the runs' records stay under today's evaluator hash.

## Plan

Code in a worktree (`lane/true-road-tokens`); every switch off by default, the head then bit for bit today's. `research tests lane_center`
and the new test pass before the merge.

1. **The B' folders:** a named script writes `runs/lane_center/E496bp_s0` / `_s1` from `E479.a_s0` / `_s1`: `model.pt` = {`state`: its
   `b_state`, `args`: its `b_args`}. `tokens`, `stage2` and `predict` then load B' as they load any stored B' (today base v2's `model.pt`
   is refused: its `state` is the token head).
2. **`training/train/jlive_train.py`:** `--road-truth {off,blocked,geom,full}` (in the recipe and the run's args); `--node-d` and
   `--ctx-append` also with `--head-init random` on a stored B' (today they need `--b-init`; `node_d` must equal B''s own, the levels are read
   from the frozen pyramid). The road side's gradient is clipped on its own, so that it cannot shrink the lanes' update (`training/trainer.py`,
   an option that is off by default). `road_truth` joins `configs/base.json` (stage2, null); until then `research check` refuses the card
   for that key.
3. **`net/prep/road_truth.py`** (new; from `GtGenerator.load_road` and, for the lane counts, `load_lane`; **no matching of lane tokens to
   lane GT anywhere**):
   - road nodes: the slots of E473's `net/prep/road_nodes.py` (tag `archive/lane/road-joint`: 4 m cell and travel quarter, at most 256):
     place and heading; a slot with several lines keeps the line with most samples in it;
   - in `full` also: the slot type; the lanes of the direction (the `lane_count` of the nearest lane piece outside a crossing within 6 m
     heading the same way); the turns left / straight / right that leave the road's end and those that enter its start, followed through
     plain meets to the next crossing (turn class by the heading change, as `junction_oracle.py`); a slot on a connection curve carries
     that curve's class; and the pairs "road leads into road" (`conn`).
4. **The model:** E473's `JointLayer`, `jtok.pair_between` and the road side's self layers (`net/model/road_nodes.py`, slim: given nodes, no
   proposal, no road heads, no road loss); order self, joint, self, joint, self. In `full` the road self layers get one learned bias per
   attention head for the pairs "leads into". `blocked` masks the pairs across the sets. All three arms build the same modules.
   `lane_net.build_head` reads `road_truth`; `head_batch` passes the road tensors.
5. **The taught exchange (`geom` and `full`):** for a lane token with road nodes of its travel direction within 6 m (by position and heading
   alone), the share of its cross-attention, among the road keys, on those nodes: loss -log(share), weight 0.1, both joint layers.
6. **The data and the read-out:** `lane_live_data` adds the road tensors per frame; `evaluation/lane_predict.py` passes them in the live dump
   and in `measure_cost`, and the dump's meta says `road_truth`. `lane_tokcache`, `lane_ptok_data` and `lane_dump` stay as they are.
7. **Test `net/tests/test_road_truth.py`:** the builder on a made-up crossing (turn bits, lane counts, a left turn's "leads into");
   `road_truth` off: state dict and outputs of the head are today's; `blocked`: the outputs do not move when the road tokens change, `geom`
   and `full`: they do; `geom` does not move when turns or lane counts change; one step of each arm reaches its new tensors.

**Checked before the start:** `research check lane_center E496`. The builder on 200 TRAIN frames, with stop conditions: slots with more than
one line (stop above 20 %), road nodes without a lane count (stop above 10 %), lane tokens at a lane end before a crossing with no road node of
their direction within 6 m (stop above 10 %). One smoke run of `full`, 200 steps, through `predict` and `evaluate`, that records seconds a
step, GPU peak in training and prediction, and host RAM. The B' folders: the `tokens` step's cache of `E496bp_s0` holds the same tokens as
base v2's own dump on VAL.

**Budget (estimates, not measured at this width):** six trainings of 12000 steps at about 0.35 s a step, a token cache per run (minutes,
about 22 GB of disk in all, 247 GB free): 8 - 10 h of GPU, up to 8 GB of GPU memory. One after another, nothing else on the GPU; the owner's
order of runs comes first (`HANDOVER.md`).

## Conclusion
After the runs: the numbers with split and denominator, the gate's three conditions, what was learned, what follows.
