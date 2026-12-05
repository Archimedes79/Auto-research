# E473 road graph beside the lane graph with two joint attention layers: cross-talk open against blocked

The card is the json block below: `research check <problem> E473` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Prepared on the owner's order of 2026-12-05 in the chat "Spurmitte Experiments II" ("Yes, prepare it", to: prepare this as code and an
experiment card without starting any training), with their later wish of the same night: "self, joint, self, joint, self". Not started; the start
is not covered by that order.**

```json card
{
 "id": "E473",
 "title": "road graph beside the lane graph with two joint attention layers: cross-talk open against blocked",
 "question": "on VAL: when road-level nodes and lane nodes read each other in two joint attention layers of one network trained in one run from random weights, what changes for the lane graph (and, read beside the verdict, for the road graph) against the same network with those cross pairs blocked?",
 "hypothesis": "the road graph gains: lane nodes are dense, precise and lie along the road, which the road link head lacks (it sees only the two end nodes). The lanes gain little: the road level as a link filter had no headroom (E458 G0) and a 4 m context without road labels was a tie (E463, +0.005)",
 "prediction": 0.003,
 "kind": "compare",
 "control": "blocked",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "blocked": {"set": {"stage2": {"head_d": 96, "head_ffn": 192, "road_nodes": 1, "road_cross": "blocked", "road_joint": 2, "road_nodes_weight": 1.0, "compile": 1}},
              "note": "the control: the champion's one run at token width 96 plus the road branch and the two joint layers, every lane-road pair blocked: the lane side has five self-attention layers instead of three, the road side stands alone"},
  "open": {"set": {"stage2": {"head_d": 96, "head_ffn": 192, "road_nodes": 1, "road_cross": "open", "road_joint": 2, "road_nodes_weight": 1.0, "compile": 1}},
           "note": "the same network, weights and recipe; the joint layers see all pairs. The road queries read the lane keys and values detached"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}]
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

**Width (the owner, 2026-12-05: "use a feature vector of 96 instead of 64"), read as the token width of both token sets** in every attention
layer (`head_d` 96, `head_ffn` 192, 4 heads). The node token that comes out of B''s node head stays 64 (`node_d` unchanged). The settings are
those of the branch `lane/w128` (the chat "Spurmitte Experiments III", E469's changes ported onto main), on which this branch sits.
**Speed (the owner, same message: "accelerate the training"):** both arms run with `compile` 1 (3d63cf1e of the chat "Experiments III", default off):
torch.compile on the pyramid, the node head, the self-attention layers (here also the road branch's own; not the joint layers) and the losses'
element-by-element chains, and expandable GPU segments. On the champion their probes of 2026-12-05 (E475's Plan) give 604 / 580 ms a step plain
and 481 ms compiled (compiled on the parted GT), 8.0 against 5.4 GiB reserved; a compiled run differs from a plain one as another seed would. Not yet
timed on this network (Plan, point 11).

**Ground truth and champion reference: open, the owner's question** (stored GT as the champion, or the parted GT). With the parted GT both arms also
set `gt_splits` "parting", and the champion trained on it (`E475.champ`, the chat "Experiments III") is read beside as a reference arm.

## Design delta
- **R10 (heads keep 64 channels), attacked by the owner's word:** token width 96. Both arms have it, so open against blocked does not test it.
- **R4 (one token set), attacked:** two token sets (512 lane nodes, 256 road nodes). Each has its own self-attention; two joint attention layers see
  both, with own weights per set. The lane wiring (successor softmax with the none slot, node types) stays within the lane set; the road links stay
  within the road set.
- **R16 (the road output changes nothing of the lanes), attacked in arm `open`:** the lane nodes read road nodes. In both arms the road loss
  reaches no lane weight, no pyramid weight and no node-head weight: the road branch reads the pyramid detached, and road queries read lane keys and
  values detached.
- **R1:** no new step in the lane path. The road graph is delivered by two thresholds (existence, link), no hand-written decode.
- **R3:** more parameters and about 2.75 times the node pairs in the token head; time and memory are measured, not predicted.
- R6 (one run from random weights) holds for both arms.

## Plan
**Data flow (token head, `road_joint` 2):** lane embedding -> lane self 1 -> (first lane type read, as today) -> joint 1 -> lane self 2 -> joint 2
-> lane self 3 -> the head's outputs as today. Road side in step with it: road proposal -> road self 1 -> joint 1 -> road self 2 -> joint 2 -> road
self 3 -> road link head and road type head. `road_joint` 1 = only joint 1; 0 = no joint layer.

**Width:** d below = `head_d` (96 in this card), the feed-forward size = `head_ffn` (192), for the lane layers, the road layers, both halves of
the joint layers and the road proposal's cell context. The code must work for any d divisible by 4.

**The tested reference for the road side** is the probe `/mnt/c/Auto-research/temp/road_tokens_probe_2026-12-04/slots2.py` (outside git, read
only; it may still be running: never edit it): slot targets, the "two nodes further" targets, the loss with the extra nodes, the road measures.
Take its definitions over; where this plan differs, the plan counts.

1. **`net/prep/road_nodes.py`** (targets): per frame, from `road_targets.road_graph(GtGenerator.load_road(token))`: a slot per (4 m cell, 4 travel
   sectors), slot = (ix * 25 + iy) * 4 + sector: exist (2500), offset from the cell centre (2500, 2), heading (2500, 2), links (L, 2), road samples
   every 0.5 m (M, 4: x y hx hy), as `slot_targets` of slots2. **New: a node type per slot**, the lane types of `lane_tokcache.TYPES`, taken from the
   road graph's events (not from the slot graph): fork = end of a road with >= 2 successors; merge = start of a road with >= 2 predecessors; entry =
   end of a road with >= 1 successor connection way; exit = start of a road with >= 1 predecessor connection way (a way has more than two points: two
   points are a meet of two roads, which is neither); boundary = a road end without successor or a road
   start without predecessor; else the plain type. Several events in a slot: the priority of `lane_tokcache.types_of` (fork > merge > entry > exit >
   boundary). `lane_live_data.LiveData(rnodes=True)` carries them, `collate` batches them (links and samples as lists).
2. **`net/model/road_nodes.py`** (the road branch): proposal = `context.ContextAttn(288, d, rounds=1)` on [feat4, avg_pool2d(feat2, 2)], **both
   detached**; per cell 4 slots x (existence logit, offset +-2.5 m, heading); the **256 slots with the largest existence logit are the road nodes,
   in training too** (the probe forced the true slots in during training: not here, the lanes would read nodes chosen with the ground truth). Token
   = cell context + sector embedding + Fourier code of the position + heading, width d. Within-set layers = three `jtoken.SelfLayer` on
   `jtok.pair_geometry` of the road nodes (key weight sigmoid(existence)). Link head: pair MLP on [q_i (32), k_j (32), pair features] -> two logits
   (next, two further), candidates within 12 m. Type head: Linear -> 7.
3. **`net/model/jtoken.py`**: a joint layer = one parameter set per node set, each like `SelfLayer` (norms, qkv, out, pair-bias MLP, FFN). Queries
   of a set attend over the concatenation of both sets' keys and values with their own pair bias and the keys' weights (lane keys: the weight the
   next lane layer uses; road keys: sigmoid(existence)). `road_cross` `blocked`: cross pairs masked. `open`: all pairs; **the road queries take the
   lane keys and values detached**. Lane padding stays masked. Hooks in `JTokenHead.forward` after lane layer 1 and lane layer 2. With road nodes off
   (the default) the head's modules, state dict, initialisation and outputs are bit for bit today's.
4. **`net/model/lane_net.py`**: `build_head` reads `road_nodes`, `road_cross`, `road_joint`; `LaneNet.tokens` runs the proposal on the detached
   pyramid outputs and hands the road nodes to the head through the head batch (the training path in `jlive_train` and the predict path both);
   the slot outputs go to `no` for the loss. **Parameter groups:** the road side (proposal, road layers, road halves of the joint layers, road heads)
   is an optimiser group and a clip group of its own; the lane halves of the joint layers belong to the head's group.
5. **Initialisation:** every new module draws from its own seeded generator (head seed + 104729) inside `torch.random.fork_rng`, so the random
   starts of the token head, the node head and the pyramid are the same with and without road nodes.
6. **`net/loss/loss_road_nodes.py`**: the loss of slots2 (focal existence, offset, heading over all slots; place and heading of the extra nodes;
   `next` and `two further` link losses over every deliverable pair, existence >= 0.2 or true; no forcing) plus a cross-entropy of the 7 types on the
   nodes that are true slots (weight 1). Total = the lane loss + `road_nodes_weight` x this. The road loss must reach no parameter of the lane side.
7. **`training/train/jlive_train.py`, `lane_train.py`, `base.json`:** `stage2.road_nodes`, `road_cross`, `road_joint`, `road_nodes_weight`, all
   null = off. Allowed in the one-run mode (`--b-init random`); refused with `--ctx`. The road GT signature is pinned in the run's args. Log the road
   loss parts, the road link F1 of both link outputs, and per joint layer the mean attention share that lane queries give road keys and road queries
   give lane keys (the engagement number). `train.log` names the option. A road loss that does not fall stops the run, as the context's rule does.
8. **`evaluation/lane_predict.py`** works for such a run (the lane dump as today). **`tools/diagnose/road_nodes_eval.py`**: the road graph of a run on
   VAL (straight lines between nodes, the union of both link outputs or `next` alone, thresholds and that choice taken on about 100 TRAIN frames),
   scored with `evaluation/road_eval.py`; options to block the cross pairs of joint layer 1 or 2 of a trained run (is each exchange used?).
9. **Tests `net/tests/test_road_nodes.py`:** (a) off = today's head and network bit for bit, and the lane-side random start is the same with road
   nodes on; (b) `blocked`: the lane outputs do not move when the road nodes are changed; (c) the road loss gives no gradient to any lane parameter,
   the pyramid or the node head, in both arms; the lane loss gives the road side no gradient in `blocked` and some in `open`; (d) slot targets and
   types on a hand-built road graph; link targets against a brute force; (e) a few training steps of both arms through the trainer, the checkpoint
   read back, a predict. New files get their boxes in `training/architecture.json` (`reporter/archdraw.py`). `problem.json` is protected: the new
   test file is not added to its list by an agent (the exact edit is handed to the owner).
10. **Speed, without changing results (D189):** the new code must not slow a step more than its arithmetic does: road targets are made in the
    data-loader workers; the road loss is batched on the GPU with **no per-frame Python loop that reads a value back to the host** (the probe's loss
    has such a loop: do not carry it over; `.nonzero()` on the GPU is a sync, use fixed shapes and masks). Speed levers of the trainer itself are
    the chat "Experiments III"'s: `--compile 1` is taken (see above); no second set is built here.
11. **Memory and time (before any start):** measure the peak and the seconds per step of about 20 steps of arm `open` on a free GPU (the champion's
    plain run reserved 9.75 GB of 12 GB; compiled it reserves less); above 11 GB reserved, recompute the joint layers' activations in the backward
    pass (checkpointing; same results). Then set `gpu_mb`.

**Before a start:** code review and card review (`ar-critic`), `research check`, `research tests lane_center --all`, the timing of point 11, the
ground-truth answer.
**Budget:** 2 arms x 2 seeds x about 3.5 - 4.5 h = about 14 - 18 GPU hours (not measured on this network).

**What speaks against it:** the road branch alone is not shown to work. The probe of 2026-12-04 / 05 (`temp/road_tokens_probe_2026-12-04/slots2.json`,
outside git; frozen older pyramid, one seed, CPU) missed its own bar: on VAL turns found 0.727 and path score 0.795, the pixel layer with the spline
tracer 0.759 and 0.916; the loss is false paths. The lane side has two layers more than the champion in both arms, so a lane change against the
champion mixes depth and cross-talk (read the champion's own numbers beside); one setting only; VAL has 22 scenes.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
