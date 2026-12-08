# E473 road graph beside the lane graph with two joint attention layers: against the champion, cross-talk open and blocked

The card is the json block below: `research check <problem> E473` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Prepared on the owner's order of 2026-12-05 in the chat "Spurmitte Experiments II" ("Yes, prepare it", to: prepare this as code and an
experiment card without starting any training), with their later wish of the same night: "self, joint, self, joint, self".**

**Start authority (D224):** the owner, 2026-12-05 in the same chat, to "Start E473 after E476 has finished, once its checks pass?": "Yes, after E476";
later that day "Please have the run running, when possible". D224 sets aside the stop rule of the road probe for this experiment only (see "What speaks
against it"). The width stays as coded (the question whether "96" also meant the node token was not answered).

```json card
{
 "id": "E473",
 "title": "road graph beside the lane graph with two joint attention layers: against the champion, cross-talk open and blocked",
 "question": "on VAL: does a network that carries a road-level graph beside the lane graph, trained in one run from random weights, keep the champion's lane score; and what do the lane graph and (read beside) the road graph gain when the two sets may read each other in the joint attention layers (open) against the same network with those pairs blocked?",
 "hypothesis": "the road graph gains: lane nodes are dense, precise and lie along the road, which the road link head lacks (it sees only the two end nodes). The lanes gain little: the road level as a link filter had no headroom (E458 G0) and a 4 m context without road labels was a tie (E463, +0.005)",
 "prediction": 0.003,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E472.skipgap", "note": "reference: today's champion (D222: E467.rand's weights, delivered with the two soft layers, as scored by E472, evaluator 28e6878b464e)"},
  "blocked": {"set": {"stage2": {"head_d": 96, "head_ffn": 192, "road_nodes": 1, "road_cross": "blocked", "road_joint": 2, "road_nodes_weight": 1.0, "compile": 1, "deliver_layers": "skipgap"}},
              "note": "the champion's one run at token width 96 plus the road branch and the two joint layers, every lane-road pair blocked: the lane side has five self-attention layers instead of three, the road side stands alone"},
  "open": {"set": {"stage2": {"head_d": 96, "head_ffn": 192, "road_nodes": 1, "road_cross": "open", "road_joint": 2, "road_nodes_weight": 1.0, "compile": 1, "deliver_layers": "skipgap"}},
           "note": "the same network and recipe as blocked; the joint layers see all pairs. The road queries read the lane keys and values detached; the road nodes' existence score is read detached everywhere"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}, {"metric": "rn_link_f1", "after_step": 8000, "below": 0.3}]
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
and 481 ms compiled (compiled on the parted GT), 8.0 against 5.4 GiB reserved; a compiled run differs from a plain one as another seed would. This
network takes longer: see Plan, point 11.

**Delivery:** the champion delivers with the two soft output layers `skip_suppress` and `close_gaps` (D222), so both trained arms do (`deliver_layers`
"skipgap": written into the model's args at the export, the training runs without them) and the control is `E472.skipgap`. The layers have no parameter and
are hand-written steps in the delivered graph: with `deliver_nms` and the map snap they are the champion's named end-to-end gap, in all three arms.

**Ground truth: the stored labels and score GT**, with today's champion `E472.skipgap` as control. **The outline labels:** the chat "Experiments III"
reads the owner's "train on the new gt" of 2026-12-05 as the outline intersection GT (D221), not the parted one (asked, not answered). E475 trained the
champion's recipe on it: topology F1 0.759 against 0.756 (a tie), the own lane clearly worse (forks with every branch delivered 0.69 against 0.84, false
forks a frame 0.37 against 0.15), the extra forks all inside the map's intersections (cause not shown by a run; `lane/w128` b081ebdc). E475's conclusion
does not recommend these labels as the lane training default while those forks are open, so this card stays on the stored ones. D221's "use the outline
version for everything" stands against that: training E473 on the outline labels is the owner's word, and then both trained arms set `gt_intersections`
"outline", the control becomes `E475.champ`, and the code of that setting is taken from `lane/w128` first (not in this branch). The road targets come
from the road-level GT: road entries and exits follow the map's connection ways, and whether they should follow the outlines is not looked at.

**Fork loss:** `fork_loss` stays off in every arm, as in the champion's training. D223 (the owner, 2026-12-05) makes "all" the standard for lane
experiments, and the base config takes it only with a champion trained with it (E477, not started); until then no treatment arm sets it against a control
trained without it. E473's numbers will therefore be against today's champion, not a later one.

## What is read, and what follows
- **Lanes unchanged?** (the owner's requirement) `open` and `blocked` against `champ`: "unchanged" = pooled topo F1 with the lower end of the interval
  at or above -0.010, in both seeds, no guard broken. Below it, this form is not adopted. With 22 scenes and seeds 0.007 - 0.015 apart in recent runs, an
  equal network can fail this in one seed: a failure in one seed only is weak evidence. `champ` (topology F1 0.7774 / 0.7762) differs between its seeds by
  0.008 in junction F1: read junctions per seed. Its layers raised junction F1 from 0.39 to 0.46: a junction comparison holds only between runs that deliver
  with the same layers.
- **Prediction, per comparison:** the card's +0.003 is `open` against `champ`; `blocked` against `champ` 0. So `open` - `blocked` on the lane score, a
  paired difference beside the verdict, +0.003; this run cannot resolve a gain of that size (band 0.010). Evidence on width alone is thin: E475 `wide`
  (128 plus 4 / 8 m context) +0.0097, a TIE; E469 (those and four more changes) a TIE with worse junctions.
- **Road graph** (`tools/diagnose/road_nodes_eval.py`, VAL 873; a diagnostic, not a record; its JSON is committed beside the card). Fixed before the run:
  the link variant `next+two` (the probe's choice on TRAIN) at the thresholds the tool takes on TRAIN for it; the other variant is reported, not judged.
  The one number is the **path score**. The exchange helps the road graph only if `open` - `blocked` in path score is positive in both seeds, its mean is
  larger than the larger gap between the two seeds of an arm, and the mean turns found is not lower. Expected +0.02. Beside it turns found, the node
  counts and the distance from the road (the road measures cannot see doubled lines). The reference to reach is the pixel layer with the spline tracer:
  F1 0.931, path 0.916, turns 0.759 (another pyramid, one seed). Not expected to be reached. If `open` reaches it, a replacement of the road head is the
  owner's call. If the road condition is not met and the lane score of `open` is not above `blocked` by the band either, the exchange is not used and the
  road tokens are dropped.
- **Lane use of the road:** the logged attention shares are no measure of it (in the 120-step timing run the lane queries gave road keys 0.24 and 0.43 of
  their weight in the two joint layers while the road link score was 0.000; they stay logged). Measured by hand instead, before the conclusion: the
  trained `open` network predicted on VAL with the pairs across the two sets blocked in both joint layers, scored beside its own normal prediction (a
  diagnostic, not a record; its script is not built). A drop says the lanes depend on the road tokens; no drop says they ignore them.
- Beside: the own-lane reading of D202 (also at 10 m, E472's note), quiet milliseconds per frame against the champion's 20-21 ms, resumes and
  `rollbacks_at` of every run. The logged `rn_link_f1` / `rn_skip_f1` count only links between selected nodes: not a measure of road quality.

## Design delta
- **R10 (heads keep 64 channels), attacked by the owner's word:** token width 96. Both arms have it, so open against blocked does not test it.
- **R4 (one token set), attacked:** two token sets (512 lane nodes, 256 road nodes). Each has its own self-attention; two joint attention layers see
  both, with own weights per set. The lane wiring (successor softmax with the none slot, node types) stays within the lane set; the road links stay
  within the road set.
- **R16 (the road output changes nothing of the lanes), attacked in arm `open`:** the lane nodes read road nodes. In both arms the road loss
  reaches no lane weight, no pyramid weight and no node-head weight by gradient: the road branch reads the pyramid detached, and road queries read
  lane keys and values detached. In `open` the lane loss does train the road side's tokens (cell context, embedding, road layers, joint layers):
  that is the exchange, so a road difference between the arms holds both "road reads lanes" and "road tokens trained for the lanes too". The road
  nodes' existence score is read detached: only the slot loss moves it.
- **R1 (no hand-written step more), attacked in arm `open`:** the road nodes are the 256 slots with the largest existence score, a hard selection that
  now sits in front of the lane output (a rule step in the lane path, an end-to-end gap to be reported with the arm). Because R1 counts a candidate that
  adds a rule step as no solution, even a KEEP of `open` stays the owner's call. The 256 places are above the largest count of true slots on VAL (201 in
  873 frames, mean 98: the card review's count). The road graph itself is delivered by two thresholds (existence, link), no hand-written decode.
- **R3:** more parameters and about 2.75 times the node pairs in the token head; time and memory: Plan, point 11.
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
   the pyramid or the node head, in both arms; the lane loss gives the road side no gradient in `blocked` and some in `open`, never the slot head; (d) slot targets and
   types on a hand-built road graph; link targets against a brute force; (e) a few training steps of both arms through the trainer, the checkpoint
   read back, a predict. New files get their boxes in `training/architecture.json` (`reporter/archdraw.py`). `problem.json` is protected: the new
   test file is not added to its list by an agent (the exact edit is handed to the owner).
10. **Speed, without changing results (D189):** the new code must not slow a step more than its arithmetic does: road targets are made in the
    data-loader workers; the road loss is batched on the GPU with **no per-frame Python loop that reads a value back to the host** (the probe's loss
    has such a loop: do not carry it over; `.nonzero()` on the GPU is a sync, use fixed shapes and masks). Speed levers of the trainer itself are
    the chat "Experiments III"'s: `--compile 1` is taken (see above); no second set is built here.
11. **Memory and time (measured 2026-12-05 01:47):** 120 steps of arm `open`, compiled, at the real batch size, other tests running (load about 9):
    0.84 s a step (the log's `clock` lines), peak 8.09 GB allocated / 8.25 GB reserved of 12 GB, no skipped step, no label overflow. No checkpointing
    needed; the base config's stage-2 reservation (9700 MiB) covers it; one such run at a time on the GPU.
12. **Profiled and sped up (2026-12-05 evening, arm `open`, compiled, tests running beside - other chats' and, as seen later, one of this chat's own that
    was thought stopped; load 15-17):** the step is bound by the host (the GPU
    is busy 24 % of it, 6800 kernel launches a step), mostly with work that the champion's step also does (curve loss, labels, loader). One waste of
    E473's own, now removed: the road loss's `torch.cdist` in exact mode, about 30 ms of GPU a call, 2 calls a step; written out as squared differences it
    gives identical values on the GPU in about 1 ms. A/B in one run of the trainer: 0.832 -> 0.762 s a step (medians of 30 steps each, faster in all 5
    rounds). Compiling the two joint layers too gave nothing (+0.036 s, mixed signs): not done.

**Before the start (D224):** E476's runs have ended; `research tests lane_center --all` passes. A 4-step run of both arms with these settings on real data
passed on 2026-12-05 on the CPU with the merged code (train, export with the layers, predict dump and its checked read, road evaluation); the compiled
GPU step is watched in the first minutes of the run. Code reviewed once and card twice on 2026-12-05 (`ar-critic`; both card reviews "revise", both taken
in here). Left open by the reviews: no test fails if the road kill rule is
switched off or if the loader drops the road targets; the recall of true slots among the 256 selected is not logged; the lane predict with blocked pairs
(above) is not built.
**Budget:** 2 arms x 2 seeds x about 4.5 h of training = about 18 GPU hours on a loaded machine, predict and evaluate on top.

**What speaks against it:** the road branch alone is not shown to work. The probe of 2026-12-04 / 05 (`temp/road_tokens_probe_2026-12-04/slots2.json`,
outside git; frozen older pyramid, one seed, CPU) missed its own bar: on VAL turns found 0.727 and path score 0.795, the pixel layer with the spline
tracer 0.759 and 0.916; the loss is false paths. Its rule, fixed before the run, was to drop road tokens if it missed (read then as road tokens on
their own): to run them here, coupled, is a decision of the owner's, to be recorded. No lane gain beyond the band is expected. The lane side has two
layers more than the champion in both arms, so a lane change against the champion mixes depth, width and cross-talk; one setting only; VAL has 22
scenes.

## Conclusion
Judged 2026-12-06 (`research judge lane_center E473 --write`, records commit cf7c0de7; snapshot cb616261e04f). Score `graph.topo_F1`, split VAL (873 frames,
22 scenes: the judge warns that a scene bootstrap is narrow below about 30 scenes), 2 seeds, 2000 draws, band 0.010, control `champ` = E472.skipgap (0.7774 /
0.7762). TEST not used. Code of the runs: `lane/road-joint` 899ee730 (tag lane_center/E473); run order open_s1, blocked_s1, open_s0, blocked_s0, one after
another (9.7 GB reserved each, the card holds one at a time); **`blocked_s0` crashed once at step 8676 (CUDA "unknown error", async, loss healthy, nothing
else on the GPU, cause unknown) and was resumed from its step-8500 checkpoint with `research resume --failed`**: its run is one trajectory only up to that
point, and a GPU run does not repeat bit for bit anyway.

**Lanes unchanged: yes (the owner's requirement).** **`blocked` TIE**: topo F1 0.7838 against 0.7768, +0.0070 [+0.0034, +0.0105] (seeds +0.0055 / +0.0085).
**`open` TIE**: 0.7828, +0.0060 [+0.0004, +0.0115] (+0.0055 / +0.0066). No guard broken; the lower end of each interval is above -0.010 in both seeds. Open
against blocked on the lane score: 0.0000 / -0.0019, mean -0.001 (predicted +0.003; the run cannot resolve that size).

| metric (means of the seeds) | `champ` | `blocked` | `open` |
|---|---|---|---|
| topo F1 | 0.777 | 0.784 | 0.783 |
| junction F1 | 0.456 | 0.472 | 0.450 |
| F1@1.0 | 0.876 | 0.877 | 0.877 |
| lanes found | 0.748 | 0.749 | 0.750 |
| duplicates | 0.011 | 0.0084 | 0.0088 |
| vertices per 100 m | 13.2 | 13.0 | 13.0 |
| heading error (deg) | 8.05 | 7.85 | 7.93 |
| parameters of the head (M) | 2.32 | 3.15 | 3.15 |
| ms per frame, median, seed 0 / 1 (quiet flag) | 42 / 45 (not quiet) | 36 / 35 (quiet) | 36 / 37 (quiet) |

The control's time was not read quietly: its 20 - 21 ms of E472's note stands as the quiet reading; the new network has 0.8 M parameters and the road branch
more, so a head about 15 ms slower is likely, not measured against a quiet control. Training: 0.51 - 0.57 s a step (first 100 steps 0.76), 8.3 GB reserved
(the earlier probe: 0.762 s, matches), about 3 h a run.

**Road graph** (`tools/diagnose/road_nodes_eval.py`, VAL 873 frames, link variant `next+two`, thresholds `te` / `tl` taken on 100 TRAIN frames, none on the edge
of the grid; the JSONs are in `road_nodes/`; a diagnostic, not a record):

| run | F1 | path score | path right | path found | turns found (378) | nodes delivered / true per frame | off the road, median (m) |
|---|---|---|---|---|---|---|---|
| open_s0 | 0.934 | 0.822 | 0.744 | 0.918 | 0.785 | 109 / 98 | 0.36 |
| open_s1 | 0.929 | 0.803 | 0.707 | 0.931 | 0.812 | 123 / 98 | 0.38 |
| blocked_s0 | 0.932 | 0.807 | 0.716 | 0.924 | 0.785 | 122 / 98 | 0.37 |
| blocked_s1 | 0.929 | 0.801 | 0.705 | 0.928 | 0.798 | 123 / 98 | 0.38 |

The card's road condition (open - blocked in path score positive in both seeds, the mean larger than the larger gap between the two seeds of an arm, the mean
turns found not lower): the differences are +0.015 / +0.002, mean +0.0085, the larger seed gap of an arm is 0.019 (open): **not met**; turns found 0.799 open
against 0.792 blocked (not lower). The exchange does not show a gain for the road graph. Beside the reference (pixel layer with the spline tracer, F1 0.931,
path 0.916, turns 0.759; another pyramid, one seed): F1 is reached, turns found are above it (0.785 - 0.812), the path score is not (0.80 - 0.82 against 0.916),
so `open` does not reach it and no replacement of the road head follows. 17 - 19 % of the delivered nodes lie further than 1 m from the road (nodes beyond the
true count: the road measures follow lines and do not see doubled ones).

**Use of the exchange, measured by hand** (the same weights predicted on VAL with the pairs across the two sets blocked in both joint layers; scratch script, no
record): `open_s0` topo F1 0.7829 -> 0.7310, `open_s1` 0.7828 -> 0.7433; junction F1 0.445 -> 0.341 / 0.456 -> 0.363; lanes found 0.752 -> 0.680 / 0.749 -> 0.691.
The road graph with the pairs blocked: path score 0.822 -> 0.816 / 0.803 -> 0.816, turns found 0.785 -> 0.798 / 0.812 -> 0.777 (no consistent change). So the
lanes of `open` **do read the road tokens** (a clear drop when they are cut), the road graph does not need the lane tokens; but `blocked`, trained without the
exchange, scores the same as `open`: **the dependence is not a gain**.

**What was learned.** (1) One network gives the lane graph at the champion's score (+0.006, a tie) and a road-level graph beside it with F1 0.93, turns found
0.79 and a path score 0.81, at 3.15 M head parameters. (2) The cross-talk earns nothing: neither graph gains beyond the band, `open` is not above `blocked`.
(3) By the card's rule (road condition not met and the lane score of `open` not above `blocked` by the band) the exchange is not used and the road tokens in
the joint layers are dropped; the `blocked` form is the one that costs nothing in lanes and gives the same road graph, so a road graph as an additional output
without exchange is possible. Whether to keep it is the owner's call; nothing is adopted, no champion changes.

**Named gaps.** The two soft layers (`skip_suppress`, `close_gaps`), the close-node thinning `deliver_nms` and the map snap are rule steps in the delivered
lane graph in all three arms (the E2E gap, D222). The road graph is read with the thresholds and the link variant chosen on TRAIN frames and drawn as straight
lines between its nodes: rule steps too. Not tested (open from the card): the road kill rule, the loader's road targets, the recall of the true road slots.
Seeds 0 and 1 only; 22 VAL scenes.
