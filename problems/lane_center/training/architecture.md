# lane_center: the token champion, camera + radar BEV features -> lane-centre graph

![lane_center: the token champion, camera + radar BEV features -> lane-centre graph](architecture.svg)

The drawing shows the system of record of the lane project, the **token champion**: one frame of six cameras and one radar scan go through the frozen GaussianCaR features and the lane head B' to a set of predicted nodes; these nodes are the tokens of one attention head whose attention weights are the wiring of the lane graph. Since D167 two steps without a parameter belong to it: before the head the **close-token step** (a token covered along its lane by a stronger one loses existence; at 0.05 or below it is dropped, a named hard step) and after the wiring the **map snap** of the delivered nodes onto the pyramid's pixel map. Since D182 there is no node position target: the node positions and headings learn from the **link curve loss** on the GT lane centre. Since D219 the whole network (pyramid, node head, token head) is trained in **one run from random weights** (E467.rand); only the frozen GaussianCaR features come from outside. VAL, 873 frames, seeds 0 / 1 (E467.rand): topo F1 0.7597 / 0.7526, junction F1 0.3967 / 0.3861, F1@1.0 0.8751 / 0.8748, lanes found 0.7422 / 0.7435; 2.323 M parameters (B' 2.196 M, token head 0.127 M); 21.0 / 20.3 ms median for the whole path on an RTX 3060 (batch 1, cached features, quiet runs). Against the champion before it (E441.curves, the chain of stages, topo F1 0.7022 / 0.7072): topo F1 +0.051, junction precision 0.21 -> 0.30 for junction recall 0.59 -> 0.55; scene 23 worse. The pixel maps still learn point targets (R14 not met there). No TEST check of the champion exists. The reference rows are in `../PROBLEM.md`; the design rules behind the picture are in `../DESIGN.md` (R1 - R16), the owner's permissions and decisions in `../DECISIONS.md` (decisions are cited as D<n>).

## How to read the picture

The picture has five sections, top to bottom. Arrows are data flow; a **bold** arrow lies on the main path from the sensors to the lane graph, a thin arrow does not, a **dashed** arrow is a training-time or optional link (no data flows through it in the delivered chain). The grey frames group boxes that belong together. Every box names the file (and where useful the symbol) it stands for; the file map below lists all of them.

1. **Front of the chain (first row).** Six cameras and the radar (nuScenes, one frame and one radar scan per step, D91) -> the frozen GaussianCaR foundation (39 channels at 200 x 200 cells of 0.5 m, cached) -> the **pixel stage of B'** (the pyramid with three taps, trained in the champion's run) -> the **node head of B'** (one node slot per 2 m cell: existence, offset, direction, flags, a 64-d node token) -> the **soft Matrix-NMS layer** on the existence (no parameters, differentiable, replaces the hard close-node step of the earlier system) -> the **top-K 512** choice -> the **live tokens** (position, direction, existence, node token of the K chosen cells) -> the **close-token step** (D167).
2. **Token head and read-out (second and third row).** The tokens go through the embedding and three self-attention layers whose attention logit carries a learned bias of 13 relative-geometry features of the token pair and a key weight (the soft pruning: 1 - p_none of the head's own node-type softmax after the first 1000 steps, sigmoid of the B' existence before). The **allowed-pair gate** (a hard mask on the pairs) feeds the attention bias and the wiring. On top of the last layer the **wiring softmax** (per source token a softmax over the allowed destination tokens and one learned none slot, for short links up to 8 m and long links above, which are the junction connectors) and a **seven-way node-type softmax** are read. The **read-out** (named, output only) and the **map snap** (D167) turn the probabilities into the **lane graph**: nodes, links with their connector curves, node types, in the ego frame (`qformat` contract).
3. **Evaluation (fourth row).** The dump of the head is decoded with the named thresholds, scored by one scorer (topo F1, junction F1, F1@1.0, lanes found), compared with the paired scene bootstrap (noise band 0.010 topo F1, two seeds) and timed (batch 1, cached features, idle GPU). The TEST gate lies behind it: TEST only with a logged row and the owner's recorded OK (R12); the champion has none yet.
4. **Training (fifth section).** Ground truth (GtGenerator lane GT, version l6 / v13) -> frames, features, splits and targets -> the champion's **one run** from random weights, with its losses and the shared trainer beside it. Stage 0, the token cache and stage 1 in the same row are the chain of stages that made the earlier champions; the champion's run reads only the cache's frame list (details below).
5. **Reference stages that were measured and not adopted (bottom).** Boxes in the "alt" colour: kept for comparison, not developed, not part of the delivered chain (see below).

## What is learned and what is not

| part | status | where it is trained |
|---|---|---|
| GaussianCaR foundation | frozen, cached | not here (extracted once and stored under `<data>/lane_center/b123`; the extraction code is in `../net/prep/foundation/`) |
| B' pyramid | learned | the champion's one run (pixel loss and, through the tokens, the head's losses) |
| B' node head | learned | the champion's one run |
| Matrix-NMS layer, live token selection | fixed math, differentiable (no parameters); the selection is an index choice, see the hard steps | - |
| token embedding, three self-attention layers, wiring softmax with the none slot, node-type softmax, handle scales | learned | the champion's one run |
| B''s link, section, map-encoder and assignment heads | not trained (not on the delivered path) | only the chain of stages trains them |
| top-K, close-token cut, allowed-pair gate, read-out thresholds | named hard steps, no parameters | - |

## The named hard steps

The design rule R1 (end-to-end differentiable, hard selection only on the output and named) is met up to these named items, which the picture draws as orange (inside the network) and red (on the output) dashed boxes. The tool counts boxes, so the badge of the picture says "5 rule steps": top-K, the close-token cut, the gate, the link read-out and the node keep; the read-out boxes hold the four numbers.

| step | what | why it stays (see the generated table below) |
|---|---|---|
| top-K 512 | the K = 512 cells with the largest existence logit become tokens (a stable argsort); cells with sigmoid(e) <= 0.05 are padding (B''s own active threshold) | a named compute budget (R5); K 384 is faster but loses node coverage (E383) |
| close-token cut | a token that a stronger one of its direction covers along its lane loses existence; at 0.05 or below it is no longer valid | in the champion since D167 (R1) |
| allowed-pair gate | forward along the chord, turn <= 130 degrees, chord 0.3 - 100 m; attention bias and wiring range over the allowed pairs | at K = 512 it lets 94.3 % of the GT links through; the pair attention itself is the thing to replace (R5) |
| link thresholds | link short (chord <= 8 m) 0.3, link long 0.2, none gate off | hand-tuned on TRAIN (D115, E375), named (R7): E388 learned them with a soft-F1 surrogate and lost |
| node keep | a token is a node when p_none < 0.6 | the same |

The four thresholds are the constant `D115 = (0.3, 0.2, 0.6, False)` of `../evaluation/jtoken_eval.py` (link short, link long, keep, none gate).

## Training

- **The champion's one run** (`train/jlive_train.py` with `stage2.b_init random`, D219, E467.rand): B' is built at its seeded init (`../net/model/lane_net.py`), the head too; pyramid, node head and head train together, 20000 steps, batch 8, learning rate 1e-3, through the token loss, B''s node loss without its position term, stage 0's pixel loss (`../net/loss/loss_qgraph.py::pixel_loss`, weight 1) and the **link curve loss** (`../net/loss/curves.py`, weight 1, D182): per token the 3 most probable links as the curve the read-out draws, their distance across the GT lane centre plus 0.5 (1 - cos) of the travel directions, expected over the links. No stored network enters the weights; the frames' order is read from the frame list of the stored token cache of `runs/e292_a_s<seed>`. About 3 hours a seed with 9.75 GB reserved on the RTX 3060.
- **The chain of stages** (kept in the code, not the champion's recipe; it made the champions up to E441.curves): stage 0 (`train/qgraph_train.py`, gates in `train/qgates.py`: B' from random weights, phase by phase), the token cache (`../net/prep/lane_tokcache.py`, `../net/prep/lane_ptok_data.py`, `../net/prep/lane_tok_data.py`), stage 1 (`train/jtoken_train.py`: the token head on the cache) and stage 2 without `b_init` (head and B' node head together, the pyramid frozen).
- **The token loss** (`../net/loss/loss_jtoken.py::jtoken_loss`): per class (short, long) and per source token the negative log of the summed probability of the GT successors, or of the none slot when there is none, 0.5 x node-type cross-entropy, 0.5 x L1 of the handle scales on the long links. Matching inside the loss only (D55); no gradient goes through the top-K, the gate or the thresholds.

## Not in the delivered chain, and not here

The side lines that were measured and not adopted left the tree with the restructure (D154) and are in the tag `v1`: E389 (the SD-route association, TIE), E390 / E391 / E394 (the SD map as a logical road graph and its association), the past at feature or token level (E354, S2 E368, S2b E387: no gain, so the champion has no state, R2), E324 s with the junction thread (E285 - E363), the route-graph builder chain of loops 8 - 18, the E271 / E272 grid chain, E388 (learned thresholds) and E379 (a plain ensemble).

## Reference stages (kept for comparison, not developed)

- **B's link, section and assignment stages** (E273 C - E): trained only by the chain of stages, not run on the token path and not trained in the champion's run.
- **The ends of the junction GT** (`qends`): the maneuver count of the read-out reads `qends.cluster`.
- **E357 stage T0** (the GT nodes as tokens, the control and oracle stage of the token design, D105): its code is in the tag `v1`; `../net/model/jtok.py` holds only the pair geometry the champion uses.

## What is not drawn

`covers` lists every `.py` file of `net/`, `training/`, `evaluation/` and `tools/`; a file that is in no box must be in `not_drawn` of the spec with a reason (shown in the spec, not repeated here): tests of the modules (`../net/tests/`, `../evaluation/tests/`), helpers (`bflc_paths.py`, `pmap.py`, `gpu_gate.py`) and the picture tools (`../tools/`).

## Keeping the drawing and the code in step

The spec `architecture.json` is hand-written; `architecture.svg` and the file map below the marker line are generated from it. From the problem folder:

```
python3 ../../autoresearch/reporter/archdraw.py render training/architecture.json     # rewrite the svg and the generated part of this file
python3 ../../autoresearch/reporter/archdraw.py check training/architecture.json      # exit 1: a box names a file or symbol that is gone, a file is in no box and not in not_drawn, or svg / md are stale
```

When code moves or is added, change the box or `not_drawn` entry in the spec, render, and check; text outside the markers is kept as written.

<!-- archdraw:begin: generated from architecture.json by autoresearch/reporter/archdraw.py; edit the spec, then `archdraw.py render` -->
## File map: every box and the code it stands for

| box | kind | code | note |
|---|---|---|---|
| 6 cameras + radar (nuScenes, one frame, one radar scan) | input |  | 255 scenes, scene-disjoint TRAIN 8,414 / VAL 873 / TEST 833 frames (data/splits.json); one frame and one radar scan per step (D91); the past only as the carried state |
| Road-level graph lines per direction of travel | delivered output | `net/model/lane_net.py::LaneNet` | LaneNet.outputs: lanes and road level from one pyramid pass |
| TEST gate: logged row and the owner's OK; none for the champion | evaluation (numbers and gates, not in the delivered path) | `TEST_LOG.md` | select and tune on TRAIN / VAL only; TEST once per finished design (R12); the champion has no TEST check yet |
| Lane ground truth v13 / l6 (GtGenerator) | input | `../../GtGenerator/lane_gt.py` | lane GT per keyframe from the nuScenes map: pieces, nodes, links, junction layers; the signature changes with every edit of the generator |
| Shared trainer: checkpoint, resume, status.json, probe; the stages from a run's config | training only (data, loss, trainer) | `training/trainer.py`, `../../autoresearch/trainkit/control.py`, `../../autoresearch/trainkit/probe.py`, `training/train/lane_train.py` | every stage trains and resumes through trainer.fit (the run-directory contract of the research worker; the stop protocol and the probes are trainkit's); lane_train.py starts the stages (stage 0, tokens, stage 1, stage 2) from a run's config |
| B's link, section and assignment heads: not trained in the champion's run | measured or kept for comparison, not in the champion | `net/model/qlinks.py`, `net/model/sections.py`, `net/loss/loss_sections.py`, `net/model/qassign.py`, `net/prep/map_sim.py` | trained only by the chain of stages (E273 C - E, phases 4 - 6), which is off; in the champion's one run they stay at their init; the token head does the links; the map side simulates lane-level maps with errors |
| GaussianCaR BEV features, frozen, cached | frozen / cached (no gradient) | `net/prep/foundation/gcar_features.py`, `net/prep/foundation/check_features.py` | camera + radar -> 39 channels at 200 x 200 cells of 0.5 m (decoder PCA 32 + 7 map logits), extracted once; the champion starts from the cached features. The code makes them again from raw nuScenes with the foundation's code and weights from outside the repository; a new extraction is close, not bit-identical (net/prep/foundation/README.md) |
| Carried state what earlier frames saw, moved along | fixed math, differentiable | `net/prep/carried.py::carry`, `net/prep/carried.py::read`, `net/prep/carried.py::first_look` | in the champion since D242 (E499, E503): per 1 m place the running mean of what the earlier frames' 39 features said there (0.9 a keyframe, about 5 s) and how much of it there is; moved with the car's motion, one warp and one addition a frame, no parameter. A place without a past reads the present frame as its first look (the delivery only). The pyramid reads it through one convolution at its 1 m stem |
| Road read-out (named): seeds, second pass, join of traces | named hard step on the output only (no gradient) | `net/model/road_readout.py::decode` | named hard steps of the road output: entry maxima, a second pass from road cells no trace covers, traces joined into one graph |
| Paired scene bootstrap, band 0.010 topo F1, 2 seeds | evaluation (numbers and gates, not in the delivered path) | `evaluation/sparse_lanes/bootstrap.py`, `evaluation/jtoken_eval.py::paired_junction` | scene-level resampling of paired frames; the D115 cell (batch 4, 873 VAL frames) |
| Frames, features, splits and GT targets | training only (data, loss, trainer) | `net/prep/lane_gt_data.py`, `net/prep/frames.py`, `net/prep/polylines.py`, `net/prep/qtargets.py`, `net/prep/qraster.py`, `net/prep/lane_parting.py`, `net/prep/lane_table.py`, `net/prep/lane_fork_data.py` | the 39 frozen channels of a frame and the targets drawn from the lane GT (nodes on a 2 m grid, links, pixel maps); rows, normalisation and the stored per-part files come through net/prep/frames.py, which the old chain reads too (p16_data, p8_lib); lane_parting.py names the GT whose splits and merges lie where the branches part (D188, a run's gt_splits; the moving is the GT tool's) and writes the score GT's copy of it; lane_table.py is the training table that redraws its lane GT (events of different lanes in cells of their own, fine link curves: the parted GT's, and a run's gt_table); lane_fork_data.py gives stage 1 its batches with every GT successor of a fork apart (stage1.fork_loss all) |
| B' pixel stage pyramid, trained (0.5 / 1 / 2 m maps) | learned network (gradient flows) | `net/model/pyramid.py::PyramidHead`, `net/model/head.py` | one encoder-decoder with three taps: 0.5 m lines, 1 m centres + event heats, 2 m road / intersection; features of the node grid; trained from its seeded init in the champion's one run, by stage 0's pixel loss (weight 1) and, through the tokens, by the head's losses (D219) |
| Road head: pixel layer + spline tracker (reads 2 + 4 m levels) | learned network (gradient flows) | `net/model/road.py::RoadHead` | D199: the road-level graph per direction of travel from the 2 m and 4 m decoder levels of the same pyramid; frozen for the lanes, trained on its own on a lane network that stays as it is; in the champion's one run the same head is trained along on the lane pieces (the lane tracer, E489): its loss helps the pyramid, its lines are not delivered |
| Lane graph nodes, links, types in the ego frame | delivered output | `net/model/qformat.py`, `net/prep/lane_ptok_data.py::to_pred`, `evaluation/lane_predict.py` | the qformat prediction of a frame: nodes (position, direction, existence, flags), links with their Hermite connectors, node types; no GT field |
| Scorer: topo F1, junction F1, F1@1.0, lanes found | evaluation (numbers and gates, not in the delivered path) | `evaluation/jtoken_eval.py::score`, `evaluation/lane_dump.py::read_dump`, `evaluation/jtoken_eval.py::sweep`, `evaluation/jtoken_eval.py::choose_cell`, `evaluation/qgraph_eval.py`, `evaluation/sparse_lanes/`, `evaluation/lane_suite.py`, `evaluation/lane_task/`, `evaluation/jmaneuver.py`, `evaluation/adapter.py` | dump (the head's output per frame) -> a decode of the dump -> the qformat prediction -> the scorer; one definition of every metric, never a private one |
| Stage 0: lane head B' phase by phase (not the champion) | measured or kept for comparison, not in the champion | `training/train/qgraph_train.py`, `training/train/qgates.py`, `net/prep/grid_data.py`, `net/loss/loss_qgraph.py::qgraph_loss`, `net/loss/losses.py`, `net/model/soft_lines.py`, `net/prep/targets.py` | the chain of stages that made the champions up to E441.curves, off in the champion's recipe: from random weights, phase by phase with a gate each: the E271 grid head (phase 1), pixel maps, nodes, links, sections, assignment, jointly (E273 phases 2 - 7), then phases 3 4 5 6 9 with the Matrix-NMS layer (E292); the step stage0 with stage0.enabled |
| 4 m context + road tokens (E458, D200; zero-init) | learned network (gradient flows) | `net/model/context.py::Context`, `net/model/context.py::RoadFuse` | blocks 5 - 7 and 12 - 15 of the owner's sketch; stage 2 trains them; off in the base config |
| The ends of the junction GT of E284 (measured, not adopted) | measured or kept for comparison, not in the champion | `net/prep/qends.py` | the ends of the junction GT (qends) of E284, measured and not adopted; the maneuver count of the read-out (qends.cluster) still reads them; the E284 end head and the rest of the junction thread (E285 - E363) are in the tag v1 |
| B' node head one node per 2 m cell | learned network (gradient flows) | `net/model/qnodes.py::NodeHead`, `net/model/qgraph.py::QGraph` | per cell: existence logit, offset, direction, 8 flag logits, section-start and long-link scores, a 64-d node token; trained from random weights in the champion's one run: the loss of the token head, the link curve loss (D182) and B''s own node loss without its position term reach it |
| Map snap of the delivered nodes (no parameter) | fixed math, differentiable | `net/model/qsnap.py::snap`, `net/model/qsnap.py::chord_blend` | in the champion since D167 (the model's args output_snap): after the wiring and the soft output layers each node moves softly onto the pyramid's 1 m pixel map and its direction is blended with the map's and with the chords of its short links; no parameter |
| Link read-out (named) short 0.3, long 0.2, none gate off | named hard step on the output only (no gradient) | `net/model/lane_readout.py::decode_variant`, `evaluation/jtoken_eval.py::D115`, `net/model/jtoken.py::decode` | a link is delivered when its probability reaches the threshold of its class (short: chord <= 8 m, long: above) and both ends are kept; three of the four named thresholds |
| Node keep (named) p_none < 0.6 | named hard step on the output only (no gradient) | `net/model/lane_readout.py::node_e`, `net/model/lane_readout.py::frame_prediction`, `net/prep/lane_ptok_data.py::to_pred` | a token becomes a node of the graph when the none probability of its own type softmax is below 0.6; the fourth named threshold |
| Cost per run: ms, peak memory, parameters | evaluation (numbers and gates, not in the delivered path) | `evaluation/lane_predict.py::measure_cost`, `evaluation/lane_cost.py`, `evaluation/jtoken_eval.py::timing`, `evaluation/jtiming.py` | every run's predict step times the whole path at batch 1 (CUDA events, cached features), reads the peak GPU memory and counts the parameters; times compare only between quiet runs (GPU and host idle) |
| Stored token cache (the champion reads its frame list only) | frozen / cached (no gradient) | `net/prep/lane_tokcache.py`, `net/prep/lane_ptok_data.py`, `net/prep/lane_tok_data.py`, `net/prep/lane_tok_data.py::sub_table` | derived data, not in git: the K = 512 tokens of a stored B' on every TRAIN and VAL frame with their labels. The champion's one run reads only its frame list (frames.json of runs/e292_a_s<seed>'s cache, the order of the frames): no tokens, no weights. Stage 1 of the chain of stages trains on it |
| Road targets from the road-level GT (GtGenerator) | training only (data, loss, trainer) | `net/prep/road_targets.py::RoadData`, `../../GtGenerator/road_level.py` | 1 m pixel targets and paths through the road graph |
| Road targets as a cell graph on the 4 m grid | training only (data, loss, trainer) | `net/prep/road_cells.py`, `../../GtGenerator/road_level.py` | exist, 16 direction bits, flags, offset, 8 successor bits per cell |
| Soft Matrix-NMS layer on existence (R 1.75 m, sigma 0.1) | fixed math, differentiable | `net/model/qmnms.py::matrix_nms_logit` | E292: the close-node suppression as a layer of the forward path, no parameters, computed in log space so the gradient is alive; replaces the hard close-node step of the earlier system |
| Allowed-pair gate (named hard step) forward chord, turn <= 130 deg, chord 0.3 - 100 m | named hard step inside the network: a budget or a gate (gradient through the picked items, not the choice) | `net/model/jtok.py::pair_geometry` | also the source of the 13 pair features of the attention bias; the attention bias and the wiring softmax range over the allowed pairs only |
| Wiring softmax per source + none slot (short <= 8 m / long) | learned network (gradient flows) | `net/model/jtoken.py::wiring_logp`, `net/model/jtoken.py::JTokenHead` | the wiring IS the attention of the last layer: per source and class a softmax over the allowed destinations and one learned none slot; two handle scales per pair give the connector curve |
| Soft output layers: skips damped, gaps closed, open ends cut | named hard step inside the network: a budget or a gate (gradient through the picked items, not the choice) | `net/model/jtoken.py::skip_suppress`, `net/model/jtoken.py::close_gaps`, `net/model/jtoken.py::open_ends` | in the champion since D222 (the model's args skip_suppress and close_gaps; the training runs without them): after the wiring, a link that a path of other links already covers loses probability to the none slot, and a weak link that is the only way on from an open end is lifted towards its threshold; and (E490) a short open end beside a chain loses its link, at nodes that are no merge or split; no parameter. The skip layer follows each node's 8 strongest links only, a named hard step (R1) |
| Road measures: points, paths, turns (VAL) | evaluation (numbers and gates, not in the delivered path) | `evaluation/road_eval.py::Measures` | diagnostics beside the lane evaluation |
| Road training: pixel, tracker, joint; pyramid frozen | training only (data, loss, trainer) | `training/train/road_train.py`, `training/train/jlive_tracer.py`, `net/loss/loss_road.py::tracker_loss` | block road of the config; in the one run stage2.tracer_weight (jlive_tracer, pyramid not frozen); the block is off in the base config, the weight is on (D242) |
| Phase R: road tokens alone, pyramid frozen | training only (data, loss, trainer) | `training/train/ctx_pretrain.py`, `net/loss/loss_context.py::road_cell_loss` | inside the step stage2 of the arm road; also the road loss of stage 2 |
| Top-K 512 tokens by existence (named budget) | named hard step inside the network: a budget or a gate (gradient through the picked items, not the choice) | `net/prep/lane_tokcache.py::select_tokens`, `net/model/lane_net.py::live_tokens` | the K = 512 cells with the largest existence logit (a stable argsort) become tokens; cells with sigmoid(e) <= 0.05 are padding |
| 3 x self-attention relative-geometry bias + soft pruning weight | learned network (gradient flows) | `net/model/jtoken.py::SelfLayer`, `net/model/jtoken.py::pair_mlp` | d 128, 4 heads, FFN 256; logit = q.k / 4 + bias(13 pair features) + log(key weight); the key weight is sigmoid(e) of B' for the first 1000 steps, then 1 - p_none of the head itself: no token is dropped inside |
| Node-type softmax 7 classes; p_none is the pruning weight | learned network (gradient flows) | `net/model/jtoken.py::JTokenHead.read_types` | none, lane point, fork, merge, junction entry, junction exit, boundary; read after layer 1 and after layer 3 by the same linear layer |
| Stage 1: token head on the cache (not the champion) | measured or kept for comparison, not in the champion | `training/train/jtoken_train.py` | part of the chain of stages, off in the champion's recipe: batch 8, lr 1e-3, none weight 0.25; no gradient reaches B' (cached) |
| Token loss (likelihood with the none slot, type CE, handles) + link curve loss + node and pixel loss of B' | training only (data, loss, trainer) | `net/loss/loss_jtoken.py::jtoken_loss`, `net/loss/curves.py::curve_loss`, `net/loss/loss_qgraph.py::node_loss`, `net/loss/loss_qgraph.py::pixel_loss` | per class and per source the negative log of the summed probability of the GT successors (the none slot when there is none); the none target and class weighted 0.25; matching inside the loss only (D55). The champion's run adds the curve loss (D182): per token the 3 most probable links as the read-out's curve, its distance across the GT lane centre + 0.5 (1 - cos); and B''s node loss (no position term) and pixel loss (weight 1) |
| Live tokens position, direction, existence, node token | fixed math, differentiable | `net/model/lane_net.py::LaneNet`, `net/prep/lane_live_data.py` | the delivered path and the training: B' runs inside the step, the K tokens are made from its live output with the graph kept (token rounded to float16 as the cache stores it, gradient passed straight through) |
| Close-token step along the lane (cut at e' <= 0.05) | named hard step inside the network: a budget or a gate (gradient through the picked items, not the choice) | `net/model/qthin.py::soft_nms` | in the champion since D167 (the model's args token_nms; the training runs without it): a token loses existence when a stronger one of its direction covers it within 1.4 m along its lane, split and merge tokens protected; at 0.05 or below it is no longer valid, a named hard step (R1). |
| Token embedding 128-d node token + Fourier pos., heading | learned network (gradient flows) | `net/model/jtoken.py::JTokenHead`, `net/model/jtoken.py::fourier` | x0 = LayerNorm(Linear(tok) + MLP(Fourier(pos), dirv, e, e_raw, flags, s, uout, uin)); the pyramid's 4 m and 8 m maps at the token's place are added through a zero-initialised projection (E479); 0.508 M parameters in the whole head |
| One run: pyramid + node head + head from random, 20000 steps | training only (data, loss, trainer) | `training/train/jlive_train.py`, `net/loss/loss_qgraph.py::node_loss`, `net/loss/loss_qgraph.py::pixel_loss` | the champion's whole training (stage2.b_init random, D219): B' (pyramid + node head) and the token head start from their seeded inits and train together, batch 8, lr 1e-3 (5 % warm-up, cosine); the token loss, the link curve loss on the GT lane centre (no node position target, D182), B''s node loss without its position term and stage 0's pixel loss, and the lane tracer's loss on the same pyramid (E489); B''s link, section, map-encoder and assignment heads are not trained; no stored network enters the weights |

## Arrows

| from | to | carries |
|---|---|---|
| Close-token step along the lane (cut at e' <= 0.05) | Token embedding 128-d node token + Fourier pos., heading | tokens |
| B' pixel stage pyramid, trained (0.5 / 1 / 2 m maps) | Map snap of the delivered nodes (no parameter) | pixel map |
| GaussianCaR BEV features, frozen, cached | B' pixel stage pyramid, trained (0.5 / 1 / 2 m maps) | 39 ch |
| GaussianCaR BEV features, frozen, cached | Carried state what earlier frames saw, moved along | last frame |
| Carried state what earlier frames saw, moved along | B' pixel stage pyramid, trained (0.5 / 1 / 2 m maps) | 40 ch at 1 m |
| B' pixel stage pyramid, trained (0.5 / 1 / 2 m maps) | B' node head one node per 2 m cell | features |
| B' node head one node per 2 m cell | Soft Matrix-NMS layer on existence (R 1.75 m, sigma 0.1) | e, pos |
| Soft Matrix-NMS layer on existence (R 1.75 m, sigma 0.1) | Top-K 512 tokens by existence (named budget) | e' |
| Node-type softmax 7 classes; p_none is the pruning weight | Node keep (named) p_none < 0.6 | p_none |
| Cost per run: ms, peak memory, parameters | Scorer: topo F1, junction F1, F1@1.0, lanes found | ms |
| Stage 0: lane head B' phase by phase (not the champion) | Stored token cache (the champion reads its frame list only) | B' frozen |
| Stored token cache (the champion reads its frame list only) | Stage 1: token head on the cache (not the champion) | tokens + labels |
| Stored token cache (the champion reads its frame list only) | One run: pyramid + node head + head from random, 20000 steps | frame order |
| One run: pyramid + node head + head from random, 20000 steps | Token embedding 128-d node token + Fourier pos., heading | trains pyramid, node head, head (no data flow in training) |
| B' pixel stage pyramid, trained (0.5 / 1 / 2 m maps) | Road head: pixel layer + spline tracker (reads 2 + 4 m levels) | 2 + 4 m |
| Road training: pixel, tracker, joint; pyramid frozen | Road head: pixel layer + spline tracker (reads 2 + 4 m levels) | trains road head (no data flow in training) |
| B' pixel stage pyramid, trained (0.5 / 1 / 2 m maps) | 4 m context + road tokens (E458, D200; zero-init) | 4 m level |
| 4 m context + road tokens (E458, D200; zero-init) | Token embedding 128-d node token + Fourier pos., heading | road tokens (cross-attention) (no data flow in training) |
| Phase R: road tokens alone, pyramid frozen | 4 m context + road tokens (E458, D200; zero-init) | trains (no data flow in training) |
| B' pixel stage pyramid, trained (0.5 / 1 / 2 m maps) | Token embedding 128-d node token + Fourier pos., heading | 4 + 8 m maps |

## Main path from input to output

main path (bold): 18 stages = 7 learned, 4 fixed-differentiable, 1 frozen, 6 rule steps.

| stage | class | code |
|---|---|---|
| GaussianCaR BEV features, frozen, cached | frozen | `net/prep/foundation/gcar_features.py`, `net/prep/foundation/check_features.py` |
| Carried state what earlier frames saw, moved along | fixed-differentiable | `net/prep/carried.py::carry`, `net/prep/carried.py::read`, `net/prep/carried.py::first_look` |
| B' pixel stage pyramid, trained (0.5 / 1 / 2 m maps) | learned | `net/model/pyramid.py::PyramidHead`, `net/model/head.py` |
| B' node head one node per 2 m cell | learned | `net/model/qnodes.py::NodeHead`, `net/model/qgraph.py::QGraph` |
| 4 m context + road tokens (E458, D200; zero-init) | learned | `net/model/context.py::Context`, `net/model/context.py::RoadFuse` |
| Soft Matrix-NMS layer on existence (R 1.75 m, sigma 0.1) | fixed-differentiable | `net/model/qmnms.py::matrix_nms_logit` |
| Top-K 512 tokens by existence (named budget) | rule step | `net/prep/lane_tokcache.py::select_tokens`, `net/model/lane_net.py::live_tokens` |
| Live tokens position, direction, existence, node token | fixed-differentiable | `net/model/lane_net.py::LaneNet`, `net/prep/lane_live_data.py` |
| Allowed-pair gate (named hard step) forward chord, turn <= 130 deg, chord 0.3 - 100 m | rule step | `net/model/jtok.py::pair_geometry` |
| Close-token step along the lane (cut at e' <= 0.05) | rule step | `net/model/qthin.py::soft_nms` |
| Token embedding 128-d node token + Fourier pos., heading | learned | `net/model/jtoken.py::JTokenHead`, `net/model/jtoken.py::fourier` |
| 3 x self-attention relative-geometry bias + soft pruning weight | learned | `net/model/jtoken.py::SelfLayer`, `net/model/jtoken.py::pair_mlp` |
| Wiring softmax per source + none slot (short <= 8 m / long) | learned | `net/model/jtoken.py::wiring_logp`, `net/model/jtoken.py::JTokenHead` |
| Node-type softmax 7 classes; p_none is the pruning weight | learned | `net/model/jtoken.py::JTokenHead.read_types` |
| Node keep (named) p_none < 0.6 | rule step | `net/model/lane_readout.py::node_e`, `net/model/lane_readout.py::frame_prediction`, `net/prep/lane_ptok_data.py::to_pred` |
| Soft output layers: skips damped, gaps closed, open ends cut | rule step | `net/model/jtoken.py::skip_suppress`, `net/model/jtoken.py::close_gaps`, `net/model/jtoken.py::open_ends` |
| Map snap of the delivered nodes (no parameter) | fixed-differentiable | `net/model/qsnap.py::snap`, `net/model/qsnap.py::chord_blend` |
| Link read-out (named) short 0.3, long 0.2, none gate off | rule step | `net/model/lane_readout.py::decode_variant`, `evaluation/jtoken_eval.py::D115`, `net/model/jtoken.py::decode` |

## Where the path is not end to end, and what could stand in for it

| step | class | what it does and what it carries | building block that emulates it differentiably | catch |
|---|---|---|---|---|
| GaussianCaR BEV features, frozen, cached | frozen | extracted once with frozen weights (about 0.4 s per frame on the RTX 3060): the 16.2 ms of the chain start from the cached features, so the delivered system from raw sensors is not that fast | an image-radar BEV encoder trained inside the chain, or a small student distilled from GaussianCaR (the direction of the bev_fusion student encoder) | any replacement has to fit the speed budget (R3); the cache is what keeps the loop cheap; R1 names it as frozen today |
| Top-K 512 tokens by existence (named budget) | rule step | a hard index choice on the existence of B' (the named compute budget of R5): no gradient goes through the choice, the picked tokens carry the gradient to the node head and the pyramid in training | an attention cheap enough for all 2,500 cells of the node grid, or a sparser pair set that keeps the ground-truth links | K 384 is faster but loses node coverage (E383: GT node coverage 0.9878 against the written 0.99), so K 512 stays; K sets the time of the head |
| Allowed-pair gate (named hard step) forward chord, turn <= 130 deg, chord 0.3 - 100 m | rule step | a geometric mask on the token pairs of a frame (forward along the chord, turn at most 130 degrees, chord between 0.3 and 100 m); at K = 512 the gate and the token set let 94.3 % of the GT links through (E365 manifest, VAL, B' seed 0) | no mask: the geometry bias alone over all K x K pairs | costs compute and probably precision; the mask also bounds the wiring softmax; 5.7 % of the GT links lie outside the gate or the token set |
| Close-token step along the lane (cut at e' <= 0.05) | rule step |  |  |  |
| Node keep (named) p_none < 0.6 | rule step | the same hand-tuned and named read-out (R7, D115); the existence written for a kept node is 1 - p_none shifted by keep_thr - 0.5 | a kept-node loss on the graph metric | as above: the surrogate of E388 lost, and the cell is chosen on TRAIN before the single VAL score (E375) |
| Soft output layers: skips damped, gaps closed, open ends cut | rule step | the owner's decision D222: E472 on VAL, topo F1 0.756 -> 0.777, junction F1 +0.065, duplicates halved, for fewer branch nodes (junction recall 0.555 -> 0.480) and 1.4 to 1.7 ms per frame | a loss that reads the delivered graph, so that the network itself drops the covered links (E425: trained behind the layers the wiring loses) | no loss reads behind the layers; their thresholds are the read-out's (a changed threshold means changed layers); the settings were chosen on TRAIN for an earlier head |
| Link read-out (named) short 0.3, long 0.2, none gate off | rule step | hand-tuned on TRAIN and named (R7, D115): the decode of the champion is link short 0.3, link long 0.2, node keep p_none < 0.6, none gate off | learn the thresholds with a loss that sees the graph metric (delivered lanes, junction precision) | E388: a soft-F1 surrogate loses (-0.025 / -0.028 topo F1, -0.11 junction F1 on VAL; it loses on TRAIN too), so the thresholds stay named |

## Rule steps outside the main path

| step | what it does | catch |
|---|---|---|
| Road read-out (named): seeds, second pass, join of traces |  |  |
<!-- archdraw:end -->
