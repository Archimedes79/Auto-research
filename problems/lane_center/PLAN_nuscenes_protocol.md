# PLAN - the lane-centre graph under one published nuScenes protocol

Written 2026-12-19 on the owner's question of that day ("are the results above the state of the art on nuScenes?"). A plan only: nothing
was trained, evaluated or downloaded for it, and no file of the TEST holdout was read (the scene counts below come from scene names, the
nuScenes scene tables and one folder listing). How each outside fact was checked is at the end.

## Short answer

Score our graph with **CGNet's protocol** (Han et al., ECCV 2024): 30 m x 60 m around the car, the official nuScenes validation scenes,
the five point-level graph measures of its released code. Its evaluation code, the code that builds its ground truth from the map we hold
and a trained network are public (LaneGAP released no evaluation code, RNTR's family no network, OpenLane-V2 needs its annotation files),
it needs no data download, and its split is the one on which our frozen encoder has not seen the validation scenes. The first number
needs no training and no GPU: the stored VAL outputs of the champion, of base v2 and of the
tracer, on 22 of the 150 validation scenes. It becomes a comparison only beside CGNet's own network run on the same frames. What it can
support is "better or worse than CGNet on these scenes at 30 m x 60 m, with radar"; it cannot support "state of the art on nuScenes".

**Stage A is measured (section 10, 2026-12-27), and the level depends on how a line is written.** On the 873 VAL frames of the 22
scenes, mean of two seeds, GEO / TOPO / JTOPO F1, APLS, SDA, each output with the vertices it has: the champion `E503.memory` 75.2 /
63.8 / 53.8 / 66.4 / 25.0, the tracer's graph 81.1 / 74.5 / 64.3 / 68.9 / 24.1. Most of the tracer's lead in these rows is not lanes:
the protocol counts nodes, and the read-out of our networks spaces its vertices so that it hands in 11 % fewer than the ground truth
has. The same outputs written with a vertex every 0.496 m, as the protocol's ground truth is: the champion 80.2 / 73.0 / 62.3 / 66.1 /
25.0, the tracer's graph 80.8 / 73.9 / 64.2 / 68.9 / 24.1. Paired over the scenes the tracer's graph is then ahead by 0.6 GEO, 0.9
TOPO and 1.9 JTOPO points, each with an interval that holds 0, and by 2.8 APLS points (0.5 to 4.9): the two are level on the three
node measures, and the tracer's graph is a little ahead on APLS. The champion stays 2.2 to 3.4 points ahead of base v2. A perfect
graph written by this rule reads 97.1 / 93.9 / 90.4 / 99.9 / 61.3, not 100. The published CGNet row is 63.9 / 53.2 / 43.3 / 41.4 /
14.5, on all 150 scenes and with cameras only: not the same test until their network has run on our frames (stage B, not run:
the owner's decision of 2026-12-31, section 10),
and the distance to it depends by several points on how each method writes its lines.

## 1. The candidate protocols

Published centreline results on nuScenes fall into six families that share no number, plus the choice of split.

| | LaneGAP | CGNet (and LaneDiffusion) | OpenLane-V2 subset B | STSU / TPLR | RNTR, LaneGraph2Seq, SeqGrowGraph | MapTRv2 with centrelines |
|---|---|---|---|---|---|---|
| scored area | 30 m x 60 m (x -15 .. 15, y -30 .. 30); one table at 50 m x 100 m | 30 m x 60 m | 100 m x 50 m (x +-50 forward and back, y +-25) | 50 m x 49 m ahead (x -25 .. 25, 1 .. 50 m forward) | 96 m x 64 m (SeqGrowGraph 96 m x 60 m) | 30 m x 60 m |
| split | nuScenes train / val; one table on the geographic split | nuScenes train / val (the devkit's lists) | its own lists, 700 / 150 / 150 scenes; whether they are nuScenes' lists is not stated | the geographic split of Roddick and Cipolla | default split, the geographic split, and RNTR's own non-overlapping split (list not released) | not stated for the centreline table |
| sensors | six cameras; LiDAR variants in the appendix | six cameras | six cameras, an SD map as an option; no rule against other sensors found for subset B | front camera only | six cameras; RNTR's best rows use a LiDAR teacher or an SD map | six cameras |
| ground truth | "the 2D lane graph ... in the form of lane centerline"; the preprocessing is not described | built by the repository's dataset code from the nuScenes map: layers `lane` and `lane_connector`, `discretize_lanes` at 0.5 m, cut to the 30 m x 60 m patch, links from the map's incoming and outgoing lists | from the HD map; lanes with one predecessor or successor merged, cut only at intersection, fork and merge; 201 points stored, 11 scored; height 0 | Bezier curves of the map's centrelines; a link where one starts at another's end | `lane` and `lane_connector` centrelines at 0.5 m, cut +-70 m, end points merged (our note of 2026-10-25) | root-to-leaf paths of the lane graph (LaneGAP's form) |
| measure | TOPO and Junction TOPO, precision / recall / F1, directed: vertices every 0.15 m, pairs within 0.45 m, best one-to-one matching, sub-graph within 7.5 m | GEO F1, TOPO F1, JTOPO F1, APLS, SDA. As the released code runs them: vertices every 0.25 m, pairs within 0.5 m matched greedily, a sub-graph within 8 m from every tenth matched vertex (TOPO) and from matched forks of the ground truth (JTOPO), SDA within 1 m; the mean of per-frame values | DET_l: average precision of whole centrelines, discrete Frechet distance 1 / 2 / 3 m. TOP_ll: mean average precision of the links among matched centrelines, links above 0.5 | precision / recall of matched curves over 0.5 .. 5 m, detection ratio, connectivity precision / recall / IoU | landmark F (0.5 .. 5 m), reachability F (Chamfer 0.5 .. 2.5 m, pairs within 5 edges); LaneGraph2Seq: STSU's measures | average precision of path instances, Chamfer 0.5 / 1.0 / 1.5 m; no topology |
| evaluation code | **not released**: `hustvl/LaneGAP` holds a README and a licence; three requests in `hustvl/MapTR` (#100, #184, #193) are open and unanswered | `XiaoMi/CGNet`, `projects/mmdet3d_plugin/datasets/topo_eval/` | the devkit of `OpenDriveLab/OpenLane-V2` | `ybarancan/STSU` | `fudan-zvg/RoadNet` (`rntr/nus_reach_metric.py`; it deviates from the paper's text, our note of 2026-10-25) | `hustvl/MapTR`, branch `maptrv2` |
| licence | Apache-2.0 (`LaneGAP`), MIT (`MapTR`) | Apache-2.0 (Xiaomi, 2024); the evaluation files carry no header of their own | code Apache-2.0, annotations CC BY-NC-SA 4.0 | Apache-2.0 | MIT | MIT |
| a trained network to run | no | yes (a link in the README) | TopoNet's | yes (links in the README) | no | "WIP" in the README |
| best published | TOPO F1 52.9, junction 56.4 (110 epochs) | CGNet 110 epochs: 63.9 / 53.2 / 43.3 / 41.4 / 14.5; LaneDiffusion 24 epochs: 58.9 / 46.8 / 38.8 / 37.1 / 10.6 (CGNet at 24: 54.7 / 42.2 / 34.1 / 30.7 / 8.8) | TopoNet, 24 epochs, metric v1.1: DET_l 24.4, TOP_ll 6.7 | STSU 60.7 / 54.7 / 60.6 / 60.5 / 52.2 / 38.9 | default split: SeqGrowGraph 56.4 / 67.8, RNTR 56.0 / 65.7 (landmark F / reachability F) | centreline AP 53.1 (24 epochs) |

What the check changed in what we believed:
- **LaneGAP's 52.9 and CGNet's 53.2 are not one measure.** Both are called TOPO F1, both descend from He and Balakrishnan (2022), but the
  step, the tolerance, the matching and the averaging differ (row "measure"), and LaneGAP is not a row of CGNet's table. They cannot stand
  side by side, and only CGNet's can be run.
- CGNet's junction measure counts, by the code as read, only vertices of the ground truth with more than one successor: forks, no merges
  (and, as the code runs, the nodes its ground truth links to themselves: section 10).
- **One geographic split, three names.** StreamMapNet's "new split" is Roddick and Cipolla's (its section 4.1 says so and the two list
  files read alike): the split of STSU, of LaneGAP's table 8 and of SeqGrowGraph's "PON" block. About 698 / 148 scenes and 50 calibration
  scenes by a hand count of a reading tool (to count by script). Its validation list starts with scene-0001, -0010, -0011, -0020, -0041:
  scenes of the **official training** list, 13 of the first 25 are in our TRAIN.
- LaneGAP's own falls are confirmed: 52.9 to 38.8 at 50 m x 100 m (table 7), to 39.8 on the geographic split (table 8); the schedule of
  those tables is not stated.
- The share of default-split validation samples next to a training sample is 79.4 % **within 5 m** (Lilja et al., table 2), not within
  55 m as `PLAN_token_tracer.md` (branch `lane/tracer-iii`) says: the paper's HTML doubles the digit.

## 2. Recommendation: CGNet's protocol, on the default split

1. **It can be run and checked.** The evaluator, the code that builds the ground truth from the map, the configuration and a trained
   network are public. Their network scored by their code on our frames is the comparison; nothing rests on our reading of a paper.
   LaneGAP offers none of this, RNTR's family no network.
2. **The split fits the frozen encoder.** GaussianCaR's released weights were trained on the official 700 training scenes (its repository
   holds the lists: 700 and 150 lines; its paper says 700 / 150 / 150). All 212 scenes of our TRAIN are official training scenes, all 43
   of our VAL and TEST are official validation scenes (counted against the devkit's lists). On the default split nothing of ours has seen
   a validation scene. On the geographic split the encoder has: its validation list holds official training scenes, so every protocol on
   that split (STSU, the second blocks of LaneGAP, RNTR and SeqGrowGraph) would first need GaussianCaR trained again (40 epochs on four
   A100 in its paper: not on this PC).
3. **No data download.** The ground truth comes from the map expansion that is on disk. OpenLane-V2 needs its annotation files.
4. **It is a graph measure near ours** (place, connectivity, junctions), with rows for MapTR and TopoNet retrained by the same authors
   at 24 and 110 epochs, and one later paper on it (LaneDiffusion, ICCV 2025).

What it costs: 30 m x 60 m is 18 % of the area of our 100 m x 100 m, so our range does not show (LaneGAP's 50 m x 100 m table is the
only larger area with a graph measure and has no code; OpenLane-V2 scores 100 m x 50 m by whole pieces); on the default split most
validation frames lie where a training frame lies; and the table's best row at 110 epochs is of 2024.
Second, if wanted later: OpenLane-V2 subset B (100 m x 50 m, an official devkit). It needs its annotations, whole pieces with a confidence
each and a link matrix, and it has few published rows on subset B.

## 3. What differs from ours

| | ours | CGNet's protocol |
|---|---|---|
| area | \|x\|, \|y\| <= 50 m, scored inside 48 m | x -15 .. 15 m, y -30 .. 30 m |
| frame | the rear axle at the front camera's time, x right, y forward (`GtGenerator/AGENTS.md`, 3b) | the patch of its map pose; which pose and which time is to be read in its code |
| ground truth | the score graph of `GtGenerator/score_graph.py`: one piece per map lane or connector, points every 0.5 m, cut to the window, a piece needs 4 points inside, the map's links | the same two map layers at 0.5 m, cut to the patch, no shortest piece, links by an end-meets-start test (a signed sum below 0.01 in the code as read) |
| what the network learned from | the lane GT of GtGenerator at 100 m x 100 m (pieces joined, events, R11, R14) | its own graph at 30 m x 60 m |
| score | `evaluation/qgraph_eval.py`: topo F1 = points reachable along the travel direction within 30 m from seeds every 5 m, snap 2 m, matching within 1 m; junction F1 = forks and merges within 3 m; counts summed over frames | GEO at 0.5 m, TOPO within 8 m from every tenth matched vertex, JTOPO at forks, APLS, SDA at 1 m; per-frame values averaged |
| scenes | 212 / 22 / 21 of 255 | 700 / 150 |
| frames scored | 873 (VAL) | 6,019 |
| input | six cameras + five radars through the frozen GaussianCaR (EfficientViT-L2), 0.5 m cells | six cameras, ResNet-50, 0.3 m cells |

Both ground truths are the same map lines, so they should agree except at the border and in single links; step 1 below measures it.
Inside crossings our graph has no node: a connector is one link drawn as a curve. Against the map's connector line at 0.5 m that is
where we expect to lose most.

## 4. What has to be built

All of it is new files (`problems/lane_center/tools/protocol/`, tests beside the other tool tests; as built on 2026-12-20, steps 1 to 4
are the suite `NuscenesCompare/` and this problem's `tools/protocol/compare.py`: section 10); `adapter.py`, `qgraph_eval.py`,
`TEST_LOG.md`, `PROBLEM.md` and `problem.json` are not touched. The numbers are diagnostics (hard rule 3): they feed no verdict.

1. **The kit, outside the repository** like the GaussianCaR clone: `XiaoMi/CGNet` at a named commit, compared before use. Nothing of it
   goes into git. Its four evaluation files import numpy, networkx, scipy, shapely, rtree, cv2 and utm, not mmdetection3d (as read; one
   mixes a relative and an absolute import, so a loader sets the path; their files stay unchanged).
2. **Its ground truth per frame.** The builder sits in a dataset file that imports mmdetection3d. First a copy of its roughly 60 lines
   run in `gcar` (the devkit is there); when their environment stands (step 5) their own pipeline writes the graphs and the two are
   compared frame by frame. Input: sample tokens and the map; no sensor data.
3. **Our graph in its format**: a directed `networkx` graph, a `pos` in metres per node. From the delivered graph as the evaluator builds
   it (`net/model/lane_readout.py` `graph` at the run's decode, then `qgraph_eval.readout` and `to_raw`: polylines every 0.5 m and their
   links; imported, not changed), turned from our frame into theirs through the two global poses of the frame (a rigid move per frame;
   the two frames may differ by the sensor's place and by the time between the camera and the sample, and 0.5 m is the tolerance), cut at
   the box with a node on the border. The tracer's graph goes the same way.
4. **The runner and its tests**, before any number is read: their ground truth against itself gives 1.0 on all five; a graph shifted by
   a known amount loses what a hand count says; a frame turned and moved back scores the same; **our ground truth, converted, against
   theirs**: the ceiling of the convention, on TRAIN frames first. No threshold is tuned on a scored scene: the read-out stays the
   champion's (or is tuned with their measure on TRAIN scenes).
5. **Their network on the same frames.** A second conda environment for their stack (Python 3.8, the bundled mmdetection3d, a compiled
   attention operator), their checkpoint, their test command on our frame list. Risks to look at first: info files that check that a
   LiDAR file exists (we hold no LiDAR), the CAN bus files MapTR-style loaders read, an old CUDA build on this card. Without this step a
   number of ours stands beside rows measured on other frames.
6. **More validation scenes** (section 5): GaussianCaR features for scenes whose cameras are on disk (`gcar_features.py`, a new folder,
   0.4 s a frame), then the stored networks on them. `lane_predict` reads the frames of a token cache: a frame list of its own is a small
   tool or an option, to be seen in the code.

## 5. The validation scenes we can use

Counted 2026-12-19 by scene name (the devkit's lists, `data/splits.json`, the scene tables, the files of `samples/CAM_BACK`):

| official list | in our split | cameras on disk | scenes | key frames | use |
|---|---|---|---|---|---|
| val | VAL | six | 22 | 873 | **now**: features and stored outputs exist |
| val | none | six | 39 | 1,567 | after features (10 min GPU, 4.6 GB): never seen by any of our networks or chats |
| val | none | front only | 68 | 2,746 | after a download of the cameras of parts 7 - 10 (79.4 GB of archives by the manifest; the owner's OK) |
| val | **TEST** | six | 21 | 833 | **closed**: not opened, not scored, by their network neither |
| train | TRAIN | six | 212 | 8,414 | training, the ceiling test |
| train | none | six (one partly) | 217 | 8,771 | more training data without a download |
| train | none | front only | 271 | 10,945 | after the same download |

So of the protocol's 150 validation scenes we can score 22 today (14.5 % of its 6,019 frames), 61 without a download (2,440 frames,
40.5 %), 129 with the download (5,186 frames, 86.2 %), and never all 150 unless the owner spends the design's one TEST opening on it
(hard rule 1). Radar is on disk for every part. The 39 fresh scenes are also the only unseen official validation scenes this PC holds:
scoring them here uses them up as a clean check (or they could first double VAL, whose 22 scenes make every interval narrow).

## 6. Does the network have to be trained again?

Not for a valid number. The stored networks used only official training scenes, the encoder too, and a crop of a 100 m x 100 m output
is a legitimate 30 m x 60 m output. They carry two handicaps a reader must be told: 212 of 700 training scenes (30 % of the frames),
and labels and a loss made for another area and another convention.

For "the same training data" the network is trained again, in two sizes:
- **428 scenes, no download** (our 212 and the 216 whose six cameras are complete): features for 8,731 frames (58 min GPU, 26 GB), the
  lane GT for them (GtGenerator, CPU hours), one run at the same number of passes: about 40,800 steps, 6 to 8 h a seed (20,000 steps
  took 3.0 to 3.8 h on 8,414 frames, `HANDOVER.md`).
- **all 700 scenes**: the download above, features for 24,029 frames in all (2.7 h GPU, 71 GB), about 66,900 steps, 10 to 13 h a seed.
Neither is the first step: the ceiling test and the stored networks say first whether the distance to CGNet is one that training data
could plausibly close.

## 7. What stays unfair after all that, and what a result says

- **Radar.** Every row of the table is camera only; ours reads five radars. LaneGAP's own table shows what a second sensor is worth
  there (24 epochs: cameras 46.1, LiDAR 50.9, both 53.1 TOPO F1). Radar is weaker than LiDAR, but a result of ours is "camera + radar".
  A camera-only control would mean GaussianCaR without radar, which its weights were not trained for.
- **The encoder's labels and size.** GaussianCaR learned seven dense map layers (lane, road segment, dividers, crossings, walkways, car
  parks) on the 700 training scenes: more map supervision than the centreline graph the others learn from, though from the same scenes
  and none of validation. Its backbone (EfficientViT-L2, ImageNet weights by its name) is not their ResNet-50, and its time (81 ms on an
  RTX 4090 in its paper) is not in our "ms per frame". So no claim about speed or size follows.
- **Our ground truth and resolution.** We learn our convention on 0.5 m cells and are scored on theirs at 0.5 m: against us, by an
  amount step 4 measures.
- **Fewer training scenes**: against us, until section 6.
- **A part of the validation set**, and for the 22 VAL scenes one our designs were chosen on (on our own measure). Only their network
  on the same frames makes the comparison fair, with a paired scene bootstrap; with 22 scenes the interval is wide.
- **The default split.** 79.4 % of its validation samples lie within 5 m of a training sample; 669 of our 873 VAL frames lie within
  10 m of a TRAIN frame (`HANDOVER.md`). Equal for both sides, but it says little about new places.
- **The table's age.** Above CGNet at 110 epochs is not above everything published: LaneDiffusion leads it at 24 epochs and reports no
  110-epoch row; other families lead on other measures.

A result **would support**: "on N official nuScenes validation scenes, at 30 m x 60 m, scored by CGNet's released code against its
ground truth, our camera + radar network on a frozen map-segmentation encoder reaches X; CGNet's released network reaches Y on the same
frames (difference with its interval)", and the published 53.2 beside it as what their network reaches on all 150.
It **would not support**: "state of the art on nuScenes"; anything camera only; anything about 100 m x 100 m, the far range or new
places; anything against LaneGAP's 52.9, RNTR's or OpenLane-V2's numbers; speed or size. Our 0.78 to 0.84 stay numbers of our own scorer.

## 8. Work and GPU time

| stage | what | work | GPU |
|---|---|---|---|
| A | kit, their ground truth, the conversion, the tests, the ceiling test; the stored VAL outputs of the champion, base v2 and the tracer scored (22 scenes) | 2 to 3 days | none (how long their APLS takes a frame is not known: time 20 frames first) |
| B | their environment and network on the same frames; the paired comparison | 1 to 2 days, most of it the old software stack | under 0.5 h |
| C | the 39 fresh scenes: features, our networks and theirs | 0.5 day | about 0.5 h |
| D (optional) | trained again on 428 scenes, two seeds | 2 days | 1 h features + 12 to 16 h |
| E (optional) | the download, 129 validation scenes, trained on 700 scenes, two seeds | 3 to 4 days | 2.7 h features + 20 to 26 h |

A to C: about a week of a chat and under 1 h of GPU, beside whatever trains. The GPU is shared with the owner's program and one
training at a time, so D and E are nights.

## 9. The owner's decisions

1. **Go, and the downloads it needs**: the clone of `XiaoMi/CGNet` (code, Apache-2.0), its checkpoint from the Google Drive folder its
   README links (size to be told before the download), a second conda environment, and the nuScenes CAN bus files if their loader asks.
2. **Which validation scenes**: 22 now; 61 with the 39 fresh ones (and whether those are spent here or kept); 129 with the camera
   download; or all 150 as the one TEST opening.
3. **Which of our systems**: the champion `E477.forkall`, base v2 (`E479.a`), the tracer's graph (a diagnostic output today).
4. **Train again or not** (section 6), after stages A and B have shown the distance.
5. **Diagnostic or record**: by hand it is a diagnostic. As a record it needs a card and a step of its own, and with it an edit of the
   protected `problem.json`.

## 10. Stage A: what was built and measured (2026-12-20, the scores 2026-12-27)

The owner said "Start stage A", then "Install them" (the two packages below), then asked for the tool as a suite of its own.

**Built.** The suite [`NuscenesCompare/`](../../NuscenesCompare/README.md) at the top of the repository: the protocol's evaluator and
ground-truth builder run unchanged from a clone outside the repository (`~/work/cgnet`, `XiaoMi/CGNet` at `445038dd`, eight files checked
by sha256), the change of frame, the conversion of a graph, the store of the protocol's ground truth, the table beside the published rows,
and its tests. `rtree` and `utm`, which their files import, are installed beside the clone (`~/work/cgnet_deps`), not in `gcar`. This
problem's part is `tools/protocol/compare.py` (frames, stored outputs, the closed list of TEST) with `tools/tests/test_protocol_compare.py`.
No GPU was used. Nothing of the kit is in git.

**TEST stays closed in the suite too.** The tool puts the holdout on the suite's closed list of the machine
(`<data root>/nuscenes_compare/closed.json`): the 833 TEST rows, which are all 833 key frames of the 21 TEST scenes. From then on the
suite refuses those sample tokens before anything of them is read, built or scored, also when a file of graphs is given to its own
command line. What cannot be kept apart: the score ground truth of the VAL part (`graph_gt_val.pkl`) is one file that holds the TEST
rows too; `ceiling --split val` loads it whole, as the scorer's own reader does, and takes the VAL rows.

**Measured** (the protocol's own index unless said):

- **The two frames.** The protocol's frame is the lidar at the LIDAR_TOP key frame, ours the rear axle at the CAM_FRONT key frame: on
  22 VAL frames our origin lies 0.97 to 1.36 m behind theirs (the lidar's place on the car, and what the car moves between the two
  sensor times). With both poses from the nuScenes tables our ground truth lies on their lane lines (95th percentile of the distance
  0.000 m). Read without the change of frame the same ground truth scores GEO 79.9, TOPO 74.9, JTOPO 67.3, APLS 68.3, SDA 8.5 on those
  22 frames: the lane ahead still matches at 0.5 m, crossing lanes and forks do not.
- **The ceiling of the convention**: our score ground truth, converted, against theirs.

  | frames | index | GEO F1 | TOPO F1 | JTOPO F1 | APLS | SDA |
  |---|---|---|---|---|---|---|
  | 211 TRAIN (every 40th row, one a scene) | stand-in | 99.98 | 99.97 | 99.98 | 99.2 | 62.4 (58.0 to 66.6) |
  | 22 VAL (every 40th row, one a scene) | rtree 1.4.1 | 100.0 | 100.0 | 100.0 | 99.5 | 60.6 (52.3 to 70.2) |
  | all 873 VAL (2026-12-27) | rtree 1.4.1 | 100.0 | 100.0 | 100.0 | 99.7 | 61.3 (52.9 to 71.0) |

  Inside 30 m x 60 m the two ground truths are the same lanes and points; step 4's question "how much does our convention cost" has the
  answer "nothing on four of the five numbers". The stand-in index and rtree gave the same numbers to four decimals on the 22 VAL frames.
- **Why SDA stops at 0.6.** In the protocol's ground truth, as its builder runs here, about half of the nodes its SDA counts (two links
  in or out) are nodes linked to themselves: where two arc segments of one map lane meet, the devkit's `discretize_lane` repeats the
  point and the builder joins equal points (`torch.unique`) into a node with itself as neighbour. On 60 TRAIN frames their 293 such
  nodes hold all 140 of ours, and 151 of the 153 others are self-linked; in VAL 53 % of them are (4.96 a frame; a frame has such a node
  in 776 of 873 frames, a real fork or merge in 674). No delivered graph can have them, so 0.6 is the most a perfect graph reaches here;
  the same nodes count as junctions in JTOPO, which our ground truth still matches because it has a vertex at the same place. Whether
  the authors' environment (Shapely 1.8.1) makes these nodes too is for stage B: a ground-truth file of their own pipeline.
- **Their evaluator** runs here unchanged on newer packages (networkx 3.6 for 2.2, Shapely 2.0 for 1.8, rtree 1.4 for 1.0): a graph
  against itself gives 1.0 on GEO, TOPO, JTOPO and SDA and APLS 0.98 to 1.0 (not exactly 1, by their code); no error of its APLS step on
  211 frames. A frame takes 2 to 20 s of CPU, nearly all of it APLS. One difference of the Python would have changed numbers and is
  taken out in the suite: for a ground truth of 2000 nodes or more their APLS code calls `random.sample` on a set, which Python 3.11
  and later refuse (theirs is 3.8), and their code writes APLS 0 for such a frame. A made-up frame of 2057 nodes against itself gave
  APLS 0.0 with that error before and 1.0000 after. None of the 873 VAL frames is that large: the largest graph handed to their APLS
  step has 1,253 nodes (counted by the master chat, 2026-12-27), so that branch is not taken for any number of this section.
- **Their GEO and TOPO count nodes, and the count depends on how a line is written.** Their code first cuts every position down to
  whole decimetres (`int(10 x)` in `nx_to_geo_topo_format`), then cuts every segment of 5 such units or more into equal parts of 2.5
  to 5 units (`interpolateGraph` in `topo_eval/geotopo.py`, called with 2.5); a shorter segment stays as it is. Then the nodes of the
  two graphs are matched one to one inside 5 units, nearest first; GEO precision is matched over predicted nodes, GEO recall matched
  over true nodes, and TOPO and JTOPO are those two times a reachability term. So a segment of 0.52 m gives twice the nodes of one of
  0.45 m, with no point moved. Counted on 31 VAL frames (every 29th row; nodes after their cutting, per metre of line):

  | graph | segment length: median (5 % to 95 %) | segments their code cuts | nodes per metre after the cutting |
  |---|---|---|---|
  | the protocol's ground truth | 0.496 m (0.481 to 0.500) | 85 % | 3.70 |
  | champion `E503.memory` seed 0, its own vertices | 0.465 m (0.382 to 0.614) | 53 % | 3.29 |
  | the tracer's graph, seed 0, its own vertices | 0.500 m (0.497 to 0.501) | 90 % | 3.82 |
  | champion, a vertex every 0.496 m | 0.496 m | 88 % | 3.79 |
  | the tracer's graph, a vertex every 0.496 m | 0.496 m | 87 % | 3.78 |
  | our score ground truth, a vertex every 0.496 m | 0.496 m | 88 % | 3.74 |
  | champion or tracer, a vertex every 0.25 m | 0.250 m | 0 % | 3.96 |

  The ground truth's segments of 0.496 m are 5 units long after the cut to decimetres in 85 % of the cases, so it is cut nearly
  everywhere: 3.70 nodes a metre, not the 2.06 it is handed in with. The read-out of our networks writes uneven segments, 43 % of
  them under 0.45 m: only 53 % are cut, and its graph has 11 % fewer nodes a metre than the ground truth. Every node it lacks is a
  match it cannot have: recall. The rule fixed before a VAL score of a network was read was "the vertices they have". The count shows
  that this rule puts the read-out at a disadvantage that has nothing to do with lanes; see "the tracer's lead" below.
- **A frame whose graph matches nothing** has GEO 0 and no TOPO number, and their mean leaves it out; every result says on how many
  frames each number is defined.

**The stored VAL outputs (2026-12-27).** `compare run` and `compare road` read what the runs stored; nothing was predicted again, no
GPU was used. All 873 VAL frames of the 22 scenes, two seeds of each output, **each output with the vertices it has**; per cent, with
the 95 % interval over the 22 scenes drawn with replacement. The last column is the number of frames JTOPO is defined on; SDA is
defined on 776 frames in every row of ours, the other three numbers on all 873.

| output | seed | GEO F1 | TOPO F1 | JTOPO F1 | APLS | SDA | JTOPO on |
|---|---|---|---|---|---|---|---|
| our score ground truth (the ceiling) | | 100.0 | 100.0 | 100.0 | 99.7 (99.6 to 99.8) | 61.3 (52.9 to 71.0) | 760 |
| champion `E503.memory` | 0 | 75.1 (69.8 to 79.5) | 63.2 (57.7 to 68.0) | 54.0 (48.2 to 59.4) | 67.0 (58.3 to 74.7) | 24.7 (18.4 to 31.8) | 742 |
| | 1 | 75.3 (69.7 to 80.1) | 64.4 (58.4 to 69.7) | 53.7 (47.8 to 59.0) | 65.9 (57.2 to 73.4) | 25.2 (19.4 to 31.4) | 730 |
| base v2 `E479.a` | 0 | 73.5 (68.0 to 78.4) | 62.0 (56.4 to 67.5) | 51.9 (45.6 to 57.8) | 64.1 (56.3 to 71.6) | 21.4 (15.9 to 27.0) | 724 |
| | 1 | 72.8 (66.8 to 78.1) | 61.2 (54.9 to 67.1) | 51.2 (44.2 to 57.6) | 63.6 (55.6 to 71.4) | 21.7 (16.3 to 27.4) | 733 |
| `E477.forkall` (champion until 2026-12-25) | 0 | 71.7 (65.8 to 76.7) | 59.7 (53.9 to 64.9) | 50.4 (44.4 to 55.6) | 61.2 (52.9 to 68.8) | 19.3 (14.3 to 25.0) | 737 |
| | 1 | 72.5 (66.8 to 77.7) | 61.0 (55.0 to 66.6) | 50.5 (43.4 to 56.5) | 61.9 (53.8 to 69.7) | 20.5 (15.4 to 25.8) | 726 |
| the tracer's graph, `E489.tracer` (`tracer_marks2`) | 0 | 80.9 (73.5 to 86.9) | 74.3 (66.3 to 81.1) | 64.7 (56.0 to 72.4) | 68.6 (59.5 to 76.8) | 24.1 (18.9 to 29.5) | 748 |
| | 1 | 81.2 (74.8 to 86.7) | 74.6 (67.8 to 81.1) | 64.0 (55.7 to 71.2) | 69.2 (60.7 to 77.2) | 24.0 (18.8 to 29.8) | 745 |
| CGNet, 110 epochs, published: cameras, all 150 scenes, 6,019 frames | | 63.9 | 53.2 | 43.3 | 41.4 | 14.5 | |

The outputs were scored on the same frames, so one output against another is read scene by scene: the mean of the two seeds, the same
scenes drawn for both sides (10,000 draws), from the values the result files keep for every frame. In points:

| difference | GEO F1 | TOPO F1 | JTOPO F1 | APLS | SDA |
|---|---|---|---|---|---|
| champion `E503.memory` minus base v2 | +2.1 (+1.2 to +3.0) | +2.2 (+1.1 to +3.3) | +2.3 (+0.8 to +3.8) | +2.6 (+1.3 to +3.9) | +3.4 (+1.8 to +5.2) |
| champion minus `E477.forkall` | +3.1 (+2.2 to +4.1) | +3.4 (+2.4 to +4.4) | +3.4 (+2.0 to +4.9) | +4.9 (+3.3 to +6.5) | +5.1 (+3.4 to +6.9) |
| base v2 minus `E477.forkall` | +1.0 (+0.6 to +1.6) | +1.2 (+0.7 to +1.9) | +1.1 (+0.2 to +2.0) | +2.3 (+1.4 to +3.4) | +1.7 (-0.0 to +3.6) |
| the tracer's graph minus champion | +5.9 (+4.0 to +7.5) | +10.7 (+8.3 to +12.8) | +10.5 (+7.2 to +13.3) | +2.5 (+0.1 to +4.6) | -0.9 (-3.1 to +1.1) |
| the tracer's graph minus base v2 | +7.9 (+6.5 to +9.0) | +12.9 (+11.1 to +14.3) | +12.8 (+10.7 to +14.6) | +5.1 (+3.1 to +6.7) | +2.5 (+0.4 to +4.8) |

- **The three networks** stand in the order `E503.memory`, base v2, `E477.forkall`, 1.0 to 5.1 points apart; of the fifteen intervals
  only one holds 0 (SDA, base v2 minus `E477.forkall`). The champion is ahead of base v2 on GEO in 18 of the 22 scenes. All three are
  written by the same read-out, so the rule of the vertices moves them alike: the champion's lead over base v2 holds at equal
  spacing ("The rows at equal spacing" below).
- **The tracer's lead in these rows is mostly how the vertices are spaced, not lanes.** The master chat found this on 2026-12-27,
  after the rows above were written; the counts of this bullet are its own and were not repeated here. All of the lead is recall:
  paired over the scenes GEO recall is +12.9 and +12.7 points for the two seeds, precision about -2. By geometry the two outputs
  cover nearly the same: of the ground truth's vertices 15.7 % lie farther than 0.5 m from the champion's lines and 14.0 % from the
  tracer's (291 frames). And with both outputs written with a vertex at even distances the lead on GEO and TOPO is gone (73 frames,
  every 12th, one seed, APLS left out; GEO / TOPO / JTOPO F1):

  | vertices | champion `E503.memory` | the tracer's graph |
  |---|---|---|
  | their own | 75.2 / 63.5 / 53.0 | 81.5 / 75.1 / 64.8 |
  | every 0.48 m | 79.3 / 70.5 / 58.7 | 79.7 / 71.6 / 61.3 |
  | every 0.50 m | 81.1 / 73.9 / 61.9 | 81.3 / 74.8 / 64.9 |
  | every 0.25 m | 80.6 / 72.7 / 60.6 | 80.8 / 73.4 / 64.4 |

  The cause is the count above ("Their GEO and TOPO count nodes"), made by this session after the master chat's finding: with their
  own vertices the champion's graph has 3.29 nodes a metre after their cutting and the tracer's 3.82, against 3.70 of the ground
  truth. The read-out is under-counted, the tracer about right. The tracer's graph also has 7 % more line in the patch on those
  frames (255 m a frame against 237 m). So the two rows "the tracer's graph minus ..." above are no statement about lanes, and the
  rows of the three networks with their own vertices read too low by the same cause.
- **The rule from now on**: every output is written with a vertex every 0.496 m, the median spacing of the protocol's own ground truth
  (`--spacing 0.496`; the median was measured before any VAL score). Their code then cuts it as it cuts the ground truth (88 % of
  the segments against 85 %), and the champion and the tracer have the same nodes a metre (3.79 and 3.78). Said openly: this rule
  replaces "the vertices they have" after scores were seen, and the master chat had seen the 73-frame readings above before it
  proposed it. Both kinds of row are kept and named; the tracer against the champion is given as a paired difference at equal
  spacing only.
- **The rows at equal spacing** (2026-12-27): the same stored outputs, the same 873 frames, every line written with a vertex every
  0.496 m; per cent, with the 95 % interval over the 22 scenes. SDA is defined on 776 frames in every row.

  | output, a vertex every 0.496 m | seed | GEO F1 | TOPO F1 | JTOPO F1 | APLS | SDA | JTOPO on |
  |---|---|---|---|---|---|---|---|
  | our score ground truth (the ceiling by this rule) | | 97.1 (96.8 to 97.5) | 93.9 (93.2 to 94.6) | 90.4 (89.2 to 91.6) | 99.9 (99.7 to 100.0) | 61.3 (52.9 to 71.0) | 760 |
  | champion `E503.memory` | 0 | 80.5 (74.6 to 85.6) | 73.3 (66.4 to 79.3) | 62.6 (55.5 to 69.3) | 66.6 (58.0 to 74.4) | 24.7 (18.4 to 31.8) | 746 |
  | | 1 | 80.0 (73.9 to 85.2) | 72.7 (65.7 to 78.8) | 62.0 (55.4 to 68.0) | 65.5 (57.0 to 73.0) | 25.2 (19.4 to 31.4) | 745 |
  | base v2 `E479.a` | 0 | 78.3 (72.4 to 83.8) | 70.9 (64.3 to 77.2) | 60.1 (52.7 to 67.1) | 63.7 (56.0 to 71.3) | 21.4 (15.9 to 27.0) | 739 |
  | | 1 | 77.7 (71.2 to 83.6) | 70.1 (62.9 to 77.0) | 58.8 (50.9 to 66.0) | 63.2 (55.2 to 70.9) | 21.7 (16.3 to 27.4) | 742 |
  | the tracer's graph, `E489.tracer` (`tracer_marks2`) | 0 | 80.6 (73.2 to 86.5) | 73.7 (65.8 to 80.5) | 64.8 (55.9 to 72.4) | 68.6 (59.5 to 76.8) | 24.1 (18.9 to 29.5) | 746 |
  | | 1 | 81.0 (74.6 to 86.4) | 74.0 (67.2 to 80.4) | 63.6 (55.1 to 70.8) | 69.2 (60.7 to 77.2) | 24.0 (18.8 to 29.8) | 745 |

  The mean of the two seeds: champion 80.2 / 73.0 / 62.3 / 66.1 / 25.0, base v2 78.0 / 70.5 / 59.4 / 63.4 / 21.5, the tracer's graph
  80.8 / 73.9 / 64.2 / 68.9 / 24.1. `E477.forkall` was not scored at this spacing. The sets were scored in two blocks: the first
  ended itself at 20:39, three minutes into seed 1 of base v2, when the graphics card became free (the rule agreed with the master
  chat; no part of a set was kept); the ceiling and seed 1 of base v2 followed from 20:46.

  One output against another, scene by scene as above (the mean of the two seeds on both sides), in points:

  | difference, both sides at 0.496 m | GEO F1 | TOPO F1 | JTOPO F1 | APLS | SDA |
  |---|---|---|---|---|---|
  | the tracer's graph minus champion | +0.6 (-0.8 to +1.8) | +0.9 (-0.5 to +2.3) | +1.9 (-0.5 to +3.9) | +2.8 (+0.5 to +4.9) | -0.9 (-3.1 to +1.1) |
  | champion minus base v2 | +2.2 (+1.4 to +3.1) | +2.5 (+1.6 to +3.4) | +2.9 (+1.5 to +4.3) | +2.7 (+1.3 to +3.9) | +3.4 (+1.8 to +5.2) |
  | the tracer's graph minus base v2 | +2.8 (+1.7 to +3.8) | +3.4 (+2.4 to +4.3) | +4.7 (+3.3 to +6.1) | +5.5 (+3.6 to +7.1) | +2.5 (+0.4 to +4.8) |

  | the same output: 0.496 m minus its own vertices | GEO F1 | TOPO F1 | JTOPO F1 | APLS | SDA |
  |---|---|---|---|---|---|
  | our score ground truth (the ceiling) | -2.9 (-3.2 to -2.5) | -6.1 (-6.8 to -5.4) | -9.6 (-10.8 to -8.4) | +0.2 (+0.1 to +0.2) | 0.0 |
  | champion | +5.0 (+4.4 to +5.7) | +9.2 (+7.9 to +10.4) | +8.5 (+7.2 to +9.7) | -0.3 (-0.5 to -0.2) | 0.0 |
  | base v2 | +4.9 (+4.3 to +5.4) | +8.9 (+7.7 to +9.9) | +7.9 (+6.8 to +8.9) | -0.4 (-0.6 to -0.2) | 0.0 |
  | the tracer's graph | -0.2 (-0.3 to -0.2) | -0.6 (-0.7 to -0.5) | -0.2 (-0.4 to +0.1) | +0.0 (-0.0 to +0.1) | 0.0 |

  - **The tracer's graph and the champion are level on GEO, TOPO and JTOPO**: the three intervals hold 0, and the tracer's graph is
    ahead on GEO in 15 of the 22 scenes, on TOPO in 14 (with their own vertices: 21 and 21). Of the lead of 5.9 GEO and 10.7 TOPO
    points in the rows above, 0.6 and 0.9 are left.
  - **On APLS the tracer's graph is ahead by 2.8 points** (0.5 to 4.9; 17 of the 22 scenes), as it was with its own vertices (2.5):
    APLS compares path lengths and moves by 0.4 points at most under the rule. By seed it is +2.0 (-1.0 to +4.6) and +3.7 (+1.7 to
    +5.6): a small lead, clear in one seed of two. SDA is the same to the last digit under both rules, and its difference between
    the two outputs holds 0.
  - What is left of the tracer's lead is recall again: GEO recall +2.4 (+0.9 to +3.7), GEO precision -1.4 (-2.9 to +0.1). That fits
    the 7 % more line its graph has in the patch.
  - **The champion's lead over base v2 holds at equal spacing**: 2.2 to 3.4 points on all five numbers, every interval clear of 0,
    on GEO in 20 of the 22 scenes and on TOPO in 21. With their own vertices it was 2.1 to 3.4 points, in 18 and 16 scenes. The lead
    is no effect of the read-out's spacing.
  - **The tracer's graph is ahead of base v2 on all five numbers** at equal spacing, by 2.5 to 5.5 points, every interval clear of 0
    (SDA: +2.5, +0.4 to +4.8).
  - The rule lifts every output of the read-out by 5 GEO, 9 TOPO and 8 JTOPO points and leaves the tracer's graph where it was (-0.2
    to -0.6). So the level of a row of ours under this protocol is set by the writing of the lines as much as by the network, and a
    comparison with a published row has to say how each side's lines are written.
  - JTOPO and SDA are defined on no frame of one VAL scene (`scene-0271`): those two are compared over 21 scenes.
- **What the rule costs a perfect graph**: our score ground truth written every 0.496 m reads GEO 97.1, TOPO 93.9, JTOPO 90.4, APLS
  99.9, SDA 61.3 on all 873 frames (100.0 / 100.0 / 100.0 / 99.7 / 61.3 with its own vertices, which are the ground truth's): the
  vertices no longer sit on those of the ground truth, and precision and recall both fall (GEO precision 96.7, recall 97.6). So a
  row at 0.496 m is read against 97 / 94 / 90, not against 100: the champion's 80.2 / 73.0 / 62.3 and the tracer's 80.8 / 73.9 /
  64.2 stand below that ceiling by 17 / 21 / 28 and 16 / 20 / 26 points. The 22-frame look taken before the sets read 97.2 / 93.6 /
  91.5 / 99.7 / 60.6.
- **The level itself depends on the writing.** Between 0.48 m and 0.50 m the 73 frames move the champion by 1.8 GEO and 3.4 TOPO
  points, and its own vertices read 4 to 6 GEO points lower than any even spacing. The distance to a published row carries the same
  caveat: every method writes its lines its own way.
- The protocol reads 30 m x 60 m around the car only: nothing here speaks about the far range of our own 100 m x 100 m.
- **Seeds**: seed 1 minus seed 0 lies between -1.1 and +1.4 points on every number of every output, and its interval holds 0 in 19 of
  the 20 cases (TOPO of `E477.forkall`: +1.4, 0.2 to 2.6). At 0.496 m it lies between -1.2 and +0.7 for the champion, base
  v2 and the tracer's graph, and its interval holds 0 in 14 of the 15 cases (JTOPO of the tracer's graph: -1.2, -2.0 to -0.3). Two seeds show
  that the differences above are not one seed's luck; they are no interval over seeds.
- The intervals are over these 22 scenes, the ones our designs were chosen on by our own measure: a difference found here is a
  difference on VAL.
- **What differs from the published test** (section 7 in full); no row of ours is a claim of a rank:
  - *Scenes*: 22 of the 150 official validation scenes, 873 of the 6,019 frames (14.5 %), and they are the scenes our designs were
    chosen on, by our own measure. The published row is all 150.
  - *Sensors*: six cameras and five radars. Every published row is camera only.
  - *Encoder*: a frozen GaussianCaR, which learned seven dense map layers on the 700 training scenes (none of validation): more map
    supervision than the centreline graph the others learn from, and another backbone.
  - *Training scenes*: ours learned on 212 of the 700 training scenes (30 % of the frames), on our convention and for 100 m x 100 m;
    theirs on all 700 for this patch. That one is against us.
  - *SDA*: a perfect graph reaches 61.3 here (the ceiling row), so the champion's 25.0 is 25.0 of 61.3. Whether the published 14.5
    was scored against a ground truth with the same self-linked nodes is not known (stage B).
  - Only their network on the same frames makes the published row and ours one test (stage B).
- **Which code scored what.** The ceiling and the champion's seed 0 were scored by the suite as first merged (`9b0baf68`), the seven
  other sets by the reviewed one (`62c6d695`). Before the sets the reviewed suite scored base v2, seed 0, on 22 frames again: all ten
  numbers of the set agree with those of the first version to five digits. The seven sets at 0.496 m were scored by the reviewed
  suite too, with `--spacing 0.496` and no change of code.
- A look at 22 frames (every 40th row, one frame a scene) came before the sets. It read 2.5 to 4.1 points lower on GEO than all
  frames of the same output: one frame a scene is no stand-in for the set, and those rows are not kept here.
- The protocol's ground truth of the 873 frames takes 43 s to build, a set of 873 frames 20 to 31 minutes with six processes. The
  result files are in `<runs>/lane_center/protocol_cgnet/` (`compare table` prints them beside the published rows).

**Not measured**: stage B, their network on the same frames, which alone makes the published row and ours one test. **The owner
decided on 2026-12-31 to leave it out**: the comparison stays as it is, the suite `NuscenesCompare/` run by hand, our rows beside the
published ones, and every row of ours says "22 of 150 scenes, camera + radar". So a lead over CGNet can be shown, its size cannot be
claimed. Were it ever wanted: `cgnet_ep110.pth` is 467 MB, PyTorch 1.9.1 for the second environment 2.0 GB, and their network reads the
CAN bus files, which are not here (their converter writes zeros without them). No output was scored on TRAIN scenes. `E477.forkall` was not scored at 0.496 m. This session scored no other
spacing (the master chat's 73 frames at 0.48 m, 0.50 m and 0.25 m are in the bullet on the tracer's lead).

**One slip, said openly**: an early look at `poses_val.npz` printed its first two rows (position, map id, scene number, time stamp), and
those rows belong to TEST. No frame, ground truth or prediction of TEST was read. Since then the tool refuses the TEST split, and the
suite refuses its sample tokens.

## Sources, and how each fact was checked

Read on 2026-12-19 through a page-reading tool (it returns extracts, long pages in parts; "as read" above marks what rests on it alone):
arXiv 2303.08815v3 (LaneGAP: sections 4, 5, tables 1, 7, 8, 13, 14), `github.com/hustvl/LaneGAP`, `github.com/hustvl/MapTR` (branch
`maptrv2`, LICENSE, issues 100, 184, 193); arXiv 2407.11337 (CGNet: sections 4.1 - 4.4, tables 1 - 3) and `github.com/XiaoMi/CGNet`
(README, LICENSE, `topo_eval/topo_evaluator.py`, `geotopo.py`, `topo_metrics.py`, `projects/configs/cgnet/cgnet_ep110.py`,
`datasets/nuscenes_map_dataset.py`); arXiv 2511.06272 (LaneDiffusion, table 1; the first half of the page word for word); arXiv
2304.10440 and `github.com/OpenDriveLab/OpenLane-V2` (README, `data/README.md`, `docs/metrics.md`, LICENSE, issue 76),
`github.com/OpenDriveLab/TopoNet` (README); arXiv 2402.08207 (RNTR), 2401.17609 (LaneGraph2Seq), 2507.04822 (SeqGrowGraph, table 1),
2110.01997 (STSU), `github.com/fudan-zvg/RoadNet` (README, LICENSE), `github.com/ybarancan/STSU` (README, LICENSE); arXiv 2308.12570
(StreamMapNet, section 4.1) and its `tools/data_converter/nusc_split.py`, `tom-roddick/mono-semantic-maps` `src/data/nuscenes/splits.py`;
arXiv 2312.06420 (Lilja et al., table 2) and `github.com/LiljaAdam/geographical-splits`; arXiv 2308.05736 (MapTRv2, table 17, in the
tool's summary only); arXiv 2602.08784 and `github.com/santimontiel/gaussiancar` (configs, split lists).
Not read: CGNet's supplement (its paper gives no thresholds; the values above are those of its code), `apls.py` beyond its head, the
code that turns CGNet's network output into the scored graph, the split lists of OpenLane-V2 subset B, the list of RNTR's own split.
Counted here: the scenes of section 5; our split against the devkit's lists. From this repository: `literature/papers/` TP03, TP04, TP09,
TP29, TP30, GR14, GR15, VM46, SN02, `literature/deep/TP04_lanegap.md`, `net/prep/foundation/README.md`, `datasets/nuscenes/README.md` and
`manifest.json`, `HANDOVER.md`, `GtGenerator/AGENTS.md`.
