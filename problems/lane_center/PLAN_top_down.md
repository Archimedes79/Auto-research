# The top-down path: line forms on top of the bottom-up nodes

Status 2026-12-20: a concept, read once by a critic (numbers against the sources, then the design; its findings are worked in). Nothing
is built, no card is written, no run is asked for. It continues `PLAN_lane_tracer.md` (the tracer through E489 and step 0) and
`PLAN_token_tracer.md` (the token-reading tracer, E492) and is the "version 3" that plan calls its large and risky part. The left
column of the sketch (the bottom-up path) is the work of the chat "Experiment III Bottom-up detection algorithm" (branch
`lane/open-ends`, E490 / E491); this plan takes that path's output as its input and says what it needs of it. E492 stays with its chat
(worktree `tracer-iii`), which handed over what exists for the right column on 2026-12-20.

## The owner's sketch (2026-12-20)

Earlier the same day, to the E492 chat (as that chat relays it): "build bottom up nodes in a 2m grid, which are pulled towards the lane
center and classified into different types and then a tracer should build a graph with control points in fixed distances and maybe a
number of points max by cross attenting into that node data. All E2E trained." Then, with the drawing below, to this chat:

"Please understand the concept, select from literature and previous code how to code it. Consider E2E differentiable solutions only. Make
a concept, understand here the difference between bottom up only and top down where the top down path introduces constraints and
connections over longer distances than a 2x2m node grid."

```
Bottom up                                          Top down, "line forms"
pyramid -------------------------------------+
2 x 2 m node gen                             |     start splines with 4 points close to the vehicle
pull to the lane centre                      |     cross attend (m x)        <- nodes + conn
merge                                        |     extend, split, merge <--+
pull to the lane centre                      |     cross attend -----------+  (o x)
classify: split, merge, normal, stop, start  |     self attention (u x)
top-K                                        +---> refinement cross attention <- pyramid
self attention (n x)                               bottom-up top-down lane-centre graph
connect prob
nodes + conn -> bottom-up lane-centre graph
```

## The difference: what each path can say

| | bottom up | top down |
|---|---|---|
| the unit | a node in a 2 m cell | a line: a spline through control points, 10 to 100 m long |
| what one decision covers | a cell (exists, place, heading, flags) or a pair of nodes (a link: up to 8 m, or one long link across a crossing) | a lane from its start to its end, or an event on it (start, end, split, merge) |
| how a lane comes about | links are chained at the read-out; nothing the network says holds thirty nodes together as one lane | a slot is a lane: inside it is connected by construction, only its events can be wrong |
| the form | every node is placed by itself; the curve loss ties two nodes at a time | Catmull-Rom: smooth by construction, the distance of the control points bounds the bend |
| a crossing | no node inside (the node ground truth); the way through is ONE long link from edge to edge, decided at once | the line walks through with a memory and reads the exits 20 to 30 m ahead |
| a fork, a merge | a flag of a node and a second link | a child line starts ON its parent's control point: the place and the tangent are shared |
| between lanes | nothing | lines see each other: lanes side by side, the branches of a fork, two lines on one lane |
| the order | every cell at once, near and far alike | from the car outward: what is sure near the car carries what is unsure far away |
| what it finds | all that shows locally, wherever it lies | only what is tied to its seeds |

So the two are not two ways to the same output. Bottom up is evidence (where is a lane centre), top down is form (which lanes are there,
how do they run on, where do they part and meet). The constraints the top-down path adds are those a 2 m grid has no place for: one
identity over tens of metres, a smooth course, a way through a crossing, a fork as one place shared by two lanes.

**This project's numbers behind the table.**
1. *Counting.* A frame holds 604 m of lane in 19 pieces, which are 11 lines of 53 m in the mean (5 % are longer than 109 m), with 3.8
   pieces that split and 3.9 that merge (TRAIN ground truth, 211 frames; "Measured for this plan"). The bottom-up path says a frame with
   about 180 nodes (265 with nodes inside crossings; another count, VAL, `PLAN_token_tracer.md`) and a link at each. A line of 53 m is 26
   links in a row: were each right with 0.98 independently, 59 % of such lines would be whole (0.98^26; an illustration, the 0.98 is
   assumed and the errors are not independent). The top-down path has 11 lines and about 8 events to get right.
2. *The form.* Kinks above 8 degrees: 0.095 in the champion's lane graph, 0.031 in the graph of a tracer on the same frozen network
   (`PLAN_lane_tracer.md`, the probe, VAL). The scorer's heading error does not show it there (8.3 against 9.0 degrees); on E486's
   networks, trained with the tracer's loss, the tracer's graph reads 7.5 and 7.2 degrees.
3. *The crossing.* The lane graph has no way for 18 % of the ground truth's junction connectors (`PLAN_road_tokens.md`, section 20). From
   the bottom-up chat's E491 (its card in the worktree `open-ends`, not on `main`): junction recall 0.57 to 0.59; of 7,914 missed
   junctions (four runs pooled) 41 % miss one arm or more, and the missing arm is a LONG link through a crossing in 0.91 of those that
   miss one arm and 1.00 of those that miss more.
4. *Near and far.* Within 30 m of the car .958 of the champion's links are right, beyond 30 m .786; 86 % of the wrong links lie beyond
   30 m (`HANDOVER.md`, "Know").
5. *What a line read-out read so far* (E486's networks, VAL, diagnostics; `PLAN_lane_tracer.md`). The tracer's graph is +0.053 / +0.049
   topo F1 above the same networks' lane graph and finds more lane (lanes found 0.82 against 0.76 for the champion). Its junction F1 was
   BELOW the lane graph's (0.435 / 0.425 against 0.541 / 0.542) until its forks and merges were put on the node head's split and merge
   nodes (then +0.100 / +0.104). So the lines found more lane, with inputs of their own (1 m pixel maps, their own seeds, a second pass
   worth +0.025), and the place of the junctions came from the bottom-up nodes.
6. *What an exchange at node level did not gain.* Iterative wiring with messages along the soft links: +0.007 (E392, TIE, its cost bar
   missed). A road-level graph beside the lane graph with joint attention: "the exchange earns nothing" (E473).

**What is measured and what is this plan's bet.** Measured: a line read-out finds more lane and draws it smoother, and it needs the nodes
to place its junctions. Not measured: that this comes from the line FORM and not from the tracer's extra inputs; points 5 and 6 do not
part the two, and the reads of T2 and T4 below are themselves messages between token sets, the kind E392 and E473 found small. The bet:
what pays is the output being lines, each with one state from start to end, and events that are places on lines.

**Where the top-down path as built loses** (step 0, `PLAN_lane_tracer.md`; E489.tracer_s0, VAL):
- in the tracker and its rule steps: with ideal maps, seeds and marks the trained tracker reads topo / junction F1 0.933 / 0.758 where
  ideal traces through the same join read 0.973 / 0.894 (how much of that is the step's own choices and how much is what the join makes
  of imperfect traces was not parted), and the join stops at 0.894 on ideal traces;
- in its time: 49.5 ms a frame, of which 59 tracker steps one after the other and 20 ms of Python on the host (seeds, second pass, join);
- in the road head's 1 m pixel maps: ideal ones would add 0.084 topo F1, most of it lane the maps do not show (lanes found 0.818 to
  0.946);
- reading the node tokens (E492 `tok2`, seed 0; one seed of another chat's experiment, not judged; told by its chat and the master chat):
  the tracer's graph reads 0.842 / 0.652 on the node head's marks against 0.840 / 0.649 for E489.tracer_s0, so the topo F1 stands; on
  the step's OWN fork and merge points it reads 0.843 / 0.679 (no score file of it was found in the run folder). If the +0.030 junction
  F1 holds, it is the first sign that event points a step learns work, which T3 below relies on;
- the tracer's loss may hardly shape the nodes: at the first step of its loss in that run the gradient on the node head through the
  token was 5.7e-06 at 1/2000 of the weight, about 0.01 at full weight, against 1.7 for the node head's whole gradient. One step, with
  an untrained tracker; no later step is logged.

**What the top-down path cannot do: reach.** On the TRAIN ground truth, the share of the lane length in the window that is tied to a
seed, with every event found and no limit of rounds or slots (a ceiling):

| seeds: the pieces that pass within | pieces seeded a frame (mean / 95 % / most) | reached forward only | forward and backward | with branches both ways | frames that miss more than 10 % |
|---|---|---|---|---|---|
| 5 m of the car | 3.0 / 6 / 8 | 28 % | 54 % | 82 % | 44 % |
| 10 m | 4.5 / 9 / 13 | 34 % | 67 % | 88 % | 40 % |
| 15 m | 6.1 / 12.5 / 18 | 39 % | 78 % | 93 % | 29 % |
| 20 m | 7.7 / 15.5 / 21 | 41 % | 83 % | 94 % | 23 % |

Two consequences. (1) "Start close to the vehicle" needs growth AGAINST the travel direction and branches in both directions: with the
travel direction alone the lines reach four tenths. No step is trained to walk against the travel direction today (T3, "The tail").
(2) Even at the ceiling 6 % (20 m) to 7 % (15 m) of the lane length, and more than a tenth of it in a quarter of the frames, is tied to
nothing near the car inside the window. That part stays with the bottom-up graph, or gets a seed of its own.

## The left column against what is built

| sketch | built | open |
|---|---|---|
| pyramid | `net/model/pyramid.py`: features at 0.5, 1, 2, 4, 8 m; `centre1` (1 m: on a lane, direction, offset, six event heats); `lines05` | |
| 2 x 2 m node gen | `net/model/qnodes.py` `NodeHead`: per cell existence, 8 flags, an offset of up to 1 m, heading, a node token (128 wide in base v2) | nodes inside crossings (the bottom-up chat) |
| pull to the lane centre | inside the node head: the offset, and a refinement that samples the 1 m and 0.5 m features at the pulled place. After the head: `net/model/qsnap.py` `snap` onto `centre1`, soft, in the delivery only | the snap is not in the trained forward (R6: the network is trained without it) |
| merge | `qmnms.matrix_nms_logit` over the 8 neighbour cells, trained with. `qthin.soft_nms` (1.4 m along and across, same heading), delivery only. In the trained forward: E481 a TIE (topo F1 +0.014, junction F1 -0.010, the guard broken); E489 `step` against `tracer` +0.003 topo and -0.017 junction F1 on both seeds (no verdict of its own) | a merge that moves nodes is not built; for the learned layer (E485) a critic and a CPU probe found no detectable gradient, it was not started |
| pull to the lane centre, again | not built: today's merge damps a node and moves none, so a second pull has nothing to do | goes with a merge that moves |
| classify | the 8 flags of the node head (stop, exit, split, merge, start, end, window in / out), before the top-K as in the sketch; the token head's seven-way type after it | |
| top-K | `lane_tokcache.select_tokens`: the 512 strongest, a named budget | |
| self attention (n x) | `net/model/jtoken.py` `JTokenHead`: three layers, a bias from the pair's geometry, an allowed-pair gate | |
| connect prob | `wiring_logp`: per source a softmax over successors and a none slot, short and long links | |
| nodes + conn -> graph | `lane_readout`: four thresholds; two soft output layers | |

The left column stands, up to the order of three steps. What the top-down path needs of it, whatever the bottom-up chat changes: per
token its place, heading, existence and flags, a content vector and the wiring's probabilities; later its lateral uncertainty. And ONE
token set for both paths: today the lines are trained on the tokens before the delivery's close-token step, which takes 14.7 % of the
tokens with existence above 0.5 below it, while the lane graph is delivered after it. The lines read the token head as it was trained;
the lane graph's delivery steps come after and do not feed them.

## The top-down path, block by block

All of it works on tensors of fixed shape. The budgets: S = 24 seed slots, M = 8 new child lines a round, o rounds, L = S + M o line
slots (so the slots cannot run out), at most C = 4 + 8 o control points a line at a fixed distance (the owner's "control points in
fixed distances and maybe a number of points max"). With 3 m between the points and o = 9: L = 96, C = 76; with 6 m and o = 6: L = 72,
C = 52. Step 0 sets them from the demand. Inside the path nothing is cut by a threshold: a line has an existence and a control point an
alive share, and both weigh what follows. Low offers still take slots; that is waste, not a choice.

**A line** is a slot with: its control points and their alive shares; two growing ends, the head (with the travel direction) and the tail
(against it), each with the tracer's state (the last three points, heading, curvature, a memory); a class per control point (plain,
split, merge, end); an existence and a score; a start pointer and an end pointer (none, or a control point of another line).
**The graph** is the lines and their pointers. A split is a child's start pointer on its parent's control point; a merge is an end
pointer on another line. The place is shared, so a fork cannot sit metres from where its lanes part, as the join left it (forks 4.2 m
late, merges 3.8 m early in the median, before the rules `part` and `marked` moved them).

### T1 Seeds: "start splines with 4 points close to the vehicle"
- A seed is the point of a lane nearest to the car, for a lane that passes within R = 20 m. It lies where the bottom-up path is best,
  and a node can nearly tell it of itself: its place is across its heading (pos . dirv near 0), or it is a lane's start or end (a lane
  that bends can have two such places; the nearer one is meant).
- Code: a seed head on the tokens, `logit = MLP(content, pos . dirv, |pos|, flags)`, with a soft window on |pos|. Target: 1 for the token
  whose cell holds the nearest point of a ground truth line, 0 else; assigned by the grid like every node output, no matching. Its
  loss trains the seed head and, through the content, what lies under it. The logit goes through the node stage's soft Matrix-NMS
  (`qmnms`), so neighbouring cells of one lane do not fill the slots; what still doubles is left to the cover of T3. The S strongest
  become seed slots (a named budget like the 512); a seed's existence is its probability.
- The four points: 4.5 and 1.5 m behind and ahead of the token along its heading. Catmull-Rom draws the middle segment, so the seed's
  place lies on the line from the first moment, and both ends have the three points a step needs.
- R is a knob between the two paths: at 20 m the lines can reach 94 % and far lanes come through forks; without a limit every line has
  its own seed, but the far seeds are bottom-up finds where the bottom-up path is weakest.
- Replaces `road_readout.seeds` (maxima of the entry heat, the car seed) and `cover_seeds` (the second pass: a third of today's time).
- Not taken: learned anchor queries under a matched assignment (MapTR: Hungarian; CLRNet's priors: a dynamic top-k). R8 allows it, but a
  matched sparse decoder lost here (E31 / E32: 0.058 F1 below heat map plus tracer), and a seed has a place to be assigned by.

### T2 Cross attend to the nodes and their connections (m = 2)
The read of `RoadHead.attend` (`net/model/road.py`), at both ends of every seed: a softmax over all tokens and a none slot,
`logit = query . key + window + log(existence + 1e-3)`, the window a Gaussian in the line's own frame (along, across, same heading),
four heads at 0, 6, 20 and 30 m ahead. After a read: the memory (a GRU), then bounded corrections across and in heading. Twice with the
same weights, the first point detached and with a loss of its own (as `tok2`). New against `tok2`:
- **What is read: the nodes after they saw each other.** The token head's last embedding (128 wide in base v2; today it is not in the
  head's outputs, and `LaneNet.roads` does not run the token head) in the place of the node head's token.
- **"conn": the wiring as a map of where the lanes go.** With W the wiring's probabilities (K x K, the none slot left out) and a read's
  weights a over the tokens, `a W` is where the bottom-up graph goes on from what the line stands on, `a W^T` where it comes from; W^2,
  W^4, W^8 by squaring once a frame. Used as a value (the content of the successors, `(a W) V`; TopoSD's form) and as a bias of the far
  heads, `beta log(a W^k + eps)` with beta starting at 0 (then the read is today's). W itself is read without a gradient in both uses at
  first; the gradient reaches the token head through V.
- **The lateral uncertainty of a node**, once the bottom-up path has it: `-log sigma` as a bias. The line trusts nodes whose place is
  sure and its own form where it is not; the owner on 2026-12-20, as the bottom-up chat relays it: "reflect a massive position
  uncertainty in intersections and preferring connections between nodes with low lat uncertainty".

### T3 The loop: extend, split, merge; cross attend (o rounds)
One round is one batched call for every growing end of every line:
1. **Extend.** Propose the next CHUNK of 4 control points by constant curvature (the step's prediction), a fixed distance apart.
2. **Cross attend.** Read the tokens at the four proposed points (near heads at each, far heads from the last one), as in T2. The loop
   reads the nodes only: the 1 m pixel maps of the road head, which today's step samples and leans on, are not in it (`tokonly2` is that
   step, built and tested, trained in no run). What they carried is asked of the nodes here and of the pyramid in T5.
3. **Correct and say**, per point: the bounded corrections; goes on (the running product is the alive share); the ways on (left /
   straight / right); another lane joins here; where a fork or a merge lies between two control points, its offset along the line
   (`tok2`'s form). The distance: 3 m is what every trained step has; 6 m halves the rounds and costs 0.003 topo and 0.025 junction F1
   on ideal traces. An arm, by E492's verdict: the step says its stride and its control point IS the event (`land2`, in training now).
4. **Split: every way on is a child, and the end stops.** Where a control point says two or more ways on, the end's alive share is
   spent there by that probability, and each way said becomes a child: a slot whose first three points and memory are its parent's rows
   WITH their gradient, its existence the parent's alive share there times the way's probability. The parent chooses nothing; today's
   read-out takes one way by an argmax and clones the row for the others under `no_grad`. Where another lane joins, the end goes on and
   a child may start that grows back along the joining lane. The M most probable offers of a round get that round's slots.
5. **Merge: who keeps a lane.** Every round each line splats its alive samples softly onto a grid, with their heading. A point of line i
   that lies on a line j of higher rank loses its alive share, `alive_i(c) * (1 - rank_ij cover_ij(c))`, with
   `rank_ij = sigmoid(score_j - score_i)` from a learned score per line. One bilinear splat and one `grid_sample` a round, not all pairs
   of points. A line that runs onto another ends there; of two seeds on one lane one fades; neither keeps offering children. This soft
   step stands for three cases the join decides by rule today.

**The tail.** An end that grows against the travel direction is the same step on the turned graph: the tokens' headings negated, their
flags swapped (split / merge, start / end, window in / out), a bit for the direction, and ways of the ground truth run backwards as
targets. `road_targets.backward_graph` makes such ways, but as an augmentation that turns the whole frame, off by default
(`stage2.backward`) and in no kept network (E487, the one run with it, broke a guard and could not say why). So tail growth is unbuilt
and untrained, and the sketch's start at the vehicle does not work without it.

**How many rounds.** A round reaches 12 m at each end at 3 m between the points and 24 m at 6 m. The longest way of line from a seed
(20 m) to the NEARER end of a piece it reaches is 50 m in the median frame, 98 m at 95 % of the frames and 158 m at most. That is a lower
bound of the need: the farther end lies up to a piece further (31 m in the mean), and a child starts a round after its parent passed the
event. So at least 9 rounds at 3 m or 5 at 6 m; step 0 counts it properly. In the sketch the chunk is the "spline with 4 points". Why
chunks and not today's one point a step: 59 steps in a row are the time (step 0); a step's GPU time hardly depends on its rows.

### T4 Self attention among the lines (u = 1 or 2)
After the loop. A line token: its two memories, its existence and score, the poses of its ends, its events. `jtoken.SelfLayer` as it is,
with a pair bias as `jtok.pair_geometry` gives the tokens: how much of line i lies on line j (from the cover's grid), their distance and
heading where they run side by side, whether one is the other's child. It says:
- **the end pointer:** a softmax over the other lines' control points and a none slot: where i ends on j;
- the last word on existence and score;
- an arm, not the base: a bounded correction across for lines that run side by side (the lane width).
Messages are weighed by the pointers (TopoSD and CGNet weigh by their adjacency) and by existence. Not deep: TopoNet's graph layers read
OLS 35.6 / 35.3 / 28.3 / 22.6 at depth 1 / 2 / 3 / 4. Whether the lines must attend to each other INSIDE the loop, beyond the cover, is
an arm (RNTR's parallel variant lost 9.7 reachability F without attention across its sub-sequences).

### T5 Refinement on the pyramid (r = 2)
All alive control points of all lines at once: sample `feat1`, `feat05` and `centre1` across the line at each control point and at the
spline's samples between them (the pattern of the tracer's `_measure`: 4 along x 9 across through `grid_sample`), and say a bounded shift
across and a heading per control point; the coarse level first, the fine one second; zero-initialised; every round under the dense curve
loss. Only across: a point's place along its line stays free (R14), events excepted. `qsnap.snap` on the spline's samples is the same
pull without parameters, and this block's control.
No room is measured for this block. The sideways oracle of `HANDOVER.md` (+0.044 / +0.048 topo F1) is the LANE graph's nodes'; the
tracer's nodes already lie 0.20 m from the centre in the median. Step 0 (d) measures it before the block is built.

### T6 The output
Per line the spline through its alive control points (`loss_road.catmull`), a node every 0.5 m as `road_readout.join` writes them, its
events and pointers as edges: `dict(pts, edges, lines)`. `evaluation/road_score.py` scores such a stored graph with the problem's scorer
(it reads `pts` and `edges`); `road_eval.py`'s measures (kinks, the car's part) run a model's decode today and need an entry for a
stored graph. What the lines do not reach stays in the bottom-up graph, the first output. One graph from both is a rule at the output
and the owner's decision.

### What is hard, and what is cut from the gradient (R1)
Named budgets inside the path: the 512 tokens (today's), the S seed slots, the M children a round, the L slots, the C control points and
the o rounds (the last two bound the length and the reach of a line). Index choices that carry no gradient: which tokens are seeds,
which offers get slots, which rows of its parent a child copies (the gradient reaches the rows' values). Hard on the output: the
thresholds of a line's existence, of the alive share (where a line ends) and of a pointer; the conversion to nodes and edges; what is
taken from the bottom-up graph. Rules that go: the seeds, the second pass, the fork's copy with its argmax, the join, the marks rule
(`road_readout.py`).
Read without a gradient, each with its reason: the tokens' places and headings (addresses, R14); their existence and flags (the node
ground truth has no node inside a crossing; this falls once the bottom-up path has nodes there); W (opened as an arm); the point the
second read looks from.

## Training: no matching, the identity comes from the place
- **A slot knows its lane by geometry.** A seed slot is the line whose nearest point its token's cell holds, or no line (existence 0, no
  other loss). A child is the way of its parent's lane it was started for. In training a child is started where the ground truth has
  the event, whatever the step said; the most probable false offers of a round are started too, with existence 0 (the owner's design
  of 2026-12-01, as `PLAN_lane_tracer.md` translates it: invalid connections deleted by classification).
- **Lines from true places with noise stay** (today's 24 paths a frame, `sample_paths`, `START_NOISE`): they train the step without any
  seed. DN-DETR adds such lines BESIDE its matching (42.2 to 44.1 AP; its note: they train refinement and scoring, not the finding);
  here they are what the tracer's loss already is.
- **The roll-out is on the line's own outputs**, its targets come from where the line truly is, the gradient runs through all rounds
  (`loss_road.tracker_loss`, today over 12 steps).
- **Terms.** `TRACK`'s: the dense spline samples pay their distance across the true lane (2.0), heading, progress, goes on, ways on, no
  jerk, joins here, the place of forks and merges, the first read's point. Its `pixel` term goes with the road head's maps. New: a
  slot's existence; the alive share of a stretch that another slot owns (0) and the end pointer onto the owner; the seed head's
  target; the curve loss again after every round of T5.
- **Who owns a stretch two slots cover** is fixed in the LOSS (seed lines before children, the nearer seed first), as a matching would
  fix it; the forward path only has the soft rank.
- **Where the loss reaches:** the token head and through it the node head and the pyramid (the read's content), the pyramid again
  through T5. Reaching is not shaping (0.01 against 1.7, above).

## From papers and from code
[N] a note of `literature/`; [W] the paper's page, read in part for this plan on 2026-12-20 (no note yet); [S] an abstract or a search
result only.

| choice | source |
|---|---|
| the read is centred on the line's own prediction and repeated from the corrected point | MTR, RAFT [N]; built as `tok2` |
| a geometric bias added to the attention logits, line to node and line to line | TopoPoint: TOP_ll 23.8 to 27.2, for its point-lane self attention with the bias together; TopoLogic; CoPo: OLS 44.5 to 47.3 with geometry and curve-guided reads [N] |
| the bottom-up adjacency used softly inside the decoder (`M F` and `M^T F`) | TopoSD [W]: all soft, a threshold only at the end; its ablation does not part this gain from the others |
| sample the features AT the curve's control points, refine layer by layer | TopoBDA [N]: OLS_l 44.1 with one sample point, 47.4 with four, 47.5 with sixteen, 48.0 at the control points; Deformable DETR: iterative refinement 43.8 to 45.4 AP; LaneSegNet [N] |
| coarse level first, the estimate detached, every stage supervised | CLRNet: mF1 54.74 against 53.58 for the other order [N] |
| few rounds, the same weights | RAFT (error after 1 / 3 / 8 / 32 updates: 4.04 / 2.14 / 1.61 / 1.43); CGNet rounds 1 / 3 / 6: TOPO 39.6 / 41.3 / 42.2; Sparse R-CNN stages 1 / 2 / 3 / 6: 21.7 / 36.2 / 39.9 / 42.3 AP [N] |
| lines from true places with noise, their assignment known | DN-DETR [N]; here `tracker_loss` |
| the loss on dense samples of the curve, not on control points | BezierLaneNet, DAGMapper [N]; built |
| roll out on own outputs with the gradient through the steps | DAGMapper (5 steps); iCurb: F1 0.883 to 0.750 without free exploration [N]; built |
| a branch as a slot of its own from a reserved budget | Trexplorer [N]: fixed extra queries per bifurcation (3D vessels, with matching) |
| growth in an order from a start, not by coordinates | SeqGrowGraph [N]: depth first 56.4 / 67.8 against coordinate order 53.7 / 64.4 (landmark / reachability F); its decoder is a token sequence and not usable here |
| a merge is an event, not a plain end | DAGMapper has only the end [N]; `tok2`'s "merges here" and `land2` |
| slots merged softly by their overlap | slot merging [S]: not read |

What exists, by kind: (1) token sequences (SeqGrowGraph, LaneGraph2Seq, RNTR); (2) a fixed query set with an adjacency head and a matched
assignment (CGNet, TopoSD, TopoBDA); (3) growth by an agent's steps with hard choices (RNGDet++, CenterLineDet, DAGMapper, iCurb;
LaneGNN grows the successor graph reachable from an agent's pose, the nearest to "from the vehicle outward"). Not found, in the notes
or in the scan: a split that starts a child softly, a merge as a soft pointer or a soft cover, a line that reads the nodes together with
their connection probabilities, a loss for the lane width or for the continuity at a connection. The loop of T3 is new: there is no
number for it from anyone.

## Time: not measured, and the bar is missed as it stands
- Today the tracer's graph takes 49.5 ms replayed: the network 9.9, 59 steps in a row 19.8, the host's Python 20.4 (step 0). With two
  reads of the tokens a step 67.6 ms, against 44.5 ms for E489.tracer_s0's network in the same hour, which was not a quiet one (the
  runs' `road_val.json`).
- What changes: the depth. m + o + u + r = 11 to 15 batched calls of fixed shape in the place of 59 steps, in one captured graph
  (`lane_replay`); the host's seeds, second pass and join go (the conversion of the output to nodes and edges stays).
- What no number carries: a call here is not a measured step. 0.60 ms was one point for 8 lines (`tok2`); a chunk call is 4 points for
  every end of up to 96 lines. The cover's splat and sampling, T5's sampling and the powers of W are in no measurement.
- The bar. The lines stand on the lane path (13.3 ms replayed for base v2, the token head included), and the loop comes on top. "No
  slower than the lane graph in the same protocol", the bar of the tracer's speed work, cannot hold for a path that contains the lane
  path, and R4's line of 16.2 ms leaves it 3 ms. The owner sets the bar (Open 5).

## What can go wrong
1. **The crossing, the place the plan is for.** There the read has no node, W's way through is the long link E491 finds missing, and
   the 1 m maps are gone from the loop: the line walks 20 to 30 m on its memory. No measurement says a step can. It hangs on nodes
   inside crossings (the bottom-up chat) and on `tokonly2`; the fallback is T5's dense read inside the round.
2. The loop stands on the nodes alone. Today's step leans on 1 m maps (ideal ones: lanes found 0.818 to 0.946); the nodes lie 0.2 m
   from their lane near the car and 0.55 m beyond 40 m, a node every 2 m (`PLAN_road_tokens.md`).
3. The tracker's own junction loss (0.136 with every input ideal) is aimed at by T3's events and the cover only as far as it is the
   join's handling of imperfect traces. What of it is the step's own choice is not parted, and no block changes the step.
4. The tail is untrained, and without it the start at the vehicle reaches four tenths.
5. The loop and the cover are in no paper and no code that was found. New is unproven.
6. The structure is taught (children start where the ground truth has events). At inference a child starts where the network says. The
   false offers in training are the cure; an ablation with true events measures what is left.
7. The top-down loss may teach the bottom-up path little. More ways in are not more pull by themselves.
8. Binding to seen places (junction F1 0.692 near TRAIN, 0.484 far) is not a matter of form.
9. More parts, against R3, and above today's time bars. What pays for them: the rule steps of `road_readout.py` go, and the host's
   Python with them.
10. Earlier tries here: a matched sparse decoder lost (E31 / E32); the one matching-free design lost (R8: E244, E255, the old chain);
    iterative reads on the node graph gained +0.007 (R4: E392). This plan differs in the output (lines) and stands on the tracer's
    step; that is a reason to try it, not a proof.

## Build order (each step one question behind a default-off switch, each a card; none is started by this plan)
0. **On the ground truth and on stored outputs, no training** (CPU, hours). (a) The ground truth as lines with events and pointers
   through `road_score`: the ceiling of the output form, against 0.973 / 0.894 for ideal traces through today's join (a VAL read).
   (b) On TRAIN, the same grown by the schedule: rounds to the FARTHER end with the fork's delay, the slots asked for with doubled
   seeds, at 3 m and at 6 m; this sets R, S, M, o. (c) The seed target: how many, how often two on a line. (d) T5's room: E489's stored
   traces pulled across onto the true centre.
   Beside it, a run and not this chat's: `tokonly2` (left out of E492's card) says whether a line can walk on the nodes without the 1 m
   maps. Its card names the loss at which the loop keeps a dense read.
1. **The read-out on tensors, with the step as trained** (E489 `tracer`, or what E492 keeps) and today's seeds, heads only: slots,
   alive shares, a child per way, the cover with fixed numbers in the place of the join. No training: does the form keep the tracer's
   graph (0.840 / 0.649), and what does a frame cost? Then the cover's score and the pointer with their losses in the run.
2. **The tail**, trained, and with it **the seed head** in the place of the entry maxima and the second pass.
3. **Chunks of 4 at a fixed distance** (3 m, then 6 m), o rounds: the time. The stride that lands as an arm, by E492's verdict.
4. **The lines' self attention** (pointers, lanes side by side) and **the refinement on the pyramid**.
5. **What is read:** the token head's embedding and the wiring W; the lateral uncertainty when the bottom-up path has it.

What every card of this plan fixes before its numbers: a predicted number and a kill rule; the control (E489 `tracer`, stored, two
seeds) under the same decode and scorer, the paired scene bootstrap over VAL's 22 scenes, the band 0.010; every choice of a budget or a
threshold on TRAIN and VAL read once per chosen setting; the time on a quiet GPU in one session with the lane path in it; vertices per
100 m against R3's 14.3 (the tracer's graph reads 10.8 after Douglas-Peucker).

## Design delta, by rule (`DESIGN.md`)
- R1: new named budgets (S, M, L, C, o) and the output's hard steps as listed above; five rule steps of the tracer's read-out go.
- R4 (one token set): attacked, the lines are a second set. R4's record stands against it: iterative reads gained +0.007 and missed
  their cost bar (E392).
- R5 holds: the pointer and the reads are softmaxes with a none slot. R8 holds: no matching.
- R14: lines get no target points; the control point of a fork, merge or end does. That is Q-2026-11-29a, open; the owner's sentence
  of 2026-12-19 ("splits and merges should be close to splits and merges") answers it for splits and merges once recorded.
- R16: its named rule steps (seeds, second pass, join) are what this plan replaces, on the lane level.

## Open, the owner's decisions
1. **The scored output.** A line graph is not what `evaluation/adapter.py` (protected) reads; until then its numbers are diagnostics
   (open since E489; the master chat handed the preparation of that edit to this chat on 2026-12-20).
2. **How much the lines must cover:** what is tied to the car's surroundings (at most 94 % at 20 m, the rest stays bottom-up), or every
   lane (a seed per line), or one graph joined from both (a rule at the output, or a soft cover of the nodes by the lines).
3. **The first experiment:** step 1 as written (the trained one-point step in slots: slow, the least new), or chunks at once.
4. **Matching:** this plan uses none. A Hungarian matching on the seeds is the fallback and R8 allows it.
5. **The time bar** for a graph from both paths: it cannot be "no slower than the lane graph".
6. **Q-2026-11-29a** for ends, as under R14 above (forks and merges are settled by the owner's sentence of 2026-12-19). Put to the
   owner once, for the nodes and the lines' control points together, by the chat "Bottom up lane center graph generation" on
   2026-12-20: "Stops, exits, starts and ends (of nodes and of line control points): are they target points along the line too, like
   splits and merges, or only pulled onto the line?" Window borders go with the same answer.

## Measured for this plan (2026-12-20, diagnostics on the ground truth, no network)
`road_targets.truth_graph(token, "lane")` of every 40th TRAIN frame (211 of 8,414), the 100 m window; two scripts piped into
`research py lane_center`, in no file; VAL and TEST were not read; one sample, read once. A critic read the script's logic, not its run.
- Pieces 19.2 a frame (35 at 95 %, 50 at most), 31.5 m in the mean; lane length 604 m (1,111 at 95 %); pieces with two or more
  successors 3.80, with two or more predecessors 3.95.
- Lines: pieces chained where a piece's straightest successor has it as its straightest predecessor: 11.4 a frame (22 at 95 %, 27 at
  most); 52.8 m in the mean, 47 m in the median, 109 m at 95 %, 182 m at most.
- Reach: a PIECE is seeded when a point of it lies within R of the car (so the seeds of the table are pieces; lines seeded are fewer,
  and S = 24 holds the most pieces seen). "Forward only": a seeded piece from that point on and all its descendants (a lower bound: a
  seeded piece that also descends from another seed is counted from its own point). "Forward and backward": the seeded pieces whole
  with descendants and ancestors. "With branches both ways": all that is connected to a seeded piece. The shares are pooled over the
  lane length of the frames; "frames that miss more than 10 %" counts frames.
- The longest way: the shortest way of line from a seed point to the NEARER end of every reached piece, its largest value a frame
  (R 15 m: 51 / 112 / 205 m in the median / at 95 % / at most; R 20 m: 50 / 98 / 158 m).
