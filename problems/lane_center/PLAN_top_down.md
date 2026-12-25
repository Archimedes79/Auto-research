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
- **D236 (2026-12-20): no seed point.** The owner's answer to the question put in this chat (events keep a point along their line; no other
  place along a line is a target): the nearest point of a lane to the car is no target. The seed head of E494 is taught by lane: the tokens
  that lie on a lane within 20 m (within 1.5 m across it, heading the same way) are its bag, at least one of them is a seed (the noisy-or of
  the bag, focal), which one is the head's own choice; a token on no lane is no seed. The read-out is unchanged: candidates above the
  threshold, thinned by the peak rule within 3 m, then cover and clash. What the head can learn is thinner than the old target (it need no
  longer pick the token under the nearest point): "this token is on a lane the car sees", which the node head's existence and the lane's
  heading give for the most part; the diagnostic `probe/seed_eval.py` says whether it adds anything over every token as a seed. Code:
  `road_targets.seed_targets` (the lines as points every metre with the lane's number), `loss_road.seed_loss`.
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
- R14: lines get no target points; the control point of a fork, merge or end does. Answered by D236 (2026-12-20, the owner in this chat,
  Q-2026-11-29a): events (stop, exit, split, merge, start, end, window in / out) keep a target point along their line, nodes and line control
  points alike; no other place along a line is a target, so the seed too is the lane's, not a point's (T1, "D236").
- R16: its named rule steps (seeds, second pass, join) are what this plan replaces, on the lane level.

## Open, the owner's decisions
1. **The scored output.** A line graph is not what `evaluation/adapter.py` (protected) reads; until then its numbers are diagnostics
   (open since E489; the master chat handed the preparation of that edit to this chat on 2026-12-20).
2. **How much the lines must cover:** what is tied to the car's surroundings (at most 94 % at 20 m, the rest stays bottom-up), or every
   lane (a seed per line), or one graph joined from both (a rule at the output, or a soft cover of the nodes by the lines).
3. **The first experiment:** step 1 as written (the trained one-point step in slots: slow, the least new), or chunks at once.
4. **Matching:** this plan uses none. A Hungarian matching on the seeds is the fallback and R8 allows it.
5. **The time bar** for a graph from both paths: it cannot be "no slower than the lane graph".
6. **Q-2026-11-29a** (answered 2026-12-20, D236: events keep a target point, a seed does not; see R14 above). It was: for ends, as under R14 above (forks and merges are settled by the owner's sentence of 2026-12-19). Put to the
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

## Step 0 (a), measured on VAL (2026-12-20, the ground truth as lines under the problem's scorer, no network)
`experiments/E494_top_down_lines/probe/step0_ceiling.py` (the VAL lane GT, 873 frames, chained into lines as above, drawn exactly or as
Catmull-Rom through control points every 3 or 6 m, a node every 0.5 m, a pointer edge where a line runs onto another), scored by
`road_score` against E489.tracer_s0's lane graph (topo F1 0.8031, junction F1 0.5604). A diagnostic, read once.

| VAL, the GT as lines | lane length kept | topo F1 | junction F1 | F1@1.0 | lanes found | dup_frac | vert / 100 m |
|---|---|---|---|---|---|---|---|
| every lane, exact | 1.000 | 0.9754 | 0.9977 | 1.0000 | 1.0000 | 0.0063 | 10.34 |
| every lane, control points every 3 m | 1.000 | 0.9754 | 0.9979 | 1.0000 | 1.0000 | 0.0062 | 10.32 |
| every lane, every 6 m | 1.000 | 0.9728 | 0.9974 | 0.9998 | 0.9987 | 0.0062 | 10.17 |
| 3 m, seeds within 20 m, branches both ways | 0.933 | 0.9504 | 0.9767 | 0.9713 | 0.9209 | 0.0051 | 10.15 |
| 3 m, seeds within 20 m, forward and backward | 0.843 | 0.9003 | 0.7962 | 0.9415 | 0.8412 | 0.0030 | 9.16 |
| 3 m, seeds within 20 m, forward only | 0.438 | 0.5634 | 0.4737 | 0.6524 | 0.3840 | 0.0198 | 10.57 |

- The form costs nothing: lines with pointers through Catmull-Rom at 3 m score what the exact lines score; at 6 m topo F1 -0.003.
- Walking only forward from seeds near the car keeps 44 % of the lane length: the tail (T3) is not optional. Walking both ways keeps
  84 %; a child at every fork and merge met either way (an end that walks backward and passes a fork starts a forward child there, one
  that walks forward and passes a merge a backward child) keeps 93 % and brings junction F1 from 0.80 to 0.98.
- What lies beyond (7 % of the length) is not connected to a lane within 20 m in the window: a second pass or more seeds.

## Step 1 and the lost turns (2026-12-20, E492.tok2_s0's network, whose step walked forward only; diagnostics, no run of E494)
The line read-out (`net/model/line_readout.py`: seeds from the tokens within 20 m, each grown forward and backward, children at forks, joined in seed
order, then the tracer's second pass) on the stored network of E492.tok2_s0, VAL, all 873 frames, scored by `road_score` against that run's lane graph.
Its backward walk is untrained: the step has never been told to walk against the travel. Control: the same network's tracer graph with marks.

| VAL | topo F1 | junction F1 | junction P / R | lanes found | dup_frac |
|---|---|---|---|---|---|
| lane graph (the run's own) | 0.7986 | 0.5698 | 0.530 / 0.616 | 0.776 | 0.0090 |
| tracer graph, marks (control) | 0.8418 | 0.6523 | 0.630 / 0.677 | 0.822 | 0.0123 |
| lines, as built | 0.8252 | 0.5611 | 0.596 / 0.530 | 0.805 | 0.0142 |
| lines, without the second pass | 0.7885 | 0.4624 | 0.618 / 0.370 | 0.716 | 0.0097 |
| lines, without junction seeding from marks | 0.8269 | 0.5803 | 0.620 / 0.546 | 0.801 | 0.0125 |
| lines, forward walks only | 0.8256 | 0.4652 | 0.364 / 0.643 | 0.791 | 0.0239 |

The lines beat the run's lane graph on topo F1 by +0.027 (95 % +0.016 .. +0.037) and trail the tracer graph by -0.017; junction F1 against the lane
graph -0.009 (-0.049 .. +0.030). The backward walk is worth +0.10 junction F1, mostly its precision (0.36 -> 0.60). The junction seeding from the
marks gains nothing here (0.561 against 0.580 without it; the two were not tested against each other).

**Where the turns are lost** (`probe/turns.py`, `probe/walked.py`; the turns of `road_eval.turn_pairs`, 2133 starting within 20 m of the car, 5067 beyond):

| far turns (> 20 m) | found | one walk holds it, the join lost it | walked in pieces, not joined | never walked |
|---|---|---|---|---|
| tracer graph | 0.803 | 0.008 | 0.035 | 0.153 |
| lines, as built | 0.646 | 0.024 | 0.068 | 0.261 |

Near the car the two are equal (0.779 / 0.780). Of the 0.157 the lines lose beyond 20 m, about two thirds are walks that never happened, one fifth
walks in pieces, one tenth the join. In 1009 of the 1097 turns the tracer finds and the lines miss, the graph has lane points at both ends and no
directed way between them. The reading (from the code, not measured): a stretch walked against the travel opens no fork there (a fork is a merge to that
walk) and counts as covered, so neither the forward children nor the second pass enter it.

**Two fixes** (default off, `line_readout.LINES`): `rewalk` walks forward again from the far end of every backward walk (the trained direction, which
branches), joined just before the seed's own line; `second_from: "forward"` lets the second pass count only what a walk with the travel passed. On 211
TRAIN frames (every 40th; the network has trained on them, so the numbers are high, the order is what counts; `probe/choose.py`):

| TRAIN, 211 frames | turns found near | far | points right | covered | path F1 |
|---|---|---|---|---|---|
| tracer graph | 0.933 | 0.917 | 0.9962 | 0.9849 | 0.9666 |
| lines, as built | 0.934 | 0.731 | 0.9928 | 0.9726 | 0.9444 |
| rewalk | 0.968 | 0.816 | 0.9926 | 0.9762 | 0.9566 |
| second pass from forward walks | 0.960 | 0.914 | 0.9929 | 0.9811 | 0.9691 |
| both | 0.980 | 0.928 | 0.9927 | 0.9823 | 0.9727 |

**The chosen setting (both fixes), read once on VAL** (873 frames, `road_eval --lines`, then `road_score`, 2026-12-20; the network and the control as above):

| VAL | topo F1 | junction F1 | junction P / R | lanes found | F1@1.0 | heading err | dup_frac | vert / 100 m |
|---|---|---|---|---|---|---|---|---|
| lane graph (the run's own) | 0.7986 | 0.5698 | 0.530 / 0.616 | 0.776 | 0.8881 | 7.94 | 0.0090 | 13.1 |
| lines, both fixes | 0.8366 | 0.6085 | 0.543 / 0.692 | 0.823 | 0.9051 | 8.60 | 0.0228 | 11.4 |
| tracer graph, marks (control) | 0.8418 | 0.6523 | 0.630 / 0.677 | 0.822 | 0.9088 | 7.08 | 0.0123 | 10.8 |

Against the run's lane graph: topo F1 +0.038 (95 % +0.028 .. +0.049), junction F1 +0.039 (+0.010 .. +0.068). Against the tracer graph: topo -0.005,
junction -0.044. The fixes took the lines from -0.017 / -0.091 to -0.005 / -0.044 of the tracer's topo / junction F1, with the step still walking forward only.
What stays: junction precision (0.543 against 0.630) and duplicates (dup_frac 0.0228, twice the tracer's, as with forward walks only), the heading 1.5 deg
worse. A reading, not measured: the walk forward again runs over the ground the seed's own line walks next, so the two lines lie beside each other.
The time of the read-out, on a busy machine and no clean protocol: 127 ms a frame against 63 ms for the tracer graph.

**The duplicates** (`probe/dups.py`, `dups_pic.py`, `dups_kind.py`, `choose.py`; 2026-12-20). `dup_frac` (`topo_metrics.dup_counts`) counts the dense points that
lie within 0.75 m of a parallel point of a piece that is neither neighbour nor sibling, not within 4 m of a piece end; replayed on the stored VAL graphs it
gives the scorer's four numbers exactly. In the lines with both fixes 93 - 95 % of the pairs lie 0.4 - 0.75 m apart, and the worst frames are all a T
junction ahead with several lines side by side on the cross street. Re-run on the 24 worst frames (6630 duplicate points) with every trace tagged: a rewalk is
one of the two in 61 % (beside the seed's own line 27 %, beside another rewalk 22 %, beside the second pass 7 %, beside a child 5 %). On 211 TRAIN frames
(every 40th; the order counts, the network trained on them):

| TRAIN, 211 frames | dup_frac | turns near | far | path F1 |
|---|---|---|---|---|
| tracer graph | 0.0140 | 0.933 | 0.917 | 0.967 |
| lines, as built | 0.0132 | 0.934 | 0.731 | 0.944 |
| rewalk alone | 0.0192 | 0.968 | 0.816 | 0.957 |
| second pass from forward walks alone | 0.0196 | 0.960 | 0.914 | 0.969 |
| both | 0.0215 | 0.980 | 0.928 | 0.973 |
| both, `rewalk_gap` 2 m | 0.0203 | 0.978 | 0.927 | 0.972 |
| both, rewalk children only | 0.0194 | 0.972 | 0.916 | 0.971 |
| both, both switches | 0.0191 | 0.967 | 0.915 | 0.971 |
| both, `join_radius` 1.2 m | 0.0155 | 0.966 | 0.919 | 0.970 |
| both, `join_radius` 1.5 m | 0.0119 | 0.971 | 0.920 | 0.971 |
| both, `join_radius` 1.8 m | 0.0112 | 0.970 | 0.913 | 0.970 |
| both, `join_radius` 2.1 m | 0.0100 | 0.966 | 0.908 | 0.969 |

Each fix alone raises the duplicates (0.0132 to 0.019): the join calls two traces one lane within 0.9 m, the scorer calls pieces up to 0.75 m apart
duplicates, and a trace that is only partly covered keeps its piece beside the old one. Taking away the rewalk's own way (a switch) cuts only 11 %;
a wider join radius cuts it to the tracer's level and below. Rule written before the VAL read: the smallest tested radius whose dup_frac is not above the
tracer graph's (0.0140) on TRAIN: 1.5 m (1.2 m gives 0.0155); beyond it dup_frac falls slowly while far turns and path F1 fall faster.

**VAL, read once with that setting** (`road_eval --lines '{"rewalk": true, "second_from": "forward", "join_radius": 1.5}'`, then `road_score --against
runs/E492.tok2_s0`; `tok2_s0`'s network, 873 frames; the first column is the run's lane graph, the second this setting, the third the setting with the join radius at
0.9 m, the fourth `tok2`'s tracer graph with the node head's marks):

| VAL | lane graph | lines, join 1.5 m | lines, join 0.9 m | tracer graph (marks) |
|---|---|---|---|---|
| topo F1 | 0.7986 | **0.8364** | 0.8366 | 0.8418 |
| junction F1 | 0.5698 | **0.6205** | 0.6085 | 0.6523 |
| junction P / R | 0.530 / 0.616 | 0.581 / 0.666 | 0.543 / 0.692 | 0.630 / 0.677 |
| lanes found | 0.776 | 0.818 | 0.823 | 0.822 |
| F1@1.0 | 0.8881 | 0.9055 | 0.9051 | 0.9088 |
| heading error, deg | 7.94 | 8.04 | 8.60 | 7.08 |
| dup_frac | 0.0090 | 0.0142 | 0.0228 | 0.0123 |
| vert100_dp | 13.11 | 11.11 | 11.44 | 10.85 |

Against the run's lane graph (paired, scenes bootstrapped): topo F1 +0.0378 (+0.0282 .. +0.0476), junction F1 +0.0507 (+0.0251 .. +0.0786). The duplicates
came down from twice the tracer graph's to 1.15 times, the heading error by 0.56 deg, the junction precision by +0.038 while the recall fell 0.026, and the
topo F1 stayed. Left against the tracer graph with marks: topo F1 -0.005, junction F1 -0.032 (junction precision 0.581 against 0.630). The comparison of
join radii is a diagnostic on a network that trained on the TRAIN frames and on VAL frames read before (the setting follows from VAL measures of the
duplicates, `probe/dups.py`, `dups_kind.py`, `dups_pic.py`); it is the setting the card of E494 names (reading (a)). Time of the read-out, same call, busy
machine: 243 ms a frame for the lines against 113 ms for the tracer graph (2.2 times; the 127 / 63 ms of before were another hour).

## The tie decision inside the run (on paper, 2026-12-23; nothing built, no card)
What E494's diagnostics leave: the largest junction loss is which two ways are tied, and the join takes that by hand-set rules (cover radius, part, stub, the node head's marks).
- **First, no build:** the step's own forks and merges (`LANE_OWN`) in the place of the node head's marks. E492's `tok2` reads junction F1 0.6785 / 0.6765 with them against
  0.6523 / 0.6561 with the marks: one hand-set source goes and the score rises. It is the baseline for anything below.
- **What the step says, new:** one pointer beside "goes on" and the fork and merge offsets: a softmax over {go on, join point j of a line accepted before (within 6 m, heading
  alike)}; the query is the step's state, the keys the line points in the step's frame with their line's memory, read as the tokens are (`attend`).
- **Label, exact, no threshold:** from the ground truth's adjacency: the lane the walk is on goes on; it merges into lane j at point p (point j nearest p); a child of a fork
  points at its parent at the fork. No matching.
- **Rules it replaces:** the join radius and `part` (who is one lane, where two part or meet) and the stub / bridge cuts; with `LANE_OWN` also the marks.
- **The 86 % against 62 - 64 %:** a teacher-forced walk on the ground truth meets hardly a false tie, so the accepted lines of training are SAMPLED, not walked: the frame's
  other ground truth lanes, jittered about 0.3 m, the parallel neighbour 3 m away being a negative by construction (it is the false tie of the diagnostics). The balance of the
  classes is set by the sampling, not by how cleanly the network walks the frames it trained on.
- **Cost:** one attention over at most about 64 line points a step (the token read spans 512 tokens: small); about a day of code (targets, head, loss, a read-out without the
  join) and one training. The lines must be taken in an order (a sequential read-out, or the splat cover of T3 step 5).
- **What it is worth, honestly:** as a decision it gained little over the flags rule on stored features (+0.014 / +0.017); the reason to build it is the rules it removes.

### Pre-test on frozen features (2026-12-23; diagnostics, no record)
`experiments/E494_top_down_lines/probe/pointer.py` (logs `pointer_{train,read}_s{0,1}.log` beside it). Built differently from the sketch above in one point: the query is
not the step's state but what the maps and feat2 say at the line's points, plus the geometry of each pair (the two lines compared 2, 4 and 8 points back and on) and a
1D convolution along the new line; a softmax over {go on, 24 accepted points within 6 m}. Trained on `tok2`'s frozen networks (about 2700 TRAIN frames in 9 min, about
0.25 M parameters), threshold 0.7 and run length 3 chosen on held-out TRAIN scenes, VAL read once per seed.

| VAL, 873 frames | the rules (`LANE_OWN`), same walks | the pointer |
|---|---|---|
| seed 0 topo F1 / junction F1 | 0.8426 / 0.6781 | 0.8435 / 0.6821 |
| seed 1 topo F1 / junction F1 | 0.8421 / 0.6765 | 0.8426 / 0.6806 |

Pointer minus rules, junction F1 +0.0040 on both (-0.012 .. +0.021 and -0.014 .. +0.023). **It passes the bar set beforehand** (junction F1 not below the rules by more
than 0.010, topo F1 not more than 0.010 lower, both seeds) with the join radius, `part`, the stub cut and the marks gone: level, not a gain.
- Cases on held-out TRAIN: fork 0.97, merge 0.95, a parallel lane 3 m away 0.997 "go on", crossing 1.00 (58 points only). Seed order shuffled: 94 % of the junctions agree,
  as with the rules (94 - 95 %). The stub cut put back lowers it.
- Still set by hand: the second pass's seeds, the loop closing (`own_return`, which uses the 0.9 m radius), loose pieces under 5 m, the 6 m candidate window, threshold
  and run length. Time per frame not measured (the read-out is Python, one GPU call a trace).
- **With the node tokens as well** (a switch of `pointer.py`: 12 nearest tokens within 6 m per point, their content, existence and flags; logs `pointer_tokens_s{0,1}.log`;
  held-out TRAIN only, 128 walked frames, no VAL read): junction F1 0.846 / 0.825 against 0.858 / 0.836 without them (threshold 0.7, run 3; the rules 0.812 / 0.816).
  No sign that the tokens hold what the pointer misses. Not equal budgets: 2100 steps against 2700 in the same time.
- **What that leaves as the gap:** on held-out TRAIN above the rules, on VAL level. The sampled lines carry no walk errors (a trace that drifts onto a neighbour, a child
  that runs off); the tie head, taught on real walked ties, gained on VAL. Not tested: the pointer taught on the network's own walks.

### The pointer taught on the network's own walks (said before the run, 2026-12-23; diagnostics)

- **What runs:** `pointer.py walks`: the sampled-line pointer is taught on, with a share of its examples from the walks of the frozen network on TRAIN frames (first
  and second pass, as the rules walk them). Share 0.5 and 0.75 on seed 0; the one with the higher junction F1 on the walked held-out TRAIN frames is taken, and seed 1
  runs with it. Threshold and run length are chosen on the same held-out frames. VAL is read once a seed.
- **Labels of a walked point**, from the ground truth's lane graph: on a line before where its atom (within 1.5 m, heading alike) is covered by one, else "go on". A
  walk that **changes lanes** onto a covered lane (no junction there) is "go on" for as long as it stays there; a point 1.5 - 3 m from every lane is **not asked**; a
  point off every lane is "go on".
- **Bar** (master chat): junction F1 above LANE_OWN with the scene-bootstrap interval above 0 on both seeds, topology F1 not more than 0.010 lower, the same four
  rules gone. Passed: a card with the walks taken inside the run. Level: the pointer stays a diagnostic that removes four rules, and the work on it stops.
- **Known limit:** the network walks its TRAIN frames cleaner than VAL frames (86 % true ties against 63 % on the tie head's walks), so the mix keeps sampled lines.
- **First run, 2026-12-23: the labels were wrong** (logs `pointer_walks_s0_share{05,075}.log`): junction F1 0.58 / 0.56 on walked held-out frames against 0.86 of
  the sampled-line pointer. The graph built from the labels themselves scored 0.51: each walked point took its atom for itself (the nearest that follows the one
  before), and the two branches of a fork lie within 1.5 m of each other for metres, so the fork landed anywhere. Now the **walked line is matched as a whole** to
  one way through the lane graph (dynamic programming; 4 m for a change to a lane that does not follow). The graph from the new labels on 64 held-out TRAIN
  frames: junction F1 0.870, the sampled-line pointer 0.869, the rules 0.814. So on TRAIN that pointer already takes all these walks give.
- **Ceiling on VAL before any further training** (said before the run): the graph from the labels on VAL's own walks, both seeds. Less than 0.02 junction F1 above
  the rules on both seeds: no pointer can pass the bar, and the work on it stops. More: the walked training runs as said above.
- **Result: below the rules, the work on the pointer stops** (logs `pointer_ceiling_s{0,1}.log`, seeds 0 / 1, same walks): junction F1 rules 0.678 / 0.677,
  sampled-line pointer 0.682 / 0.681, the graph from the labels **0.634 / 0.638** (minus the rules -0.044 / -0.038, both intervals below 0); topology F1 0.833 / 0.832
  against 0.843 / 0.842; duplicate share 0.066 / 0.069 against 0.013 / 0.014. The walked training is not run.
  - The sentence "no pointer can pass" was **wrong**: the graph from the labels is no upper bound (the learned pointer is above it). Literal truth keeps a walk
    that strays from its lane as a line of its own; the rules drop such walks by their radius and their cuts.
  - What it does say: taught these labels, the pointer would move towards a graph that is worse than the rules on VAL's walks. A head that does better would have to
    say whether a walked stretch is a lane at all, which is another question than where it ties.
  - **The pointer stays a diagnostic:** level with the rules on VAL (both seeds), and it replaces the join radius, `part`, the stub and bridge cuts and the marks.
