# The token-reading tracer: nodes first, lines on top

Status 2026-12-19: design written, version 1 built behind `stage2.tracer_read` (off by default), and on the owner's word ("Build it
first") the step that LANDS (`land2`: its control point is the split, the merge or the end); first experiment E492. This plan continues
`PLAN_lane_tracer.md` (the tracer as it was through E489 and step 0).

## The owner's design (their words, 2026-12-19)

- "the left part of the graph should do some correction and self attention steps on node level also identifying potential connection
  directions, and that the right part then starts on top with cross attention or pooling in a really large window ahead, allowing to
  cover also uncertain scenes like intersections into the nodes to set the next one."
- "The final loss graph should weight that points on each line sit close to the center, not that control points are right, with the
  exception that splits and merges should be close to splits and merges."
- "Nothing not differentiable..."
- "Read in the tracer tokens near and far, and potentially iterate one round with 2 ca... and then generate a new control point end or a
  split or merge, e.g. in intersections."
- "Write the design, refine it from top paper code and research [...] and then start to build it. Make it fast. Do I need entries and
  exists, or just nodes everywhere with splits and merge?"

## The chain: one chain, one output

Until E489 the network had two paths that met only in a rule: the node path (node head, token head, read-out) and the tracer (pixel
layer, tracker step, join), with the node head's split and merge nodes placed into the tracer's graph by `road_readout.marked`.

Now the tracer stands ON the nodes:

    features -> pyramid -> node head (a node per 2 m cell: existence, place, heading, 8 flags, a 128-wide node token)
                        -> pixel layer (1 m maps: on a lane, offset, 16 directions, entry, fork)
    tracer step (per line, every 3 m):   predict -> read the maps near -> READ THE NODE TOKENS NEAR AND FAR -> correct -> say what is here
    what a step says:                    the next control point | the line ends | a split (which branches, where) | a merge (where)

The token head (the node path's wiring) is not read by the tracer. It still runs for the delivered lane graph, which stays the scored
output until the owner decides otherwise.

## The step (version 1, `road.RoadHead` with `read`)

State of a line: its last three points, heading, curvature, a memory (192), the intent (left / straight / right at the last fork).

1. Predict the next point 3 m on by constant curvature.
2. Measure the pixel maps across the predicted way (36 samples, as before). Arm `tokonly2` drops this.
3. Read the node tokens, one softmax per head over ALL tokens of the frame and a none slot:
   `logit = query . key + window + log(existence + 1e-3)`.
   - The window is a Gaussian in the line's own frame (metres along, metres across) plus a weight for a token heading the same way.
     Four heads, all learned, started as: here (0 m ahead, 3 m long, 1.5 m wide), next (6 m, 6 / 3), far (20 m, 12 / 8), wide
     (30 m, 20 / 20, any heading). The near heads place the line on the lane; the far heads see what comes: the exits of a crossing, a
     split or merge mark, the lane that goes on behind a gap.
   - A read brings back per head: the attended token content, the attended flags (stop, exit, split, merge, start, end, window in / out),
     WHERE the attended tokens lie in the line's frame (along, across, heading), and how much went to the none slot.
   - Nothing is selected. A token outside a window or without existence only weighs little.
4. Update the memory (a GRU cell), say the output.
5. With two reads: read again from the corrected point (same weights), update, say the final output.
6. The output: the next point (4 bounded corrections: across, heading, the last point, the one before), goes on, three branches,
   **merges here**, and **where the fork and the merge lie** along the way (within 1.5 m of the new point).

Parameters: 1.26 M for the head (1.09 M before); tokens only: 0.77 M.

## The step that lands (`land2`, `road.READ` land; built 2026-12-19)

The owner asked (2026-12-19): "Why is placing a new node and a split a separate process?" In version 1 the network says both with one
memory and one output layer, but the step always goes 3 m, so a fork lies up to 1.5 m beside its control point. The step reports it as
an offset, and a rule of the read-out (`road_readout.marked`) puts the junction on the spline. `land2` is `tok2` without that:

- The step says **how far it goes**: `stride = 3 m + 2 m x tanh(.)`, 1 to 5 m. It reads 10 numbers of its output: 4 corrections, goes
  on, 3 branches, merges here, the stride. The two offsets are gone. (The output layer keeps 11 outputs, one not read: a `land2` head
  and a `tok2` head of one seed then start from the same weights.)
- The control point **is** the event. What the step says of the point is its class: plain (nothing), a split (two or more branches), a
  merge, the end (the next step says "goes on: no"). A node can be a split and a merge.
- Trained on a schedule of places instead of a place every 3 m (`loss_road.landing`): from where it stands a step goes onto the next
  fork, merge or true end of the way that lies more than 1.2 m and at most 4.5 m ahead, and 3 m on where there is none. One that lies
  at most 1.2 m further along the way than a place belongs to that place. Every fork, merge and end more than 1.2 m beyond the start of
  a trace becomes a control point (or lies at most 1.2 m after one).
- The first read's point uses the first output's stride: the second read looks from where the step means to land.

What stays as it is: a split still makes a second line by copying (a rule), and two lines that run together still become one in the join
(a rule). Both go with version 3 (a line slot per branch, a soft pointer for a merge). What the landing step removes is the offset and
the lattice: with the decode `LANE_OWN` the junction is the node of the parent's spline at the control point where the step said
"split".

Not changed for it, and to know when reading its graph (all of these were made for a 3 m stride):
- The read-out's spline has 6 points a segment whatever its length, so the join's reaches (`reach` 24 m, `REACH` 9 m) are metres only at
  3 m strides: 18 points are 3.6 to 13.5 m of a landing trace. The join's rule for a merge (two control points in a row that lie on
  another line) asks for 1.2 m of common way where the strides are short and 3 m elsewhere.
- What a step measures of the pixel maps lies 1.5, 3, 6 and 9.6 m ahead of the last point, and the first read looks from 3 m ahead,
  whatever stride the step then says.
- The curve is a uniform Catmull-Rom through unevenly spaced points (monotone on a straight line up to a stride ratio of 5; the schedule
  asks for 3.75 at most); the prediction by constant curvature takes the last heading change as the next one whatever the two strides
  were; `steps` 45 of the decode counts steps, not metres.
- The mark of a step is its new control point as the step said it. The line that leaves there starts on it; the parent's own point is
  moved by its next step, up to 0.6 m across (not along). The loss sits on the point after two such corrections, the read-out delivers
  one (as for every head).

## The loss (`loss_road.tracker_loss`)

A line starts on a true path with noise and rolls out on its own outputs for up to 12 steps; the gradient runs through all of them.

- **Line points close to the centre, no control-point targets** (R14): the Catmull-Rom curve through the points is sampled 4 times a
  segment and each sample pays its distance to the true path (2.0); heading along the path (1.0); each step moves 3 m on (0.5); no jerk
  (1.5). Unchanged.
- **Goes on / ends** (1.0), **branches at a fork** (1.5). Unchanged.
- New: **another lane merges here** (1.5): the true merge within 1.5 m of the reached place. The target is new in
  `road_targets.sample_paths` (`mpos`: where a road with two or more roads leading into it begins).
- New: **splits and merges close to the true ones** (1.0): the offset along the way from the new point to the true fork and to the true
  merge, smooth L1, only at a step whose label says there is one.
- New, with two reads: the point after the first read lies on the path (1.0), so both reads are supervised.

Of a head that lands, the same terms on the schedule of places:
- The labels of a step (branches, merges here, goes on) are those of the place it is to reach: the fork or merge on it or at most 1.2 m
  further along the way. A step that is to stand on the end still says "goes on"; the one after it says no.
- Where a step is to go is counted from where the trace stood before it (the start as the noise put it): onto its fork, merge or end,
  but no nearer than 1.2 m and no further than 4.8 m (a trace that is off its place would else be asked for a stride where the tanh is
  flat; a critic's simulation: 5 to 9 % of the landings at a first step); any other step 3 m on.
- **Each step moves on** (0.5): the distance along the way between where the step went and where it was to go.
- **The control point on the split, merge or end** (1.0, the same weight and name `at`): the distance in the plane from the control
  point (after the later steps' corrections) to the point of the path the step was to go to, smooth L1, capped at 12 m. This is the
  owner's "splits and merges should be close to splits and merges" as a target point; a plain point still has none (R14).
- The first read's point also pays for not lying as far along as the step is to go (0.5).
- Logged: `tr_at_error` (the distance of those control points to the fork, merge or end itself), `tr_stride_hit` and `tr_stride_plain`
  (the mean stride said at a step that is to land and at any other), `tr_stride_error` (at a step that is to land: the stride said
  against the way that was left). A stride that stays at 3 m shows as a `tr_stride_error` of 0.5 to 0.8 m (0.48 and 0.62 on the two
  toys of the test; 0.83 if the way left were uniform between 1.2 and 4.5 m).
- Tested (`test_jlive_tracer.test_a_step_that_lands`): a made-up trace that stands on the schedule's places with the right answers has
  none of these losses (answers, places, the first read's point); one that walks a place every 3 m has the `at` loss; one that answers a
  step late has the branch or merge loss; the way each step is asked with; three forks within 1.8 m, made by hand; a place further off
  than the stride reaches; the start's shift. 13 of 15 changes of the loss made on purpose fail the test (2026-12-19); the two that
  pass: 4.2 in the place of 4.5 m (a case for it was added after), and the stretch of the path a piece of the curve is held against
  shifted one step on (not tested: it changes which samples count near the end of a path).

## What is differentiable

Learned end to end, with the tracker's gradient: the tracker step, the pixel layer, the pyramid, and now the node head, through the node
token.

Read as they are, without a gradient, each named with its reason:

| what | why |
|---|---|
| the tokens' places and headings | they are addresses (R14: no term besides the curve loss moves a node) |
| the tokens' existence and flags | the node ground truth has no node inside a crossing, where a line runs on: a gradient from the line would raise nodes there that the lane graph counts as false. Falls away with nodes everywhere (below) |
| the point of the first read | where the second read looks from; it has a loss of its own |

Still hard, and what replaces each. Version 1 changes none of the first four: its question is the step.

| hard step today | soft replacement | when |
|---|---|---|
| the 512 tokens with the largest existence | read all 2,500 cells; the read already weighs by existence | version 2 |
| seeds at the entry heat's maxima | a fixed set of line slots (about 64) with learned starts and an existence | version 3 |
| stop below "goes on" 0.5 | a fixed number of steps with an alive probability that weighs the line's losses | version 2 |
| a fork copies the line | a branch is a line slot of its own, tied to its parent by a soft pointer | version 3 |
| the second pass (uncovered cells) | none: the set loss asks for coverage | version 3 |
| the join (lines within 0.9 m are one) | lines attend to each other; a merge is a soft pointer to a line | version 3 |
| forks and merges placed on node marks by rule | **the step reports its own split and merge points** (decode `LANE_OWN`): the SOURCE of the marks becomes learned; the rule that puts a junction on a mark (`road_readout.marked`, its `tol` and `reach`) stays, and a lane the second pass adds has no fork point from a step | **version 1**, in part |
| a control point every 3 m: a fork lies up to 1.5 m beside it and is carried as an offset | **the step says its stride and its control point is the fork, the merge or the end** (`land2`); the mark `marked` reads is then a control point: the first point of the line that leaves there (distance 0), and the parent's point up to 0.6 m across from it | **built** (2026-12-19), not yet trained in a run |

Version 3 is the large and risky part: the catalogue notes that a matched sparse decoder lost 0.058 F1 against heat map plus tracer
(E31 / E32). It is built only when versions 1 and 2 hold.

## Refined from papers and their code

Read for this plan on 2026-12-19: [N] the repository's notes (`literature/`), [P] the paper's page.

| choice in the step | source |
|---|---|
| the read is centred on the line's own prediction and repeated from the refined point | MTR [P]: local attention around the current prediction beats global (+0.77 to +1.12 mAP) |
| a geometric term is ADDED to the attention logits | TopoPoint [P]: TOP_ll 23.8 to 27.2; TopoLogic [N]: the distance term alone +9.3 TOP_ll over an MLP |
| the token's pose relative to the line: distance along, across, heading | QCNet [N]; DRoPE [P] |
| exactly one repeat, same weights, the first point detached and supervised | gains are front-loaded: MapTR decoder layers 1 / 2 / 3 give 29.1 / 42.4 / 44.0 mAP [P]; RAFT, CGNet [N] |
| junctions are first-class tokens with flags | SAM-Road [N]: without the keypoint mask -5.3 F1; SAR-RNTR [N] |
| the line loss on dense spline samples, not on control points | BezierLaneNet [P]: 68.9 F1 against 63.7 for control-point L1; DAGMapper [N] |
| junction offset regressed only where the event is labelled | DAGMapper [N] |
| roll out on the line's own outputs, targets from where it truly is | CAT-K [P]; iCurb [N]: without free exploration 0.883 to 0.750 |
| no query set with matching inside a step; a merge is not a plain end | RNGDet++, CenterLineDet, DAGMapper [N] list these as the failure forms |

Not found in any paper read: a tracer that reads node tokens by soft attention with the gradient into the node head. Not taken yet:
a focal loss with rebalancing for the event outputs (DAGMapper; RNTR weighs "continue" 0.2): the next thing to try if ends come early.

## Make it fast

Measured 2026-12-19 on the RTX 3060, one step of 8 lines as a CUDA graph, host copies included:

| step | ms | against today |
|---|---|---|
| E489 (maps only) | 0.31 | |
| maps + one read (`tok1`) | 0.43 | +0.12 |
| maps + two reads (`tok2`) | 0.60 | +0.29 |
| tokens only, two reads (`tokonly2`) | 0.50 | +0.19 |

A frame has about 59 steps (step 0), so `tok2` adds about 17 ms and `tok1` about 7 ms to today's 49.5 ms, unless the read pays it back.
Where it can pay back, in order of size (step 0's budget):

1. **The second pass** costs a third of the time for +0.025 topo F1. A line that reads far tokens can cover what the second pass finds.
2. **6 m steps** halve the steps. Measured on ideal traces of the ground truth (step 0; no head has been trained at 6 m): 0.003 topo
   and 0.025 junction F1 below 3 m steps. The far read is what a long step needs.
3. **Tokens only** (`tokonly2`, two reads) is measured at 0.50 ms. A form with tokens only and ONE read is not built; by the parts
   measured it would cost about what a step costs today (0.31 - 0.10 for the maps + 0.12 for the read).
4. The host's 20 ms (seeds, bookkeeping, join) go with version 3.

The read itself is already lean: everything that does not depend on the line is made once a frame (`token_cache`), and a read is two
small matrix products.

The read-out gives the tracer the node tokens as the training gave them: BEFORE the close-token step of the delivery (`deliver_nms`,
which the trained network never ran). On E489.tracer_s0 that step takes 14.7 % of the tokens with existence above 0.5 below it; the
marks of `LANE_MARKS` are read after it, as before (`LaneNet.roads`, `lane_replay.road_forward`).

### Training speed (measured 2026-12-19)

A step of the roll-out is some hundred small GPU kernels (98 for the head of before, 145 with one read, 207 with two), each about 20 us
of host time on this machine, 12 steps a batch and as many again backwards. The roll-out is bound by the number of kernels, not by
arithmetic; with two reads it is about half of a training step.

| the tracker's loss alone, 8 frames x 24 paths, 12 steps, forward + backward, ms | as built first | rows as a grid | + step compiled |
|---|---|---|---|
| head of before | 135 | 122 | not compiled (E489's recipe) |
| `tok1` | 183 | 156 | 127 |
| `tok2` | 231 | 204 | 168 |

- Rows as a grid (`road.spread`, `road.rows`): a batch whose frames all have their 24 paths (98.8 % of the TRAIN frames, 9 of 10
  batches) spreads and gathers its rows as views, and the sampled maps are made once a roll-out. The same loss bit for bit on the CPU and
  the same gradients to rounding (`test_jlive_tracer.test_the_rows_as_the_grid`; 1e-7 of the largest entry in some processes, the cause
  not found); on the GPU two runs of either form differ in the last digits anyway.
- The tracker's step of a reading head is compiled with `compile` 1 (`jlive_train.compile_step`): 351 instead of 692 kernels a step
  forward and backward.
- Real training steps at batch 4, median at roll-out 12: `tok2` 0.461 -> 0.401 s, `tok1` 0.395 -> 0.347 s.
- The landing step (`land2`) costs what `tok2` costs: 0.435 / 0.419 s against 0.413 / 0.422 s a step, two runs each in the same hour;
  the tracker's loss alone 154 against 167 ms compiled, 192 / 187 against 189 / 191 ms eager. Its schedule of places is 12 short loops
  on the GPU (2 % more kernels).
- Left: a warm start from a trained network (halves a run, needs a control trained the same way); 6 m steps halve the roll-out.

## Entries and exits, or just nodes with splits and merges?

For the tracer's OUTPUT: only nodes, ends, splits and merges. It has no entry or exit class.

For the graph's topology an entry or an exit is nothing of its own. Measured on VAL (291 frames, every third):

| | a frame |
|---|---|
| stop (entry) events | 6.8, of which 36 % have two or more ways on: these ARE splits |
| exit events | 6.7, of which 45 % have two or more ways in: these ARE merges |
| split / merge events of the map | 2.7 / 3.0 |
| 2 m cells with a lane: outside crossings only (today's node GT) | 177 (most 332) |
| 2 m cells with a lane: everywhere | 265 (most 636; 8 % of the frames above the 512 tokens) |
| cells inside crossings that hold lanes more than 40 degrees apart | 7.6 % of them (8 a frame): one node per cell cannot say both |

What entries and exits are still for: (1) the stop line, a place a planner needs (an attribute of a node, not topology); (2) the node
path's long link across a crossing, which begins and ends at them.

Recommendation: version 1 changes no ground truth. The tracer reads the flags as they are and runs through crossings on the pixel maps
and the far tokens. "Nodes everywhere" is an experiment of its own and the owner's decision (R11, the node GT's form): it needs 768
tokens or the soft read of all cells, and two nodes per cell where lanes cross. E483 / E484 measured the node path with nodes inside
crossings: junction F1 -0.188 with the outline form, a tie without the stop / exit nodes inside. For the node path they did not pay; for
the tracer they are untested.

## Are we above the state of the art on nuScenes?

Not shown, and not claimable from our numbers. There is no single leaderboard for the online centreline graph on nuScenes: seven
protocols that differ in range, split, sensors and metric. The nearest published numbers (camera only, 30 m x 60 m, the default split):
TOPO F1 52.9 (LaneGAP) and 53.2 (CGNet), neither with our parameters. Our 0.80 (lane graph) and 0.84 (tracer graph) are on our own
scorer, our own ground truth and split, 100 m x 100 m, camera + radar through the frozen GaussianCaR.

Three things make a comparison by name wrong: the range (LaneGAP's own TOPO F1 falls from 52.9 to 38.8 at 50 m x 100 m); the split
(about 80 % of the default validation frames lie within 55 m of a training frame; 52.9 falls to 39.8 on a non-overlapping split); the
metric's thresholds. A claim needs one published protocol run on our output: its evaluation code, range and split. That is a task of
its own (proposed to the owner 2026-12-19).

## First experiment (E492)

Question: does a step that reads the node tokens give a better tracer graph than E489's, is it better again when the step lands on
its splits and merges, at what time, and does the lane graph hold? Arms on E489 `tracer`'s recipe: `tok2` (maps + two reads; against
the control: the read) and `land2` (`tok2` whose step lands; against `tok2`: the landing). `tok1` (one read) is built and timed and left
for the card after. Control: E489 `tracer` (stored). Read beside the verdict: the tracer's graph with `LANE_MARKS` (the read-out of
0.840 / 0.649; the network differs in the step and, through the tracer's loss on the node token, in the node head whose marks that
read-out uses) and with `LANE_OWN` (the step's own split and merge points as the marks; for `land2` its control points), the time a
frame replayed.

Then, by what it shows: tokens only (`tokonly2`); 6 m steps; the second pass off; all 2,500 cells.

## Open, the owner's decisions

1. Which split point the junction loss uses: the map's joint (today, as the stored GT) or D188's parting point.
2. Q-2026-11-29a: the owner's sentence "splits and merges should be close to splits and merges" answers it for splits and merges
   (their place along the lane is a target). To be recorded when the owner confirms.
3. Nodes everywhere (inside crossings), and with it the form of the node GT (R11).
4. Whether a run may deliver the tracer's graph as the scored output (protected `evaluation/adapter.py`).
