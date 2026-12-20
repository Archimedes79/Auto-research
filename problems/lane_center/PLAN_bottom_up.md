# The bottom-up path: target architecture (proposal, for discussion)

Status 2026-12-20, chat "Bottom up lane center graph generation". Only the pull in training is built (card E495, not run). **Agreed by the owner (typed "Agreed"
in this chat, to "Do you agree to take the classes from node generation and drop the second pull?"):** those two departures from the
sketch (the second pull came back later, under "Target chain"). **Answered by the owner, 2026-12-20 (D236, Q-2026-11-29a):** every
event node (stop, exit, split, merge, start, end, window in / out) keeps a target point along its line; every other position is trained
across the line only. Not answered yet: the drop of E485; whether intersection entries and exits are needed is decided by the experiment
below. The owner's words: "you could
remove a node if a higher classified node or special node is near (1m)... simple" and "Build a target architecture following my
proposal"; their sketch: pyramid -> node per 2 x 2 m -> pull to the lane centre -> merge -> pull -> classify -> top-K -> self-attention
x n -> connect probability -> nodes and connections.

## Target chain

| # | step | what it does | today | change |
|---|---|---|---|---|
| 1 | Pyramid | frozen GaussianCaR features -> pyramid, 1 m centre map (line, heading, offset) | the same | none |
| 2 | Node per 2 m cell | existence, position, heading, 8 flags (stop, exit, split, merge, start, end, window in / out) | the same | none |
| 3 | Pull to the lane centre | `qsnap.snap` moves every cell's node softly onto the 1 m centre map, before anything reads it | at delivery, on the 512 tokens, after the head | move in front of the merge, into the training forward: built as the switch `train_pull` (card E495, branch `lane/pull-train`, default off; not run) |
| 4 | Merge into the stronger node | a node within r of a higher-ranked node of its direction gives it position, heading, token and existence (weighted by existence, noisy-OR) and drops out; rank: special (a flag of split, merge, lane start, lane end) before normal, then existence; a special node is not absorbed | two steps: Matrix-NMS on the grid in the training forward (radius 1.75 m, weak decay, no rank, no direction); the close-token step at delivery only (1.4 m, split / merge protected) | one step on the grid in the training forward; both of today's go |
| 5 | Pull again | the merged node moved: `qsnap.snap` puts it back onto the centre line | - | new, one more `snap` |
| 6 | Classify | the node flags of step 2 give the merge its rank; the seven-way type softmax after attention stays | the same | optional later: one softmax per cell {none, normal, split, merge, stop, start} in the place of existence + flags |
| 7 | Top-K | the K best nodes become tokens | K 512 | after the merge; K 416 would hold every VAL frame, but saves no measurable time (below) |
| 8 | Self-attention x 3 | relative-geometry bias, allowed pairs | the same | none |
| 9 | Connect probability | per node a softmax over successors and `none`, short and long | the same | none |
| 10 | Nodes and connections | the two soft output layers (D222), four thresholds, direction blended with the link chords | the same | not in the sketch; kept, they were adopted |

One place differs from the sketch: the classes must exist BEFORE the merge (its rank needs them), so they come out of node generation.
The second pull is the sketch's again: it had been dropped for a merge that only removes, which moves nothing; the owner then said
"merging into stronger can lead to more clean graphs + less calc time".

## Intersection entry and exit points: an experiment decides
The owner (2026-12-20, this chat): "I need to know whether I need intersection start and stop point, this is not my decision , but an
experiment decision. From my point of view, the concept is cleaner with just split, merge, start, stop ..."

Words: the GT calls an intersection's entry `stop` and its exit `exit`; a lane's own beginning and end are `start` and `end`. The
owner's four are read here as split, merge, lane start, lane end (window border included); the intersection `stop` / `exit` are the
two in question. The special rank of the merge step (row 4) is therefore split, merge, start, end.

What is known:
- They are not in the score and do not change the delivered graph (the read-out keeps a node by `p_none`; the close-token step
  protects splits and merges only). They can only help or hurt training, so only a training run answers.
- On VAL, 291 frames: 6.8 entries a frame, 36 % of them also splits; 6.7 exits, 45 % also merges (`PLAN_token_tracer.md`, "Entries
  and exits").
- Today they are used beyond their class: the node table puts no node inside an intersection, so every way through it is one long
  link from the entry node to the exit node. Without nodes inside crossings (E493) the points stay, whatever their class.
- E483 / E484 compared outline labels with nodes inside areas; they did not test the classes.

The test (control: base v2 as stored, VAL, two seeds):

| arm | nodes inside crossings | entry / exit in the labels |
|---|---|---|
| base (stored) | no | class and point |
| `noclass` | no | the point stays as a plain lane node; no class in the node flags, the type softmax, the pixel targets |
| `nodestep` (E493's arm, Experiment III, 2026-12-20; its `nodes` is gone: the close-token step in training, a label rule, nodes inside crossings) | yes | class and point |
| `clean` (the owner's concept) | yes | no class, no extra point |

`noclass` against base says whether the class is needed, `clean` against `nodestep` whether class and point are needed once nodes run
through the crossing, `clean` against base what the concept costs or gives. Rule, to stand in the card before any number: the arm
without is taken unless it is worse by more than 0.010 in topo F1 or in junction F1, or breaks a guard. New runs: `noclass` and
`clean`, two seeds each, about 3 h a run; `nodestep` (the control of `clean`, in place of the former `nodes`) and the switches for it are E493's
(not coded, its card in review, 2026-12-20). Not carded.

## Training
- The merge has no parameter. The node loss already reads the existence after Matrix-NMS (`loss_qgraph.node_loss` on `no["e"]`), so the
  node head learns around whatever stands there; the new step takes that place. (A learned radius got no gradient: E485.) With merging,
  an absorbed node's position and token reach the output through the average, so they get a training signal too.
- The link loss and the curve loss reach the pixel map through the pull: a gradient path that does not exist today.
- Target points (D236): every event node keeps a target point along its line, every other position is trained across the line only.
  Base v2 trains the node head with no position term (`node_pos none`, D177); the existing option `across` keeps the full offset of event
  nodes (D172). The champion is unchanged (D182). The pull moves a node along its line too (a weighted mean of the line points near
  it): whether that hurts event nodes is read in E495 (`split_eval`).
- Stays hard (R1, named): the rank order, the valid cut at 0.05, top-K, the pair gate and the 8 m split, the skip layer's eight
  strongest links, the four thresholds; GaussianCaR is frozen.

## Probes (delivery only, base v2 E479.a_s0 / _s1, VAL, 873 frames; diagnostics, no record)
**Remove or average** (the owner: "Is there an option for merging into a close stronger node?", "Probe it"). The nodes the delivered
close-token step removes give their values to the node that stays; difference to the removing step, seed 0 / seed 1:

| what stays takes over | topo F1 | junction F1 |
|---|---|---|
| (no close-token step at all) | -0.021 / -0.020 | -0.158 / -0.158 |
| position across its heading | +0.000 / +0.001 | +0.002 / +0.005 |
| position and heading | +0.001 / +0.001 | +0.000 / +0.001 |
| also node token and existence | +0.003 / +0.002 | +0.006 / +0.006 |

Averaging gains little on a stored network (at most +0.003 topo F1; the junction intervals include 0) and costs nothing in score. It is
cleaner, seed 0 / seed 1: vertices per 100 m 13.02 -> 12.78 / 13.07 -> 12.84, duplicate share 0.0085 -> 0.0078 / 0.0089 -> 0.0072,
junction precision +0.018 / +0.020 at recall -0.008 / -0.012. The target takes it (the owner's wish). The step itself matters. What a
trained merging step would do is not measured.

**Calc time** (the owner: "less calc time"): after the close-token step 225 / 219 tokens a frame are left on average, at most 410 / 413
of the 512 slots (15 % of frames keep more than 320). E479.a_s0 with K 512 / 416 / 384: whole network 45.3 / 46.3 / 45.9 ms a frame,
attention head alone 17.7 / 17.3 / 18.3 ms (RTX 3060, batch 1, eager, 24 frames; the replayed path was not timed). Fewer tokens save
nothing measurable there.

**The pull moved in front of the merge, no training** (E495's delivery reference, both seeds): the stored E479.a_s0 / _s1 with every
node pulled before the merge, the head and the close-token step, against their own stored delivery, difference [95 %]:

| | seed 0 | seed 1 |
|---|---|---|
| junction F1 | +0.037 [+0.024, +0.049] (0.549 -> 0.586; precision 0.520 -> 0.624, recall 0.581 -> 0.553) | +0.040 [+0.021, +0.059] (0.554 -> 0.594) |
| topo F1 | -0.006 [-0.007, -0.004] | -0.003 [-0.006, -0.001] |
| lanes found | -0.015 [-0.019, -0.011], beyond the guard of 0.01 | -0.016 [-0.020, -0.012] |

Intersections gain clearly, a few lanes are lost. The head and the thresholds were trained and chosen on unmoved nodes: whether
training, or other thresholds, give the lanes back is not measured.

Still open:
- The radius: 1.0, 1.2 or 1.4 m. 8-frame smoke test (one scene, no result): at 1 m 315 delivered nodes a frame against 238 and
  junction F1 0.08 against 0.19. The full run waits for a quiet machine (`close_rule_probe.py`).
- Whether the special-node rank helps, and whether the direction gate matters.
- Scripts, logs, results: `<runs>/lane_center/_scratch/merge_probe_2026-12-20/`.

## Risks
- E481 put the close-token step into the forward (on tokens): topo F1 +0.014, junction F1 -0.010, a tie. This design is close to it.
- E493 (nodes on the connectors inside intersections, Experiment III) puts nodes of different directions within 1 m: the direction
  gate stays. Its measurement (2026-12-20, VAL 873 frames, `experiments/E491_missed_junctions/probe/crossing_oracle.py`, on
  `lane/open-ends`): with nodes inside crossings the close-token step (dir14, 1.4 m) removes 22 % of all fork-arm heads (7 % today), 82 %
  of those by a token of another lane (the sibling arm 37 %, another connector 44 %). A merge into the stronger token would join two lanes
  there. The merge of this design is therefore not built before it is tested on E493's tables; a narrower window across the heading is
  one rule to try, the direction gate alone is not enough.
- Averaging at a fork places a node between the branches: the direction gate and the special rank were the guard; where arms lie side
  by side (above) they do not hold.
- Labels: a removed node stays covered by its remover, so its links lose their source token (20 % of the splits and 40 % of the merges
  lose an arm, E493 chat). Any removing or merging step in the training forward needs E493's label rule (a GT node counts as covered
  only when a token is assigned to it: +0.014 topo F1, +0.041 junction F1 at the ceiling over today's labels), not a rule of our own.

## Build order (each a switch, default off, a test, a card; control: base v2)
1. The pull before the merge (the owner: "Add the pull to lane centre to the training if not there btw... that is a really
   important change", "maybe the base for all other chats"): E495. It comes first and needs no probe.
2. The probes pick radius and rank.
3. One trained merging step on the grid in the place of Matrix-NMS, the second pull after it; the delivery step removed. Needs E493's
   label rule (`steprule`) and a test of the merge on E493's tables (the fork arms, Risks).
4. One class softmax per cell.
5. A smaller K, timed.
A run takes about 3 h a seed (E489).

## Not in this design
The top-down tracer (`PLAN_top_down.md`), the road graph, the map.
