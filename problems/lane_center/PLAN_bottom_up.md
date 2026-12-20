# The bottom-up path: target architecture (proposal, for discussion)

Status 2026-12-20, chat "Bottom up lane center graph generation". Nothing is coded or carded. **Agreed by the owner (typed "Agreed"
in this chat, to "Do you agree to take the classes from node generation and drop the second pull?"):** those two departures from the
sketch. Not answered yet: Q-2026-11-29a for lane starts and ends (target points along the lane, as splits and merges are?) and the
drop of E485; intersection entries and exits are decided by the experiment below. The owner's words: "you could
remove a node if a higher classified node or special node is near (1m)... simple" and "Build a target architecture following my
proposal"; their sketch: pyramid -> node per 2 x 2 m -> pull to the lane centre -> merge -> pull -> classify -> top-K -> self-attention
x n -> connect probability -> nodes and connections.

## Target chain

| # | step | what it does | today | change |
|---|---|---|---|---|
| 1 | Pyramid | frozen GaussianCaR features -> pyramid, 1 m centre map (line, heading, offset) | the same | none |
| 2 | Node per 2 m cell | existence, position, heading, 8 flags (stop, exit, split, merge, start, end, window in / out) | the same | none |
| 3 | Pull to the lane centre | `qsnap.snap` moves every cell's node softly onto the 1 m centre map, before anything reads it | at delivery, on the 512 tokens, after the head | move in front of the merge, into the training forward: built as the switch `train_pull` (card E495, branch `lane/pull-train`, default off; not run) |
| 4 | Merge | a node loses existence when a higher-ranked node of its direction lies within r; rank: special (a flag of split, merge, lane start, lane end) before normal, then existence; a special node is not removed | two steps: Matrix-NMS on the grid in the training forward (radius 1.75 m, weak decay, no rank, no direction); the close-token step at delivery only (1.4 m, split / merge protected) | one step on the grid in the training forward; both of today's go |
| 5 | Pull again | only if the merge moves the surviving node | - | dropped with a removing merge (nothing moved) |
| 6 | Classify | the node flags of step 2 give the merge its rank; the seven-way type softmax after attention stays | the same | optional later: one softmax per cell {none, normal, split, merge, stop, start} in the place of existence + flags |
| 7 | Top-K | the K best nodes become tokens | K 512 | after the merge; K may shrink (to be measured) |
| 8 | Self-attention x 3 | relative-geometry bias, allowed pairs | the same | none |
| 9 | Connect probability | per node a softmax over successors and `none`, short and long | the same | none |
| 10 | Nodes and connections | the two soft output layers (D222), four thresholds, direction blended with the link chords | the same | not in the sketch; kept, they were adopted |

Two places differ from the sketch: the classes must exist BEFORE the merge (its rank needs them), so they come out of node generation;
and a merge that only removes leaves nothing for a second pull.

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
| `nodes` (E493's arm, Experiment III) | yes | class and point |
| `clean` (the owner's concept) | yes | no class, no extra point |

`noclass` against base says whether the class is needed, `clean` against `nodes` whether class and point are needed once nodes run
through the crossing, `clean` against base what the concept costs or gives. Rule, to stand in the card before any number: the arm
without is taken unless it is worse by more than 0.010 in topo F1 or in junction F1, or breaks a guard. New runs: `noclass` and
`clean`, two seeds each, about 3 h a run; `nodes` and the switch for it are E493's (not coded, the owner's word). Not carded.

## Training
- The merge has no parameter. The node loss already reads the existence after Matrix-NMS (`loss_qgraph.node_loss` on `no["e"]`), so the
  node head learns around whatever stands there; the new step takes that place. (A learned radius got no gradient: E485.)
- The link loss and the curve loss reach the pixel map through the pull: a gradient path that does not exist today.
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

Averaging is worth at most +0.003 topo F1 on a stored network (the junction intervals include 0): the merge stays a removing one.
The step itself matters. What a trained averaging step would do is not measured.

**The pull moved in front of the merge, no training** (E495's delivery reference; seed 0 only, seed 1 ran out of memory): the stored
E479.a_s0 with every node pulled before the merge, the head and the close-token step, against its own stored delivery:

| | stored | pulled first | difference [95 %] |
|---|---|---|---|
| junction F1 | 0.549 | 0.586 | +0.037 [+0.024, +0.049] (precision 0.520 -> 0.624, recall 0.581 -> 0.553) |
| topo F1 | 0.8017 | 0.7961 | -0.006 [-0.007, -0.004] |
| lanes found | 0.774 | 0.759 | -0.015 [-0.019, -0.011], beyond the guard of 0.01 |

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
  gate stays.

## Build order (each a switch, default off, a test, a card; control: base v2)
1. The pull before the merge (the owner: "Add the pull to lane centre to the training if not there btw... that is a really
   important change", "maybe the base for all other chats"): E495. It comes first and needs no probe.
2. The probes pick radius and rank.
3. One trained merge step on the grid in the place of Matrix-NMS; the delivery step removed.
4. One class softmax per cell.
5. A smaller K, timed.
A run takes about 3 h a seed (E489).

## Not in this design
The top-down tracer (`PLAN_top_down.md`), the road graph, the map.
