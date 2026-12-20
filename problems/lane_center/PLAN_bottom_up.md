# The bottom-up path: target architecture (proposal, for discussion)

Status 2026-12-20, chat "Bottom up lane center graph generation". Nothing is coded or carded. **Agreed by the owner (typed "Agreed"
in this chat, to "Do you agree to take the classes from node generation and drop the second pull?"):** those two departures from the
sketch. Not answered yet: Q-2026-11-29a (are stops, exits, starts, ends and window borders also target points along the lane, as
splits and merges are; asked for this path and for the line ends of `PLAN_top_down.md`) and the drop of E485. The owner's words: "you could
remove a node if a higher classified node or special node is near (1m)... simple" and "Build a target architecture following my
proposal"; their sketch: pyramid -> node per 2 x 2 m -> pull to the lane centre -> merge -> pull -> classify -> top-K -> self-attention
x n -> connect probability -> nodes and connections.

## Target chain

| # | step | what it does | today | change |
|---|---|---|---|---|
| 1 | Pyramid | frozen GaussianCaR features -> pyramid, 1 m centre map (line, heading, offset) | the same | none |
| 2 | Node per 2 m cell | existence, position, heading, 8 flags (stop, exit, split, merge, start, end, window in / out) | the same | none |
| 3 | Pull to the lane centre | `qsnap.snap` moves every cell's node softly onto the 1 m centre map, before anything reads it | at delivery, on the 512 tokens, after the head | move in front of the merge, into the training forward |
| 4 | Merge | a node loses existence when a higher-ranked node of its direction lies within r; rank: special (a flag of stop, exit, split, merge, start, end) before normal, then existence; a special node is not removed | two steps: Matrix-NMS on the grid in the training forward (radius 1.75 m, weak decay, no rank, no direction); the close-token step at delivery only (1.4 m, split / merge protected) | one step on the grid in the training forward; both of today's go |
| 5 | Pull again | only if the merge moves the surviving node | - | dropped with a removing merge (nothing moved) |
| 6 | Classify | the node flags of step 2 give the merge its rank; the seven-way type softmax after attention stays | the same | optional later: one softmax per cell {none, normal, split, merge, stop, start} in the place of existence + flags |
| 7 | Top-K | the K best nodes become tokens | K 512 | after the merge; K may shrink (to be measured) |
| 8 | Self-attention x 3 | relative-geometry bias, allowed pairs | the same | none |
| 9 | Connect probability | per node a softmax over successors and `none`, short and long | the same | none |
| 10 | Nodes and connections | the two soft output layers (D222), four thresholds, direction blended with the link chords | the same | not in the sketch; kept, they were adopted |

Two places differ from the sketch: the classes must exist BEFORE the merge (its rank needs them), so they come out of node generation;
and a merge that only removes leaves nothing for a second pull.

## Training
- The merge has no parameter. The node loss already reads the existence after Matrix-NMS (`loss_qgraph.node_loss` on `no["e"]`), so the
  node head learns around whatever stands there; the new step takes that place. (A learned radius got no gradient: E485.)
- The link loss and the curve loss reach the pixel map through the pull: a gradient path that does not exist today.
- Stays hard (R1, named): the rank order, the valid cut at 0.05, top-K, the pair gate and the 8 m split, the skip layer's eight
  strongest links, the four thresholds; GaussianCaR is frozen.

## Open until the probes end (delivery only, base v2 E479.a_s0 / _s1, VAL; diagnostics, no record)
- The radius: 1.0, 1.2 or 1.4 m. 8-frame smoke test (one scene, no result): at 1 m 315 delivered nodes a frame against 238 and
  junction F1 0.08 against 0.19.
- Whether the special-node rank helps, and whether the direction gate matters.
- Remove or average (the merge probe).
- Scripts, logs, results: `<runs>/lane_center/_scratch/merge_probe_2026-12-20/`.

## Risks
- E481 put the close-token step into the forward (on tokens): topo F1 +0.014, junction F1 -0.010, a tie. This design is close to it.
- E493 (nodes on the connectors inside intersections, Experiment III) puts nodes of different directions within 1 m: the direction
  gate stays.

## Build order (each a switch, default off, a test, a card; control: base v2)
0. The probes pick radius and rank.
1. One trained merge step on the grid in the place of Matrix-NMS; the delivery step removed.
2. The pull before the merge.
3. One class softmax per cell.
4. A smaller K, timed.
A run takes about 3 h a seed (E489).

## Not in this design
The top-down tracer (`PLAN_top_down.md`), the road graph, the map.
