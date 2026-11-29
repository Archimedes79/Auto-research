# E438 the node position trained across the GT line only (D172)

The card is the json block below: `research check <problem> E438` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E438",
 "title": "the node position trained across the GT line only (D172)",
 "question": "on VAL: does the champion's stage 2 with B''s node position loss measured across the GT line only (event nodes keep the full offset) deliver nodes closer to the lines without breaking a guard?",
 "hypothesis": "the node head learns an L1 offset in grid axes to one target point per 2 m cell; for a line at an angle to the grid the larger of the two axis errors takes the gradient, so the along-line error competes with the across-line one; measured across the line only, the node head's across-line error falls, mostly on lines 20 - 70 degrees to the grid axes, F1@0.5 rises a little, topo F1 stays",
 "prediction": 0.002,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E436.champ", "note": "the champion (E435's networks), predicted and scored on 2026-11-29"},
  "lateral": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "node_pos": "lateral"}}, "note": "the champion's stage 2 from the same stage-1 heads with B''s node position loss across the line (D172); delivered with the map snap and the close-token step as the champion"}
 },
 "rule": {},
 "kill": [],
 "note": "ordered by the owner on 2026-11-29 (D172: the nodes are pulled perpendicular onto the GT line; the system is prepared that way; not doing it is no alternative). The change is a loss in stage 2, default off; one arm, no setting tuned; no card kill, the trainer's own kills apply. An adoption follows the numbers and a review (D171)"
}
```

## Why
- The node head of B' learns per 2 m cell an offset to one target point, the GT lane point nearest to the cell centre (`qtargets.node_table`; the GT
  points are 0.5 m apart, so the target is the foot of the perpendicular from the cell centre within about 0.25 m along the line, except where a line
  clips a cell corner), with an L1 loss in grid axes (`loss_qgraph.node_loss`).
- The champion's nodes on VAL (seed 0, scratch, no record; nodes kept by the head, within 2 m of the evaluation GT, heading cosine above 0.8): the
  distance across the line is 0.244 m median at the node head and 0.214 m after the map snap; it grows with range (node head 0.16 m within 15 m, 0.48 m
  beyond 45 m); 27.8 % of the nodes lie more than 0.5 m off the line. The predicted in-cell offset is compressed (slope 0.66): headroom, not evidence
  for this mechanism.
- Oracle (seed 0, scratch): every delivered node within 2 m moved onto its line: topo F1 0.701 -> 0.741, F1@0.5 0.679 -> 0.846.
- SLIDE (VAL, all frames, scratch): the training GT's own nodes scored as the prediction: as they are topo F1 0.9675, F1@0.5 0.9912; every non-event
  node slid along its line by U(-0.9, 0.9) m: 0.9663 / 0.9912 (heading 1.04 -> 1.30 deg); moved across by N(0, 0.15 m): 0.9644 / 0.9908 (heading 3.9
  deg); across by N(0, 0.3 m): 0.9562 / 0.9599. The place along the line inside a cell does not matter for the score, the distance across does.
- Prior work: E282 (tag v1) changed the node existence target (zone matching), not the position; no earlier test of a position loss across the line.

## The change
`loss_qgraph.node_loss(pos="lateral")`: for a node that is no event the position term is |(offset - target) x tangent|, the distance across the GT line
through the target point; an event node (any of the 8 flags: stop, exit, split, merge, start, end, window in / out) keeps the L1 to its point. Only stage 2
trains with it (`jlive_train --node-pos lateral`, base config `stage2.node_pos`, default off); stage 0's loss and stage 1 are unchanged. The offset stays
inside its cell (tanh, +-1 m), so the spacing stays about one node per 2 m.

## Control
`champ` was trained at commit 94c38c591483. Checked before the start (2026-11-29, scratch run, seed 0, commit dc06db87ed2d of this branch, the code of the
snapshot): stage 2 with the new options off repeats `E429.retrain_s0`'s logged numbers at steps 100 - 700 of the 3000-step schedule bit for bit (12
numbers each: losses, gradient norm, learning rate, update norm, nearest tokens). So no retrained control arm.

## Prediction and what would refute it
VAL, `lateral` against `champ`, pooled over the seeds: F1@0.5 +0.003, topo F1 +0.002 (inside the band: TIE expected), heading error within +0.3 deg,
vertices per 100 m and duplicates within +-0.5 / +-0.005. A null reference: E437 (a stage-2 change that does not act on positions) moved F1@0.5 by
-0.0007 / +0.0011 and the heading by -0.13 / -0.25 deg. Mechanism (diagnostic, both seeds, the same selection as above, the share of matched nodes
reported): the node head's across-line distance (before the snap: what the loss sees) falls by at least 0.01 m in median, more than E437.forkall's change
against the champion, and more on lines 20 - 70 degrees to the grid axes than on lines along an axis. Refuted: the F1@0.5 gain below +0.002 on either
seed, or the across-line distance at the node head not lower than the null.
Risk named: nodes that slide inside their cells could swap their GT-node labels (matching by distance, `lane_tokcache.assign_greedy`) or be removed by the
close-token step (1.4 m along a stronger token): the logged GT-node coverage and nearest-token distance are compared with E429.retrain's at the same
steps.

## How the verdict is read
The standard rule against `champ` with the problem's guards. D172 makes the lateral loss the design whatever the size of the gain; the run shows what it
changes and that no guard breaks. A KEEP or a TIE without a broken guard is a candidate for the base recipe; the owner decides (D171). A TIE covers only
stage 2 (3000 steps at lr 1e-4 moved the head little in E437): it does not test the lateral loss in stage 0.

## Design delta
DESIGN.md, the losses row: "in stage 2, B''s node loss measures the position across the GT line (D172); event nodes keep their point". R6: stage 2's loss.
R1 unaffected (a loss).

## Plan
- Code on branch `lane/lateral-assign` (main merged, D172 there): `loss_qgraph.node_loss(pos)`, `jlive_train --node-pos`, base config `stage2.node_pos`;
  tests `test_qgraph.node_pos_lateral` (by hand, events, gradient across the line only), `test_jlive_train` (the option reaches the loss, its mutant
  killed), `test_lane_train`. The snapshot also holds E439's code (default off).
- Runs: stage2 (3000 steps), predict, evaluate, both seeds. TEST is not touched.

## Conclusion
Verdict (`research judge`, 2026-11-29): `lateral` TIE, topo F1 -0.0021 pooled (interval [-0.0032, -0.0012]; seeds -0.0031 / -0.0010), no guard
broken (the pooled interval lies wholly below zero and both seeds are negative: a small, consistent loss inside the band). `prediction_hit` in
verdict.json concerns the topo F1 prediction (+0.002 within the band). The refutation clause: its first count holds, the second does not:
- F1@0.5 -0.0002 / -0.0006 (bar +0.002 on each seed): refuted. F1@1.0 -0.0011 / -0.0005, heading -0.08 / -0.02 deg, vertices per 100 m
  +0.01 / -0.06, duplicates -0.0015 / +0.0007.
- Mechanism (scratch `temp/lane_qual/lat_stage.py`, VAL, the card's selection, 91.7 / 91.5 % of the kept nodes matched): the node head's median
  across-line distance 0.2440 -> 0.2362 m (seed 0, -0.0078) and 0.2446 -> 0.2344 m (seed 1, -0.0102); the null E437.forkall +0.0002 / -0.0001. So
  the node head IS lower than the null (the clause's second count does not refute), but the mechanism prediction misses its 0.01 m bar on seed 0.
  Nodes more than 0.5 m off: 27.8 -> 27.0 % and 28.0 -> 27.0 %. By angle the gain is NOT larger on lines 20 - 70 deg to the grid axes (12 % of the
  nodes): axis-aligned -0.0081 / -0.0106 m, diagonal -0.0051 / -0.0015 m: the angle condition misses on both seeds. In stage 2 the hypothesis's
  mechanism (the along-line error of an L1 in grid axes competes with the across-line one) is not supported; stage 0, where the node head and B''s
  pixel map learned with that L1, is not tested.
- After the map snap (the delivered nodes) the gain is gone: 0.2141 -> 0.2133 m and 0.2101 -> 0.2094 m (-0.0008 / -0.0007). The output snap moves the
  nodes onto B''s pixel centre map (frozen in stage 2), so the node head's offset barely decides the delivered position.
- The named risk did not occur: GT-node coverage 0.982 at step 3000 as `E429.retrain` on both seeds; nearest-token distance 0.854 / 0.793 m against
  0.791 / 0.841 m.
- Cost: no run of the comparison was timed on a quiet host (`cost.quiet` 0 everywhere); the change is a training loss and adds nothing at inference.

What it means: in stage 2 the loss across the line reaches the node head (3 - 4 % closer) but not the graph, because the map snap decides where a
delivered node lies. The diagonal weakness is real (after the snap 0.41 m on diagonal lines against 0.19 - 0.20 m along an axis) and the stage-2 loss
does not remove it.
Pulling the delivered nodes onto the line needs the loss where the position is decided: on the snapped positions (the pixel centre map of B', i.e. the
pyramid, trained) or a snap that follows the node head, or the loss in stage 0. Per the card a TIE without a broken guard is a candidate for the base
recipe (D172 makes the loss the design); the owner decides (D171).
