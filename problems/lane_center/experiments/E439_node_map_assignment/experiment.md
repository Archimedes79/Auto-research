# E439 the nodes assigned to the map pieces, trained (D172)

The card is the json block below: `research check <problem> E439` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E439",
 "title": "the nodes assigned to the map pieces, trained (D172)",
 "question": "on VAL: does the champion's stage 2 with an assignment of every token to the pieces of the frame's map, trained end to end, assign the delivered nodes to the right map pieces better than the geometric assigner alone, without breaking a guard of the graph?",
 "hypothesis": "the geometric assigner (distance and heading to the map's shape points after a soft registration) already puts most nodes on the right piece; training tunes its geometry (sigma, lambda, the dustbin cost) and adds a term of the token head's final features, so lane accuracy and dustbin recall rise; the graph itself stays within the band",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E436.champ", "note": "the champion (E435's networks), predicted and scored on 2026-11-29"},
  "assign": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "assign_map": 1}, "gpu_mb": {"stage2": 5100}}, "note": "the champion's stage 2 with the map assignment in the head and its loss (D172)"},
  "system": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "assign_map": 1, "node_pos": "lateral"}, "gpu_mb": {"stage2": 5100}}, "note": "the D172 system: the map assignment and B''s node position across the line (E438) together"}
 },
 "rule": {},
 "kill": [{"metric": "total", "after_step": 500, "above": 2.6}],
 "note": "ordered by the owner on 2026-11-29 (D172: the assignment of the line pieces to the map's line pieces is the end goal of the system; the nodes may be assigned directly; a simple solution, trained). The verdict reads the graph (score and guards); the assignment numbers come from evaluation/assign_eval.py beside it (the evaluation step does not report them: its adapter is protected). No setting tuned. An adoption follows the numbers and a review (D171)"
}
```

## Why
- PROBLEM.md names the map assignment as part of the product; the champion delivers none. B' holds a map encoder and an assigner from its stage 0 (E273
  stage E, `qassign`), never run on the token path.
- The map: `map_sim.make_map`, the lane GT's pieces with their ids, geometry and relations (successor, predecessor, left, right, opposite), lane index and
  count, with simulated errors; the correct piece of every GT piece is known by construction. This is a lane-level map with lane geometry, not the logical
  SD road graph R9 names and not "without an HD map": it tests the mechanism, not yet the product's map. VAL uses one fixed map per frame ('error' mode:
  1 - 2 m shift, yaw N(0, 1 deg), shapes thinned 0.5 - 1.5 m, 5 % of the pieces dropped), written once into the map store; training draws a random map per
  item ('train' mode). Every TRAIN frame of the token data has a lane GT (the GT tables are made from it).
- Prior work: E389 (tag v1) learned an association of the tokens to SD-route samples: TIE, and a wrong map was not safe. New here: lane-level pieces, the
  geometric assigner as the start, and the labels of the scorer's own rule.
- Baseline (scratch, seed 0, `assign_eval --geometric` on the champion's dump): lane accuracy 0.953, dustbin precision 0.949, recall 0.640, purity 0.963.

## The change
- `jtoken.JTokenHead(amap)` (args `assign_map`): after the wiring, `qassign.MapEncoder` encodes the map (its start: B''s trained map encoder) and
  `qassign.Assigner` gives every valid token a softmax over the map's pieces and a dustbin: logit = -(distance^2 / sigma^2 + lambda (1 - heading cosine)) to
  the map's shape points after two rounds of a soft registration (rotation +-6 deg, shift +-5 m, weighted by 1 - p_none), plus a learned term of the token's
  final features and the encoded map (its weights start at N(0, 0.01): near zero, so the start is close to the geometric assigner). Computed at the head's
  input positions (before the map snap); no hard step; the loss reaches the head, the node head (the positions) and both map modules.
- Labels (`map_store.assign_targets`, the scorer's rule and constants): a token within 1 m of a GT lane belongs to the map pieces of the GT pieces there
  (none in the map: the dustbin); farther than 2 m from every lane: the dustbin, weight 0.3; between: no label. Loss `loss_jtoken.assign_nll` (weight 1).
- Predict: the head reads the frame's map from the map store (`net/prep/map_store.py`, an input like the features; the step reads no ground truth) and
  the dump holds every token's distribution. `evaluation/assign_eval.py` scores it with `qgraph_eval.assign_numbers` on the delivered nodes.
- Cost: +0.12 M parameters (map encoder 0.115 M, assigner 0.008 M); a 60-step smoke reserved 4.85 GB (gpu_mb 5100) at about 0.5 s per step: about 25 min
  per run, 4 runs.

## Prediction and what would refute it
Graph (the verdict), both arms against `champ`: topo F1 within the band (TIE), no guard broken; F1@0.5: `assign` within -0.005 (the assignment pulls the
node positions towards a map shifted by up to 2 m), `system` +0.003.
Assignment (assign_eval, VAL 873 frames, both seeds; lane accuracy over the e-weighted kept nodes within 1 m of a GT lane, dustbin over those beyond 2 m or on
a piece the map lacks): learned lane accuracy 0.97, dustbin recall 0.75, dustbin precision not below the geometric's - 0.02. Three readings per run: learned,
geometric (the start), tuned (the run's trained sigma, lambda, c_bin, no learned term: the share of the geometry alone). Refuted: learned lane accuracy
less than +0.01 above the geometric on the same run's nodes on either seed. The learned term is credited only with what learned gains over tuned.
Not tested: a wrong map (another frame's map, a shift of 3 - 5 m); the graph reads no map at inference, so the guards do not see it.

## How the verdict is read
The standard rule on topo F1 with the guards says whether the assignment harms the graph. The assignment itself is read from assign_eval (learned, tuned,
geometric, per seed). A run with no broken guard and the assignment above the bar is a candidate (D171). The evaluation step's adapter (protected) does not
report the assignment; the exact edit that adds it is handed to the owner.

## Control
As E438 (checked at commit dc06db87ed2d: stage 2 with the new options off repeats `E429.retrain_s0` at steps 100 - 700 bit for bit): no retrained control
arm.

## Design delta
DESIGN.md, the chain: "7 Map assignment: every delivered node gets a distribution over the pieces of the map and a dustbin (D172)"; the losses row: the
assignment's likelihood. R1: soft, no rule step. R9: the map here is lane-level with lane geometry; the logical SD graph and the wrong-map test are open.

## Plan
- Code on branch `lane/lateral-assign`: `net/prep/map_store.py`, `jtoken` (amap), `lane_net.head_batch`, `lane_live_data` (maps 'train'), `loss_jtoken.assign_nll`,
  `jlive_train --assign-map`, `lane_predict` (the map store), `evaluation/assign_eval.py`, `qassign` (road=False: no host sync); tests `test_lane_net._t_amap`
  (labels and loss by hand, the gradient, the wiring untouched, the geometric baseline), `test_jlive_train` (two steps, the loss at weight 1 in the logged
  total, the map encoder's start, two mutants killed), `test_lane_train`. The VAL map store is built.
- Runs: stage2 (3000 steps), predict, evaluate, both seeds, two arms; then assign_eval on every run. A card kill: the logged total above 2.6 after step 500
  (the champion's recipe logs about 1.9, the assignment adds about 0.2). TEST is not touched.

## Conclusion
Verdict (`research judge`, 2026-11-29): both arms TIE, no guard broken. `assign` topo F1 +0.0009 pooled (interval [-0.0007, +0.0028]), F1@0.5
+0.0008 / +0.0008 (prediction within -0.005: hit); `system` -0.0021 (interval [-0.0040, -0.0004]), F1@0.5 -0.0006 / -0.0008 (prediction +0.003:
missed; its node head is as close to the lines as E438's, 0.2364 / 0.2343 m, and the map snap takes it away the same way).

Assignment (`evaluation/assign_eval.py`, VAL 873 frames; seed 0 / seed 1):

| run | reading | lane_acc | dust_P | dust_R | purity |
|---|---|---|---|---|---|
| assign | learned | 0.9518 / 0.9531 | 0.9218 / 0.9286 | 0.7347 / 0.7340 | 0.9585 / 0.9576 |
| assign | geometric | 0.9528 / 0.9532 | 0.9478 / 0.9477 | 0.6412 / 0.6439 | 0.9629 / 0.9614 |
| assign | tuned | 0.9558 / 0.9557 | 0.9279 / 0.9252 | 0.7361 / 0.7385 | 0.9624 / 0.9604 |
| system | learned | 0.9520 / 0.9539 | 0.9216 / 0.9293 | 0.7316 / 0.7345 | 0.9579 / 0.9581 |
| system | geometric | 0.9530 / 0.9531 | 0.9485 / 0.9479 | 0.6402 / 0.6420 | 0.9626 / 0.9605 |
| system | tuned | 0.9559 / 0.9559 | 0.9274 / 0.9263 | 0.7350 / 0.7386 | 0.9612 / 0.9601 |

- Refuted: learned lane accuracy -0.0010 / -0.0000 (`assign`) and -0.0010 / +0.0008 (`system`) against the geometric on the same nodes (bar +0.01 on
  each seed). Also missed: learned lane accuracy 0.952 - 0.954 against the predicted 0.97, dustbin recall 0.732 - 0.735 against 0.75. The trained
  geometry alone (tuned: sigma, lambda, c_bin) gives +0.0025 - 0.0030 and the dustbin recall 0.64 -> 0.74; the learned term adds nothing
  over it (learned is below tuned in lane accuracy, dustbin recall and purity on every run; only its dustbin precision is higher, on seed 1). The dustbin precision falls 0.948 -> 0.922 - 0.929: against the floor of the
  same run's geometric - 0.02 it is below on seed 0 in both arms (0.9218 / 0.9216 against 0.9278 / 0.9285) and just above on seed 1 (0.9286 / 0.9293
  against 0.9277 / 0.9279); against the champion's geometric (the Baseline, floor 0.929) `assign` seed 1 is below too.
- The ceiling (scratch `temp/lane_qual/asg_oracle.py`): the geometric assigner on the GT's own lane points (every 2 m, the GT tangent: perfect nodes)
  with the store's maps reaches lane_acc 0.9606 (3.9 % on a wrong piece, 0.06 % to the dustbin; points on a piece the map lacks go to the dustbin 58 %
  of the time); with an exact map 0.9999. The system's nodes reach 0.953. Roughly (the readings are on different bases: e-weighted kept nodes against
  unweighted GT points; the exact map also holds the 10441 points of the dropped pieces) the node positions cost about 0.008 and the map's errors about
  0.039. The card's bar (0.963) lay above what perfect nodes reach with the starting geometry.
- Where the map errors come from: the errors (wrong piece or dustbin) grow with the map's simulated shift (2.8 % below 1.25 m, 3.4 / 4.5 % between,
  5.2 % above 1.75 m). Inferred, not measured: the soft registration leaves part of the shift (the residual shift after the registration is not
  measured; yaw, thinning and dropped pieces are not separated from it). They are spread over the frames (80 % of the frames have some, 19 % more than 5 %, 1 % more than 20 %, none
  more than half). By relation to the right piece: 27 % its left / right neighbour, 8 % its successor / predecessor, 65 % no direct relation.
- The graph: the head with the map does not touch the wiring (test); `assign` is a TIE on topo F1 and on every guard. `system` loses junction F1
  -0.0103 on seed 1 (pooled -0.0056, inside the guard).
- Cost: no run was timed on a quiet host (`cost.quiet` 0); the map encoder and the assigner add 0.12 M parameters.

What it means: the nodes are assigned to the map pieces end to end and trained (D172), and the graph does not suffer, but training gives nothing beyond
re-tuning three numbers of the geometry. What limits the assignment is most likely the map's registration (the errors follow the map's shift), not the token features:
the next step is the registration (more rounds or a finer search, or a learned registration from all nodes of the frame), measured on the perfect-node ceiling
first. Not tested: a wrong map. An adoption is the owner's (D171).
