# E449 simple path: points picked softly from the pixel map and a small linker head, against the champion

**Status 2026-12-01: not ready, not committed.** The card critic returned REVISE: the comparison left out `E442.skipgap` (champion plus two
parameter-free layers: topo F1 0.738 / 0.744, junction F1 0.379 / 0.375), which the probe does not beat beyond the band; the "every fork branch"
loss is not new; the probe's hand rules give the same topo F1 as its linker; gate G1 fails by construction. Parked while the step-by-step
analysis of 2026-12-01 runs; do not start.

The card is the json block below: `research check <problem> E449` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E449",
 "title": "simple path: points picked softly from the pixel map and a small linker head, against the champion",
 "question": "on VAL: does a lane system without B''s node head, close-token step, token head and map snap (points picked softly from the champion's frozen pixel maps, a small linker head over nearby pairs, trained on all TRAIN frames) keep topo F1 above the champion without losing junction F1 or the connections through intersections?",
 "hypothesis": "the probe of 2026-12-01 (hard maxima, a linker with one yes / no per pair, 897 TRAIN frames) reached topo F1 0.747 against 0.702 / 0.707 and junction F1 0.22 against 0.31. A per-source softmax with a none slot that takes every fork branch as a target, and all TRAIN frames, raise the junction recall; the points limit how far, since they found fewer ends of connections than the champion",
 "prediction": 0.03,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["tokens", "stage1", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E442.champ", "note": "the champion of D182, predicted and scored on 2026-11-30"},
  "simple": {"set": {"linker": {"enabled": 1}, "tokens": {"enabled": 1}}, "note": "points picked from the pyramid's centre maps (the token step caches them and the pair features on TRAIN and VAL), stage 1 trains the linker head on that cache, the predict step runs both; no stage 2. The keys under linker are provisional: the coding step adds them to the base config, default off"}
 },
 "rule": {},
 "kill": [],
 "note": "card asked for by the owner on 2026-12-01 after the night check of the simple path. Not started: the start needs the code, the gates G0 - G2 and the owner's word. The judge's verdict reads topo F1 and the guards. The base question (junction F1 and connections too) is read beside it by the rule below, written before any run; a script reading is no verdict and adopts nothing. A kill bound on the training loss is added from the first 500 steps before the start"
}
```

## Why
The owner asked (2026-12-01) whether something much simpler and only slightly worse could be a good base. The night check (scratch
`temp/linker_check_2026-12-01/`: not in git, CPU, no run record; page of that night) took the probe of 2026-11-30 to all 873 VAL frames:
points = maxima of the champion's 1 m centre map across the lane, thinned by a hard rule every 1.5 m (about 213 per frame); links = a graph
network of 154 k parameters over candidate pairs up to 10 m, one sigmoid per pair, trained on 897 TRAIN frames. Against `E442.champ`, seeds
0 / 1, with the system's scorer:

| | champion | probe |
|---|---|---|
| topo F1 | 0.702 / 0.707 | 0.747 / 0.747 (20 of 22 scenes higher) |
| junction F1 | 0.316 / 0.309 | 0.219 / 0.216 |
| entry-exit pairs joined / right among the joined (script `exits2.py`) | 0.55 - 0.57 / 0.48 - 0.50 | 0.42 - 0.43 / 0.60 - 0.61 |
| ... F1 of the two | 0.524 / 0.521 | 0.502 / 0.497 |
| F1@1.0, duplicates, vertices per 100 m | 0.852 - 0.859, 6.2 - 6.8 %, 17.1 - 17.8 | 0.872, 0.1 %, 13.6 - 13.8 |

Parameters: 2.25 M against 2.32 M (the pyramid is 2.10 M of both). The simplification is structural: node head, top-512, close-token step,
token head and map snap go.

## What speaks against it
- The probe's points had a node at both ends of 70 % of the GT connections through intersections on VAL (champion 84 - 86 %; TRAIN scenes
  held out of the probe 87 %), so its joined share is capped there.
- Its junction F1 is 0.09 below the champion; the champion's guard allows 0.01.
- Taking every fork branch as a target was a TIE for the token head (E437). E429 (thinning in training) cost junction F1.
- The numbers above are VAL numbers looked at several times; the 654 frames the linker was never scored on before show the same gain, but they
  are the same scenes.

## The change (arm `simple`)
| part | what | trained |
|---|---|---|
| maps | the champion's frozen pyramid (`centre1`: lane probability, heading, line point), 1 m | no |
| points | every lane pixel scores its probability times how much it is a maximum across the lane (soft, against the map 1 m left and right); a soft along-lane suppression (as `qthin.soft_nms`); the N strongest (N <= 512, a named budget) with their weight fading to zero at the cut; the place is the map's line point, the direction the map's heading | no parameter; its few settings set in G1 |
| pair features | as the probe: for every pair up to 10 m ahead, the geometry and reads of the pyramid's 1 m features and maps at the ends and three points of the curve between them | cached once (no gradient into the pyramid, as the champion) |
| linker head | message passing over the pairs (3 rounds); **output in the token head's contract** (`jtoken.probs` / `decode`): per source and length class a softmax over successors with a none slot, a node-type softmax (none / lane point), curve handles | yes, stage 1 only |
| labels | each point on a GT lane (within 1.5 m, same direction) takes its place on it; its targets are the next points along the lane, **one target per branch** at a fork (as `fork_loss` all); a point off every lane is of type none | from GT lines only; the places come from the map (R14) |
| read-out | the champion's four thresholds (D115), unchanged; no snap, no close-token step | no |

No part of `evaluation/` that is hashed changes (the predict step writes the token head's dump format through `lane_net`), so `champ` can be
reused.

## Gates before the start (diagnostics: they decide whether to start, never the verdict)
- **G1 points, TRAIN only:** on the probe's held-out TRAIN scenes (about 155 frames; list written beside this card), the soft points against the
  champion's valid tokens as delivered, same script: connections' ends with a point **not fewer**, lane covered at 1 m inside intersections not
  lower, points per frame at most 384. Settings of the picking are chosen on other TRAIN scenes. If G1 fails, the picking is repaired first;
  nothing is trained on points that find fewer ends.
- **G0 code:** with `linker.enabled` 0 everything as before (bit for bit on the toy test); gradients finite; the cache, training and predict
  give the same points; `research tests lane_center --all`; `ar-critic` on the code.
- **G2 cost and speed:** whole path at batch 1, quiet, not slower than the champion's (else the owner decides); the speed check of D189 before
  the long training.
- **Ground truth:** if the split-spline change (D188, branch `lane/split-spline`) is in `main` before the start, the card is brought in line
  first: labels and score on the parted ground truth and the control re-measured with that evaluator (E445's champion).

## Prediction and what would refute it
`simple` against `champ`, VAL, each seed:
- topo F1 +0.01 .. +0.05 (expected +0.03); F1@1.0 not lower; duplicates and vertices lower; lanes found -0.01 .. +0.01;
- junction F1 -0.08 .. -0.01, so a broken guard and a TIE are the likely verdict; entry-exit F1 -0.05 .. +0.02.
Refuted: topo F1 not above the champion's by more than 0.010 on both seeds (the probe's gain then came from its hard picking, its decode or
the looks at VAL).

## How it is read
1. `research judge`, the standard rule (topo F1, band 0.010, the problem's guards): the only verdict.
2. **The base question**, written now, from `simple` against `champ` per seed; `exits.py` beside this card (committed before the start, the
   same for both, from the stored predictions):
   - **good base:** topo F1 not below the champion by more than 0.010, junction F1 not below by more than 0.010, and entry-exit F1 not below by
     more than 0.010, on both seeds;
   - **base for the lanes only:** topo F1 above by more than 0.010 on both seeds, junctions or connections below;
   - **no base:** every other case.
   This reading feeds no adoption; adoption needs the judge and the owner.
3. Cost (R3): ms per frame and peak memory, quiet, against the champion.
No threshold is tuned on VAL. TEST is not touched.

## Design delta
At an adoption only. Modules 2 (node head), 3, 3b, 4 and 6 are replaced by "2' soft points" and "4' linker head"; module 5 stays. R1: the
picking is soft with a named budget N; the pyramid stays frozen as in the champion. R4: one point set, wiring by message passing instead of
attention. R6: stage 0 unchanged for the pyramid, stage 1 on cached points, no stage 2. R7: the four thresholds unchanged. R14: no target
places for points. D192 (centre lines first) is the reason topo F1 is the score.

## Plan
- **Code** (a worktree): `net/model/qpick.py` (soft picking), `net/model/linker.py` (head in the token head's output contract),
  `net/prep/lane_linkcache.py` (points, pair features, labels; not the hashed token cache), `training/train/linker_train.py`, the switches in
  `training/train/lane_train.py` and `net/model/lane_net.py`, `linker` in the base config (default off), tests, the drawing box. Until `linker` is
  in the base config `research check` refuses this card: intended. Setting names are fixed by the coding step and the card brought in line.
- **Budget (estimates):** coding 1 - 2 days; point and pair cache about 30 min on the GPU (8,414 TRAIN frames, some GB on D:); stage 1 well under
  an hour a seed; predict and evaluate as usual.
- **Relation:** the chain card E444 is parked while this card is open (the agent's recommendation; the owner decides). E443 is independent.
  E446 / E448 (split-spline) may change the labels (ground-truth line above).

## Conclusion
After `research judge`.
