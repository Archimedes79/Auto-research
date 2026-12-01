# E444 chain step A: nodes by seeds, local fit and continuous existence in place of the node head's places, the close-token step and the map snap

The card is the json block below: `research check <problem> E444` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E444",
 "title": "chain step A: nodes by seeds, local fit and continuous existence in place of the node head's places, the close-token step and the map snap",
 "question": "on VAL: does a node set made by the chain's levels 1 - 4 on the champion's frozen pixel maps, with the champion's link head retrained on it, cover more lane length inside intersections with its link curves and raise F1 at 0.5 m without losing topo F1 against the champion's recipe retrained in the same runs?",
 "hypothesis": "today's candidates are one per 2 m cell and leave lane inside intersections without a node although the pixel map is above 0.5 on most lane points there; particles that move across the lane and lose existence only to a stronger double may pick that evidence better. The evidence so far points against a gain (see 'What speaks against it'); the node-set gate G1 is the cheap test that comes first",
 "prediction": -0.01,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["tokens", "stage1", "stage2", "predict", "evaluate"],
 "arms": {
  "base": {"set": {"tokens": {"enabled": 1}}, "note": "the champion's recipe (D182) trained again in this experiment: its B', its own token cache, stage 1, stage 2, with the close-token step and the map snap"},
  "chain": {"set": {"chain": {"enabled": 1}, "tokens": {"enabled": 1}, "stage2": {"output_snap": null, "deliver_nms": null}}, "note": "the same steps and losses; trained in stage 2: the head and B''s node head as in base, and the chain's few scalars with their own learning rate; the tokens' places, directions and existence come from the chain (the node head's own places are not delivered); no close-token step, no map snap. The keys under chain are provisional: the coding step adds them to the base config, default off"}
 },
 "rule": {},
 "kill": [{"metric": "head", "after_step": 500, "above": 1.2}],
 "note": "card asked for by the owner on 2026-12-01: step A of the design 'One chain from pixels to a lane graph' (30 Nov, nothing trained). Not started: the start needs the code, the gates G0 - G2 and the owner's word. The judge's verdict reads topo F1 and the guards. Step A's own question is read beside it from a script (no run record): that reading is no verdict and adopts nothing. Revised after a card critic (REVISE)"
}
```

## Why
The design solves a small problem at every level (fit, transport, linear solve) with gradients through the solutions. Step A is its levels
0 - 4 under today's link head. It replaces the places and existence of B''s node head (module 2 of `DESIGN.md`), the close-token step (3b) and
the map snap (6).

**Probe numbers** (2026-11-30, `temp/zigzag_2026-11-30/`: scratch, not in git, one seed, CPU, no run record; scripts edited after some outputs).
219 TRAIN frames, the maps and tokens of the former champion `E435.champ`, tokens after the close-token step and snapped (unsnapped:
54 / 88 % covered); rules, nothing trained:

| nodes | per frame | lane covered at 1 m, inside / outside intersections | topo F1 with perfect links |
|---|---|---|---|
| candidates of the champion then | 338 | 59 / 89 % | 0.839 |
| maxima across the lane | 213 | 62 / 80 % | 0.876 |
| random seeds 2 m, moved | 167 | 49 / 60 % | 0.863 |

("Perfect links" drops every node off a lane and links the rest along it: strays cost nothing and more nodes help.)
The champion of today on VAL (873 frames, the card critic's diagnostic on the stored `E442.champ` predictions, no run record), lane covered
within 1 m **inside** intersections, seeds 0 / 1: candidates (snapped, as the dump holds them) 53.2 / 55.3 %, delivered nodes 20.5 / 21.4 %,
delivered link curves with their node points 68.3 / 69.2 % (`cover.py` restates this with curve samples only before the start). The pixel
map is above 0.5 on 93.6 % of the inside lane points (VAL, every 8th frame), but its one heading per pixel is more than 30 degrees off on
18 % of them.

## What speaks against it
- The best direct pick from the map covered only 3 points more than the candidates; seeds moved the chain's way covered 10 points less.
- The prototype's level 4 loses nodes: 2 m seeds, the fit covers 82 % of the lanes, 50 % survive; topo F1 with perfect links 0.785 (five VAL
  frames, which were looked at while repairing it).
- The two modules the chain removes are gains measured on VAL: the map snap E428 KEEP (topo F1 +0.010, F1@0.5 0.647 -> 0.685), the
  close-token step E430 KEEP (topo F1 +0.017, junction F1 0.249 -> 0.323, vertices per 100 m 21.6 -> 17.5). Moving the tokens **before** the
  head lowered junction F1 by 0.09 in a TRAIN probe (E428's card, no retraining); the chain moves nodes before the head. Without the snap
  F1@0.5 fell from 0.786 to 0.738 (`temp/zigzag_2026-11-30/probe.log`, E435.champ, 219 TRAIN frames). Fitting positions to today's map
  gained nothing (F1@0.5 0.81 -> 0.80, 55 TRAIN frames).
- Related ties: E429 (thinned tokens in training), E432 (the head reads the pixel maps).
What is new against all of these: the candidates themselves change (not only their places), and the head is trained on them.

## The change (arm `chain`)
| level | what | trained |
|---|---|---|
| 0 evidence | the champion's frozen pixel maps (`centre1`: lane probability, one heading, line offset), 1 m; two headings per pixel are a later step | no |
| 1 particles | one fixed blue-noise seed list for all frames, about 2 m apart (the token builder hands the network no frame id), several heading hypotheses each; a seed's weight fades with the lane evidence near it | scalars set in G1, trained in stage 2 |
| 2 - 3 fit | each particle pools a stencil in its own frame and moves across the lane only, about 3 rounds | scalars set in G1, trained in stage 2 |
| 4 existence | soft existence, suppression of the weaker double on the same stretch, a continuous top-N (N <= 512, a named budget) | scalars set in G1, trained in stage 2 |
| tokens | `tok`, flags, `s`, `uout`, `uin` are bilinear reads of B''s node-stage maps at the chain's places; `e` is the logit of the chain's existence. Those maps are trained in stage 0, but flags, `s`, `uout`, `uin` only at the cells that hold a GT node, so a read blends unsupervised cells | no new network |
| links | the champion's token head, read-out thresholds and link curves | stages 1 and 2 retrained |

Both arms start from the champion's B' (`stage1.ident` e292_a, `stage2.b_run` null), train stage 1 on the run's own token cache with the
champion's stage-1 settings and stage 2 with the champion's losses on the head and B''s node head. `chain` trains in addition its scalars
(about ten numbers, their own learning rate, so that stage 2's curve and token losses can move them); the cache of stage 1 is made at the
G1 values. **No new loss** (the line losses without node targets are step D).
Level 4 may take any form that has no jump (a member's weight is zero where a chosen subset changes), passes G0 and G1 and adds no hard step
beyond the seed list and N.

## Gates before the start (diagnostics: they decide whether to start, never the verdict)
Order: **G1 first**, with a CPU prototype of the chain in this folder; the trainer code is built only if G1 passes.
- **G1 node set, TRAIN only.** Two fixed lists of TRAIN frames from disjoint scenes (about 220 each, written beside this card): the chain's
  scalars and N are set on list 1 and judged on list 2. Reference: the champion's valid tokens **as it delivers them (snapped onto the map)**
  on list 2, same script; the chain's places are judged as it delivers them. Passes only if all hold: lane covered at 1 m inside
  intersections **at least 5 points higher**; outside not more than 2 points lower; nodes per frame not more than the reference's; share of
  nodes more than 1 m off every lane not higher; share of doubles (another node within 1 m with the same direction) not higher; topo F1 with
  perfect links not lower. A node counts when its existence is above 0.05 (B''s own threshold). The maxima-across-lane rule is printed beside
  it as the plain alternative. List 2 is read once per frozen setting; a rework of a level after a read draws a fresh list (or the reads are
  counted in the conclusion). G1 also reports the curve loss of the chain's nodes on list 2. **If G1 fails, nothing is trained**; the numbers
  go into the conclusion.
- **G0 code:** the gradient of the chain against finite differences (float64, CPU), relative error <= 1e-4 for its scalars and the maps; with
  `chain.enabled` 0 forward and training as before (bit for bit on the toy data of the training test); the token cache, stage 2 and the predict
  step give the same nodes for the same weights, and other nodes than with the chain off (no silent fall-back); `qchain.py` gives the G1
  prototype's nodes on list 2, else G1 is repeated with it; `research tests lane_center --all`; `ar-critic` on the code.
- **G2 cost:** the whole path at batch 1, quiet, with the chain against the champion's (the parts removed counted). More than 5 ms slower:
  the owner decides on the start.

## Prediction and what would refute it
`chain` against `base`, VAL, each seed:
- topo F1 -0.03 .. 0.00 (expected -0.01); junction F1 -0.05 .. 0.00; F1@0.5 -0.02 .. +0.02;
- lane covered inside intersections by the link curves -2 .. +5 points; duplicates not more than +0.01, vertices per 100 m not more than +2;
  lanes found -0.02 .. +0.01.
Overall a fail or "not shown" is more likely than a pass.
Refuted (the mechanism): G1 passed, and on both seeds the curves cover less than 1 point more inside intersections.
Validity: `base` within 0.010 topo F1 of `E442.champ` on each seed (0.702 / 0.707); else the reading stops until that is explained.

## How it is read
1. `research judge`, the standard rule (topo F1, band 0.010, the problem's guards): the only verdict.
2. **Step A's question**, written now, read from `chain` against `base` per seed with `cover.py` (beside this card, committed before the
   start, the same for both arms, from the stored predictions; lane and intersection flags from the lane ground truth store, its signature
   `GtGenerator.lane_signature()` written into the output): primary the lane length inside intersections within 1 m of the samples of a
   delivered **link curve** of its direction (curve samples only, no extra node points); beside it the candidates' coverage, the share of
   curve length more than 1 m off every lane, the node counts, and a scene bootstrap interval.
   - **passes:** judge KEEP or TIE and no guard broken; on both seeds curve coverage inside >= base + 3 points (the champion's seeds differ by
     0.9), F1@0.5 >= base + 0.010, off-lane curve share not higher by more than 0.01;
   - **fails:** judge CUT or a guard broken;
   - **not shown:** every other case.
   This reading comes from a script, not from a run's evaluation: it is no verdict, feeds no adoption and changes nothing by itself. If it is to
   count, `cover` becomes a step of `problem.json` (protected: the owner's grant) before the start.
3. Cost (R3): ms per frame and peak memory, quiet. A TIE that is slower is not adopted.
No setting is tuned on VAL. TEST is not touched. Adoption and step B are the owner's.

## Design delta
At an adoption only. Module 2: B''s node head no longer places or selects; the chain does ("2' chain nodes"), B''s node-stage maps stay as the
source of the token features (named gap: a read head from the pyramid later). Modules 3b and 6 go. R1: the chain's steps are soft and its
scalars are reached by the stage-2 losses; the pyramid stays frozen as in the champion; **named gap:** places and existence can now move only
through about ten shared numbers, where the champion trains a node head, and the node head's own place and existence outputs, still trained by
its loss, are delivered nowhere. Named hard items: the fixed seed list (any pre-selection of seeds is soft or named) and the budget N. R5: the
top-512 of B''s existence becomes the budget N; the head still reads 512 slots. R7: the four read-out thresholds are held as they are,
although tuned for the champion's tokens. R6: tokens and stages 1 and 2 on the chain's nodes. R4 holds. R14: no new loss; D182's way (places
move through the link curves) acts here through the chain's scalars only. Not covered: two headings per pixel, ports and transport (B), the
position solve (C), losses without node matching (D).

## Plan
- **Code** (a worktree of its own): `net/model/qchain.py` (levels 1 - 4, batched); the switch in `net/model/lane_net.py` (`tokens`) and
  `training/train/lane_train.py` (the token step passes the chain's network); the chain's settings and scalars into the trainer of stage 2
  (its arguments and `RECIPE`, the optimiser, clip and export) and into `model.pt`, so that `LaneNet.from_checkpoint` builds the chain again
  for the predict step; `chain` in the base config (default off); in stage 2 the coverage and active-cell kills of `jlive_train` read the
  chain's existence; the cost measure of the predict step counts the chain; tests and the drawing box. **The evaluator's files stay
  untouched** (`lane_tokcache.py`, `lane_ptok_data.py`, `lane_dump.py`, `lane_readout.py`, `qtargets.py` are hashed). Until `chain` is in the
  base config `research check` refuses this card: intended. Key names are fixed by the coding step and the card is brought in line before the
  start; a kill bound on the curve loss is added then from the level G1 reports (the places set it, so a bound taken from the champion could
  end the very thing measured).
- **Budget (estimates):** G1 prototype and gate half a day, no GPU; trainer code one day; per run about 10 min tokens, 20 min stage 1,
  40 min stage 2 (4 runs). The chain handles about 1,600 particles per frame (708 at 3 m seeds in the prototype), compared pairwise in level 4:
  its memory and time are measured in G2.
- **Relation to E443** (the spec base, not started, D185): independent.

## Conclusion
After `research judge`.
