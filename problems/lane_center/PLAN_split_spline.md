# Detail design: lane curves that split where the lanes split

Status: 2026-12-01, after D186 - D188 and one critic pass (revise; taken in). Nothing is coded or trained. Every work package of section 7 becomes an
experiment card of its own.

**The bar (D188): a graph that is smooth and approximately right passes. No strict accuracy limit.**

## 0. The owner's design, step by step

| the owner's step | in this design | today |
|---|---|---|
| cell features -> nodes bottom up: offset to the lane centre, position, class (entry, exit, split, merge) | 3.1 | exists; the labels change (2) |
| thin to 480 nodes | 3.2 | 512; changed last |
| check the GT: entry / exit created too early? | 2.1 | checked |
| logical graph bottom up, pair links, linear, false pieces classified away, driving direction | 3.3 | exists; it often misses one branch of a fork |
| a spline per lane, support points about every 3 m, close to the node offsets, splitting at split points, through entry and exit at junctions, invalid connections classified away | 3.4 smoothing, 3.5 curve refiner | partly: a cubic per link with two predicted handle lengths |
| the spline moves the control points | 3.5 | new |
| trainable end to end? | 5 | yes, with named hard steps |

Fixed by decisions: the GT gives lines, a node is pulled perpendicular onto the lane centre (D175, D177); node positions are trained through the
curves only (D182); a split or merge lies where two branches are 0.5 m apart, in training and evaluation (D188). D71 / R11 stay for entry and exit.

## 1. What the evidence says to do first

- **Connections, not curve shape, are the gap.** Of forks whose two branches are in the same link class (short or long), both were delivered in
  12.6 / 13.1 % (E437, TRAIN sample, a former champion). Its "all successors" loss in stage 2 reached 27 % (topo F1 TIE); stage 1 was not tried.
  Entry - exit pairs of which both ends were found were joined in 76 / 48 / 32 / 14 % by the number of exits (design review of E435, scratch).
- On the champion's own links, handle lengths fitted to the GT and matched ends moved onto the GT raise the share of splits found by parting
  (3 m) only from 0.357 to 0.368 (critic, scratch, one seed, every third frame). E310 (tag `v1`) found the same for junction maneuvers: perfect pair
  decisions would add four times as many as perfect handle lengths.
- **Smoothness has a tested lever:** a position layer (E424, `jtoken.refine_positions`, off) cut the heading error by 1.3 degrees and added 0.01 F1@0.5
  at about 6 ms, on an older champion; a scratch fit over links up to 6 m: 8.9 -> 8.0 degrees (55 TRAIN frames, rule-made links). Terms over longer
  links made it worse (topo F1 0.849 -> 0.800). On the champion of D182 the lever is largely gone (checked 2026-12-01, 3.4).
- **Tried before, with little result:** reading the line map along every pair's cubic into the wiring (E432: TIE, +4.5 ms); learned handle lengths
  per pair in the older chain (E303: TIE). Training behind fixed output layers made the wiring worse (E425: CUT).

Order therefore: new labels, both branches, smoothness, then curve shape, then the global spline.

## 2. Ground truth

### 2.1 What the GT does today (VAL, per frame)

- Entry (`stop`) and exit lie at the joint of a lane and an intersection connector, a median 1 m before the intersection polygon. Where a stop line
  exists, 64 % of the entry points lie within 2 m of it, and the paint fades 4 - 8 m inside (E283, tag `v1`). **Entry and exit are not too early in
  the sense of what can be seen.** Inside a junction there is no paint.
- Split and merge sit at the same joint, where the branches still lie on each other: 0.5 m apart only 5.3 m later, 1 m apart 6.8 m later (medians,
  splits at an entry); merges alike upstream. **Splits and merges are created too early.**
- The token type is `split > merge > stop > exit`: a forking entry is typed `fork`; `entry` (64 % of the entry points) exists only where exactly
  one path goes on.

### 2.2 The change: `net/prep/lane_parting.py` (new)

`parted(g, d=0.5) -> g'`, applied to a lane GT graph before anything reads it:

1. For each split event walk its branches over their successors up to 30 m; `s*` = the first arc length at which one branch point lies more than
   `d` from another branch (sampled every 0.25 m).
2. `P` = the mean of the branch points at `s*`; the trunk = the point-wise mean of the branches on `[0, s*]` (at most 0.25 m beside each).
3. The incoming piece is extended by the trunk (its segments stay `connector`, so it gets no ordinary node); every branch now starts at `P`; the
   event moves to `P`; directions are recomputed.
4. A merge is the mirror image (upstream, the trunk before the outgoing piece). A `cross` is treated as a merge side and a split side.
5. Three or more branches: one event at the first parting (12 % of the VAL forks at entries, 23 % on TRAIN).
6. Left unchanged and counted: branches that do not part within 30 m, leave the window before `s*`, or split again before it.
7. Entry and exit events do not move; they now lie inside a piece, which the format allows.

On the score GT 4519 of 4798 junction points move, a median 4.75 m along the branches; the definition is stable (0.4 or 0.6 m instead of 0.5 moves
a point by 0.25 m in the median). Entry and split become two nodes, so the seven-way type softmax can give `entry` at every approach and `fork` at
the parting point without a new head.

Hooked in at `net/prep/lane_tok_data.frame_table` (tables, token cache), `net/prep/lane_live_data` (the centre lines of the curve loss) and
`net/prep/lane_gt_data.QData` (stage 0 targets and event maps); a config switch `gt_splits: joint | parting`, default `joint`; the table cache folder
carries the variant. None of these files is in the evaluator hash.

### 2.3 The score GT (protected, granted by D188)

`graph_gt_val.pkl` holds polylines, and it cannot be rebuilt from this repository (Q-2026-11-28b). A tool applies the same transform to its point
graph and writes `graph_gt_val_parting.pkl`; `evaluation/adapter.py` and `evaluation/qgraph_eval.py` load it (D188 grants exactly this; `research
grant` when the work package runs). Metrics, tolerances and guards stay. The evaluator hash changes; stored runs are evaluated again (CPU), the
champion re-scored is the first control.

## 3. Network

```mermaid
flowchart TD
  X["frozen BEV features, 39 x 200 x 200"] --> P["pyramid (frozen): 144 ch @2 m, 48 ch @1 m, 32 ch @0.5 m"]
  P --> N["node head, 50 x 50 cells:<br/>existence, offset (±1 m), direction, flags, token 64"]
  N --> K["the strongest cells = tokens (512, later 480)"]
  K --> H["token head, 3 self-attention layers:<br/>7 node types; successor softmax short / long + none; 2 handle lengths per pair"]
  H --> R["later (P5): curve refiner on the T strongest long successors:<br/>features along the curve -> shape, validity"]
  P -.-> R
  R -.-> H
  H --> O["read-out: thresholds, map snap"]
  O --> S["smoothing layer over short links (P3)"]
  S --> G["lane graph: curves, fork / merge nodes at the parting points"]
```

### 3.1 Nodes bottom up (exists)

Per 2 m cell: existence, an offset inside the cell, direction, eight flags, a 64-d token. Positions are trained across the lane through the curves
(D182). **The delivered nodes carry the node head's flags** (`lane_readout`); the token head's seven types decide which nodes are kept (`p_none`).
With the new labels both learn the new places in stage 2 (node loss, type loss) and, from P7, in stage 0.

**The risk:** at `P` the branches are 0.5 m apart, one cell of the finest map, with nothing painted: the class there is read from context. Today a
valid token lies within 1 m of 69 - 70 % of the parting points and within 1.5 m of 84 - 85 % (champion, VAL, 512 tokens).

### 3.2 Thinning to 480

The close-token step leaves 347 - 358 tokens valid in a median frame, 423 - 430 at the 90th percentile. Cutting 512 to 480 saves about 12 % of the
pair computations and costs today 0.2 points of GT-node coverage and 1.7 - 2.7 points of parting-point coverage. So: 480 after the split class is
trained, measured again.

### 3.3 The logical graph (exists)

Per token a softmax over its successors and `none`, short (chord up to 8 m) and long links; a successor must lie ahead of both headings, turn at
most 130 degrees (driving direction); `p_none` classifies a false node away with all its links. Drawn straight this is the owner's first graph.
Its weakness is the second branch of a fork (section 1): the work is in the loss, not in the structure (P1, P2).

### 3.4 Smoothness (P3): checked, not built

The idea: a fixed, differentiable layer after the read-out that moves positions (and headings) of linked nodes by one small solve penalising
changes of curvature along links up to 6 m, none over longer ones, used at the output only (E425).

Checked on 2026-12-01 on stored predictions (scratch, no record): champion dumps of E445, parted score GT, every second VAL scene (half A, seed
0; the other half B, seed 1). Heading error in degrees; cost of the numpy code per frame.

| variant on the delivered graph | A | B | cost |
|---|---|---|---|
| none | 6.84 | 11.14 | |
| two arc steps (the geometry of E424) on delivered links up to 6 m | 6.56 | 10.83 | 0.4 ms |
| global linear solve over the same links, strength 4 | 6.42 | 10.67 | 4.4 - 5.3 ms |
| headings re-estimated from the links | 6.99 - 7.39 | | |
| oracle: node positions on the GT lanes | 5.92 | | |
| oracle: positions and headings | 4.36 | 7.89 | |

No variant reaches the gate (0.5 degrees at no more than 3 ms; best 0.43 / 0.47 at 4.4 - 5.3 ms), the arc and solve variants move F1 at 0.5 m by
at most 0.001, and perfect node positions would give 0.9. The geometry that gave 1.3 degrees on the champion of 2026-11-28 (E424: offset gain 1.2
and one arc step; here on the delivered links, with hard instead of soft weights) gives 0.07 (hypothesis: the curve loss of D182 took that gain).

Where the measure comes from (A, seed 0):

- 3.1 % of the delivered length differs by more than 45 degrees from the nearest GT segment and carries 50 % of the error; without it the error is
  3.53 degrees. For 43 % of that length a GT segment at most 0.75 m farther runs within 15 degrees (crossings: the measure takes the crossing
  lane), for 51 % none within 45 degrees.
- Long links carry 63 % of the error. Of 5455 delivered long links 71 % connect ends the GT connects and stay within 1 m of the lanes, 11 %
  connect right and leave the lanes (24 % of the long links' error), 13 % join ends the GT does not connect (27 %), 6 % have an end on no lane
  running its way (11 %); the rest of the long links' error (38 %) sits on the first group.

So smoothness is a matter of the junction links, their connection (P2, link validity) and their shape (P5), not of the node positions.

### 3.5 The spline from above: the curve refiner (P5, P6)

**Where.** The `T = 4` most probable long successors of each source (about 1400 pairs per frame; all allowed long pairs are 25 000 - 28 000, too
many to read features along each). `T` is a new named compute budget and a hard choice inside the chain: the owner's word first (R1, R5).

**V1.** 12 points on today's cubic (node headings, handle lengths `a, b` in 0.05 - 1.25 of the chord); at each, bilinear samples of the 1 m and
0.5 m pyramid maps (80 channels), the arc fraction and both node features; three 1-D convolutions along the curve (information along the spline);
outputs: corrections of the handle lengths, **of the heading at both ends**, and a validity `v` added to the pair's link logit before the softmax.
Zero output layers: it starts as the champion. About 0.1 M parameters (estimate).

Why heading corrections: at the parting point the branches already point apart (19 degrees median, 29 at the 90th percentile, 291 GT forks); cubics
from `P` with one shared start heading leave 11 % of the branches more than 0.5 m off at their worst point, with their own heading 1 %. The read-out
draws with node headings today, so using the corrections changes `net/model/lane_readout.py` (evaluator hash; the controls are evaluated again).

**What is new against E432:** feature maps instead of the line map, shape and heading as outputs, rounds along the curve, only `T` pairs.
**Training path:** the head reads no maps today, and stage 1 trains on cached tokens without them: the refiner trains in stage 2 only, from a random
start; `jlive_train` refuses new head parts other than the map modules and must accept these. Deltas to R1, R3, R6 go on the card.

**V2, support points about every 3 m.** `m = clip(round(L/3) - 1, 0, 12)` inner points per link, moved across the V1 curve by offsets the same
convolutions predict (±2 m), with a penalty on their second differences; a Catmull-Rom spline through node, support points, node, its end tangents
the headings. Delivering them needs the read-out to draw them.

**V3, the owner's fit.** The support points also approach the nodes near the curve by one weighted linear solve per link:

    min_c  Σ_k |c_k - o_k|²  +  λ_n Σ_q w_q |C(t_q; c) - p_q|²  +  λ_s Σ_k |c_{k-1} - 2 c_k + c_{k+1}|²

`o_k` the V2 points, `q` the tokens within 1.5 m of the curve with an agreeing heading, `w_q = 1 - p_none(q)`, `t_q` the closest parameter (no
gradient); linear in `c`, a batched solve with a positive definite matrix. A fit pulled onto the centre the network itself sees changed nothing in a
probe (rule-made links), so V3 is built only if an oracle on the then champion's nodes shows headroom.

**Splits.** Sibling links start at one fork node at the parting point; the delivered split is that node. The point where the sibling curves are
0.5 m apart is computed beside it as a diagnostic.

## 4. Labels and losses

Labels from `g'` through the existing chain: node table, token assignment (nearest GT node within 1.5 m, agreeing heading), successor pairs, fitted
handle lengths. Stage 1 needs a token cache built with the new tables.

| loss | exists | from |
|---|---|---|
| successor likelihood with `none` (the refiner's `v` inside it) | yes | P1 |
| type cross-entropy, two reads (`fork`, `merge` now at the parting points) | yes | P1 |
| handle lengths, L1 to the lengths fitted to the GT path (weight 0.5) | yes | P1 |
| node head: existence, flags, direction, no position term | yes | P1 |
| curves onto a lane centre, across it and in its direction | yes (D182) | P1 |
| every GT successor of a fork asked for (`fork all`; E437) | stage 2 only; new in the cached path of stage 1 | P2 |
| **each long link against its own GT branch**: mean distance curve -> path and path -> curve, replacing "any lane" for matched pairs | new; the batch holds no branch lines today | P4 |

On the last: near a fork both curves lie close to both branches, so "close to any lane" hardly tells which way a curve goes (hypothesis; the lengths
are already trained to fitted values, so the gain may be small). The direction path -> curve also pulls the start of the curve to the start of the
path, that is the fork node along the lane to `P`: a target along the lane through the path's end (section 9).

## 5. Can it be trained end to end?

Yes. An output loss reaches: curve samples -> support points (the solve of V3 is differentiable) -> the convolutions and the sampled features
(bilinear sampling is differentiable in features and positions) -> node positions and headings -> token head -> node head, and the pyramid with
`train_pyr`. The validity gets its gradient from the likelihood.

| hard step inside | named today | gradient |
|---|---|---|
| the top-K token choice | yes | none through the choice |
| close-token step: a token invalid at 0.05 | yes (D167) | none through the cut |
| pair gate, the 8 m short / long split | yes | none |
| `T` successors per source (P5) | **new** | none through the choice |
| closest parameter, nearest GT point, number of support points | stop-gradient | by design |
| read-out thresholds | output | not trained (R7) |
| map snap, smoothing layer | fixed layers | differentiable, not trained behind |

The structure (what follows what, where a lane splits) stays soft up to the output. A scratch prototype of 2026-11-30 showed that one hard subset
choice inside makes the gradient wrong; every new selection is therefore soft or detached on purpose, and each card has a finite-difference test.

## 6. What counts: smooth and approximately right (D188)

| what | metric (new score GT) | bar (proposed) |
|---|---|---|
| approximately right | topo F1, junction F1 (3 m), F1@1.0, lanes found | not more than 0.01 below the comparison system |
| smooth | heading error (the scorer's zig-zag measure) | not more than 0.5 degrees above |
| lean | duplicates, vertices per 100 m, ms per frame, parameters | the guards; at most +3 ms, +0.3 M |
| what one sees | the champion review's pictures (D171) | the reviewer |

The comparison system is the champion re-scored, from P1 on the best system trained with the new GT (the old champion places junctions at the joint
and loses on them by definition).

`evaluation/split_eval.py` (new, a diagnostic without a bar; the judge reads topo F1 and the guards only): splits and merges, apart, within 3 m
(1 m beside), both as delivered junction nodes and as the parting of delivered curves; the share of GT forks with both branches delivered. Compared
with the paired scene bootstrap. Seeds differ: only 18 - 20 % of one seed's parting points have one of the other seed's within 1 m.

Champion today (E441.curves, VAL, seeds 0 / 1, all splits and merges, within 3 m): junction nodes recall 0.208 / 0.236, precision 0.078 / 0.078;
parting of its curves recall 0.347 / 0.353, precision 0.289 / 0.268. For scale (entry forks only, GT ends, one cubic per branch with lengths fitted
to the GT path): 97 % within 3 m, 90 % with ends 0.3 m and 5 degrees off.

## 7. Work packages

One change per card, code default off with tests, two seeds, the judge. Stage 1 takes about 40 minutes per seed, stage 2 20 - 30, a run from stage 0
4 - 5 hours. Days are guesses.

| WP | content | GPU | go on if | days |
|---|---|---|---|---|
| P0 | `lane_parting.py` + tests; score GT tool and the granted change; `split_eval.py`; the champion re-scored; re-measured: both branches delivered, joined pairs by number of exits, parting; coverage of GT long successors by the `T` strongest | no | the transform runs on all TRAIN / VAL frames with counted exceptions | 2 - 3 |
| P1 | new labels: token cache, stage 1, stage 2 | yes | section 6; `entry`, `fork`, `merge` right more often | 2 |
| P2 | every GT successor of a fork, in stage 1 and 2 | yes | both branches delivered clearly above P1; section 6 | 2 |
| P3 | smoothing layer over short links: first on stored predictions (CPU), then cheap. **Checked 2026-12-01: gate missed, not built (3.4)** | first no | heading error at least 0.5 degrees lower at <= +3 ms | 2 |
| P4 | the own-branch curve loss | yes | splits (3 m) and junctions better | 1 - 2 |
| P5 | refiner V1 | yes | the ladder after P2 shows shape matters; splits better; section 6 | 3 |
| P6 | support points (V2), fit (V3) | yes | oracle headroom >= 0.01 topo F1 | 3 |
| P7 | everything from stage 0 with `g'`; 480 tokens; junctions held out of TRAIN; champion review; TEST only by decision | yes | the owner | 3 |

## 8. Risks

- **Nothing to see at the parting point.** If after P2 the fork nodes find fewer splits (3 m) than the parting of the same system's curves, the
  split is delivered from the curves, not from a node.
- **Frozen event maps:** until P7 the pyramid's maps mark splits at the joint, and the node head reads them.
- **Memorised places** (E283: a pair classifier learned them): testable only from P7 (until then the pyramid, the node head and stage 1 have seen
  every TRAIN junction).
- **Redundant links:** the champion delivers 2.6 - 3.0 times as many junction points as the GT. E442's two output steps removed the jump links and
  gained 0.036 topo F1, but moved split precision little (critic's reading); their adoption is open.
- **E444** (a card of another chat: another node set under the same head) is not run at the same time; its outcome changes 3.1 and 3.2.

## 9. Open for the owner (none blocks P0)

1. P4 pulls fork and merge nodes along the lane to the parting point (a position target, Q-2026-11-29a for these two classes).
2. `T` successors per source as a new named step (R1), before P5.

## Appendix: how the numbers were measured

Scratch, not in git, `temp/gt_audit_2026-12-01/`: `gt_entry_exit.py` (2.1), `split_acc.py` (6; its junction F1 at 3 m reproduces the record's 0.316 /
0.309; run on the score GT itself the parting measure gives recall 0.95, precision 0.97, and a wrong frame 0.02 - 0.03 at 3 m: the critic),
`split_derived.py` and `split_heading.py` (cubics), `design_checks.py` (3.1, 3.2, 3.5). Critic's scripts: `temp/critic_split_2026-12-01/`.
E283: `git show v1:bev_fusion_lane_center/experiments/E283_junction-error-analysis/experiment.md`.
