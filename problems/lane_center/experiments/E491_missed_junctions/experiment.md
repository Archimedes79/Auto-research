# E491 why junctions are missed: the crossings, what the cameras see, the painted lines

The card is the json block below: `research check <problem> E491` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E491",
 "title": "why junctions are missed: the crossings, what the cameras see, the painted lines",
 "question": "the one question this experiment answers",
 "hypothesis": "what you expect and why (the mechanism)",
 "prediction": 0.0,
 "control": "c",
 "arms": {
  "c": {"set": {}, "note": "the control: today's champion settings"},
  "a": {"set": {}, "note": "the change, as settings of the base config (a new option enters the code default-off first)"}
 },
 "seeds": [0, 1],
 "rule": {},
 "kill": []
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

**State (2026-12-19): no card yet.** The json block above is the template of `research new`. What is here is the diagnostic the owner asked
for ("look why junctions are missing and whether corresponding lane markings would be visible") and a read-out probe toward their other
question ("create bottom up and potentially use position uncertainty and split and merges to generate the graph"). No number below is a result:
VAL was read, nothing was started by `research start`.

## Diagnostic: why junctions are missed (2026-12-19)

`probe/missed_junctions.py` (its docstring defines every reading), on the stored VAL dumps of the champion (`E477.forkall_s0`, `_s1`) and base
v2 (`E479.a_s0`, `_s1`), 873 frames each. The junctions, the matching and the arm-cover test are the scorer's and E490's diagnostic's; the
script stops when a frame's junction counts differ from the scorer's. 5.362 true junctions a frame (4681 in VAL); missed 2.33 / 2.32 / 2.25
/ 2.18 a frame (recall 0.566 / 0.568 / 0.581 / 0.594).

**Where the junctions are.** Nearly every scored junction is a joint of a lane and the connectors of a crossing: 4668 of 4681 have a connector
arm; within 3 m of 2434 lies an `exit` event (connectors merge into the lane that leaves a crossing), of 2212 a `split` event (a lane splits into
the connectors that enter it), of 35 a `merge` on the open road; 52 lie inside a crossing polygon, the median distance from the polygon is 2.7 m
(hits) / 2.8 m (missed). Inside the crossings the score graph's connectors cross without a shared point, so there are no junctions to score
there. **The splits are the problem:** recall of the splits 0.46 / 0.48 / 0.48 / 0.50, of the merges 0.66 / 0.65 / 0.67 / 0.68; 58 % of the
missed are splits (39 % of the hits).

**What the cameras see and the paint (hit / missed, pooled over the four runs).**

| reading | hit | missed |
|---|---|---|
| lane GT points within 3 m of the junction: seen (DEMANDED) / hidden by a box / outside every view | 0.669 / 0.295 / 0.036 | 0.687 / 0.285 / 0.028 |
| arm points (10 m each way): seen / hidden | 0.686 / 0.276 | 0.698 / 0.271 |
| arm points with a painted divider within 2.5 m: lane arms / connector arms | 0.802 / 0.362 | 0.785 / 0.380 |
| arm points painted AND seen | 0.317 | 0.327 |
| a painted divider within 3 m of the junction | 0.855 | 0.813 |
| arm points with the road boundary within 3 m | 0.541 | 0.652 |
| distance from the car (mean, m) | 28.2 | 31.2 |

Recall by what is seen does not fall: arms seen under 0.5: 0.57 / 0.57 / 0.60 / 0.62; 0.9 and more: 0.55 / 0.55 / 0.55 / 0.55. Junctions all
of whose arms are painted are found LESS often (0.51 / 0.50 / 0.51 / 0.55) than those with some painted arms (0.59 / 0.61 / 0.62 / 0.63).
Beyond 30 m recall is 0.53 / 0.54 / 0.54 / 0.54, at 15 - 30 m 0.61 / 0.62 / 0.65 / 0.66. **So: the markings are there and seen as often at the
missed junctions as at the found ones; neither visibility nor paint tells a miss from a hit.** The way through a crossing (the connector arm)
has paint on about a third of its first 10 m at both, near the joint only: what decides a split there is not a painted line. The missed lie
nearer the road's boundary (right turns along the kerb) and a little further away.

**The labels have them.** The node table the networks learn from (`qtargets.node_table`, map intersections, `marker_dist` 0) has a node within
3 m of 99.9 % of the missed junctions, with two or more links on the junction's side for 85 % (hits 95 %), a long link among them for 83 %
(hits 97 %): the connectors through a crossing are long links in training (no nodes inside, `sparse_gt.py` "suppression").

**The network marks them but delivers one link.**

| at the kept node nearest the junction (within 3 m) | hit | missed |
|---|---|---|
| a kept node within 3 m | 1.000 | 0.938 |
| the node head's split / merge flag >= 0.5 (kept nodes within 3 m) | 0.942 | 0.587 |
| links delivered on the junction's side: 0 / 1 / 2+ | 0.029 / 0.262 / 0.709 | 0.063 / 0.928 / 0.009 |
| best undelivered candidate there: none >= 0.05 / 0.05 - 0.1 / 0.1 - 0.2 / 0.2+ | 0.703 / 0.122 / 0.166 / 0.009 | 0.612 / 0.125 / 0.246 / 0.016 |
| that candidate's far node on an arm the delivered graph misses | 0.335 | 0.578 |

By cause (n: missed junctions pooled over the four runs; share of splits; flag >= 0.5; of those with a kept node within 3 m, a candidate >= 0.05
on the side; an open arm that is a connector):

| cause | n | splits | flag | candidate | open arm a connector |
|---|---|---|---|---|---|
| arms_covered (all arms drawn, no junction within 3 m: the arms are separate chains) | 2407 | 0.67 | 0.64 | 0.35 | - |
| displaced (a delivered junction 3 - 10 m away) | 2170 | 0.52 | 0.48 | 0.35 | 0.49 |
| one_arm_missing | 1703 | 0.58 | 0.70 | 0.45 | 0.91 |
| more_arms_missing | 1566 | 0.53 | 0.52 | 0.42 | 1.00 |
| shared | 68 | | 0.79 | | 0.59 |

Where a displaced miss's delivered junction lies (along the flow, + = downstream; four runs): splits median -0.23 / +0.27 / -0.36 / -0.64 m,
downstream 0.49 / 0.53 / 0.47 / 0.47 of them, 3.5 - 3.7 m away along and 3.1 - 3.2 m across (median); merges median -0.5 / -1.7 / -0.9 / -3.0 m,
downstream 0.39 - 0.47, 3.7 - 3.9 m along and 1.1 - 2.7 m across. So the network does not put a split later, where the lanes are visibly
two (GtGenerator AGENTS.md 3h: the map splits a lane at the joint, often metres before that): the displaced splits lie as often before as after
the true one and as far to the side, which reads as a split formed on the wrong lane or between two lanes, not a later one.

What it says: the misses are not a seeing problem and not a label gap; at the right node the head says "split" (or "merge") more often than
not, but its second link stays below the read-out's threshold (0.3 short, 0.2 long) or is not proposed at all (61 % have no candidate of 0.05 or
more on that side). The missing arms are the long links through a crossing. Read-out of a second link where the flag says so: next section.

## Probe: the flag-led second link, a bottom-up read-out (2026-12-19)

`probe/second_link.py` (the rule in its docstring): at a kept node the node head marks split (at it or one link away, flag >= 0.5) that
delivers one outgoing link, the most probable undelivered candidate of p >= `lo` whose far node lies more than `div` m from the node's
delivered way on (30 m) and that makes no unmarked merge is delivered too; the mirror at a marked merge. No ground truth, no change of the
network; the stored dumps of the champion and base v2. `div` is a fixed number of metres: neither network has a position scale per node
(`tok_sigma` off), so the scale-led form div = k sqrt(b_i^2 + b_j^2) needs a network trained with the sigma head.

**TRAIN (873 frames, 212 scenes, the dumps of the same networks), grid flag 0.5 x lo {0.05, 0.1, 0.15} x div {0, 1, 2, 3} m.** Junction F1
rises with lower `lo` (0.05 is the dump's floor, so the floor binds) and with any `div` > 0 (precision); mean of the four networks: lo 0.05
with div 2 m +0.0455, div 1 m +0.0451, div 3 m +0.0445, div 0 +0.0412; lo 0.1: +0.039 to +0.041; lo 0.15: +0.022 to +0.023. **Chosen: lo 0.05,
div 2 m.** At it (a - the network's own delivery, interval of the scene bootstrap):

| TRAIN | topo F1 | junction F1 | junction P | junction R | lanes found | dup_frac | vert / 100 m | heading (deg) |
|---|---|---|---|---|---|---|---|---|
| champion s0 | +0.0130 [+0.0112, +0.0151] | +0.0575 [+0.0502, +0.0653] | +0.0088 | +0.1256 | +0.0227 | +0.0055 | +0.53 | +0.53 |
| champion s1 | +0.0125 [+0.0108, +0.0147] | +0.0532 [+0.0466, +0.0595] | +0.0032 | +0.1192 | +0.0209 | +0.0060 | +0.57 | +0.50 |
| base v2 s0 | +0.0097 [+0.0079, +0.0117] | +0.0373 [+0.0321, +0.0432] | +0.0008 | +0.0871 | +0.0168 | +0.0044 | +0.39 | +0.35 |
| base v2 s1 | +0.0100 [+0.0086, +0.0118] | +0.0341 [+0.0296, +0.0384] | -0.0016 | +0.0838 | +0.0170 | +0.0047 | +0.38 | +0.39 |

**VAL, read once with the chosen setting** (873 frames, 22 scenes; the base numbers equal each run's record, checked by the script; added
links 1.20 / 1.19 / 0.90 / 0.93 a frame):

| VAL | topo F1 | junction F1 | junction P | junction R | F1@1.0 | lanes found | dup_frac | vert / 100 m | heading (deg) |
|---|---|---|---|---|---|---|---|---|---|
| champion s0 | +0.0070 [+0.0040, +0.0093] | +0.0577 [+0.0356, +0.0745] | +0.0129 | +0.1325 | +0.0069 | +0.0202 | +0.0098 | +0.56 | +0.73 |
| champion s1 | +0.0085 [+0.0050, +0.0120] | +0.0599 [+0.0428, +0.0740] | +0.0126 | +0.1359 | +0.0060 | +0.0213 | **+0.0110** | +0.58 | +0.79 |
| base v2 s0 | +0.0079 [+0.0049, +0.0104] | +0.0522 [+0.0362, +0.0660] | +0.0100 | +0.1128 | +0.0055 | +0.0175 | +0.0071 | +0.51 | +0.52 |
| base v2 s1 | +0.0069 [+0.0032, +0.0098] | +0.0421 [+0.0249, +0.0567] | +0.0005 | +0.1053 | +0.0048 | +0.0170 | +0.0062 | +0.55 | +0.49 |

What it says: the flag-led second link recovers a quarter to a third of the junctions the networks miss (recall +0.11 to +0.14 against 0.41 to
0.43 missing) at no loss of junction precision, and raises topo F1 and lanes found with it; it pays in duplicates (dup_frac +0.006 to +0.011: on the
champion's seed 1 above the problem's guard of 0.01), vertices (+0.5 to +0.6 a 100 m, guard 1.0) and heading (+0.5 to +0.8 degrees). It is the
mirror of E490's cut: the cut takes links away at nodes the head does NOT mark (junction precision +0.08 to +0.10, recall -0.01), the second
link adds them where it DOES mark (recall up, precision kept). A read-out on VAL frames already read: no result.

**On top of E490's cut** (the dumps of the layered networks: TRAIN from E490's trial networks `_scratch/E490/nets/{cut,v2cut}_f0.5_s*`,
whose weights are E490's runs' own; VAL from the runs `E490.cut_s*`, `E490.v2cut_s*`, `E490.geocut_s*`; base = each run's record, checked).
TRAIN chooses the same setting (lo 0.05, div 2 m: mean +0.0457 over the cut alone; div 1 m +0.0451, 3 m +0.0447, 0 +0.0407). VAL, read once:

| VAL, a - the cut alone | topo F1 | junction F1 | junction P | junction R | lanes found | dup_frac | vert / 100 m | heading | topo F1 / junction F1 with both |
|---|---|---|---|---|---|---|---|---|---|
| champion + cut s0 | +0.0070 | +0.0589 [+0.0356, +0.0759] | -0.0039 | +0.1331 | +0.0203 | +0.0099 | +0.62 | +0.73 | 0.7916 / 0.6238 |
| champion + cut s1 | +0.0086 | +0.0621 [+0.0438, +0.0782] | -0.0005 | +0.1374 | +0.0214 | +0.0110 | +0.62 | +0.79 | 0.7895 / 0.6258 |
| base v2 + cut s0 | +0.0079 | +0.0530 [+0.0370, +0.0675] | -0.0058 | +0.1128 | +0.0175 | +0.0072 | +0.55 | +0.52 | 0.8100 / 0.6505 |
| base v2 + cut s1 | +0.0069 | +0.0423 [+0.0240, +0.0592] | -0.0173 | +0.1066 | +0.0170 | +0.0062 | +0.59 | +0.50 | 0.8089 / 0.6463 |
| E481.geo + cut s0 | +0.0058 | +0.0382 [+0.0198, +0.0547] | -0.0114 | +0.1162 | +0.0191 | +0.0107 | +0.61 | +0.66 | 0.8040 / 0.6148 |
| E481.geo + cut s1 | +0.0052 | +0.0523 [+0.0285, +0.0751] | +0.0033 | +0.1231 | +0.0168 | +0.0110 | +0.59 | +0.62 | 0.8010 / 0.6243 |

Against the unlayered networks both together give junction F1 +0.109 / +0.102 (champion: 0.515 / 0.524 -> 0.624 / 0.626) and +0.101 / +0.093
(base v2: 0.549 / 0.554 -> 0.651 / 0.646), topo F1 +0.008 / +0.009 and +0.008 / +0.007, vertices -0.03 to -0.17 a 100 m (the cut's -0.65 to -0.79
and the link's +0.55 to +0.62), dup_frac +0.009 / +0.011 and +0.007 / +0.006: **the duplicates are the binding guard** (0.01) and the heading error rises by
0.5 to 0.8 degrees. Where the added links duplicate a drawn lane and why their curves turn worse is the next thing to look at before a card.

## Where the added links duplicate: the overlap test (TRAIN, 2026-12-19)

Written on the owner's word "Write the card" (the answer to "Write E491's card for the second link as a layer, like E490?"), before the
card, on TRAIN only: the dumps of E490's trial networks `_scratch/E490/nets/{cut,v2cut}_f0.5_s{0,1}` (the champion and base v2 with E490's
cut; their weights are E490's runs' own), all 873 frames, against each network's own delivery.

**What the added links are.** In 200 TRAIN frames of the champion with the cut (seed 0), 209 of the 223 added links are long links (94 %): the
missing arm is a way through a crossing. A candidate PASSES OVER when the share of its own curve (the read-out's Hermite curve with the
candidate's handle scales, every 0.5 m), beyond 4 m from both its ends, that lies within 1 m of the delivered graph exceeds `ov`. At `ov` 0.7
71 of the 223 pass over; for 69 of them the delivered link nearest their far part is a long link, for 65 it runs the same way, and it is a
link at the candidate's source (27) or into its target (31), or one node further (16 / 10). The straight polyline of the source's way on (the
divergence test's) and of the target's chain on the candidate's side catch none of them (80 frames: dup_frac unchanged to the fourth digit):
the duplicate is a second long link drawn beside a curved long link at one of its own ends, which the chords do not follow.

**The forms** (`probe/second_link.py --grid overlap`; lo 0.05, div 2 m as chosen before; change against the network's own delivery; the four
networks cut s0 / cut s1 / v2cut s0 / v2cut s1 and their mean):

| test | links added a frame | junction F1 | topo F1 | dup_frac | mean jF1 / topo / dup |
|---|---|---|---|---|---|
| none | 1.18 / 1.18 / 0.86 / 0.87 | +0.0586 / +0.0533 / +0.0375 / +0.0334 | +0.0132 / +0.0126 / +0.0097 / +0.0100 | +0.0055 / +0.0057 / +0.0044 / +0.0047 | +0.0457 / +0.0114 / +0.0051 |
| whole graph, 0.7 | 0.84 / 0.84 / 0.58 / 0.61 | +0.0531 / +0.0511 / +0.0359 / +0.0325 | +0.0121 / +0.0114 / +0.0096 / +0.0091 | +0.0028 / +0.0020 / +0.0017 / +0.0019 | +0.0432 / +0.0106 / +0.0021 |
| whole graph, 0.5 | 0.58 / 0.59 / 0.41 / 0.43 | +0.0389 / +0.0381 / +0.0271 / +0.0233 | +0.0087 / +0.0084 / +0.0072 / +0.0065 | +0.0012 / +0.0007 / +0.0009 / +0.0010 | +0.0319 / +0.0077 / +0.0010 |
| links at both ends, 0.7 | 1.01 / 1.01 / 0.72 / 0.74 | +0.0599 / +0.0550 / +0.0395 / +0.0345 | +0.0136 / +0.0128 / +0.0104 / +0.0101 | +0.0044 / +0.0049 / +0.0034 / +0.0039 | +0.0472 / +0.0117 / +0.0042 |
| **links at both ends and one node further, 0.7** | 0.99 / 0.99 / 0.70 / 0.72 | +0.0600 / +0.0549 / +0.0402 / +0.0354 | +0.0136 / +0.0128 / +0.0104 / +0.0102 | +0.0041 / +0.0043 / +0.0028 / +0.0033 | **+0.0476 / +0.0118 / +0.0036** |
| links at both ends and one node further, 0.5 | 0.89 / 0.88 / 0.63 / 0.65 | +0.0539 / +0.0515 / +0.0378 / +0.0328 | +0.0127 / +0.0122 / +0.0099 / +0.0092 | +0.0035 / +0.0033 / +0.0022 / +0.0029 | +0.0440 / +0.0110 / +0.0030 |

(the whole graph at 0.3: +0.0154 / +0.0029 / +0.0002 in the mean.) The whole-graph test removes the most duplicates, but costs junction F1 on
every network: it also passes over true arms that run near other lanes in a crossing. The test against the links at the candidate's own ends
gains junction F1 and topo F1 on every network while it removes a fifth to a third of the added duplicates, and it is what a layer in the
head can compute (a candidate's curve against a few curves at its two ends, not against every delivered curve). **Chosen (TRAIN, before
any VAL read of an overlap form): the links at both ends and one node further, `ov` 0.7**, the form with the highest mean junction F1 and
topo F1 of the grid. The duplicates stay the risk of the card: on VAL the form without the test added 1.3 to 1.9 times the duplicates it
added on TRAIN (the tables above), and the test was chosen on TRAIN.

## Not excluding the crossings: what it would cost (2026-12-19)

The owner: "Any way to not exclude the intersection areas?" What is excluded today is the label, not the score: the scorer's junctions are
the joints at a crossing's edge (above), and the node table puts no node on a connector inside a crossing, so every way through one is a long
link. The missing arms of the missed junctions are exactly these long links (91 % / 100 % of the arm-missing causes), and for 55 to 58 % of
the arm-missing misses no candidate of 0.05 or more lies on that side.

What a node table without the suppression would hold (every third VAL frame, 291 frames; `in_intersection` cleared before `node_table`,
nothing else changed): nodes a frame 181 today (max 346) -> 265 (max 637), above the 512 tokens in 22 of 291 frames (7.6 %); links 178 -> 263,
long links 8.8 -> 2.1 a frame. Of the 2 m cells a connector passes inside a crossing (106 a frame), 28 % are passed by two or more connectors:
the table keeps one node a cell, so those connectors would lose nodes where they cross or fan out, unless a cell keeps one node per heading
(variant B of the peer plan in `PLAN_sigma_chain.md` section 7: nodes with an ambiguity label and slots by heading sector).

What was tried near it: the outline intersections (D221; E475, E476, E483, E484) change where the areas are, not whether connectors inside get
nodes; on base v2 they cost junction F1 (E483: 0.37 against 0.55), and E484 showed the stop / exit nodes inside the outline areas were the cause
(false forks inside 0.95 -> 0.29 a frame without them). `marker_dist` > 0 (nodes inside where a painted divider is near) was never trained.

Three ways, cheapest first: (1) the read-out above, which leaves the label alone and adds the long link the head already half proposes; (2) a
training with connector nodes inside: the plain form is a data-side option like D221's `gt_intersections` (the graph's `in_intersection`
cleared before the node table, in the data loaders), but it needs K > 512 or a cap, and the slots by heading would change the GT tool's node
table (`sparse_gt.py`, part of the evaluator): the owner's decision; (3) `marker_dist` 4 m as a smaller step of (2) (only near paint, few nodes; but the missed arms run where
there is no paint).

## Design delta
The rules of DESIGN.md this experiment attacks or changes, with the changed text (the coder gets DESIGN.md plus this).

## Plan
What the coder changes (files, switches, tests), what is checked before the start, the budget.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
