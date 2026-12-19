# The lane tracer: a top-down Catmull-Rom spline system for the lane graph

Status 2026-12-09: built, tested, **probe trained: criterion met, but too slow** (see "Result of the probe"). Off by default. Rebuilt after the
repository loss of 2026-12-08 from notes, not from a copy of the first build (see "What the rebuild could and could not check").

Open, in this order: the **extra junctions** (the read-out is 5 times faster since 3ac4e9a07 and takes 83.5 ms with the lanes on a quiet GPU, see
"Speed"); the tracer's loss **inside the one training run** (the probe's head sits on a frozen champion); a second seed.

## The owner's design

- 2026-12-01 (translated): bottom-up typed nodes with offsets and entry / exit / split / merge classes, thinned to 480, a logical graph; then per
  lane a Catmull-Rom spline top down, control points about every 3 m, minimising the distance to node offsets, splitting at split points,
  following the logical structure, through entry / exit at junctions, invalid connections deleted by classification. "Can this be trained E2E?"
- 2026-12-04: "you generate a pyramid, like the winner, maybe down to 1m accuracy with point types and offsets to the lane center and
  uncertainty. Then you generate top down a spline line with 2 points in 3m distance. Every point can be a split or merge, entry or exit. You
  pull at each point the features from the pyramid levels to decide. and you pull the points in offset directiion to reduce offset to zero.
  Then you extrapolate the Catmul rom spline to set the next point. You focus on the lanes the vehicle is on. You use a catmul rom spline and
  extend it."
- 2026-12-06: control-point placement independent of grids, no double links, enforce structure; "random distance is not good for catmul Rom
  Splines as one example. Bottom up might require another interpolating Spline?"

## Design against what is built

The tracer is the road head (D199, `net/model/road.py`) trained on the lane pieces instead of the road level.

| the owner's design | built |
|---|---|
| pyramid down to 1 m with types, offsets, uncertainty | pixel layer on the pyramid's 1 and 2 m levels: on a line, offset, 16 directions, entry, fork. No exit or merge type, no uncertainty |
| a spline of points 3 m apart, extended top down | yes: predicted by constant curvature 3 m on, one Catmull-Rom spline per way |
| features pulled at each point, point pulled onto the centre | yes: maps and features read across the prediction; a bounded correction of the new point and the two before |
| every point can split, merge, enter, exit | split: left / straight / right at any step. Merge: by the join rule. Enter: seeds. Exit: "goes on" says no |
| focus on the lanes the vehicle is on | `--ego` share of training paths starts under the car; the read-out seeds there first |
| no double links, structure enforced | a trace running onto another shares its nodes; a trace returning onto itself closes |
| invalid connections deleted by classification | not built |
| bottom-up nodes under it | not built: the tracer reads the maps, not the nodes |

## Code

| what | where |
|---|---|
| lane pieces as the graph to learn; paths from under the car | `net/prep/road_targets.py` (`lane_graph`, `truth_graph`, `car_start`, `sample_paths(ego=)`) |
| car seed, closing of circles, narrower second pass, junction placement | `net/model/road_readout.py` (`LANE_DECODE`; only `part` is tuned) |
| training | `training/train/road_train.py --graph lane --ego 0.15`; config `road.graph`, `road.ego` |
| measures, with the car's part | `evaluation/road_eval.py` (`car_part`) |
| under the problem's own scorer | `evaluation/road_score.py` (written 2026-12-14; it gives the numbers of "Under the problem's own score" below again, to four digits) |
| in the champion's one run (E486) | `training/train/jlive_tracer.py`, `stage2.tracer_weight` (off by default) |
| tests | `net/tests/test_road.py`, `net/tests/test_jlive_tracer.py` |

`road_eval` also had a bug, fixed here: `turn_pairs` counted pairs of places with no way between them. Older `turns_found` values of the road
head are probably too low; they were not measured again.

## Before the training

- **Can 3 m splines draw the lane graph?** Yes. Ideal traces (the true lanes with control points 3 m apart, forks as branches) through this
  branch's join, against the truth, all 873 VAL frames: f1 0.998, path_f 0.993, turns found 1.000 of 7200; car's part: ways found 0.963,
  turns 0.999. The ways missing on the car's part come from the 135 m limit of a trace (`steps` 45): with three times the limit they are
  0.998 (every 8th frame), while no closing of circles or a merge radius of 0.5 m changes nothing. `steps` is one of the values to tune.
  Seeds and the second pass are not part of this check. The maps and the tracker are the limit, not the spline.
- **The champion's bar** (E477.forkall seed 0, all 873 VAL frames, measured with the code of this branch): f1 0.931 (right 0.952, covered
  0.910), path_f 0.859, turns found 0.655 of 7200, lateral 0.23 m, kinks 0.095; car's part: covered 0.926, ways found 0.801, turns 0.545
  of 717.

## The probe

```
python -u -P -m lane_center.training.train.road_train --name lane_tracer_s0/road --base runs/E477.forkall_s0/model.pt --out runs/lane_tracer_s0/model.pt --graph lane --ego 0.15 --levels 1 2 --steps 6000 7000 5500 --bs 16 --seed 0
python -u -P -m lane_center.evaluation.road_eval --model runs/lane_tracer_s0/model.pt
```

Worth taking further only if on the car's part **ways found and turns found both beat the champion** (above 0.801 and 0.545), with points
right no more than 0.03 below the champion's (at least 0.922). If not: run the trained tracker on the target maps, to part map faults from
tracker faults.

**What a probe is not:** the head is trained on a frozen champion. To keep it, the tracer's loss goes into the one training run. Seeds, the
second pass and the joining are hand-written rules in the delivered graph: an end-to-end gap that is reported with every number. These measures
are not the problem's topo F1.

## Result of the probe (2026-12-09, one seed)

**The criterion is met on all three counts.** All 873 VAL frames, `road_eval`'s measures, the champion as above:

| | champion | tracer |
|---|---|---|
| points right / covered | 0.952 / 0.910 | 0.952 / 0.953 |
| f1 | 0.931 | 0.952 |
| path_f | 0.859 | 0.913 |
| turns found (of 7200) | 0.655 | 0.793 |
| lateral, median | 0.23 m | 0.22 m |
| kinks above 8 deg | 0.095 | 0.031 |
| car's part: points covered | 0.926 | 0.959 |
| car's part: **ways found** (bar 0.801) | 0.801 | **0.893** |
| car's part: **turns found** of 717 (bar 0.545) | 0.545 | **0.711** |

**Time: far too slow as written** (since sped up: see "Speed"). The lanes alone took 44 ms a frame, lanes and tracer 556 ms (medians,
`road_eval`'s look, not the quiet cost protocol). On 60 frames (means) the tracer's read-out takes 528 ms: 442 ms tracing, of which 337 ms are the network's own 58 step calls (one
after the other, about 6 ms each) and the rest bookkeeping in Python; 51 ms the second pass's seeds; 33 ms the join. Nothing of it was
optimised.

Run `lane_tracer_s0` (model sha256 87fcc3b8...), code 82442a847 and from step 5000 of the tracker phase 7513dce97 (the same but for the
reading). Six tries of the training died with `OSError ENOMEM` on a lane GT read from D: (WSL kernel log: `page allocation failure: order:4`),
and after the sixth the script gave up; since 7513dce97 such a read is made again (it happened 7 times more, each read on its second try). Each
restart lost under 500 steps, and the data order differs from an unbroken run.

### Under the problem's own score

The same run's saved graphs through the adapter's scorer (score GT joint, lattice 2 m; chains cut at forks and merges), beside the champion's
delivered graphs scored the same way (its topo F1 comes out as the ledger has it, 0.7841). Differences with the paired scene bootstrap:

| | champion | tracer | tracer - champion (95 %) |
|---|---|---|---|
| **topo F1** | 0.7841 | **0.8151** | +0.031 (+0.019 .. +0.042); noise band 0.010 |
| topo P / R | 0.830 / 0.743 | 0.821 / 0.809 | R +0.066, P -0.009 (inside noise) |
| F1@0.5 / @1.0 | 0.704 / 0.879 | 0.729 / 0.900 | +0.025 / +0.021 |
| lanes found | 0.756 | 0.814 | +0.058 |
| parallel duplicates | 0.012 | 0.004 | |
| heading error | 8.3 deg | 9.0 deg | |
| **junction F1** | 0.515 | **0.188** | much worse |

**Why the junctions fail** (every 4th VAL frame): the tracer has 9.0 junctions a frame (GT 5.4, champion 6.3), and where it has one near a true
one it is shifted along the lane: **forks 4.2 m late** (median; 70 % more than 3 m late), **merges 3.8 m early** (59 %), the champion's
shift is 0.2 and 0.0 m. This is the join rule: two traces count as two lanes only once they are 0.9 m apart (`radius`), and lanes part slowly.

### With forks and merges placed where the lanes part (79822f117)

`LANE_DECODE["part"] = 0.1`: a fork moves back, a merge on, to where the two lanes are 0.1 m apart, at most 9 m (`REACH`). Chosen on 200 TRAIN
frames (the problem's graph scorer against the lane pieces; junction F1 0.27 without, 0.55 with; 0.05 to 0.15 m alike). Then all VAL frames
once, same model (`runs/lane_tracer_s0/part`):

| | champion | tracer before | tracer | tracer - champion (95 %) |
|---|---|---|---|---|
| **topo F1** | 0.7841 | 0.8151 | **0.8237** | +0.040 (+0.028 .. +0.052) |
| junction F1 | 0.515 | 0.188 | 0.409 | |
| junction P / R | 0.472 / 0.566 | 0.152 / 0.247 | 0.336 / 0.523 | |
| F1@0.5 / @1.0 | 0.704 / 0.879 | 0.729 / 0.900 | 0.734 / 0.901 | +0.030 / +0.022 |
| lanes found | 0.756 | 0.814 | 0.821 | +0.065 |
| parallel duplicates | 0.012 | 0.004 | 0.008 | |
| heading error | 8.3 deg | 9.0 deg | 9.0 deg | |

The car's part (`road_eval`) is as before: ways found 0.891, turns 0.704. **Junctions are still behind the champion, now in precision:** the
tracer draws too many (9 a frame against 5.4 before this change, which moves them and does not remove any).

### Speed (3ac4e9a07)

**Cause.** A tracker step launched about 100 small kernels (0.22 ms of GPU work) and took 2.6 ms, 57 times a frame in a row; beside that came
Python: the spline built segment by segment, the coverage checks one cell at a time, two joins.

**Change.** The steps run as CUDA graphs on rows that stay on the device (one copy in and one copy out per step, `Stepper`); the maps a step
reads are made once per frame; the spline, the join's covering and the second pass's coverage work on whole arrays; a frame without a second
pass keeps the graph of its first. On a CPU the same code runs the step eagerly.

**Same result.** Against the read-out before (0f313bb74): identical nodes and edges on 60 frames (batch 1) and on 96 (batch 8), largest point
difference 0.75 mm. All 873 VAL frames through `road_eval` and the problem's scorer: every number as before (topo F1 0.8237, junction F1 0.409).

**Time** (read-out of one frame, GPU idle, median of 60 frames; `compare_speed.py`): **306 ms before, 64 ms now.** Mean over 60 frames now:
maps 6 ms, seeds 1, tracing 36 (57 steps at 0.55 ms: one round trip to the host each), second-pass seeds 11, joins 15. `road_eval`'s own
timing of the whole network with the tracer, taken while another training shared the GPU (so too high): lanes 64 ms, both 162 ms; the run
before the change under the same kind of sharing: lanes 91, both 1005.

**On a quiet GPU** (2026-12-09, 10:20, E481 finished, only its CPU judge running; `road_eval` over all 873 VAL frames, batch 1, medians, commit
79412a6fc): **lanes alone 27 ms, lanes with the tracer 83.5 ms** (the tracer adds about 56 ms). The 44 / 556 ms of the probe were not taken on
a quiet GPU, so they are not a like-for-like "before"; the like-for-like gain is the 306 to 64 ms above.

**Not done.** A loop that lives wholly on the device (no round trip a step), or one pass in place of two, would take the tracing down to
the network's own time; the joins could carry their state from the first pass into the second.

### The second seed (`lane_tracer_s1`, 2026-12-09)

Same training as `lane_tracer_s0` (code 7fa46e672, head on the frozen champion `E477.forkall_s1`), nothing but the seed changed; no restart this
time. All 873 VAL frames, the decode as in the first seed (`part` 0.1, no stub), against the champion's own seed 1 (topo F1 0.7807):

| | champion s1 | tracer s1 | tracer - champion (95 %) |
|---|---|---|---|
| **topo F1** | 0.7807 | **0.8205** | +0.040 (+0.026 .. +0.052) |
| topo P / R | 0.825 / 0.741 | 0.829 / 0.812 | R +0.071, P +0.005 (inside noise) |
| F1@0.5 / @1.0 | 0.705 / 0.878 | 0.731 / 0.899 | +0.026 / +0.021 |
| lanes found | 0.757 | 0.814 | +0.057 |
| parallel duplicates | 0.011 | 0.007 | |
| heading error | 8.2 deg | 9.2 deg | |
| junction F1 (P / R) | 0.524 (0.486 / 0.568) | 0.395 (0.325 / 0.502) | worse |

The car's part (`road_eval`): ways found 0.892, turns 0.668 of 717 (bars 0.801 and 0.545). Time on a GPU nobody else used: lanes 25.5 ms,
lanes with the tracer 84.6 ms. **Both seeds agree**: topo F1 +0.040 either way, the junction F1 stays behind the champion's by 0.09 to 0.13.

### Short stubs left out (`LANE_DECODE["stub"] = 12.0`)

**Where the surplus junctions are.** On 200 TRAIN frames (`train_traces.pkl`, the traces of `lane_tracer_s0`) the tracer has 11.6 junctions a
frame against 7.6 true ones; most sit on a true lane but displaced, doubled, or at the root of a short free-ending piece.

**Change.** `join(..., stub=d)`: a piece that leaves an accepted way and ends free (one end tied, one not) and is shorter than `d` m of arc is
left out. (`bridge=d` does the same for a piece that ties two ways; it never helped, 4 m changes nothing and 8 m and more cost recall, so it
stays 0.) On TRAIN, the junction F1 by `stub` 0 / 4 / 8 / 12 / 16 / 20 / 25 m: 0.545 / 0.546 / 0.555 / **0.569** / 0.565 / 0.555 / 0.544; topo F1
0.905 to 0.906 up to 12 and falling after; so 12 m.

**Check on VAL, once per seed** (873 frames, the problem's scorer, `part` 0.1, stub 0 against stub 12):

| | s0 stub 0 | s0 stub 12 | s1 stub 0 | s1 stub 12 |
|---|---|---|---|---|
| topo F1 (champion 0.7841 / 0.7807) | 0.8237 | **0.8243** | 0.8205 | **0.8215** |
| junction F1 (champion 0.515 / 0.524) | 0.409 | **0.421** | 0.395 | **0.408** |
| junction P / R | 0.336 / 0.523 | 0.372 / 0.486 | 0.325 / 0.502 | 0.362 / 0.466 |
| lanes found | 0.821 | 0.815 | 0.814 | 0.809 |
| heading error (deg) | 9.0 | 8.5 | 9.2 | 8.8 |
| parallel duplicates | 0.0084 | 0.0076 | 0.0075 | 0.0069 |

The same on both seeds: junction F1 +0.012 / +0.013 (precision up, recall down), topo F1 level (+0.001), heading and duplicates a little better,
lanes found 0.005 lower. The car's part is unchanged (ways found 0.888 / 0.892, turns 0.707 / 0.667 of 717, s0 / s1). Time unchanged (lanes 27 ms, both 85.6 ms
on seed 0; 26.7 and 81.3 ms on seed 1, medians). **The junction F1 stays 0.09 to 0.12 behind the champion's**, so the guard of 0.01 against the champion is still broken
for the tracer on VAL. (The 0.57 on TRAIN is scored against the lane pieces, the VAL numbers against the score GT: the two do not
say how much of the gap is the head not generalising; this file said so before 2026-12-14.) Merging the junctions that lie within 3 m of one another would add at most 0.03 on TRAIN (measured by counting them
once; the rewiring of the graph is not written) and was left.

### In the one training run (E486, 2026-12-15)

The road head on the lane pieces (levels 1 and 2 m) trains in the champion's one run (`stage2.tracer_weight` 1.0, its loss reaching the pyramid;
pixel loss from step 1, tracker loss from step 6000 over 2000 steps; off by default). Card and numbers: `experiments/E486_tracer_one_run/`.
- **The lanes keep their score:** topo F1 +0.0058 [+0.0014, +0.0096], junction F1 0.519 to 0.541, no guard broken: TIE, read as kept.
- **The tracer's graph** (all 873 VAL frames, the problem's scorer), seeds 0 / 1: topo F1 0.8383 / 0.8321 (the champion 0.7841 / 0.7807, the
  frozen-head probe 0.8243 / 0.8215), junction F1 0.4350 / 0.4250 (the champion 0.5149 / 0.5240, the probe 0.4211 / 0.4076). Against the probe
  +0.014 / +0.011 topo and +0.014 / +0.017 junction F1: under the bar of 0.02, not shown. The junction F1 is still 0.08 / 0.10 behind the
  champion. So most of the junction gap is not the pyramid's missing fork information; it sits in the read-out (surplus junctions) or the head.
- Open: the clean test (the probe head trained again on the frozen tracer-arm networks, about 4.6 h a seed), and the junctions of the read-out.

### Forks and merges on the lane head's nodes (`LANE_MARKS`, 2026-12-18)

**Where much of the junction gap was: in the place of the junctions.** A trace parts from an accepted lane metres after the true fork and
meets it metres before the true merge, and `part` can only look 9 m along the trace for the place where the two are 0.1 m apart. The same
network has a second opinion on the place: the node head marks split and merge nodes (its flags). What speaks for "place" and not "number":
on TRAIN the rule below leaves the junctions a frame about where they were (8.8 without, 7.9 with) while their precision goes from 0.54 to
0.80 and their recall from 0.62 to 0.82. (The pyramid was ruled out by E486 above.)

**Change** (`road_readout.join(..., marks=, mark=)`, `token_marks`, `marked`; `LaneNet.roads` and `road_eval --decode marks`; off by default):
a fork is put on the split node that lies on the trace (within `tol` m, heading the same) up to `reach` m before the place where the trace
leaves the accepted way; a merge on the merge node up to `reach` m after it has met one. Without such a node the junction stays where `part`
puts it. `stub` and `bridge` measure a piece as it is without the marks. The traces say which lanes there are and how they run; the node head
says where two of them part or meet. The token head does not run.

**Chosen on TRAIN** (300 frames; the stored traces of `E486.tracer_s0` through `road_readout.join` as committed; the problem's graph scorer
on `graph_gt_train.pkl`, the stored graph GT of TRAIN; `part` 0.1 and `stub` 12 as before. Two things differ from the committed read-out:
the marks of this table are the delivered tokens of the full forward (the read-out takes them from the node stage alone; on VAL seed 0 the
two score the same to 0.0001), and the stored traces' second pass was seeded from a first pass joined without the marks (the read-out
joins the first pass with them before it looks for uncovered lanes). The outputs of these runs are not stored: the script is
`temp/iii_tj.py`, a scratch file):

| marks | topo F1 | junction F1 | junction P / R | parallel duplicates | junctions a frame |
|---|---|---|---|---|---|
| none | 0.9171 | 0.576 | 0.538 / 0.619 | 0.006 | 8.8 |
| tol 2.5, reach 18 | 0.9237 | 0.783 | 0.765 / 0.801 | 0.012 | 8.0 |
| **tol 2.5, reach 24** | **0.9250** | **0.808** | 0.796 / 0.820 | 0.016 | 7.9 |
| tol 2.5, reach 32 | 0.9254 | 0.816 | 0.807 / 0.825 | 0.020 | 7.9 |
| reach 24, `stub` measured after the move (the first form of the rule) | 0.9239 | 0.804 | 0.781 / 0.829 | 0.022 | 8.2 |
| reach 24, one junction a mark | 0.9223 | 0.762 | 0.712 / 0.820 | 0.013 | 8.8 |
| reach 24, a mark only where the trace ran on one accepted piece from it | 0.9222 | 0.765 | 0.720 / 0.815 | 0.012 | 8.7 |

So `thr` 0.5, `tol` 2.5, `reach` 24 (32 is 0.008 higher on these 300 frames, with more duplicates: too little to tell on 300 frames, left). The rows of reach 18
and 32 and of the two rejected variants ran on the code while it still held those variants as switches, the row of reach 24 again on the
code as committed. Tried before the rule
was in `join`, with a scratch prototype (its marks filtered by the token head's type output, which the committed rule does not use; dropping
that filter changed nothing): reach 8 / 12 give junction F1 0.653 / 0.738, reach 45 gives 0.811 with duplicates 0.046; no real change from
`tol` 1.5 or 3.5, a flag threshold of 0.3, the stronger or the farther node where two lie on the trace, either flag for either end; worse:
a fork drawn at a node that no second trace leaves from (lanes found falls).

**The review** (an independent reviewer on synthetic inputs, 2026-12-18) found two weaknesses of the first form:
1. *A stub made long.* A 3 m stub at the end of a trace was left out by `stub` 12; with a split mark 20 m behind it, it was kept as a 20 m
   piece beside its lane, because the filter measured the piece after the mark had moved its fork. Corrected (the table's row; the
   selftest covers the fork side only, not a merge mark ahead of a free start and not `bridge`, which is 0 in every decode).
2. *A mark always beats `part`, and nothing checks that the accepted way at the mark is the one the trace leaves from.* Where the node head
   misses a second fork behind a marked one, the second lane is tied to the first fork and laid beside the first lane for the metres
   between. Two cures were tried on TRAIN (the last two rows) and both lose 0.04 junction F1: most second forks near a marked one are the
   same fork. **Left as it is, a known weakness.**

**VAL** (873 frames, the problem's scorer on the score GT, `road_eval --decode marks --replay` then `road_score` against the delivered graphs
of the same seed; the paired scene bootstrap, 22 scenes). A diagnostic: the tracer's graph is not the run's prediction, and none of these
numbers is a record. VAL was read with the chosen settings only, but not once: the first form of the rule on both seeds (seed 0 also
through the prototype; seed 1's VAL traces were dumped for it and, by this chat's commands, not scored with it), then the form with the
review's correction, which was chosen on TRAIN (the table shows the corrected form; the first form read topo F1 0.8423 / 0.8357, junction
F1 0.6380 / 0.6458, duplicates 0.0169 / 0.0173).

| | champion s0 | E486's own lanes s0 | tracer s0, before | tracer s0, marks | champion s1 | E486's own lanes s1 | tracer s1, before | tracer s1, marks |
|---|---|---|---|---|---|---|---|---|
| **topo F1** | 0.7841 | 0.7894 | 0.8383 | **0.8426** | 0.7807 | 0.7870 | 0.8321 | **0.8361** |
| **junction F1** | 0.5149 | 0.5407 | 0.4350 | **0.6406** | 0.5240 | 0.5419 | 0.4250 | **0.6459** |
| junction P / R | 0.472 / 0.566 | | 0.402 / 0.473 | 0.614 / 0.669 | 0.486 / 0.568 | | 0.395 / 0.461 | 0.623 / 0.671 |
| lanes found | 0.756 | | 0.819 | 0.820 | 0.757 | | 0.812 | 0.812 |
| F1@0.5 / @1.0 | 0.704 / 0.879 | | 0.744 / 0.909 | 0.746 / 0.910 | 0.705 / 0.878 | | 0.743 / 0.904 | 0.745 / 0.905 |
| heading error (deg) | 8.27 | | 7.58 | 7.50 | 8.25 | | 7.31 | 7.23 |
| parallel duplicates | 0.0120 | | 0.0066 | 0.0128 | 0.0113 | | 0.0047 | 0.0127 |

- **Against the champion's lane graph** (`E477.forkall`): topo F1 **+0.058** (+0.046 .. +0.071) on seed 0 and **+0.055** (+0.037 .. +0.072) on
  seed 1; junction F1 **+0.126** (+0.084 .. +0.163) and **+0.122** (+0.080 .. +0.159).
- **Against base v2** (`E479.a`, the strongest lane graph: 0.8017 / 0.8017 and 0.549 / 0.554): topo F1 +0.041 (+0.032 .. +0.049) and +0.034
  (+0.018 .. +0.048), junction F1 +0.092 (+0.063 .. +0.120) and +0.092 (+0.062 .. +0.122).
- **What is compared:** the tracer's graph of the E486 networks, its junctions placed by the same networks' node head, against the lane
  graph that another network (the champion, base v2) delivers. Against the same networks' own lane graph (the columns "E486's own lanes") it
  is +0.053 / +0.049 topo F1 and +0.100 / +0.104 junction F1 (differences of the stored numbers, no interval).
- **What it costs:** the parallel duplicates rise from 0.007 / 0.005 to 0.013: a fork moved back makes the two lanes run side by side for
  those metres. That is the champion's level (0.012 / 0.011; +0.001, -0.004 .. +0.007 and +0.001, -0.005 .. +0.008) and above base v2's
  (0.008 / 0.009; +0.004, 0.000 .. +0.010 and +0.004, -0.000 .. +0.009). `road_eval`'s own measures hardly move (all turns found 0.797 to 0.795 and 0.805 to 0.802;
  on the car's part ways found 0.883 to 0.882 and 0.891 to 0.887, turns 0.644 to 0.642 and 0.683 to 0.674 of 717).
- **A third network, the first form of the rule only** (`lane_tracer_s0`, the head trained on the frozen champion): topo F1 0.8243 to 0.8274,
  junction F1 0.421 to 0.607 (P 0.552, R 0.675), duplicates 0.008 to 0.024; against the champion +0.043 (+0.031 .. +0.056) and +0.092
  (+0.069 .. +0.117). The rule is not a property of the E486 networks.

The graphs and the comparisons are kept in `runs/E486.tracer_s{0,1}/tracer_marks/` (the first form) and `.../tracer_marks2/` (the corrected one).

**What this is not.** One rule with three numbers, chosen on TRAIN frames of one seed's network; hand-written like the rest of the join (the
end-to-end gap), with the known weakness above. The junction F1 on TRAIN is 0.81 and on VAL 0.64 / 0.65 (before: 0.58, and 0.44 / 0.43): the rule places
junctions, it does not make the maps or the node head generalise (both files are the stored graph GT of their split; I did not check that
they were made the same way, so the gap is an indication). To count as the problem's result the tracer's graph must become a run's
prediction, which the evaluator (`evaluation/adapter.py`, protected) does not read: the owner's decision (HANDOVER).

### Speed, second round (2026-12-18)

**Where the time went** (60 VAL frames, one frame per call, on a host busy with another chat's tests, so these parts are
too high): network 22 ms eager (pyramid 6, road head 2, node stage for the marks 13), tracing 41 ms (57 steps at 0.7 ms: per step 0.16 ms
only to read the version of 100 parameters, 0.13 ms for a copy from pageable memory), joins 18 ms (the second join did the first one's work
again), second-pass seeds 9 - 12 ms. No such breakdown was taken after the changes.

**Changes:**
- `Stepper`: the weights' version is read once a tracker run, not once a step; the host's two copies of a step use page-locked memory.
- `join(..., keep=)`: the second pass's join goes on from the first pass's state (its traces all rank behind); the tree of the accepted
  nodes is kept while no node is added.
- `own_return` and `covered_by` get their neighbour pairs as arrays from the tree (no Python list per point); in `cover_seeds` a cell that an
  earlier seed's way runs through is marked when that way is made.
- The maps are copied to the host once, and the maps a step reads are made once for both passes.
- `lane_replay.Roads`: pyramid, road head, the step's maps, the entry maxima and the node stage replayed as one CUDA graph
  (`road_eval --replay`, which compares its first batch of every shape with the eager path before it keeps anything; `test_replay`).
- `LaneNet.roads`: the tracer's graph without the token head, which it does not read.

**The same graphs, as far as checked** (seed 0's network `E486.tracer_s0`; the reference is the read-out as it stood before these changes, an
intermediate state of the same night with the first form of the marks rule): `LANE_MARKS` on 150 VAL frames one by one after every change,
and all 873 at batch 8 replayed against eager: identical nodes and edges, 0.000 mm. `LANE_DECODE` (no marks): 150 frames, eager and replayed,
again after the review's correction. `DECODE` (the default, no `part`, no `loop`): not checked. The joins were also compared old against new
on 7200 random inputs by the reviewer (no difference). Seed 1's network: only the first batch of each shape, which `road_eval --replay` compares with the eager path before it goes on (passed).

**Time on a quiet machine** (2026-12-18, `road_eval`'s medians over the first 100 VAL frames, one frame per call, the graph delivered; the
decode `LANE_MARKS`, so the node stage is in the tracer's time). Two measurements: seed 0's network at 02:37 with nothing else running, seed
1's at 02:43 at the end of an evaluation that a scoring job on the CPU ran beside (that job's output is 35 s older than the timing's, so
the timed calls most likely ran alone; the files cannot prove it):

| ms a frame, median | `E486.tracer_s0` | `E486.tracer_s1` |
|---|---|---|
| the lanes alone (eager) | 23.7 | 23.6 |
| the tracer's graph alone, eager | 42.3 | 41.7 |
| **the tracer's graph alone, replayed** | **37.6** | **40.3** |
| lanes and tracer in one call (eager; the node stage runs twice, once for the lanes and once for the marks) | 65.1 | 64.5 |

So the tracer's graph alone takes about 42 ms eager and 38 to 40 ms replayed; the replay's gain is small here (4.7 and 1.4 ms) and not the
same twice. Before this round, on a quiet GPU with `LANE_DECODE`: lanes 26.2 ms, both 75.5 ms. On the loaded host (two `road_eval` runs 40
minutes apart; their lanes medians, 31.91 and 31.88 ms, are the only control): the tracer's graph alone 88.0 ms before, 59.6 ms eager and
50.0 ms replayed after; both 118.7 and 88.0 ms. **The tracer's graph still costs more than the lane graph:** 38 to 42 ms against 23.7 ms
for the lanes in the same protocol. (E488's 21.2 ms eager and 11.5 ms replayed for the champion are another protocol, the record's: 873
frames, forward and delivery without the read-out; not like for like with this table.)

**Not done.** A tracker step is about 100 small kernels and 57 of them run one after the other with a round trip each: about 0.3 ms a step
is the floor of this design (17 ms a frame; an estimate, not measured after the changes). Fewer kernels a step (a compiled step) or longer
steps (a retrained tracker) would go below it. `LaneNet.outputs` with a marks decode runs the node stage twice.

## Step 0 after E489: where the time goes, and the error budget (2026-12-19)

The owner's word in chat ("ja, mach", to the question whether to start step 0: a time breakdown and an error budget before any work on speed;
the plan told before: step 1 changes that keep the graphs identical, step 2 retrained variants, the target fixed beforehand: the tracer's
graph no slower than the lane graph in the same protocol, topo and junction F1 at most 0.01 below E489 `tracer`'s). Network `E489.tracer_s0`
(base v2 with the tracer's head), decode `LANE_MARKS`. Diagnostics on VAL; nothing selected or tuned. The scripts were piped (D233); the
outputs are in `runs/E489.tracer_s0/step0/` (`time_breakdown.json`, `budget.json`, `budget_records.pkl`, `budget_graphs.pkl`).

**Time** (200 VAL frames, every 4th, one frame per call; RTX 3060 with nothing else running; mean ms a frame, the medians are in the json):

| part | ms | share |
|---|---|---|
| network, replayed: pyramid, maps, node stage (eager: pyramid 4.5, maps 1.5, node stage 12.0) | 9.9 | 20 % |
| tracker steps, GPU work: 58.7 steps a frame (39.5 first pass, 19.2 second), 0.18 to 0.22 ms a step for 8 to 64 rows | 10.9 | 22 % |
| tracker steps, copies, launch and waiting (the step calls' 19.8 ms less their GPU work) | 8.9 | 18 % |
| host: bookkeeping between steps 3.7, joins 8.2, second-pass seeds 6.7, seeds 0.4, marks and maps to the host 1.4 | 20.4 | 41 % |
| **the tracer's graph, replayed** (`lane_replay.Roads`; median 48.6) | **49.5** | |
| the tracer's graph, eager (`LaneNet.roads`; median 51.8) | 55.6 | |
| the lane graph, eager (`LaneNet.graph`, the same frames and protocol; median 25.5) | 28.8 | |

The parts add to 50.2 against 49.5 timed whole; the copy of `decode` that was clocked gave the graphs of `Roads` on 20 of 20 frames. A step
runs on 5.6 rows on average and its GPU time hardly depends on the rows (the latency of about 100 small kernels): traces that run together
are nearly free, steps one after the other are not. The second pass (its seeds 6.7, its trace 7.9, its join 1.9 ms) is a third of the time.
The 38 to 41 ms of "Speed, second round" were taken on the first 100 VAL frames; these 200 are spread over VAL: not like for like.

**Error budget** (all 873 VAL frames, the problem's scorer; one part at a time replaced by its ideal; far = the car at least 10 m from every
TRAIN position of its city, `road_v2_s0/scripts/val_far.json`, 204 frames):

| variant | topo F1 | junction F1 | junction P / R | lanes found | topo F1 near / far | junction F1 near / far |
|---|---|---|---|---|---|---|
| as is | 0.840 | 0.649 | 0.630 / 0.671 | 0.818 | 0.845 / 0.822 | 0.692 / 0.484 |
| true marks (the score GT's splits and merges for the node head's) | 0.843 | 0.701 | 0.680 / 0.724 | 0.817 | 0.848 / 0.824 | 0.739 / 0.554 |
| true seeds (the score GT's lane starts, the car's lane first; the second pass kept) | 0.846 | 0.639 | 0.595 / 0.689 | 0.843 | 0.851 / 0.824 | 0.684 / 0.463 |
| true seeds and marks | 0.849 | 0.686 | 0.640 / 0.739 | 0.843 | 0.854 / 0.828 | 0.726 / 0.532 |
| ideal maps (the pixel layer's targets, the network's 16 features, the trained tracker) | 0.925 | 0.687 | 0.667 / 0.709 | 0.946 | 0.925 / 0.924 | 0.711 / 0.586 |
| ideal maps, seeds and marks | 0.933 | 0.758 | 0.724 / 0.795 | 0.955 | 0.934 / 0.927 | 0.772 / 0.694 |
| ideal traces, a control point every 3 m (the GT lanes through the join, true marks) | 0.973 | 0.894 | 0.901 / 0.886 | 0.991 | 0.971 / 0.980 | 0.889 / 0.915 |
| ideal traces, every 6 m | 0.970 | 0.869 | 0.883 / 0.855 | 0.992 | 0.969 / 0.977 | 0.864 / 0.891 |
| as is without the second pass (`cover` off) | 0.815 | 0.622 | 0.668 / 0.582 | 0.755 | 0.819 / 0.800 | 0.661 / 0.462 |

The steps, with the paired scene bootstrap (22 scenes, 1000 draws), topo F1 and junction F1:
- the maps: ideal maps against as is +0.084 (+0.054 .. +0.119) and +0.038 (-0.001 .. +0.078);
- seeds and marks on ideal maps: +0.008 (+0.005 .. +0.010) and +0.071 (+0.034 .. +0.109);
- the tracker: ideal traces at 3 m against ideal maps, seeds and marks +0.040 (+0.030 .. +0.052) and +0.136 (+0.110 .. +0.174);
- the join and the spline: what the ideal traces miss, 0.027 and 0.106;
- 6 m against 3 m on ideal traces: -0.003 (-0.005 .. -0.001) and -0.025 (-0.050 .. -0.004);
- the second pass: as is against without it +0.025 (+0.016 .. +0.035) and +0.028 (+0.013 .. +0.045);
- true marks +0.003 and +0.052 (+0.028 .. +0.074); true seeds +0.005 (+0.003 .. +0.007) and -0.011 (-0.020 .. -0.000).

**What it says.**
1. The pixel layer's maps lose the most topo F1 (0.084 of the 0.160 to 1.0) and all of the topo gap far from TRAIN: with ideal maps 0.925
   near and 0.924 far, as is 0.845 and 0.822. The place-binding sits in the maps, not in the tracker.
2. The junctions are lost in the tracker and the join: with every input ideal the trained tracker loses 0.136 junction F1 against ideal
   traces, and the join with true marks stops at 0.894 on ideal traces. Far from TRAIN the junctions also lose through the maps and the marks
   (0.484 as is, 0.694 with all inputs ideal).
3. Control points every 6 m cost little on ideal traces: a tracker retrained at 6 m steps would halve the steps for at most 0.003 topo and
   0.025 junction F1 of the limit.
4. The second pass is worth 0.025 topo F1 and costs a third of the time. True seeds add only +0.005 with it: its lanes are the ones the
   first pass's seeds miss. Started in the first pass they would run beside the others, nearly free on the GPU, without steps of their own.
5. True seeds lower the junction precision (0.630 to 0.595): more lanes traced from their start, more junctions placed by the rules.

**What it is not.** The tracker learned on the network's maps, not on ideal ones: fed ideal maps it sees inputs it was not trained on, so
its share may be overstated. The ideal traces are this script's walk through the score GT (straight on first, a branch begun two control
points before its fork, a trace that meets a drawn lane goes two control points onto it), the marks the score GT's own split and merge
points; the ideal maps are the tracer's training targets (`road_targets.targets` of the stored lane GT), not the score GT. One network, one
seed, VAL read once per variant.

**For the speed work this gives** (no step is taken; the owner decides): the host's Python (20 ms, the joins and the second pass's seeds
first), the second pass moved into the first (a third of the time; seeds from the maps' uncovered lane cells before tracing), several steps
a GPU call (the 8.9 ms of round trips), the pixel layer's fork map with a merge map for the node stage (12 ms eager), a tracker at 6 m. **For
the score:** the maps, and most of all far from TRAIN.

## What the rebuild could and could not check

- The lane graph and the whole-graph measures agree with the first build: on all 873 VAL frames the champion's numbers are the same in every
  printed digit.
- The car's part does **not**: 717 turns where the first build counted 840 (86 against 102 on every 8th frame). The first definition is lost.
  The first build's car numbers (covered 0.933, ways found 0.816, turns 0.562) are superseded by the ones above, and the criterion is read
  against those.
- The training and the evaluation have run once on real data on the CPU (2 steps per phase, batches of 2, 5 VAL frames), without an error.
  That says nothing about quality.
- The ideal traces were made again with a new script (the first build's is lost): about the same on all lanes, lower on the car's part
  (see above).
