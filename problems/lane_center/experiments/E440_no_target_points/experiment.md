# E440 every learned position term trained across the GT line (D175)

The card is the json block below: `research check <problem> E440` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E440",
 "title": "every learned position term trained across the GT line (D175)",
 "question": "on VAL: does the champion's chain, trained from random weights with every learned position term measured across the GT line (B''s grid head, pixel centre map and node head in stage 0, the node head in stage 2; event nodes keep their point), deliver more nodes close to the lane centre than the same chain trained with the target points, without breaking a guard against the champion?",
 "hypothesis": "D175 sets the design; the run shows what it changes. The champion's pixel centre map (which the output snap reads) and node head learn an offset to one GT point with an L1 in grid axes; where that point lies along the line is a sampling choice (the 0.5 m GT spacing, the point nearest to the cell centre: within +-0.25 m along). Averaged over that along-line noise, the L1 pulls an across-line error d on a line at 45 deg with sqrt(2) |d| / 0.25 while |d| < 0.25 m (sqrt(2) beyond), the lateral loss with 1 everywhere; on a line along a grid axis both pull with 1. Both have their minimum on the line, so no bias goes away: the lateral loss pulls harder only near the line (|d| < 0.18 m) and only on lines at an angle. From random weights, with the pixel map trained so too: somewhat more delivered nodes on lines 20 - 70 deg to the grid axes lie within 0.15 m of the line, on lines along an axis the share does not change, the large errors (median 0.41 m after the snap on lines at an angle) are not this mechanism's; the graph scores stay inside the band",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage0", "tokens", "stage1", "stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E436.champ", "note": "the champion (E435's networks), predicted and scored on 2026-11-29"},
  "retrain": {"set": {"stage0": {"enabled": 1}, "tokens": {"enabled": 1}},
              "note": "the champion's recipe from random weights: stage 0 (E271 grid head, E273 phases 2 - 7, E292 phases 3 4 5 6 9), the run's own token cache, stage 1, stage 2; the target points as today. The control of the change and the first run of stage 0 in the research system"},
  "nopoint": {"set": {"stage0": {"enabled": 1, "e271": {"pos": "lateral"}, "e273": {"pos": "lateral"}, "e292": {"pos": "lateral"}}, "tokens": {"enabled": 1}, "stage2": {"node_pos": "lateral"}},
              "note": "as retrain, with every learned position term measured across the GT line (D175): the grid head and the pixel centre map (L_off), the node head in stage 0 and stage 2; event nodes keep their point; the node gate of stage 0 reads the error across the line"}
 },
 "rule": {},
 "kill": [{"metric": "e292.p3.gate_node_f1", "after_step": 0, "below": 0.73},
          {"metric": "e292.p3.gate_node_prec_2m", "after_step": 0, "below": 0.87},
          {"metric": "e292.p3.gate_node_rec_2m", "after_step": 0, "below": 0.85}],
 "note": "ordered by the owner on 2026-11-29 (D175: a well-built system before beating old numbers; a node is pulled perpendicular onto the lane centre; the GT gives no target point). The change is a loss option, default off; no setting tuned. The kill rules stop a run whose stage 0 ends more than 0.05 below the stored B' on the node gate of E292 phase 3 (v2's gate on e292_a_s0 / s1: node F1 0.783 / 0.787, precision within 2 m 0.924 / 0.921, recall 0.906 / 0.906), before its tokens and stages 1 - 2. An adoption is the owner's (D171), with D175 (1) as its yardstick"
}
```

## Why
- The owner's order D175 (on D172): the GT gives the lines, a node is pulled perpendicular onto the lane centre, no target point. Three learned position
  terms have a target point today: the E271 grid head and B''s pixel centre map (`losses.sparse_terms` L_off: per 1 m pixel the offset to the nearest GT
  point, 0.5 m apart, clipped to +-0.5 m, L1 in grid axes) and B''s node head (`loss_qgraph.node_loss`: per 2 m cell the offset to the GT point nearest
  to the cell centre, L1 in grid axes).
- E438 trained only stage 2's node head across the line, from weights trained with the L1: the node head came 3 - 4 % closer (0.244 -> 0.236 / 0.234 m
  median), the delivered nodes did not (-0.0008 / -0.0007 m after the snap), because the output map snap (D167) moves every delivered node onto the
  pixel centre map, which stage 2 keeps frozen. E438's angle prediction missed on both seeds: the node head gained -0.0051 / -0.0015 m on lines 20 - 70
  deg against -0.0081 / -0.0106 m along an axis. What is new here: the pixel map that decides the delivered position is trained across the line, and
  everything from random weights.
- The size of the mechanism (hypothesis): the averaged L1 pulls more weakly than the lateral loss only within 0.18 m of the line on lines at an angle,
  and more strongly beyond; both losses have their minimum on the line. So the prediction is on the share of nodes near the line per angle bin, not on
  the median of the far errors (after the snap the champion's nodes lie 0.41 m off on lines at an angle against 0.19 - 0.20 m along an axis: E438).
- The graph does not care where along the line a node sits: the training GT's own nodes slid along their lines by up to 0.9 m score topo F1 0.9663
  against 0.9675 (E438, SLIDE); moved across by 0.15 m: 0.9644, by 0.3 m: 0.9562.
- Stage 0 has not been run by the research system yet (the champion's B' is the stored E292 a of tag v1). v2's node gate reads v1's numbers on it
  exactly (checked 2026-11-29, `temp/lane_qual/gate_v1_check.py`): E292 a s0 node F1 0.783, precision / recall within 2 m 0.924 / 0.906, position
  error 0.276 m (v1's records: 0.783, 0.924 / 0.906, 0.276); s1 0.787, 0.921 / 0.906; across the line 0.182 / 0.186 m.

## The change
`losses.sparse_terms(pos="lateral")` / `grid_loss(pos=)`: the offset term is |(offset - target) x tangent|, the distance of the offset position
across the GT line through the nearest point (the target unclipped; the offset stays inside its pixel, tanh, +-0.5 m). `loss_qgraph.qgraph_loss(pos=)`
passes it to the pixel map (phases 2, 7) and the node head (phases 3, 5, 7, 9; `node_loss(pos="lateral")` of D172: event nodes keep their L1).
`qgraph_train --pos lateral` (the base config `stage0.<part>.pos`, default null = the L1) trains phase 1 (the grid head) and every B' phase with it and
records it in the part's recipe; its node gate then reads the median error across the line (`qgates.gate_nodes`, `pos_err_lat_med`, both reported), and
every gate writes its numbers into the step's log rows (`<part>.p<phase>.gate_<key>`, read by the kill rules). Stage 2 uses `stage2.node_pos lateral`
(E438).
Not changed, though the GT's points enter them: L_cov of the pixel map (the coverage of the GT points, one per metre, by the vertices through a kernel 1 m
across and 4 m along the line: a coverage of the line, its along part 4 m wide), the existence, link and section targets per 2 m cell, the event maps,
the token labels (tokens matched to GT nodes within 1.5 m, `lane_tokcache`), the snap and the read-out.

## Control
`champ` is the verdict's control (the adoption question). `retrain` is the same recipe from random weights with the target points: `nopoint` against
`retrain` per seed (`research compare lane_center E440.retrain_s<S> E440.nopoint_s<S>`, the paired scene bootstrap, band 0.01; and `lateral_eval` of both
runs) separates the change from the training noise of a stage 0 from scratch. The gate's E271 reference in `nopoint` is the run's own grid head, trained
with the lateral loss.

## Prediction and what would refute it
Graph: `nopoint` against `champ`, pooled, topo F1 +0.000 (TIE), no guard broken. Refuted: a KEEP or a CUT.
Mechanism (`evaluation/lateral_eval.py`, VAL, after the snap = the delivered nodes, `nopoint` minus `retrain` per seed; the matched share reported):
- lines 20 - 70 deg to the grid axes (12 % of the matched nodes): the share within 0.15 m of the line up by at least 0.015 on each seed;
- lines along an axis: that share changes by less than 0.02 on each seed;
- reported beside it: the medians, the 25th percentiles, the share above 0.5 m, the node head's numbers, F1@0.5.
Refuted: the diagonal rise below 0.015 on either seed, or not larger than the axis change on both seeds, or the axis share changed by 0.02 or more on
either seed.
The baselines and the noise (`lateral_eval`, 2026-11-29, after the snap): the champion's share within 0.15 m is 0.217 / 0.212 on lines at an angle and
0.414 / 0.420 along an axis (seed 0 / 1; matched 92.3 / 92.0 % of the kept tokens); its two seeds differ by 0.005 and 0.007; E438 (stage 2 alone) moved
it by +0.002 / -0.001 and +0.001 / +0.001. The size of the bar: the lateral loss pulls harder than the averaged L1 only within 0.18 m (beyond, the L1
pulls harder); on the diagonal lines the 25th percentile is 0.175 / 0.177 m, so about 0.255 of them lie within 0.18 m and 0.217 / 0.212 within 0.15 m:
the slice 0.15 - 0.18 m holds about 0.04 of them, less on lines at 20 - 30 deg. Moving most of that slice inside 0.15 m gives 0.02 - 0.03; the bar
0.015 asks for a good third of it and is 3 times the seed spread. Two stage-0 runs from scratch may differ more than two stored ones: `retrain`
against `champ` per seed is reported beside it.

## Risks
- A stage 0 from scratch that does not reach the stored B': the kill rules stop such a run before its tokens; `retrain` against `champ` shows the rest.
- The along-line part of the offsets gets almost no gradient in `nopoint` (only L_cov, 4 m wide along): it may drift, nodes may sit unevenly along their
  lines (the close-token cut at 1.4 m, the guards dup_frac and vert100). The pixel map has no event exception, so the snap may move event nodes along
  their lines. Reported for both arms: `snap_along` of `lateral_eval` (all nodes, event-typed nodes), the guards' numbers.
- Token labels swapped by nodes that slide inside their cells: the logged GT-node coverage and nearest-token distance of stages 1 / 2, both arms.
- GPU time: stage 0 about 3 h (v1: E271 50 min, E273 p 83 min, E292 a 49 min), a run about 4.5 h with tokens, stages 1 - 2, predict and evaluate; four
  runs about 18 h, one stage 0 at a time on the 12 GB GPU.

## How the verdict is read
The standard rule against `champ` with the problem's guards, per arm. D175 (1): a TIE, or a small loss inside the band, is no reason against the design.
- `nopoint` and `retrain` TIE or KEEP: the recipe reproduces from scratch; `nopoint` is a candidate for the base recipe, the owner decides (D171).
- `nopoint` TIE / KEEP, `retrain` CUT: the from-scratch recipe is weaker than the stored B' and the change is not; candidate, both told to the owner.
- `nopoint` CUT, `retrain` TIE / KEEP: the change costs; reported with `nopoint` against `retrain` and the mechanism numbers.
- both CUT: the recipe does not reproduce; `nopoint` against `retrain` is then the only reading of the change.
- `nopoint` TIE against `champ` but beyond the band below `retrain` on both seeds (`research compare`): read as a cost of the change, not as a TIE.
- A killed run (a kill rule on its stage-0 gate): the judge calls its arm CUT. `nopoint` killed: the change does not train a B' of the stored one's
  quality, a CUT of the change. `retrain` killed: the recipe does not reproduce from scratch, and there is no paired reading of the change; `nopoint`
  is then read against `champ` alone.
Cost: the change is a training loss and adds nothing at inference; the evaluation's timing is reported as it comes (`cost.quiet`).

## Design delta
DESIGN.md R14 (new, D175): "The GT gives lines, no target points: [...] every position the lane head learns (the node head, the pixel centre map the map
snap reads) is trained by its distance across the GT line, in every stage that trains it". An adoption of `nopoint` makes the base recipe train B' from
random weights in the research system: `stage0.enabled`, `tokens.enabled` 1, `stage0.<part>.pos` and `stage2.node_pos` 'lateral'; R6 and the training
text ("off by default: the stored B'") change with it, and R14's "being built" becomes its fact.

## Plan
- Code on branch `lane/lateral-assign` (holds D172's E438 / E439 code, default off), merged with `main` and brought to `main` before the start:
  `losses.sparse_terms` / `grid_loss` (pos), `loss_qgraph.pixel_loss` / `qgraph_loss` (pos), `qgraph_train --pos` (recipe, log line, gate, the gate's
  numbers in the step rows), `qgates.gate_nodes` / `gate` (pos), base config `stage0.<part>.pos` null, `evaluation/lateral_eval.py` (the mechanism's
  numbers; from E438's scratch tool). Tests: `test_qgraph` (`grid_pos_lateral` by hand; `qgraph_loss_pos`), `test_qgraph_train` (`test_pos`; stage 0
  through `lane_train` with `pos` lateral in E292: recipe, log line, the gate reads across the line, its numbers in the step row, model.pt args),
  `test_jtoken_eval` (`test_lateral` by hand), `test_lane_train`, `test_net_layering`; then `research tests lane_center --all`.
- Before the start (done): v2's node gate on the stored B' (above); `lateral_eval` of `E436.champ` and `E438.lateral` (the baselines and the seed spread).
- Runs: steps stage0 -> tokens -> stage1 -> stage2 -> predict -> evaluate, both seeds, started seed by seed (`nopoint` and `retrain` s0 first). TEST is
  not touched.
- After the runs: `research judge`, `research compare` per seed, `lateral_eval` of the four runs, the stage-0 gates of both arms, stage 1 / 2 logs.

## Conclusion
Judged 2026-11-30 (`verdict.json`, records 433252d7). VAL, 873 frames in 22 scenes (fewer than the about 30 a scene bootstrap needs), seeds 0 / 1, band
0.01 on `graph.topo_F1`. TEST not touched. Nothing adopted.

**Verdict.** `retrain` TIE +0.0055 [+0.0002, +0.0104]; `nopoint` TIE -0.0066 [-0.0109, -0.0021]; no guard broken. The graph prediction (a TIE) holds.

| seed 0 / seed 1 | champ (E436.champ) | retrain | nopoint |
|---|---|---|---|
| topo F1 | 0.7007 / 0.7038 | 0.7071 / 0.7084 | 0.6988 / 0.6925 |
| topo precision | 0.7382 / 0.7296 | 0.7377 / 0.7444 | 0.7381 / 0.7302 |
| topo recall | 0.6668 / 0.6798 | 0.6789 / 0.6757 | 0.6635 / 0.6585 |
| junction F1 | 0.329 / 0.317 | 0.301 / 0.331 | 0.311 / 0.323 |
| F1@0.5 | 0.679 / 0.685 | 0.681 / 0.684 | 0.676 / 0.676 |
| F1@1.0 | 0.852 / 0.856 | 0.854 / 0.855 | 0.848 / 0.850 |
| lanes found | 0.710 / 0.717 | 0.719 / 0.720 | 0.714 / 0.708 |
| duplicate share | 0.061 / 0.063 | 0.055 / 0.059 | 0.057 / 0.061 |
| vertices per 100 m | 17.1 / 17.8 | 18.1 / 17.3 | 18.2 / 17.7 |

**`nopoint` against its own control** (`research compare`, a diagnostic): -0.0083 [-0.0168, +0.0014] on seed 0, -0.0159 [-0.0244, -0.0086] on seed 1.
The card reads a cost only if both seeds lie beyond the band: not met. Both seeds point down (the mean of the two is -0.012; no pooled interval).
Against `champ` per seed: -0.0019 and -0.0113.

**The mechanism prediction is refuted.** Delivered nodes (after the snap), share within 0.15 m of the line, `nopoint` minus `retrain`: on lines at an
angle +0.014 / +0.006 (the bar was +0.015 on each seed), along an axis -0.006 / +0.010. The delivered nodes are not closer to the centre:

| after the snap, all matched nodes (seed 0 / 1) | retrain | nopoint |
|---|---|---|
| median across the line (m) | 0.214 / 0.213 | 0.217 / 0.212 |
| share within 0.15 m | 0.391 / 0.388 | 0.386 / 0.396 |
| share above 0.5 m | 0.244 / 0.239 | 0.246 / 0.247 |

- The node head alone (before the snap) is closer in `nopoint` over all nodes (median 0.238 / 0.233 against 0.248 / 0.247 m; within 0.15 m 0.365 / 0.369
  against 0.351 / 0.352) and along an axis (0.213 / 0.212 against 0.228 / 0.228 m), and farther on lines at an angle (0.506 / 0.455 against
  0.456 / 0.443 m; within 0.15 m 0.167 / 0.192 against 0.200 / 0.201). The second agrees with the card's size of the mechanism (beyond 0.18 m the old L1
  pulls harder on angled lines); not tested further.
- The output map snap (D167, a rule step of the delivered graph) adds +0.041 / +0.036 to the share within 0.15 m in `retrain` and +0.021 / +0.027 in
  `nopoint`: the node head's gain does not reach the delivered graph.
- `snap_along`: 0.121 / 0.118 m against 0.196 / 0.198 m over all matched nodes, on event-typed nodes 0.214 / 0.229 against 0.218 / 0.219 m.
- Delivered link curves: median 0.240 / 0.234 against 0.234 / 0.235 m, share above 0.5 m 0.285 / 0.284 against 0.278 / 0.275.

**Stage 0 from random weights** (E292 phase 3 node gate, `retrain` / `nopoint`, seeds 0 / 1): node F1 0.788 / 0.790 and 0.788 / 0.790 (the stored B':
0.783 / 0.787); within 2 m precision 0.920 - 0.922 and recall 0.906 - 0.907 in all four. No kill rule fired. Position error across the line (median)
0.189 / 0.196 m against 0.178 / 0.177 m; the two-dimensional one 0.275 / 0.279 against 0.388 / 0.380 m (the along part is not trained). The
section-start gate of phase 5 reads "not passed" in all four runs (accuracy 0.39 - 0.42), in both arms alike; not compared with the stored B'.

**Risks looked at.** Token caches: TRAIN GT-node coverage at K 512 0.988 in all four, GT nodes assigned 0.981 / 0.981 against 0.978 / 0.979; VAL
coverage 0.962 / 0.962 against 0.964 / 0.963. Stage 2: `gt_cov` (mean of its logged rows) 0.982 / 0.982 against 0.979 / 0.980; `nn_min` 0.849 / 0.828
against 0.766 / 0.801: in `nopoint` the tokens sit closer to each other, the guards on duplicates and vertices do not break.

**Time.** The change is a training loss and adds nothing at inference. The records' ms per frame (20 - 63) were taken on a GPU that was not quiet (all
but `nopoint` seed 0, 20.1 ms) and do not compare.

**What was learned.**
1. The chain of that day's champion trains from random weights in the research system, stage 0 included, and ties the stored one.
2. Training without target points (D175) ties the champion and does not put the delivered nodes closer to the lane centre; against its from-scratch
   control it is 0.008 / 0.016 lower.

**What follows.** By the card's rule `nopoint` is a candidate for the base recipe; the owner decides (D171, D175 (1)). The control here is the
champion of 2026-11-29 (E435 / E436). Today's champion (E441.curves) has another stage 2 (no node position loss, the curve loss) on the stored B',
which was trained with target points; E440's networks under that stage 2 are not trained and not measured: that is a new experiment.
