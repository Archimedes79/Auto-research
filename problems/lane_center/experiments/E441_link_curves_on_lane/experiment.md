# E441 the link curves trained onto the lane centre, no node position loss (D177)

The card is the json block below: `research check <problem> E441` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E441",
 "title": "the link curves trained onto the lane centre, no node position loss (D177)",
 "question": "on VAL: does the champion's stage 2 with B''s node position term removed and the links' curves trained onto the GT lane centre instead (the positions and headings move only through the curves) bring the link curves closer to the lines than the same stage 2 without either, and break no guard against the champion?",
 "hypothesis": "the graph is scored on its curves, and the read-out's Hermite curve between two nodes lies on the lane centre only when both nodes do and both headings follow it; the champion's node head learns an offset to a GT point per 2 m cell and its heading separately, and its link curves lie 0.27 m (median of the per-link mean) off the line on VAL. A loss on the curves themselves (their distance to the GT centre line and their direction, weighted by the link probabilities) pulls positions and headings where the curves leave the line and nowhere else, with no target point. In stage 2 (3000 steps at lr 1e-4 from the point-trained B') it moves the node head's curves closer to the line than the same stage 2 without any position loss; the delivered curves move less (the map snap places the delivered nodes, D167); the graph stays inside the band",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E436.champ", "note": "the champion (E435's networks), predicted and scored on 2026-11-29"},
  "nopos": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "node_pos": "none"}},
            "note": "the null: the champion's stage 2 from the same stage-1 heads with B''s node loss without its position term and no curve loss"},
  "curves": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "node_pos": "none", "curve_weight": 1.0}, "gpu_mb": {"stage2": 6000}},
             "note": "as nopos, + the curve loss of the links (weight 1): the positions and headings move only through the curves; delivered with the map snap and the close-token step as the champion"}
 },
 "rule": {},
 "kill": [{"metric": "curve", "after_step": 500, "above": 1.5}],
 "note": "ordered by the owner on 2026-11-29 (D177: link curves on the lane centre move the nodes end to end; no node position loss or GT; section-to-map assignment; simple; the base also at a TIE). First step of D177: the link and type labels still come from tokens matched to GT nodes inside the loss (R8); the next steps label them from the GT lines and assign the sections to the map (the code of --assign-level link is in, default off, without its own reading yet). The kill stops a run whose curve loss stays far off: a curve sample costs at most 2 + 0.5 x 2 = 3; the 20-step trial started at 0.46. An adoption follows the review of D171; D177 (5) allows it at a TIE"
}
```

## Why
- D177 (on D172, D175): the GT gives lines, the system's curves shall lie on them, the node positions move through that loss end to end, no node position
  loss and no GT node positions.
- Today stage 2 trains B''s node head with the offset to a GT point per 2 m cell (`loss_qgraph.node_loss`, L1); E438 measured it across the line
  instead (`node_pos lateral`): the node head came 3 - 4 % closer, the graph did not move (the map snap decides the delivered positions).
- The graph's scores read curves: the read-out draws a Hermite curve per link (`lane_readout`, handles 1/3 of the chord, the head's scales for long
  links). On VAL the champion's drawn links (`lateral_eval`, `curves`) lie off the line by a median of 0.274 / 0.278 m (seed 0 / 1, the per-link mean
  distance of 8 samples) between the node head's positions and headings, 0.234 / 0.229 m between the delivered ones; within 0.15 m 0.317 / 0.313 and
  0.365 / 0.369 of the links; above 0.5 m 0.307 / 0.308 and 0.278 / 0.274. Practically every kept token is in a link the loss measures (above 1e-3;
  unlinked 0.00002 / 0.00007); a token's pull scales with its link mass, so a weakly linked token is pulled weakly.

## The change
- `net/loss/curves.py` (new): per source and class the 3 most probable successors (above 1e-3, chosen without gradient); the read-out's Hermite
  curve of each link (8 samples) from the live token positions and headings (the node head's, differentiable); a sample costs its distance to the GT
  centre line (across it at the nearest GT point whose direction agrees with the curve's, cosine above 0.5, else the nearest of all; along it only beyond a
  line's end with 0.25 m slack; capped at 2 m) + 0.5 (1 - cos) of the travel directions; a source's cost is the expected cost of its links given that it
  links (sum p c / sum p: no pull towards `none`, whether a token links stays the likelihood's), the sources weighted by their link mass.
- `loss_qgraph.node_loss(pos="none")`: no position term (existence, flags, heading, section start and long-link ends stay). This also drops the event
  nodes' point: D177 (2) ("kein Loss auf Node Positionen") is read as the owner's answer to Q-2026-11-29a for this design.
- `jlive_train --curve-weight W` (+ W x the curve loss; the items carry their GT centre lines over the whole window, `lane_live_data` lines) and
  `--node-pos none`; base config `stage2.curve_weight` null. Also in, default off, not run here: `--assign-level link` (a link's map distribution
  (P_i + P_j) / 2, labelled at its chord's midpoint, weighted by its probability).
- Unchanged: stage 0 and stage 1, the likelihood (link and type labels from tokens matched to GT nodes within 1.5 m, `lane_tokcache`), the node classes
  (the head's seven-way type softmax: lane, fork = split, merge, entry, exit, boundary), the snap, the read-out.

## Control
`champ` (E436.champ) for the verdict. `nopos` is the null of the mechanism: the same stage 2 without the position term and without the curve loss, so
`curves` against `nopos` (paired by seed: the same stage-1 head, B' start and data order) is the curve loss's own effect, and `nopos` against `champ`
what dropping the point loss costs.

## Prediction and what would refute it
Graph: `nopos` and `curves` against `champ`, pooled, topo F1 +0.000 (TIE), no guard broken. Refuted: a KEEP or a CUT of `curves`.
Mechanism (`evaluation/lateral_eval.py`, VAL, per seed):
- `curves` minus `nopos`, the drawn links' curves between the node head's positions and headings: median distance lower by at least 0.010 m and the share
  within 0.15 m higher by at least 0.010, on each seed (the champion's two seeds differ by 0.003 and 0.004; E438's lateral position loss moved the node
  head's median by 0.008 / 0.010 m in the same 3000 steps); the drawn links are each arm's own, so the curve loss could meet this by choosing other
  successors alone: hence also
- `curves` minus `nopos`, the node head's per-node median distance across the line (independent of the links drawn): lower by at least 0.005 m on each
  seed; the number of drawn links per arm reported;
- the same between the delivered positions and headings: reported, no bar (the snap places them; E438 passed about 10 % of its gain through it);
- `nopos` against `champ`: the node head's median across-line distance (0.244 / 0.245 m) not more than 0.010 m higher on either seed (dropping the
  point loss for 3000 steps costs little);
- the logged `curve` (the training loss of one batch) over steps 2801 - 3000 below its mean over steps 1 - 200 on both seeds of `curves` (reported; on
  TRAIN it can also fall by moving link mass alone).
Refuted: `curves` misses either curve bar or the per-node bar on a seed, or `nopos` moves the node head more than 0.010 m away on a seed.
Reported beside it: the node head's and the delivered nodes' across-line numbers per angle bin, `snap_along` (event nodes included), `unlinked`, the
heading error and F1@0.5 of the graph, `gt_cov` and `nn_min` of the stage-2 logs against E438's.

## How the verdict is read
The standard rule against `champ` with the problem's guards, per arm. D177 (5): a TIE of `curves` without a broken guard and with the mechanism hit is a
candidate for the base; after the review of D171 (`ar-critic` champion, `research review`) it is adopted (`research adopt`), the owner told. A TIE with
the mechanism missed: the curve loss does not move the curves in stage 2; reported, no adoption. A CUT: read with the mechanism numbers and `nopos`
(whether dropping the point loss or the curve loss costs). Cost: training losses only, nothing at inference; the timing as it comes (`cost.quiet`).

## Design delta
DESIGN.md R14 (D175, D177): "the GT gives lines, no target points" gains "the node positions and headings move through the curves of the links
(`curves`), no node position loss in stage 2", and its clause "an event node keeps its point (Q-2026-11-29a open)" becomes "in stage 2 no node keeps
a point (D177 (2), read as the answer to Q-2026-11-29a for this design)"; an adoption sets `stage2.node_pos` none, `stage2.curve_weight` 1 and
`gpu_mb.stage2` 6000 in the base config. R8 (matching
inside the loss) unchanged: the labels still match tokens to GT nodes; the next step of D177 replaces that.

## Plan
- Code on branch `lane/lateral-assign` (default off): `net/loss/curves.py`, `loss_qgraph.node_loss` (pos none), `lane_live_data` (lines),
  `jlive_train` (--curve-weight, --node-pos none, --assign-level link, `link_assign`), base config, `evaluation/lateral_eval.py` (the drawn links'
  curves, unlinked). Tests: `test_jtoken` (`test_curve` by hand: on the line ~0, 0.2 m across = 0.2, against the direction 1, far off 2, the conditional
  mean (no pull to none), the gradient across the line only, the cheap successor gains, a bow costs), `test_jlive_train` (the options reach the loss at
  their weights, the positions live, the link assignment's shape, the recipe keys; three new mutants), `test_jtoken_eval` (`test_lateral`: the drawn
  links and their curves by hand), `test_lane_train`, `test_net_layering`, `test_qgraph`; then `research tests lane_center --all`.
- Before the start (done 2026-11-29, scratch, deleted): 20 steps of the arm `curves` (seed 0) on the GPU by hand with the code of the snapshot
  (`nearest` in blocks of 4096 samples): finite losses, 4.12 GB (4.63 reserved: about 4820 MiB by the base config's rule, so `gpu_mb.stage2` 6000 for
  the arm), 0.56 s per step (the champion's stage 2: about 0.45; a run's stage 2 about 28 min), at step 20 curve 0.456, curve_lat 0.42 m, 1056 measured
  links per frame, `b_off` 0. The champion's baselines above (`lateral_eval`, 2026-11-29).
- Runs: stage2 (3000 steps), predict, evaluate; `nopos` and `curves`, both seeds. TEST is not touched.
- After: `research judge`, `lateral_eval` of the four runs (and of `E436.champ`, done).

## Conclusion
Verdict (`research judge`, 2026-11-29, VAL, 22 scenes, 2 seeds; the judge warns that a scene bootstrap is narrow below about 30 scenes):
- `curves` TIE: topo F1 +0.0025 pooled (interval [-0.0003, +0.0051]; seeds +0.0015 / +0.0034). One guard broken: junction F1 -0.0102 pooled
  (band 0.01; seeds -0.0125 / -0.0080; the champion's own two seeds differ by 0.0124). The other guards hold (F1@1.0 +0.0006 / +0.0032, lanes found
  -0.0007 / +0.0061, duplicates +0.0005 / +0.0050, vertices per 100 m -0.01 / +0.01).
- `nopos` CUT: topo F1 -0.0124 pooled (interval [-0.0182, -0.0074]; seeds -0.0149 / -0.0099); guards broken: junction F1 -0.0469, vertices per
  100 m +2.36.
- The prediction (both arms TIE, no guard broken): the TIE hit for `curves`, missed for `nopos`; "no guard broken" missed for both.

Mechanism (`evaluation/lateral_eval.py`, VAL, seed 0 / seed 1):
- `curves` minus `nopos`, the drawn links' curves between the node head's positions and headings: median -0.1023 / -0.0967 m (bar -0.010), within
  0.15 m +0.114 / +0.108 (bar +0.010): hit. Links drawn: 155413 / 158308 against 165962 / 166574.
- `curves` minus `nopos`, the node head's per-node median across the line: -0.0973 / -0.0923 m (bar -0.005): hit.
- `nopos` against `champ`, the node head's median: 0.3300 / 0.3223 m against 0.2440 / 0.2446 (+0.0860 / +0.0777, bar +0.010): REFUTED. Dropping
  the point loss costs much more within 3000 steps than predicted, so most of the gain of `curves` over `nopos` is the recovery of that cost. The
  refutation clause fires on this count.
- Read against the champion directly (no card bar), `curves` puts the node head closer to the line than the point loss did: per node 0.2327 / 0.2300
  m against 0.2440 / 0.2446 (-0.011 / -0.015; along an axis 0.215 / 0.212 against 0.226 / 0.226, on diagonals 0.431 / 0.419 against 0.441 / 0.430);
  the drawn curves 0.2565 / 0.2569 against 0.2745 / 0.2779 (-0.018 / -0.021), within 0.15 m 0.334 / 0.330 against 0.317 / 0.313, above 0.5 m
  0.291 / 0.290 against 0.307 / 0.308.
- After the map snap (the delivered positions) the gain is small, as predicted: the delivered nodes 0.2125 / 0.2078 against 0.2141 / 0.2101 m, the
  delivered curves 0.2308 / 0.2269 against 0.2337 / 0.2295 m (-0.003 / -0.003). `snap_along` median 0.173 / 0.159 against 0.197 / 0.200 m (events
  0.211 / 0.208 against 0.216 / 0.219); unlinked 0.00004 / 0.00009.
- The logged `curve` fell on both seeds: the mean of steps 1 - 200 0.389 / 0.440, of steps 2801 - 3000 0.315 / 0.413.
- Reported beside it: F1@0.5 +0.0027 / +0.0027, heading error -0.32 / -0.17 deg; GT-node coverage at step 3000 0.983 / 0.982 (E438 0.982 / 0.982),
  nearest-token distance 0.841 / 0.774 m (E438 0.854 / 0.793).
- Junctions: precision falls (0.2183 / 0.2061 against 0.2303 / 0.2152), recall holds (0.5747 / 0.6135 against 0.5747 / 0.5982). The graph has more
  points of degree 3 or more where the GT has no junction (the scorer matches junction points within 3 m, so this is not an along-line shift of the
  event nodes). `nopos` shows the same pattern four times stronger (precision -0.048 / -0.041, recall +0.033 / +0.012).
- Cost: no run was timed on a quiet host (`cost.quiet` 0). The change is a training loss and adds nothing at inference. The s/step of the logs
  (0.39 against 0.51) ran under different loads and measures nothing.

What it means: without any node position target, a loss on the links' curves puts the node head closer to the lane centre than the champion's point
loss (about 0.01 m per node, about 0.02 m per drawn link). The graph stays the same inside the band (topo F1 +0.0025, F1@0.5 +0.003, heading
-0.2 to -0.3 deg). D177's claim holds for stage 2: the GT's lines suffice for the positions. The one cost is false junctions: junction F1 -0.010,
through precision. Dropping the point loss alone creates them four times as strongly, and the curves remove about four fifths of that. The cause is not
tested. A likely one: without a target point per cell, neighbouring tokens drift so that extra short links make small forks; the read-out keeps a
second successor more often.

Per the card: a TIE with a broken guard (by 0.0002 pooled) and with the mechanism's null clause refuted is not the case "candidate for the base".
Nothing was adopted. The owner decides (D171, D177 (5)): the curves as the base now, with the junction cost named, or a junction step first. What
follows from D177: the false forks (the read-out's second successors at the false junction points, counted per frame), then the link and type labels
from the GT lines, and the section-to-map assignment at link level.
