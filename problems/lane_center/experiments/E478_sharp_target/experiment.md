# E478 does a narrower centre-line target give lane maps with separate lines, and a better graph?

The card is the json block below: `research check <problem> E478` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority (D226 and this chat):** the owner, 2026-12-06, "Yes, E478 too" to "Should I also write E478's code and run it after E477?"; D226 records
the owner's words of the same night in the lead chat. Covered: the default-off code, its review and tests, then the two runs after E477. The validity
checks below hold.

```json card
{
 "id": "E478",
 "title": "the champion's one run with a narrower centre-line target (0.5 m instead of 1 m)",
 "question": "on VAL: does the champion's one run, trained with the centre map's target at sigma 0.5 m instead of 1 m, beat the champion in topo F1 without breaking a guard?",
 "hypothesis": "the owner saw that the graph fails where the pixel maps fail. Today's centre-line loss (cross-entropy + soft Dice against exp(-d^2 / 2 sigma^2), sigma 1 m) asks for a flat-topped line (p near 0.9 or more out to 1 m from it), so neighbouring paths in an intersection run into one blob. At sigma 0.5 m the top is about half as wide and the maps can hold more paths apart; the node head, which reads the line probability, and the output snap, which moves nodes onto it, then get a sharper picture",
 "prediction": 0.005,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E472.skipgap", "note": "the control: the champion of D222 as stored (E467 rand's networks with the soft output layers)"},
  "sharp": {"set": {"stage2": {"centre_width": 0.5, "deliver_layers": "skipgap"}, "gpu_mb": {"stage2": 10000, "predict": 2000}},
            "note": "the champion's one run with one change in the training: the centre map's target width. deliver_layers is the champion's delivery (D222), no part of the training"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}],
 "note": "ordered by the owner in chat on 2026-12-05. One width, no sweep: decode, thresholds and layers are the champion's. VAL was read often: a gain is a result on frames read before. No adoption without the owner"
}
```

Card review: ar-critic, 2026-12-05, **revise** (a formula applied to the champion's map passed the mechanism bar with no training; the rule for
adoption would have taken a TIE; today's loss asks for a flat top, not for the target; the evidence against was missing). The points are applied below.

## Why
Scratch readings on the champion's seed 0, VAL (`temp/spline_probe_2026-12-05/`, `temp/sharp_target_2026-12-05/`; no record). A lane point has a
**separate line** when the map's probability across the lane has its own peak within 1 m, falling by 0.1 or more on both sides. The places exclude each
other: "in intersections" leaves out the points where two lanes within 1 m head differently.

| share of lane points with a separate line (22 frames) | network | today's target (1 m) | today's loss asks for | 0.5 m target | the loss at 0.5 m asks for |
|---|---|---|---|---|---|
| all | 0.791 | 0.936 | 0.873 | 0.972 | 0.969 |
| open road | 0.932 | 0.998 | 0.985 | 0.998 | 0.998 |
| in intersections | 0.668 | 0.913 | 0.801 | 0.957 | 0.959 |
| two lanes within 1 m, heading differently | 0.178 | 0.465 | 0.211 | 0.801 | 0.729 |

"Asks for" = the optimum of cross-entropy + soft Dice with one free value per cell, no network (`dice_optimum.py`; coverage, precision and budget
terms left out). The soft Dice flattens the top: 0.75 - 1.0 m from a line today's target is 0.68 and the optimum 0.89 (with the 0.5 m target: 0.22 and
0.08).

- The delivered graph misses 51 % of the lane points without a separate line and 5 % of those with one: 77 % of its misses lie where there is none
  (873 frames). Co-occurrence, not proof that the maps cause them.
- GT turn ways over a junction are connected more often the more of the way is separate: all of it 0.833 (18 ways), missing on under 20 % 0.679 (184),
  on 20 - 50 % 0.534 (472), on over half 0.516 (593).
- The blur in intersections is there on TRAIN frames too (0.705 against 0.904 for the target, 200 frames).
- The untrained spline tracker on the maps stays on a lane to 40 m in 71 % of the frames, on the training targets in 98 %.

Against it:
- The network is far under what today's loss asks for (0.668 against 0.801 in intersections): the target's width is not all that holds it back.
- 48 % of the graph's misses lie where the map's value and direction are right.
- Past 20 % missing, more of a separate line hardly changes how often a turn is connected (0.534 / 0.516), and only 202 of 1267 turn ways are under that.
- E477's card: in 82 % of the unconnected turn ways the link is too weak; a node is missing in 17 %.
- The token head reads no map, and the node head reads the line probability pooled to 2 m.

Why not drop the soft Dice instead: at 1 m the loss would then ask for the target itself (0.913 in intersections, 0.465 at two-lane places), less than
0.5 m with the Dice term (0.959, 0.729).

## The champion's readings before the start (the control; VAL, 873 frames)
`mapread.py` on `E467.rand`'s pyramid, which the champion holds unchanged. **p^4** = the same map raised to the 4th power, a sharpening by formula
with no training (the 0.5 m target is the 1 m target to the 4th power).

| map reading | seed 0 | seed 1 | seed 0, p^4 | seed 1, p^4 |
|---|---|---|---|---|
| separate line, lane points in intersections (320006): **mechanism** | 0.640 | 0.648 | 0.737 | 0.742 |
| line seen at all (p >= 0.3 within 1 m), all lane points (869955) | 0.989 | 0.989 | 0.973 | 0.973 |
| line cells near a lane: of the cells with p >= 0.3 that peak along x or y, the share within 1 m of a lane point | 0.857 | 0.858 | 0.885 | 0.886 |
| separate line: all / open road / two lanes within 1 m | 0.764 / 0.903 / 0.158 | 0.772 / 0.908 / 0.208 | 0.822 / 0.922 / 0.369 | 0.827 / 0.923 / 0.403 |
| spline tracker: on a lane at 10 m / 40 m; forks complete 10 m in | 0.899 / 0.708 / 0.287 | 0.897 / 0.713 / 0.247 | 0.893 / 0.726 / 0.201 | 0.877 / 0.707 / 0.172 |

| graph reading (from E477's card) | seed 0 | seed 1 |
|---|---|---|
| GT turn ways over a junction connected (of 1671) | 0.463 | 0.470 |
| GT straight ways over a junction connected (of 1621) | 0.697 | 0.707 |
| links delivered per frame | 165.8 | 165.0 |

Means of the seeds from E472's record: topo F1 0.777, topo precision / recall 0.827 / 0.733, junction F1 0.456.

## Prediction and what would refute it
VAL, `sharp` against `champ`, pooled over the seeds: topo F1 +0.005 (-0.015 .. +0.020), inside the band of 0.010. The score alone will probably not
decide.

**Mechanism** (scratch readings, no record): the share of lane points **in intersections** with a separate line. The bar is the champion's p^4 of the
same seed: training must separate more than a formula does.
- **Shown:** on both seeds `sharp` is at least 4 points above the champion's p^4, and both its share of lane points where a line is seen at all and its
  share of line cells near a lane are at most 2 points under the champion's plain map.
- **Refuted:** on a seed `sharp` is not above the champion's p^4.
- **Anything between:** not shown.
- Expectation: a guess only. If the network falls as far short of what the 0.5 m loss asks for as it does today (13 points), it lands 6 to 9 points
  above p^4 (intersections: bar 0.777 on seed 0, 0.782 on seed 1).

Report only, no criterion: the separate share on all points, open road and two-lane places; `sharp` raised to a power as well; turn ways and straight
ways connected, as delivered and at equal links (E477's way of reading); own-lane forks at 3 / 6 / 10 m; the spline tracker on each run's maps (fixed
settings).

## How the verdict is read
The standard rule against `champ` with the problem's guards. Beside it: topo and junction precision and recall, the readings above, the whole D202
reading and the cost block.

After the runs the owner is asked:
- **KEEP:** adoption is proposed, with the mechanism reading beside it.
- **Anything else,** a TIE with the mechanism shown included: the numbers are put to the owner, adoption is not proposed.

## D223 (the every-branch fork loss)
D223: a card does not set `fork_loss` "all" in a treatment arm against a control trained without it. So `sharp` trains with the champion's loss. If a
champion trained with `fork_loss` "all" is adopted before the start (E477), this card is revised: that champion is the control and `sharp` takes the
setting too.

## Validity checks (before any verdict is used)
- On the commit the runs will use, with the new option off (D227: this replaces the card's first check, a GPU run of 200 steps that had to repeat
  `E467.rand_s0`'s log bit for bit, which cannot pass because this training does not repeat itself on the GPU, see E477's card): one training step on
  the CPU (`temp/fork_all_2026-12-05/cpu_step.py`: batch of 8, `E467.rand_s0`'s trained weights, float32) must give bit for bit the same batch, loss,
  logged numbers and gradients as the champion's training code 6ce655cf; and the frames of steps 1 - 5 equal `E467.rand_s0`'s. If not, the cause is
  found before the start and this card changes. E477 needs the same check; one step serves both when both options are off and the code is the same.
- A short run with 0.5, several hundred steps of the same schedule: finite pixel loss, valid tokens (first around step 50), peak reserved memory
  within `gpu_mb`.
- `train.log` names the target width; the delivered model's args hold `centre_width` 0.5.
- The map script must give the control's columns above again before it reads a treatment run.
- A resumed run, roll-backs and kills are reported. `E467.rand_s0` was resumed at step 2500: the seeds are not paired runs.

**State 2026-12-06:** the first check as written cannot pass: this training does not repeat itself bit for bit on the GPU (found with E477's check; the
numbers are in E477's card). On the CPU, one training step with E478's code and the option off equals the champion's training code 6ce655cf bit for
bit (batch, loss, 36 logged numbers, 175 gradients). The owner does not think the GPU rule makes sense (D227): the CPU step replaces the first check. The
code is on branch `lane/e478` (rebased on main 8190c005): `test_lane_train` passes, `test_jlive_train` and the full tests are running or not run yet, not
merged.

## Risks and limits
- The peaks get lower between cell centres: a cell 0.5 - 0.71 m beside a line has the target 0.61 - 0.37 (today 0.88 - 0.78). The node head and the
  output snap read this probability; the snap's constants were set on today's maps (the decode thresholds read no map). A TIE or a drop covers these
  constants only.
- Fewer target cells shift the balance of the cross-entropy. The soft Dice term stays and still flattens the top, at about half the width.
- "Separate line" can be raised without learning anything (p^4): it counts only against that bar, and the graph decides.
- One direction per cell stays: where two lanes cross, this change does not give the map a second direction.
- One width is tried. A failure at 0.5 m does not speak about other widths.

## Design delta
The loss row of DESIGN.md, stage 0's pixel loss on the pyramid: the centre map's target is exp(-d^2 / 2 sigma^2) with sigma 0.5 m instead of 1 m, in
its cross-entropy, its soft Dice term and the weight of its direction term. Unchanged: the offset term's weight (constant 1 m), the coverage term (1 m
across, 4 m along) and the precision term (2 m), which act on the same line logit, and all other maps. No step of the inference changes; no cost in
time per frame. R6 unchanged (one run from random weights).

## Plan
- Code, default off (not written yet): `loss_qgraph.pixel_loss` gets the width and hands it to `losses.grid_loss(sigma=)`; `jlive_train --centre-width`
  in `RECIPE` and `RECIPE_DEFAULTS` (only with `--b-init` and `--pixel-weight`), kept in the checkpoint's args only when set; `stage2.centre_width`
  through `lane_train`, null in `base.json`. Tests: off is bit-equal to today, 0.5 reaches the target, the recipe refusal test, a mutant. No protected
  file. `ar-critic` reads the code.
- Before the start: D222's export switch `stage2.deliver_layers` is on `main`; `research check lane_center E478` (it reports both keys as unknown until
  then); the two short runs above.
- Runs: `sharp` seeds 0 and 1, stage2 (20000 steps, batch 8), predict, evaluate: about 7 GPU hours for both together, one training at a time
  (9.75 GB reserved).
- Readings (scratch, sha256 prefixes): maps `temp/sharp_target_2026-12-05/mapread.py` c9866c4636a1b355, `dice_optimum.py` f565ad9f29899fbd (with
  `temp/spline_probe_2026-12-05/` `mapfail.py` 4ba68620310f3260, `mapfail3.py` ce272daaa42cb81b, `score.py` aa5177e6a037ba03, `tracker.py`
  495b0b6e0ccdc958, `tune.json` a1fdd230f08e6463); turn ways and links per frame `temp/fork_all_2026-12-05/mech.py` 95d60bb6a03ea4ac (with
  `temp/fork_nodes_2026-12-04/fork_nodes.py` 7c344ad8b873573f and `temp/turn_rank_2026-12-05/rank.py` 01c8640a38e125d3).

## Conclusion
**Verdict (`research judge`, 2026-12-07 09:58, records commit 6e74499c): TIE.** VAL 873 frames, 22 scenes (the judge warns: a scene bootstrap is narrow below 30
scenes). Topo F1 against `champ` (E472.skipgap, seeds 0 / 1): pooled +0.0031 (-0.0016 .. +0.0078), seeds 0.7774 -> 0.7787 and 0.7762 -> 0.7811; the prediction
(+0.005) holds. No guard broken: junction F1 0.456 -> 0.459, F1@1.0 0.876 -> 0.878, lanes found 0.748 -> 0.751, duplicates 0.0111 -> 0.0114, vert100 13.16 -> 12.67.
`champ` was the champion when the runs started; E477.forkall was adopted afterwards (D231), so nothing here speaks about the width together with the
every-branch loss.
- Topo precision / recall (champ -> sharp): seed 0 0.8265 / 0.7338 -> 0.8284 / 0.7346, seed 1 0.8266 / 0.7315 -> 0.8303 / 0.7374. Junction precision / recall
  0.446 / 0.476 -> 0.436 / 0.483 and 0.424 / 0.485 -> 0.446 / 0.473.
- **Mechanism shown on both seeds, narrowly** (lane points in intersections with a separate line, `temp/sharp_target_2026-12-05/mapread_e478.json`): 0.781 / 0.783
  against the bar of the champion's p^4 of 0.737 / 0.742, +4.4 / +4.1 points where 4 were asked (plain champion map: 0.640 / 0.648). Lines seen at all 0.972 / 0.974
  against 0.989 / 0.989 (-1.7 / -1.5 points, limit 2); line cells near a lane 0.857 / 0.858 -> 0.902 / 0.898. Less than the card's guess of 6 to 9 points above p^4.
- Report only: separate share on all points 0.845 / 0.843 (champ 0.764 / 0.772), open road 0.926 / 0.924 (0.903 / 0.908), two lanes within 1 m 0.429 / 0.407
  (0.158 / 0.208). `sharp` raised to the 4th power separates less (intersections 0.748 / 0.749, lines seen 0.910).
- Spline tracker, untrained, fixed settings (champ -> sharp): on a lane at 40 m 0.708 / 0.713 -> 0.738 / 0.742, about +3 points on both seeds (on the training
  targets it reaches 98 %); at 10 m 0.899 / 0.897 -> 0.914 / 0.872 and forks complete 10 m in 0.287 / 0.247 -> 0.264 / 0.282: the seeds go opposite ways.
- Ways over a junction, as delivered (1671 turn, 1621 straight): turn 0.463 / 0.470 -> 0.502 / 0.465, straight 0.697 / 0.707 -> 0.631 / 0.723, links per frame
  165.8 / 165.0 -> 164.7 / 165.0. At equal links (seed 0: champ read at 164.65) turn 0.445 -> 0.502, straight 0.682 -> 0.631; seed 1 as delivered is already at
  equal links. No consistent change: the better separated maps did not connect more turns.
- Whole picture (1993 GT forks): forks found completely 0.355 / 0.359 -> 0.339 / 0.359; false forks per frame 3.42 / 3.73 -> 3.57 / 3.37.
- Own lane (D202; report only), 174 forks, 353 branches: false forks per frame 0.045 / 0.052 -> 0.058 / 0.066, **up on both seeds**; recall / precision at 15 m
  0.908 / 0.933 -> 0.914 / 0.937 and 0.905 / 0.936 -> 0.902 / 0.927, at 30 m 0.875 / 0.915 -> 0.874 / 0.923 and 0.869 / 0.915 -> 0.871 / 0.912. Own-lane forks with
  all branches to 3 / 6 / 10 m 0.885 / 0.667 / 0.477 -> 0.787 / 0.552 / 0.408 (seed 0) and 0.845 / 0.678 / 0.437 -> 0.879 / 0.667 / 0.500 (seed 1): seed noise.
- Cost: the same 2.32 M parameters and the same inference. The stored times (champ 41.5 / 45.3 ms, sharp 24.2 / 23.9 ms) are no comparison: only
  `sharp` seed 0 was timed on a quiet machine.

**Validity.** CPU step and frames of steps 1 - 5 as above (each seed against `E467.rand`'s same seed). No separate short run with 0.5 was made: the same points
were read on the first several hundred steps of the two runs (finite pixel loss, up to 512 valid tokens by step 100, reserved memory at most 9.75 GB within
`gpu_mb` 10000). `train.log` and both delivered models name 0.5. The map script gave the control's columns again. No roll-back, no kill rule hit. Seed 1 died
at step 19392 (cuDNN `CUDNN_STATUS_EXECUTION_FAILED`) and was resumed from its checkpoint at step 19000, with a new batch order from there; the seeds are not
paired runs.

**What was learned.** A 0.5 m target holds more lanes apart than a formula on today's map does, but the graph, which the token head builds without reading a
map, hardly moves. At this size of gain the blur of the centre map is not shown to be what limits the graph. The untrained tracker gains little at 40 m and
nothing clear at forks; this says nothing about a trained one.

**Rule of the card:** a TIE with the mechanism shown: the numbers are put to the owner, **adoption is not proposed**. The option stays in the code, default off
(`stage2.centre_width` null in `base.json`). TEST not read, nothing pushed.
