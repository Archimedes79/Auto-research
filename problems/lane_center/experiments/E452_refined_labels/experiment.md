# E452 P1 on the refined GT: parted splits against stored splits, both with the refined table

The card is the json block below: `research check <problem> E452` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E452",
 "title": "P1 on the refined GT: parted splits against stored splits, both with the refined table",
 "question": "on VAL against the parted score GT: do the champion's two stages (token cache, stage 1, stage 2) trained on the parted lane GT beat the same stages trained on the lane GT as stored, both with the refined training table?",
 "hypothesis": "the split and merge nodes then sit where the lanes part, apart from the entry and exit nodes at the joint, so the type softmax and the wiring learn two events instead of one place with a priority: the junction nodes find far more of the parted splits than today (E445: 0.17 / 0.19 within 3 m), more forks arrive with every branch, and topo F1 gains about 0.01",
 "prediction": 0.01,
 "kind": "compare",
 "control": "table",
 "seeds": [0, 1],
 "steps": ["tokens", "stage1", "stage2", "predict", "evaluate"],
 "arms": {
  "table": {"set": {"tokens": {"enabled": 1}, "gt_table": "refined", "score_gt": "parting"}, "note": "the control: the lane GT as stored with the refined table (token cache of the stored B', stage 1 as the base config, stage 2 the champion's recipe on its own stage 1); scored against the parted score GT"},
  "refined": {"set": {"tokens": {"enabled": 1}, "gt_splits": "parting"}, "note": "the change: the same with the GT tool's parted lane graphs (p4) and the same refined table (r2): token cache, stage 2's tables and centre lines; scored against the parted score GT"},
  "champ": {"from": "E451.champ", "note": "reference, no candidate: the champion of D182 scored against the same score GT"}
 },
 "rule": {},
 "kill": [{"metric": "curve", "after_step": 500, "above": 0.8}, {"metric": "total", "after_step": 500, "above": 2.6}],
 "note": "D186 - D190, D195, D198 (the owner, 2026-12-01): P1 of PLAN_split_spline.md on the cleaned GT (PLAN_clean_gt.md G1, G2); it replaces E446, stopped before stage 1. The verdict is the standard rule on topo F1 with the guards, refined against table. The junction numbers against the parted score GT favour any system trained on parted labels by definition, so they decide nothing here: split / merge nodes found within 3 m and forks with every branch delivered (evaluation/split_eval.py) are read beside the verdict, and before any adoption E453 scores both arms against the stored score GT and both parted copies. The table repair's own effect is read against the champion (E451.joint), not judged. No adoption from this card"
}
```

## Why
`PLAN_split_spline.md` P1 and `PLAN_clean_gt.md`. Scratch of 2026-12-01 (no record). Lane length that the links of the training table do not redraw
within 0.5 m (within 1 m), links drawn as their cubics:

| | today: stored GT, old table | stored GT, refined table (r2) | parted GT (p4), refined table (r2) |
|---|---|---|---|
| VAL, 873 frames | 1.65 % (1.12 %) | 0.088 % (0.011 %) | 0.245 % (0.003 %) |
| VAL, frames with nothing missing | 61 % | 88 % | 89 % |
| VAL, intersection paths badly redrawn | 0.18 % | 0.09 % | 0.23 % |
| TRAIN, all 8414 frames | 2.10 % (1.36 %), every 10th | 0.356 % (0.100 %) | 0.443 % (0.054 %) |
| TRAIN, intersection paths badly redrawn | 1.13 %, every 10th | 1.04 % | 1.12 % |

Most of the gain is the table repair; the parted splits redraw a little worse at 0.5 m and better at 1 m. The case for them is where they lie (D186,
D188), not the redraw. Against the parted score GT the champion keeps its topo F1 and loses its junction F1 (E445: 0.11, stored GT 0.32); its junction
nodes find 0.17 / 0.19 of the splits within 3 m.

## The ground truth's checks before the start (D195; PLAN_clean_gt.md section 3, proposed by the agent)
| check | state |
|---|---|
| 1 one source for training labels and score lines | labels: the GT tool's stores; score lines: the old script's graph in the parting's first form (E445's copy) - open. 35 of its 4656 junction points on VAL (0.8 %) have no point within 0.5 m in a copy made by the tool's p4 |
| 2 the table redraws its GT within 0.5 m but under 0.1 % of the length | parted: 0.245 % VAL, 0.443 % TRAIN - not met; stored: 0.088 % VAL (met), 0.356 % TRAIN (not met) |
| 3 splits and merges where the lanes part, in the tool | met: on all 873 VAL and 8414 TRAIN frames the store equals the tool, the result is the same in either order of the lane pieces, no successor joint gets a new bend over 20 degrees, the lane GT's store audit passes. VAL: 2086 of 2322 splits and 2445 of 2656 merges moved; left at the joint: branches too short (short 324, stub 104), never parting within 30 m (16), gaps of the map (3) |
| 4 one stated entry rule | D188: at the map's joint, unchanged |
| 5 dead ends and construction sites flagged | open, not built |
| 6 tests and counts | `test_lane_parting`, `test_lane_table`, `lane_parting_selftest`; code review (ar-critic) "fix first", fixed in 9c1704dc, not reviewed again; the counts above |
| one node per 2 m cell | the agent's choice: another lane's event moves along its lane. TRAIN: window points only (at most 6 m) and one lane end (0.5 m), no split, merge, entry or exit; about 1020 events stay merged in either arm |

The start rests on the owner's order D198 to go on with the plan; checks 1, 2 and 5 are told to the owner in chat as open.

## Design delta
At an adoption only: a new rule R17 (R16 is the owner's two-graph rule of D199) "a split or a merge lies where two branches are 0.5 m apart; entry and exit stay at the lane - connector joint
(D188)"; the training table is the refined one (`net/prep/lane_table.py`). R12: results against the parted score GT do not compare with earlier
records; the parted score GT holds VAL only (a TEST evaluation would need its TEST rows under a decision); the base config would make
`gt_splits: parting` the GT of later experiments.

## Plan
- Code committed (9c1704dc): `GtGenerator/lane_parting.py` (p4; store `lane_parted/9ad1d4ce30-p4`, TRAIN and VAL), `net/prep/lane_table.py` (r2), the
  switch `gt_table: refined`, tests. `research tests lane_center --all` ran green but for one version string in a test, fixed and rerun green.
- Speed (D189), stage 2, 40 steps after 20, beside another job on the GPU (2.9 GB) at host load 18: stored GT and old table 0.70 s a step, stored GT
  and refined table 0.62, parted 0.67: the GT costs no speed, no change made. Stage 1 reads the token cache, a path this change does not touch.
- Gate before the training: each run's `tokens/*/meta.json` names `tables` `l2_9ad1d4ce30_t1_jointr2` (table) / `..._partingp4r2` (refined) and the
  matching `gt_table` / `gt_splits`. The tables were made and checked by the same code (all VAL and TRAIN frames).
- The parted score GT is not replaced while this experiment runs.
- Runs: tokens, stage 1, stage 2, predict, evaluate: 4 runs, one GPU slot while another job holds the second. TEST is not touched.
- After: a measure card (never numbered: E453 became the P7 card) that scores both arms' networks against the stored score GT and both parted copies.

## Prediction and what would refute it
`refined` minus `table`, pooled: topo F1 +0.01 (refuted below +0.005); splits found by junction nodes within 3 m +0.2 (refuted below +0.05); forks
with every branch delivered +0.05; F1@1.0 and lanes found not more than 0.01 below. What follows: KEEP - a candidate; adopted only if the measure card (see Plan) also shows
its junction F1 on the parted GT not more than 0.01 below the control's on the stored GT, after the champion review and the owner's word. TIE with the
splits won - the owner decides (D188 asks for the splits). CUT, or the splits not won - the parted splits are not adopted; the report says why.

## Conclusion
`research judge` 2026-12-01 (compare, snapshot 1cad8530d187, records commit 2cab2d43): VAL 873 frames, 22 scenes, 2 seeds; TEST not touched. **refined:
CUT** against table: topo F1 0.6893 against 0.7113, -0.0220 (interval [-0.0323, -0.0124]; seeds -0.0210 / -0.0229); guards broken: F1@1.0 -0.0242,
lanes found -0.0430, vertices per 100 m +1.38. Better: junction F1 0.244 against 0.115 (on the parted score GT this favours parted labels by
definition and decides nothing) and duplicates 0.042 against 0.061. **champ** against table: TIE (-0.0034, interval [-0.0072, -0.0002]): the table
repair alone does not move the champion's score. Times: only the two seed 1 runs were quiet (19.8 / 20.0 ms).

**The prediction.** Topo F1 +0.01: refuted (-0.022). Splits found within 3 m by junction nodes: +0.17 (0.19 -> 0.36; merges 0.21 -> 0.55; precision
0.06 -> 0.12), above the refutation line of +0.05, short of +0.2. Forks with every branch delivered: -0.005 (0.27 -> 0.27), the +0.05 did not come.
F1@1.0 and lanes found not more than 0.01 below: refuted (-0.024, -0.043). The parting of the delivered curves is unchanged (0.24 -> 0.26). Against
the stored score GT the refined arm finds fewer splits (0.53 -> 0.37) and merges (0.67 -> 0.44) within 3 m, as it puts them elsewhere.

**Where the length goes** (scratch, `temp/p0_gt_2026-12-01/rc452.py`, not a record): the share of GT points with a delivered point within 1 m, by distance
to the nearest GT fork or merge, mean of two seeds, table -> refined. Parted score GT p2: 0 - 5 m 0.754 -> 0.674, 5 - 10 m 0.789 -> 0.707, 10 - 20 m 0.852 ->
0.824, over 20 m 0.883 -> 0.876. The same predictions against p4 (the GT the refined arm trained on) and against the stored GT give the same picture
(stored: 0.849 -> 0.824, 0.786 -> 0.727, 0.802 -> 0.724, 0.871 -> 0.857), so the loss is the network's and not the score copy's. Of the 781 VAL frames
with a junction in the box the refined arm has lower local recall within 10 m in the mean by 0.06, by more than 0.2 in 8 % of the frames and higher by
more than 0.2 in none; 17 of the 22 scenes lose (scene 37: -0.069, 27: -0.058, 33: -0.057). In the worst frames the arm draws far fewer connector
curves through the intersection and breaks lines into pieces. The delivered forks whose branches meet again within 25 m rise from 0.58 / 0.59 to 0.64 /
0.68 of the delivered forks.

**Reading by the card's rule:** CUT, so the parted splits are not adopted. The splits are won (fork and merge nodes at the parting point about twice as
often), the branches are not, and the lane length around the junctions is lost. The measure card of the Plan is not needed for this decision: the check it was meant for (both
arms against the stored score GT and both parted copies) was made above for the recall, and it agrees.

**Why (partly found out; token cache manifests of the two seed 0 runs, `lane_tokcache report`, read only).** The allowed-pair gate is not the cause:
GT links reachable in the gate 0.981 (table) / 0.981 (refined) on VAL, 0.985 / 0.985 on TRAIN. The frozen lane head B' is part of it: both arms use the
same B' (stage 0 trained on the stored GT, as the plan's risk "frozen event maps" says), and at the parted GT its node recall at the matching radius is
lower, 0.860 -> 0.846 on VAL (0.923 -> 0.901 TRAIN); GT links with both ends covered by a token at K = 512 fall 0.953 -> 0.942 on VAL (0.984 -> 0.971
TRAIN), GT links lost because an end is covered by no token rise 0.047 -> 0.059 (0.016 -> 0.029 TRAIN). That is about 1 point of links gone before
stage 1 starts, against 2.2 points of topo F1; stage 2 retrains only the node head, not the pyramid. Not tested: the node grid has one node per 2 m cell
while the branches part by 0.5 m, so the type softmax and the wiring see two branches in one cell; a stage 0 trained on the parted GT (plan P7, 4 - 5 h a
run, the owner's word) would show how much of the loss the frozen maps explain.

Open for the owner: whether the parted score copy changes from p2 to p4 (D195), whether stage 0 is retrained on the parted GT (P7), and whether the
splits stay a goal (D188) given this result.
Page with the architecture, the numbers and the pictures of this result: https://claude.ai/artifact/4GdTh9Wpb1XHFhFBDcTJbn (private).
