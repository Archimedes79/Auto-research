# E493 nodes inside crossings: the lane labels keep the nodes on the connectors through an intersection, the close-token step in the training

The card is the json block below: `research check lane_center E493` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Written on the owner's word** in the chat "Experiment III Bottom-up detection algorithm" on 2026-12-20: "do it", to the proposal to run a
CPU oracle first and then draft a training card for the owner's question "So maybe try a training to get nodes, but reflect a massive postion
uncertainty in intersections and prefering connections between nodes with low lat uncertainty?". The oracle ran on 2026-12-20 (task 0
below). This card tests the first half, the nodes inside crossings; the uncertainty half is a card of its own after this one (What follows),
because how the scale should act is the owner's choice. The oracle showed that the nodes inside crossings need the close-token step in the
training and a label rule for it (Why), so both arms carry them. **Being coded, not started:** the coding and the start are the owner's
words (given: D237); the GPU slot is the master chat's (D235, lane_center `DECISIONS.md` on `main`). The owner's word came on 2026-12-20 in the master
chat, D237: "mach", then "aber beschleunige das Training" (code it, and make its training faster): the arms are compiled, the labels' double
work is removed and the first seed runs first, the second only unless STOP (Plan).

```json card
{
 "id": "E493",
 "title": "nodes inside crossings: the lane labels keep the nodes on the connectors through an intersection, the close-token step in the training",
 "question": "on VAL (stored score GT, the soft layers delivered): is base v2 (E479 `a`) trained with the close-token step in its forward and a label rule that contracts the links over a GT node without a token of its own (`steprule`), and in addition on lane labels whose node table keeps the nodes on the connectors inside an intersection (`nodestep`; the table's suppression of those points lifted in the training loaders only, the score GT and the evaluator unchanged), better than base v2 in topo F1, does junction F1 rise, and how much of `nodestep`'s change is the crossing nodes' own (against `steprule`)?",
 "hypothesis": "Today's node table gives no node on a connector inside an intersection, so every way through a crossing is one long link from edge to edge: 8.9 long links a frame on VAL, 2.0 without the suppression. E491's diagnostic: of the misses with an arm missing (3269 of 7914), 91 % (one arm) and 100 % (more arms) have a connector as the open arm, and at 61 % of the missed junctions the kept node nearest the junction has no link candidate of 0.05 or more on the missing side. The GT itself, read out as the network is, scores topo F1 0.9675 and junction F1 0.9535 with today's table and 0.9842 / 0.9896 with nodes inside crossings (+0.0167 [0.013, 0.021] and +0.036 [0.029, 0.045], paired scene bootstrap, 873 frames). In front of the head the network keeps 512 tokens and thins them with the close-token step (1.4 m); the new tables put the first nodes of a fork's two arms side by side, and the step removes 22.2 % of the arms' first nodes (6.8 % today), 82 % of them by a token of another lane (the sibling arm 37.5 %, a lane that is neither a neighbour nor a sibling 44.2 %). Base v2 trains without the step: its labels never cross such a token, and before the step 22 % of the new tables' splits have successor groups that share a target (3 % today); read so (its removed arm heads' links dropped), the new labels LOSE 0.020 topo F1 [0.012, 0.028] and 0.144 junction F1 [0.111, 0.183] against today's read the same way, hence no arm with the new labels alone. Trained with the step (E489's form), the labels follow the tokens after it, but today's label code counts a removed node as covered by its remover: its outgoing links lose their source (10 % of the links), 20 % of the splits and 40 % of the merges lose an arm (-0.043 topo F1, -0.281 junction F1 against today's labels read so). The new rule counts a GT node as covered only when a token is assigned to it, so the labels contract over a node whose own token the step removed and teach the full wiring: no split or merge loses an arm, and the crossing nodes add +0.0143 [0.009, 0.021] topo F1 and +0.0405 [0.030, 0.051] junction F1 over today's labels under the same rule; `nodestep`'s ceiling against base v2's (today's labels, step at the delivery) is topo F1 +0.0240 [0.018, 0.032] and junction F1 +0.0875 [0.071, 0.110], `steprule`'s +0.0097 [0.007, 0.013] and +0.047 [0.033, 0.065]. The network turns part of this into a gain: `nodestep` topo F1 +0.005 to +0.015 and junction F1 +0.02 to +0.06 over `base`; `steprule` topo F1 -0.003 to +0.008 and junction F1 -0.01 to +0.03; `nodestep` against `steprule` topo F1 +0.003 to +0.012 and junction F1 +0.02 to +0.04. Against it: (a) E483 (labels changed inside intersections, outline form) tied in topo F1 and lost 0.188 junction F1, which E484 traced to the outline labels' stop / exit nodes inside the areas (false forks inside 0.95 a frame against 0.26); here the event nodes and their flags stay the stored ones (873 of 873 frames) and plain nodes are added (2.2 % of today's plain nodes lose their cell to a connector point), but connectors that cross or pass each other inside a crossing are new places for false links (26 % of the step's removals in the new tables are by a token of a lane that is neither a neighbour nor a sibling, 6 % today). (b) The step in the training cost E489 0.017 junction F1 against its twin with today's rule (the oracle reads the same sign, -0.023), and on the network it also removes duplicates, which the oracle has none of (E480: the champion delivered without the step loses 0.013 topo F1 and 0.155 junction F1); the rule may teach jumps the head cannot make. (c) The network makes about 1.8 valid tokens per GT node, so the 512 budget binds in more frames than the GT's 7.4 %; at the ceiling it takes 0.016 lanes found (Bk - B), so lanes found (guard 0.01) is the guard at risk, and dup_frac +0.0046 [0.0013, 0.0084] at the ceiling is close to its guard. Refuted: `nodestep` pooled topo F1 more than 0.010 below `base`, or junction F1 at or below `base` on both seeds.",
 "prediction": 0.008,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "base": {"from": "E479.a", "note": "the control: base v2 as stored (the champion's recipe plus node_d 128, head_d 128, head_ffn 256, ctx_append 4,8; the close-token step at the delivery), trained at ab543da3; D227's CPU step checks that the start commit gives its step bit for bit"},
  "steprule": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "token_nms": "dir14", "deliver_nms": null, "label_cover": "own", "deliver_layers": "skipgap", "compile": 1}, "gpu_mb": {"stage2": 8000, "predict": 2000}},
               "note": "base v2's settings with the close-token step in the training's forward instead of only at the delivery (E489 `step`'s form, without the tracer) and the label rule `label_cover` own (new): a GT node counts as covered only when a token is assigned to it, so the labels contract over a node near a token but without its own; today's labels; compiled (`compile` 1, as E489: faster, D237; E475: the compiled terms give the eager values and gradients to 3e-7 / 8e-8 and whole steps agree to rounding for 20 steps, a compiled run being its own draw like another seed; E489 `tracer`, compiled and with the tracer's loss, against base v2: topo F1 +0.0014 / -0.0000, junction F1 +0.0114 / +0.0016)"},
  "nodestep": {"set": {"gt_intersections": "nodes", "stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "token_nms": "dir14", "deliver_nms": null, "label_cover": "own", "deliver_layers": "skipgap", "compile": 1}, "gpu_mb": {"stage2": 8000, "predict": 2000}},
               "note": "`steprule` on the lane labels with nodes on the connectors inside intersections (`gt_intersections` nodes, new); compiled as `steprule`"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.35}, {"metric": "curve", "after_step": 12000, "above": 0.65}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.6}, {"metric": "gt_cov", "after_step": 8000, "below": 0.8}, {"metric": "n_valid", "after_step": 12000, "below": 150}],
 "note": "Only the training changes: the labels (the rule in both arms, the crossing nodes in `nodestep`), where the close-token step acts, and `compile` 1 (base v2 was trained eager: a difference against `base` that this card does not test, as E489's, carried by Q1 and Q3, not by Q2); the score GT (graph_gt_val.pkl) and the evaluator do not; TEST is not touched. The node PRECISION gate is not a kill line: it reads the stored VAL tables, against which the nodes inside crossings are extra by construction. In the one-run mode the trainer's relative kills (B_RISE, COV_DROP, NACT_RISE, H_RISE) do not run, hence the card's lines (a line fires on one logged row; E479.a's own extremes from those steps on, a line reading its step inclusive: nll_s at most 0.142 / 0.164, curve at most 0.422 / 0.349, gate_node_rec_2m at least 0.911 / 0.923, seeds 0 / 1; gt_cov and n_valid as E489, both counted after the step in these arms: E489 `step` at least 0.901 / 0.898 and 215 / 216 from step 2000, the line for gt_cov lower because the crossing nodes give the step more GT nodes to remove; B''s gate reads the tokens before the step, so only these two lines see a token collapse after it). Seeds, E489's way: the card starts with seed 0 (`research start`; the workers take the GPU in no fixed order). STOP, written now: on seed 0 each of the two arms has topo F1 below 0.7867 (E479.a_s0's 0.8017 - 0.015) or junction F1 below 0.5291 (0.5491 - 0.02); a killed seed-0 run counts as below both lines. On STOP the card stays at one seed: `research judge --write` records the judge's line on seed 0 (a KEEP on one seed is INCONCLUSIVE by the seed check, a CUT stands), Q1 to Q3 are not answered (seed 0 is an indication only, Q2 included), and nothing is put to the owner. Without STOP (also when only one arm is below its lines), the seeds line becomes [0, 1] and nothing else changes, `research start --seeds 1` runs the second seeds of both arms, and the READING below is read on both. An arm killed on seed 0 is CUT whatever its seed 1 gives (`judge.arm_check`), but its seed 1 runs all the same: the judge reads every seed of the seeds line for every arm (`judge._arm_runs`), so a seed left out would leave the card INCOMPLETE and its records outside git; its kill lines end it early if it fails again. The lines are about 3 x the seed spreads on record (junction F1 0.0046 to 0.0052, topo F1 up to 0.006); below the topo line a WORKS would need a seed-1 gain above +0.025, and below the junction line it fails Q1's per-seed bar, so STOP cuts off no WORKS. How many runs: the 2.5 % bound of Q1 is the judge's paired bootstrap over the 22 VAL scenes (`research/compute.py`), so the scene sampling is inside the verdict; on both seeds of each arm it is about +-0.025 in junction F1 (E496's gate, `tools/e496_gate.py` at c74739db on lane/true-road-tokens: E479.a against E477.forkall, D +0.0319, 95 % +0.0080 to +0.0567, a mean of the two seeds' differences; the judge pools the seeds' counts per scene: close, not the same). So with two seeds a pooled junction gain below about +0.025 to +0.03 leaves the 2.5 % bound of Q1 and of Q2 at or below 0: such a gain reads UNCLEAR (no evidence either way), and Q2 is resolved only by a gain of that size. Every seed is scored on the same scenes, so another seed narrows only the training noise (the records: a second seed narrowed the topo F1 interval by about 10 %, E479 and E489; a third would add about 5 %): two seeds per arm, no more, and the first seed alone only where STOP shows that the bars of Q1 and Q3 cannot be met. A killed run fails its per-seed bars; its other seed is read beside, as an indication. READING, written before the numbers, from the runs' records. Intervals: the judge's own paired scene bootstrap (`research.judge._compute`, 2000 draws, on the per-scene counts evaluate stored) for `graph.topo_F1` and `graph.junction_F1` and any pair of arms, called by `probe/intervals.py` (task 4); the judge warns that 22 scenes make a scene bootstrap narrow, and that warning stands beside every bar below that reads an interval. Q1 (`nodestep` against `base`): WORKS = pooled topo F1 at least +0.005 AND junction F1 at least +0.02 on each seed AND the 2.5 % bound of the pooled junction F1 gain above 0 AND no guard broken; FAILS = pooled topo F1 more than 0.010 below `base` OR junction F1 at or below `base` on both seeds; otherwise UNCLEAR. Q2 (`nodestep` against `steprule`, paired: the crossing nodes' own share): THE NODES ADD = junction F1 at least +0.02 on each seed AND the pooled junction interval above 0 AND pooled topo F1 not more than 0.005 below `steprule`; THEY HURT = junction F1 at least 0.02 lower on each seed AND the pooled interval below 0; NOTHING = junction F1 within 0.02 of `steprule` on both seeds; otherwise UNCLEAR. Q3 (`steprule` against `base`): read with Q1's bars, the step in the training with the rule on today's labels (with `compile`, as Q1); beside it, E489 `step` (today's rule, with the tracer, another snapshot: no verdict). The judge's prediction line (0.008) is meant for `nodestep`; its line for `steprule` is not read. The judge says TIE at the predicted gain (band 0.010): a change is taken only by the owner's decision (D228's take-over rule, `tools/take_over.py`: TIE or better and no guard broken, is the mechanical part of it). What is put to the owner, fixed now: `nodestep` (the crossing-node labels, the step in the training and the rule) on Q1 WORKS and Q2 THE NODES ADD; `steprule` (the step and the rule, the labels unchanged) on Q3 WORKS unless `nodestep` is put forward; no change of the labels on Q2 THEY HURT; in any other case nothing is put forward and the next step is the owner's. Beside the verdict: false fork points a frame inside the map's intersection areas (`tools/fork_places.py`, E484's reading), junction P / R, the tokens before the budget's cut a frame (`nact_mean`, the stage-2 logs; `n_valid` counts the tokens after the step in these arms and before it in base, so it is not compared across them), the labels' own counts in the stage-2 logs (`gt_cov`, and task 1's two new counts: links without a source token, and GT nodes near a token without their own, which the rule contracts over), and E491's miss reading (`experiments/E491_missed_junctions/probe/missed_junctions.py`) on each run's stored VAL outputs: the share of missed junctions with an arm missing and with a connector as the open arm."
}
```

## Why

**Where the junctions are lost (E491, 2026-12-19).** On VAL the champion and base v2 miss 41 to 43 % of the GT junctions, 58 % of them splits.
It is neither the view nor the paint: the surroundings of missed junctions are seen and painted as often as those of found ones. The labels
have them (the label table has a node within 3 m of 99.9 % of the missed junctions) and the network mostly too (a kept node within 3 m of
93.8 %, the split or merge flag at 0.5 or more at 58.7 %), but it delivers one link on the junction's side at 92.8 %. Of the misses with an arm
missing (3269 of 7914 pooled over four networks), the open arm is a connector in 91 % (one arm missing) and 100 % (more arms missing); the
other two causes, arms drawn as separate chains (2407) and a junction displaced by 3 to 10 m (2170), are the majority. The node table of the
labels (`GtGenerator/sparse_gt.py`, the rule "points of connector segments inside an intersection give no node") puts no node inside a
crossing, so every way through it is one jump from edge to edge, and at a fork the second jump stays weak (61 % of the missed junctions have no
candidate of 0.05 or more for it). E491's card repairs this after the fact with a flag-led rule; the owner does not want a rule step (R1) and
asked for the labels instead: nodes from the 2 m grid, pulled across onto the lane centre (R14), inside the crossings too.

**Task 0, the oracle (done, 2026-12-20, CPU, VAL 873 frames / 22 scenes).** `experiments/E491_missed_junctions/probe/crossing_oracle.py`
scores the lane GT itself as a prediction (`qformat.oracle_prediction`, read out by `qgraph_eval.readout` and scored by `graph_counts`, as the
token read-outs are), once with today's node table (A) and once with `in_intersection` cleared on every segment before the table (B; on the
joint path only `sparse_gt.py:134` reads the flag, and the parted path, `lane_parting.py`, is not used here), every node in section 0 as the
network's prediction is read out (`lane_ptok_data.to_pred`, asserted in `lane_readout.py`); G is the GT's own polylines. The oracle's tokens
are the GT nodes themselves, one each, in a stated existence order (the nearer the stronger: the network's existence falls with range). In
front of the read-out it puts the network's two steps: the 512-token budget (Bk: the strongest kept, the links contracted over the dropped
ones by the labels' own rule, `lane_tok_data.sub_table`) and the close-token step of base v2 (`qthin.soft_nms`, dir14: a token within 1.4 m of
a stronger token of its direction loses its existence unless it is a split or merge token; the protection uses the GT's flags of exactly 0 or
1, optimistic against the network's probabilities). What the head makes of a removed token is read five ways:

- An / Bkn: contracted over (a head that wires across every removed token, the upper bound);
- And / Bknd: its links dropped (a head that wires across none, the lower bound);
- Anh / Bknh: the links of a removed ARM HEAD (a successor of a split node, a predecessor of a merge node) dropped, the rest contracted: base
  v2 and any head trained without the step (it delivers with it). Along a lane this is optimistic: E480's champion delivered without the step
  finds more junctions (recall 0.566 / 0.568 -> 0.623 / 0.638) and lanes (+0.008 / +0.009), so the step costs it arms too, and Anc - Anh below
  is conservative. Along a lane base v2 mostly wires across what the step removes: it gains from the
  step (E480 on record: the champion delivered without it loses 0.013 topo F1 [0.010, 0.017] and 0.155 junction F1; the bottom-up chat's merge
  probe, a diagnostic without record, finds 0.021 / 0.158 for base v2); at a fork it is never taught to: its labels are made on the tokens before
  the step, where both arm heads have a token, and where the arm heads lie within 1.5 m the successor groups of the split share their targets,
  so the loss `fork='all'` acts as `any` there;
- Anl / Bknl: `lane_tokcache.label_frame` itself on the tokens after the step, its label pairs read as links by a perfect head (per GT link the
  token on its end when it has one, else the nearest target; every read link asserted to be a label pair): the training with the step in its
  forward and today's label code (E489 `step`);
- Anc / Bknc: the same with the new rule (a GT node counts as covered only when a token is assigned to it).

| VAL, 873 frames | topo F1 | topo P / R | junction F1 | junction P / R | F1@1.0 | lanes found | dup_frac | vert / 100 m |
|---|---|---|---|---|---|---|---|---|
| A, today's labels | 0.9675 | 0.9752 / 0.9599 | 0.9535 | 1.000 / 0.911 | 0.9957 | 0.9854 | 0.0046 | 10.10 |
| B, nodes inside crossings | 0.9842 | 0.9864 / 0.9821 | 0.9896 | 1.000 / 0.980 | 0.9999 | 0.9998 | 0.0083 | 10.27 |
| Bk, B with the 512 budget | 0.9805 | 0.9867 / 0.9743 | 0.9882 | 1.000 / 0.977 | 0.9966 | 0.9838 | 0.0090 | 10.33 |
| An, contracted | 0.9652 | 0.9743 / 0.9563 | 0.9431 | 1.000 / 0.892 | 0.9947 | 0.9812 | 0.0043 | 10.04 |
| Bkn, contracted | 0.9795 | 0.9865 / 0.9726 | 0.9836 | 1.000 / 0.968 | 0.9964 | 0.9820 | 0.0089 | 10.29 |
| And, dropped | 0.8068 | 0.9691 / 0.6910 | 0.8251 | 1.000 / 0.702 | 0.9794 | 0.9281 | 0.0175 | 13.65 |
| Bknd, dropped | 0.6991 | 0.9654 / 0.5479 | 0.6873 | 1.000 / 0.524 | 0.9765 | 0.9182 | 0.0131 | 15.94 |
| Anh, arm heads dropped (base v2) | 0.9555 | 0.9734 / 0.9383 | 0.8961 | 1.000 / 0.812 | 0.9931 | 0.9742 | 0.0078 | 9.90 |
| Bknh, arm heads dropped | 0.9356 | 0.9761 / 0.8983 | 0.7517 | 1.000 / 0.602 | 0.9946 | 0.9798 | 0.0198 | 9.59 |
| Anl, labels after the step, today's rule | 0.9063 | 0.9700 / 0.8505 | 0.8729 | 0.939 / 0.816 | 0.9877 | 0.9551 | 0.0111 | 11.18 |
| Bknl, labels after the step, today's rule | 0.8636 | 0.9515 / 0.7906 | 0.5920 | 0.512 / 0.702 | 0.9888 | 0.9609 | 0.0087 | 13.65 |
| Anc, labels after the step, the new rule (`steprule`) | 0.9652 | 0.9743 / 0.9563 | 0.9431 | 1.000 / 0.892 | 0.9947 | 0.9812 | 0.0043 | 10.04 |
| Bknc, labels after the step, the new rule (`nodestep`) | 0.9795 | 0.9865 / 0.9726 | 0.9836 | 1.000 / 0.968 | 0.9964 | 0.9820 | 0.0089 | 10.29 |
| G, the GT's polylines | 0.9852 | 0.9869 / 0.9835 | 0.9995 | 0.999 / 1.000 | 1.0000 | 1.0000 | 0.0064 | 10.33 |

Nodes a frame: A 180.5, B 265.2 (largest 637; 7.4 % of the frames above 512); long links a frame (chord above 8 m): A 8.9, B 2.0.

Paired differences, scene bootstrap (200 draws), 2.5 / 97.5 %:

| difference | topo F1 | junction F1 | what it says |
|---|---|---|---|
| B - A | +0.0167 [+0.0127, +0.0209] | +0.0361 [+0.0289, +0.0452] | the labels alone; dup_frac +0.0037 [+0.0011, +0.0076], vertices +0.17 a 100 m |
| Bk - B | -0.0038 | -0.0014 | the budget; lanes found -0.016, all in the 7.4 % of frames above 512 |
| Bkn - An = Bknc - Anc | +0.0143 [+0.0094, +0.0207] | +0.0405 [+0.0299, +0.0514] | the crossing nodes under the new rule (`nodestep` - `steprule`'s ceiling); lanes found +0.0007 [-0.0159, +0.0161], dup_frac +0.0046 [+0.0013, +0.0084] |
| Bknh - Anh | -0.0199 [-0.0276, -0.0119] | -0.1444 [-0.1826, -0.1112] | the crossing nodes trained without the step; dup_frac +0.012 [+0.005, +0.020] |
| Bknl - Anl | -0.0428 [-0.0521, -0.0326] | -0.2809 [-0.3192, -0.2349] | the crossing nodes with the step and today's label code; junction P -0.43 |
| Bknd - And | -0.1077 [-0.1238, -0.0859] | -0.1377 [-0.1742, -0.1090] | the lower bound |
| Anl - Anh | -0.0492 [-0.0599, -0.0398] | -0.0232 [-0.0460, -0.0102] | the step in the training with today's rule, today's labels (E489 `step` - `tracer`: junction F1 -0.0174 / -0.0174, junction P 0.475 / 0.478 against 0.531 / 0.527: the false links of Anl's P 0.939) |
| Anc - Anl | +0.0589 [+0.0477, +0.0700] | +0.0702 [+0.0523, +0.1007] | the new rule, today's labels, step in the training |
| Anc - Anh | +0.0097 [+0.0067, +0.0126] | +0.0470 [+0.0329, +0.0652] | `steprule`'s ceiling against base v2's |
| Bknc - Anh | +0.0240 [+0.0180, +0.0323] | +0.0875 [+0.0710, +0.1096] | `nodestep`'s ceiling against base v2's |

The counts beside, over the 873 frames (today's tables / the new ones):
- the step removes 8.9 % / 10.8 % of the kept nodes and 6.8 % (540 of 7967) / 22.2 % (2285 of 10283) of the arm heads;
- who removes them (the nearest stronger hitter): along the lane (a GT link joins the two) 93.9 % / 70.7 % of all removals and 67.8 % / 18.3 %
  of the arm heads; a sibling (a shared GT predecessor or successor) 0.6 % / 3.4 % and 14.3 % / 37.5 %; a lane that is neither (another connector, a crossing lane) 5.5 % / 25.9 % and
  18.0 % / 44.2 %;
- before the step, splits whose successor groups (`lane_live_data.successor_groups`) share a target token: 61 of 2059 (3.0 %) / 496 of 2244
  (22.1 %);
- the labels after the step with today's code: contracted links without a source token 8.1 % / 10.0 % (12521 of 153970 / 22426 of 224413);
  splits that lose an arm 74 of 2059 (3.6 %) / 455 of 2244 (20.3 %), merges 211 of 2409 (8.8 %) / 1003 of 2542 (39.5 %); with the new rule none
  lose an arm (the emulation keeps a budget-dropped node near a kept token covered: 34 links without a source in the new tables, which the
  rule as coded contracts over too, so Bknc is that little pessimistic);
- the event nodes and their flags of the two tables are the same in 873 of 873 frames; 2.2 % of today's plain nodes (2976 of 136274) are no node
  of the new table (their cell went to a connector point).

Read together: the crossing nodes help at the ceiling only where the head is taught to wire across what the step removes. Base v2's training
(no step) and E489's (the step, today's label code) both leave the new fork's second arm untaught, and the new tables make that the common
case at forks. With the step in the training and the new rule the labels teach the whole wiring, and the crossing nodes keep 86 % of their gain
in topo F1 and all of it in junction F1 (Bknc - Anc against B - A). The oracle is optimistic where the network is not exact: it has no
duplicates, its flags are exact, and its existence order is the range.

A read-out effect found on the way: with one section per GT piece (`oracle_prediction` as it is, Ap / Bp in the output), a link between two
sections is a piece of its own, so the two connectors that leave one lane are no siblings in the delivered graph and their parallel start counts
as a duplicate (Bp - Ap dup_frac +0.031, vertices +2.2). The network's prediction has every node in section 0 and does not have this effect; a
change of how sections are predicted would have to look at it again.

Output: `experiments/E491_missed_junctions/probe/out/crossing_oracle_val.json` (every variant; written by the script just before commit
0742b30b added `--only` and the two pairs against Anh, nothing else) and `crossing_oracle_val_only.json` (the committed script: the rows A,
Anh, Anc, Bknh, Bknc bit for bit the same, with the pairs against Anh).

**The cost in tokens.** Nodes a frame 180 -> 265 (largest 637); 7.4 % of the VAL frames hold more than 512 GT nodes, the token budget of R5.
Base v2 keeps 312 to 351 valid tokens a TRAIN batch frame from step 12000 (E479.a `n_valid`) against 180 GT nodes a VAL frame (the TRAIN tables
are taken to be alike): about 1.8 tokens per GT node; E483's outline labels, about 25 % more nodes, 361 to 392. The budget therefore binds from about
285 GT nodes a frame (512 / 1.8), not from 512, and with 47 % more GT nodes in more frames than 7.4 %, and the top-K cuts by existence, perhaps the crossing nodes first: Bk is optimistic. The budget stays
512 here; a budget above 512 is a card of its own (R5; E383 measured the other direction, K 384). The head's time does not change with the labels
(it always runs on 512 tokens); the label step and B''s node loss grow with the nodes, mostly hidden behind the GPU (E483.d_s1, about 25 %
more nodes: +1 to +6 % a step against E479.a_s1; its `label_s` 0.035 s higher, the step only 0.007 s slower).

**Why two arms and no `nodes` alone.** The crossing nodes trained as base v2 is (the step only at the delivery) lose at the ceiling (Bknh - Anh),
so an arm with the labels alone would mostly measure the step at forks; the measure that tells the crossing nodes' own share is `nodestep`
against `steprule`, which have the step and the rule in common. `steprule` against `base` reads the step and the rule on today's labels, the
change of the training that `nodestep` carries besides the labels; it also gives an indication (another snapshot, E489 had the tracer) whether the rule repairs E489's
junction loss.

**Related, on `main`:** `PLAN_bottom_up.md` (the chat "Bottom up lane center graph generation") plans an entry / exit test whose `clean`
form is the crossing-node labels without the stop / exit class and points, as a card of its own; its control would now be `E493.nodestep`,
and the switch of task 1 is built so that such a form can extend it. Its plan merges close tokens into the stronger one, which at a fork of the
new tables merges two lanes' arm heads: the counts above are for it too.

## Design delta
- R11 (ground truth) gains: "the lane labels' node table keeps the nodes on the connectors inside an intersection (`gt_intersections`
  nodes); the score GT keeps today's table". The stored labels stay unless the owner decides for `nodestep` on Q1 WORKS and Q2 THE NODES ADD, as HANDOVER says since
  E483 / E484.
- Module 3b (close tokens) acts in the training's forward (`token_nms`) instead of only at the delivery, in both arms, as E489 `step`: module 3b's
  "the training does not use it" (DESIGN.md:31), R6's line that the network delivers with `deliver_nms` trained without it, and R1's list of
  what the network is trained without (DESIGN.md:48) change for this step.
- The labels (the live copy of `lane_tokcache.label_frame` in `lane_live_data`, the labels of the one run): a GT node counts as covered only when a token is assigned to it
  (`label_cover` own), so the links are contracted over a node near a token but without its own, as over a node no token is near.
- Unchanged: R1 (no rule step is added), R5 (K 512), R14 (the positions are trained across the GT line only), the evaluator.

## Plan
1. **Code (default off):**
   - `gt_intersections` "nodes": `net/prep/lane_tok_data.py` (`INTERSECTIONS`, `lane_graph`: the stored lane graph with `in_intersection`
     false on every segment, a copy; the joint splits only, no refined table, as "outline"; written so that a further form can build on it),
     its table cache in a folder of its own (`_nodes1`); `net/prep/lane_live_data.py` (the tables; the pixel targets and centre lines do not
     read `in_intersection`, so they stay the stored ones, which a test states); `training/train/jlive_train.py` (`--gt-intersections`
     choices, its log line, its asserts), `training/train/lane_train.py` (`gt_intersections`: the one run only, as outline). The VAL gate keeps
     reading the stored VAL tables.
   - `label_cover` "own": a live copy of `lane_tokcache.label_frame` in `net/prep/lane_live_data.py` with `cover` (default near) and the
     frame's matching handed on to `successor_groups` (the same covered set in both); `lane_tokcache.py` is one of the evaluator's hashed
     files (`evaluation/adapter.py`, EVALUATOR_FILES) and stays byte for byte, so the evaluator hash of the records (28e6878b464e) does not
     move, the stored caches keep `LC.label_frame`, and a test pins the copy to it in every field under "near" (also `successor_groups`' groups with the handed-on
     matching against without it), on both table forms ("map" and "nodes") and on tokens before and after the close-token step, its frames
     asserted to hold removed tokens with GT nodes near them, nodes dropped by the budget and splits whose groups share a target, and a hand
     mutant of the copy failing it; `label_batch` passes the cover on, reached through `LaneNet.labelled` (`net/model/lane_net.py:351`) and `live_batch`
     (`lane_live_data.py:309`); `jlive_train --label-cover near|own` (default near; in the run's args, `jlive_train.py:131`; own only in the
     live one-run mode, asserted, so the stored caches keep today's labels), `lane_train` `stage2.label_cover`, `base.json` (`null` = the trainer's own default, near: the champion-recipe test refuses an explicit "near").
     Two new counts in the stage-2 log, per window: the contracted links without a source token (`n_nosrc`) and the GT nodes near a valid
     token without a token of their own (what `own` contracts over).
   - Spec tests: a toy graph with a connector inside an intersection gives nodes and short links along it in "nodes" and one long link in "map",
     the event nodes and their flags the same in both; the cache folder names differ; the score GT and `qgraph_eval.LaneRef` read the stored
     tables whatever the training form. The rule: a lane W - X - Y whose X token the step removed (covered by W's token) gives no pair W -> Y
     and none from X with "near" and the pair W -> Y with "own"; a fork whose arm heads lie 0.9 m apart, one removed, gives the split node a
     pair to the removed arm's next node with "own", and `label_batch(groups=True)` passes its groups-equal-pairs assert there with two
     distinct groups; "own" equals "near" bit for bit when every near GT node has a token; `n_nosrc` is 0 under "own"; "own" is refused
     outside the one-run mode; "near" gives `label_frame`'s and `successor_groups`' output of today bit for bit on a cache fixture; mutants
     for each.
   - The labels' double work removed (D189's review for waste, D237): `successor_groups` takes the near matrix, the covered set and the
     contracted table that the live label function has made for the frame instead of making them again; outputs bit for bit the same under
     "near" (the label step of a batch of 8 with groups, CPU, one thread, every 14th stored VAL frame of B' seed 0, 63 frames, the best of 3:
     "map" 0.098 -> 0.067 s, after the close-token step 0.095 -> 0.066 s; "nodes" 0.121 -> 0.092 s, after the step 0.126 -> 0.094 s; "own"
     the same as "near"; the before code `lane_live_data.py` of 28e6c625 in the same process, the call `label_batch`; a probe of task 1, not
     kept, not a verdict number; commit 90c09888).
   - An `ar-critic` code review of the label change before any run: the live label function makes the labels of every run.
2. **The fork reading:** `tools/fork_places.py` is on the tag `archive/lane/e484` only (commit 9c7d2a2a0); it comes over unchanged and gives
   E484's reference values for E479.a again.
3. **D227's CPU step:** E486's `temp/e486_parity/step.py` is git-ignored and hard-codes the champion; a tracked copy
   `experiments/E493_crossing_nodes/probe/step_parity.py` for E479.a_s0's weights and base v2's args (8 TRAIN frames, float32, every new
   option off) gives E479's code's loss, logged numbers and gradients bit for bit on the start commit.
4. **`probe/intervals.py`:** calls `research.judge._compute` in the snapshot's environment (cwd `<code>/problems/lane_center`, as E459 did)
   for `graph.topo_F1` and `graph.junction_F1` on the pairs `nodestep`-`base`, `steprule`-`base`, `nodestep`-`steprule`, per seed and pooled,
   and writes them next to the verdict (`research py --write`); tested on a stored pair, where it must give the judge's stored topo F1 interval.
5. **Checks before the start (CPU):** the share of TRAIN frames with more than 285 nodes in the "nodes" tables (where the budget binds at
   1.8 tokens per GT node) and with more than 512, and their long links a frame (a stop for the owner above 10 % beyond 512).
6. **Smoke and D189's timing (GPU, in a slot of the master chat):** D189's pair, the same code, GPU and frames: `steprule` eager and
   compiled, about 20 steps each after the last recompile (E489 timed steps 100 to 200), read against the first window of runs from random
   weights (E479.a eager 0.61 s a step, E489 `step` compiled 0.46 s before its tracer's loss began at step 6000); `nodestep` compiled the
   same way, on warm tables: the `_nodes1` GT tables do not exist yet and the loader would build them in the first epoch, so they are
   built first (or `nodestep` is timed only once they are), and the build does not enter the measured time. Then 300 steps of `steprule` and `nodestep`, seed 0: no LabelOverflow, no recompile limit reached (as E475 checked), a valid
   token within the trainer's first steps, no non-finite loss, the reserved memory under the card's `gpu_mb` 8000 (E489 compiled: 6.98 GB;
   an arm whose peak is above 7000 MB gets `gpu_mb` of its peak + 1000 before the start, a card change recorded here), task 1's counts: no link without a source token, and GT nodes near a
   token without their own above 0.
   **Prepared 2026-12-21:** `probe/gpu_time.py` (from E495's `gpu_time.py`; the arm's `set` read from this card's json block and merged into E479.a_s0's config key by key; its `--dry` mode built the arguments of both arms on the CPU: `steprule` eager gives
   `--token-nms dir14 --label-cover own` without `--compile`, `nodestep` gives `--gt-intersections nodes --compile 1`). Three GPU runs of 300 steps, warm-up 100, seed 0 (the timing is steps 101 - 300, the smoke is the same run): `steprule --compile 0`, `steprule`, `nodestep`;
   each writes its JSON (`_scratch/E493/time_*.json`) with the mean / median step, the peak reserved memory, whether every loss was finite, the first step with a valid token and the last logged `n_valid`, `n_nosrc`, `n_noown`; a LabelOverflow stops the script with its traceback, and
   the log is read for recompile warnings. About 25 minutes of a free GPU (a compile of a few minutes each); the `gpu_mb` of an arm is set from its peak as written above.
   **Read 2026-12-21 (11:44 - 11:52, free GPU, after E492.land2_s1; the bottom-up chat; `probe/gpu_time.py`, logs `_scratch/E493/t6_*.log`, JSON `time_*.json`):** all three runs exit 0, no LabelOverflow, no recompile or cache-limit line in any log (0 / 0 / 0), every loss finite.
   Steps 101 - 300 (mean / median / max, first step): `steprule` eager **0.576** / 0.574 / 0.709 s (2.4 s); `steprule` compiled **0.411** / 0.393 / 2.114 s (23.3 s); `nodestep` compiled **0.431** / 0.418 / 1.631 s (23.0 s), so +5 % for `nodestep` and compiled -29 % against eager.
   For the runs of 20000 steps: `steprule` about 2.3 h, `nodestep` about 2.4 h of steps before predict and evaluate (the card's estimate above, 2.6 - 2.7 h and 2.8 h, was a little high). First valid token at step 24 (both `steprule`) and 16 (`nodestep`); last logged `n_valid` 475 / 474 / 466;
   `n_nosrc` 0.0 in all three, `n_noown` 5.5 / 5.9 / 13.1 (GT nodes near a token without their own, a batch's count at the last logged step: above 0 as the card expects, and `nodestep` has more crossing nodes).
   Memory: peak **allocated** 8.73 GB eager, 6.63 GB compiled (both arms); peak reserved 9.88 GB eager and 14.66 GB compiled. The peak allocated is the trainer's own `gpu_gb` (E492.land2_s1 logs 6.634, E489 compiled 6.98), below 7000 MB, so **`gpu_mb` stays 8000** (no change of the card). The reserved 14.66 GB is
   above the card's 12.3 GB and so cannot be dedicated memory: the per-step trace in the logs (read 2026-12-22 in `t6_steprule_comp.log` and `t6_nodestep_comp.log`, kept in `probe/scratch_copies/`) shows reserved at 10.85 GB at steps 50 and 100 and 14.66 GB from step 200 in both arms: the rise came between steps 101 and 200, not in the compile's first step (23 s) as first written here, and its cause is not read (E495's compiled probe showed the same gap, 10.77 GB reserved against 6.37 GB allocated). It was no steady claim of the training: the four 20000-step runs peaked at 6.65 GB allocated and 6.77 GB reserved (their stage-2 logs); E489 and E492's compiled runs started alone on the card with it. The card's sentence "the reserved memory under `gpu_mb` 8000" is read as the allocated peak,
   because a `gpu_mb` of the reserved peak (15.7 GB) could never be met (a step waits forever above what an idle card has free, about 11.1 GB). A light job of another chat beside the run starts after the compile step (about the first 200 steps), not at the start.
7. **Tests (the master chat, 2026-12-20: E493 starts from its branch, as E495 and E496):** before the start, one at a time, beside a
   training as the only side job (start at 8 GB MemAvailable or more, stop below 4; after the queue the master chat set): `research tests
   lane_center` (the fast ones, test_lane_train among them); `research tests lane_center --all --only test_jtoken` (the pin and its 13 hand
   mutants of the label copy; its printed line must show the 12 stored VAL frames of e292_a and their cases, not "random frames only");
   `research py lane_center -m lane_center.net.tests.test_lane_net selftests` (the live label path in LaneNet, its own mutants 5 to 7 min);
   `research py lane_center -m lane_center.net.tests.test_jlive_train selftests` (without its mutants); and `research anchor lane_center
   E477.forkall_s0` as a light job. The mutants of test_jlive_train, `--all`, the rebase and the merge into `main` come after the verdict, once,
   in a quiet window the master chat schedules (every rebase onto a newer `main` re-keys the mutant stamp). Deferring them is safe for the runs
   because task 6's smoke counts check the cover's path inside the runs (no link without a source token under `own`, GT nodes near a token
   without their own above 0); a mutant of jlive_train that survives on a path the runs executed holds the reading back until it is resolved.
   **Read 2026-12-21 (the bottom-up chat took E493 over from the closed Experiment III chat; CPU only, beside E495.pull_s0, one test at a
   time, start at 8 GB MemAvailable, stopped below 4, nice 15; logs `<runs>/lane_center/_scratch/E493/test_*.log`):** the fast `research
   tests lane_center` FAILED first (the output of that run was not kept; `test_fast.log` is the passing run): "champion recipe: the base config against E477.forkall: `stage2.label_cover`: only in the config, with
   "near"" (an explicit default in `base.json` is a change of the recipe to that test; the idiom is `null` = the trainer's own default, as
   `gt_intersections`). `base.json` now holds `"label_cover": null` (commit 15355278; the trainer's default stays "near", `test_lane_train`
   asserts it); the fast tests then 14 of 14, `research check lane_center E493` clean. `research tests lane_center --all --only test_jtoken`
   ok (`research tests` printed only its last line; the module was run again, 2026-12-21 06:18, with its whole output kept in `_scratch/E493/jtoken_full.log`: it runs on the stored cache `e292_a` ("one step on the real cache", "40 stored VAL frames with 131 forking sources: ok", the champion's 20 smoke steps and first loss 4.647190 as recorded, 127131 head parameters), ends with `test_jtoken ok`, exit 0);
   `test_lane_net selftests` ok; `test_jlive_train selftests` ok; `research anchor lane_center E477.forkall_s0`: agree, no difference at
   tolerance 0 (873 frames).
   **Task 2 check, 2026-12-21:** `tools/fork_places.py` on E483.d (E484's second reference column, seed 1) gives 0.919 / 0.630 / 0.433 / 0.569 (inside false, of these near an outline-only event node, outside false, outside true; E484: 0.92 / 0.63 / 0.43 / 0.57), seed 0 0.978 / 0.647 / 0.448 / 0.652; so the port reproduces both of E484's reference columns (E479.a above; `_scratch/E493/fork_places_E483d.json`, 80 s on the CPU).
   **Task 3 (D227's CPU step), read 2026-12-21:** `probe/step_parity.py` (born as E495's scratch `cpu_step.py`; batch 2 and 3 steps instead of 8
   frames, because a CPU batch of 8 needs about 7 GB beside a training; E479.a_s0's weights, float32, no update; results in `<runs>/lane_center/_scratch/E493/step_*.json`,
   the reference JSONs are those of E479's start commit 63ffb9efc, made by E495's scratch `cpu_step.py` (the same measuring; only its docstring, its default step count and the run name differ), kept next to
   these as `_scratch/E493/ref_e479start_step.json` and `ref_e479start_frames.json`; that 63ffb9efc is E479's code is this card's premise (E479's own run commit is not in the object database). The four comparisons,
   run again with the script as revised after the critic's review (it now records the code that ran and fails on other control weights or an empty run), are logged in `_scratch/E493/step_compare.log`). With every new option off the branch gives the batches (7 tensors), the
   frames, the losses (3.354355 / 2.688852 / 3.738466) and all 276 gradients a step bit for bit; the only differences are the two more logged keys per step, `n_nosrc` and `n_noown`
   (task 1's counts: 6 entries), and the clock `info/label_s`, which the compare leaves out. The first 5 batches at bs 8 are equal as well. The script fails on a known difference:
   `--gt-intersections nodes` gives other batches and a loss of 11.17 against 3.35 (602 differences). `--label-cover own` alone gives none on these 6
   frames (the card's own rule: own equals near when every near GT node has a token), so it is no known difference for this script; the stored-frame
   pin of `test_jtoken` is the test of `own`.
   **Task 2 (the fork reading), read 2026-12-21:** `tools/fork_places.py` could not come over unchanged: it calls `lane_tok_data.table_graph` and the form
   `outline_mapnodes`, which went with the archived branch `lane/e484` and are not in `lane_tok_data` now. It was committed byte for byte (c325e718), then the
   few lines it needs were written into the tool (`table_graph(token, form)`: "map" = the stored lane graph, "outline_mapnodes" = the outline form with the
   stored graph's pieces); nothing else changed. It gives E484's reference values of E479.a: mean of the two seeds 0.260 false forks inside the areas
   (reference 0.26), 0.038 of them near an outline-only node (0.04), 0.619 false outside (0.62), 1.159 true outside (1.16); per seed
   0.260 / 0.034 / 0.613 / 1.143 and 0.260 / 0.041 / 0.624 / 1.175 (`_scratch/E493/fork_places_E479a.json`).
   **Task 4 (`probe/intervals.py`), read 2026-12-21:** `--test E479` recomputes E479's stored verdict (arm `a` against `champ`, the score topo F1, boot 2000: the
   pooled and both seeds' interval ends, differences, and the pooled control and variant means): 11 of 11 numbers equal to the last digit (pooled 0.01932405706657514
   [0.01268018631429429, 0.025458574650183904]; seed 0 0.017628042021160306, seed 1 0.021016573552625206), 5.5 minutes on one core (niced, beside E492.tok2_s1's
   training, the machine's one light job). The pair path (the three comparisons of E493's arms, topo F1 and junction F1) is the same `research.judge._compute` through
   `runs_of` / `eval_ids` / `show`; it runs when E493's runs exist (about 6 minutes a metric and pair at boot 2000: 3 pairs x 2 metrics, so about 35 minutes, to be run at the
   judge's time, not beside a training). **Run 2026-12-22, 10:44 to 11:11 (27 minutes, one core, niced, no training beside it): `intervals.json` next to the verdict, read in the Conclusion.**
   **Task 5 (the checks of the TRAIN node counts), read 2026-12-21:** `probe/node_counts.py` (resumable, `--out` in the scratch) read the tables of all 8414 TRAIN frames
   through `TokData.table` (the `map` tables were stored, 0.009 s a frame; the `nodes` tables were built, 0.056 s a frame, 468 s on one core, niced, peak 843 MB: the `_nodes1`
   tables are now warm for D189's timing and the training). Result, `map` against `nodes`: nodes a frame mean 182.2 / 282.8 (+55 %), median 179 / 264, 99th percentile 349 / 574,
   max 490 / 831; frames with more than 285 nodes (where the budget binds at 1.8 tokens per GT node) 6.51 % / **44.65 %**; frames with more than 512 (the token cap) 0.00 % / **4.94 %**;
   links a frame 180.3 / 280.9; long links (chord > 8 m) a frame 11.40 / 2.37 (the nodes on the connectors cut the long links; the frames beyond 512 have 4.21, those up to 285 have 1.11).
   **The card's stop (more than 10 % beyond 512) is not reached: 4.94 %.** Beside it, the VAL figures of this card's own reading (above): nodes a frame 180.5 / 265.2, 7.4 % of the VAL frames beyond 512 (largest 637): the TRAIN frames hold
   more nodes on average (282.8) but fewer frames beyond 512 (4.94 %), with a longer tail (99th percentile 574, largest 831); the stop is defined on TRAIN, and the scored split's 7.4 % is nearer the line (the card's old assumption that TRAIN is alike VAL holds for the mean, not for the tail). What it means for the arms: in the `nodes` form nearly half of the frames have a budget that binds, and one frame
   in twenty holds more GT nodes than the 512 tokens, so about one batch of 8 in three (1 - 0.9506^8 = 33 %) holds a frame whose GT nodes cannot all have a token of their own: the
   smoke's `LabelOverflow` check and task 1's counts `n_nosrc` / `n_noown` must show what that does to the labels, and the owner reads them beside the verdict.
   Script, JSON and log: `probe/node_counts.py`, `<runs>/lane_center/_scratch/E493/node_counts.json`, `nc_full.log`.
   Done since: task 6 (the GPU: D189's timing pair and the smokes, 2026-12-21, read under task 6) and the critic's code review of tasks 2 to 5 and 15355278 (31a1c09f).
8. **Start:** given by the owner (D237) once tasks 1 to 7 are done (the code review, `research check`, the step check, the budget's share, the smoke
   and its `gpu_mb`, the tests and the anchor), from the branch: `research start` and `research judge --write` run from the worktree's
   `autoresearch/` (its snapshot is the branch's HEAD and the verdict commit lands on the branch; after the rebase, `research index` makes
   the generated ledger.csv again); at its turn in D235's order, in a
   slot of the master chat. `research start` on seed 0, then the seeds line [0, 1] and `research start --seeds 1` unless STOP (the card's
   note). E489's runs (compiled, the step in the training) took 3.1 h with predict and evaluate, at 0.54 s a step over the run: 0.46 s before
   its tracer's loss began (steps 0 to 6000), 0.59 to 0.60 s with it; base v2 eager 0.62 s, 3.4 to 3.5 h. `steprule` has no tracer, so about
   2.6 to 2.7 h a run; `nodestep` a few % more (the crossing nodes' label and node-loss work, see Why), about 2.8 h; one training at a time. `base` is stored and not run again. If another card (D235's order puts E495 `train_pull` first) changes
   base v2 before E493 starts, the card is revised before its start: its control and arms are base v2 as E479.a stores it.
   **Seed 0 read 2026-12-21, 21:45 (both arms finished, evaluate ok; the judge run without `--write`, JSON `_scratch/E493/judge_s0.json`; the seed-0 line of a TIE is an indication only):**
   `steprule` topo F1 0.8092 against 0.8017 (+0.0075, interval [+0.0025, +0.0116], TIE inside the 0.01 band, the card's prediction 0.008 hit), junction F1 0.5416 (-0.0075), F1@1.0 0.8886, lanes_found 0.7833, dup_frac 0.0121, vert100_dp 13.61, no guard broken;
   `nodestep` topo F1 0.7992 (-0.0025, TIE), junction F1 **0.3059** (control 0.5491: -0.2432), F1@1.0 0.9020, lanes_found 0.8214, dup_frac 0.0106, vert100_dp 16.93 (+3.92): two guards broken (junction F1 and `vert100_dp`).
   The STOP line (each arm below topo F1 0.7867 or junction F1 0.5291) is not met: `steprule` is above both lines, `nodestep`'s topo F1 is above its line. So the seeds line is [0, 1] (the only change of the card, as written) and `research start --seeds 1` runs the second seeds of both arms.
   Timing in training: `steprule` 0.426 s a step at the end (task 6: 0.411), `nodestep` 0.446 s (0.431); `nodestep_s0`'s log has 4.3 h of wall clock between its last logged steps (about 17:11 to 21:31) after a steady 0.44 - 0.45 s a step: the PC was asleep (the Windows log, read by the master chat: 16:51:58 - 16:53:35 and 17:08:35 - 21:28:20, idle sleep on AC power set to 15 min; the app keeps the PC awake only while a session's turn works, not while a run trains on its own), the run did not slow and lost no steps.

**Budget:** about 11 GPU hours, about 5.5 when STOP ends it after the first seed (18 before D237: four runs of 4.5 h, eager, an
estimate too high: base v2 eager took 3.5 to 3.6 h a run); the code of task 1 is about 100 lines with its tests, tasks 2 to 4 about 150 more.

**Risks:** false links between crossing connectors (read in `fork_places` inside the areas); the rule teaching jumps across tokens the
network's step removes that the head cannot make (read in the label counts and in E491's miss reading); frames at the 512 budget and the
lanes-found guard; dup_frac near its guard; a slower start of B''s node head with 47 % more positive cells; recompiles of the compiled
forward (checked in the smoke); on STOP, Q2 on one seed only.

## What follows
- **The uncertainty half (a card of its own, the owner's choice first).** The sigma chain (`PLAN_sigma_chain.md`) gives every token a lateral
  scale trained by the token anchor (its miss to the nearest GT line of its direction, capped at 2 m) and measures the link curves by a Laplace
  NLL. At beta 0.5, the chain's setting, the gradient on a miss is 1 whatever the scale (`net/loss/laplace.py`): the positions are pulled as
  today, and the scale reaches the graph only through what reads it, for example a wiring term `a_c * l_i + b_c * l_j` (l the centred,
  detached log scale; 4 scalars from 0; `a_c` overlaps the none logit and `b_c` the destination term). Below 0.5 (0 = the plain NLL) a large
  scale loosens the pull on a position, which is the owner's "massive position uncertainty in intersections", at the risk of a scale that buys
  off the miss. Inside a crossing several lines of a direction lie close together, so the anchor may even make the scale smaller there. E459
  `chainb` (the chain without the wiring term, a fine-tune of the chain of stages) gave +0.0004 [-0.0007, +0.0017]. The code it needs: the
  sigma chain inside the one run from random weights (the refusal of `--tok-sigma 1` with `--b-init` lifted, no pixel scale without a B' run,
  a `bhit` kill line in the card since the trainer's relative kills do not run there, `curve_lat` beside `curve` as E459), the scale read
  before the wiring (`read_sigma` runs after `read_wiring` today) in the forward and in `lane_replay`.
- **A reading with E490's cut (delivery only, after the verdict):** `nodestep` with the open-ends cut against E490's `v2cut` (base v2 with the
  cut, junction F1 0.598 / 0.604, HANDOVER's open owner question): the cut removes short open ends, which the new labels may make inside
  crossings.
- **A step that spares the arm heads** (a narrower side radius, or the arm heads protected), the other way out of the fork problem, if the rule's
  jumps fail: the oracle can read a preset before any training.

## Card review
`ar-critic` (cards), first look 2026-12-20: **REVISE** (then with an arm `sig`: the sigma chain and a wiring term): the `sig` arm could not
start in the one-run mode; at beta 0.5 the NLL does not loosen positions; the prediction below the band against a reading that changes the
labels; the oracle left out the close-token step and the budget's real binding; and twelve SHOULD, five trivial. Taken in; the oracle gained
the budget and the step (commit ac43892a). Second look 2026-12-20: **REVISE**: the step's contraction is not what base v2 learns (it trains
without the step), so the oracle's step rows are an upper bound and a lower bound must be on record; the interval of the reading named no
tool; the early stop would leave `sig` unjudged; Q2's bar inside the seed noise; D227's script untracked; E490's cut and the lanes-found guard
not named; the owner's first wish not put to the owner; three numbers on no record; eleven trivial. Taken in: `sig` moved to a card of its
own (What follows), an arm with the step in the training added, no early stop, the oracle gained the dropped-links bound and the table checks
(commit f763ca9b), `probe/intervals.py` and `probe/step_parity.py` planned. Third look 2026-12-20: **REVISE**: the arm with the step in the
training does not teach the upper bound's wiring (today's label code counts a removed node as covered by its remover, so its links lose their
source), and the arm without it is not taught the second arm of a new fork either (successor groups that share their targets, no label across
a removed arm head); the step's own junction cost is E489's 0.017; readings for the mechanism, R6 in the design delta, the merge probe's
numbers without record, and seven trivial. Taken in: the oracle reads both through the label code itself (Anh / Bknh, Anl / Bknl, the counts
beside; commit 0742b30b), which confirmed both; the new label rule (Anc / Bknc reach the upper bound); the arms are now `steprule` and
`nodestep`, the arm with the labels alone is dropped (Why). Fourth look 2026-12-20: **REVISE (minor)**, no MUST: the rule's effect not
visible in the logs (new counts in task 1), the token-budget readings measuring nothing (`nact_mean`, the 285-node share), which arm is put to
the owner on which reading, task 1's path, tests and code review; nine trivial (the kill lines read their step inclusive, `gt_cov` and
`n_valid` lines as E489, names of who removes whom, the oracle's stale names, provenance of the output). Taken in; the reviewer asked for a
look at the diff, not a fifth full look. Diff check of commit 83a1c739, 2026-12-20: **ACCEPT**; its three optional points
(which arm goes to the owner, the design delta's decision line, "mostly" along a lane) taken in. `research check` then stayed at its one expected
error until task 1 put `stage2.label_cover` into `base.json` (since 90c09888 it exits 0).
After D237 (the owner: code it and make its training faster) the card changed: the arms compiled, the labels' double work removed, the
first seed first with STOP, the label rule in a live copy because `lane_tokcache.py` is a hashed evaluator file. This reverses the second
look's "no early stop", whose reason (the `sig` arm left unjudged) is gone. Fifth look 2026-12-20 (of the D237 change): **REVISE**, one MUST:
STOP as first written left a card of seeds [0, 1] at INCOMPLETE, with no verdict and its records outside git; now the card starts with
seed 0 and grows to [0, 1] unless STOP, E489's way. And six SHOULD: E489's pace was 0.54 s (0.46 s before its tracer), not 0.575, and
E483.d_s0 was a disturbed run (11 GPU h, not 13); D189's two timings the same way; compile cited from E475 and named as a difference that
Q1 and Q3 carry; STOP per arm with absolute lines (five SHOULD in all); the pin test decisive (sent to task 1's coding, its cases in
task 1's spec tests); and trivial points (stale lines, the smoke's recompile check,
no fixed run order, `gpu_mb` from the compiled peak). Taken in. Its diff check (e63bad0d): ACCEPT, four optional points taken in, one
answered otherwise: a killed arm's seed 1 still runs (`--arms` for the other arm alone would leave the card INCOMPLETE). Sixth look
2026-12-20 (the changes e63bad0d to 10e520eb, the master chat's test ruling and the note on how many runs): **REVISE**, one MUST: the
+-0.025 is a two-seed number, quoted as one seed's; four SHOULD (task 7's commands named, which mutants wait for the verdict and what a
survivor then does, the pin's stored frames required, task 8 after tasks 1 to 7) and five trivial. Taken in; the reviewer: back to accept
once the MUST is fixed, no further look.
Code review of task 1 (ar-critic code, 28e6c625..90c09888, 2026-12-20): **ACCEPT**, no MUST; two SHOULD (hand mutants on the "nodes"
side, `own` on the stored frames in the pin) and a safer matching (the cover stored in it) went back to the coder; the timing of
`nodestep` on warm tables taken into task 6.

## Conclusion
Read 2026-12-22, 02:55, after both seeds of both arms (`research judge lane_center E493 --write` at 02:45, 22 VAL scenes / 873 frames, paired scene
bootstrap 2000 draws, the control `base` = E479.a's stored seeds 0 and 1; all four runs finished with evaluate ok, no kill line fired; the judge's record is
`verdict.json`, records commit 7d01be27). The judge's line is mechanical (topo F1 only); Q1 to Q3 below are read from its numbers with the card's bars.

**The judge's line.** `steprule` TIE: topo F1 +0.0069 [+0.0022, +0.0114] (0.8086 against 0.8017; seed 0 +0.0075, seed 1 +0.0063), no guard broken, inside the card's
predicted range (topo F1 -0.003 to +0.008). `nodestep` TIE: topo F1 -0.0023 [-0.0143, +0.0086] (0.7994; seed 0 -0.0025, seed 1 -0.0021), **two guards broken**:
junction F1 worse by 0.2442 (guard 0.01) and `vert100_dp` worse by 3.88 (guard 1.0). The judge's prediction line (0.008, meant for `nodestep`) is missed (-0.0023);
for `steprule` it reads hit, a line the card does not read.

| VAL, seeds 0 / 1 | topo F1 | junction F1 | junction P | junction R |
|---|---|---|---|---|
| `base` (E479.a, stored) | 0.8017 / 0.8017 | 0.5491 / 0.5537 | 0.520 / 0.519 | 0.581 / 0.594 |
| `steprule` | 0.8092 / 0.8081 | 0.5416 / 0.5452 | 0.470 / 0.482 | 0.638 / 0.628 |
| `nodestep` | 0.7992 / 0.7997 | **0.3059 / 0.3085** | **0.226 / 0.227** | 0.472 / 0.480 |

Pooled guards, `base` / `steprule` / `nodestep`: junction F1 0.5514 / 0.5434 / 0.3072; F1@1.0 0.8866 / 0.8883 / 0.9016; lanes found 0.7712 / 0.7826 / 0.8219;
dup_frac 0.00865 / 0.01124 / 0.01081; `vert100_dp` 13.04 / 13.54 / 16.92. The two seeds of each arm move the same way in every column above (the junction
collapse of `nodestep` is not a seed draw: -0.2432 on seed 0 and -0.2452 on seed 1).

**Q1 (`nodestep` against `base`): FAILS.** Junction F1 is at or below `base` on both seeds, by 0.24 (the second clause of FAILS; pooled topo F1 is not more than 0.010
below, so the first clause is not met). The card's expected range for `nodestep` (topo F1 +0.005 to +0.015, junction F1 +0.02 to +0.06 over `base`) is missed on both
metrics, and the junction change is of the opposite sign and about four times the range's upper end in size (0.24 against 0.06). The paired intervals (`probe/intervals.py`,
2000 draws over the 22 scenes, 2026-12-22 10:44 to 11:11, `intervals.json`): junction F1 pooled -0.2442 [-0.3026, -0.1793], seed 0 -0.2432 [-0.3008, -0.1812], seed 1 -0.2452
[-0.3063, -0.1777]; topo F1 pooled -0.0023 [-0.0143, +0.0086] (the judge's own numbers, reproduced to the last digit).
**Q3 (`steprule` against `base`): FAILS by the bars as written** (junction F1 at or below `base` on both seeds: -0.0074 and -0.0085; WORKS would need +0.02 on each
seed), beside a topo F1 TIE at +0.0069 (interval [+0.0022, +0.0114]). The junction loss is small and inside its interval: pooled -0.0080 [-0.0243, +0.0075], seed 0 -0.0074
[-0.0311, +0.0139], seed 1 -0.0085 [-0.0257, +0.0096] (about 1.5 times the junction seed spread on record, 0.005). It sits in precision (0.520 to 0.470 / 0.519 to 0.482)
while recall rises (0.581 to 0.638 / 0.594 to 0.628); no guard is broken. So the bars fail it on point estimates only: the evidence is that `steprule` neither gains nor loses
a measurable amount in junction F1, and gains topo F1 +0.007.
**Q2 (`nodestep` against `steprule`): THEY HURT** (both halves of the bar): junction F1 pooled -0.2362 [-0.2891, -0.1788], seed 0 -0.2358 [-0.2853, -0.1811], seed 1 -0.2367
[-0.2972, -0.1753] (the bar: at least 0.02 lower on each seed and the pooled interval below 0); topo F1 pooled -0.0092 [-0.0190, +0.0006], seed 0 -0.0100 [-0.0185, -0.0005],
seed 1 -0.0084 [-0.0203, +0.0026]. The 22-scene warning stands beside every interval here; the junction gap is about ten times the +-0.025 the card quotes for the pooled interval.

**Reads beside the verdict, 2026-12-22, 10:30 to 11:17** (five stored readers, CPU, one at a time; VAL 873 frames; `probe/reads_beside.py` tabulates them from `probe/out/`,
its output is `probe/out/reads_beside.txt`; E479.a's rows of E491's and E490's readers are those readers' own stored outputs, `fork_places` was run on E479.a again). Seeds 0 / 1, `base` (E479.a) / `steprule` / `nodestep`:
- *Where the false forks are* (`tools/fork_places.py`, E484's reading; its E479.a rows reproduce the card's reference 0.260 / 0.260): false forks inside the map's intersection areas
  a frame 0.260 / 0.260, 0.293 / 0.278, **1.920 / 2.065**; outside the areas false 0.613 / 0.624, 0.789 / 0.759, 0.573 / 0.486 and true 1.143 / 1.175, 1.276 / 1.235, 0.838 / 0.859.
  So all of `nodestep`'s extra false forks (+1.66 / +1.81 a frame) are inside the crossings, none outside, and it has fewer true forks outside (-0.30 / -0.32). Of the inside ones 0.426 / 0.483
  (22 to 23 %; E479.a 13 to 16 %) are near an outline-only event node, so E484's stop / exit mechanism is not the main one; this is E483's signature (0.95 inside) at twice its size. This reading counts forks only; the merges are the next bullet.
- *Where the false merges are* (`probe/merge_places.py`, 2026-12-22 11:15, written for this: `fork_places`' reading with predecessors for successors, the same truth, inside test, box and 3 m, the
  same six runs; two checks passed before the merges were read: its fork row equals `fork_places`' stored numbers on all six runs to 1e-9, and the merge reading on the delivered graph and the score GT with every
  link reversed equals the fork numbers exactly, difference 0.0000 a frame; `probe/out/merge_places_E493.json`, `merge_places.txt`). False merges a frame inside the intersection areas: `base` 0.639 / 0.538,
  `steprule` 0.714 / 0.646, **`nodestep` 4.667 / 4.762**; outside the areas: 1.538 / 1.723, 2.226 / 2.145, **2.003 / 1.950**. So `nodestep`'s extra false merges against `base` are +4.03 / +4.22 a frame inside and +0.47 / +0.23
  outside, against `steprule` +3.95 / +4.12 inside and -0.22 / -0.20 outside: the extra false merges lie inside the crossings, as the forks do (together +5.7 / +6.0 a frame inside against `base`, the false junctions
  of E490's count +5.8 / +5.8). Of the inside ones 0.999 / 0.998 (21 %; `base` 16 % / 13 %) are near an outline-only event node. True merges inside the areas rise (0.229 / 0.233 against 0.096 / 0.111) and fall outside
  (1.517 / 1.543 against 1.905 / 1.914).
- *The junction counts* (E491's reader on the same dumps): junctions delivered a frame 5.99 / 6.14, 7.28 / 6.99, **11.20 / 11.33** against 5.36 true; false ones 2.87 / 2.96, 3.85 / 3.62, **8.67 / 8.75**
  (merges 2.08 / 2.17, 2.89 / 2.72, **6.33 / 6.39**; splits 0.76 / 0.76, 0.93 / 0.87, **2.07 / 2.11**); matched 2720 / 2781, 2988 / 2940, 2211 / 2247 of 4681. Of the missed true junctions,
  `nodestep` has 0.57 / 0.55 with a delivered junction 3 to 10 m away (`displaced`; 0.25 / 0.26 for `base`, 0.33 / 0.29 for `steprule`), and only 0.16 / 0.16 with an arm missing (0.40 / 0.44, 0.39 / 0.42);
  the share of misses whose open arm is a connector falls from 0.51 / 0.55 (`steprule` 0.53 / 0.55) to 0.30 / 0.30. The connector arms are covered better, which is what the labels were meant to do,
  and the junction points they give come out displaced and doubled.
- *Whether they are open ends* (E490's diagnostic, `--no-variants`, the structure of every false delivered junction; "stub" = an arm that ends within 12 m, the nearest class to what E490's cut removes,
  not its rule): stubs are 0.45 / 0.46 of `base`'s false junctions, 0.45 / 0.44 of `steprule`'s and **0.42 / 0.41 of `nodestep`'s** (3.66 / 3.56 a frame against 1.30 / 1.36). By kind, false merges are 0.53 / 0.56,
  0.54 / 0.52 and 0.52 / 0.50 stubs, false splits 0.22 / 0.18, 0.15 / 0.19 and **0.14 / 0.13**; the rest of `nodestep`'s false splits are lane to lane (0.41 / 0.43) and bubbles (two arms that meet again,
  **0.39 / 0.39** against 0.21 / 0.24 for `base`), the rest of its merges lane to lane (0.28 / 0.29) and bubbles (0.14 / 0.13). `nodestep`'s stubs are longer: 0.43 / 0.44 of them reach 3 to 12 m (`base` 0.20 / 0.20).
  As an arithmetic ceiling, with no rule and no run: if every false stub were removed and no true junction lost, `nodestep`'s junction F1 would be 0.393 / 0.392 (stored 0.306 / 0.308), `base`'s 0.620 / 0.628 (stored 0.549 / 0.554).
  So `nodestep`'s false junctions are not mostly open ends beside a chain, and the cut of E490 (What follows) could not bring `nodestep` back to `base` even at that ceiling; the reading with it is not
  supported by these numbers as a remedy for this collapse, and was not run.
- *The labels' counts* (stage-2 logs, mean of the 21 rows from step 18000; the arms count `gt_cov` and `n_valid` after the step, `base` before it): `n_nosrc` (links without a source token) 0.000 in all four arm runs, so the
  rule contracts as designed; `n_noown` (GT nodes near a token without a token of their own, contracted over) 26.4 / 26.8 for `nodestep` against 13.7 / 13.7 for `steprule`; `nact_mean` (tokens before the budget's cut)
  456.7 / 454.3 against 343.3 / 334.2 (`base` 326.9 / 330.4; the budget is 512); `gt_cov` 0.877 / 0.880 against 0.915 / 0.914; `n_valid` 291.6 / 286.5 against 229.9 / 224.0; `nll_s` 0.132 / 0.139 against
  0.049 / 0.051; node precision gate 0.727 against 0.935, as the card says by construction (the stored VAL tables have no nodes inside crossings), not a kill line.

**What the numbers say and do not say.** `nodestep` loses on both sides of the junction score: precision falls by more than half (0.52 to 0.23) and recall by about 0.11 (0.58 / 0.59 to 0.47 / 0.48), while its
lanes found rise by 0.05 and F1@1.0 by 0.015 and topo F1 stays flat. Its extra false junctions lie inside the crossings (the card's risk (a), new places for false links between connectors inside a crossing, is
where they are), it delivers three times the false merges and 2.7 times the false splits of `base`, both kinds inside the crossings (merges +4.0 / +4.2 a frame inside, forks +1.7 / +1.8), they are lane-to-lane links and
bubbles as much as open ends, and the true junctions it misses are mostly displaced ones. Not read: why the head wires them (the labels' own pairs on the crossing connectors, the head's flags there), and what the budget
(456 of 512 tokens before the cut) takes. The step in the
training with the new rule alone (`steprule`) stays inside its predicted range and costs about 0.008 junction F1 (inside its interval) for +0.007 topo F1: a tie that shows no gain over `base`.

**Put to the owner (fixed by the card):** no change of the labels (Q2 THEY HURT, both halves of its bar met); nothing for `steprule` (Q3 does not reach WORKS). The next step is the owner's. From the card's
"What follows": the uncertainty half stays the owner's choice first; the open-ends cut on `nodestep` is not supported by the reads above; the step that spares the arm heads was not tried, and its premise (the rule's jumps failing) is not shown by
`steprule`, which ties.

**Where the scratch files went (2026-12-22).** The scratch files this card cites as `_scratch/E493/<name>` are byte copies in `probe/scratch_copies/<name>` (27 files, 1.1 MB: the node counts, E479's
start-commit references `ref_e479start_*.json`, the four step JSONs and `step_compare.log`, the timing JSONs and `t6_*` logs, the test logs, `judge_s0.json`, the fork readings of E479.a and E483.d, `fork_E483d.log`;
sha256 checked against the scratch by the `ar-critic` delete review, verdict GO after these copies). The rest of the scratch (89 files, 108 MB: the E491 and E490 readers' per-junction row pickles, which the commands in
`probe/reads_beside.py` regenerate in about two minutes a run; seven copies of E479.a's start weights, identical to the kept run folders'; the smokes' run-like folders and small logs; the readers' JSONs, equal to
`probe/out/`) goes with `research rm`. A later `step_parity.py --compare` names the copied `ref_e479start_*.json` by path (it takes both paths as arguments).

The `parity-e479` worktree (E479's start commit 63ffb9efc, an ancestor of `main`, the step parity's checkout) was clean and is removed with `git worktree remove` (no force); a later compare recreates it
from the commit.

**Merge (2026-12-24, D176).** E493 lost, so none of its code entered `main`: `--label-cover`, `--gt-intersections nodes`, the live copy `lane_live_data.label_frame_live` with `contracted`, the log's
`n_nosrc` / `n_noown` and their tests were restored to `main`'s bytes before the merge. With them went the one-matching-a-frame speed-up of the label step (D237; 0.098 -> 0.067 s a batch of 8 on one CPU
thread, mostly hidden behind the GPU). `tools/fork_places.py` stays (a reading this card uses). The code is in `main`'s history and at the tags `lane_center/E493` (the snapshot the runs used) and
`archive/lane/open-ends-pre-rebase` (the branch before the rebase, where the commit ids cited before it still resolve). Probes here that call the removed code run from one of those tags only. This card
now cites the commits by their ids after the rebase.

**Logs (D247, 2026-12-28).** The `.log` outputs that were below `probe/` are out of git: 14 files, unchanged and under the same names, in
`<runs>/lane_center/_kept/E493/`.
