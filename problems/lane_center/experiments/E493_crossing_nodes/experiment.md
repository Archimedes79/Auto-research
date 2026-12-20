# E493 nodes inside crossings: the lane labels keep the nodes on the connectors through an intersection

The card is the json block below: `research check lane_center E493` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Written on the owner's word** in the chat "Experiment III Bottom-up detection algorithm" on 2026-12-20: "do it", to the proposal to run a
CPU oracle first and then draft a training card for the owner's question "So maybe try a training to get nodes, but reflect a massive postion
uncertainty in intersections and prefering connections between nodes with low lat uncertainty?". The oracle ran on 2026-12-20 (task 0
below). This card tests the first half, the nodes inside crossings; the uncertainty half is a card of its own after this one (What follows),
because how the scale should act is the owner's choice. **Not coded, not started:** the coding step and the start are the owner's words.

```json card
{
 "id": "E493",
 "title": "nodes inside crossings: the lane labels keep the nodes on the connectors through an intersection",
 "question": "on VAL (stored score GT, the soft layers delivered): is base v2 (E479 `a`) trained on lane labels whose node table keeps the nodes on the connectors inside an intersection (the table's suppression of those points lifted in the training loaders only; the score GT and the evaluator unchanged) better than base v2 in topo F1, and does junction F1 rise; and does it matter whether the close-token step is in the training (`token_nms`) or only at the delivery (`deliver_nms`, as base v2)?",
 "hypothesis": "Today's node table gives no node on a connector inside an intersection, so every way through a crossing is one long link from edge to edge: 8.9 long links a frame on VAL, 2.0 without the suppression. E491's diagnostic: of the misses with an arm missing (3269 of 7914), 91 % (one arm) and 100 % (more arms) have a connector as the open arm, and at 61 % of all missed junctions the head proposes the missing link at no probability of 0.05 or more. The labels are not the ceiling: the GT itself, read out as the network is, scores topo F1 0.9675 and junction F1 0.9535 (recall 0.911) with today's table and 0.9842 / 0.9896 (recall 0.980) with nodes inside crossings (+0.0167 [0.013, 0.021] and +0.036 [0.029, 0.045], paired scene bootstrap, 873 frames); dup_frac +0.0037 and vertices +0.17 a 100 m stay inside the guards. With the 512-token budget and the close-token step in front, and a head that wires across a removed token as the labels do over a GT node without a token, the ceiling gain is +0.0143 [0.009, 0.021] topo F1 and +0.0405 [0.030, 0.051] junction F1. The fork stays at the stored split event at the crossing's edge; each arm becomes a chain of short links from it instead of one long jump. The network turns part of this into a gain: `nodes` topo F1 +0.005 to +0.015 and junction F1 +0.02 to +0.05 over base v2. Against it: (a) E483 (labels changed inside intersections, outline form) tied in topo F1 and lost 0.188 junction F1, which E484 traced to the outline labels' stop / exit nodes inside the areas (false forks inside 0.95 a frame against 0.26); here the event nodes and their flags stay the stored ones (873 of 873 frames) and plain nodes are added (2.2 % of today's plain nodes lose their cell to a connector point), but connectors that cross or run side by side inside a crossing are new places for false links (28 % of the 2 m crossing cells are passed by two or more connectors, E491). (b) The close-token step removes 22 % of the arms' first nodes in the new tables against 7 % today (two connectors that leave one lane run side by side); base v2 is trained without the step and only delivers with it, so its labels never contract over a token the step removes. A head that drops those links instead of wiring across them is the lower bound (Bknd - And: topo F1 -0.108 [-0.124, -0.086], junction F1 -0.138); on today's labels that bound predicts a collapse base v2 does not show (it gains 0.021 topo F1 and 0.158 junction F1 from the step), so today's head does wire across removed tokens along a lane, but the parallel arm head is new. `nodestep` trains with the step in the forward (E489's `step` form), where the labels are made after the step and the upper bound is the label rule: expected at least as good as `nodes` in junction F1 if (b) bites, else within 0.01 of it (E489 on the stored labels with the tracer: topo F1 +0.007 / +0.001, junction F1 -0.006 / -0.016 against base v2). (c) The network makes about 1.8 x as many valid tokens as GT nodes, so the 512 budget binds in more frames than the GT's 7.4 %; at the ceiling the budget takes 0.016 lanes found (Bk - B), so lanes found (guard 0.01) is the guard at risk. Refuted: `nodes` pooled topo F1 more than 0.010 below `base`, or junction F1 at or below `base` on both seeds.",
 "prediction": 0.008,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "base": {"from": "E479.a", "note": "the control: base v2 as stored (the champion's recipe plus node_d 128, head_d 128, head_ffn 256, ctx_append 4,8; the close-token step at the delivery), trained at ab543da3; D227's CPU step checks that the start commit gives its step bit for bit"},
  "nodes": {"set": {"gt_intersections": "nodes", "stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap"}, "gpu_mb": {"stage2": 10600, "predict": 2000}},
            "note": "base v2's settings plus the lane labels with nodes on the connectors inside intersections (`gt_intersections` nodes, new); the close-token step at the delivery as base v2; eager"},
  "nodestep": {"set": {"gt_intersections": "nodes", "stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "token_nms": "dir14", "deliver_nms": null, "deliver_layers": "skipgap"}, "gpu_mb": {"stage2": 10600, "predict": 2000}},
                 "note": "`nodes` with the close-token step in the training's forward instead of only at the delivery (E489 `step`'s form, without the tracer): the labels are made on the tokens after the step; eager"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.35}, {"metric": "curve", "after_step": 12000, "above": 0.65}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.6}],
 "note": "Only the training labels change (and, in `nodestep`, where the close-token step acts), the score GT (graph_gt_val.pkl) and the evaluator do not; TEST is not touched. The node PRECISION gate is not a kill line: it reads the stored VAL tables, against which the nodes inside crossings are extra by construction. In the one-run mode the trainer's relative kills (B_RISE, COV_DROP, NACT_RISE, H_RISE) do not run, hence the card's lines (a line fires on one logged row; base v2's worst rows after those steps: nll_s 0.191, curve 0.422, gate_node_rec_2m 0.911). All four runs before the verdict, in the order `research start` gives (nodes s0, nodestep s0, nodes s1, nodestep s1); no early stop. READING, written before the numbers, from the runs' records. Intervals: the judge's own paired scene bootstrap (`research.judge._compute`, 2000 draws, on the per-scene counts evaluate stored) for `graph.topo_F1` and `graph.junction_F1` and any pair of arms, called by `probe/intervals.py` (task 4). Q1 (`nodes` against `base`): WORKS = pooled topo F1 at least +0.005 AND junction F1 at least +0.02 on each seed AND the 2.5 % bound of the pooled junction F1 gain above 0 AND no guard broken; FAILS = pooled topo F1 more than 0.010 below `base` OR junction F1 at or below `base` on both seeds; otherwise UNCLEAR. Q2 (`nodestep`): its line against `base` is read with Q1's bars; against `nodes` (paired): STEP IN TRAINING HELPS = junction F1 at least +0.02 on each seed AND the pooled interval above 0; HURTS = junction F1 at least 0.02 lower on each seed AND the pooled interval below 0; otherwise NO DIFFERENCE. The judge says TIE at the predicted gain (band 0.010): the labels change only by the owner's decision on a WORKS (D228's take-over rule, `tools/take_over.py`: TIE or better and no guard broken, is the mechanical part of it). Beside the verdict: false fork points a frame inside the map's intersection areas (`tools/fork_places.py`, E484's reading), junction P / R, valid tokens a frame (the runs' stage-2 logs, `n_valid`) and the share of VAL frames with 512 valid tokens (each run's `token_val_live.pkl`)."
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
network's prediction is read out (`lane_ptok_data.to_pred`, asserted in `lane_readout.py`); G is the GT's own polylines. Two steps of the
network are put in front of the read-out with a stated existence order (the nearer node the stronger: the network's existence falls with
range; the oracle has none of its own): Bk keeps the 512 strongest nodes (the token budget, R5) and contracts the links over the dropped ones
by the labels' own rule (`lane_tok_data.sub_table`: the labels contract over a GT node no token covers, which is what the budget makes);
An / Bkn then apply the delivery's close-token step of base v2 (`deliver_nms` dir14, `qthin.soft_nms`, before the head: a token within 1.4 m
of a stronger token of its direction is removed unless it is a split or merge token) and contract over the removed tokens too (a head that
wires across them, the upper bound); And / Bknd drop the links of the removed tokens instead (a head that does not, the lower bound). The split
and merge protection uses the GT's flags of exactly 0 or 1, optimistic against the network's probabilities. Output:
`experiments/E491_missed_junctions/probe/out/crossing_oracle_val.json`.

| VAL, 873 frames | topo F1 | topo P / R | junction F1 | junction R | F1@1.0 | lanes found | dup_frac | vert / 100 m | nodes a frame | long links a frame |
|---|---|---|---|---|---|---|---|---|---|---|
| A, today's labels | 0.9675 | 0.9752 / 0.9599 | 0.9535 | 0.9111 | 0.9957 | 0.9854 | 0.0046 | 10.10 | 180.5 | 8.9 |
| B, nodes inside crossings | 0.9842 | 0.9864 / 0.9821 | 0.9896 | 0.9795 | 0.9999 | 0.9998 | 0.0083 | 10.27 | 265.2 | 2.0 |
| Bk, B with the 512 budget | 0.9805 | 0.9867 / 0.9743 | 0.9882 | 0.9767 | 0.9966 | 0.9838 | 0.0090 | 10.33 | at most 512 | |
| An, A after the step, contracted | 0.9652 | 0.9743 / 0.9563 | 0.9431 | 0.8923 | 0.9947 | 0.9812 | 0.0043 | 10.04 | | |
| Bkn, Bk after the step, contracted | 0.9795 | 0.9865 / 0.9726 | 0.9836 | 0.9677 | 0.9964 | 0.9820 | 0.0089 | 10.29 | | |
| And, A after the step, dropped | 0.8068 | 0.9691 / 0.6910 | 0.8251 | 0.7022 | 0.9794 | 0.9281 | 0.0175 | 13.65 | | |
| Bknd, Bk after the step, dropped | 0.6991 | 0.9654 / 0.5479 | 0.6873 | 0.5236 | 0.9765 | 0.9182 | 0.0131 | 15.94 | | |
| G, the GT's polylines | 0.9852 | 0.9869 / 0.9835 | 0.9995 | 0.9996 | 1.0000 | 1.0000 | 0.0064 | 10.33 | | |

B - A, paired scene bootstrap (200 draws), 2.5 / 97.5 %: topo F1 +0.0167 [+0.0127, +0.0209], junction F1 +0.0361 [+0.0289, +0.0452] (precision
1.000 in both), F1@1.0 +0.0042, lanes found +0.0144, dup_frac +0.0037 [+0.0011, +0.0076] (guard 0.01), vertices +0.17 [+0.08, +0.30] a 100 m
(guard 1.0). B closes 94 % of A's topo gap to the GT's polylines and 78 % of its junction gap. With the budget and the step, upper bound
(Bkn - An): topo F1 +0.0143 [+0.0094, +0.0207], junction F1 +0.0405 [+0.0299, +0.0514], F1@1.0 +0.0017, lanes found +0.0007 [-0.0159,
+0.0161], dup_frac +0.0046, vertices +0.26 a 100 m. The budget costs B 0.0038 topo F1 and 0.016 lanes found (Bk - B), all of it in the 7.4 % of
frames above 512. The close-token step removes 8.9 % of A's nodes and 10.8 % of Bk's, and of the arms' first nodes (a successor of a split
node, a predecessor of a merge node) 6.8 % in A (540 of 7967) against 22.2 % in Bk (2285 of 10283). Contracted over, it costs A 0.0104 junction
F1 and Bk 0.0046 (An - A, Bkn - Bk). Dropped instead (the lower bound), the step
costs A 0.161 topo F1 and 0.128 junction F1 (And - A) and Bk 0.281 / 0.301 (Bknd - Bk), and B's gain turns into a loss: Bknd - And topo F1
-0.1077 [-0.1238, -0.0859], junction F1 -0.1377 [-0.1742, -0.1090]. Base v2 is delivered with the step and gains from it (0.021 topo F1, 0.158
junction F1, commit e082de4d), so on today's labels the network is far from the lower bound: its head wires across the tokens the step removes,
which are mostly its own duplicates and neighbours along a lane. The table checks: the event nodes and their flags of the two tables are the same in 873
of 873 frames; 2.2 % of today's plain nodes (2976 of 136274) are no node of the lifted table (their cell went to a connector point).

A read-out effect found on the way: with one section per GT piece (`oracle_prediction` as it is, Ap / Bp in the output), a link between two
sections is a piece of its own, so the two connectors that leave one lane are no siblings in the delivered graph and their parallel start counts
as a duplicate (Bp - Ap dup_frac +0.031, vertices +2.2). The network's prediction has every node in section 0 and does not have this effect; a
change of how sections are predicted would have to look at it again.

**The cost in tokens.** Nodes a frame 180 -> 265 (largest 637); 7.4 % of the VAL frames hold more than 512 GT nodes, the token budget of R5.
On the stored labels base v2 makes 1.7 to 1.9 valid tokens per GT node (E479.a `n_valid` 312 to 351 from step 12000; E483's outline labels,
about 25 % more nodes, 361 to 392), so with 47 % more GT nodes the budget binds in more frames than 7.4 %, and the top-K cuts by existence,
perhaps the crossing nodes first: Bk is optimistic. The budget stays 512 here; a budget above 512 is a card of its own (R5; E383 measured the
other direction, K 384). The head's time does not change with the labels (it always runs on 512 tokens).

**Why `nodestep`.** The step's place is the one thing the oracle cannot settle: with today's labels base v2's head wires across tokens the
step removes along a lane (else the step would cost it, and it gains from it), but the new tables put the removed token beside the kept one,
across the arms of a fork, a geometry today's labels rarely make (6.8 % of the arm heads against 22.2 %). Training with the step in the forward
makes the labels on the tokens after the step (the labels follow the live tokens), so the head is taught exactly the upper bound's wiring. E489
ran this form on the stored labels (with the tracer): topo F1 +0.0071 / +0.0010 and junction F1 -0.0060 / -0.0158 against base v2; so
`nodestep` against `base` mixes the labels with a step that alone costs about 0.011 junction F1, and Q2's main reading is `nodestep`
against `nodes`.

**Related, on `main`:** `PLAN_bottom_up.md` (the chat "Bottom up lane center graph generation") plans an entry / exit test whose `clean`
form is E493's `nodes` labels without the stop / exit class and points, as a card of its own with `E493.nodes` as its control; the switch of
task 1 is built so that such a form can extend it. Its merge probe (commit e082de4d): base v2 delivered without the close-token step loses
0.021 topo F1 and 0.158 junction F1.

## Design delta
- R11 (ground truth) gains: "the lane labels' node table keeps the nodes on the connectors inside an intersection (`gt_intersections`
  nodes); the score GT keeps today's table". The stored labels stay unless the owner decides for `nodes` (or `nodestep`) on a WORKS, as
  HANDOVER says since E483 / E484.
- `nodestep` only: module 3b (close tokens) acts in the training's forward (`token_nms`) instead of only at the delivery, as E489 `step`.
- Unchanged: R1 (no rule step is added), R5 (K 512), R14 (the positions are trained across the GT line only), the evaluator.

## Plan
1. **Code (default off), `gt_intersections` "nodes":** `net/prep/lane_tok_data.py` (`INTERSECTIONS`, `lane_graph`: the stored lane graph with
   `in_intersection` false on every segment, a copy; the joint splits only, no refined table, as "outline"; written so that a further form can
   build on it), its table cache in a folder of its own (`_nodes1`); `net/prep/lane_live_data.py` (the tables; the pixel targets and centre
   lines do not read `in_intersection`, so they stay the stored ones, which a test states); `training/train/jlive_train.py`
   (`--gt-intersections` choices, its log line, its asserts), `training/train/lane_train.py` (`gt_intersections`: the one run only, as
   outline). The VAL gate keeps reading the stored VAL tables. Spec tests: a toy graph with a connector inside an intersection gives nodes and
   short links along it in "nodes" and one long link in "map", the event nodes and their flags the same in both; the cache folder names
   differ; the score GT and `qgraph_eval.LaneRef` read the stored tables whatever the training form; "nodes" with `token_nms` builds; mutants
   for each.
2. **The fork reading:** `tools/fork_places.py` is on the tag `archive/lane/e484` only (commit 9c7d2a2a0); it comes over unchanged and gives
   E484's reference values for E479.a again.
3. **D227's CPU step:** E486's `temp/e486_parity/step.py` is git-ignored and hard-codes the champion; a tracked copy
   `experiments/E493_crossing_nodes/probe/step_parity.py` for E479.a_s0's weights and base v2's args (8 TRAIN frames, float32, every new
   option off) gives E479's code's loss, logged numbers and gradients bit for bit on the start commit.
4. **`probe/intervals.py`:** calls `research.judge._compute` in the snapshot's environment (cwd `<code>/problems/lane_center`, as E459 did)
   for `graph.topo_F1` and `graph.junction_F1` on the pairs `nodes`-`base`, `nodestep`-`base`, `nodestep`-`nodes`, per seed and pooled,
   and writes them next to the verdict; tested on a stored pair, where it must give the judge's stored topo F1 interval.
5. **Checks before the start (CPU):** the share of TRAIN frames with more than 512 nodes in the "nodes" tables and their long links a frame
   (a stop for the owner above 10 %).
6. **Smoke (GPU, when it is free):** 300 steps of `nodes` and `nodestep`, seed 0: no LabelOverflow, a valid token within the trainer's first
   steps, no non-finite loss, the memory under 10600 MB.
7. **Tests:** `research tests lane_center` (the jlive_train mutant stamp is redone: any `.py` change below the problem voids it, 1.5 to 2
   hours), `--all` before the merge into `main`, not beside a training.
8. **Start:** the owner's word. Four runs of about 4.5 GPU hours each (base v2 eager; E477: 7 GPU hours for two runs of the champion), one
   training at a time, after the runs other chats hold on the GPU. `base` is stored and not run again.

**Budget:** about 18 GPU hours; the code of task 1 is about 60 lines with its tests, tasks 2 to 4 about 150 more.

**Risks:** false links between crossing connectors (read in `fork_places` inside the areas); the arm heads the close-token step removes
(`nodestep` and the follow-up reading); frames at the 512 budget and the lanes-found guard; a slower start of B''s node head with 47 % more
positive cells.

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
- **A reading with E490's cut (delivery only, after the verdict):** `nodes` with the open-ends cut against E490's `v2cut` (base v2 with the
  cut, junction F1 0.598 / 0.604, HANDOVER's open owner question): the cut removes short open ends, which the new labels may make inside
  crossings.
- **On a CUT or TIE of both arms:** a delivery-only reading of `nodes` without the close-token step (E480's `nonms` form) against base v2
  read the same way splits the labels' effect from the step's.

## Card review
`ar-critic` (cards), first look 2026-12-20: **REVISE** (then with an arm `sig`: the sigma chain and a wiring term): the `sig` arm could not
start in the one-run mode; at beta 0.5 the NLL does not loosen positions; the prediction below the band against a reading that changes the
labels; the oracle left out the close-token step and the budget's real binding; and twelve SHOULD, five trivial. Taken in; the oracle gained
the budget and the step (commit 0c5f1687). Second look 2026-12-20: **REVISE**: the step's contraction is not what base v2 learns (it trains
without the step), so the oracle's step rows are an upper bound and a lower bound must be on record; the interval of the reading named no
tool; the early stop would leave `sig` unjudged; Q2's bar inside the seed noise; D227's script untracked; E490's cut and the lanes-found guard
not named; the owner's first wish not put to the owner; three numbers on no record; eleven trivial. Taken in: `sig` moved to a card of its
own (What follows), `nodestep` added for the step's place, no early stop, the oracle gained the dropped-links bound and the table checks
(commit 0fc1080d), `probe/intervals.py` and `probe/step_parity.py` planned.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
