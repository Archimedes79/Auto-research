# E493 nodes inside crossings: the lane labels keep the nodes on the connectors through an intersection, with a learned lateral scale

The card is the json block below: `research check lane_center E493` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Written on the owner's word** in the chat "Experiment III Bottom-up detection algorithm" on 2026-12-20: "do it", to the proposal to run a
CPU oracle first and then draft a training card for the owner's question "So maybe try a training to get nodes, but reflect a massive postion
uncertainty in intersections and prefering connections between nodes with low lat uncertainty?". The oracle ran on 2026-12-20 (task 0
below). **Not coded, not started:** the coding step and the start are the owner's words.

```json card
{
 "id": "E493",
 "title": "nodes inside crossings: the lane labels keep the nodes on the connectors through an intersection, with a learned lateral scale",
 "question": "on VAL (stored score GT, the soft layers delivered): (1) is base v2 (E479 `a`) trained on lane labels whose node table keeps the nodes on the connectors inside an intersection (the table's suppression of those points lifted in the training loaders only; the score GT and the evaluator unchanged) better than base v2 in topo F1, and does junction F1 rise? (2) Does a learned lateral scale per token (the sigma chain's tok_sigma with the Laplace NLL of the link curves and the token anchor) with a learned preference of the wiring for tokens of small scale add to (1)?",
 "hypothesis": "(1) Today's node table gives no node on a connector inside an intersection, so every way through a crossing is one long link from edge to edge: 8.9 long links a frame on VAL, 2.0 without the suppression. E491's diagnostic: 91 to 100 % of the missing arms at missed junctions are such long links, and for 61 % of the missed junctions the head proposes the arm at no probability of 0.05 or more. The labels are not the ceiling: the GT itself, read out as the network is, scores topo F1 0.9675 and junction F1 0.9535 (recall 0.911) with today's table and 0.9842 / 0.9896 (recall 0.980) with nodes inside crossings (+0.0167 [0.013, 0.021] and +0.036 [0.029, 0.045], paired scene bootstrap, 873 frames); dup_frac +0.0037 and vertices +0.17 a 100 m stay inside the guards. The network turns part of this into a gain: short links along a connector are learned like any other lane, the fork moves to where the connectors part. Expected: topo F1 +0.005 to +0.015, junction F1 +0.02 to +0.05. Against it: E483 (labels changed inside intersections, outline form) tied in topo F1 and lost 0.188 junction F1, and E484 traced that to the outline labels' stop / exit nodes inside the areas (false forks inside 0.95 a frame against 0.26); here the event nodes stay the stored ones and only plain nodes are added, but connectors that cross or run side by side inside a crossing are new places for false links (28 % of the 2 m crossing cells are passed by two or more connectors and keep one node), and with the 512-token budget the ceiling gain is +0.0130 topo F1 and +0.035 junction F1, while lanes found loses its gain (-0.0016 against today's labels). (2) Without nodes inside crossings the sigma chain tied (E459 `chaina`, topo F1 -0.0004); inside crossings the scale has a place to be large, and the NLL then weakens the pull on the positions there. The wiring preference adds 4 learned scalars from 0; the head's destination term already learns a per-target bias from the same features, so a small effect is expected: topo F1 0.000 to +0.005 over (1). Refuted for (1): `nodes` pooled topo F1 more than 0.010 below `base`, or junction F1 not higher on both seeds.",
 "prediction": 0.008,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "base": {"from": "E479.a", "note": "the control: base v2 as stored (the champion's recipe plus node_d 128, head_d 128, head_ffn 256, ctx_append 4,8)"},
  "nodes": {"set": {"gt_intersections": "nodes", "stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap"}, "gpu_mb": {"stage2": 10600, "predict": 2000}},
            "note": "base v2's settings plus the lane labels with nodes on the connectors inside intersections (`gt_intersections` nodes, new); eager"},
  "sig": {"set": {"gt_intersections": "nodes", "stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap", "tok_sigma": 1, "nll": 1, "nll_beta": 0.5, "anchor_weight": 0.3, "sigma_wire": 1}, "gpu_mb": {"stage2": 10600, "predict": 2000}},
          "note": "`nodes` plus the learned lateral scale (tok_sigma, the Laplace NLL of the link curves, the token anchor at 0.3: E459 `chaina` without the fusion) and the wiring's learned preference for tokens of small scale (`sigma_wire`, new, 4 scalars from 0); read against `nodes`"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}],
 "note": "Only the training labels change, the score GT and the evaluator do not; TEST is not touched. The node PRECISION gate is not a kill line: it reads the stored VAL tables, against which the nodes inside crossings are extra by construction. READING, written before the numbers, from the runs' records. Q1 (`nodes` against `base`): WORKS = pooled topo F1 at least +0.005 AND junction F1 at least +0.02 on each seed AND no guard broken; FAILS = pooled topo F1 more than 0.010 below `base` OR junction F1 not higher on both seeds; otherwise UNCLEAR. Q2 (`sig` against `nodes`, pooled over both seeds, paired by frame): ADDS = topo F1 at least +0.005 AND junction F1 not more than 0.01 lower; NOTHING = topo F1 within 0.005; HURTS = topo F1 more than 0.005 lower. Q2 side check (the scale says what the owner asked for): the median scale of the kept tokens whose nearest lane GT point is a connector point inside an intersection, against the others, on VAL; read as SEEN when it is at least 1.5 x the others' on both seeds. Beside the verdict: false fork points a frame inside the map's intersection areas (`tools/fork_places.py`, E484's reading), junction P / R, the token count a frame and the share of frames at the 512 budget, the learned scalars of `sigma_wire` at the end."
}
```

## Why

**Where the junctions are lost (E491, 2026-12-19).** On VAL the champion and base v2 miss 41 to 43 % of the GT junctions, 58 % of them splits.
It is neither the view nor the paint: the surroundings of missed junctions are seen and painted as often as those of found ones, and a node of
the network lies within 3 m of 99.9 % of them. The missing arm is almost always a long link through a crossing (91 % / 100 % of the
arm-missing causes): the node table of the labels (`GtGenerator/sparse_gt.py`, the rule "points of connector segments inside an intersection
give no node") puts no node inside a crossing, so every way through it is one jump from edge to edge, and at a fork the second jump stays weak
(61 % of the missed junctions have no candidate of 0.05 or more for it). E491's card repairs this after the fact with a flag-led rule; the owner
does not want a rule step (R1) and asked for the labels instead: nodes from the 2 m grid, pulled across onto the lane centre (R14), inside the
crossings too, with "a massive position uncertainty in intersections" and a preference for "connections between nodes with low lat
uncertainty".

**Task 0, the oracle (done, 2026-12-20, CPU, VAL 873 frames / 22 scenes).** `experiments/E491_missed_junctions/probe/crossing_oracle.py`
scores the lane GT itself as a prediction (`qformat.oracle_prediction`, read out by `qgraph_eval.readout` and scored by `graph_counts`, as the
token read-outs are), once with today's node table (A) and once with `in_intersection` cleared on every segment before the table (B), every node
in section 0 as the network's prediction is read out (`lane_ptok_data.to_pred`); G is the GT's own polylines. Output:
`experiments/E491_missed_junctions/probe/out/crossing_oracle_val.json`.

| VAL, 873 frames | topo F1 | topo P / R | junction F1 | junction R | F1@1.0 | lanes found | dup_frac | vert / 100 m | nodes a frame | long links a frame |
|---|---|---|---|---|---|---|---|---|---|---|
| A, today's labels | 0.9675 | 0.9752 / 0.9599 | 0.9535 | 0.9111 | 0.9957 | 0.9854 | 0.0046 | 10.10 | 180.5 | 8.9 |
| B, nodes inside crossings | 0.9842 | 0.9864 / 0.9821 | 0.9896 | 0.9795 | 0.9999 | 0.9998 | 0.0083 | 10.27 | 265.2 | 2.0 |
| Bk, B with at most 512 nodes | 0.9805 | 0.9867 / 0.9743 | 0.9882 | 0.9767 | 0.9966 | 0.9838 | 0.0090 | 10.33 | at most 512 | |
| G, the GT's polylines | 0.9852 | 0.9869 / 0.9835 | 0.9995 | 0.9996 | 1.0000 | 1.0000 | 0.0064 | 10.33 | | |

B - A, paired scene bootstrap (200 draws), 2.5 / 97.5 %: topo F1 +0.0167 [+0.0127, +0.0209], junction F1 +0.0361 [+0.0289, +0.0452] (precision
1.000 in both), F1@1.0 +0.0042, lanes found +0.0144, dup_frac +0.0037 [+0.0011, +0.0076] (guard 0.01), vertices +0.17 [+0.08, +0.30] a 100 m
(guard 1.0). B closes 94 % of A's topo gap to the GT's polylines and 78 % of its junction gap. Bk - A (the
512 budget of R5, the nearest 512 nodes of a frame kept as a stand-in for the network's top-K, which falls with range): topo F1 +0.0130
[+0.0084, +0.0189], junction F1 +0.0347 [+0.0265, +0.0438], F1@1.0 +0.0009, lanes found -0.0016 [-0.0175, +0.0127], dup_frac +0.0044,
vertices +0.23 a 100 m. The budget costs B 0.0038 topo F1 and 0.016 lanes found (Bk - B), all of it in the 7.4 % of frames above 512.

A read-out effect found on the way: with one section per GT piece (`oracle_prediction` as it is, Ap / Bp in the output), a link between two
sections is a piece of its own, so the two connectors that leave one lane are no siblings in the delivered graph and their parallel start counts
as a duplicate (Bp - Ap dup_frac +0.031, vertices +2.2). The network's prediction has every node in section 0 and does not have this effect; a
change of how sections are predicted would have to look at it again.

**The cost in tokens.** Nodes a frame 180 -> 265 (largest 637); 7.4 % of the VAL frames hold more than 512 GT nodes, the token budget of R5.
The budget stays 512 here: at the ceiling it costs a quarter of the topo gain and the whole gain in lanes found (Bk above); a budget above 512 is
a card of its own (R5; E383 measured the other direction, K 384). The head's time does not change with the labels (it always runs on 512
tokens); B''s node head marks more cells.

**What the scale does (arm `sig`).** The sigma chain (`PLAN_sigma_chain.md`) gives every token a scale across its lane line, 0.1 to 4 m
(`jtoken.read_sigma`), trains it by the token anchor (each kept token's lateral miss as a Laplace NLL against its own scale; the scale trains,
the position does not) and measures the link curves by the Laplace NLL with the scale of the curve (`curves.curve_loss` sigma=): a token that
reports a large scale gets a weaker pull on its position. E459 tied with it on labels without nodes inside crossings (`chaina` - `ctrl2` topo F1
-0.0004); its toy showed the scale growing in an ambiguous region (3.2 m inside against 1.25 m outside). The new part, `sigma_wire`: the wiring
logit of a candidate link i -> j of class c (short, long) gets `a_c * l_i + b_c * l_j`, l = the log of the token's scale over the common scale,
detached (the scale learns from the position losses only, the wiring only reads it), a_c, b_c learned from 0 (at the start the arm is the sigma
chain). The none slot gets no term, so `a_c` moves the balance between a link and none for an uncertain source and `b_c` the choice among
targets. The fusion of E459 (`fuse`, positions moved toward the more certain neighbour at the delivery) is left out: it is a delivery step and
added 0.4 vertices a 100 m there.

## Design delta
- R11 (ground truth) gains: "the lane labels' node table keeps the nodes on the connectors inside an intersection (`gt_intersections`
  nodes); the score GT keeps today's table". On a TIE or a CUT the stored labels stay, as HANDOVER says since E483 / E484.
- Module 4 (token head) gains, for `sig` only: "with the sigma chain, the wiring reads each token's scale (`sigma_wire`)".
- Unchanged: R1 (no rule step is added), R5 (K 512), R14 (the positions are still trained across the GT line only), the evaluator.

## Plan
1. **Code (default off), `gt_intersections` "nodes":** `net/prep/lane_tok_data.py` (`INTERSECTIONS`, `lane_graph`: the stored lane graph with
   `in_intersection` false on every segment, a copy; the joint splits only, no refined table, as "outline"), its table cache in a folder of its
   own (`_nodes1`); `net/prep/lane_live_data.py` (the tables and, where pixels or lines are asked for, their targets from the same graph: the
   pixel targets do not read `in_intersection`, so they stay the stored ones, which the test states); `training/train/jlive_train.py`
   (`--gt-intersections` choices, its log line, its asserts), `training/train/lane_train.py` (`gt_intersections`: the one run only, as
   outline). The VAL gate keeps reading the stored VAL tables. Spec tests: a toy graph with a connector inside an intersection gives nodes and
   short links along it in "nodes" and one long link in "map", the event nodes and their flags the same in both; the cache folder names
   differ; `qgraph_eval.LaneRef` (the score GT) reads the stored table whatever the training form; mutants for each.
2. **Code (default off), `sigma_wire`:** `net/model/jtoken.py` (the term above, 4 parameters at 0, the scale detached; refused without
   `tok_sigma`), the option through `jlive_train` and the model's args, `lane_net.check_removed` untouched. Spec tests: at 0 the logits equal
   the sigma chain's bit for bit; the gradient reaches a_c, b_c and not the scale through this term; the none column unchanged; the replayed
   forward equals the eager one with the option on (`test_replay`); mutants for each.
3. **Checks on TRAIN before the start (CPU):** the share of TRAIN frames with more than 512 nodes in the "nodes" tables and the largest
   number of target pairs a frame against `lane_tokcache.PMAX` (4096); the "nodes" tables' long links a frame. A stop for the owner when more
   than 10 % of the TRAIN frames exceed 512, or a frame exceeds PMAX.
4. **Smoke (GPU, when it is free):** 300 steps of each arm, seed 0: the kill lines of the trainer (among them the active-cell rise of E393,
   measured against steps 1 - 200 from random weights) not touched, the memory under 10600 MB, the scale's bound counter (`bhit`) of `sig`
   below its kill.
5. **Tests:** `research tests lane_center` (the jlive_train mutant stamp is redone: any `.py` change below the problem voids it, about 83
   minutes), `--all` before the merge into `main`, not beside a training.
6. **Start:** the owner's word. Four runs of about 4.5 GPU hours each (base v2 eager; E477: 7 GPU hours for two runs of the champion), one
   training at a time, after the runs other chats hold on the GPU. `base` is stored and not run again.

**Budget:** about 18 GPU hours; the code of tasks 1 and 2 is about 150 lines with their tests.

**Risks:** false links between crossing connectors (read in `fork_places` inside the areas); frames over the 512 budget (Bk; task 3); the NLL
lets the network give up on positions inside crossings rather than learn them (the vertex and F1@1.0 guards, and the side check of the scale);
a slower or unstable start of B''s node head with 47 % more positive cells (the kill lines of the trainer).

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
