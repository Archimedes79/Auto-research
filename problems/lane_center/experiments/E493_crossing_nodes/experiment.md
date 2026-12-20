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
 "question": "on VAL (stored score GT, the soft layers delivered): (1) is base v2 (E479 `a`) trained on lane labels whose node table keeps the nodes on the connectors inside an intersection (the table's suppression of those points lifted in the training loaders only; the score GT and the evaluator unchanged) better than base v2 in topo F1, and does junction F1 rise? (2) Does the bundle of a learned lateral scale per token (the sigma chain's tok_sigma with the Laplace NLL of the link curves and the token anchor) and a learned preference of the wiring for tokens of small scale add to (1)?",
 "hypothesis": "(1) Today's node table gives no node on a connector inside an intersection, so every way through a crossing is one long link from edge to edge: 8.9 long links a frame on VAL, 2.0 without the suppression. E491's diagnostic: of the misses with an arm missing (3269 of 7914), 91 % (one arm) and 100 % (more arms) have a connector as the open arm, and at 61 % of all missed junctions the head proposes the missing link at no probability of 0.05 or more. The labels are not the ceiling: the GT itself, read out as the network is, scores topo F1 0.9675 and junction F1 0.9535 (recall 0.911) with today's table and 0.9842 / 0.9896 (recall 0.980) with nodes inside crossings (+0.0167 [0.013, 0.021] and +0.036 [0.029, 0.045], paired scene bootstrap, 873 frames); dup_frac +0.0037 and vertices +0.17 a 100 m stay inside the guards. With the 512-token budget and the delivery's close-token step (an upper bound: perfect existence order and a head that wires across a removed token) the ceiling gain is +0.0143 [0.009, 0.021] topo F1 and +0.0405 [0.030, 0.051] junction F1. The fork stays at the stored split event at the crossing's edge; each arm becomes a chain of short links from it instead of one long jump. The network turns part of this into a gain: expected topo F1 +0.005 to +0.015 and junction F1 +0.02 to +0.05. Against it: (a) E483 (labels changed inside intersections, outline form) tied in topo F1 and lost 0.188 junction F1, which E484 traced to the outline labels' stop / exit nodes inside the areas (false forks inside 0.95 a frame against 0.26); here the event nodes and their flags stay the stored ones (88 of 88 frames checked) and plain nodes are added (1.8 % of today's plain nodes lose their cell to a connector point), but connectors that cross or run side by side inside a crossing are new places for false links (28 % of the 2 m crossing cells are passed by two or more connectors, E491); (b) the delivery's close-token step (dir14, before the head) removes 22 % of the arms' first nodes in the new tables against 7 % today, so the head has to wire across them; (c) the network makes about 1.8 x as many valid tokens as GT nodes, so the 512 budget binds in more frames than the GT's 7.4 %. (2) The scale reflects each token's lateral miss against the nearest line of its direction (the anchor, capped at 2 m); at the NLL weight beta 0.5 of the sigma chain the curve loss's gradient on a miss is 1 whatever the scale, so the scale does not loosen the positions: it reaches the graph through the wiring term and through the anchor's gradient into the shared trunk. E459 `chainb` (the same set without the wiring term, a fine-tune of the chain of stages) gave +0.0004 [-0.0007, +0.0017]; inside the one run from random weights this set is new. Expected: topo F1 0.000 to +0.005 over (1). Refuted for (1): `nodes` pooled topo F1 more than 0.010 below `base`, or junction F1 at or below `base` on both seeds.",
 "prediction": 0.008,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "base": {"from": "E479.a", "note": "the control: base v2 as stored (the champion's recipe plus node_d 128, head_d 128, head_ffn 256, ctx_append 4,8), trained at ab543da3; D227's CPU step checks that the start commit gives its step bit for bit"},
  "nodes": {"set": {"gt_intersections": "nodes", "stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap"}, "gpu_mb": {"stage2": 10600, "predict": 2000}},
            "note": "base v2's settings plus the lane labels with nodes on the connectors inside intersections (`gt_intersections` nodes, new); eager; started alone first (seed 0)"},
  "sig": {"set": {"gt_intersections": "nodes", "stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap", "tok_sigma": 1, "tok_sigma_pix": 0, "nll": 1, "nll_beta": 0.5, "anchor_weight": 0.3, "sigma_wire": 1}, "gpu_mb": {"stage2": 10600, "predict": 2000}},
          "note": "`nodes` plus a bundle: the learned lateral scale without a pixel scale (tok_sigma, tok_sigma_pix 0), the Laplace NLL of the link curves at beta 0.5, the token anchor at 0.3 (E459 `chainb`) and the wiring's learned preference for tokens of small scale (`sigma_wire`, new, 4 scalars from 0); read against `nodes`, its judge line against `base` reported, not read"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.35}, {"metric": "curve", "after_step": 12000, "above": 0.65}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.6}, {"metric": "bhit", "after_step": 500, "above": 0.5}],
 "note": "Only the training labels change, the score GT (graph_gt_val.pkl) and the evaluator do not; TEST is not touched. The node PRECISION gate is not a kill line: it reads the stored VAL tables, against which the nodes inside crossings are extra by construction. `bhit` exists only in `sig` (the worker skips a metric a run does not log); in the one-run mode the trainer's relative kills (B_RISE, COV_DROP, NACT_RISE, H_RISE, BHIT) do not run, hence the card's lines; in `sig` the `curve` line reads the NLL form, about 0.3 lower. ORDER: `nodes` seed 0 alone first (`research start lane_center E493 --arms nodes --seeds 0`); if it FAILS on seed 0 (topo F1 below 0.7917 = base seed 0's 0.8017 - 0.010, or junction F1 at or below base seed 0's 0.5491), nothing else is started; otherwise `nodes` seed 1, then `sig` seeds 0 and 1. READING, written before the numbers, from the runs' records and their VAL dumps. Q1 (`nodes` against `base`): WORKS = pooled topo F1 at least +0.005 AND junction F1 at least +0.02 on each seed AND the 2.5 % bound of the pooled junction F1 gain above 0 (paired scene bootstrap, 2000 draws, on the runs' VAL dumps) AND no guard broken; FAILS = pooled topo F1 more than 0.010 below `base` OR junction F1 at or below `base` on both seeds; otherwise UNCLEAR. The judge says TIE at the predicted gain (band 0.010): a WORKS with a judge TIE changes the labels only by the owner's word under D228's take-over rule (`tools/take_over.py`: TIE or better, no guard broken). Q2 (`sig` against `nodes`, pooled over both seeds, paired scene bootstrap on the VAL dumps): ADDS = topo F1 at least +0.005 with the interval above 0 AND junction F1 not more than 0.01 lower; HURTS = topo F1 more than 0.005 lower with the interval below 0; otherwise NOTHING. Reported for Q2, no bar (the anchor gives no reason to expect it): the median scale of the kept tokens whose nearest lane GT point is a connector point inside an intersection, against the others; the learned scalars of `sigma_wire` at the end. Beside the verdict: false fork points a frame inside the map's intersection areas (`tools/fork_places.py`, E484's reading), junction P / R, valid tokens a frame and the share of frames with 512 valid tokens. The judge's prediction mark for `sig` reuses 0.008 and is not read."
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
asked for the labels instead: nodes from the 2 m grid, pulled across onto the lane centre (R14), inside the crossings too, with "a massive
position uncertainty in intersections" and a preference for "connections between nodes with low lat uncertainty".

**Task 0, the oracle (done, 2026-12-20, CPU, VAL 873 frames / 22 scenes).** `experiments/E491_missed_junctions/probe/crossing_oracle.py`
scores the lane GT itself as a prediction (`qformat.oracle_prediction`, read out by `qgraph_eval.readout` and scored by `graph_counts`, as the
token read-outs are), once with today's node table (A) and once with `in_intersection` cleared on every segment before the table (B; only
`sparse_gt.py:134` reads the flag), every node in section 0 as the network's prediction is read out (`lane_ptok_data.to_pred`, asserted in
`lane_readout.py`); G is the GT's own polylines. Two steps of the network are put in front of the read-out with a stated existence order (the
nearer node the stronger: the network's existence falls with range; the oracle has none of its own): Bk keeps the 512 strongest nodes (the
token budget, R5), An and Bkn apply the delivery's close-token step of base v2 (`deliver_nms` dir14, `qthin.soft_nms`: a token within 1.4 m
of a stronger token of its direction is removed unless it is a split or merge token). Both contract the links over the removed nodes by the
labels' own rule (`lane_tok_data.sub_table`: the head is trained to wire across a GT node without a token), so they are upper bounds: a
perfect head and a perfect order. Output: `experiments/E491_missed_junctions/probe/out/crossing_oracle_val.json`.

| VAL, 873 frames | topo F1 | topo P / R | junction F1 | junction R | F1@1.0 | lanes found | dup_frac | vert / 100 m | nodes a frame | long links a frame |
|---|---|---|---|---|---|---|---|---|---|---|
| A, today's labels | 0.9675 | 0.9752 / 0.9599 | 0.9535 | 0.9111 | 0.9957 | 0.9854 | 0.0046 | 10.10 | 180.5 | 8.9 |
| B, nodes inside crossings | 0.9842 | 0.9864 / 0.9821 | 0.9896 | 0.9795 | 0.9999 | 0.9998 | 0.0083 | 10.27 | 265.2 | 2.0 |
| Bk, B with the 512 budget | 0.9805 | 0.9867 / 0.9743 | 0.9882 | 0.9767 | 0.9966 | 0.9838 | 0.0090 | 10.33 | at most 512 | |
| An, A after the close-token step | 0.9652 | 0.9743 / 0.9563 | 0.9431 | 0.8923 | 0.9947 | 0.9812 | 0.0043 | 10.04 | | |
| Bkn, Bk after the close-token step | 0.9795 | 0.9865 / 0.9726 | 0.9836 | 0.9677 | 0.9964 | 0.9820 | 0.0089 | 10.29 | | |
| G, the GT's polylines | 0.9852 | 0.9869 / 0.9835 | 0.9995 | 0.9996 | 1.0000 | 1.0000 | 0.0064 | 10.33 | | |

B - A, paired scene bootstrap (200 draws), 2.5 / 97.5 %: topo F1 +0.0167 [+0.0127, +0.0209], junction F1 +0.0361 [+0.0289, +0.0452] (precision
1.000 in both), F1@1.0 +0.0042, lanes found +0.0144, dup_frac +0.0037 [+0.0011, +0.0076] (guard 0.01), vertices +0.17 [+0.08, +0.30] a 100 m
(guard 1.0). B closes 94 % of A's topo gap to the GT's polylines and 78 % of its junction gap. With the network's two steps in front (Bkn - An, the upper bound
of the card): topo F1 +0.0143 [+0.0094, +0.0207], junction F1 +0.0405 [+0.0299, +0.0514], F1@1.0 +0.0017, lanes found +0.0007 [-0.0159,
+0.0161], dup_frac +0.0046, vertices +0.26 a 100 m. The budget costs B 0.0038 topo F1 and 0.016 lanes found (Bk - B), all of it in the 7.4 % of
frames above 512. The close-token step removes 8.9 % of A's nodes and 10.8 % of Bk's, and of the arms' first nodes (a successor of a split
node, a predecessor of a merge node) 6.8 % in A (540 of 7967) against 22.2 % in Bk (2285 of 10283): two connectors that leave one lane run
side by side inside the crossing. With the links contracted over the removed nodes the step costs A 0.0104 junction F1 and Bk 0.0046 (An - A,
Bkn - Bk). Without the contraction, a head that does not wire across a removed token, those arms are cut: the reviewer's in-memory check (88
frames, dropped links, ties by index, no record) took B's topo F1 to 0.672 against A's 0.776, a lower bound, not an estimate.

A read-out effect found on the way: with one section per GT piece (`oracle_prediction` as it is, Ap / Bp in the output), a link between two
sections is a piece of its own, so the two connectors that leave one lane are no siblings in the delivered graph and their parallel start counts
as a duplicate (Bp - Ap dup_frac +0.031, vertices +2.2). The network's prediction has every node in section 0 and does not have this effect; a
change of how sections are predicted would have to look at it again.

**The cost in tokens.** Nodes a frame 180 -> 265 (largest 637); 7.4 % of the VAL frames hold more than 512 GT nodes, the token budget of R5.
On the stored labels base v2 makes 1.7 to 1.9 valid tokens per GT node (E479.a `n_valid` 312 to 351 from step 12000; E483's outline labels,
about 25 % more nodes, 361 to 392), so with 47 % more GT nodes the budget binds in more frames than 7.4 %, and the top-K cuts by existence,
perhaps the crossing nodes first: Bk is an upper bound. The budget stays 512 here; a budget above 512 is a card of its own (R5; E383 measured
the other direction, K 384). The head's time does not change with the labels (it always runs on 512 tokens).

**What the scale does (arm `sig`, a bundle).** The sigma chain (`PLAN_sigma_chain.md`) gives every token a scale across its lane line, 0.1 to
4 m (`jtoken.read_sigma`), and trains it by the token anchor: each kept token's lateral miss as a Laplace NLL against its own scale, the miss
measured to the nearest GT point of the token's direction and capped at 2 m (`curves.anchor_loss`; the scale trains, the position does not).
The link curves are measured by the Laplace NLL with the scale of the curve (`curves.curve_loss` sigma=); at beta 0.5, the sigma chain's
setting, the weight `b.detach()` makes the gradient on a miss 1 whatever the scale (`net/loss/laplace.py`), so the positions are pulled as
today and the scale does not loosen them. Loosening them (beta below 0.5, the plain NLL at 0) is a different question with its own risk (a
scale that buys off the miss) and is not in this card. Inside a crossing several lines of a direction lie close together, so the anchor's miss
there may be small, not large: whether the scale is larger inside is reported, not expected. The new part, `sigma_wire`: the wiring logit of a
candidate link i -> j of class c (short, long) gets `a_c * l_i + b_c * l_j`, with l = the log of the token's scale minus its mean over the
frame's valid tokens, detached (the scale learns from the anchor only; the wiring only reads it), a_c and b_c learned from 0 (at the start the
arm is the sigma chain). The none logit gets no term, so both scalars move the balance between a link and none (a_c for an uncertain source,
b_c through the targets) and b_c also the choice among targets. The head's destination term (`dest`) already learns a per-target bias from
the same last-layer features, so the explicit term is a constrained prior; a small effect is expected. The fusion of E459 (`fuse`, positions
moved toward the more certain neighbour at the delivery) is left out: it is a delivery step. The arm differs from `nodes` in four things (the
scale head, the anchor's gradient into the trunk, the NLL form of the curve cost, the wiring term), as E479's bundle did; an attribution is
a later card.

**Related, on `main`:** `PLAN_bottom_up.md` (the chat "Bottom up lane center graph generation") plans an entry / exit test whose `clean`
form is E493's `nodes` labels without the stop / exit class and points, as a card of its own with `E493.nodes` as its control; the switch of
task 1 is built so that such a form can extend it.

## Design delta
- R11 (ground truth) gains: "the lane labels' node table keeps the nodes on the connectors inside an intersection (`gt_intersections`
  nodes); the score GT keeps today's table". The stored labels stay unless the owner takes `nodes` over (D228's rule), as HANDOVER says since
  E483 / E484.
- For `sig` only: module 4 (token head) gains "with the sigma chain, the wiring reads each token's scale (`sigma_wire`)"; the Losses row gains
  the curve NLL and the token anchor; R6 (the one run from random weights) gains the sigma chain.
- Unchanged: R1 (no rule step is added), R5 (K 512), R14 (the positions are trained across the GT line only), the evaluator.

## Plan
1. **Code (default off), `gt_intersections` "nodes":** `net/prep/lane_tok_data.py` (`INTERSECTIONS`, `lane_graph`: the stored lane graph with
   `in_intersection` false on every segment, a copy; the joint splits only, no refined table, as "outline"; written so that a further form can
   build on it), its table cache in a folder of its own (`_nodes1`); `net/prep/lane_live_data.py` (the tables; the pixel targets and centre
   lines do not read `in_intersection`, so they stay the stored ones, which a test states); `training/train/jlive_train.py`
   (`--gt-intersections` choices, its log line, its asserts), `training/train/lane_train.py` (`gt_intersections`: the one run only, as
   outline). The VAL gate keeps reading the stored VAL tables. Spec tests: a toy graph with a connector inside an intersection gives nodes and
   short links along it in "nodes" and one long link in "map", the event nodes and their flags the same in both; the cache folder names
   differ; the score GT and `qgraph_eval.LaneRef` read the stored tables whatever the training form; mutants for each.
2. **Code (default off), the sigma chain in the one run and `sigma_wire`:**
   - `jlive_train.py`: the refusal of `--tok-sigma 1` with `--b-init` (`parse_args`, "never built together") is lifted for the one run from
     random weights with `--tok-sigma-pix 0`; `resolve` takes no pixel scale from a B' run in the one-run mode (there is none); the `bhit`
     record logged as in the chain of stages. Spec test: the one-run mode with the sigma chain builds, logs `btok_mean` and `bhit`, and is
     refused with `--tok-sigma-pix 1`.
   - `net/model/jtoken.py`: the term above (4 parameters at 0; l centred over the frame's valid tokens and detached; refused without
     `tok_sigma`); the option through `jlive_train`, `base.json` (`stage2.sigma_wire`, null) and the model's args; `a_c`, `b_c` in the log rows.
     Spec tests: at 0 the logits equal the sigma chain's bit for bit; the gradient reaches a_c, b_c and not the scale through this term; the
     none logit `zn` unchanged; the replayed forward equals the eager one with the option on (`net/tests/test_replay.py`); mutants for each.
3. **The fork reading:** `tools/fork_places.py` is on `archive/lane/e484` only (commit 9c7d2a2a0); it comes over unchanged, and gives E484's
   reference values for E479.a again.
4. **Checks before the start (CPU):** the share of TRAIN frames with more than 512 nodes in the "nodes" tables and their long links a frame
   (a stop for the owner above 10 %); D227's CPU step (E486's `step.py`: 8 TRAIN frames, base v2's weights, every new option off) gives E479's
   code's loss, logged numbers and gradients bit for bit on the start commit.
5. **Smoke (GPU, when it is free):** 300 steps of each arm, seed 0: no LabelOverflow, a valid token within the trainer's first steps, no
   non-finite loss, the memory under 10600 MB, `bhit` of `sig` logged.
6. **Tests:** `research tests lane_center` (the jlive_train mutant stamp is redone: any `.py` change below the problem voids it, about 83
   minutes), `--all` before the merge into `main`, not beside a training.
7. **Start:** the owner's word, in the order of the note (`nodes` seed 0 alone first). Four runs of about 4.5 GPU hours each (base v2 eager;
   E477: 7 GPU hours for two runs of the champion), one training at a time, after the runs other chats hold on the GPU. `base` is stored and
   not run again.

**Budget:** about 18 GPU hours, 4.5 if `nodes` fails on seed 0; the code of tasks 1 and 2 is about 200 lines with their tests.

**Risks:** false links between crossing connectors (read in `fork_places` inside the areas); arm heads removed by the close-token step and a
head that does not wire across them (22 % of the arms' first nodes against 7 % today); frames at the 512 budget (Bk is an upper bound; the valid tokens are logged); a slower
start of B''s node head with 47 % more positive cells. **What follows a CUT or a TIE of `nodes`:** a delivery-only reading of its weights
without the close-token step (E480's `nonms` form), against base v2's weights read the same way, splits the labels' effect from the step's.
Base v2 read that way loses 0.021 topo F1 and 0.158 junction F1 (the chat "Bottom up lane center graph generation", `PLAN_bottom_up.md` on
`main`, commit e082de4d, delivery only, VAL 873 frames): the step is needed by today's network, so the comparison is of the two read alike.

## Card review
`ar-critic` (cards), first look 2026-12-20: **REVISE**. MUST: the `sig` arm could not start in the one-run mode (the refusal of the sigma
chain with `--b-init`, no pixel scale without a B' run, no `bhit` kill there); at beta 0.5 the NLL does not loosen the positions (the card
said it did); the prediction below the band against a reading that changes the labels; the oracle left out the close-token step and the
token budget's real binding. SHOULD: the fork does not move; two facts of E491 misquoted; kill rules named that do not run in this mode and
loose kill lines; `sigma_wire`'s centring and its none-slot claim; Q2 is a bundle (E459's precedent is `chainb`, not `chaina`); the side
check has no support in the anchor; Bk is optimistic; `fork_places.py` is missing; bars without intervals; the branch behind `main`; no early
stop; no check of the stored control. Trivial: five. All taken in: the oracle gained the budget with contracted links and the close-token
step (`crossing_oracle.py`, commit 710a442b).

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
