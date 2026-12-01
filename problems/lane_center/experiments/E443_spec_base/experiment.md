# E443 the spec base: the champion of D182 with the map assignment of its nodes

The card is the json block below: `research check <problem> E443` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E443",
 "title": "the spec base: the champion of D182 with the map assignment of its nodes",
 "question": "on VAL: does the champion's stage 2 with a map assignment (stage2.assign_map) give, in one network, typed nodes, spline links and an assignment of every node to the map's lanes without breaking a guard of the graph against the champion, how good are the assignment and the node types, and does training the assignment end to end (arm e2e) cost centre-line quality against training it detached (arm spec)?",
 "hypothesis": "with assign_detach (spec) the assignment reads the token head's features, positions and headings detached and its two map modules are clipped on their own, so its loss trains those modules alone: the wiring, the positions, the headings and the types are trained exactly as the champion's, and the graph repeats the champion's up to the GPU's non-determinism. The assignment then learns from features it cannot shape; lane accuracy comes out at the level of the geometric assigner as it starts (E439: learned 0.952 / 0.953, geometric 0.953 / 0.953, tuned 0.956). End to end (e2e) the assignment's loss also reaches the token features, positions and headings, and its modules share the head's gradient clip, so the map pulls the nodes in training. Expected: no centre-line cost by the rule of 'How the verdict is read' (E439 trained the assignment this way at no cost to the graph, and the map snap places the delivered nodes), although no node position loss holds the nodes any more (D182); the assignment no worse than spec's",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E442.champ", "note": "the champion of D182 (E441.curves' networks), predicted and scored on 2026-11-30"},
  "spec": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "assign_map": 1, "assign_detach": 1}}, "note": "the champion's stage 2 as the base config holds it (no node position loss, the link curve loss, delivered with the map snap and the close-token step) with the detached assignment of every token to the pieces of the frame's map"},
  "e2e": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "assign_map": 1, "assign_detach": 0}}, "note": "as spec with the assignment trained end to end (D192): its loss also reaches the token head and B''s node head, and its modules share the head's gradient clip (the assignment in E439's form on the champion of D182)"}
 },
 "rule": {},
 "kill": [{"metric": "curve", "after_step": 500, "above": 0.8}, {"metric": "total", "after_step": 500, "above": 2.6}, {"metric": "asg", "after_step": 500, "above": 0.8}],
 "note": "ordered by the owner on 2026-11-30 (D184: a champion base that follows the owner's description); the arm e2e added on 2026-12-01 (D192, D193). On D184's conditions the candidate becomes champion by hand: no broken guard, topo F1 not below the champion by more than the band, and a review (D171); else the owner is asked. Which arm is the candidate: 'How the verdict is read'. The verdict reads the graph (score and guards). The assignment (evaluation/assign_eval.py), the node types (node_types.py beside this card) and the parity of the training are read beside it: the evaluation step reports none of them, its adapter is protected. Node-level assignment; the link level (D177) is not run. No setting tuned. Revised after two card reviews (the map's gradient reached the positions; the choice between the arms)"
}
```

Card review (`ar-critic`, 2026-12-01, of the added arm `e2e`): first revise (the choice between the arms measured no centre lines and sat in
unmeasured noise), then accept.

## Why
The owner's description (2026-11-30, D184): pixel maps first, then nodes with entries, exits and the defined types, then links as splines,
then the nodes assigned to the lanes of the map, the map never used for geometry. Where each stage stands:

| stage | in this experiment | measured so far |
|---|---|---|
| pixel maps | B''s pyramid, frozen (stage 0, E273 / E292) | centre-line F1 at 1 m 0.91 (E273's gate, its own evaluator) |
| typed nodes | B' node head and the token head's seven-way type softmax | diagnostic below |
| spline links | the token head's wiring, Hermite curves, the curve loss (D182) | topo F1 0.702 / 0.707, junction F1 0.316 / 0.309 (E442.champ) |
| map assignment | **added:** `stage2.assign_map` (E439's head: map encoder started from B''s, assigner geometric at the start) | E439 on the former champion: lane accuracy 0.952 / 0.953 |

E273 built all stages in one function (CUT: assignment good, graph topo F1 0.60 through its link stage). The token champion replaced the link
stage and dropped the assignment; E439 re-attached it on the champion before D182, with a gradient from the assignment into B''s node head,
so the map pulls the node positions in training. Its arm `assign` ended in TIE (pooled: topo F1 +0.0009, interval -0.0007 to +0.0028;
junction F1 -0.0022; F1@0.5 +0.0008 on each seed), with the node position loss still on, which D182 removed. D184 asks the map to set no
geometry, so the cut (`spec`) was the change of this experiment; D192 allows the assignment end to end where the centre lines are no worse,
so `e2e` runs beside it.

Node types of the champion (`node_types.py` on E442.champ, seeds 0 / 1; VAL, training GT tables, one-to-one within 2 m with an agreeing
direction; the token head's type of the kept nodes):

| type | recall | precision |
|---|---|---|
| fork | 0.429 / 0.457 | 0.467 / 0.464 |
| merge | 0.542 / 0.590 | 0.544 / 0.530 |
| entry | 0.693 / 0.644 | 0.533 / 0.566 |
| exit | 0.589 / 0.573 | 0.473 / 0.507 |
| boundary | 0.755 / 0.766 | 0.551 / 0.545 |

The delivered graph carries B''s flags, not these types (precision 0.25 - 0.48).

Assignment before any training, the baseline: the geometric assigner as it starts, on the champion's delivered nodes (E442.champ): lane
accuracy 0.953 / 0.954, dustbin recall 0.640 / 0.642.

## Prediction and what would refute it
VAL, `spec`, each seed against the champion's same seed:
- **Parity of the training** (a validity check, read as soon as step 100 is logged): at step 100 of stage 2 the log's `head`, `b_loss` and
  `curve`, none of which holds the assignment, equal E441.curves' within 0.002 each (the recipe is not bit-exact on the GPU: E441.curves'
  two attempts of seed 1 differ by up to 0.0003 there):
  | seed | head | b_loss | curve |
  |---|---|---|---|
  | 0 | 0.36172 | 0.93411 | 0.38318 |
  | 1 (the completed attempt) | 0.44674 | 1.21828 | 0.47130 |

  And `status.json` of each `spec` run ends with `skipped` 0, `rollbacks` 0 and no `resumed_at`, as the champion's. A break of either stops
  the reading of the verdict until it is explained. This check sees a drift of the code, not a leak of the map: that the cut leaves the
  training of the head and B' bit for bit is `test_jlive_train` on toy data.
- Graph: topo F1 within +-0.003; junction F1 within +-0.006; no guard broken; node head across the line (`lateral_eval`, median) not more
  than 0.005 m above E441.curves (0.233 / 0.230 m). These bands are guesses: how far the GPU's non-determinism moves this recipe's final
  graph is not measured before this run (`spec` against `champ` measures it once per seed), so a miss alone proves no leak.
- Assignment: lane accuracy of the learned assignment not below the geometric assigner on the same run by more than 0.003; dustbin recall
  0.70 - 0.76; dustbin precision not below that geometric assigner's by more than 0.03. The learned term is credited only with learned minus
  tuned (expected at most +0.002). The learned distributions are read at the head's input positions, the baselines at the delivered ones.
- Node types: recall and precision per type within +-0.02 of the champion's same seed.

VAL, `e2e` (guesses too):
- Centre lines: no cost by the rule below on any of its six measures.
- Junction F1 within +-0.006 of `spec`'s; no guard broken against `champ`.
- Assignment: learned minus geometric, each on the run's own nodes, not below `spec`'s by more than 0.003 on each seed (the arms keep
  different nodes, so their accuracies alone do not compare).
- Node types and dustbin: the bands of `spec`.
- The parity check does not apply (its loss reaches the head and B''s node head); `status.json` as for `spec`.

Refuted, for each arm: topo F1 below the champion by more than 0.01 on the pooled seeds; or, on a seed, lane accuracy more than 0.01 below
the geometric assigner, dustbin recall below 0.70, or dustbin precision more than 0.03 below it. The expectation for `e2e` is also refuted
by a centre-line cost.

## How the verdict is read
The standard rule against `champ` with the problem's guards, for each arm; D184 (a champion also at a TIE, when nothing is broken). Before an
adoption: the champion review of numbers and pictures (D171), and the time per frame and peak memory measured on an idle GPU (R3), the map
encoder and the assigner included (about 0.12 M parameters).

Which arm is the candidate (the card's reading of D192), chosen on the numbers, before the review of that arm.

Centre-line quality is six measures: topo F1, F1@0.5, F1@1.0 and lanes found (`result.json`); the median distance across the line of the
delivered nodes and of the delivered curves (`lateral_eval`: `after snap` and `curves delivered`). `e2e` has a centre-line cost when on any of
the six, as the mean over both seeds, it is worse than both `champ` and `spec` by more than the margin. The margin is the larger of 0.003
(distances: 0.003 m) and the mean over both seeds of |`spec` - `champ`|: with parity the two are the same training twice, apart by the GPU's
non-determinism. With six measures and two seeds a cost can show by chance; the choice then falls to `spec`, which leaves the centre lines
alone. `research compare` of `E443.spec_s<S>` and `E443.e2e_s<S>` is reported beside it.

| case | candidate |
|---|---|
| the parity broken, or a run of `spec` or `e2e` failed, killed, rolled back or resumed | none until explained; then a rerun, or the owner is asked |
| neither arm meets D184's numeric conditions (no broken guard; topo F1 not below the champion by more than the band) | none: the owner is asked |
| only `spec` meets them | `spec` |
| only `e2e` meets them | `e2e` if it has no centre-line cost, else none: the owner is asked |
| both meet them | `e2e` if it has no centre-line cost (also when the two cannot be told apart), else `spec` |

## Design delta
At an adoption only. The chain gets a stage "map assignment": every token's distribution over the map's pieces and a dustbin. The map enters
this stage alone, and in the chain it sets no geometry (R15). R1: the assignment is soft. In training, `e2e` lets its loss reach the token
head and B''s node head (the pyramid is frozen), as R1 asks; the map then also pulls the nodes, which D192 allows where the centre lines are
no worse. `spec` cuts the loss at the stage (`assign_detach`: its two modules only), an exception to R1 ("a loss on the output reaches every
module") that the owner accepted (D185) and that D192 no longer requires: it stays only where the centre lines need it. Nothing in the
delivered graph reads the assignment yet (`lane_readout` asserts none); the scorer takes the most probable piece. R6: stage 2 adds the
assignment loss. R9: the map joins here. Kept as the champion delivers them: the close-token step, the thresholds and the snap onto B''s
**own** pixel map - the card reads "the map" of D184 as the road map; whether the snap counts is the open question Q-2026-11-30b. Named gaps
against the description: types and assignment are in the predict step's dump, not in the delivered graph or the score; E439 found the learned
assignment no better than the geometry re-tuned. The start of this experiment is left to the owner's word (D185).

## Plan
- Code: `stage2.assign_detach` (default off, on `main` since `013eb230`): `jtoken.JTokenHead` reads the assignment's inputs detached,
  `jlive_train` clips the map modules apart; tests in `test_lane_net` and `test_jlive_train`. No new code for `e2e`.
- Runs: stage2, predict, evaluate of `spec` and `e2e`, both seeds (4 runs, 20 - 40 minutes of stage 2 each); `champ` is stored. A step needs
  6000 MiB.
- Logs: in `e2e` the map modules are in the head's group, so `upd_head` does not compare between the arms; `clip_head` is reported (E439: 1.0
  on every logged row).
- After the runs: the parity check (`spec`); `assign_eval` (both arms: learned, `--geometric`, `--tuned`), `node_types.py` and `lateral_eval`
  on both (`champ`: stored for E441.curves); `research compare` per seed. TEST is not touched.

## Conclusion
2026-12-01, VAL (873 frames, 22 scenes), 2 seeds; verdict `cea1a7bb`. **Both arms TIE, no guard broken; by the card's rule the candidate is
`e2e`.** Nothing is adopted yet: the champion review (D171) and the time per frame and peak memory on an idle GPU (R3) are open.

**Validity.** Parity of `spec` at step 100: `head`, `b_loss` and `curve` within 0.0003 of E441.curves on both seeds. All four runs: skipped 0,
rollbacks 0, not resumed; `clip_head` 1.0 on every logged row. Before the start the assignment labels were made faster with bit-equal labels
(D189, `950b3602`): 0.60 to 0.48 s per step in the check; the runs' stage 2 took 0.41 - 0.44 s per step (1225 - 1323 s).

**Graph** (judge, pooled seeds, against `champ`): `spec` topo F1 +0.0000 (interval -0.0003 to +0.0004), `e2e` +0.0009 (-0.0002 to +0.0023);
junction F1 champ 0.3123, spec 0.3128, e2e 0.3104. `research compare`, `e2e` minus `spec`: +0.0010 (-0.0009 to +0.0034) and +0.0009 (0.0000 to
+0.0019).

**The six centre-line measures** (means over both seeds; margin 0.003 or 0.003 m for each): `e2e` has no centre-line cost.

| measure | champ | spec | e2e |
|---|---|---|---|
| topo F1 | 0.7047 | 0.7047 | 0.7057 |
| F1@0.5 | 0.6850 | 0.6849 | 0.6863 |
| F1@1.0 | 0.8555 | 0.8554 | 0.8562 |
| lanes found | 0.7166 | 0.7165 | 0.7183 |
| across the line, delivered nodes (m) | 0.2102 | 0.2101 | 0.2108 |
| across the line, delivered curves (m) | 0.2288 | 0.2288 | 0.2294 |

**Assignment** (`assign_eval`; lane accuracy learned / geometric / tuned, dustbin of the learned with the geometric assigner's in brackets):

| run | lane accuracy | dustbin recall | dustbin precision |
|---|---|---|---|
| spec_s0 | 0.9507 / 0.9528 / 0.9554 | 0.721 (0.640) | 0.924 (0.949) |
| spec_s1 | 0.9520 / 0.9535 / 0.9562 | 0.723 (0.642) | 0.926 (0.949) |
| e2e_s0 | 0.9519 / 0.9532 / 0.9560 | 0.732 (0.641) | 0.925 (0.950) |
| e2e_s1 | 0.9535 / 0.9533 / 0.9558 | 0.733 (0.643) | 0.930 (0.948) |

**The learned term earns nothing:** learned minus tuned is -0.0023 to -0.0047 on lane accuracy, and the tuned geometry's dustbin recall (0.736 -
0.742) is above the learned one's. What the learned assignment gains over the geometric assigner (dustbin recall) the three re-tuned numbers of
the geometry give as well.

**Node types** (`node_types.py`): every type's recall and precision within 0.02 of the champion's same seed, both arms. Node head across the
line, `spec`: 0.2327 / 0.2299 m (E441.curves 0.2327 / 0.2300).

**Prediction:** every band of "Prediction and what would refute it" holds for both arms; nothing refuting was found. The map's gradient (`e2e`)
cost the centre lines nothing measurable and did not clearly help them either.

**Candidate.** Both arms meet D184's numeric conditions and `e2e` has no centre-line cost, so the candidate is `e2e` ('How the verdict is
read', row "both meet them").

**Cost and review** (2026-12-01, D196; the line "Nothing is adopted yet" above stays true). Idle RTX 3060, the predict step's `measure_cost`
on VAL, champion and candidate in turn, two passes, all 8 measurements quiet; mean of the passes, seeds 0 / 1:

| | median ms per frame | p90 ms (mean of seeds) | peak MB | parameters, M |
|---|---|---|---|---|
| E441.curves | 22.7 / 24.3 | 42.1 | 89.4 | 2.323 |
| E443.e2e | 29.9 / 33.3 | 55.5 | 90.0 | 2.447 |

So the candidate costs **+8.1 ms per frame (+35 %)**. A rough split, from a profile on a busy host (proportions only): about half the learned
map encoder, most of the rest the assigner's registration rounds. The champion review (`review_e2e.md`, ar-critic) says **doubt**: no number
failed and no guard is broken; the extra time was unknown at D196 and runs against R3, the assignment is no more accurate than the re-tuned
geometry (also at equal input positions), and `LaneNet.graph(x)` fails for the candidate (`KeyError: 'map_pos'`). Not adopted; asked again
(Q-2026-12-01d). The document, drawing and test changes of an adoption are prepared on the branch `lane/adopt-e2e`, not merged.
