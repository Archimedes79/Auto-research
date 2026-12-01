# E443 the spec base: the champion of D182 with the map assignment of its nodes

The card is the json block below: `research check <problem> E443` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E443",
 "title": "the spec base: the champion of D182 with the map assignment of its nodes",
 "question": "on VAL: does the champion's stage 2 with a map assignment that cannot touch the geometry (stage2.assign_map and assign_detach) give, in one network, typed nodes, spline links and an assignment of every node to the map's lanes without breaking a guard of the graph against the champion, and how good are the assignment and the node types?",
 "hypothesis": "with assign_detach the assignment reads the token head's features, positions and headings detached and its two map modules are clipped on their own, so its loss trains those modules alone: the wiring, the positions, the headings and the types are trained exactly as the champion's, and the graph repeats the champion's up to the GPU's non-determinism. The assignment then learns from features it cannot shape; lane accuracy comes out at the level of the tuned geometric assigner (E439: 0.952 / 0.953, tuned 0.956)",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E442.champ", "note": "the champion of D182 (E441.curves' networks), predicted and scored on 2026-11-30"},
  "spec": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "assign_map": 1, "assign_detach": 1}}, "note": "the candidate: the champion's stage 2 as the base config holds it (no node position loss, the link curve loss, delivered with the map snap and the close-token step) with the detached assignment of every token to the pieces of the frame's map"}
 },
 "rule": {},
 "kill": [{"metric": "curve", "after_step": 500, "above": 0.8}, {"metric": "total", "after_step": 500, "above": 2.6}, {"metric": "asg", "after_step": 500, "above": 0.8}],
 "note": "ordered by the owner on 2026-11-30 (D184: a champion base that follows the owner's description). On D184's conditions the candidate becomes champion by hand: no broken guard, topo F1 not below the champion by more than the band, and a review (D171); else the owner is asked. The verdict reads the graph (score and guards). The assignment (evaluation/assign_eval.py), the node types (node_types.py beside this card) and the parity of the training are read beside it: the evaluation step reports none of them, its adapter is protected. Node-level assignment; the link level (D177) is not run. No setting tuned. Revised once after the card critic (the map's gradient reached the positions)"
}
```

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
stage and dropped the assignment; E439 re-attached it (TIE on the graph) on the champion before D182, with a gradient from the assignment into
the node head: in E439's form the map pulls the node positions in training (seen by the card critic: a weaker pull than the curve loss, in
about half of the cases away from the nearest lane). D184 forbids that, so the cut is the change of this experiment.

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
  graph is not measured, so a miss alone proves no leak.
- Assignment: lane accuracy of the learned assignment not below the geometric assigner on the same run by more than 0.003; dustbin recall
  0.70 - 0.76; dustbin precision not below that geometric assigner's by more than 0.03. The learned term is credited only with learned minus
  tuned (expected at most +0.002). The learned distributions are read at the head's input positions, the baselines at the delivered ones.
- Node types: recall and precision per type within +-0.02 of the champion's same seed.
Refuted: topo F1 below the champion by more than 0.01 on the pooled seeds; or, on a seed, lane accuracy more than 0.01 below the geometric
assigner, dustbin recall below 0.70, or dustbin precision more than 0.03 below it.

## How the verdict is read
The standard rule against `champ` with the problem's guards; D184 (a champion also at a TIE, when nothing is broken). Before an adoption: the
champion review of numbers and pictures (D171), and the time per frame and peak memory measured on an idle GPU (R3), the map encoder and the
assigner included (about 0.12 M parameters).

## Design delta
At an adoption only. The chain gets a stage "map assignment": every token's distribution over the map's pieces and a dustbin. The map enters
this stage alone, and its loss trains this stage alone (`assign_detach`): the map assigns, it sets no geometry. R1: the assignment is soft;
its loss reaches its own two modules and **not** the token head or B'. That is an exception to R1 ("a loss on the output reaches every
module") which D184 does not grant; it was the agent's choice for D184's "the map never used for geometry", and the owner accepted it on
2026-12-01 (D185), with the start of this experiment left to the owner's word. Nothing in the delivered
graph reads the assignment yet (`lane_readout` asserts none); the scorer takes the most probable piece. R6: stage 2 adds the assignment loss.
R9: the map joins here. Kept as the champion delivers them: the close-token step, the thresholds and the snap onto B''s **own** pixel map -
the card reads "the map" of D184 as the road map; whether the snap counts is the open question Q-2026-11-30b. Named gaps against the description: types and
assignment are in the predict step's dump, not in the delivered graph or the score; E439 found the learned assignment no better than the
geometry re-tuned.

## Plan
- Code: `stage2.assign_detach` (default off): `jtoken.JTokenHead` reads the assignment's inputs detached, `jlive_train` clips the map modules
  apart; tests in `test_lane_net` and `test_jlive_train`; merged into `main` after `research tests lane_center --all`.
- Runs: stage2, predict, evaluate of `spec`, both seeds (2 runs, 20 - 40 minutes of stage 2 each); `champ` is stored. A step needs 6000 MiB
  and waits while E440's stage 0 (8100 MiB) runs; it can delay E440's next step by that much.
- After the runs: the parity check, `assign_eval` (`spec`: learned, `--geometric`, `--tuned`), `node_types.py` and `lateral_eval` on `spec`.
  TEST is not touched.

## Conclusion
After `research judge`.
