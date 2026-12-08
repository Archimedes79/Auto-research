# E470 the node pick: the champion's one run, thinning its nodes along the lane itself

The card is the json block below: `research check <problem> E470` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner's order of 2026-12-04 (typed in the pyramid chat): "Wait for experiments III then make a good proposal how to do it and try". "It": the
owner's two questions before it, how to thin the 2 m grid nodes in driving direction without an order-dependent algorithm, and whether a differentiable solution exists. The
proposal was given in the chat on 2026-12-04. Nothing is adopted by this card.

```json card
{
 "id": "E470",
 "title": "the node pick: the champion's one run from random weights with its nodes thinned along the lane inside the head",
 "question": "on VAL: does the champion's one training, with a pick of reach 3 m inside the token head and the links learned between the picked nodes, keep the champion's score with about half the nodes?",
 "hypothesis": "the node labels stay dense, so the node head learns as before; the head sees which tokens are picked (their key weights) and learns the link to the next picked one; thinning the champion's finished graph costs nothing, so links of about 6 m need not cost anything either",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E471.champ", "note": "stored: the control, the champion (D219, E467 rand's networks) predicted and scored again by today's evaluator in E471 (28e6878b464e)"},
  "pick": {"set": {"stage2": {"head_init": "random", "none_weight": 0.25, "b_init": "random", "e271_from": null, "train_nodes": 1, "train_pyr": 1, "steps": 20000, "bs": 8, "lr": 0.001, "node_lr_mult": 1.0, "pyr_lr_mult": 1.0, "pixel_weight": 1.0, "token_ramp": 0, "pyr_shield": 0, "curve_weight": 1.0, "guard_ratio": 1.5, "node_pos": "none", "node_pick": 3.0, "deliver_nms": null}, "gpu_mb": {"stage2": 9800}},
           "note": "E467 rand's settings (the champion's recipe) plus node_pick 3.0, and WITHOUT the delivery step dir14: the pick is the thinning, in training as in delivery"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.8}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}],
 "note": "Kill list as E467 except nll_s 0.8 (E467: 0.5, its runs stayed below 0.16): the link labels follow the pick, a moving and longer target. Steps, batch and learning rates as E467 rand."
}
```

## Why
- The delivered graph holds a node about every 2 m along a lane (the node grid), 172 a frame. The owner's concern: thinning them usually means an algorithm that depends on an order.
- The pick has none: all tokens at once, a token is off when a stronger token that is itself on covers it (`net/model/qpick.py`).

## What was seen before
- **Free thinning of the champion's finished graph** (no training; a throw-away probe with the project's scorer, `temp/node_thinning_2026-12-04/`, 873 VAL frames, mean of both seeds):
  reach 3 / 4 / 6 m give 91 / 79 / 63 nodes instead of 172; topo F1 0.758 at each (champion 0.756), junction F1 0.421 (champion 0.391). It reconnects the lanes over the
  dropped nodes by a rule, using the champion's own short links.
- The champion's weights with the pick switched on and **no training** (12 VAL frames, the plain decode): 90 nodes instead of 179, but 43 links instead of 174: the head has not
  learned to link across a dropped node. That is what this training has to learn.
- E276 (2026-11-08): a sparse node TARGET made node recall collapse (0.14). Here the node target stays dense.
- E469 (TIE): a larger head did not help.

## Prediction and what would refute it
Topo F1 of `pick` against `champ`: 0.000 (-0.020 .. +0.010), with at most 100 delivered nodes a frame. **Holds** (the card's own reading): the pooled difference is not below -0.010
and the mean number of delivered nodes over the VAL frames is at most 100. If `pick` lies more than 0.010 below the free thinning (0.758), the head cannot yet draw the sparse
graph itself and the free rule is the better way to a sparse graph.

## Validity checks (before any verdict is used)
- `champ` against its stored scoring (0.7597 / 0.7526 under 518b1fbe4116): say how far the new numbers are from it before anything else.
- `train.log` / args: `node_pick` 3.0, no `deliver_nms`, from random weights as E467 (no stored network, no `--e271-from`).
- The log's `picked` / `picked_nodes` (tokens per frame): a pick that never thins shows there during the run.
- The delivered nodes per frame of `pick` and `champ` from the dumps; links per frame (a graph that lost its links would show here).
- Resumes, roll-backs, kills and label overflows are reported; the node gate of the final B' as E467.

## How the verdict is read
The standard rule against `champ` with the problem's guards (topo F1, junction F1, duplicates), junction recall and precision, lanes found, the own-lane reading if its scratch tool runs,
nodes and links per frame, the link length, wall time and peak memory. A KEEP is not an adoption. A TIE with half the nodes is the aimed-for result; whether it is worth having
is the owner's decision.

## What this does not do
- No speed gain: the head still works on 512 tokens.
- The choice WHICH node stays is learned only weakly: the order of two tokens has no gradient, the gradient reaches the weights through the last round of the layer.
- The pick is a fixed layer, not a learned rule; the reach is a setting.
- Event nodes are protected only as far as the head reads them as events. With the champion's weights (forward only, 40 VAL frames, the code review) about 31 % of the tokens
  that hold a GT fork, merge, entry or exit were switched off, and 8 % of the section boundaries. Junction recall, the champion's open doubt, can suffer: read it.
- `pick` differs from the control in two settings (`node_pick`, `deliver_nms` off); they are one change by design and no arm separates them.

## Plan
Code: commit b9250073 on `lane/node-pick` (from `lane/adopt-rand` f08ec7ed): `qpick`, the head's `pick`, `lane_live_data.pick_links`, the loss rows and curve sources, `stage2.node_pick`
(default off), tests. No scored file changes: the evaluator hash is main's. Passed: `test_qpick`, `test_lane_train`, `test_jtoken`, `test_lane_tokcache`, `test_qmnms`,
`test_net_layering`, `test_evaluator_hash`; a two-step probe of the trainer on real data (CPU, the champion's weights). Not yet run: `test_jlive_train`, the mutant passes.
Code review (`ar-critic`, of b9250073): **fix first**: the link labels could run through a weak duplicate that the type loss calls no node (21.8 % of the link sources with both ends
delivered had no label target, against 7.1 % without the pick). Fixed (links join picked tokens that hold a GT node), with the tests that could not fail, the refusal of
options that ignore the pick, `deliver_nms` off for the arm and the log lines.
Run from the branch (as E467); the full tests and a merge would follow only if the switch is kept (D176).
Before the start: `test_jlive_train` and a short GPU memory probe, once chat III reports that its tests, merge and adoption are done.
Budget: 2 seeds x about 3.5 h on a free card.

## Conclusion
Not run.
