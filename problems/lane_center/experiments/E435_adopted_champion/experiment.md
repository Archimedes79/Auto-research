# E435 the champion adopted under D167, measured

The card is the json block below: `research check <problem> E435` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E435",
 "title": "the champion adopted under D167, measured",
 "question": "on VAL with the evaluator of this commit: what does the champion adopted under D167 (the champion's weights with the map snap of the delivered nodes and the directional close-token step) deliver in quality, time and memory?",
 "hypothesis": "the weights are those of E433.nms and no computation of the delivered path changed since (the evaluator hash moved by the closing review's exception and input checks): per seed every graph number and per-scene score equals E433.nms exactly",
 "kind": "measure",
 "seeds": [0, 1],
 "arms": {
  "champ": {"set": {"import_weights": "runs/e430_nms_s{seed}"}, "note": "the champion's weights with args output_snap and token_nms (qthin.PRESETS dir14)"}
 },
 "note": "D167 (the owner, 2026-11-28: 'Ja, übernehmen'): the adopted network, measured to be registered as champion; the base config's stage 2 delivers the same two steps. The settings of the steps were chosen on TRAIN, the adoption rests on the VAL comparisons E428 and E430"
}
```

## Why
`research adopt` would write the arm's `import_weights` into the base config: later trainings would then fail at the predict step (their
`model.pt` differs from the imported one, `lane_predict.py`) and runs without a training would silently measure the import. The adoption is
therefore made as the owner's decision in two parts: the recipe (the base config's stage 2 delivers with the two steps, D167) and the
registration of this measured network.

## Weights
`runs/e430_nms_s{0,1}/model.pt` (sha256 736418d07d3c4e1c / a11129b46335dfd5): the champion's tensors (e9c749d6b3879794 / 56c5c8d951bbdef4),
args + `output_snap`, `token_nms`. That the recipe gives this network rests on two checks, not on a training here: stage 2 repeated the
champion's tensors bit for bit from the stored heads `e373_cb_s{seed}` (E429.retrain, at commit 94c38c591483; the training code has changed
since, by options that are off for it), and `--deliver-nms` leaves a training unchanged (`test_jlive_train`).

## Plan
- Code of the recipe committed on this branch before the start; its changed modules' tests pass there (`test_lane_train`,
  `test_net_layering`, `test_jlive_train` with its mutants); the whole suite runs after the pending merge of the core commit.
- Runs: predict and evaluate, one seed after the other on an idle GPU. TEST is not touched.

## What would refute the hypothesis
Per seed against E433.nms (topo F1 0.700721 / 0.703830, 2.323143 M parameters, 95.326 MB peak): any graph number or per-scene score differing
at all, another `gt_signature` (5a92e34113f3), another parameter count or peak memory. Then `research anchor` on E433.nms_s0 / s1 separates a
changed evaluator (its hash moved from d2dfebb49c91 to bf49712e5977) from a changed delivered path, and nothing is registered before the
difference is found. The time is reported; a run with `cost.quiet` = 0 supports no time statement.

## Design delta
R1: the step's hard cut before the head (a token invalid at existence 0.05 or below) becomes a named hard step of the chain; the output map snap
joins the delivered chain.

## Conclusion
**Measured** (`research judge`, 2026-11-29, `verdict.json`: DONE). The hypothesis holds on both seeds: the 18 graph numbers and the 22
per-scene scores equal E433.nms exactly, on checkpoints 736418d07d3c4e1c / a11129b46335dfd5 and ground truth 5a92e34113f3, evaluator
bf49712e5977; 2.323143 M parameters, 95.326 MB peak.

VAL, 873 frames in 22 scenes, seeds 0 / 1: topo F1 0.7007 / 0.7038; junction F1 0.3289 / 0.3165 (precision 0.2303 / 0.2152, recall 0.5747 /
0.5982); F1@0.5 0.6794 / 0.6853; F1@1.0 0.8518 / 0.8555; lanes found 0.7104 / 0.7173; heading error 8.87 / 9.10 deg; duplicates 0.0613 /
0.0627; vertices per 100 m 17.14 / 17.75.

Time per frame (predict, batch 1, `cost.quiet` = 1): median 21.38 / 21.03 ms, 90th percentile 46.58 / 38.74 ms.

Follows: registered as the champion under D167. Against the former champion (E427, the same weights without the two steps; graph numbers
by an earlier evaluator): topo F1 0.675 -> 0.702 and junction F1 0.251 -> 0.323, lanes found 0.722 -> 0.714 (means of the seeds).
