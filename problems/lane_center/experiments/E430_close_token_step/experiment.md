# E430 the directional close-token step before the head

The card is the json block below: `research check <problem> E430` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E430",
 "title": "the directional close-token step before the head",
 "question": "on VAL: does a step that lowers the existence of a token covered by a stronger one along the lane (split and merge tokens protected) deliver a better graph, on the champion's head and on the head trained with random thinning (E429)?",
 "hypothesis": "duplicate tokens along a lane make duplicate branches and false forks; covering them raises junction precision and lowers the vertex count; the champion's head learned dense neighbours and loses some lanes (TRAIN: -0.010), the thinning-trained head keeps them",
 "prediction": 0.01,
 "kind": "compare",
 "control": "snap",
 "seeds": [0, 1],
 "arms": {
  "snap": {"from": "E428.snap", "note": "the champion with the output snap"},
  "thin": {"from": "E429.thin", "note": "the thinning-trained network with the output snap, without the step: separates the training from the step"},
  "nms": {"set": {"import_weights": "runs/e430_nms_s{seed}"}, "note": "the champion's weights with args output_snap and token_nms (qthin.PRESETS dir14)"},
  "thinnms": {"set": {"import_weights": "runs/e430_thinnms_s{seed}"}, "note": "the weights of E429.thin (head and B') with args token_nms added"}
 },
 "rule": {},
 "kill": [],
 "note": "step 3 of the chain the owner asked for on 2026-11-28 ('Mach alles'); the settings were chosen on TRAIN (champion weights, scratch probes probe18 / probe19) among 15 variants; nms is predicted first, thinnms after E429 and its import; no adoption without the owner"
}
```

## The step (`net/model/qthin.soft_nms`, off unless a run's args hold `token_nms`)
Before the head, over the 512 tokens: token i is covered by a stronger token j of its direction (cosine > 0.5) by s = sigmoid((1 - r) / 0.02),
r the elliptical distance (1.4 m along j's heading, 1.4 m sideways); x_i = 12 x max_j s x (1 - max(p_split, p_merge) of i); e_i' = e_i
exp(-x_i). The decay is differentiable in existence, positions, headings and flags; no parameter. A covered token still covers others (no
compensation: tried on TRAIN, no better). **It ends in a new hard cut before the head:** a token with e' <= 0.05 is no longer valid, so the
head does not see it; with this width the step removes about a quarter of the tokens.

## TRAIN (291 frames, champion with the output snap, seeds 0 / 1 means)
snap only: topo F1 0.740, junction F1 0.339, lanes found 0.813, vertices per 100 m 22.4; with this step: 0.757, 0.431, 0.803, 18.2. Wider
ellipses cover more and lose lanes (1.5 m: junction 0.46, lanes 0.79); a width of 0.1 covered along whole chains (topo 0.66).

## Plan
- Checks: `test_lane_net` (the step by hand, its gradient, the protection, in the network only e / e_p / valid change).
- Imports (made by a scratch script that asserts every tensor equal to the source's, args added): `runs/e430_nms_s{0,1}` from the champion's
  e9c749d6b3879794 / 56c5c8d951bbdef4 (model.pt sha256 736418d07d3c4e1c / a11129b46335dfd5); `runs/e430_thinnms_s{0,1}` from E429.thin after
  it, recorded in their `import.json`.
- Runs: predict and evaluate: `nms` first (it may share the GPU with a training: then `cost.quiet` = 0, its time is not compared), `thinnms`
  after E429. TEST is not touched.

## Prediction and what would refute it
VAL against `snap`: `nms` topo F1 +0.01, junction F1 +0.07, lanes found -0.01 (at the guard); `thinnms` lanes found within -0.005 of `snap`
and junction F1 +0.07. Refuted for `nms`: a topo F1 gain below 0.010, or junction F1 not higher on both seeds. Refuted for `thinnms`: lanes
found down more than 0.01, or junction F1 not higher on both seeds. `thin` against `snap` is E429's training alone.

## Design delta
R1: the step is a differentiable decay of the existence followed by a new hard cut before the head (valid only above 0.05): a named hard step
beside the top-K. An earlier hard token cut before the head (E399, arm `thin`) was a TIE and was removed; this one differs in being
directional, protecting forks and decaying softly into the cut.

## Conclusion
**Verdicts** (`research judge`, 2026-11-28, `verdict.json`), against `snap` (topo F1 0.6851): `nms` **KEEP**, topo F1 +0.0171 [+0.0126,
+0.0227] (seeds +0.0213 / +0.0130), no guard broken; `thinnms` **TIE**, +0.0104 [+0.0037, +0.0184], the duplicates guard broken; `thin`
(E429) TIE, -0.0089. VAL 873 frames in 22 scenes; nothing adopted.

- Means of the seeds, snap -> nms: junction F1 0.249 -> 0.323 (precision 0.155 -> 0.223, recall 0.640 -> 0.586), vertices per 100 m 21.56 ->
  17.45, duplicates 0.068 -> 0.062, lanes found 0.7214 -> 0.7139, F1@0.5 0.685 -> 0.682, heading 9.10 -> 8.99 deg.
- snap -> thinnms: lanes found 0.7214 -> 0.7330, junction F1 0.272 (recall 0.682), duplicates 0.092, vertices 19.96.
- Predictions: `nms` met on all three; `thinnms` keeps more lanes than predicted, its junction gain (+0.022) is far below +0.07. Neither
  refutation condition is met.
- Times not compared: the predict steps ran while trainings used the GPU (`cost.quiet` = 0).
- Learned: the step is the gain, on the champion's weights without training; thinning in training buys lanes and costs junction precision.
- Follows: `nms` is the best candidate so far; adoption is the owner's decision. Its time is measured on an idle GPU before that.
