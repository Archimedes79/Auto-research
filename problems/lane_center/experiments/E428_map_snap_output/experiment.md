# E428 the delivered nodes snapped onto the pixel map

The card is the json block below: `research check <problem> E428` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E428",
 "title": "the delivered nodes snapped onto the pixel map",
 "question": "on VAL: does the champion deliver a better graph when its delivered node positions and directions are moved softly onto the pyramid's 1 m pixel map (and the directions blended with the chords of its short links), without any training?",
 "hypothesis": "the 2 m node head places nodes with an offset it shrinks (zig-zag), while the pixel map beside it holds the line within 0.33 m (median, TRAIN) and its heading (cos 0.998); reading the map at each delivered node raises F1 at 0.5 m and topo F1 and lowers the heading error and the vertex count; the wiring is not touched",
 "prediction": 0.015,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "arms": {
  "champ": {"from": "E427.champ", "note": "the champion as measured on this evaluator"},
  "snap": {"set": {"import_weights": "runs/e428_snap_s{seed}"}, "note": "the champion's weights with args output_snap (qsnap.PRESETS map: sigma 1 m, 3 x 3 pixels, chord share 0.8)"}
 },
 "rule": {},
 "kill": [],
 "note": "step 1 of the chain the owner asked for on 2026-11-28 ('Mach alles'); an output step without a parameter, differentiable (D165, R1); settings chosen on TRAIN (scratch probes probe15 / probe16, no record); times of runs that share the GPU are not compared; no adoption without the owner"
}
```

## Why
The node head predicts one node per 2 m cell with an offset it shrinks toward the cell centre (E398 follow-up, VAL, seed 0: slope 0.55
against the needed offset), so neighbouring nodes miss the lane to different sides. The pyramid's pixel map is read by the node head only for the line
probability and the event heats; its heading and offset channels are used by nothing in the delivered graph.

## The step (`net/model/qsnap.py`, off unless a run's args hold `output_snap`)
After the head: each token reads the 3 x 3 pixels around it; pixel k weighs p_k x exp(-d_k^2 / 2) x max(0, h_k . d); the position moves to
the weighted line points with confidence w / (w + 0.1), the direction blends with the weighted map heading, then with the chords of the
token's short links weighted by their probabilities (share 0.8 x m / (m + 0.2)). The head reads the unmoved tokens, so its wiring is the
champion's bit for bit; only the delivered positions and directions change.

## TRAIN (291 frames, seeds 0 / 1 means; this code, scratch)
champion: topo F1 0.721, F1@0.5 0.740, lanes found 0.805, heading error 11.12 deg; snap with chord share 0.8: 0.740, 0.796, 0.813,
7.79 deg; vertices per 100 m 25.3 -> 22.4; junction F1 unchanged (0.339). The snap before the head (the head reading moved tokens) lowered
junction F1 by 0.09 and is not part of this experiment.

## Plan
- Checks: `test_lane_net` (the map snap and the chord blend against pixel-by-pixel references, the wiring untouched, graph() and the predict
  step deliver the moved nodes, mutants), `research tests lane_center`.
- Imports: `runs/e428_snap_s{0,1}/model.pt` = the champion's weights and B' tensors, args + `output_snap`; model.pt sha256 3a5b1364fe04f540 /
  f9eef2711d5199cb, made from the E427 checkpoints e9c749d6b3879794 / 56c5c8d951bbdef4 (their `import.json` records both; made by a scratch
  script that asserts every tensor equal).
- Runs: predict and evaluate of `snap` on both seeds (`champ` reused from E427), one seed after the other on an idle GPU. TEST is not touched.
- After predict, checked by script before the numbers are read: the links (`cand`), `pnone` and `keep` of every dumped frame of `snap` equal
  those of E427.champ bit for bit (the changed `lane_net` and `lane_predict` are not in the evaluator hash).

## Prediction and what would refute it
VAL against `champ`: topo F1 +0.015, F1@0.5 +0.05, heading error -3 deg, junction F1 within 0.002. Refuted: a topo F1 gain below the band
(0.010), or junction F1 lower by more than 0.005.

## Design delta
R1: the output gains a parameter-free differentiable step that reads the pyramid's pixel map; no hard step is added.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
