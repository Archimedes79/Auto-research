# E461 the pyramid without the 8 m level: the foundation of the two lane architectures

The card is the json block below: `research check lane_center E461` checks it, `research start` freezes it in the snapshot. The card is the confirming experiment (the whole chain from random
weights) and is **not started**; its start is the owner's word. Everything above the card's runs is the pyramid lab's record (scratch, `temp/p0_gt_2026-12-01/`, plan `PLAN_pyramid.md`): screening
numbers, not results of the research system.

**Asked for by the owner** (2026-12-02 and 12-03, typed in the pyramid chat): train and test the pyramid, permutations, the depth of the down path, fast experiments, whether the pyramid can be
decoded into the targets; make it a foundation for the chats "Experiments I" (sigma chain) and "Experiments II" (road tokens) in which pixels see their surroundings, information propagates, and the
map is extractable from the pixels; finish quickly so the other chats can start.

```json card
{
 "id": "E461",
 "title": "the pyramid without the 8 m level: a 4 m neck of 144 channels with two rounds of self-attention",
 "question": "on VAL, through the system's runs and judge: trained from random weights in one chain (stage 0, token cache, stages 1 and 2) by the same recipe, does the lane head on the pyramid 'no8' (1 / 2 / 4 m, a 4 m neck of 144 channels, two rounds of self-attention at 4 m, no 8 m level) reach the quality of the same chain on the stored pyramid structure ('ref')?",
 "hypothesis": "the 8 m path carries almost nothing for the maps (mean replacement: lane-centre F1 -0.001 / -0.002 outside / inside intersections) and the pyramid lab trained both structures from scratch to the same pixel maps (F1 0.920 / 0.913 against 0.921 / 0.913) and the same node decoding (node F1 0.781 against 0.780), with 30 % fewer parameters and equal FLOPs; the self-attention gives every 4 m cell the whole map, which the token head may use at junctions",
 "prediction": 0.0,
 "kind": "compare",
 "control": "ref",
 "seeds": [0, 1],
 "steps": ["stage0", "tokens", "stage1", "stage2", "predict", "evaluate"],
 "arms": {
  "ref": {"set": {"stage0": {"enabled": 1}, "tokens": {"enabled": 1}}, "note": "the control: the base recipe from random weights with the stored pyramid structure (E271 head, E273 p, E292 a)"},
  "no8": {"set": {"stage0": {"enabled": 1, "pyr": "no8=1,cm=144,r4=2"}, "tokens": {"enabled": 1}}, "note": "the same recipe with the pyramid no8n144x2: every part of stage 0 builds it, the E271 grid head fills the layers that fit (stem, e1, e2, d1, d0, the lane-centre tap)"}
 },
 "rule": {"max_seed_spread": 0.01},
 "note": "the same seeds, data, steps and read-out in both arms; the structure is the only difference. A TIE at equal cost is the expected result and keeps 'no8' as the foundation for its fewer parameters"
}
```

## Why
- The lane head's maps and nodes come from a pyramid whose 8 m level was refined with the rest but carries little (lab, U1: mean replacement of the 8 m path moves the lane-centre F1 by
  -0.001 / -0.002 and the share of headings off by more than 30 degrees by +0.2 / +0.8 points; the 4 m skip carries the context: inside F1 -0.023, intersection IoU 0.811 -> 0.746).
- The owner's sketch is a pyramid of 1 / 2 / 4 m with self-attention on top; the architectures A (sigma chain) and B (road tokens) both start from it.

## What was seen before (pyramid lab, scratch: 3000 TRAIN frames, 300 VAL frames, stage-0 pixel loss without the coverage / precision / budget terms of the centre map; never TEST)
1. **No structure moves the pixel maps by more than 0.003 F1, trained from scratch** (11000 steps at batch 4): the stored structure, extra residual blocks in the down path, self-attention on the
   8 m level, no 8 m level with a 144 or 192 channel neck and two rounds of self-attention. Both seeds of the two finalists, lane-centre F1 outside / inside intersections: stored structure 0.921 / 0.913
   and 0.918 / 0.912, `no8` 0.920 / 0.913 and 0.918 / 0.912: the seed spread is as large as the difference. Finetuning from the stored weights shows the same picture.
2. **Node decoding** (the real `qgraph_train` phase 3 on the lab pyramids, node head from the stored B'): node F1 0.780 (stored structure) / 0.781 (`no8`, seed 1 0.777), precision / recall within
   2 m 0.92 / 0.89 - 0.90, gate passed. The stored B' under the same phase: 0.788: the lab pyramids are about one point behind it (a shorter recipe), so compare lab arms with each other only.
3. **Cost** (counted on the code, FLOPs per frame): stored structure 2.10 M parameters / 9.35 GFLOP; `no8` 1.47 M (-30 %) / 9.27 GFLOP. Milliseconds not measured.
4. **Pixels see much further in `no8`** (effective receptive field of a lane pixel's logit, absolute input gradient, 40 pixels of 8 VAL frames, GroupNorm statistics detached so only convolutions
   and attention carry the gradient): half of it within 6.2 m (stored structure 4.6 m), **90 % within 45 m (17 m), 24 % from beyond 20 m (7 %)**. The two rounds of self-attention at 4 m give every cell
   the whole frame. (With live GroupNorm statistics every structure seems to see far: the normalisation runs over the whole frame; those numbers are not used.)

## Lab: is the map in the pixels?
Per 1 m cell the lane's travel directions are what a map needs: outside intersections one, inside often two or more. GT point directions recovered (16 bins, +-1 bin), precision of what is claimed,
VAL 300 frames, stored structure / `no8` (both from scratch, seed 0):
| read from | outside recall | outside precision | inside recall | inside precision | recall where two directions meet |
|---|---|---|---|---|---|
| the one heading of the current taps | 0.94 / 0.93 | 0.92 / 0.92 | 0.78 / 0.78 | 0.82 / 0.83 | 0.29 / 0.29 |
| a small head trained on the frozen 1 m features (threshold 0.2) | 0.89 / 0.87 | 0.93 / 0.93 | 0.78 / 0.77 | 0.81 / 0.81 | 0.45 / 0.42 |
| both together (head at 0.3) | 0.94 / 0.93 | 0.93 / 0.93 | 0.81 / 0.80 | 0.83 / 0.84 | 0.37 / 0.34 |
Reading: outside intersections the map is in the pixels (position error median 0.23 m, heading 3 degrees, directions 93 - 94 %). **Inside intersections the second direction is largely not there**:
the pyramid is trained with one heading per cell, so its features hold one; a head trained afterwards recovers only part. This is a gap of the training target, not of the structure (both structures
read alike). The next step, not yet run: the 16-bin multi-label direction output trained WITH the pyramid from scratch (a new output port, off by default); lab time about 25 minutes of GPU per arm.

## Conclusion of the lab (interim, until the card has run)
**The foundation for architectures A and B is the pyramid `no8` = `stage0.pyr` "no8=1,cm=144,r4=2"** (1 / 2 / 4 m, a 4 m neck of 144 channels, two rounds of self-attention, no 8 m level;
`feat2` / `feat4` 3 x 48 = 144 channels, key names as stored). Reasons: equal maps and node decoding over two seeds; every pixel sees far (90 % of the input gradient within 45 m against 17 m);
30 % fewer parameters at equal FLOPs; the structure of the owner's sketch. It is chosen for what it carries and costs, **not** for a measured gain of the lane graph: that is the card's question.
**Open gap, named:** the second direction inside intersections (above). An output for it, if trained, is an addition (new port, `no8`'s other outputs and the winner's name unchanged).

## Prediction and what would count
**0.000 topo F1** of `no8` over `ref` (range -0.010 to +0.010), junction F1 0.000 (range -0.02 to +0.03). A TIE at equal or smaller cost keeps `no8` as the pyramid of the next cards (fewer
parameters, the sketch's structure, the 4 m context built in). A loss of more than 0.010 on both seeds refutes it: the 8 m level or the stored pyramid's lineage matters in the chain.

## Validity checks (before any verdict is used)
- The seeds of `ref` are within 0.010 topo F1 of each other (`max_seed_spread`).
- The composed configs of the two arms differ in `stage0.pyr` and the name only.
- Both runs' stage-0 gates pass (node precision / recall within 2 m 0.75 / 0.5); a failed gate ends the run and is reported, not repaired.
- Clean runs: no rollback, no resume that changes a recipe.

## Read beside the verdict (diagnostics, no verdict)
- The pixel-output review `lane_center.evaluation.pyramid_review` on each run's stage-0 B': inside / outside intersections (centre F1, heading error, position error, road / intersection IoU).
- Parameters, FLOPs, milliseconds per frame on a quiet GPU.

## Design delta
- R-rows touched: R6 (stage 0's pyramid: a structure option is a setting, `stage0.pyr`; the default is the stored pyramid value for value), R3 (cost: equal FLOPs). The port contract: `feat2` /
  `feat4` keep their channel count (3 x width) and key names; the checkpoint carries `args['pyr']`.
- Code: `net/model/pyr_top.py`, `PyramidHead` options, `QGraph(pyr=)`, `qgraph_train --pyr`, `stage0.pyr` (lane_train, base.json), `evaluation/pyramid_review.py` (branch `lane/pyramid-on-sigma`:
  `lane/sigma-chain` + the pyramid commits).

## Hand-over (interim, until the card has run)
The lab bodies of the candidate exist as B'-style run folders on the run root (`pyrlab/<arm>_scratch_s<seed>_s<seed>_e293/model.pt`, stage 0 phases 3 4 5 6 9 on the lab pyramid); they are scratch
(not in the research records) and are pinned by sha256 by the cards that read them.
