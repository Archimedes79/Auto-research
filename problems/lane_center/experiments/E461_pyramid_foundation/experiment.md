# E461 the pyramid without the 8 m level: the foundation of the two lane architectures

The card is the json block below: `research check lane_center E461` checks it, `research start` freezes it in the snapshot. The card is the confirming experiment (the whole chain from random
weights); it is started on the owner's word of 2026-12-03 (row D214 of `DECISIONS.md` on `main`). Everything above the card's runs is the pyramid lab's record (scratch, `temp/p0_gt_2026-12-01/`,
plan `PLAN_pyramid.md`): screening numbers, not results of the research system.

**Asked for by the owner** (2026-12-02 and 12-03, typed in the pyramid chat): train and test the pyramid, permutations, the depth of the down path, fast experiments, whether the pyramid can be
decoded into the targets; make it a foundation for the chats "Experiments I" (sigma chain) and "Experiments II" (road tokens) in which pixels see their surroundings, information propagates, and the
map is extractable from the pixels; finish quickly so the other chats can start.

```json card
{
 "id": "E461",
 "title": "the pyramid without the 8 m level: a 4 m neck of 144 channels with two rounds of self-attention",
 "question": "on VAL, through the system's runs and judge: trained from random weights in one chain (stage 0, token cache, stages 1 and 2) by the same recipe, does the lane head on the pyramid 'no8' (1 / 2 / 4 m, a 4 m neck of 144 channels, two rounds of self-attention at 4 m, no 8 m level) reach the quality of the same chain on the stored pyramid structure ('ref')?",
 "hypothesis": "the 8 m path carries almost nothing for the maps (mean replacement: lane-centre F1 -0.001 / -0.002 outside / inside intersections) and the pyramid lab trained both structures from scratch to the same pixel maps (F1 0.920 / 0.913 against 0.921 / 0.913, seed 0) and the same node decoding on the one seed both have (node F1 0.781 against 0.780), with 30 % fewer parameters and equal FLOPs; the self-attention gives every 4 m cell the whole map, which the token head may use at junctions",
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
 "note": "the same seeds, data, steps and read-out in both arms; the structure is the only setting that differs (what that means for the training of the new layers: 'What differs between the arms'). 'no8' is kept as shown only if the interval's lower end is at or above -0.010 and no guard is broken"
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
2. **Node decoding** (the real `qgraph_train` phase 3 on the lab pyramids, node head from the stored B'): node F1 0.780 (stored structure, seed 0 only: its seed-1 body is not built) / 0.781 and
   0.777 (`no8`, seeds 0 and 1), precision / recall within 2 m 0.92 / 0.89 - 0.90, gate passed. The stored B' under the same phase: 0.788: the lab pyramids are about one point behind it (a shorter recipe), so compare lab arms with each other only.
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
`feat2` / `feat4` 3 x 48 = 144 channels, key names as stored). Reasons: equal pixel maps over two seeds and equal node decoding on seed 0; every pixel sees far (90 % of the input gradient within 45 m against 17 m);
30 % fewer parameters at equal FLOPs; the structure of the owner's sketch. It is chosen for what it carries and costs, **not** for a measured gain of the lane graph: that is the card's question.
**Open gap, named:** the second direction inside intersections (above). An output for it, if trained, is an addition (new port, `no8`'s other outputs and the winner's name unchanged).

## Prediction and what would count
**0.000 topo F1** of `no8` over `ref` (range -0.010 to +0.010), junction F1 0.000 (range -0.02 to +0.03). The readings, fixed before the run (E465's):
- **Shown:** gain at or above -0.010, the interval's lower end at or above -0.010 and no guard broken. `no8` is the pyramid of the next cards (equal quality, fewer parameters, the 4 m context built in).
- **TIE, not shown free** (the interval's lower end below -0.010): `no8` is not shown. The stored structure stays the pyramid of record, `no8` stays an option of `stage0.pyr`, and the owner is asked whether
  a second pair of seeds is worth its night.
- **Refuted:** a loss of more than 0.010 on both seeds. The stored structure stays; the card does not tell why (below).

## What differs between the arms
The setting is `stage0.pyr` alone, but the new layers also get less training. The E271 part (4000 steps) trains the stored grid-head body in both arms; `load_e271` copies every tensor whose name and
shape fit, so `ref` takes stem, e1, e2, e3, d2, d1, d0 and the centre tap, and `no8` the same without e3 and d2. `no8`'s neck, its two attention rounds and `to_d` start random at the E273 part and are
trained in its phase 2 (3000 steps) and phase 7 (2000 steps) only; phases 3 to 6 there and E292's phases 3 4 5 6 9 leave the pyramid frozen (`qgraph.PHASE_TRAIN`). A TIE is therefore on the safe
side for `no8`; a loss would not separate the structure from the shorter training of its new layers.

## Cost
From E447.retrain (the same chain, 2026-12-01, two runs side by side): stage 0 about 1.3 h, a whole chain 3.5 to 4 h of wall per run. Four runs are 13 to 16 run-hours, about 8 to 9 h of wall with two
side by side (stage 0 reserves 8100 MB, `problem.json`, so the two stage-0 steps of a pair run one after the other).

## Before the start (2026-12-03)
- **Smoke of the `no8` arm** (a diagnostic, no run of the research system; folder `smoke_e461_no8_s0` on the run root): the card's `no8` settings with 40 steps per training part and no stage-0 gate
  enforced, through stage 0, tokens, stage 1, stage 2 and predict. Every step ended with exit 0, no traceback or error in a log. The B' in the stage-0 and in the stage-2 checkpoint carries `args['pyr']`
  = no8 / cm 144 / r4 2 with the keys `neck`, `top`, `to_d` and no `e3`. Peak memory of the whole card: stage 0 4562 MiB, stage 2 5466 MiB (stage 0 reserves 8100 MB). Not smoked: `evaluate` and the
  `ref` arm (the base recipe).
- **The branch is not rebased.** `lane/sigma-chain` was not in `main` at the start, so by D214 the card runs from `lane/pyramid-on-sigma` as it is. The branch lacks `main`'s `cda460d8` (D206, the sparse
  map in the GT tool), which moved the evaluator hash; the branch's is `e731a6ff80e4`. The two arms are judged alike; their numbers compare with runs on `main`, the champion included, only after those
  or these are scored again.
- The branch's fast tests passed (commit `9e54809a`). The slow tests (`research tests lane_center --all`) were not run; they are due before any merge.

## Run notes
- Started 2026-12-03 18:07 (snapshot `ea30f1abc9fd`, tag `lane_center/E461`).
- 20:49 `E461.ref_s1` failed in `tokens`: `OSError [Errno 12] Cannot allocate memory` at a flush of the token cache (800 of 8414 TRAIN frames recorded as done); test suites of other chats ran beside the
  four runs and the host ran short of memory. Resumed 20:54 (`research resume lane_center E461.ref_s1 --failed`): the cache build goes on from its progress file; no setting changed.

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

## Conclusion
Judged 2026-12-04 (`research judge lane_center E461 --write`, records commit 16edc8ee; snapshot ea30f1abc9fd). Score `graph.topo_F1`, split VAL (873 frames, 22 scenes: the judge warns that a scene
bootstrap is narrow below about 30 scenes), 2 seeds, 2000 draws, band 0.010, control `ref`. TEST not used. This section replaces the two interim sections above.

**`no8` TIE**: topo F1 0.7070 against 0.7125, **-0.0056 [-0.0119, +0.0013]** (seeds -0.0046 / -0.0065). No guard broken. **By the reading fixed before the run this is "TIE, not shown free"**: the
interval's lower end lies below -0.010, so `no8` is not shown. **The stored structure stays the pyramid of record**; `no8` stays an option of `stage0.pyr`. Not refuted either (no loss beyond 0.010).

| means of the seeds | `ref` | `no8` |
|---|---|---|
| topo F1 | 0.7125 | 0.7070 |
| junction F1 | 0.310 | 0.313 |
| F1@0.5 / F1@1.0 | 0.685 / 0.859 | 0.688 / 0.857 |
| lanes found | 0.721 | 0.714 |
| duplicates | 0.057 | 0.056 |
| vertices per 100 m | 17.57 | 17.58 |
| parameters of the delivered model (M) | 2.32 | 1.70 |
| peak GPU memory of the evaluation (MB) | 94.5 | 99.0 |

**Validity.** `ref`'s seeds are 0.0017 apart (rule: 0.010). The composed configs of the two arms differ in `stage0.pyr` and the name only. The stage-0 node gate passes in all four runs (precision /
recall within 2 m 0.92 - 0.93 / 0.90 - 0.91). The section-start report gate of stage 0 reads "not passed" twice in each of the four runs, both arms alike; it ends no run. One resume (`ref_s1`, token
cache, host out of memory, see "Run notes"), no recipe change.

**Pixel maps** (`lane_center.evaluation.pyramid_review` on each run's stage-0 lane head, 300 VAL frames, means of the seeds; outside / inside intersections):
| | `ref` | `no8` |
|---|---|---|
| lane-centre F1 | 0.914 / 0.905 | 0.914 / 0.904 |
| position error, median (m) | 0.227 / 0.292 | 0.226 / 0.291 |
| headings off by more than 30 degrees | 0.014 / 0.168 | 0.013 / 0.175 |
| road IoU / intersection IoU | 0.874 / 0.811 | 0.872 / 0.807 |

The maps are equal within about the spread of the seeds; `no8`'s intersection IoU is lower in both seeds by 0.003 - 0.007.

**Cost.** 27 % fewer parameters in the delivered model; FLOPs equal (counted in the lab, 9.35 against 9.27 GFLOP). **Milliseconds per frame were not measured on a quiet GPU** (the runs' timings are
marked not quiet), so there is no speed claim either way.

**The named gap, followed up** (lab, scratch, not part of the card's runs; `temp/p0_gt_2026-12-01/pyr_dirs.py`, seed 0, 11000 steps): a 16-bin direction output trained together with each pyramid
from random weights. Recall where two travel directions meet inside intersections, threshold 0.2: **stored 0.62, `no8` 0.65** (one heading per cell: 0.29; a head trained afterwards on frozen
features: 0.45 / 0.42). All directions inside: recall 0.82, precision 0.90, both. The maps keep their quality: lane-centre F1 outside / inside 0.921 / 0.917 (stored) and 0.920 / 0.918 (`no8`),
without the output 0.921 / 0.913 and 0.920 / 0.913. So the second direction gets into the features when it is trained as an output, with either pyramid; about a third of it is still missed. Whether
this helps the lane graph is not tested, and the output is not part of the chain's code.

**What the card does not show.** The further view of `no8` (90 % of a lane pixel's input gradient within 45 m against 17 m) was measured in the lab, not on these runs; on these runs it gives no
gain of the lane graph. What differs between the arms is also the training of the new layers (see above); a TIE is on `no8`'s safe side.

**Follows.** Nothing is adopted and nothing merged. The next cards build on the stored pyramid (the default of `stage0.pyr`). Open for the owner: whether a second pair of seeds is worth its
night. The agent's advice is no. These numbers compare with runs on `main` only after scoring again (evaluator `e731a6ff80e4`).

**What a second pair could change** (computed 2026-12-04 from the stored counts, `temp/p0_gt_2026-12-01/e461_seedpower.py`; the split rests on two seeds, so it is rough). Of the variance of a
one-seed difference, 38 % comes from which scenes are drawn and 62 % from training noise; with two seeds pooled it is 55 % / 45 %. Four seeds narrow the interval by 12 %: at the same mean the
lower end would be -0.0111, and even any number of seeds would leave it at -0.0103, below -0.010. The reading changes only if the mean moves: the new pair would have to average -0.0033 or better
(the first: -0.0056), a chance of about one in four. (This replaces the agent's earlier, uncomputed statement that the width is mostly the spread between the scenes.)
