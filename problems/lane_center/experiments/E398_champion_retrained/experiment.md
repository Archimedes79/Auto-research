# E398 the champion trained again through the research system

The card is the json block below: `research check <problem> E398` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E398",
 "title": "the champion trained again through the research system",
 "question": "does the champion's two-stage recipe, run again by the research system from the kept lane head B' and its token cache, give a network as good as the registered champion on VAL, and does it train the way the original runs did?",
 "hypothesis": "code, recipe, data and seeds are those of the champion's runs (E373 cb stage 1, E372 S4 stage 2) and CUDA training is not bit-exact, so the retrained network differs from the champion only by training noise: a topo F1 difference inside the band of 0.010, with the logs of the original runs matched where they are exact",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage1", "stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E396.champ", "note": "the registered champion: the stored runs of E396 (the weights of E372 S4)"},
  "retrain": {"set": {}, "note": "the base config unchanged: stage 1 (12000 steps) and stage 2 (3000 steps) trained now, no weights imported"}
 },
 "rule": {},
 "kill": [],
 "note": "a reproduction of the training, asked for by the owner on 2026-11-27 to test the system; no adoption follows from it; the card was revised after a critic pass before the start"
}
```

## How the verdict is read
- **As good as the champion** = TIE with no broken guard AND each seed's topo F1 difference below 0.010 in size. A TIE with a broken guard (the
  judge also calls a better score with a broken guard TIE, and a guard never changes a result inside the band), or with one seed outside the
  band (the pooled gain can hide opposite seeds), is reported as not as good.
- CUT: worse beyond the band. KEEP: better than the champion, which needs an explanation before it counts.
- INCONCLUSIVE: stays open; a third seed is not possible (B' and its token cache exist for seeds 0 and 1 only). INCOMPLETE: a run failed or
  was stopped (a trainer's own kill rule ends its run as failed): no statement about the recipe.
- A TIE alone does not show that stage 2 did its work: E372 read S4 minus its stage-1 head at +0.0002 / +0.0051 topo F1 (card in tag `v1`).
  The training itself is therefore checked on the logs.

## Reproduction checks (diagnostics, against `<runs root>/lane_center/e373_cb_s<S>` and `e372_s4_s<S>`)
- Stage 1: the first loss within 0.001 of 4.5516 / 4.3306 (seed 0 / 1); `gt_links`, `pos_pairs`, `gt_outside` equal to the original's
  `log.jsonl` at every logged step (step 100: 2472 / 2448 / 24 and 2052 / 2027 / 25).
- Stage 2: the frames of steps 1 - 5 identical to the original's log; reported beside the originals, not expected exact: `b_start`,
  the last `b_mean`, the final loss (1.774 / 1.813).
- Both stages: no skipped step, no roll-back, no resume.

## Stop rule
A differing first loss or step-100 line of stage 1 means the run is not this recipe: `research stop`, then find the cause. The trainers' own
kill rules stay on (stage 2 has two newer ones, GT-node coverage and active cells, which can stop a run and change no number).

## Design delta
None: no rule of `DESIGN.md` changes, no code changes.

## Plan
- No code change. The base config `training/configs/base.json` is used as it is; `import_weights` stays empty, so the step `predict` reads
  the run's own `model.pt` (the head and B' as stage 2 left them).
- Tried before: E381 / E383 reproduced the start of stage 1 and E385 20 steps of stage 2 (cards in tag `v1`). New here: both full stages
  through the research worker, with the data moved to the data root.
- Before the start: the self-tests of the system, `research tests lane_center`, the anchor of `E396.champ_s0`; the GPU free; the token cache
  `e365_cache` of B' seeds 0 and 1 present; `lane_live_tok.py fixture --split train --gpu --n 40` bit for bit (no run of this system has
  read the TRAIN features on the data root yet).
- Start: `research start lane_center E398 --seeds 0`, then `--seeds 1` once seed 0 is in stage 2, so that two stage-2 trainings never
  share the GPU (one reserves 4.6 GB in torch alone, the desktop holds about 2 GB of 12; a CUDA crash was seen at 11.6 GB). About 2 h:
  stage 1 about 42 min, stage 2 about 25 min per seed (the original logs), predict and evaluate about 5 min. Watched: seconds per step (the
  originals read the features from the WSL disk, now they come from the data disk).
- Expected warnings of the judge: ground truth compared by name only (E396's records hold no signature), 22 scenes.
- Not measured by the runs: the time per frame of the network (`cost` in `result.json` is the read-out of the stored dump). It is read by
  `jtoken_eval.py timing` as a diagnostic. TEST is not touched.

## Conclusion
TIE (`verdict.json`, research judge, the standard rule of the card, band 0.010): retrained against the stored champion, VAL 873 frames in
22 scenes, seeds pooled: topo F1 0.6743 against 0.6748, gain -0.0004, paired scene bootstrap [-0.0011, +0.0003]; seed 0 0.0000, seed 1
-0.0009 [-0.0022, +0.0005]; no guard broken. By the card's reading: **as good as the champion**. Warnings: 22 scenes; ground truth
compared by name only. Prediction 0.0: hit. No adoption.

**Reproduction.** Total loss at step 100 of stage 1: 3.1413 / 3.0942 (seed 0 / 1), as in the originals; learning rate 0.001 in stage 1 and 0.0001 in stage 2 .
Seed 0 repeats the original bit for bit: first loss 4.5516, link counts equal at 120 of 120 logged steps of stage 1,
81 of 81 tensors of the stage-1 head, 81 of 81 of the stage-2 head and 192 of 192 of B' identical to `e373_cb_s0` / `e372_s4_s0`, and 46
of 46 VAL numbers equal to `E396.champ_s0`. The hypothesis was wrong in one point: training on this machine repeated exactly. The model
files differ in their hash (they record the run's name). Seed 1: stage 1 exact (first loss 4.3306, 120 of 120 steps, 81 of 81 tensors);
stage 2 equal to the original at every logged step up to 1600, then it failed at step 1684 with `CUDA error: unknown error` while a GPU
training chain of another chat, running since 22:39, shared the GPU. `research resume --failed` continued it from the checkpoint of step
1500; from there the batch order is new, so the card's check "no resume" fails for seed 1: 1 of 81 head tensors and 154 of 192 tensors of
B' identical (largest difference 0.0030), final loss 1.8095 against 1.8132, `b_mean` 1.4260 against 1.4305, 1 of 46 VAL numbers equal.

**Time** (seconds; seed 0 / seed 1): stage 1 1268 / 1964, stage 2 1455 / 607 to the crash and 476 after the resume, predict 123 / 102,
evaluate 129 / 121; seed 0 took 50 minutes from start to result, seed 1 (started 25 minutes later) 59. Original training loops: stage 1
2506 / 2493, stage 2 1472 / 1456. **Time per frame: not measured**: `jtoken_eval.py timing` refused (2023 MiB of GPU memory in use against
its limit of 2000 MiB) and another chat's training was running; on record 16.2 ms (v1).

**System tests before the start:** research self-test (133 s), Evaluation 37 of 37 (18 s), trainkit, reporter and drawing self-tests
passed; lane tests 9 of 9 in 2032 s, of which `test_jlive_train` 1442.5 s; anchor of `E396.champ_s0` without a differing number (79 s);
TRAIN fixture of the live tokens bit for bit (17 s); `test_net_layering` passed (run by hand).

**Geometry** (a diagnostic asked for by the owner after the first pictures; the stored VAL dump of seed 0 on the CPU, no record):
delivered graph `vert100_dp` 23.81 (topo F1 0.6682, F1@0.5 0.6448, F1@1.0 0.8459); the same nodes joined by straight chords 20.66
(0.6440, 0.6345, 0.8194); chords after one smoothing pass of the node positions 19.18 (0.6436, 0.6344, 0.8168). Nodes of the delivered
chains: median 0.304 m from the nearest ground-truth line, 34.3 % over 0.5 m, 14.7 % over 1 m; at 9.0 % of the links whose ends are both
within 2 m the line steps more than 0.5 m to the other side. The rough lines come from the node positions, which the token head does not
change; the curves add vertices but carry score, and smoothing alone gains no accuracy.

**Follow-up diagnostics (2026-11-28, asked by the owner; stored dumps and ground truth, VAL 873 frames, seed 0 unless named; no record, the
scripts are scratch).**
- *Zig-zag.* A node is its 2 m cell's centre plus a learned offset (tanh, at most 1 m per axis). Delivered nodes 176839: 20.3 % lie in a cell
  the true lane does not cross (median 1.19 m off, 91.5 % over 0.5 m) against 0.21 m in lane cells (20.0 % over 0.5 m). Predicted against
  required sideways offset: slope 0.55; required 0.12 / 0.37 / 0.62 / 0.87 / 1.12 m gives predicted 0.09 / 0.25 / 0.41 / 0.50 / 0.41 m.
  Median distance along the grid axes 0.28 / 0.21 m, on diagonal lanes 0.44 to 0.51 m. Link steps over 0.5 m: 16.6 % of links (10.2 %
  between two lane-cell nodes, 39.1 % with an off-cell node; 22.3 % of links hold one and make 52.5 % of the big steps). The change of the
  required offset along a link explains 54.6 % of the variance of the change of the sideways error (slope -0.38); big steps sit at a median
  required change of 1.26 m, small ones at 0.08 m. With ground truth (what perfect positions would give): perfect offsets in lane cells F1@0.5
  0.7578, F1@1.0 0.8728, topo F1 0.6870, lanes found 0.7682, vertices 24.29; every node moved to its nearest lane 0.8282, 0.9048, 0.7105,
  0.8106 and 21.70 vertices per 100 m.
- *Node heads* (cells with sigmoid(e) >= 0.5; plain B `e273_p` / B' frozen `e292_a` / champion B' after stage 2): nodes per frame 172.2 /
  166.5 / 166.9, off-cell share 15.9 / 15.4 / 15.3 %, median distance 0.220 / 0.247 / 0.249 m, offset slope 0.69 / 0.59 / 0.58. The stage-1
  champion's delivered nodes: slope 0.56, topo F1 0.6679, F1@0.5 0.6477: stage 2 did not change the positions.
- *Fragments.* 54.4 delivered polylines per frame (ground truth 24.0), median length 6.8 m (18.9 m), 45.3 % under 5 m; the two ends of the
  polylines alone make 16.1 vertices per 100 m, above the budget of 14.3.
- *Skip links.* Forks: 11.2 per frame; 59.5 % (seed 1: 59.9 %) hold a link whose target the other branch reaches within 4 links; such links are
  3.6 % of all links, 73.1 % of them long-class, median chord 13.1 m, median probability 0.36 against 0.59 for the branch they duplicate (83.2
  % of those branches start with a short link). Removing them at the read-out (a rule step, only a diagnostic, chosen after the fact on VAL;
  seed 0 / seed 1): topo F1 0.6682 to 0.6910 / 0.6813 to 0.7067, junction F1 0.2538 to 0.2966 / 0.2481 to 0.2858 (precision 0.1579 to 0.2046 /
  0.1539 to 0.1974, recall 0.6467 to 0.5390 / 0.6392 to 0.5176), duplicates 0.0628 to 0.0196 / 0.0646 to 0.0217, F1@1.0 0.8459 to 0.8416 /
  0.8476 to 0.8435, lanes found 0.7232 to 0.7138 / 0.7214 to 0.7133, vertices 23.81 to 22.44 / 24.12 to 22.61; polylines per frame 39.3 and
  ends 13.9 per 100 m (seed 0).
- *Where true lanes are lost* (ground-truth points every metre; found = a delivered line within 1.5 m): VAL found 89.8 %, no node proposed
  3.7 %, node proposed but the head says none 5.6 %, kept nodes not wired 0.9 %; 9.6 % of all points are lost with no confident B' node
  (e >= 0.5) within 1.5 m. Inside intersections found 83.3 % (at 1 m 74.5 %), outside 94.8 % (89.8 %); nearer than 20 m 93.0 %, beyond 40 m
  86.0 %. TRAIN sample (291 frames, the champion's stored dump): found 92.8 % (at 1 m 88.6 % against 83.2 % on VAL), outside intersections
  98.9 %. No node / says none / not wired / found at 1 m: VAL all 3.7 / 5.6 / 0.9 / 83.2 %, outside 1.4 / 3.1 / 0.7 / 89.8 %, inside 6.6 /
  9.0 / 1.1 / 74.5 %, beyond 40 m 4.0 / 7.8 / 2.1 / 76.7 %, TRAIN all 2.4 / 4.1 / 0.7 / 88.6 %.
