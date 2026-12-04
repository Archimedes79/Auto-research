# E467 `rand` as lane champion (against E441.curves = E466.champ, beside E457 `flat`): doubt

The numbers hold and favour `rand` over the champion and over `flat`; nothing found is a reason to reject it. The verdict is `doubt` because the owner kept this decision ("the adoption is asked again after the card", D215; card: a KEEP is not an adoption), because junction recall is traded for precision, and because a condition of the card is still open (code not merged, mutant pass not run to its end). Of `rand` and `flat`, `rand` is the one to take.

## Numbers
VAL, 873 frames, 22 scenes (the judge warns: narrow below about 30 scenes), seeds 0 / 1, TEST not used. All six runs: gt `graph_gt_val.pkl` 5a92e34113f3, evaluator 518b1fbe4116, same engine and torch. I re-scored the six stored dumps with the branch's code: all 18 `graph.*` numbers of every `result.json` come out exactly. The control's `model.pt` is E441.curves' (4d516b0c / 2315c9d6). Intervals: my paired scene bootstrap, 1000 draws, pooled seeds.

| number | champion | flat | rand | rand - champion (95 %) | seed 0 / 1 | rand - flat (95 %) |
|---|---|---|---|---|---|---|
| topo F1 (score) | 0.7048 | 0.7414 | 0.7561 | +0.0514 [+0.0390, +0.0627]; judge [+0.0392, +0.0636] | +0.0574 / +0.0453 | +0.0147 [+0.0081, +0.0214] |
| junction F1 (guard) | 0.3123 | 0.3494 | 0.3913 | +0.0790 [+0.0605, +0.0997] | +0.080 / +0.078 | +0.0418 [+0.0282, +0.0566] |
| F1@1.0 (guard) | 0.8556 | 0.8693 | 0.8750 | +0.0194 [+0.0128, +0.0264] | +0.023 / +0.016 | +0.0057 [+0.0021, +0.0100] |
| lanes found (guard) | 0.7166 | 0.7373 | 0.7428 | +0.0263 [+0.0136, +0.0410] | +0.033 / +0.020 | +0.0055 [-0.0028, +0.0135] |
| duplicates (guard, lower) | 0.0648 | 0.0339 | 0.0202 | -0.0446 [-0.0578, -0.0339] | -0.040 / -0.049 | -0.0137 [-0.0188, -0.0094] |
| vertices per 100 m (guard, lower) | 17.45 | 16.52 | 15.17 | -2.28 [-2.67, -1.86] | -2.20 / -2.35 | -1.35 [-1.69, -1.06] |
| topo precision / recall | .733 / .678 | .782 / .705 | .803 / .715 | +.069 / +.037 | | +.021 / +.010 |
| junction recall (no guard) | 0.594 | 0.585 | 0.555 | -0.039 [-0.078, +0.005] | -0.023 / -0.056 | -0.030 [-0.059, -0.001] |
| junction precision | 0.212 | 0.249 | 0.302 | +0.090 [+0.072, +0.111] | | +0.053 [+0.043, +0.064] |
| heading error, deg (lower) | 8.74 | 8.43 | 8.02 | -0.72 [-1.39, +0.10] | -0.32 / -1.12 | -0.41 [-0.82, -0.05] |

- Verdict DONE, `rand` KEEP, no guard broken. Margin to each break line: junction F1 +0.089, F1@1.0 +0.029, lanes found +0.036, duplicates +0.055, vertices +3.28. Seeds: champion 0.7022 / 0.7072, rand 0.7597 / 0.7526 (spread 0.007, rule 0.010); the worst rand seed is 0.045 above the best champion seed, so the gain is not at the band. Over `flat` it is 1.5 bands (all four seed pairs +0.011 .. +0.019).
- Card: prediction +0.025 (-0.030 .. +0.040) missed upward; its refutation "rand above flat" is met. `rand` differs from `flat` in two settings (`b_init`; `pyr_lr_mult` 0.2 -> 1.0), so "the E271 start costs something" is not shown.
- From random weights, checked: I rebuilt B' from each seed on the CPU, all 192 tensors of both start files are equal to it (pyramid 57 of 57); no stored E271 or champion tensor is in them; `e271_sha256` None; log "no stored network"; training frames 8,414 TRAIN tokens, 0 of VAL. No kill rule met, no roll-back, no skipped step. Seed 0 crashed once (CUDA, step 2780) and resumed from 2500. Decode, snap, close-token settings and all 273 tensor names and shapes equal the champion's.
- Own lane (D202, my code), champion -> rand: recall at 30 m .805 -> .853 (+.048 [+.020, +.078]), precision .785 -> .877 (+.093 [+.057, +.130]); at 15 m .862 -> .894 and .864 -> .914 (both intervals above 0). Forks with all branches .828 / .741 -> .868 / .816 (pooled +.058 [-.044, +.173]; 174 forks in 12 scenes); false forks per frame .32 -> .15. Against `flat`: precision at 30 m +.044 [+.019, +.075], recall and forks level, false forks -.097. Forks that both champion seeds have and neither rand seed: 2 (k12, k856); the reverse: 2.
- Own lane near the car (my diagnostic): linked own lane ends within 10 m in 102 / 82 of 873 frames (champion), 75 / 71 (flat), 60 / 79 (rand). Within 5 m on BOTH seeds: 26, 9, 18.
- Junction recall, where it goes (my diagnostics): delivered junction points 12,325 / 13,938 (champion), 11,251 / 10,711 (flat), 8,343 / 8,838 (rand) for 4,681 GT instances. The loss is off the own lane (own lane, 380: champion .629 / .695, rand .679 / .608; others, 4,301: .570 / .606 -> .541 / .553) and at every range. Movements through GT forks and merges (a delivered path from 8 m before to 8 m into each branch, 8,485 movements; not a number of the scorer): champion .719, flat .749, rand .759; rand - champion +.041 [+.015, +.068]. What is lost is a branch node within 3 m of the true one, not the connection.
- Worse behind the mean: topo F1 only in scene 23 (-0.040; seeds -0.027 / -0.052; there junction F1 -0.146, junction recall -0.48 of 25 GT junctions, lanes found -0.058). Junction recall lower by > 0.01 in 17 of 22 scenes, 13 on both seeds (31: -0.21, 33: -0.18, 3: -0.13). Heading error worse by > 1 deg in scenes 1, 11, 15 (15: +3.0). Against `flat`: lanes found lower in 7 scenes (at most -0.028). Frames with topo F1 better by > 0.05: 404, worse: 33 (against flat 162 / 56).
- Near the car, GT lane within 30 m with nothing delivered within 2 m: champion 6.0 / 5.3 %, flat 3.8 / 4.2 %, rand 3.3 / 3.4 %. Per seed, 26 / 38 frames have 20 m or more newly uncovered against the champion (117 / 100 the other way).
- Cost at inference: parameters 2.3231 M and peak 94.52 MiB equal. Both rand runs are quiet: 21.0 / 20.3 ms median (p90 33 / 38). The control runs were not quiet; quiet runs of the same architecture (E435.champ) 21.4 / 21.0 ms: no cost seen.
- Cost of training: seed 1 in one piece 183 min, seed 0 about 191 min in two, 9.75 GB reserved (no other training fits beside it); the champion's chain 142 / 154 min (E447). Not measured quiet.

## Pictures
Frames by a rule written before drawing (`temp/critic_e467_champion/PICTURE_RULE.md`, seed 467). Pictures in `temp/critic_e467_champion/pictures/`, from the stored dumps; rows = seeds, columns = champion, flat, rand.

The gain shows, on both seeds:
- `02_B_gain_scene37_k733.png`, `03_B_gain_scene37_k714.png`: large intersection, the champion leaves crossing lanes out; rand covers them (frame F1 +0.23, +0.18), as `flat` does.
- `06_C_gain_other_k242.png`, `07_C_gain_other_k161.png`: fewer stray and doubled links; in k161 rand has the own lane through the crossing on both seeds, the champion on neither.
- Random sample (`08` - `13`): five of six better by 0.07 - 0.11, mostly the same kind; `10_D_random_k460.png` level.

The losses:
- `00_A_loss_scene23_k471.png`, `01_A_loss_scene23_k462.png`, `25_H_loss_vs_flat_k469.png`: a straight road. Rand has gaps the champion does not have and in k469 / k471 draws a false diagonal between two lanes; k471 seed 1 breaks the own lane.
- `04_C_loss_other_k796.png`: rand seed 1 delivers nothing on the oncoming lane for about 35 m around the car (51 m of GT within 30 m uncovered, champion 0); frames 793 and 797 have the like (counted, not drawn). Seed 0 covers the lane. `flat` seed 1 failed on the same frame.
- `28_I_worst_seed0_k266.png`, `24_H_loss_vs_flat_k271.png`: false crossing links beside a loop road; k266 seed 0 also misses lane stretches (0.48 against 0.74).
- `18_F2_intersection_k536.png`: rand seed 0 misses stretches of through lanes; fewer junctions matched (6 and 6 against 8 and 12 of 15). `05_C_loss_other_k311.png`: turn arms missing or unconnected (topo recall .54 / .44 against .77 / .73).
- Own lane: `16_E_ownfork_lost_k856.png` one branch missing on both rand seeds (champion has both); `15_E_ownfork_lost_k13.png` seed 0, `14_E_ownfork_lost_k307.png` seed 1 lose it. `20` - `23` (`*_G_ownlane_*`) with `30_reach_from_ego.png`: the line is often drawn but the link chain stops 5 - 9 m ahead (k219 s0, k488 s1, k816 s1, k13 s0). The champion breaks the same way too, and more often (counts above).

## Questions for the owner
1. **Is E467 `rand` to be the lane champion** (asked as D215 says)? Recommendation: yes, `rand` and not `flat`: higher topo and junction F1, fewer duplicates and vertices, better own-lane precision, learned from random weights (D204), and the base config can hold its recipe.
2. **Fewer junction points at the right place:** junction recall 0.594 -> 0.555 (lower in 17 of 22 scenes), junction precision 0.212 -> 0.302. Accepted? Recommendation: yes (D201: precision first; the own lane does not lose; connections through junctions are found more often). It does mean fewer split points within 3 m of the true one.
3. **What comes with it:** R6 becomes "one run from random weights"; B''s link, section, map-encoder and assignment heads are not trained, so E443's map assignment cannot start from this network (Q-2026-12-01d); the pixel maps learn point targets and event nodes get no node position target (R14, Q-2026-11-29a); each later arm on this base costs over 3 h per seed with the GPU to itself. Accepted? Recommendation: yes; rebuild the assignment on this base if it is still wanted.
4. **Soft output layers:** `flat` with them (E468 `skipgap`, same evaluator and GT, its records; not paired by me) reads topo F1 0.768, junction F1 0.419, junction recall 0.479, against `rand`'s 0.756 / 0.391 / 0.555. They are not measured on `rand`. Recommendation: do not wait; decide on `rand` without layers and measure them on it afterwards (no training).

## For the lead
- Not recorded: the brief forbade tracked files. From the work tree's `autoresearch/`: `python3 -m research review lane_center E467 rand --verdict doubt --report /mnt/c/Auto-research/temp/critic_e467_champion/review_rand.md --by ar-critic`.
- Before an adoption: merge `lane/e467-start` into `main` with the full tests. The card says they follow: on 12-03 the mutant pass of `test_jlive_train` was stopped before its end, and the fast tests and `test_qgraph_train` queued behind it did not run (`temp/_session_scratch_e467/`). `main` (D218) changes the same files and the evaluator (28e6878b464e): the rand runs' anchor on `main` must give the records' numbers.
- Recipe: `champions.base_settings` on the branch (read only) takes `rand`'s settings, no `--recipe` needed. `adopt` copies `training/architecture.svg`, which draws stages 0 - 2: redraw it for the one run.
- The card's `## Conclusion` is empty: prediction missed upward; the two-setting difference to `flat`; seed 0 `resumed_at` 2500; own lane; junction recall; scene 23; time and memory.
- Not checked by me: `research tests`, the anchor, a timing of champion and rand side by side on an idle GPU, main's evaluator (not used), TEST. Trained and scored on the stored GT (D195 / D205: a comparison).
- My scripts and logs: `temp/critic_e467_champion/`.
