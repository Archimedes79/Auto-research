# E457 `flat` as lane champion (against E441.curves = E466.champ): doubt

The numbers hold and favour `flat`; nothing found is a reason to reject it. The verdict is `doubt` because declaring it settles things only the owner can settle (last two sections). Of the two KEEP arms `flat` is the one to take: higher than `ramp` and simpler.

## Numbers
VAL, 873 frames, 22 scenes (the judge warns: narrow below about 30 scenes), seeds 0 / 1, TEST not used. All six runs: gt `graph_gt_val.pkl` 5a92e34113f3, evaluator 518b1fbe4116, same engine and torch. I re-scored the six stored dumps with that evaluator: every `graph.*` number of every `result.json` comes out exactly. The control's `model.pt` is byte for byte E441.curves' (4d516b0c / 2315c9d6).

| number (pooled seeds) | champion | flat | flat - champion, my scene bootstrap (95 %) | seed 0 / seed 1 |
|---|---|---|---|---|
| topo F1 (score) | 0.7048 | 0.7414 | +0.0366 [+0.0279, +0.0446]; judge [+0.0280, +0.0448] | +0.0395 / +0.0338 |
| junction F1 (guard) | 0.3123 | 0.3494 | +0.0372 [+0.0258, +0.0502] | +0.0302 / +0.0439 |
| F1@1.0 (guard) | 0.8556 | 0.8693 | +0.0137 [+0.0086, +0.0190] | +0.0186 / +0.0089 |
| lanes found (guard) | 0.7166 | 0.7373 | +0.0207 [+0.0093, +0.0331] | +0.0277 / +0.0138 |
| duplicates (guard, lower better) | 0.0648 | 0.0339 | -0.0309 [-0.0395, -0.0235] | -0.0267 / -0.0350 |
| vertices per 100 m (guard, lower better) | 17.45 | 16.52 | -0.93 [-1.29, -0.49] | -0.42 / -1.43 |
| junction recall (no guard) | 0.594 | 0.585 | -0.010 [-0.041, +0.021] | +0.015 / -0.034 |
| junction precision | 0.212 | 0.249 | +0.037 [+0.027, +0.050] | |
| heading error, deg (lower better) | 8.74 | 8.43 | -0.31 [-0.79, +0.24] | +0.18 / -0.80 |

- Verdict DONE, `flat` KEEP, no guard broken; every guard moves the good way, so the margin to each break line is the whole gain plus its allowance (0.01; vertices 1.0). Champion seeds 0.7022 / 0.7072 (spread 0.005, rule 0.010), flat 0.7417 / 0.7411. The gain is 3.7 bands: not at the noise band.
- Against `ramp` (also KEEP, 0.7308): `flat` +0.0106 [+0.0056, +0.0154] topo F1, junction recall +0.032 [+0.012, +0.050]; `ramp` loses junction recall against the champion (-0.041 [-0.065, -0.018]).
- The card predicted -0.060 (-0.150 .. 0.0) for `flat`; the result is outside that range, and its refutation "flat above ramp" is met. Because of the surprise I checked: the run's frame list is the 8,414 TRAIN tokens (0 in VAL); the VAL node gate runs in eval mode and only feeds kill rules; the decode, snap and close-token settings and all tensor names and shapes equal the champion's; the champion chain retrained from random weights on today's labels (E447, re-scored by me as a diagnostic) gives 0.7123 / 0.7082, and `flat` is +0.031 [+0.024, +0.039] above it, so the gain is not just a retraining. What in the one run causes the gain is not isolated by any control.
- Own-lane reading (D202), computed by my own code (it reproduces the scratch `ego457.json`): recall at 30 m 0.805 -> 0.834 (+0.029 [+0.001, +0.060]), precision at 30 m 0.785 -> 0.833 (+0.049 [+0.031, +0.064]), at 15 m 0.862 -> 0.878 / 0.864 -> 0.882 (intervals include 0); forks complete 0.828 / 0.741 -> 0.874 / 0.816 (pooled +0.060 [-0.024, +0.150]; 174 forks in 12 scenes); false forks per frame 0.32 -> 0.25. Per seed, forks the champion has complete and `flat` has not: 7 and 14 (the other way round: 15 and 27). No fork that both champion seeds have complete is missed by both `flat` seeds; 3 the other way round (D201 (5): no net removal).
- Own lane near the car (my diagnostic): frames of 873 where the linked own lane ends within 5 m: 65 / 56 champion, 43 / 35 `flat`; within 10 m: 102 / 82 against 75 / 71.
- Scenes worse behind the mean: only scene 23 loses more than the band in topo F1 (-0.037; seeds -0.028 / -0.046) and in junction F1 (-0.076, junction recall -0.32, few junctions there). Junction recall is more than 0.01 lower in 12 of 22 scenes (29: -0.15, 33: -0.13, 41: -0.12). Lanes found lower by more than 0.01 in scenes 3, 23, 33, 41 (at most -0.030). Own-lane recall at 30 m lower by 0.055 - 0.070 in scenes 7, 21, 23, 41. Frames with topo F1 better by > 0.05: 281, worse: 37.
- Cost at inference: parameters 2.3231 M and peak 94.52 MiB equal. Time: only `flat` seed 1 is quiet (20.5 ms median, p90 32.7; seed 0 24.3 not quiet); the control runs were not quiet (54.9 / 55.1), so this comparison has no champion time. Quiet runs of the same architecture elsewhere (E435.champ 21.4 / 21.0 ms) show no sign of a cost; a side-by-side timing was not possible (GPU in use).
- Cost of training: `flat` stage 2 about 201 min (seed 1, one piece) plus the 14 min grid head, 6.9 - 7.0 GB allocated, 9,400 MiB reserved (no other training fits beside it); the champion's chain took 142 / 154 min (E447, stage 0 8,100 MiB reserved). About 40 - 50 % longer (neither measured quiet: indicative).
- Card's checks: final node gate precision 0.929 / 0.930, recall 0.921 / 0.922 (stage-0 bars 0.75 / 0.5); no kill, no rollback, no skipped step. `flat` seed 0 crashed three times with a CUDA error and was resumed (steps 10000, 10500, 10500; `ramp` seed 1 once, at 2000); its score equals seed 1's, which never stopped. Junction positions are not worse without any node position target (matched junctions, median distance 0.92 / 0.90 m against 0.93 / 0.90 m).

## Pictures
Frames by a rule written before drawing (`temp/critic_e457_champion/PICTURE_RULE.md`, seed 457); G was added after the numbers, also by rule. Panels: champion s0, flat s0, champion s1, flat s1; GT of the scorer; pictures in `temp/critic_e457_champion/pictures/`. They are from the stored dumps.

The gain shows:
- `02_B_gain_scene7_k150.png`, `07_C_gain_other_k242.png` (= `09_D_random_k242.png`), `06_C_gain_other_k733.png`: fewer stray and doubled links in intersections, lanes closed where the champion leaves holes, on both seeds (frame F1 +0.12, +0.20, +0.22).
- `03_B_gain_scene7_k121.png`: champion seed 0 misses stretches of two lanes and draws a false cross link; `flat` covers those two (seed 0 has a gap of its own on the own lane).
- `10_D_random_k257.png`, `12_D_random_k731.png`: small gains of the same kind. `08_D_random_k65.png`, `11_D_random_k330.png`, `13_D_random_k839.png`: no clear difference.

The losses:
- `00_A_loss_scene23_k447.png`, `01_A_loss_scene23_k460.png`: two straight lanes that the champion delivers whole; `flat` leaves gaps (mostly seed 1) and in k447 (seed 0) draws a false link between them.
- `04_C_loss_other_k796.png`: `flat` seed 1 delivers nothing on the own and the neighbour lane over about 50 m around the car; seed 0 and the champion have them. One seed, one frame, but the worst single failure seen.
- `05_C_loss_other_k765.png`: `flat` seed 0 misses crossing lanes the champion covers (144 against 167 nodes).
- `17_F_junction_scene29_k556.png`: fewer junctions matched (3, 4 against 5, 6 of 8) at the same lane coverage.
- `14_E_ownfork_lost_k852.png`, `15_E_ownfork_lost_k12.png`, `16_E_ownfork_lost_k626.png`: own-lane branches missing on one seed (k12 seed 0 both, k626 seed 1 one).
- `18` - `21` (`*_G_ownlane_*`) with `30_reach_from_ego.png`: in these four frames where only `flat` loses the own lane, the line is drawn on but the link chain stops 3 - 11 m ahead of the car; k626 seed 1 lacks the turn branch. The champion has such breaks too, more often (count above).

## Questions for the owner
1. **Is "stored grid head + one run" acceptable as the champion?** The pyramid starts from `runs/e271_a_s{seed}/model.pt`, trained 2026-11-03 outside the research system by pre-rewrite code. It is not one run from random weights (the owner's word of 2026-12-02 as PLAN_one_step.md records it: the end product is one network from scratch in one run). The base config cannot make it, so the champion would be declared with an open recipe. Options: (a) adopt now with an open recipe, keep those two files as champion weights, and card the in-run grid head; (b) first make the run train its own start, measure, then decide. Recommendation: (a).
2. **D205 says a KEEP "is reviewed as D171 says and asked".** E457 was queued the same evening but is not one of the cards D205 lists. I read it as covering E457; so: make `flat` the champion?
3. **Map assignment (D184, open question Q-2026-12-01d).** The one run does not train B''s link, section, map-encoder and assignment heads, so E443's assignment cannot start from this network. Is a champion without them wanted now, with E443.e2e dropped or rebuilt on `flat`?
4. **R14, R6 and training cost.** The single stage trains the pixel centre map on point targets (R14 asks lateral in every stage; this mode has no option), and event nodes get no node position target at any time (the champion's B' got one in stage 0; touches Q-2026-11-29a). R6 becomes "grid head, then one run", on the stored GT (D195 / D205 read stored-GT training as a comparison), and each later arm on this base costs about 3.4 h per seed alone on the GPU. Accepted?

## For the lead (not questions for the owner)
- Do not adopt with `--recipe '{}'`: it would write `stage2.b_init e271` without `e271_from` into the base config, and every base run stops at the trainer's assert (`jlive_train.py:222`). Without `--recipe` the base config stays and the recipe is open.
- The card's `## Conclusion` is still empty and its Design delta says the dropped heads and R14 are "said in the verdict": write them there, with the resumes, own lane, gates, time and memory.
- `adopt` copies `training/architecture.svg` into `champions/`: it draws the three-stage chain, not this one.
- Not checked by me: `research tests`, the anchor test, a quiet timing of both on one GPU, which GT version the grid head was trained on.
