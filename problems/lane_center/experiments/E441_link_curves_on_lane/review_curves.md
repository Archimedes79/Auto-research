# Champion review: E441.curves against E435.champ (run in the comparison as E436.champ). Verdict: doubt

## Numbers

**Looked at:** the E441 card and `verdict.json`, the `result.json` and `config.json` of both arms, both seeds, `champions/lane_center`, the `lateral_eval.json` files, the curves training and predict logs, DESIGN.md and both DECISIONS.md. I re-scored the four stored VAL dumps on the CPU (12 numbers per run equal `result.json` to below 3e-14) and ran the judge's paired scene bootstrap (2000 draws, seed 0) also on the guards. Scripts, logs and pictures: `C:\Auto-research\temp\critic_e441_champion\` (scratch, not in git).

**Comparability:** VAL, 873 frames, 22 scenes, 2 seeds; the same evaluator (bf49712e5977), GT signature (5a92e34113f3) and engine. The control's weights and numbers equal the registered E435.champ. The configs differ in `stage2.head_run`, `node_pos none`, `curve_weight 1`, `gpu_mb.stage2` and the empty import; decode and delivery steps are the same. TEST not used.

**Score and guards** (curves minus champion):

| metric | pooled [95 %] | seed 0 / seed 1 | guard |
|---|---|---|---|
| topo F1 (0.7023 to 0.7048) | +0.0025 [-0.0003, +0.0051] | +0.0015 / +0.0034 | score, band 0.010: TIE |
| junction F1 (0.3224 to 0.3123) | **-0.0102 [-0.0185, -0.0042]** | -0.0125 [-0.0209, -0.0062] / -0.0080 [-0.0177, -0.0009] | max drop 0.01: **broken by 0.0002** |
| F1@1.0 | +0.0019 | +0.0006 / +0.0032 | holds |
| lanes found | +0.0027 | -0.0007 / +0.0061 | holds |
| duplicates (lower better) | +0.0028 [-0.0003, +0.0068] | +0.0005 / +0.0050 [+0.0009, +0.0103] | holds, margin 0.0072 pooled |
| vertices per 100 m | +0.002 | -0.006 / +0.005 | holds |

**Beside the guards, pooled:** F1@0.5 +0.0027 [+0.0009, +0.0046]; heading error -0.24 deg [-0.36, -0.14]; topo recall +0.0050 [+0.0014, +0.0084], topo precision -0.0005; junction precision -0.0106 [-0.0184, -0.0052], junction recall +0.0077 [-0.0027, +0.0175]. The gains are small and repeatable over scenes, all well under 0.01.

**The junction loss**
- It is not scene noise: none of 2000 draws favours curves, and both seeds are worse.
- Its size sits on the guard line. Leaving out scene 31 alone gives -0.0078, scene 42 alone -0.0088, so the breach of 0.0002 is not robust; the loss itself is the firmer finding. Without both scenes: -0.0091 / -0.0032.
- Behind the mean: 13 of 22 scenes are worse on both seeds, 4 better on both; 10 lose more than 0.01 (mean of seeds).
- **Scene 31: -0.093 / -0.087** (0.566 to 0.473, 0.614 to 0.527). Precision falls (0.46 to 0.36, 0.54 to 0.44) and so does recall (0.725 to 0.700, 0.713 to 0.650). The card's "recall holds or rises" is true pooled only. Scene 42: -0.032 / -0.040.
- Predicted junction points +5.5 % / +7.1 %; matched 2690 to 2690 and 2800 to 2872; false points +647 / +852. Most of the extra ones are far from any GT junction: over 8 m +535 / +407, 3-8 m +107 / +359, second points within 3 m +5 / +86.
- Redundant skip links (a to c beside a to b to c) rise from 4271 to 4831 and from 4775 to 5487. The short class rises 53 % on both seeds, the long class 6 %.
- With these links removed, junction F1 is champion / curves 0.3811 / 0.3803 and 0.3755 / 0.3776 (`temp\lane_qual\review_skip.py`), so they carry the difference. This is no fix: it is a rule step (R1) and junction recall falls by about 0.10 or more in all four runs. Why training makes more of them is not tested.
- The two extra scripts: `review_pics.py` asserts junction P / R equal to `result.json` (its docstring names the lane worktree, its shell script uses the main checkout). `review_skip.py` has a correct skip definition, its as-delivered numbers equal the records and its skip totals equal mine. I did not recompute its without-skip numbers.

**Per scene and frame, topo F1:** 9 scenes better on both seeds, 4 worse on both; only scene 15 loses more than 0.01 in the mean (-0.0149 / -0.0095). Per frame (mean of seeds): 465 better, 387 worse, median +0.0017, 5 % / 95 % at -0.038 / +0.041.

**Mechanism and the card's conditions**
- Against `nopos` the bars are hit: drawn curves -0.102 / -0.097 m, node head -0.097 / -0.092 m.
- The null clause is refuted: `nopos` moves the node head +0.086 / +0.078 m from the champion (bar +0.010).
- Against the champion (no bar): node head 0.2327 / 0.2300 against 0.2440 / 0.2446 m. **Delivered nodes 0.2125 / 0.2078 against 0.2141 / 0.2101 m** (-0.002, less than the champion's seed spread of 0.004); delivered curves -0.003 m. E438's lateral loss gave 0.008 / 0.010 m at the node head without a junction cost.
- The card names a candidate only as "a TIE without a broken guard and with the mechanism hit". **Neither holds.**

**Cost:** parameters (2.323 M) and peak memory (95.3 MB) equal. Time not compared: curves has `cost.quiet 0` (champion's quiet record 21.4 / 21.0 ms). Equal inference time is expected from the same network, not measured. Stage 2 reserves 4.63 GB in training; the arm asks 6000 MiB against 4800.

**Rules, decisions, limits**
- Q-2026-11-29a (do event nodes lose their point?) is still under Open in the problem's DECISIONS.md. The card reads D177 (2) as its answer; I found no decided row saying so.
- D177 is built in part. Link and type labels still come from tokens matched to GT nodes (R8), stage 0 and 1 were trained with point targets, the delivered nodes are placed by the map snap on a point-trained pixel map, and the section assignment was not run.
- The control is stored weights. The last bit-exact stage-2 repeat of the champion I found cited is at commit 94c38c59 (E429.retrain); training code changed since, and E441 has no retrain of the champion at its own snapshot.
- 22 scenes (the bootstrap is narrow), 2 seeds.
- Card text: `snap_along` seed 1 is 0.1585 in `lateral_eval.json`, written as 0.159 (trivial). The other verdict, guard and mechanism numbers I compared hold.
- For an adoption: a TIE needs `adopt --by-hand --decision D<n>` whatever the review says. The arm's `stage2.head_run e373_cb_s{seed}` takes stored weights, so the recipe stays open without `--recipe`.

## Pictures

Champion left, curves right. Counts are junctions matched / false.

**The eight prepared pictures** (`C:\Auto-research\temp\lane_qual\review_e441\`). I re-derived their frame picks from my own scoring (extra-false, median, p75, seed 1) and checked the two scene picks against `result.json`; they follow the written rule. Half of them are chosen for the worst rise in false points, and there is no seeded sample.

| picture (scene, frame) | champion to curves | what differs |
|---|---|---|
| s0_extra_false_1 (42, 835) | 3/5 to 3/17 | geometry looks the same; false points in pairs and triples on straight lanes |
| s0_extra_false_2 (11, 205) | 4/3 to 6/14 | curves closes a left-turn gap and finds 2 more junctions; many false points on plain lanes |
| s0_extra_false_3 (5, 79) | 1/8 to 1/18 | same lines, small breaks differ; false points on straight lanes |
| s0_typical_median (9, 185) | 3/10 to 3/11 | practically identical |
| s0_typical_p75 (11, 236) | 3/12 to 1/15 | two true junctions lost, one long new link |
| s0_topo_worst_scene (15, 297) | 2/12 to 2/13 | nearly identical; a new gap in the right lane |
| s0_topo_best_scene (7, 138) | 7/15 to 6/18 | the scene's +0.014 does not show in this frame |
| s1_extra_false_1 (21, 397) | 3/16 to 2/31 | same geometry; false points doubled along straight lanes |

**My pictures** (`C:\Auto-research\temp\critic_e441_champion\`), rules fixed in the scripts before looking.

- **A, seeded sample** (`default_rng(441)`, 4 frames):
  - 87 (scene 5): 0/4 to 0/2 on seed 0, with two new gaps in curves; 1/7 to 1/4 on seed 1, near identical.
  - 514 (25): 7/12 to 7/11 and 4/7 to 4/10; same lanes, single turn and cross links differ both ways.
  - 178 (9): 3/12 to 5/10; curves somewhat better.
  - 478 (25): 3/15 to 2/12; curves loses turn connections from the ego lane.
- **B, largest fall in false points:** 219 (11) 3/25 to 3/11, clearly fewer redundant points. 354 (17) 11/47 to 10/36, fewer false points, some turn branches gone.
- **C, largest per-frame topo F1 changes** (drawn on seed 1):
  - Loss 286 (15): looks alike except 4 more false points; the larger loss is on seed 0, not drawn.
  - Loss 795 (41): curves opens a long gap in the western lane.
  - Gain 433 (21): curves bridges one gap; the same zig-zag.
  - Gain 796 (41): curves bridges a long gap in the eastern lane.
  - The neighbouring frames 795 and 796 show long gaps going opposite ways: links switching on and off, no steady difference.
- **D, scenes with the largest pooled topo change** (seed 1): 297 (15) 2/11 to 2/15, same geometry. 217 (11) 4/23 to 5/28, one more junction, a row of new false points on the western lane.
- **E, skip links in red:** 835 (seed 0) 3 to 7, 397 (seed 1) 7 to 14. The added ones are mostly short links lying on top of straight chains, which explains false junctions that cannot be seen in the line drawing.
- **F, scenes with the largest junction change:**
  - Loss, 615 (31): 4/4 to 3/6 and 5/4 to 3/6. **On both seeds curves drops turn connections the champion draws**; on seed 0 most branches of the upper merge are gone. This is a visible loss of connectivity, not only extra points.
  - Gain, 98 (5): 1/10 to 1/10 and 1/7 to 1/10; one gap bridged on seed 0, one kink gone on seed 1, no junction gain visible in this frame.

**Overall:** I see no difference in how close the lines lie to the true lanes, and the zig-zag looks the same; the measured heading and F1@0.5 gains do not show by eye. What shows is links appearing and disappearing in both directions, more redundant links, and in scene 31 lost turns.

## Verdict

**doubt.** This is not an accept, and I advise keeping E435.champ for now. The score is a TIE, the junction F1 guard is broken, junction precision is repeatably worse (with turns lost in scene 31), the card's two conditions for a candidate are not met, and the delivered nodes are practically no closer to the lanes, which was the design's aim. I do not say reject because the owner has ordered this design as the base at a performance tie (D175 (1), D177 (5)), the breach is 0.0002 with an interval on both sides of the guard line, small gains stand against it (F1@0.5, heading, topo recall), and whether the order covers that is the owner's to decide. It would move towards adoption if the owner decides in a D row to take the junction cost, knowing the above, or if a new two-seed run without the growth of redundant links keeps junction F1 within the guard on both seeds and the card's conditions are met. It would become a reject if the owner holds the guard as written and the arm is put forward unchanged.

## Questions for the owner

1. Does "make it the base even at a performance tie" (D177 (5)) cover an arm whose junction F1 is 0.010 lower (guard broken by 0.0002; interval -0.018 to -0.004; scene 31 -0.09), or must junctions be repaired first?
2. Q-2026-11-29a: does D177 (2) mean that event nodes (split, merge, entry, exit and so on) get no position target either, as the card assumed? E438 kept their point and had no junction cost; whether that is the cause here is not tested.
3. Should this partial step become the base now (stage 2 only; labels and earlier stages still use GT node positions; no section assignment; delivered positions 0.002 m closer), or wait for the next D177 step or E440?
