# E472 `skipgap` (the champion E467 `rand` with the two soft output layers) as lane champion: doubt

The numbers hold and favour `skipgap`; nothing found is a reason to reject it. The verdict is `doubt` because the owner kept this decision (card: "No adoption without the owner"; D219: "Not in this row ... the soft output layers in the champion"; D220: no adoption), because fork nodes are traded for precision (junction recall, also on the own lane), because the reading of R1 is open, because the base config cannot produce this network, and because the layers cost about 1.5 ms per frame (+6 to +8 %). Of `skipgap` and `skipgapt04`, `skipgap` is the one to take.

## Numbers
VAL, 873 frames, 22 scenes (the judge warns: narrow below about 30 scenes), seeds 0 / 1, TEST not used (no change of `TEST_LOG.md` on the branch). "Champion" = arm `E472.rand`. All six runs: gt `graph_gt_val.pkl` 5a92e34113f3, evaluator 28e6878b464e, engine 56f4fe59f85ced30, torch 2.8.0; their snapshot 099340e5 differs in code and config from `main` ec047930 only in the base config's training keys and one test (`test_lane_train.py`).
- I re-scored the six stored dumps: all 18 `graph.*` numbers and the per-scene scores of every `result.json` come out exactly.
- The imports: all 273 tensors equal E467 `rand`'s (4e5b52d0 / 7c8115de, the champion's files); only `skip_suppress` and `close_gaps` are added to the args, with `jtoken.OUTPUT_LAYERS`' values; their thresholds are the decode's 0.3 / 0.2 / 0.6.
- The control: `E472.rand` equals the stored `E467.rand` dumps in every field of all 873 frames except the times. The layered arm differs from it only in the candidate links, the link records, the wiring's none probability and the delivered headings; cells, existence, types, kept nodes and node positions are equal.

Intervals: my paired scene bootstrap, 1000 draws, pooled seeds.

| number | champion | skipgap | skipgapt04 | skipgap - champion (95 %) | seed 0 / 1 |
|---|---|---|---|---|---|
| topo F1 (score) | 0.7561 | 0.7768 | 0.7762 | +0.0207 [+0.0173, +0.0243]; judge [+0.0173, +0.0242] | +0.0177 / +0.0236 |
| topo precision / recall | .803 / .715 | .827 / .733 | .829 / .730 | +.024 [+.019, +.029] / +.018 [+.014, +.022] | |
| junction F1 (guard) | 0.3914 | 0.4563 | 0.4691 | +0.0650 [+0.046, +0.086] | +0.064 / +0.066 |
| junction precision | 0.302 | 0.435 | 0.466 | +0.132 [+0.108, +0.161] | |
| junction recall (no guard) | 0.555 | 0.480 | 0.473 | **-0.074 [-0.088, -0.064]** | -0.076 / -0.072 |
| F1@1.0 (guard) | 0.8750 | 0.8758 | 0.8761 | +0.0008 [+0.0000, +0.0016] | +0.0008 / +0.0009 |
| lanes found (guard) | 0.7428 | 0.7482 | 0.7474 | +0.0054 [+0.0030, +0.0074] | +0.0054 / +0.0054 |
| duplicates (guard, lower) | 0.0202 | 0.0111 | 0.0122 | -0.0091 [-0.0109, -0.0071] | -0.0105 / -0.0077 |
| vertices per 100 m (guard, lower) | 15.17 | 13.16 | 12.93 | -2.01 [-2.36, -1.69] | -1.84 / -2.18 |
| F1@0.5 | 0.704 | 0.704 | 0.704 | -0.0001 [-0.002, +0.002] | |
| precision at 1 m | 0.8958 | 0.8930 | 0.8939 | -0.0028 [-0.0044, -0.0014] | -0.003 / -0.003 |
| false length share (lower) | 0.0449 | 0.0470 | 0.0465 | +0.0021 [+0.0010, +0.0033] | +0.002 / +0.002 |
| heading error, deg (lower) | 8.02 | 8.05 | 8.01 | +0.03 [-0.12, +0.19] | |

- Verdict DONE, `skipgap` KEEP, prediction +0.018 hit. Margin to each guard's break line: junction F1 +0.075, F1@1.0 +0.011, lanes found +0.015, duplicates +0.019, vertices +3.01. Champion seeds 0.7597 / 0.7526 (spread 0.007, rule 0.010); the worst `skipgap` seed is 0.0165 above the best champion seed: not at the band.
- Both validity checks of the card hold. Highest VAL topo F1 in `ledger.csv`.
- Scenes: topo F1 up in all 22 (+0.005 .. +0.037). Junction F1 down on both seeds in scenes 23 (-0.036) and 15 (-0.024); junction recall down in all 22 on both seeds (29: -0.20, 5: -0.19); F1@0.5 scene 31 -0.011. Frames (mean of seeds): topo F1 better by > 0.02 in 428, worse by > 0.02 in 2; worst single seed -0.045.
- `skipgapt04`, read beside: topo F1 -0.0006 [-0.0012, -0.0002] against `skipgap`, junction F1 +0.013, junction recall -0.008 more; it moves the short threshold (R7) and drops 538 / 563 right links with no other path (`skipgap` 60 / 59). No reason to prefer it.

**What the layers do to the links** (my diagnostic, every changed link against the GT; seeds 0 / 1)
- Removed 2,538 / 2,649 (1.7 - 1.8 % of the links): right against the GT and still reachable by another path 1,863 / 2,019; right and no other path 60 / 59; wrong or off the GT 615 / 571. Of all removed right links 97 % are replaced by a route of about the same length.
- Added 1,990 / 2,329: right 833 / 1,329; an end off the GT 1,118 / 971; across lanes 39 / 29; reversed 0. About half of the additions hang on off-GT nodes (56 / 42 %; the likely source of the small loss of precision at 1 m).
- Of the right links with no other path, 26 / 30 are long ones (median chord 25 - 28 m, up to 54 m): their probability was just above the long threshold 0.2 (median 0.22 / 0.205) and the layers push it under. This is how a crossing of an intersection disappears (k580; on the own lane k601, k618).

**Connections: not lost, slightly better**
- Movements through GT forks and merges (a delivered path from 8 m before into each branch; mine, not a scorer number): 8 m into the branch (8,485) .759 -> .789 (+.030 [+.023, +.036]); 16 m (7,111) .589 -> .624 (+.035 [+.026, +.044]). Found by the champion on both seeds and by `skipgap` on neither: 0.
- Own lane (D202, my code): recall / precision at 15 m .894 / .914 -> .907 / .934, at 30 m .853 / .877 -> .872 / .915 (all four intervals above 0). Forks with all branches .842 -> .865 (+.023 [-.003, +.067]; 174 forks, 12 scenes); none lost on both seeds, per seed lost 1 / 2, gained 4 / 7. False forks per frame .148 -> .048 (-.100 [-.140, -.062]).
- Own-lane forks by how far into each branch the test point lies (links from the ego within 46 m, 1 m): 6 m .647 -> .672 (+.026 [-.002, +.066]), 10 m .448 -> .457 (+.009 [-.014, +.040]), 16 m .368 -> .376 (+.009 [-.009, +.029]). At no depth is a fork complete in the champion on both seeds and in `skipgap` on neither. No loss of turns is shown at any depth (at 10 m per seed lost 2 / 4, gained 7 / 2; single turns do go, k638 below); neither arm completes half of the own-lane forks at 10 m.
- Own lane per frame: recall at 30 m down by >= 0.1 in 12 / 9 frames, up in 32 / 41; down on both seeds in one (k435). The linked own lane ends within 10 m in 60 / 79 -> 51 / 52 frames.
- GT lane within 30 m with nothing delivered within 2 m: 3.3 / 3.4 % -> 3.0 / 3.2 %.

**Fork nodes: fewer, also on the own lane (the trade)**
- Delivered junction points 8,343 / 8,838 -> 4,997 / 5,357; matched 2,583 / 2,610 -> 2,227 / 2,271 of 4,681.
- Of the matches lost (364 / 360), 87 - 89 % were champion branchings that existed only through links the layers removed and another path covers; the movements through exactly these junctions are found .708 / .739 -> .722 / .709. 5 % involve a removed link with no other path.
- The branching is not merely a few metres away: for 43 / 46 % of the lost ones no delivered junction point lies within 12 m, and the recall gap grows with the match tolerance (seed 0: -.076 at 3 m, -.123 at 12 m). Part of the champion's recall is density: it has a junction point within 3 m of 6.5 / 7.0 % of the GT points farther than 12 m from any junction (`skipgap` 3.3 / 3.8 %).
- Own lane: a delivered branching, reachable from the ego, within 3 m of the GT fork .615 / .523 -> .563 / .494 (pooled -.040 [-.076, +.003]); within 6 m .632 / .546 -> .575 / .500 (-.052 [-.092, -.006]). Own-lane GT junctions matched (380): .679 / .608 -> .618 / .553.
- All GT forks (1,993): a branching node within 3 m .461 / .453 -> .355 / .359; false forks per frame 7.11 -> 3.58.

**Cost**
- Time per frame, measured 2026-12-05 07:12 - 07:18 (the lead's `temp/_session_scratch_e467_layers/time_layers.py`; I checked script, output and window): the predict step's own timer (`lane_predict.measure_cost`: whole path to the delivered nodes and links, batch 1, bf16, features on the GPU before the clock, 20 warm-up frames), 873 VAL frames per pass, per seed champion / layers / layers / champion, the four files whose hashes I checked, code of `main` ec047930.
  - Pass medians, ms: seed 0 champion 21.97, 20.67, layers 22.31, 22.44; seed 1 champion 21.27, 20.41, layers 22.31, 22.59. Every layered pass is above every champion pass.
  - Added per frame (the two passes of a system averaged per frame): median +1.41 / +1.67 ms, mean +1.45 / +2.50 ms. The mean of the pass medians gives +1.06 / +1.61 ms. I take the per-frame median: **+1.4 / +1.7 ms, +6 to +8 % of about 21 ms** (by the other statistics from +1.1 to +2.5 ms). E436 measured +2.07 ms on the former champion.
  - Quiet: all 8 passes QUIET (load 0.17 - 0.87, GPU 0 % before and after, no other compute process). No research run in the window: `E475.champ` ended 07:08:28, `E475.wide` started 07:19:42, the log was written 07:18:51.
  - Limits: per-frame times are not stored, so I could not recompute the paired differences; p90 overlaps (champion 32.2 - 36.9, layers 35.7 - 41.5 ms); the champion's first pass of each seed is its slower one, so a first-pass effect would make the added time look smaller, not larger. The read-out is not timed (the same step in both).
- Parameters 2.3231 M in both arms; peak memory 94.52 -> 94.42 MiB (run records; the timing log's peaks are of a process holding both networks and say nothing per arm).
- Vertices per 100 m 13.16 are within R3's 14.3; the champion's 15.17 are not.

**The card's conclusion against the sources** (first read after my numbers; its metric table, seeds, intervals, the frame counts 342 / 432 and 7 / 11, the per-seed and 18-of-22 comparison with `flat` + layers, the whole-picture fork and false-fork rows and the own-lane rows come out)
- Two sentences of the first version did not hold ("own lane: no cost seen" without saying that this counts reachability only; the layered arms' dumps differing "only" in links and headings, while `none_cls` differs too). Both are corrected in `main` (e229cefa); I read the new text and it holds.
- The note added since (ec047930, D202's 3 m reading is too kind): its 6 / 10 / 16 m figures come out of my own code (to 0.001 of rounding). Its 3 m figures (.842 / .865) use a 30 m reach limit and the deeper ones 46 m; at 46 m the 3 m figures are .897 / .925, so the note's point holds. "Not worse at any depth" holds for the means of the seeds; seed 1 at 10 m reads .448 -> .437, and no interval at 6 m or deeper excludes 0.
- Its "Not measured: the layers' time per frame" is out of date since 07:18 (above).
- Not checked by me: the entry-exit pair row, the `flat` + layers column of the fork table, the interval of the comparison with `flat`.

**What an adoption needs**
- Recipe: no option of `jlive_train` / `lane_train` / the base config writes `skip_suppress` or `close_gaps`; the arm takes an imported file. `research adopt` would leave the recipe open, and the base config would train the champion without the layers. Needed: a delivery-only option like `deliver_nms` (written into the model's args at export, NOT into the training forward: trained behind the layers the wiring loses, E425 CUT -0.019), default off, a test that the exported args equal the measured import's, the anchor.
- R1: two hand-set steps without parameters in the inference forward that no loss reads, with a hard top-8 successor search (`topk` in `skip_suppress`) and maxima over the other candidates (`close_gaps`). R1 names neither; D204 wanted the one loss to reach "the soft output layers". `DESIGN.md` R1, R7, the chain table and the drawing change.
- R7: the read-out's thresholds are then inside the forward: a changed threshold means changed layers.
- The settings were chosen on TRAIN for the former champion's heads and not re-tuned; the gain shrinks with the network (+0.036 former champion, +0.026 `flat`, +0.021 `rand`). VAL was read often for these layers.

## Pictures
Frames by a rule written before any per-frame difference was computed (`temp/critic_e472_champion/PICTURE_RULE.md`, seed 472); its rule I (own-lane losses) was added after the numbers and before those frames were looked at. All 28 are in `temp/critic_e472_champion/pictures/`, drawn from the stored dumps; rows = seeds; columns = champion, `skipgap`, the changed links (red removed, blue added). To the eye most frames look alike: the change is a few links per frame.

The gain shows:
- `02_B_gain_scene41_k796.png`: on seed 1 the champion misses about 50 m of the oncoming lane, `skipgap` draws it (frame F1 .42 -> .69). `03_B_gain_scene41_k816.png`, `06_C_gain_other_k299.png`: a broken own lane closed on seed 1 (own recall .29 -> .94, .27 -> 1.00).
- `18_F2_junction_frame_k141.png`: a large intersection, the own lane carried across on seed 0 (own recall .29 -> .77); many long skip links across the intersection gone.
- `07_C_gain_other_k239.png`: jump links gone, a gap closed. The random sample `08` - `13`: all six slightly better (+.017 .. +.056), jump links gone and short gaps closed.

The losses:
- `00_A_loss_scene29_k566.png` (smallest-gain scene): the lanes look the same, but both GT junction matches go on seed 0: the nearest junction point moves from 0.7 - 1.2 m to 14 - 16 m while all four movements through them stay connected. The same halving of junction points: `17_F1_junction_scene29_k558.png`, `18`, `22_G_added_wrong_k560.png`.
- `01_A_loss_scene29_k580.png`: seed 1 drops a 42 m link across the intersection; a stretch of a through lane is no longer drawn there.
- `14_E_ownfork_lost_k618.png` (seed 0), `26_I_ownlane_loss_s1_k601.png` (seed 1): the own lane's straight-ahead way across an intersection is dropped (own recall .90 -> .64, 1.00 -> .71). `25_I_ownlane_loss_s0_k638.png`: the own lane's right turn dropped (1.00 -> .57). Each on one seed.
- `04_C_loss_other_k244.png` (seed 0: a false long segment far behind), `23_H_worst_seed0_k732.png` (15 added short links among stray nodes off the lanes).
- Level or small: `05`, `15`, `16`, `19`, `20`, `21`, `24`, `27` (down on both seeds on a curve with a parallel false track).

## Questions for the owner
1. Fork nodes against precision (D201 (5), D202). Does a navigation option count as there when its branch is connected, or must a branch node stand where the option opens? Connected: the layers cost next to nothing (movements through forks found more often, own-lane recall and precision up, false forks down by two thirds; single-seed losses as in k601 / k618 / k638 remain). Node: junction recall .555 -> .480 and own-lane fork nodes within 6 m about .59 -> .54. Recommendation: connected counts; if the planner reads forks from the node degree at the map's split point, do not adopt.
2. R1. Are two fixed soft steps without parameters, behind which no loss reads, with a hard top-8 search, admissible delivery steps (as the map snap and the close-token step of D167), although D204 wants the loss to reach them? Recommendation: admit them as named delivery steps and keep the end-to-end gap written in R1.
3. Adopt? D219 left the layers out. The price besides question 1 is 1.4 to 1.7 ms per frame (median, +6 to +8 %) for topo F1 +0.021, junction F1 +0.065 and fewer than 14.3 vertices per 100 m. Recommendation: yes to `skipgap` (not `skipgapt04`) if 1 and 2 are yes and that time is accepted, and only after the delivery option is built (no champion with an open recipe).

## For the lead
- Recorded in the main checkout with `--no-commit`.
- My scripts and logs: `temp/critic_e472_champion/` (CPU only, 2 threads, one process at a time, niced; no job started or stopped, no git write).
- Not checked by me: `research tests`, the anchor, TEST.
