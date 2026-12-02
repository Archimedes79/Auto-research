# G0 of the card E458 (road tokens): oracle headroom on the champion's stored VAL read-out

Date 2026-12-02. CPU only, no training, no GPU, no repo file edited (everything is in `temp/g0_2026-12-02/`). Input: `runs/E441.curves_s0` and `_s1`, `token_val_live.pkl`, 873 VAL frames.
Code: the `lane_center` package of the worktree `lane/road-tokens` (evaluator hash `bf49712e5977`, the same as in the ledger rows of E441), road store `9ad1d4ce30-r2`.

## Verdict

**The gate is not passed, by a wide margin, and no road-level link filter can pass it** (the label ceiling below is +0.009 / +0.011 topo F1; G0 measures only the use "delete delivered links", see caveat 4).
- Levels as specified (exact 2 m, coarse 4 m, predicted): **topo F1 -0.12 / -0.19 / -0.12** (seed 0; seed 1 the same), junction F1 -0.02 to -0.04. Both seeds the same sign: down. The cause is the
  "ON the graph" test, not the connectivity: 27 % (exact) and 31 % (coarse) of the kept tokens are not ON, so 28 % / 36 % of the delivered links go, **a quarter to a third of the RIGHT links with them**.
- With a tolerant ON test (4 m, or the 3 x 3 block of cells) and with "delete only a link of two ON tokens that the level does not connect" (exact, coarse, predicted, coarse_t, both seeds, both uses): **topo F1 -0.007 .. +0.001, junction F1 -0.005 .. +0.008**.
- **The ceiling of any link filter**: delete every delivered link that the GT calls wrong (23 400 of 155 000 links, 15 %), no road level needed: **topo F1 +0.0090 (seed 0), +0.0108 (seed 1)**, 95 % scene
  interval above 0 but far below +0.02; junction F1 -0.022 / -0.019. Deleting the wrong-way links alone: +0.0000 / +0.0001. So the headroom of "the road level forbids wrong links" is at most about +0.01 topo F1.
- Gate (coarse, +0.02 topo F1 or +0.05 junction F1, both seeds the same sign): **FAIL** (`coarse` as specified: -0.187 / -0.186 topo, -0.028 / -0.024 junction with the re-pick; tolerant `coarse_t`: +0.0000 / +0.0004 topo,
  +0.0014 / +0.0024 junction). `predicted` (seed 0): -0.117 topo as specified, -0.002 with reach only. Per the plan: below the threshold the plan stops here.

## 1. Reproduction (the sanity gate): exact

The stored dump went through the evaluator's own route (`adapter.LaneSubject` -> D115 read-out `lane_readout.graph` -> `adapter.LaneGraph.frame` per frame -> `.reduce`). Max |difference| to the `result.json` of the runs: 2.5e-14 (float noise).

| key | seed 0 here = recorded | seed 1 here = recorded |
|---|---|---|
| topo F1 | 0.702236 | 0.707236 |
| junction F1 | 0.316359 | 0.308502 |
| F1@1.0 | 0.852340 | 0.858722 |
| lanes found | 0.709665 | 0.723444 |
| dup_frac | 0.061805 | 0.067717 |
| vert100_dp | 17.1353 | 17.7552 |

My own loop (`RO.graph` per frame) gives the same links and nodes as the Subject's, asserted frame by frame. Delivered links: 155 417 (seed 0), 158 330 (seed 1).

## 2. The table (VAL, 873 frames; d = variant - base with the 95 % interval of the evaluator's paired scene bootstrap, 22 scenes, 1000 draws)

`filter` = delete the delivered links the level does not allow. `repickB` = remove the disallowed candidates, renormalise (the none mass = 1 - the source's stored mass, so the unseen sub-0.05 mass stays), D115 decode again.
`repickA` = the same with the unseen mass of a source that lost a link removed too (upper bound of the approximation). Rows of the specified levels first, then the sensitivity rows, then the ceiling.

### Seed 0 (base: topo 0.7022, junction 0.3164, F1@1.0 0.8523, lanes found 0.7097, dup_frac 0.0618)

| variant | topo F1 | d topo [95 %] | junction F1 | d junction | F1@1.0 | lanes found | dup_frac | links removed / added |
|---|---|---|---|---|---|---|---|---|
| **exact** filter | 0.5787 | -0.1236 [-0.176, -0.077] | 0.2880 | -0.0284 | 0.7300 | 0.5023 | 0.0565 | 44 143 / 0 |
| exact repickB | 0.5841 | -0.1181 [-0.168, -0.073] | 0.2956 | -0.0207 | 0.7390 | 0.5108 | 0.0601 | 44 143 / 829 |
| exact repickA | 0.5859 | -0.1163 [-0.166, -0.073] | 0.2992 | -0.0172 | 0.7417 | 0.5133 | 0.0632 | 44 143 / 1 087 |
| **coarse** filter | 0.5021 | -0.2001 [-0.256, -0.145] | 0.2756 | -0.0408 | 0.6831 | 0.4247 | 0.0490 | 55 694 / 0 |
| coarse repickB | 0.5150 | -0.1873 [-0.241, -0.134] | 0.2887 | -0.0277 | 0.6972 | 0.4361 | 0.0523 | 55 694 / 1 301 |
| coarse repickA | 0.5171 | -0.1851 [-0.238, -0.133] | 0.2910 | -0.0254 | 0.7006 | 0.4394 | 0.0567 | 55 694 / 1 621 |
| **predicted** filter | 0.5795 | -0.1227 [-0.178, -0.076] | 0.2855 | -0.0308 | 0.7244 | 0.5098 | 0.0545 | 36 281 / 0 |
| predicted repickB | 0.5852 | -0.1170 [-0.170, -0.072] | 0.2926 | -0.0237 | 0.7335 | 0.5181 | 0.0589 | 36 281 / 849 |
| predicted repickA | 0.5862 | -0.1160 [-0.169, -0.071] | 0.2950 | -0.0213 | 0.7360 | 0.5202 | 0.0617 | 36 281 / 1 127 |
| exact_r4 (ON within 4 m) filter | 0.6955 | -0.0067 [-0.015, -0.0004] | 0.3232 | +0.0069 | 0.8501 | 0.6821 | 0.0603 | 6 974 / 0 |
| exact_r4 repickB | 0.6962 | -0.0061 [-0.014, +0.0000] | 0.3229 | +0.0066 | 0.8509 | 0.6839 | 0.0611 | 6 974 / 203 |
| coarse_t (tolerant cells) filter | 0.7024 | +0.0001 [-0.0006, +0.0007] | 0.3182 | +0.0019 | 0.8545 | 0.7079 | 0.0612 | 1 576 / 0 |
| coarse_t repickB | 0.7022 | -0.0000 [-0.0009, +0.0007] | 0.3177 | +0.0014 | 0.8546 | 0.7082 | 0.0613 | 1 576 / 62 |
| exact_reach filter | 0.7027 | +0.0005 [-0.0006, +0.0017] | 0.3160 | -0.0003 | 0.8515 | 0.7066 | 0.0611 | 366 / 0 |
| exact_reach repickB | 0.7034 | +0.0012 [-0.0000, +0.0028] | 0.3173 | +0.0009 | 0.8527 | 0.7087 | 0.0615 | 366 / 128 |
| coarse_reach filter | 0.7003 | -0.0019 [-0.0040, +0.0002] | 0.3116 | -0.0047 | 0.8508 | 0.7013 | 0.0604 | 2 001 / 0 |
| coarse_reach repickB | 0.7017 | -0.0005 [-0.0023, +0.0016] | 0.3137 | -0.0027 | 0.8522 | 0.7042 | 0.0613 | 2 001 / 318 |
| coarse_t_reach repickB | 0.7024 | +0.0002 [-0.0000, +0.0006] | 0.3163 | -0.0001 | 0.8524 | 0.7091 | 0.0613 | 148 / 31 |
| predicted_reach filter | 0.6997 | -0.0025 [-0.0047, -0.0010] | 0.3111 | -0.0053 | 0.8500 | 0.7034 | 0.0606 | 458 / 0 |
| predicted_reach repickB | 0.7004 | -0.0019 [-0.0038, -0.0004] | 0.3128 | -0.0036 | 0.8512 | 0.7060 | 0.0616 | 458 / 173 |
| CEILING: delete all wrong links | 0.7112 | +0.0090 [+0.0030, +0.0152] | 0.2941 | -0.0222 | 0.8669 | 0.6770 | 0.0446 | 23 386 / 0 |
| ceiling: delete the off-GT links | 0.7111 | +0.0089 [+0.0046, +0.0147] | 0.3269 | +0.0105 | 0.8817 | 0.7075 | 0.0634 | 16 987 / 0 |
| ceiling: delete the wrong-way links | 0.7022 | -0.0000 [-0.0002, +0.0001] | 0.3163 | -0.0001 | 0.8508 | 0.7065 | 0.0620 | 861 / 0 |
| ceiling: delete wrong-way + other wrong | 0.7035 | +0.0012 [-0.0037, +0.0058] | 0.2874 | -0.0289 | 0.8350 | 0.6792 | 0.0456 | 6 399 / 0 |

### Seed 1 (base: topo 0.7072, junction 0.3085, F1@1.0 0.8587, lanes found 0.7234, dup_frac 0.0677; no `predicted`: the stored graphs are the road head of seed 0 only)

| variant | topo F1 | d topo [95 %] | junction F1 | d junction | F1@1.0 | lanes found | dup_frac | links removed / added |
|---|---|---|---|---|---|---|---|---|
| **exact** filter | 0.5892 | -0.1180 [-0.171, -0.073] | 0.2874 | -0.0211 | 0.7373 | 0.5114 | 0.0561 | 45 067 / 0 |
| exact repickB | 0.5958 | -0.1115 [-0.161, -0.069] | 0.2953 | -0.0132 | 0.7479 | 0.5202 | 0.0600 | 45 067 / 897 |
| exact repickA | 0.5974 | -0.1099 [-0.157, -0.068] | 0.2993 | -0.0092 | 0.7510 | 0.5223 | 0.0630 | 45 067 / 1 196 |
| **coarse** filter | 0.5099 | -0.1973 [-0.250, -0.143] | 0.2704 | -0.0381 | 0.6888 | 0.4318 | 0.0527 | 57 086 / 0 |
| coarse repickB | 0.5210 | -0.1863 [-0.239, -0.132] | 0.2849 | -0.0236 | 0.7026 | 0.4437 | 0.0586 | 57 086 / 1 363 |
| coarse repickA | 0.5230 | -0.1842 [-0.235, -0.130] | 0.2899 | -0.0186 | 0.7066 | 0.4467 | 0.0633 | 57 086 / 1 731 |
| exact_r4 filter | 0.7022 | -0.0050 [-0.0114, +0.0008] | 0.3165 | +0.0080 | 0.8567 | 0.6940 | 0.0657 | 7 208 / 0 |
| exact_r4 repickB | 0.7027 | -0.0046 [-0.0108, +0.0008] | 0.3164 | +0.0079 | 0.8579 | 0.6963 | 0.0663 | 7 208 / 236 |
| coarse_t filter | 0.7078 | +0.0005 [-0.0002, +0.0015] | 0.3114 | +0.0029 | 0.8607 | 0.7215 | 0.0676 | 1 598 / 0 |
| coarse_t repickB | 0.7076 | +0.0004 [-0.0005, +0.0013] | 0.3109 | +0.0024 | 0.8607 | 0.7222 | 0.0676 | 1 598 / 55 |
| exact_reach filter | 0.7074 | +0.0001 [-0.0019, +0.0021] | 0.3088 | +0.0003 | 0.8574 | 0.7187 | 0.0661 | 513 / 0 |
| exact_reach repickB | 0.7081 | +0.0009 [-0.0010, +0.0029] | 0.3094 | +0.0009 | 0.8585 | 0.7205 | 0.0666 | 513 / 147 |
| coarse_reach filter | 0.7058 | -0.0014 [-0.0038, +0.0008] | 0.3083 | -0.0002 | 0.8569 | 0.7135 | 0.0653 | 2 185 / 0 |
| coarse_reach repickB | 0.7066 | -0.0006 [-0.0029, +0.0017] | 0.3099 | +0.0014 | 0.8580 | 0.7158 | 0.0664 | 2 185 / 311 |
| coarse_t_reach repickB | 0.7078 | +0.0006 [+0.0002, +0.0012] | 0.3095 | +0.0010 | 0.8588 | 0.7228 | 0.0676 | 148 / 19 |
| CEILING: delete all wrong links | 0.7180 | +0.0108 [+0.0035, +0.0193] | 0.2896 | -0.0189 | 0.8729 | 0.6855 | 0.0539 | 23 359 / 0 |
| ceiling: delete the off-GT links | 0.7171 | +0.0099 [+0.0059, +0.0151] | 0.3203 | +0.0118 | 0.8874 | 0.7205 | 0.0703 | 16 773 / 0 |
| ceiling: delete the wrong-way links | 0.7073 | +0.0001 [-0.0001, +0.0004] | 0.3085 | -0.0000 | 0.8568 | 0.7202 | 0.0678 | 969 / 0 |
| ceiling: delete wrong-way + other wrong | 0.7089 | +0.0016 [-0.0033, +0.0065] | 0.2834 | -0.0251 | 0.8418 | 0.6877 | 0.0562 | 6 586 / 0 |

(Every number of both seeds, with the paired intervals of junction F1 and the removal counts per level, is in `out/tables.md`; the raw numbers in `out/g0_seed*.json`, `out/ceiling_seed*.json`.)

## 3. The wrong links and what each level removes (filter; `ON` rate = share of the kept tokens that are ON the level)

A delivered link is WRONG when its curve (the Hermite curve the delivery draws) is not on a GT lane path: **seed 0: 155 417 delivered links, right 85.0 %, wrong way 0.6 % (861), off the GT lanes 10.9 % (16 987), other wrong 3.6 % (5 538)**;
seed 1: 158 330 links, right 85.2 %, wrong way 0.6 % (969), off the GT lanes 10.6 % (16 773), other wrong 3.5 % (5 617).

Seed 0 (seed 1 within 1 percentage point everywhere; table 3 of `out/tables.md`):

| level | ON rate | links removed | an end not ON / not connected | wrong way removed (of 861) | off GT removed (of 16 987) | other wrong removed (of 5 538) | RIGHT removed (of 132 031) |
|---|---|---|---|---|---|---|---|
| exact (2 m, 60 deg) | 72.7 % | 44 143 | 43 777 / 366 | 785 | 8 950 | 2 471 | **31 937 (24 %)** |
| coarse (cell has a road) | 69.3 % | 55 694 | 53 693 / 2 001 | 408 | 8 798 | 2 722 | **43 766 (33 %)** |
| predicted (seed 0 only) | 78.4 % | 36 281 | 35 823 / 458 | 227 | 3 259 | 2 090 | **30 705 (23 %)** |
| exact_r4 (4 m) | 95.0 % | 6 974 | 6 726 / 248 | 537 | 3 781 | 627 | 2 029 (1.5 %) |
| coarse_t (3 x 3 cells, 1.5 x steps) | 98.9 % | 1 576 | 1 428 / 148 | 2 | 1 390 | 120 | 64 |
| exact_reach | 72.7 % | 366 | 0 / 366 | 3 | 42 | 266 | 55 |
| coarse_reach | 69.3 % | 2 001 | 0 / 2 001 | 266 | 794 | 446 | 495 |
| predicted_reach | 78.4 % | 458 | 0 / 458 | 5 | 64 | 224 | 165 |

Reading: beside the wrong-way links the specified levels delete 43 000 - 54 000 links of tokens that are not ON (noise tokens, but mostly right links of lanes more than 2 m from the road line) and only 366 / 2 001 / 458 links of two ON
tokens that the level does not connect. What a road level can say about direction and connection (wrong way, wrong turn, unconnected carriageways) concerns 861 + a part of 5 538 links of 155 000; the rest of the wrong links lies
off the GT lanes (nodes where the lane GT has nothing; 10.9 %), where a road level says "off the road" only partly.

## 4. Split by frames (seed 0 / seed 1; table 4 of `out/tables.md`)

89 % of the VAL frames (780 of 873) have at least one GT junction point (the scorer's degree >= 3 points of the frame, median 6), so "with / without a junction" splits 780 / 93; a second split at 6 or more points
("heavy", 464 frames) is added. The evaluator scores any frame set (`LaneGraph.reduce` of the frame counts), so the split is exact, not an approximation.
- The specified levels lose in every subset (topo -0.10 .. -0.23: it is the ON test).
- Tolerant level `coarse_t` repickB: topo with GT junction -0.0001 / +0.0003, without +0.0016 / +0.0024; heavy -0.0003 / +0.0000, light +0.0005 / +0.0013; junction F1 on the junction frames +0.0013 / +0.0024.
- `exact_reach` repickB: topo with junction +0.0010 / +0.0007, without +0.0064 / +0.0054 (93 frames); heavy +0.0006 / -0.0002, light +0.0026 / +0.0030.
No subset reaches +0.01; the intersection frames gain least.

## 5. Definitions as used (what `g0.py` does)

- Frames, GT, scoring: `adapter.frames_of("val")`; the delivered graph per frame by `lane_readout.graph(tokens, frame, valid, D115)` (link 0.3 short / 0.2 long, keep p_none < 0.6, no none gate); the numbers by `adapter.LaneGraph().frame(sample, pred)` + `.reduce`
  (lean scorer, as the evaluation step); intervals by `qgraph_eval.paired` and `jtoken_eval.paired_junction` over the 22 scenes. Token positions and headings: the dump's own `tokens_np` (`pos`, `dirv`; the dump holds no refined `pos`, so the tokens' are the delivered ones).
- **exact**: roads and connection curves of `road_graph(load_road(token))` resampled every 1 m as directed lines, road a -> its curve -> road b joined. A token is ON when a line point lies within 2.0 m and its heading is within 60 deg of the token's `dirv`. A link i -> j
  is allowed when both ends are ON and a directed path along the lines leads from a point near i to a point near j of at most 1.5 x chord + 4 m (chord = |pos_j - pos_i|; Dijkstra from all anchors of i; the lower bound 0 is automatic).
- **coarse**: `road_cells.cell_graph` (worktree), the 8 successor bits as directed edges; a token lies in cell floor((x + 50) / 4); ON = the cell has a road (tokens outside |x|, |y| <= 50 are not ON); allowed = the cell of j reachable in at most ceil(chord / 4) + 2 steps (same cell = 0 steps).
- **predicted**: `runs/_scratch/road_d199/full/road_val_graphs.pt` (a dict token -> pts (n, 2) every 0.5 m, directed edges (e, 2), lines) read as a point graph; headings from the edges at each node; then as **exact** (2.0 m, 60 deg, 1.5 x chord + 4). Seed 0 only.
- Sensitivity, not part of the gate: **exact_r4** (ON within 4.0 m), **coarse_t** (ON = a road cell in the 3 x 3 block around the token's cell; steps <= ceil(1.5 x chord / 4) + 2), **`<level>_reach`** (a link with a token that is not ON stays; only a link of two ON tokens that the level does not connect goes).
- **filter**: never adds; deletes every delivered link not allowed. **repickB / repickA**: see section 2; the none gate stays off (D115), so the none slot enters only through the renormalisation; per source and class (short / long by the chord, `cand['long']`).
  Only sources that are kept deliver, so the other sources are left untouched. Nodes are never deleted.
- **Wrong link**: the delivered Hermite curve (`qtargets.hermite` with the head's handle scales), sampled every 0.5 m, against the old graph GT of the scorer (polylines in the direction of travel, points every 0.5 m; checked: every GT edge runs end(a) -> start(b)): right = at least 80 % of the samples within 1.0 m of a GT lane point whose heading is within 60 deg of
  the curve's; wrong way = at least 50 % within 1 m of a GT lane that goes the other way; off the GT lanes = less than 50 % within 1 m of any GT lane; other wrong = the rest. A picture of one frame: `out/frame_300.png` (`plot1.py`).
- **Junction frames**: the scorer's own count of GT junction points of the frame (`lane['junc'][1]` of the frame counts), not a re-implementation.
- Known-answer test of the levels, the re-pick and the labels on a toy road: `toy.py` (a straight road, a fork, a wrong-way token, an off-road token; re-pick B = 0.5 / 0.6, A = 0.5 / 0.58 by hand).

## 6. Approximations and caveats

1. **Re-pick**: `cand` holds only links with p >= 0.05; the stored links plus the none slot of a kept source hold, per class (measured over all 873 frames, kept sources with a candidate of the class): short 0.986 on average (median 0.995, minimum 0.76, 0.5 % of the sources below 0.9, 153 000 sources),
   long 0.933 (median 0.945, minimum 0.49, 22 % of the sources below 0.9, 16 000 sources); seed 1 the same; the brief's 0.96 is the mixture, 0.977 / min 0.49 in the first 60 frames. So the unseen mass is small for the short links and sizeable for the long ones. B keeps the unseen mass in the
   denominator (a source without a removed link is unchanged), A removes it where a link was removed; the truth lies between. B and A differ by 0.001 - 0.002 topo F1, `filter` is 0.000 - 0.013 below B: the approximation does not decide anything.
2. **The ON test of the specification is too strict as a hard rule.** The road line is the middle of a carriageway (GT tool: "not a surveyed centre line"); lane tokens of the outer lanes sit 2 - 4 m beside it (4 m: 95 % ON; 2 m: 73 %). Right links are deleted with it (24 % exact, 33 % coarse, 23 % predicted).
   The rows `exact_r4`, `coarse_t`, `_reach` and the ceiling show that a tolerant use does not make up for it; they are my additions, not the brief's levels.
3. **The coarse step budget (ceil(chord / 4) + 2) is tight on diagonals** (a staircase of cells takes up to 1.41 x chord / 4 steps); `coarse_t` has 1.5 x. It does not change the verdict (the ON test is what removes the links).
4. **G0 measures one use of a road level: deleting delivered links.** A road token that acts on nodes (existence, position, type; blocks 6, 7) or that changes the features the wiring reads is not measured, and neither is anything a trained module does that the oracle graph does not. What G0 does say: the whole
   wrong-link population of the delivered graph is worth +0.01 topo F1 when the GT itself removes it. Of the wrong links, only the 0.6 % that go the wrong way are what a road level directly names; deleting them gives 0.0000.
5. **The oracle road level is derived from the same lane GT** (r2 from l6.2): an upper bound of what a road level can know, not a realistic input. `predicted` is the one realistic level and the worst of the three.
6. The labels of wrong links are mine (thresholds 1.0 m / 80 % / 50 % / 60 deg); the shares move a few points with them, the ceiling rows (which use them as the deletion rule) with them. The effect sizes are small enough that no threshold changes the verdict.
7. 89 % of the frames have a GT junction point; the brief's "with / without a junction" split is therefore 780 / 93 and the junction-heavy split is added.
8. VAL only, 22 scenes (the evaluator warns that a scene bootstrap is narrow below about 30 scenes); the chosen cell and decode are those of the champion (D115, tuned on TRAIN), nothing was tuned on these numbers.
9. The two seeds differ in tokens (each seed's live B'); the road structures were built once and reused. Seed 1 has no `predicted` row.

## 7. How to rerun

```
# everything below under WSL, conda gcar, 2 threads, CPU (run.sh sets PYTHONPATH to the worktree of lane/road-tokens and CUDA_VISIBLE_DEVICES empty)
wsl.exe -e bash /mnt/c/Auto-research/temp/g0_2026-12-02/run.sh /mnt/c/Auto-research/temp/g0_2026-12-02/toy.py                    # known-answer test (seconds)
wsl.exe -e bash /mnt/c/Auto-research/temp/g0_2026-12-02/run.sh /mnt/c/Auto-research/temp/g0_2026-12-02/g0.py --seeds 0 --max 40   # smoke test on 40 frames (about 1.5 min)
wsl.exe -e bash /mnt/c/Auto-research/temp/g0_2026-12-02/full.sh        # the main run, both seeds in two processes -> out/g0_seed{0,1}.json, out/log_seed{0,1}.txt (about 53 min wall)
wsl.exe -e bash /mnt/c/Auto-research/temp/g0_2026-12-02/ceiling.sh     # the label ceiling, both seeds -> out/ceiling_seed{0,1}.json (about 19 min wall)
wsl.exe -e bash -c "bash /mnt/c/Auto-research/temp/g0_2026-12-02/run.sh /mnt/c/Auto-research/temp/g0_2026-12-02/tables.py > /mnt/c/Auto-research/temp/g0_2026-12-02/out/tables.md"
```

Runtime of the run that made the numbers (box load about 11 of 12 cores, two processes at one core each): `g0.py` seed 0 3 138 s, seed 1 2 598 s (reading the dump 4 s; scoring the base 205 s; the levels on 873 frames about 4 min; then 70 - 300 s per scored variant, cached per frame);
the ceiling about 19 min. Time to build, test and run everything: about 1.5 h.

Files: `g0.py` (the experiment), `run.sh`, `full.sh`, `ceiling.py`, `ceiling.sh`, `tables.py`, `toy.py`, `plot1.py` (one picture), `out/`.

---

# Second section: exploratory extension, the links the head does NOT deliver (2026-12-02)

Asked for by the lead after the first verdict (which stands unchanged). Rule fixed by the lead before the run: **if (A) adds less than +0.03 topo F1 over the base on both seeds, there is no headroom for any context that works through links between existing
tokens and E458 closes for good; if (A) is above +0.03, (B) must beat its no-gate control by at least +0.010 topo F1 on both seeds, with no guard broken, to count as headroom for the road level.** Same rules as before (CPU, 2 threads, `temp/g0_2026-12-02/` only,
both seeds, same scorer route, same reproduction gate). Code `extend.py`; numbers `out/ext_seed{0,1}.json`; all tables in `out/tables.md` (sections 7 - 10).

## Verdict by the rule

**E458 closes: there is no headroom for the road level, by either reading of (A).**
- **(A) as registered** (add every right candidate): topo F1 **-0.022 / -0.034** (add only), **-0.005 / -0.016** (together with deleting every wrong link). Below +0.03 on both seeds: by the letter the case is closed here.
- **But the literal (A) is not a ceiling**: the scorer punishes redundant links. The right candidates include skip links (i -> k next to i -> j -> k) and parallel links between duplicate tokens; adding them raises dup_frac to 0.19 - 0.21 and cuts junction F1 by 0.10 (every added fork is a false junction point).
  I therefore added a non-registered variant **A2**: add only right candidates whose end no delivered path reaches from their start (shortest chord first, each addition counting for the next). **A2 is above +0.03 together with the deletion on both seeds** (+0.051 / +0.047; add only: +0.030 / +0.025),
  so by this reading the rule goes on to (B).
- **(B) fails**: the gate beats its control by at least +0.010 on both seeds in one cell only, `t_low` 0.05 with `exact_r4` (+0.011 / +0.013), and that cell sits **-0.067 / -0.081 below the base** with the junction, dup_frac and vert100 guards broken. At the thresholds that do not
  wreck the graph (0.15 - 0.2) the gate adds +0.000 .. +0.002 over the control; `coarse_t` and `predicted_r4` never reach +0.010 (best +0.002 / +0.008). No cell beats the base by more than +0.001 on either seed, and no cell breaks fewer than two guards.

So the headroom in links between existing tokens is real for an oracle that knows which link is right (A2: +0.03 .. +0.05 topo F1, the junction guard still down by 0.02), but a road level does not select those links: its tolerant region holds 97 - 100 % of the GT length (C), and it lifts the share of
right links among the additions only from about 51 % to 57 - 61 %.

## Plumbing checks (the same run)
- `check_base` (deliver exactly the base's links through the new code path) = the base to the last digit, both seeds (topo 0.7022 / 0.7072, junction 0.3164 / 0.3085); the reproduction to the recorded `result.json` again 2.5e-14.
- `check_delete_wrong` = the ceiling of the first section exactly (+0.0090 / +0.0108 topo, junction -0.0222 / -0.0189).

## (A) The add-side ceiling (873 frames; d = minus base, interval = the evaluator's paired scene bootstrap)

Stored candidates with both ends kept: seed 0 200 624 (154 515 right), seed 1 205 254 (158 946 right); delivered: 155 417 (132 031 right) / 158 330 (134 971 right).

| seed | variant | topo F1 | d topo [95 %] | junction F1 (d) | F1@1.0 | lanes found | dup_frac | links added | links removed | guards broken vs base |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | base | 0.7022 | | 0.3164 | 0.8523 | 0.7097 | 0.0618 | | | |
| 0 | A: add every right candidate | 0.6801 | -0.0221 [-0.0444, -0.0034] | 0.2145 (-0.1019) | 0.8936 | 0.7793 | 0.1855 | 22 484 | 0 | junction, dup_frac, vert100 |
| 0 | A: ... together with deleting every wrong link | 0.6973 | -0.0049 [-0.0288, +0.0161] | 0.2130 (-0.1034) | 0.9072 | 0.7516 | 0.1909 | 22 484 | 23 386 | junction, dup_frac, vert100 |
| 0 | A2 (mine): fill missing connections with right links | 0.7324 | +0.0302 [+0.0212, +0.0389] | 0.2938 (-0.0226) | 0.8811 | 0.7743 | 0.0853 | 8 573 | 0 | junction, dup_frac, vert100 |
| 0 | A2: ... together with deleting every wrong link | 0.7536 | +0.0514 [+0.0391, +0.0625] | 0.2984 (-0.0180) | 0.9063 | 0.7506 | 0.0735 | 9 022 | 23 386 | junction, dup_frac |
| 1 | base | 0.7072 | | 0.3085 | 0.8587 | 0.7234 | 0.0677 | | | |
| 1 | A: add every right candidate | 0.6731 | -0.0341 [-0.0548, -0.0151] | 0.2062 (-0.1023) | 0.8994 | 0.7895 | 0.2014 | 23 975 | 0 | junction, dup_frac, vert100 |
| 1 | A: ... together with deleting every wrong link | 0.6915 | -0.0157 [-0.0395, +0.0055] | 0.2062 (-0.1023) | 0.9122 | 0.7577 | 0.2092 | 23 975 | 23 359 | junction, dup_frac, vert100 |
| 1 | A2 (mine): fill missing connections with right links | 0.7320 | +0.0248 [+0.0153, +0.0346] | 0.2851 (-0.0234) | 0.8872 | 0.7864 | 0.0899 | 8 695 | 0 | junction, dup_frac, vert100 |
| 1 | A2: ... together with deleting every wrong link | 0.7540 | +0.0468 [+0.0342, +0.0577] | 0.2901 (-0.0184) | 0.9113 | 0.7563 | 0.0813 | 9 170 | 23 359 | junction, dup_frac |

Every added link is right by construction (label 0). F1@1.0 and lanes found rise (more lane is covered); topo F1 rises only for the non-redundant additions; the junction F1 guard is down in every row: the additions that raise topo create fork points the scorer does not expect.

## (B) Road-gated lowering against its no-gate control

Additions = candidates with p in [t_low, class threshold), both ends kept, allowed by a tolerant level (both ends ON and connected). d topo F1 against the base / against the control of the same t_low (95 % intervals of the second in `out/tables.md`); precision = share of the additions that are right by label.

| t_low | variant | seed 0: d vs base | vs control | precision | seed 1: d vs base | vs control | precision |
|---|---|---|---|---|---|---|---|
| 0.05 | no gate (control) | -0.0785 | | 49.7 % | -0.0938 | | 51.1 % |
| 0.05 | exact_r4 | -0.0673 | **+0.0112** | 57.1 % | -0.0808 | **+0.0130** | 58.5 % |
| 0.05 | coarse_t | -0.0768 | +0.0017 | 51.8 % | -0.0916 | +0.0023 | 53.1 % |
| 0.05 | predicted_r4 (seed 0 only) | -0.0704 | +0.0081 | 52.3 % | | | |
| 0.1 | no gate (control) | -0.0239 | | 51.1 % | -0.0342 | | 52.3 % |
| 0.1 | exact_r4 | -0.0187 | +0.0051 | 58.6 % | -0.0284 | +0.0057 | 59.4 % |
| 0.1 | coarse_t | -0.0230 | +0.0009 | 53.3 % | -0.0331 | +0.0011 | 54.1 % |
| 0.1 | predicted_r4 | -0.0207 | +0.0032 | 53.5 % | | | |
| 0.15 | no gate (control) | -0.0048 | | 52.3 % | -0.0095 | | 53.4 % |
| 0.15 | exact_r4 | -0.0029 | +0.0019 | 59.8 % | -0.0071 | +0.0024 | 60.8 % |
| 0.15 | coarse_t | -0.0045 | +0.0003 | 54.4 % | -0.0091 | +0.0004 | 55.2 % |
| 0.15 | predicted_r4 | -0.0038 | +0.0010 | 54.3 % | | | |
| 0.2 | no gate (control) | +0.0006 | | 51.7 % | +0.0000 | | 53.0 % |
| 0.2 | exact_r4 | +0.0009 | +0.0002 | 60.5 % | +0.0005 | +0.0005 | 61.2 % |
| 0.2 | coarse_t | +0.0007 | +0.0000 | 54.0 % | +0.0001 | +0.0001 | 55.0 % |
| 0.2 | predicted_r4 | +0.0008 | +0.0002 | 53.5 % | | | |

Guards (against the base): the junction guard (-0.01) is broken in every cell (junction F1 -0.03 .. -0.14), vert100_dp in every cell, dup_frac for t_low <= 0.15. The lowering by itself, without any gate, is a loss for every t_low below 0.2 and neutral at 0.2; the gate's own contribution is the "vs control" column.
Only `exact_r4` (the oracle line graph) shows a gate effect that is not trivially small, and only where the whole graph is damaged. The predicted level lies between exact and coarse, as before.

## (C) Node recall: GT lane length within 1.5 m of ..., inside versus outside the tolerant ON region

GT = the old graph GT of the scorer, 1 m samples inside the 48 m box (481 240 m over the 873 frames). The ON region of a GT sample = the tolerant test of the level (`exact_r4`: a line within 4 m with a heading within 60 deg of the sample's; `coarse_t`: a road cell in the 3 x 3 block; `predicted_r4`: the road head's graph within 4 m).

| seed | road level | region | share of the GT length | kept token | valid token | delivered link | stored candidate link (kept ends) |
|---|---|---|---|---|---|---|---|
| 0 | exact_r4 | inside | 98.9 % | 65.4 % | 85.4 % | 89.8 % | 95.5 % |
| 0 | exact_r4 | outside | 1.1 % | 58.1 % | 73.0 % | 87.9 % | 91.8 % |
| 0 | coarse_t | inside | 100.0 % | 65.3 % | 85.2 % | 89.7 % | 95.5 % |
| 0 | predicted_r4 | inside | 97.0 % | 66.1 % | 85.9 % | 90.8 % | 96.5 % |
| 0 | predicted_r4 | outside | 3.0 % | 41.6 % | 64.3 % | 54.5 % | 61.5 % |
| 1 | exact_r4 | inside | 98.9 % | 66.1 % | 86.5 % | 90.0 % | 95.5 % |
| 1 | exact_r4 | outside | 1.1 % | 60.3 % | 74.0 % | 88.2 % | 92.0 % |
| 1 | coarse_t | inside | 100.0 % | 66.0 % | 86.4 % | 90.0 % | 95.5 % |

(`coarse_t` outside: 60 m in total, not meaningful.)

Reading: 97 - 100 % of the GT lane length lies inside the tolerant region, so **the missing lanes lie where a road level exists**; the road level cannot say where a lane is missing, only that a way is there. Of the GT length about 10 % is not within 1.5 m of a delivered link and 4.5 % not within 1.5 m of any
stored candidate link: those 4.5 % can only come from nodes the head does not have (the node-set side); no link-level use reaches them. The kept tokens cover 65 % (valid tokens 85 %): a point-set measure, weak for a lane that links bridge. The road head's own graph (`predicted_r4`) is blind where
the lane head is weak (outside its region the delivered links cover 54.5 % against 90.8 % inside), so it is no independent second opinion there.

## Doubts and caveats of the extension
1. **A as registered is not a ceiling**, and the rule's outcome by the letter ("closes") differs in reasoning from the outcome with A2 ("(B) decides, and fails"). Both end in closure; which reading to record is the lead's. A2 is my addition: it uses the GT labels and a greedy order (shortest chord first, 12 hops of reachability); another selection could give a little more or less.
2. **A2 is not a clean improvement either**: it raises topo F1 by +0.03 .. +0.05 while junction F1 falls by 0.02 and the dup_frac / vert100 guards break (dup_frac 0.07 - 0.09 against 0.06 - 0.07 at the base). The scorer's junction points are the cost of every added fork.
3. **(B) was run on VAL over 4 thresholds and 3 levels**, nothing chosen; the rule is applied cell by cell. The one cell that clears +0.010 over its control is the oracle line graph at the lowest threshold, where the whole graph is 0.07 - 0.08 below the base.
4. **`predicted_r4`** is my tolerant version of the road head's graph (ON within 4 m); the first section's `predicted` used 2 m. Seed 0 only.
5. The additions of (B) and the candidates of (A) are the stored ones (p >= 0.05, both ends kept by D115); links the head never stored (p < 0.05) and tokens it does not have are not reachable by any of these.
6. The numbers of (C) use the scorer's GT and my 1.5 m radius; "valid token" = the tokens the head saw (before the keep threshold).

## Rerun and runtime of the extension
```
wsl.exe -e bash /mnt/c/Auto-research/temp/g0_2026-12-02/ext_full.sh        # both seeds in two processes -> out/ext_seed{0,1}.json, out/log_ext_seed{0,1}.txt
wsl.exe -e bash -c "bash /mnt/c/Auto-research/temp/g0_2026-12-02/run.sh /mnt/c/Auto-research/temp/g0_2026-12-02/tables.py > /mnt/c/Auto-research/temp/g0_2026-12-02/out/tables.md"
```
Runtime (box load about 11 of 12 cores, two processes at one core each): seed 0 4 741 s, seed 1 4 127 s (reading the dump, labelling all stored candidates and building the road levels about 7 min; then 1 - 6 min per scored variant: 22 variants for seed 0, 18 for seed 1).
Extra files of the extension: `extend.py`, `ext_full.sh`, `waitfor.sh` (a helper), `out/ext_seed*.json`, `out/log_ext_seed*.txt`.
