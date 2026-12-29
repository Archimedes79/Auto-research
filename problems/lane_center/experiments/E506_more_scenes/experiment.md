# E506 Twice as many drives for the lane network

The card is the json block below: `research check <problem> E506` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E506",
 "title": "Twice as many drives for the lane network",
 "question": "does the memory network (E499) put its nodes nearer to the lane and its links better on VAL, and on a quarter that none of its trainings has seen, when it also trains on 183 official training scenes that none of our splits holds (`--more train183`, 7,347 frames beside the 8,414), with the same recipe and the same 20,000 steps?",
 "hypothesis": "E505's second gate: on roads that the front network has learned and the lane network has not, the nodes of E499.carried miss the lane about twice as far as on the roads both know; half to two thirds of the gap to VAL belong to the lane network (q 0.69 / 0.68 on the miss and on F1@0.5 over all 24 scenes, 0.63 / 0.49 over the 18 dry ones), which sees each of its 212 scenes 19 times in 20,000 steps. More roads are the direct remedy, and nothing in the network changes. With all nodes ON the lane F1@0.5 would be 0.90 and topology F1 0.03 higher (E504 `probe/sway.py`). A gain of 0.03 in F1@0.5 (0.753 to about 0.78) is a fifth of that way: about 0.006 in topology F1 by the placement alone, more only if the wiring learns from the new junctions as well: about +0.010, on the bar, a TIE is quite possible. AGAINST IT: every frame is seen half as often (10 passes in place of 19); the price of fewer steps on older chains was 0.006 to 0.008 topology F1 (E455, E465), as large as the gain expected here, while the control's node gate on VAL is flat from step 10,000 (9.5 passes); 68 of the 183 scenes (2,761 frames before the empty ones) are rain in Boston, which neither TRAIN nor VAL has (0 of 212, 0 of 22), so a third of the added frames do not look like VAL; and the front network's own share of the gap stays",
 "prediction": 0.01,
 "kind": "compare",
 "control": "memory",
 "seeds": [
  0,
  1
 ],
 "steps": [
  "stage2",
  "predict",
  "evaluate"
 ],
 "arms": {
  "memory": {
   "from": "E503.start",
   "note": "the control: E499.carried's weights delivered as every run delivers since E503 (the start rule in the read), without the open-end layer; topology F1 0.8280 / 0.8251, F1@0.5 0.7534 / 0.7543, junction F1 0.6185 / 0.5970"
  },
  "more": {
   "set": {
    "stage1": {
     "fork_loss": "all"
    },
    "stage2": {
     "fork_loss": "all",
     "node_d": 128,
     "head_d": 128,
     "head_ffn": 256,
     "ctx_append": "4,8",
     "deliver_layers": "skipgap",
     "tracer_weight": 1.0,
     "tracer_start": 6000,
     "tracer_ramp": 2000,
     "tracer_ego": 0.15,
     "compile": 1,
     "carried": 1,
     "more": "train183",
     "output_snap": "map"
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "E499.carried's settings plus one switch, `more` train183: TRAIN and the 183 scenes shuffled together, 15,761 frames; delivered as the control is"
  }
 },
 "rule": {
  "max_seed_spread": 0.01
 },
 "kill": [
  {
   "metric": "nll_s",
   "after_step": 10000,
   "above": 0.5
  },
  {
   "metric": "curve",
   "after_step": 12000,
   "above": 1.0
  },
  {
   "metric": "gate_node_prec_2m",
   "after_step": 8000,
   "below": 0.5
  },
  {
   "metric": "gt_cov",
   "after_step": 8000,
   "below": 0.8
  },
  {
   "metric": "n_valid",
   "after_step": 12000,
   "below": 150
  },
  {
   "metric": "tr_t_curve",
   "after_step": 14000,
   "above": 2.0
  },
  {
   "metric": "b_dir",
   "after_step": 8000,
   "above": 0.3
  }
 ],
 "note": "THE BASE: E499.carried (`memory`), the base this card was accepted with (commit 78cc2735). In between the control was E504.both, on the condition that its seed 1 says NOT LOST; it does not (E504, 2026-12-26), so the card is back before any run of it. The points of the later review stay (the bar of GENERAL on one seed, the snap pinned). READING, written before the numbers; `more` against `memory`, seed against seed, by `probe/roads.py read` (paired scene bootstrap, both seeds pooled when both ran), as the runs deliver; junction F1 with the champion's open-end layer on both as well. The judge's verdict on topology F1 stands first. HELPS = on the 873 VAL frames the verdict is KEEP, or F1@0.5 is at least 0.015 higher with its interval above 0 (seed twins move it by at most 0.004, a neutral switch, E502.lines, by 0.0005). Junction F1 pooled at most 0.010 lower; a gain with this guard broken is a question for the owner with the guard's noise beside it (the control's seeds differ by 0.022). ROADS OR PLACES? VAL cannot tell: 508 of its 873 frames have an additional drive within 10 m, and of the other 365 many have one inside the window. So one quarter is held out of the training: `holland` (Singapore Holland Village, 19 scenes, no split of ours has a road there; the front network knows it for both arms). GENERAL = F1@0.5 there at least 0.010 higher with its interval above 0. The neutral pair, E502.lines against E499.carried, read on `holland` on both seeds before the start (`probe/control.txt`): F1@0.5 -0.0043 (-0.0121 .. +0.0048), so the bar stays at 0.010. But that pair shares its order of frames; two SEEDS of one recipe differ there by 0.015 and 0.020 in F1@0.5 and by 0.04 to 0.05 in topology F1, and `more` draws other frames from its first step, like another seed. So on one seed GENERAL needs at least 0.020 with its interval above 0, and between 0.010 and 0.020 it is open until seed 1; on both seeds pooled the 0.010 holds, with each seed above 0. PLACES = below 0.005 there while the VAL frames NEAR an additional drive gain at least 0.015. Else NOT SHOWN, and the word general is not used. One quarter, one drive: it says no more than that. NEAR and FAR on VAL are reported beside it with their intervals and no bar (a neutral switch splits them by 0.010). RAIN: `rain`, one whole recording (14 scenes, 13 in rain) held out as well: reported without a bar; it is the only place where this repository can see what the rain scenes do, and the owner is told with the result that VAL cannot. TRAINED FAR ENOUGH? The median miss of the nodes on every 40th TRAIN frame (the control 0.0691 m on seed 0, 0.0689 on seed 1, `probe/control.txt`). UNDERTRAINED = above 0.084 m there AND the miss lower by less than 0.005 m on `holland` and on VAL (a neutral switch moves VAL's by -0.0003, -0.0040 .. +0.0035): a higher miss on TRAIN alone is what less learning by heart looks like. Then ONE pair at 40,000 steps, `more` and the control, seed 0, as a card of its own; it closes the question: F1@0.5 at least 0.015 above the control of the same length with its interval above 0, or the scenes are closed for this network. GENERAL without HELPS, on both seeds: the scenes help on new roads and VAL does not show it; the owner is asked whether they join the recipe. Neither HELPS nor GENERAL nor UNDERTRAINED: this mix does not help on dry VAL; the open alternative is the dry part of it (115 scenes), named, not started. SEEDS: seed 1 is added when seed 0 has F1@0.5 at least 0.005 higher on VAL or on `holland`; else the card closes with one seed and says so. WHAT FOLLOWS when it HELPS: `more` train183 goes into the recipe of the trainings after it (the training of the front network's last parts), each against a control with the same TRAIN; the owner gets the exact edits of `PROBLEM.md` and the split file (D244) and decides whether TRAIN is the larger set from then on. TIME: the network is the same, no ms changes. NOT READ: the 39 complete official VALIDATION scenes stay unused; no TEST. TEST's drives may also pass where the new scenes do: the owner is told so before a TEST check of a network trained with them."
}
```

**Start authority:** D244 (the owner, 2026-12-25: "Yes, use them"); D241 (the order of the trainings is the agents').
**Before the start:** the features, the carried states and the tables of the 216 scenes are complete (`probe/make_more.py`), the check below passes, the fast tests and the changed tests pass, the card is accepted.

## The data
`net/prep/more_scenes.json` names the scenes by a rule: official nuScenes training scenes in none of our splits, whose pictures and seven radar sweeps of every keyframe lie on this disk and whose keyframes
have a stored lane GT: the pool `off216`, 216 scenes, 8,731 frames. 272 more official training scenes lack pictures on this disk. The 39 complete official validation scenes are not in it.
| part of the pool | scenes | frames | what it is |
|---|---|---|---|
| `train183`, trained on | 183 | 7,394 | Boston Seaport 123 (68 in rain), one-north 40, Queenstown 20 (TRAIN has 15 scenes there); 47 frames without a lane (gaps of the map; TRAIN has none, read on every 4th frame) are left out: 7,347 |
| `holland`, held out | 19 | 770 | Singapore Holland Village, one dry drive of 2018-09-27; no split of ours has a road there |
| `rain`, held out | 14 | 567 | every scene of one recording in Boston (2018-09-18, 14:43), 13 of them in rain |

No recording of the pool is one of VAL's. `net/prep/more_frames.py` refuses a scene of TRAIN, VAL or TEST at every use, and the run's args name the set with a hash of its scenes.
Inputs: the front network's 39 channels, made with the code that made TRAIN's (`foundation/gcar_features`); the carried states by the same recursion; the lane GT and its tables by the same functions. Features made
anew give the lane network the numbers of the stored ones (E505 `probe/kept_maps.txt`, 110 VAL frames: F1@0.5 within 0.002, the miss within 0.0004 m). The same pass kept the two ground maps in E505's form (32 + 16
channels, one byte) for the training of the front network's last parts.

## The check before the start
- 24 of the 216 scenes were made on their own for E505 (`whose_gap.py feats`): `make_more.py check` puts a middle frame of each beside the other. Bars, the noise of two extractions of one frame (`net/prep/foundation/README.md`): dec32 mean difference at most 0.020 and the worst
  channel's correlation at least 0.989; logit7 at most 0.057 and at least 0.998.
- Nodes, links and forks per frame and quarter beside TRAIN's (`probe/tables.txt`).
- The readers exist and are tried on a known pair (`probe/roads.py`; E502.lines against E499.carried).
- The control read on `holland`, `rain`, TRAIN and the new scenes (`probe/control.txt`), and the neutral pair on `holland` (the bar of GENERAL), before the training starts.
- One training step on the CPU with the option off gives main's gradients bit for bit, and 200 steps with it on run on the GPU.
  Done 2026-12-26 for the first half (main dca502ef against the branch on it, `E499 probe/cpu_step.py --extra=--compile=0 --bs 2`, 2 steps): 610 gradients, 0 differences (`probe/cpu_step.txt`).

**Read before the start** (2026-12-26, `probe/control.txt`): the inputs passed (24 middle frames: dec32 mean difference 0.018, worst channel 0.9923; logit7 0.053, 0.9995; no row empty; 216 empty states, the first frame of
every scene). The control, seed 0, as its run delivers: F1@0.5 0.752 on VAL, 0.790 on `holland`, 0.925 on
TRAIN; the miss of the nodes 0.069 m on TRAIN against 0.169 on `holland`. So UNDERTRAINED = above 0.084 m on TRAIN. On `holland` the headings of seed 0 are far off (15 deg, seed 1 10): whole lanes run the wrong way, a matter of
the seed; topology F1 there is read with that in mind. (`control.txt` also holds E504.both, the control in between, on `rain` and the new scenes.)

## Design delta
- None in the network. The TRAIN of the trainings after it becomes 395 scenes / 15,761 frames, if it HELPS; the split of record only by the owner.

## Plan
Code: `lane/more-scenes` (on `lane/smooth-loss`): `--more train183`, off by default; 4 mutants. Budget: about 3.3 h a run, two runs at most; the inputs 1.6 h of the GPU, 51 GB of disk (features 27, ground maps 17,
states 7). The readers after each run: about 10 minutes.

## Read, seed 0 (2026-12-26, `probe/roads.py read`, `probe/read_s0.txt`; one switch against the control: the args of the two files differ in `more` alone)
`more` minus the control, [95 %] over scenes:
| frames | topology F1 | junction F1 | F1@0.5 | miss, m |
|---|---|---|---|---|
| VAL, 873 | +0.008 (-0.001 .. +0.016) | -0.001 (-0.029 .. +0.030) | +0.004 (-0.008 .. +0.015) | 0.164 -> 0.163 |
| `holland`, 770 | +0.054 (+0.000 .. +0.101) | +0.017 (-0.024 .. +0.062) | +0.012 (-0.002 .. +0.021) | 0.167 -> 0.169 |
| `rain`, 284 | +0.102 (+0.075 .. +0.134) | +0.265 (+0.198 .. +0.335) | +0.111 (+0.083 .. +0.141) | 0.197 -> 0.150 |
| TRAIN, 211 | -0.016 | -0.049 | -0.022 | 0.069 -> 0.086 |

- The judge: TIE (topology F1 +0.0080, -0.0004 .. +0.0170, band 0.010), no guard broken; F1@1.0 +0.004, lanes found +0.013.
- HELPS: no on this seed (F1@0.5 +0.004 of the 0.015 asked for; topology F1 +0.008, its bar is 0.010).
- GENERAL: open (+0.012 on `holland`, between 0.010 and 0.020). The +0.054 of topology F1 there is within what two seeds of one recipe differ by (0.04 to 0.05: whole lanes the wrong way round), so it is no evidence yet.
- PLACES: no by its letter (`holland` is not below 0.005, near frames +0.013 of the 0.015 asked for).
- UNDERTRAINED: yes on this seed (0.086 m on TRAIN, above 0.084; the miss 0.003 m higher on `holland`, 0.001 m lower on VAL).
- SEED 1 is added by the card's rule (`holland` at least 0.005 higher).
- RAIN, no bar: the largest change this chain has shown on any group. Neither our TRAIN nor VAL has rain, so VAL cannot show it; the owner is told.

**With the champion's open-end layer on both** (E503.memory_s0 against `e506_more_ends_s0`, `probe/with_ends.py`, at the end of `probe/read_s0.txt`): junction F1 on VAL 0.657 -> 0.664 (+0.007, -0.024 .. +0.046), the
guard holds; `holland` +0.013 (-0.032 .. +0.061), `rain` 0.412 -> 0.689 (+0.277, +0.214 .. +0.345); topology F1, F1@0.5 and the misses as in the table to 0.001.

**After the reading, no bar (`probe/parts.py`):** whose roads are the frames on (a training drive within 10 m)?
| VAL frames | topology F1 | F1@0.5 | junction F1 |
|---|---|---|---|
| only an additional drive passed, 147 | +0.043 | +0.046 | +0.138 |
| both sets passed, 361 | +0.001 | +0.003 | -0.003 |
| only a TRAIN drive passed, 308 | +0.001 | -0.020 (-0.041 .. -0.001) | -0.044 (-0.077 .. -0.007) |
| neither, 57 (6 scenes) | +0.013 | +0.016 | -0.023 |

VAL's near-zero is a gain on the new drives' roads against a loss on TRAIN's, which `more` saw half as often: too few steps would look like this, and so would roads learned by heart that fade. Of the `rain` frames 77 (8 scenes) are on roads that neither set has: topology F1 +0.044
(+0.027 .. +0.077), F1@0.5 +0.054 (+0.037 .. +0.081). So rain itself is learned, not only the roads of the drives; the larger gain (+0.13 / +0.14) is where an additional drive passed.

## Read, both seeds pooled (2026-12-26, `probe/read_pooled.txt`)
| frames | topology F1 | junction F1 | F1@0.5 | miss, m |
|---|---|---|---|---|
| VAL, 873 | +0.005 (-0.002 .. +0.012) | -0.001 (-0.027 .. +0.029) | +0.006 (-0.001 .. +0.014) | 0.164 -> 0.162 |
| `holland`, 770 | +0.028 (-0.014 .. +0.066) | +0.011 (-0.027 .. +0.048) | +0.006 (-0.007 .. +0.017) | 0.163 -> 0.162 |
| `rain`, 284 | +0.104 (+0.077 .. +0.135) | +0.287 (+0.211 .. +0.364) | +0.113 (+0.087 .. +0.141) | 0.199 -> 0.148 |
| TRAIN, 211 | -0.015 | -0.035 | -0.022 | 0.069 -> 0.086 |

- The judge: **TIE** (topology F1 +0.0054, -0.0019 .. +0.0124; seeds +0.0080 / +0.0028), no guard broken; F1@1.0 +0.003, lanes found +0.013. With the open-end layer on both junction F1 on VAL 0.654 -> 0.661 (+0.007, -0.025 .. +0.040).
- HELPS: no (F1@0.5 +0.006 of 0.015). GENERAL: no (`holland` +0.006 of 0.010; seed 1 alone -0.0004), and seed 0's +0.054 of topology F1 there was the seed (+0.001 on seed 1). PLACES: no by its letter (near frames +0.013 of 0.015).
  So NOT SHOWN: the word general is not used.
- UNDERTRAINED: yes (0.0862 m on TRAIN; the miss 0.0008 m lower on `holland`, 0.0019 m on VAL) -> one training at 40,000 steps, E508.
- RAIN holds on the second seed to the hundredth (F1@0.5 +0.111 / +0.116), also on the 77 frames on roads neither set has (+0.051, +0.035 .. +0.075).
- Whose roads (after the reading, no bar): only an additional drive +0.040 F1@0.5 and +0.122 junction F1 (147 frames); both +0.005; only a TRAIN drive -0.008 (-0.019 .. +0.003) and junction F1 -0.057 (-0.105 .. -0.010) (308 frames); neither
  +0.003. The price on the known roads is in the junctions, less in the placement than seed 0 alone had said.

## Conclusion
**2026-12-26: a TIE on VAL, on both seeds.** With 183 more drives and the same number of steps the lane network is no better where VAL looks, it is not shown to be better on a quarter it has never seen, and it is far better in rain, which neither our TRAIN nor
VAL has. It learns the roads of the drives it gets and pays with junctions on the roads it now sees half as often. The drives do not go into the recipe by this card. Next: E508 (twice the steps, by this card's rule) says whether the price goes away; then
the owner decides on the drives for the sake of rain (D245 does not decide it: more data ties here, it is not simpler).

**Outputs (2026-12-29).** The scratch is gone (reviewed by ar-critic). The scored graphs (`score/*.pkl`, which E508's and E509's readings compare with), the logs and the tables are unchanged in `<runs>/lane_center/_kept/E506/` (76 files).
