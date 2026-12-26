# E506 Twice as many drives for the lane network

The card is the json block below: `research check <problem> E506` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E506",
 "title": "Twice as many drives for the lane network",
 "question": "does the memory network with the length-form direction losses (E504.both) put its nodes nearer to the lane and its links better on VAL, and on a quarter that none of its trainings has seen, when it also trains on 183 official training scenes that none of our splits holds (`--more train183`, 7,347 frames beside the 8,414), with the same recipe and the same 20,000 steps?",
 "hypothesis": "E505's second gate: on roads that the front network has learned and the lane network has not, the nodes of E499.carried miss the lane about twice as far as on the roads both know; half to two thirds of the gap to VAL belong to the lane network (q 0.69 / 0.68 on the miss and on F1@0.5 over all 24 scenes, 0.63 / 0.49 over the 18 dry ones), which sees each of its 212 scenes 19 times in 20,000 steps. More roads are the direct remedy, and nothing in the network changes. With all nodes ON the lane F1@0.5 would be 0.90 and topology F1 0.03 higher (E504 `probe/sway.py`). A gain of 0.03 in F1@0.5 (0.753 to about 0.78) is a fifth of that way: about 0.006 in topology F1 by the placement alone, more only if the wiring learns from the new junctions as well: about +0.010, on the bar, a TIE is quite possible. AGAINST IT: every frame is seen half as often (10 passes in place of 19); the price of fewer steps on older chains was 0.006 to 0.008 topology F1 (E455, E465), as large as the gain expected here, while the control's node gate on VAL is flat from step 10,000 (9.5 passes); 68 of the 183 scenes (2,761 frames before the empty ones) are rain in Boston, which neither TRAIN nor VAL has (0 of 212, 0 of 22), so a third of the added frames do not look like VAL; and the front network's own share of the gap stays. (Written on E499.carried's numbers; E504.both's nodes miss by the same 0.16 m in the median, seed 0.)",
 "prediction": 0.01,
 "kind": "compare",
 "control": "both",
 "seeds": [
  0
 ],
 "steps": [
  "stage2",
  "predict",
  "evaluate"
 ],
 "arms": {
  "both": {
   "from": "E504.both",
   "note": "the control: the memory network with the length-form direction losses (E504), the network that goes on if E504's seed 1 confirms it; as its run delivered it: the start rule in the read, the map snap, without the open-end layer; seed 0: topology F1 0.8339, F1@0.5 0.7555, junction F1 0.6141"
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
     "output_snap": "map",
     "tracer_weight": 1.0,
     "tracer_start": 6000,
     "tracer_ramp": 2000,
     "tracer_ego": 0.15,
     "compile": 1,
     "carried": 1,
     "dir_loss": "both",
     "more": "train183"
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "E504.both's settings plus one switch, `more` train183: TRAIN and the 183 scenes shuffled together, 15,761 frames; delivered as the control is"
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
 "note": "THE BASE (changed 2026-12-26, before any run of this card): the control was E499.carried (`memory`, from E503.start); it is E504.both now, because the scenes are meant for the network that goes on, and a gain on an older one would have to be shown again. This holds only if E504's seed 1 says NOT LOST and THE SNAP GOES for `both`; else the card goes back to the base it was accepted with (commit 78cc2735) before the start. READING, written before the numbers; `more` against `both`, seed against seed, by `probe/roads.py read` (paired scene bootstrap, both seeds pooled when both ran), in two forms: as the runs deliver, and as the network that goes on delivers (the open-end layer, no map snap; both networks through E507's `probe/drop_snap.py`). The judge's verdict is on the first form; the bars on F1@0.5, junction F1 and the miss (HELPS, GENERAL, PLACES, UNDERTRAINED) are read on the second, the first beside it; a disagreement is said. The judge's verdict on topology F1 stands first. HELPS = on the 873 VAL frames the verdict is KEEP, or F1@0.5 is at least 0.015 higher with its interval above 0 (seed twins move it by at most 0.004, a neutral switch, E502.lines, by 0.0005). Junction F1 pooled at most 0.010 lower; a gain with this guard broken is a question for the owner with the guard's noise beside it (E499.carried's seeds differ by 0.022; the control's second seed is read before the start). ROADS OR PLACES? VAL cannot tell: 508 of its 873 frames have an additional drive within 10 m, and of the other 365 many have one inside the window. So one quarter is held out of the training: `holland` (Singapore Holland Village, 19 scenes, no split of ours has a road there; the front network knows it for both arms). GENERAL = F1@0.5 there at least 0.010 higher with its interval above 0. The neutral pair, E502.lines against E499.carried, read on `holland` on both seeds before the start (`probe/control.txt`): F1@0.5 -0.0043 (-0.0121 .. +0.0048), so the bar stays at 0.010. But that pair shares its order of frames; two SEEDS of one recipe differ there by 0.015 and 0.020 in F1@0.5 and by 0.04 to 0.05 in topology F1, and `more` draws other frames from its first step, like another seed. So on one seed GENERAL needs at least 0.020 with its interval above 0, and between 0.010 and 0.020 it is open until seed 1; on both seeds pooled the 0.010 holds, with each seed above 0. PLACES = below 0.005 there while the VAL frames NEAR an additional drive gain at least 0.015. Else NOT SHOWN, and the word general is not used. One quarter, one drive: it says no more than that. NEAR and FAR on VAL are reported beside it with their intervals and no bar (a neutral switch splits them by 0.010). RAIN: `rain`, one whole recording (14 scenes, 13 in rain) held out as well: reported without a bar; it is the only place where this repository can see what the rain scenes do, and the owner is told with the result that VAL cannot. TRAINED FAR ENOUGH? The median miss of the nodes on every 40th TRAIN frame (E499.carried 0.07 m; the control's own value is read before the start and stands in `probe/control.txt`). UNDERTRAINED = more than 0.015 m above the control's there AND the miss lower by less than 0.005 m on `holland` and on VAL (a neutral switch moves VAL's by -0.0003, -0.0040 .. +0.0035): a higher miss on TRAIN alone is what less learning by heart looks like. Then ONE pair at 40,000 steps, `more` and the control, seed 0, as a card of its own; it closes the question: F1@0.5 at least 0.015 above the control of the same length with its interval above 0, or the scenes are closed for this network. GENERAL without HELPS, on both seeds: the scenes help on new roads and VAL does not show it; the owner is asked whether they join the recipe. Neither HELPS nor GENERAL nor UNDERTRAINED: this mix does not help on dry VAL; the open alternative is the dry part of it (115 scenes), named, not started. SEEDS: seed 1 is added when seed 0 has F1@0.5 at least 0.005 higher on VAL or on `holland`; else the card closes with one seed and says so. WHAT FOLLOWS when it HELPS: `more` train183 goes into the recipe of the trainings after it (the training of the front network's last parts), each against a control with the same TRAIN; the owner gets the exact edits of `PROBLEM.md` and the split file (D244) and decides whether TRAIN is the larger set from then on. TIME: the network is the same, no ms changes. NOT READ: the 39 complete official VALIDATION scenes stay unused; no TEST. TEST's drives may also pass where the new scenes do: the owner is told so before a TEST check of a network trained with them."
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
  Done 2026-12-26 for the first half (main dca502ef against the branch on it, `E499 probe/cpu_step.py --extra=--compile=0 --bs 2`, 2 steps): 610 gradients, 0 differences.

**Read before the start** (2026-12-26, `probe/control.txt`): the inputs passed (24 middle frames: dec32 mean difference 0.018, worst channel 0.9923; logit7 0.053, 0.9995; no row empty; 216 empty states, the first frame of
every scene). The control, seed 0, in the form that goes on: F1@0.5 0.767 on VAL (E504), 0.787 on `holland`, 0.679 on `rain`, 0.940 on TRAIN, 0.799 on the 183 new scenes; the miss of the nodes 0.055 m on TRAIN against
0.151 on `holland` and 0.134 on the new scenes. So UNDERTRAINED = above 0.070 m on TRAIN. On `holland` the headings are far off for seed 0 of both networks (15 to 18 deg, seed 1 about 10): whole lanes run the wrong way, a matter
of the seed; topology F1 there is read with that in mind.

## Design delta
- None in the network. The TRAIN of the trainings after it becomes 395 scenes / 15,761 frames, if it HELPS; the split of record only by the owner.

## Plan
Code: `lane/more-scenes` (on `lane/smooth-loss`): `--more train183`, off by default; 4 mutants. Budget: about 3.3 h a run, two runs at most; the inputs 1.6 h of the GPU, 51 GB of disk (features 27, ground maps 17,
states 7). The readers after each run: about 10 minutes.

## Conclusion
Open.
