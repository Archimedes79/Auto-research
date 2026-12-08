# E484 outline labels on the base without stop / exit nodes inside intersections

The card is the json block below: `research check <problem> E484` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, chat III, 2026-12-08, "Run it". The run it refers to was offered there on 2026-12-07 ("a label form that also leaves the
stop and exit nodes inside the map areas out ... two seeds, about 5.5 h of GPU"), answered "Yes, write it", then "not so important right now". Since then
the base changed (D228 - D231), so it runs on base v2 as E483 does, which makes it about 7.5 h. Follow-up of E476's fork positions.

**Second start.** A first start (2026-12-08 03:34, snapshot f82a6bdda3c4) was cut off by the loss of the repository that morning: its snapshot commit and tag
are gone, so its runs could neither be resumed nor judged (seed 1 had failed at step 10335 with a CUDA error, seed 0 at step 742 out of memory). This start
runs the same card again from the restored code, under the same authority. Nothing of the first runs is used; their run folders and records are in
`D:\Auto-research\archive\repo_loss_2026-12-08\e484_first_start\`, their code in `D:\Auto-research\runs\lane_center\_code\f82a6bdda3c4\`.

```json card
{
 "id": "E484",
 "title": "outline labels on the base without stop / exit nodes inside intersections",
 "question": "on VAL (stored score GT, the soft layers delivered): with the outline labels' node places as the stored GT places them and no stop / exit node inside the map's intersection areas, are the extra false forks inside intersections gone, and what do the score and the own lane (D202) say against the base (E479 `a`)?",
 "hypothesis": "mostly gone: with today's layers E476's `mapnodes` has 0.51 more false fork points a frame inside the areas than the same recipe on the stored labels, and 0.45 of them lie within 3 m of a stop / exit node only the outline labels have. Without those nodes the node tables are the stored GT's except for most stop / exit flags, so the forks inside and the own lane read like the base and topo F1 ties. Refuted = 0.60 or more false fork points a frame inside the areas",
 "prediction": 0.0,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "base": {"from": "E479.a", "note": "the control: the base after part 1, as stored (stored labels)"},
  "noinside": {"set": {"gt_intersections": "outline_mapnodes_noinside", "stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap"}, "gpu_mb": {"stage2": 10600, "predict": 2000}},
        "note": "E483 `d`'s settings with this card's label form; eager"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}],
 "note": "kill list as E483. The score is a guard here: the answer is in the readings beside it, fixed in the text. Only the training labels change, the score GT does not. TEST is not touched"
}
```

## Labels (VAL, 873 frames, node tables, mean a frame)
| form (`gt_intersections`) | nodes | stop / exit nodes inside the map's intersection areas | stop / exit nodes outside them |
|---|---|---|---|
| `map` (stored, the base) | 180.5 | 0.9 | 12.7 |
| `outline_mapnodes` (E476) | 184.5 | 4.8 | 2.2 |
| `outline_mapnodes_noinside` (this card) | 180.3 | 0.0 | 2.2 |

The new form drops the outline's stop / exit events that lie inside one of the MAP's intersection polygons before the node table is made; a split or merge at
the same place keeps its node. Pixel targets (stop / exit and intersection maps), centre lines and node places elsewhere are `outline_mapnodes`'. The outline
form has far fewer stop / exit points than the stored GT, so only about 2 nodes a frame still carry such a flag.

## What is read, fixed before the run
Definitions (E476's):
- **Fork point:** a delivered point with two or more successors on the 1 m graph (`split_eval`'s reading), inside the 96 m box. `false` = no score-GT fork
  within 3 m, `true` = one within 3 m.
- **Inside the areas:** inside the union of the map's valid intersection polygons.
- **Outline-only event node (stop / exit):** an event node of the `outline_mapnodes` node table with no event node of the `map` table within 1 m. These are
  fixed places from the ground truth, the same for every column and for the arm; never the arm's own table (it has none inside).

Reference values: delivered fork points a frame, the stored predictions of VAL read on 2026-12-08, mean of two seeds; all with the soft layers delivered.

| fork points a frame | stored labels, old recipe (E472.skipgap) | outline node places, old recipe (E482.o475champ) | `mapnodes`, old recipe (E482.o476mapnodes) | the base (E479.a) | outline on the base (E483.d, seed 1) |
|---|---|---|---|---|---|
| inside the areas, false | 0.36 | 1.10 | 0.87 | 0.26 | 0.92 |
| of these, within 3 m of an outline-only event node | 0.05 | 0.77 | 0.50 | 0.04 | 0.63 |
| outside, false | 0.72 | 0.47 | 0.87 | 0.62 | 0.43 |
| outside, true | 0.80 | 0.52 | 1.07 | 1.16 | 0.57 |

- **The question's answer:** false fork points a frame inside the areas, `noinside`, mean of both seeds. The stop / exit nodes inside were the cause if it is
  0.40 or less; they were not if it is 0.60 or more; in between: partly. The row below it is read beside.
- **What this rests on:** no `mapnodes` network exists on base v2, so against E483.d the arm differs in two things (the node places and the nodes inside).
  On the old recipe the map's node places alone took these forks from 1.10 to 0.87; scaled to base v2 a `mapnodes` network would read about 0.7 (an estimate,
  not a measurement). The 0.40 / 0.60 lines still separate that, but putting a result on the inside nodes rather than on the node places rests on this
  cross-recipe estimate.
- **Own lane (D202, `tools/own_lane.py`) against the base:** precision at 30 m more than 0.02 below, or false forks a frame more than 0.05 above, raises the
  flag. Forks with every branch are read beside.
- Score: topo F1 and guards by the judge; junction precision / recall, lanes found, vertices per 100 m beside.
- Nothing enters the base by this card. Whether an outline form does is the owner's (D228 0b), with E483's own-lane reading.

## Design delta, validity, code
**Delta:** the labels only; no module changes. **Code:** `lane/e484` commit 6bb4c6ba4 (not merged): the values `outline_mapnodes` (E476's, ported) and
`outline_mapnodes_noinside` of `gt_intersections`, default off, token tables in cache folders of their own. No evaluator file changes.
**Checked before the start (2026-12-08, CPU, beside E483's training):** `test_lane_train` (new `test_outline_node_forms`), `test_qgraph`, `test_lane_parting`,
`test_lane_table` pass; on real labels `outline` gives 219 of 219 of E483's stored VAL tables and `outline_mapnodes` 211 of 211 of E476's stored TRAIN tables;
the new form has no stop / exit node inside the areas. Invalid area polygons are skipped: none in VAL, 7 of 3767 in a TRAIN sample. **Not run:** the full
test suite (it cannot run beside a training); it is due before a merge.
**Before the second start:** the restored code tree with this commit is byte-identical to the code the first start ran (`autoresearch`, `datasets`,
`GtGenerator`, `problems`; only documents differ); the four tests above pass again; the champion's anchor on the restored main is exact on both seeds (lead
chat).
**While running:** `train.log` must name the labels "as outline_mapnodes_noinside"; the node gate at step 1000.

## Cost
About 3.6 h a run (E483's seed 1), two seeds one after the other, about 7.5 h. Started after E483's last run has been evaluated.

## Conclusion
**Verdict (2026-12-08, VAL 873 frames / 22 scenes, seeds 0 / 1): `noinside` is a TIE, with one guard broken.** Topo F1 0.7939 against the base's 0.8017
(-0.0079, interval -0.0147 to -0.0019, band 0.010; seeds -0.0046 / -0.0111). Prediction 0.000: hit. Broken guard: junction F1 0.541 against 0.551 (worse by
0.0106, limit 0.01). The judge's warning stands: 22 scenes are too few to trust the interval. D228's take-over rule (`tools/take_over`) refuses the arm on that
guard. No KEEP, so no D171 review; nothing is adopted.

**The question: yes, the stop / exit nodes inside the areas were the cause.** False fork points a frame inside the map's intersection areas: **0.29** (0.29 /
0.29), against 0.26 for the base and 0.95 for the outline labels on the base. Fixed before the run: 0.40 or less = they were the cause, 0.60 or more = not.

| delivered fork points a frame, mean of two seeds | base (E479.a) | outline on the base (E483.d) | `noinside` |
|---|---|---|---|
| inside the areas, false | 0.26 | 0.95 | 0.29 |
| - within 3 m of an outline-only event node | 0.04 | 0.64 | 0.04 |
| outside, false | 0.62 | 0.44 | 0.66 |
| outside, true | 1.16 | 0.61 | 1.14 |

- Measured: with this label form the extra forks inside are not there. Attributed: that it is the inside nodes and not the node places (against E483.d the arm
  differs in both) rests on the estimate written before the run (a `mapnodes` network on base v2 would read about 0.7).
- E483.d and this arm train on the same outline pixel targets and centre lines; they differ in the node tables only. So neither E483.d's extra false forks
  inside nor its missing true forks outside come from those targets.

**Beside the verdict**

| reading, VAL | base, seeds 0 / 1 | `noinside`, seeds 0 / 1 |
|---|---|---|
| topo F1 | 0.8017 / 0.8017 | 0.7971 / 0.7906 |
| junction precision | 0.520 / 0.519 | 0.485 / 0.508 |
| junction recall | 0.581 / 0.594 | 0.590 / 0.599 |
| junction F1 | 0.549 / 0.554 | 0.532 / 0.549 |
| lanes found | 0.774 / 0.769 | 0.767 / 0.763 |
| F1 at 1 m | 0.887 / 0.886 | 0.885 / 0.883 |
| vertices per 100 m (cap 14.3) | 13.02 / 13.07 | 13.40 / 13.39 |

Parameters 2.950 M in both. No quiet timing.

**Own lane (D202; 873 frames with a start; base to `noinside`, mean of two seeds): no flag.** Start found 0.993 to 0.984; recall at 15 m 0.921 to 0.905,
precision 0.939 to 0.936; recall at 30 m 0.894 to 0.875, precision 0.924 to 0.922; false forks a frame 0.049 to 0.041. **Read beside, and worse: forks with
every branch 0.905 to 0.813** (174 forks; seeds 0.885 / 0.741 against 0.914 / 0.897), branches found 0.916 to 0.858 (353 branches). Seed 1 is far worse than
seed 0 here; two seeds do not say how large the loss is.

**What was learned**
- The hypothesis holds for the forks inside the intersections.
- It does not hold in full for the own lane: precision and false forks read like the base, but both seeds find fewer forks with every branch.
- The score ties, at the low side of the band, and junction F1 is just beyond its guard.

**What follows (the owner's to decide)**
- Nothing enters the base by this card. On D228 0b (outline labels for the lanes): this form is refused by the take-over rule too, though by far less than
  E483's (junction F1 -0.011 against -0.188). The lanes stay on the stored labels, as they are now.
- The label forms stay default-off on `lane/e484`, not merged; the tag `lane_center/E484` holds what ran.

**Run notes**
- `noinside` seed 0 failed twice with the same error, `OSError: [Errno 12] Cannot allocate memory` on a read from the Windows drive in a data-loader worker:
  at step 6484 (resumed from 6000) and at step 15881 (resumed from 15500). It does not share the base seed 0's batch order from step 6000 on. Seed 1 ran
  through.
- The fork reading is `tools/fork_places.py` (on `lane/e484`), written again from the definitions above because the first script was lost with the repository.
  It gives the reference values of E479.a and E483.d seed 1 exactly, and 18 of all 20 values of the reference table to the two digits printed
  (E482.o476mapnodes: 0.51 where the table has 0.50 near a node, 0.86 where it has 0.87 false outside). E483.d above is both seeds, the reference table has
  seed 1 only.
- The full test suite has not run on `lane/e484`.
