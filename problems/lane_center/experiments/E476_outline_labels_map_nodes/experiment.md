# E476 the champion on outline labels with the nodes placed by the map's intersections

The card is the json block below: `research check <problem> E476` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, chat III, 2026-12-05 about 17:20, "Yes, queue it", to "Should I train the champion once more without nodes inside
intersections (two seeds, about 5 hours)?", asked after E475.

```json card
{
 "id": "E476",
 "title": "the champion on outline labels with the nodes placed by the map's intersections",
 "question": "do the additional forks of the outline-trained champion (E475) come from the nodes inside the map's intersections: do they go when the outline labels keep the map's node placement?",
 "hypothesis": "yes: the outline form leaves about 42 non-event nodes a frame inside the map's intersections where the stored form leaves 10, and the network branches between them; with the map's placement the fork points inside fall back to about 1 a frame and the own-lane reading to the champion's, at the same topology F1",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E475.champ", "note": "the champion's recipe on the outline labels (E475, stored runs)"},
  "mapnodes": {"set": {"gt_intersections": "outline_mapnodes", "stage2": {"compile": 1}, "gpu_mb": {"stage2": 8500}}, "note": "the same, the nodes placed by the map's intersections; stop / exit and the intersection areas stay the outlines'"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}],
 "note": "kill list as E475. The score is a guard here: the answer is in the readings beside it, fixed in the text"
}
```

## Labels (VAL, 873 frames, node tables, mean a frame)
| form (`gt_intersections`) | nodes | in the map's intersection areas: event nodes | others | links | frames above 512 |
|---|---|---|---|---|---|
| `map` (stored, the champion) | 180.5 | 2.5 | 9.9 | 177.6 | 0 |
| `outline` (E475) | 224.7 | 6.5 | 41.6 | 221.8 | 3 |
| `outline_mapnodes` (this card) | 184.5 | 6.5 | 9.8 | 181.6 | 0 |

So "no nodes inside" means: as the stored form places them. The outline's own event points (stop / exit) stay nodes, and about 4 a frame of those lie
inside the map's areas. Pixel targets and centre lines are those of `outline`; only the node tables differ from E475 `champ`.

## What is read, and what answers the question
Beside the score, both seeds, against E475 `champ` and E467 `rand` (E475's table and definitions):
- fork points a frame inside the map's intersection areas: `rand` 0.93, `champ` 3.89. The placement explains them if `mapnodes` falls below 1.5; it does
  not if it stays above 3. In between: partly.
- own lane (D202): forks with every branch `rand` 0.84, `champ` 0.69; false forks a frame 0.15 / 0.37.
- `split_eval`, fork points outside the areas, junction F1.

## Cost
About 2.7 h a run, one after the other (8500 MiB reserved): 5.5 h.

## Design delta
None by this card.

## Plan
- Branch `lane/w128`: the value `outline_mapnodes` of `gt_intersections` (`lane_tok_data.lane_graph`: the outline form with the stored graph's pieces;
  the outline form changes nothing of a piece but its `segments`, which say where connector points are in an intersection). Token tables in a cache of
  their own. Test `test_outline_mapnodes_graph` and the argv cases in `test_lane_train`. Default off: no other run changes.
- The control is stored; both are compiled; the new runs differ from it in their commit by this switch.
- While running: the node gate at step 1000.

## Conclusion
**Verdict (2026-12-06, VAL 873 frames / 22 scenes, 2 seeds): `mapnodes` is a TIE.** Topology F1 0.754 against `champ` 0.759 (-0.0047, interval -0.0116 to
+0.0025, band 0.010; seeds -0.0015 / -0.0078). Prediction 0.000: hit. One guard broken: lanes found 0.759 against 0.772 (-0.013, limit 0.01). Junction F1
0.395 against 0.337. The judge's warning stands: 22 scenes are too few to trust the interval. Nothing changes, nothing is adopted, no D171 review (no KEEP).

**The question: partly.** Fork points a frame inside the map's intersection areas: 2.08 (seeds 2.16 / 2.01), against `champ` 3.89 and `rand` 0.93; the
score GT has 0.05. Fixed before the run: below 1.5 the node placement explains them, above 3 it does not, in between partly. About 61 % of what `champ` has
more than `rand` is gone.

**Beside the verdict.** Mean of two seeds, the same score GT and the same decode for all three; definitions as in E475's conclusion (E467 `rand` = trained
on the stored GT, another snapshot and evaluator hash).

| reading | `rand` | `champ` | `mapnodes` |
|---|---|---|---|
| topology F1 (P / R) | 0.756 (0.803 / 0.715) | 0.759 (0.768 / 0.750) | 0.754 (0.780 / 0.730) |
| junction F1 (P / R) | 0.391 (0.302 / 0.555) | 0.337 (0.235 / 0.602) | 0.395 (0.278 / 0.683) |
| lanes found | 0.743 | 0.772 | 0.759 |
| own lane, 30 m (D202): forks with every branch | 0.84 | 0.69 | 0.85 |
| own lane: branches found | 0.86 | 0.80 | 0.88 |
| own lane: false forks a frame | 0.15 | 0.37 | 0.24 |
| own lane: precision / recall 30 m | 0.88 / 0.85 | 0.82 / 0.84 | 0.83 / 0.84 |
| `split_eval`: score-GT forks with every branch | 0.48 | 0.53 | 0.58 |
| `split_eval`: delivered fork points a frame (share that rejoins) | 4.4 (0.54) | 7.2 (0.70) | 6.3 (0.58) |
| fork points a frame inside the map's intersection areas (false) | 0.93 (0.82) | 3.89 (3.65) | 2.08 (1.90) |
| fork points a frame outside them (false) | 3.44 (2.29) | 3.27 (2.10) | 4.22 (2.66) |

**What was learned**
- The hypothesis holds in part. As predicted: topology F1 unchanged, and the own lane's forks are as complete as with the stored labels (both seeds). Not as
  predicted: inside the map's areas 2.1 fork points a frame instead of about 1; own-lane false forks 0.24, not 0.15; own-lane precision stays at 0.83
  against `rand`'s 0.88.
- Unexpected: more fork points outside the map's areas than either other network (4.22 against 3.44 / 3.27; both seeds, 4.32 / 4.11, above all four seeds of
  the others). Not examined. Delivered fork points in total are only a little below `champ` (6.3 against 7.2) and well above `rand` (4.4).
- Not separated: what is left could come from the outline's stop / exit points, which stay nodes (6.5 against 2.5 event nodes a frame inside the map's
  areas), or from the outline's pixel targets and centre lines. No run tells these apart.

**What follows (the owner's to decide)**
- E476 changes nothing about the champion. While it ran, D222 made E472 `skipgap` (soft output layers on E467's recipe) the champion (main 34e6a2c0);
  `rand` here is its predecessor, without those layers, and no network of this card was read with them.
- With the map's node placement too, training on the outline labels does not beat `rand`: equal topology F1 and own-lane fork completeness, more false
  forks, lower own-lane precision. The outline GT is still not recommended as the lane training default (as E475).

**Run notes**
- Decode: the champion's thresholds as when E476 started, without D222's soft output layers (adopted afterwards); the same for all arms.
- `mapnodes_s0` was stopped at step 1 (the GPU was given to another chat's tests) and resumed; at step 7910 it failed (OSError ENOMEM on a read from the
  Windows drive in a data-loader worker; the kernel logged an order-4 page allocation failure while another test with four processes ran) and was resumed
  from step 7500. `resumed_at` is [1, 7500]: it does not share `champ_s0`'s batch order. `mapnodes_s1` ran through. The two seeds read alike.
- The inside / outside and own-lane readings come from scratch scripts (read-only, not in git); their definitions are the ones above and in E475.
