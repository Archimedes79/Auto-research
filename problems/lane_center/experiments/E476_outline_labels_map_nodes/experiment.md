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
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
