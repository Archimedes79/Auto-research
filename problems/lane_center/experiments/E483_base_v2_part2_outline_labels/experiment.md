# E483 base v2 part 2: the lane labels in outline form on the base

The card is the json block below: `research check <problem> E483` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, 2026-12-07, D228 ("If its a tie, lets use the outline gt for lanes and roads, if it can be generated from the h5") and D230 ("Mache alle Experimente weiter"); the same morning in the lead chat "please continue on your own". Card 01d of `temp/cards_base_v2_2026-12-06/01_base_v2.md` (critic-reviewed there; changed before the start: the control is E479's arm `a`, the hypothesis and prediction take in E482).

```json card
{
 "id": "E483",
 "title": "base v2 part 2: the lane labels in outline form (D221) on the base",
 "question": "on VAL (stored score GT, the soft layers delivered): is the base (E479 `a`) trained on the outline labels (stop / exit points and intersection areas from the guessed outlines) taken over by the D228 rule (TIE or better, no guard broken), and what does the own lane say?",
 "hypothesis": "topo F1 ties the base and junctions and the own lane are worse. E482 (stored outline-trained networks with today's layers, no every-branch loss): topo F1 +0.009 (`champ`) and +0.017 (`wide`) above the same recipe on the stored labels, junction F1 0.33 - 0.35 against 0.46, own-lane precision at 30 m 0.89 - 0.90 against 0.915, forks with every branch 0.69 against 0.87. Not known: what the every-branch loss does to the extra forks inside intersections. Refuted = pooled topo F1 more than 0.010 below the base, or a guard broken",
 "prediction": 0.002,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "base": {"from": "E479.a", "note": "the control: the base after part 1, as stored"},
  "d": {"set": {"gt_intersections": "outline", "stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap"}, "gpu_mb": {"stage2": 10600, "predict": 2000}},
        "note": "the base arm's settings plus the outline form of the lane labels (D221; E475's `outline`, not `outline_mapnodes`); eager"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}],
 "note": "the node PRECISION gate is not a kill line: the stored-GT gate reads lower by construction for outline-trained nodes (about 25 % more nodes, E475's note). Only the training labels change, the score GT does not. TEST is not touched"
}
```
**Verdict reading, written before the numbers:** the D228 rule (TIE or better, no guard broken; INCONCLUSIVE with a positive gain counts as better) decides topo F1 and the guards. Own lane (D202): precision at 30 m more than 0.02 below the control or false forks a frame more than 0.05 above it raises the flag. **If the rule is met and the flag is raised, the outline labels do not enter the base by this card: the lead asks the owner with E475 / E476 / E482 / this table side by side** (D228 0b says "if its a tie"; D201 / D202 say own-lane precision counts).
**Read beside:** junction precision / recall, own lane at 15 / 30 m, lanes found, vertices per 100 m (cap 14.3), the guard on lanes found read against the stored-label base.

## Design delta, validity, code
**Delta:** the labels only (D221, the owner's "use the outline version for everything from now on"); no module changes. Code: the switch `gt_intersections` is in main since the port of 2026-12-07 (default off; not an evaluator file).
**Validity:** the key off is the base as run (the port's unit tests and the full suite of the test window passed before E479); `train.log` must name the outline labels; the evaluator hash is unchanged.

## Cost
About 3.6 h a run (E479's 0.60 - 0.62 s a step), two seeds one after the other, about 7.3 h.

## Conclusion

**The outline labels do not enter base v2.** Topo F1 ties, but junctions get much worse, so the D228 rule refuses the arm.

*Written again on 2026-12-08 from the saved outputs of `research judge`, `tools/take_over`, `tools/own_lane` and `split_eval`: the first
text and `verdict.json` were lost with the repository that night. The verdict is not regenerated, because the snapshot tag `lane_center/E483`
was lost too (`research judge` refuses). The run records in `runs/` are the original files, committed from the run root on D:, where the run
folders `E483.d_s0` / `_s1` are.*

VAL, 873 frames, seeds 0 / 1; control = E479 `a`.

| reading | control | outline labels |
|---|---|---|
| topo F1 | 0.8017 / 0.8017 | 0.8015 / 0.7930 |
| junction F1 | 0.549 / 0.554 | 0.370 / 0.357 |
| lanes found | 0.774 / 0.769 | 0.788 / 0.778 |

- **Judge:** TIE (band 0.01): pooled gain -0.0045, interval -0.0140 .. +0.0062, seeds -0.0002 / -0.0088.
- **Take-over (D228):** REFUSED. Guard broken: junction F1 worse by 0.1877 (allowed 0.01). Flag, as information: the one-sided lower bound
  -0.0173 is below -0.010, which would ask for a third seed.
- **Other means:** F1@1 m 0.894 (+0.007), lanes found 0.783 (+0.012), duplicate share 0.011 (+0.002), vertices per 100 m 13.758 (+0.713,
  cap 14.3). 2.950 M parameters, as the control.
- **Own lane (D202), 873 frames with a start, control -> arm:** start found 0.993 -> 0.991; recall at 15 m 0.921 -> 0.905, precision
  0.939 -> 0.926; recall at 30 m 0.894 -> 0.863, precision 0.924 -> 0.900 (**flag**); forks with every branch 0.905 -> 0.675 (174 forks);
  branches found 0.916 -> 0.806 (353 branches); false forks a frame 0.049 -> 0.100 (**flag**).
- **Splits within 3 m:** precision 0.566 / 0.570 -> 0.325 / 0.307, recall 0.472 / 0.487 -> 0.278 / 0.243 (2212 in the score GT).
- **Run notes:** `d` seed 0 was stopped at step 13,100 for a disk compaction and resumed. No quiet timing.

**What follows:** the hypothesis holds (a tie in topo F1, junctions and the own lane worse). The next question is whether the stop / exit
nodes inside intersections cause the extra forks (E484).
