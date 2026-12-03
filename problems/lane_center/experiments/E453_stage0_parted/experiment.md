# E453 P7, the stage-0 part: the chain from the lane head B' on the parted GT against the same chain on the stored splits, both with the refined table

The card is the json block below: `research check <problem> E453` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E453",
 "title": "P7, the stage-0 part: the chain from the lane head B' on the parted GT against the same chain on the stored splits, both with the refined table",
 "question": "on VAL against the parted score GT: when the lane head B' (stage 0: E273 phases 2 - 7, E292 phases 3 4 5 6 9, from the stored E271 grid head) is trained on the parted lane GT with the refined table, and the token cache, stage 1 and stage 2 on the same labels, does that chain beat the same chain on the stored splits with the refined table? (E452, with the stored B', which had learned the stored GT: the parted splits lost 0.022 topo F1)",
 "hypothesis": "E452 found where the loss is not and where it may be (token cache manifests of the two seed 0 runs; seed 1 gives the same picture). The allowed-pair gate is not it: GT links reachable in the gate 0.981 / 0.981 on VAL (table / refined). The frozen B' is part of it: its node recall at the matching radius is 0.860 / 0.846 on VAL (0.923 / 0.901 TRAIN), the GT links with both ends covered by a token at K 512 0.953 / 0.942 (0.984 / 0.971 TRAIN), the GT links reachable along the tokens 0.942 / 0.938. A regression of the card review (scratch, no record) of the per-frame topo F1 difference (refined - table) of E452's two seeds on the 873 VAL frames on the per-frame difference of the GT links with both ends covered (cov_links_at[:, 3] / n_links of the cache; slope 1.1 - 1.3, correlation 0.27 / 0.33, explains 0.009 of 0.0175 / 0.0221) and of the reachable links (n_reach / n_links, explains 0.005 of each) puts 0.005 - 0.009 of the 0.022 on the frozen maps; the rest (stage 2 trains only the node head, the 2 m node cell holds one node where branches part by 0.5 m, the 3 more nodes per frame of the parted GT) is not accounted for. A B' that has seen the parted event positions places its nodes there: (1) after the tokens step the B' node recall, the covered links and the reachable links of refined0 (keys numbers b_node_recall_at_r, coverage_at_K.512.links_both_ends, links_reachable_per_gt_link of the cache manifest) are not more than 0.01 below table0's; (2) the topo F1 loss of E452 shrinks by what the frozen maps explain: refined0 minus table0 about -0.015 (-0.013 to -0.017; -0.01 would be the optimistic end), against -0.022 with the stored B'; (3) the guards F1@1.0 and lanes found are not more than 0.01 below the control's, vertices per 100 m not more than 1.0 above, duplicates not more than 0.01 above. Reported, not tested: split and merge nodes within 3 m and forks with every branch delivered on the parted score GT (E452: 0.19 table, 0.36 refined; 0.27 / 0.27), junction F1 (E452: 0.115 / 0.244). The effect of the retrained B' is read as D = (refined0 - table0) - (e452refined - e452table), see 'Prediction'",
 "prediction": -0.015,
 "kind": "compare",
 "control": "table0",
 "seeds": [0, 1],
 "steps": ["stage0", "tokens", "stage1", "stage2", "predict", "evaluate"],
 "arms": {
  "table0": {"set": {"stage0": {"enabled": 1, "e271_from": "runs/e271_a_s{seed}"}, "tokens": {"enabled": 1}, "gt_table": "refined", "score_gt": "parting"}, "note": "the control: the base config from the stored E271 grid head through the whole chain (stage 0, the run's own token cache, stage 1, stage 2), the lane GT as stored with the refined table (r2) in stage 0, the cache and stage 2; scored against the parted score GT (copy p2, signature bf069d768c99)"},
  "refined0": {"set": {"stage0": {"enabled": 1, "e271_from": "runs/e271_a_s{seed}"}, "tokens": {"enabled": 1}, "gt_splits": "parting"}, "note": "the change: the same chain on the GT tool's parted lane graphs (p4) with the refined table (r2), in stage 0 phases 2 - 9 (QData splits parting), the token cache, stage 1 and stage 2; scored against the parted score GT copy p2 (the arm trains on p4; the open question of D195 is the copy, E452 had the same pair)"},
  "champ": {"from": "E451.champ", "note": "reference, no candidate: the champion of D182 scored against the same score GT"},
  "e452table": {"from": "E452.table", "note": "reference: the stored B' with the stored splits and the refined table (E452's control)"},
  "e452refined": {"from": "E452.refined", "note": "reference: the stored B' with the parted splits (E452's change, CUT)"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "e273.p3.gate_node_f1", "after_step": 0, "below": 0.70},
          {"metric": "e292.p3.gate_node_f1", "after_step": 0, "below": 0.70},
          {"metric": "e292.p3.gate_node_prec_2m", "after_step": 0, "below": 0.85},
          {"metric": "e292.p3.gate_node_rec_2m", "after_step": 0, "below": 0.82},
          {"metric": "curve", "after_step": 500, "above": 0.8}, {"metric": "total", "after_step": 500, "above": 2.6}],
 "note": "D190, D195, D198, D203 (the owner, 2026-12-01; D203 is 'Ja, vorbereiten' to the stage-0 part of P7 after E452's CUT: the preparation; the start is D205's: the chat that holds the card starts it, after E454 and E455, once the critic has accepted it, `research check` is clean, the code is committed with the tests green and the timing rule of D189 is done). This is the stage-0 part of P7 only: the 480 tokens and the junctions held out of TRAIN (the memorised-places risk of PLAN_split_spline section 8) are not part of it and stay untested. The change of code: net/prep/lane_gt_data.py (QData splits / table, a cache of the refined handle scales), training/train/qgraph_train.py (--gt-splits, --gt-table), training/train/lane_train.py (the run's labels reach the B' parts of stage 0; stage0.e271_from) and the base config's key stage0.e271_from, off. The E271 grid head reads the old graph GT of B123 (dense lane points and tangents only), not the lane GT or its events, so both arms start from the same stored head runs/e271_a_s<seed> (no noise between the arms from it; its weights are imported, named in _weights_from; the status of e271_a_s0 records an old CUDA error beside state done, and its model.pt is the head that qgraph_train's default --head names; both arms use it alike). The stage 0 gates (150 VAL frames) read the stored VAL GT in both arms, so their numbers compare. Kill rules: the node-F1 gate compares the delivered nodes with the GT lane points, so event places do not touch it; only prec_2m and rec_2m read the stored table's nodes, of which splits and merges are about 3 %, so the expected shift of those two is at most 0.03. The thresholds sit 0.07 - 0.095 below E447's healthy runs (node F1 0.78, precision 2 m 0.92, recall 2 m 0.90 - 0.91). They apply to both arms: a kill of table0 makes the comparison INVALID, a kill of refined0 is a CUT by rule whatever its numbers; the first node gate (e273.p3; healthy E447 / E440 runs 0.768 - 0.781 node F1) arrives after about 20 min, the e292 gate after about 50 min. The curve and total rules read stage 2's log; stage 0's rows are keyed e273.p3.total and so on, so they never fire there; stage 2 total peaked at 2.29 / 2.35 in E452.refined, the margin of 2.6 is 11 %. The verdict is the standard rule on topo F1 with the guards, refined0 against table0, with max_seed_spread 0.01 (the control's seeds were 0.004 apart in E447 and 0.002 in E452.table). The junction numbers against the parted score GT favour any system trained on parted labels by definition, so they decide nothing: split / merge nodes within 3 m and forks with every branch delivered (evaluation/split_eval.py) and the token cache's manifest numbers (`lane_tokcache report`) are read beside the verdict. A KEEP of refined0 would still need a later measure card (not yet numbered) that scores it against the stored score GT and both parted copies, the champion review and the owner's word; no adoption from this card. TEST is not touched"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
E452 (2026-12-01): training on the parted splits with the stored B' lost 0.022 topo F1 (CUT), found the forks twice as often (split nodes within 3 m 0.19 ->
0.36) and delivered every branch of a fork no more often (0.27 -> 0.27). The loss sits within 10 m of the ground-truth forks and merges, against the parted
copies and the stored GT alike. The token cache's manifest of the two seed 0 runs shows where: the gate is not the cause, the frozen B' is part of it (it learned
the stored GT's event places; plan section 8: "frozen event maps"). PLAN_split_spline P7 asks for everything from stage 0 on the new labels. Stage 0 took 70 -
77 min per seed in E447 (E440: 206 / 234 min) and the whole chain 148 - 165 min; the labels of this card refit the refined handle scales per item (0.27 -
0.31 s an item without a cache, 0.11 s for table0 and 0.19 s for refined0 with one: scratch timings of the card review, one CPU), so the card's code keeps
them in a cache like the stored GT's: two files of fitted scales (`lane_gt_data.build_scales`, one per label set, shared by the seeds; the name holds the GT
store and the hash of qtargets.py and lane_table.py, so an edit of either forces a rebuild), made by the first stage 0 of each or beforehand.

## Design delta
Code, default off, with tests (`net/tests/test_qgraph_train.py` 7, `test_lane_train.py` `test_stage0_labels`, `test_lane_parting.py` `test_config`):
- `lane_gt_data.QData(splits="joint" | "parting", table=None | "refined")`: the parted graph from `GtGenerator.load_parted_lane`; with the refined table the node
  table is made from `lane_table.events_apart` and its handle scales on the fine grid (the same as the token cache's `frame_table`), read from a cache file of
  their own (`scales_path`) or fitted per item; pixel targets and the simulated map come from the graph itself.
- `qgraph_train --gt-splits / --gt-table`: in the part's recipe (an old recipe is the stored GT's); phase 1 refuses them; the gates keep the stored VAL GT.
- `lane_train`: the run's `gt_splits` / `gt_table` reach the parts after e271; `stage0.e271_from` replaces the first part by a finished E271 head; a run with
  labels of its own may now train a stage 0 (it was refused: stage 0 learned the stored GT).
At an adoption only (not from this card): a new rule R17 "a split or a merge lies where two branches are 0.5 m apart; entry and exit stay at the lane -
connector joint (D188)", the base config's labels as in E452's design delta.

## Plan
- Tests: the three above green, then `research tests lane_center --all` on the rebased branch before any start; `research check lane_center E453`; the card
  critic and the code critic (`ar-critic`) once more after their findings are made.
- Start under D205 (the conditions are in the note), not before. Time: stage 0 about 75 - 100 min a run, the whole chain 2.5 - 3 h, in all 10 - 12 h for four runs; stage 0 reserves
  8100 MiB and stage 2 6000 MiB (more than the 12 GB card), so a stage 0 and a stage 2 never run side by side; tokens, stage 1 and predict can. The first thing read
  after each tokens step: `lane_tokcache report` of both arms (node recall at the matching radius, covered links) against E452's numbers.
- Before the start: the evaluator hash of the start commit (`adapter.evaluator_now()`) must be e731a6ff80e4, the hash of the references `champ`, `e452table` and `e452refined`. D206 (main, bc773a0a) moves `qtargets` into the GT tool and adds the tool's file to the evaluator's files, so a start commit that carries it has another hash: then the three references are scored again first (their stored dumps, the evaluate step), else the judge refuses them and D cannot be read; E453's own two arms stay comparable with each other. The two files of fitted scales are named by the hash of qtargets.py: a move of it renames them, they are built again. This card starts from a commit based on main at D205 (before D206), hash e731a6ff80e4.
- Before the start (done 2026-12-02, D189 timing step): the two files of fitted scales are built (`lane_gt_data.build_scales(splits=..., refined=True)`, 9287 frames each, the TEST rows are not in them) and the data path is timed on 100 TRAIN items, one CPU process, box at load 17: 0.239 s an item for the champion's stored labels, 0.161 s for table0, 0.249 s for refined0, so the data floor at batch 4 and 6 workers is 0.159 / 0.107 / 0.166 s a step; the labels of this card cost no more than the champion's (refined0 +4 %), the step time stays set by the GPU.
- Judge, split_eval on the parted score GT, D, conclusion. D = the mean over the 22 scenes of (refined0 - e452refined) - (table0 - e452table), with its interval by
  `Evaluation.stats.bootstrap_scenes` (the judge's function, 2000 draws, seed 0) on the `per_scene` of the four arms' `result.json`; the script is kept in `temp/`
  and named in the conclusion. TEST is not touched.

## Prediction and what would refute it
`refined0` minus `table0`, pooled: topo F1 about -0.015 (the prediction_hit of the judge is |gain - prediction| within the band 0.010; the reading below decides, not
that flag). B' node recall, covered and reachable links within 0.01 of the control's (refuted below -0.01). Guards as in the hypothesis. The reading is made on
D = (refined0 - table0) - (e452refined - e452table), from the per-scene scores by the same paired scene bootstrap (the verdict itself compares only refined0
with table0; the interval of D is about +-0.014 with 22 scenes and 2 seeds, so a recovery of 0.01 is seen as significant less than half of the time):
- the lower end of D's interval above 0: the frozen maps are a cause, the size is D (expected +0.005 to +0.009; +0.015 or more would be "mostly gone").
- the upper end of D's interval below +0.010: they are at most a small part; the 2 m node cell is the next candidate.
- anything else: not resolved by 22 scenes and 2 seeds. This is the likely outcome (at the expected D of about +0.007 the interval clears 0 in about one run of
  six); then the owner decides between a third seed and the node cell.
D is always stated with its interval and per seed; a point estimate alone decides nothing.
A verdict INCONCLUSIVE (gain beyond the band, interval through 0): a third seed, 2 more chains (about 3.5 h), asked of the owner first. KEEP (more than +0.01):
a candidate, needs the measure card, the champion review and the owner. TIE or CUT with the splits won: the owner decides whether the parted splits are a goal
worth the cost (D188); at CUT they are not adopted. The references say how much a retrained B' alone changes (e452table against table0).

## Conclusion
2026-12-03. **refined0 against table0: TIE** (`verdict.json`, `research judge`, commit ef47b2af): topo F1 -0.0082, interval [-0.0205, +0.0027], seeds -0.0140 / -0.0024; **three guards broken**: F1@1.0 -0.0119, lanes found -0.0211, vertices per 100 m +1.07 (allowance 1.0). VAL, parted score GT bf069d768c99, evaluator e731a6ff80e4, 22 scenes (the judge's warning on so few holds for every interval here). Snapshot fd66eaa2c9ee.

| mean of the two seeds | champ (E451, rescored) | e452table | e452refined | table0 | refined0 |
|---|---|---|---|---|---|
| topo F1 | 0.7079 | 0.7113 | 0.6893 | 0.7129 | 0.7047 |
| F1@0.5 / F1@1.0 | 0.681 / 0.854 | 0.685 / 0.857 | 0.669 / 0.833 | 0.682 / 0.859 | 0.677 / 0.847 |
| lanes found | 0.703 | 0.709 | 0.666 | 0.711 | 0.690 |
| vertices per 100 m / duplicate share | 17.45 / 0.065 | 17.51 / 0.061 | 18.89 / 0.043 | 17.71 / 0.062 | 18.78 / 0.039 |
| junction F1 | 0.115 | 0.115 | 0.244 | 0.119 | 0.267 |
| split nodes within 3 m, recall / precision | 0.18 / 0.06 | 0.19 / 0.06 | 0.36 / 0.12 | 0.18 / 0.06 | 0.39 / 0.13 |
| split nodes within 1 m, recall | 0.03 | 0.04 | 0.18 | 0.03 | 0.19 |
| merge nodes within 3 m, recall / precision | 0.22 / 0.07 | 0.21 / 0.07 | 0.55 / 0.17 | 0.24 / 0.08 | 0.61 / 0.18 |
| forks with every branch delivered | 0.256 | 0.273 | 0.269 | 0.270 | 0.293 |

Against the hypothesis:
1. **Held.** B' trained on the parted GT covers the lanes as well as the control's (token cache, VAL, refined0 minus table0 per seed): node recall -0.004 / +0.005, links with both ends covered at K 512 -0.002 / -0.002, links reachable -0.002 / -0.001. The stored B' had lost 0.014 / 0.015, 0.011 / 0.010 and 0.004 / 0.004 there.
2. **D = (refined0 - table0) - (e452refined - e452table) = +0.0141, interval [+0.0050, +0.0229]**; per seed +0.0039 [-0.0050, +0.0131] and +0.0242 [+0.0118, +0.0364]. By the reading written before: the lower end is above 0, so the frozen maps of E452 were a cause of its loss. Their share is poorly measured: the two seeds differ by 0.02, and the pooled value is above the expected +0.005 to +0.009. e452refined minus e452table is -0.0200 [-0.0293, -0.0112], refined0 minus table0 by the same bootstrap -0.0060 [-0.0167, +0.0035] (the judge's -0.0082 pools the counts, this one the per-scene scores). A retrained B' alone changes nothing (table0 minus e452table -0.0001 [-0.0052, +0.0057]). The judge's prediction (-0.015) counts as hit (within the band).
3. **Refuted** for the guards: F1@1.0, lanes found and vertices are beyond the limits (above); duplicates are fewer.

What the parted splits buy and cost with a chain trained on them from stage 0: split nodes within 3 m 0.18 -> 0.39 and merge nodes 0.24 -> 0.61, junction F1 0.12 -> 0.27 (these favour the parted labels by definition); forks with every branch delivered, the number a path planner needs, only 0.27 -> 0.29; against it topo F1 -0.008 (inside the band), 2 points fewer lanes found, 1.2 points less F1@1.0 and one vertex more per 100 m. No candidate and no adoption. By the card, the owner decides whether the parted splits are a goal worth this cost (D188). Not covered: the 480 tokens and the junctions held out of TRAIN (the rest of P7), the stored score GT, TEST.

**Why the forks stay incomplete** (added 2026-12-03 at the owner's word, "Untersuche die Ursache"; read-only from the stored read-outs of the four runs, no training, no record, not reviewed by a critic). The 2210 forks of the parted score GT on VAL, every branch reached as `split_eval` defines it (reproduced exactly); means of the two seeds. "Ideal links" = links taken from the GT between nodes the net has (within 2 m of a GT lane; downstream pairs up to 12 m, dumped candidates up to 40 m), counted together with what was delivered: an upper mark of this construction, not an exact bound.

| share of the forks with every branch reached | table0 | refined0 |
|---|---|---|
| delivered | 0.27 | 0.29 |
| ideal links on the kept nodes | 0.48 | 0.56 |
| ideal links on all 512 tokens | 0.68 | 0.73 |
| link thresholds 0.15 / 0.10 instead of 0.3 / 0.2 (delivered fork nodes per frame about 9 -> 20; the GT has 2.5) | 0.44 | 0.46 |
| keep threshold 0.95 instead of 0.6 | 0.28 | 0.30 |

- **The parted labels helped the nodes, the wiring did not follow:** what the kept nodes allow rose by 8 points, what is delivered by 2.
- **The wiring takes one branch.** At a fork source of the run's own table (`successor_groups`) all branches are linked in 12 - 16 % (a single successor: 93 %). Forks whose branches share a link class, all nodes kept: the weaker branch's median probability is 0.000 (stored only from 0.05). Stage 1 and stage 2 of both arms train with `fork_loss` off: the likelihood of the SUM over the successors (`loss_jtoken` fork 'any'), which one branch satisfies.
- **Long links across intersections are weak:** 2013 of the 2210 forks lie in or at the entry of an intersection (within 1 m of a connector point inside one), where the node table has no node, so branches there are often long links (> 8 m). A single long successor is linked in 47 - 53 % (short: 96 - 97 %). With all nodes kept, two long branches are both linked in 7 - 9 % in either arm, two short ones in 17 - 24 % (table0) and 33 - 37 % (refined0). The other 197 forks: ideal links on the kept nodes 0.87 - 0.88, delivered 0.31 / 0.34, so there the loss of branches is the wiring alone.
- **Nodes are the second part:** 27 % of the forks (refined0) are not reached even with ideal links on all tokens, and keeping the needed tokens would add up to 17 points; a higher keep threshold alone adds 1.
- Prior test of the loss: E437 (`fork_loss` all in stage 2 only) against its own control E436.champ gives 0.264 -> 0.283 on this measure (per seed +0.019 / +0.020). The loss in stage 1 and 2 together (P2 of `PLAN_split_spline.md`; the code is there, default off) has not been run.
- Scripts, not in git: `temp/e453_cause_2026-12-03/` (`ladder.py`, `fork_mass.py`, `inside.py`, `delivered_only.py`, `pics.py`).

Run notes: table0_s1 failed on 2026-12-02 21:45:33 in stage 2 after step 600 (`torch.AcceleratorError: CUDA error: unknown error`, trainer.py:251; another training, E463.ctx1_s1, ran on the GPU then, no cause shown) and was resumed on 2026-12-03 02:11 with `research resume ... --failed` from the checkpoint of 21:44; whether a resumed run equals an uninterrupted one was not checked. The control's seeds are 0.0094 apart (0.7176 / 0.7082, the resumed one the lower), just inside `max_seed_spread` 0.01. The runs had been held once before (2026-12-02, 05:45 - 08:35, for E454 / E455). Scripts, read only, not in git: `temp/sigma_post_2026-12-02/` e453_D.py (D), e453_cache.py (hypothesis 1), e453_split.sh (split_eval), e453_side.py (the table).
