# E472 the champion of D219 with the soft output layers

The card is the json block below: `research check <problem> E472` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E472",
 "title": "the champion of D219 (one run from random weights) with the soft output layers",
 "question": "on VAL: do the soft skip-link and gap-closing layers of E450 add topo F1 on the networks of E467 `rand` without breaking a guard, at the delivered thresholds (0.3) or with the threshold 0.4 in the layers and the read-out?",
 "hypothesis": "a gain, smaller than the +0.026 on E457 `flat` (E468): `rand` already delivers fewer duplicates (0.020 against 0.034) and fewer vertices (15.2 against 16.5 per 100 m), so there is less to remove; bought again with junction recall",
 "prediction": 0.018,
 "kind": "compare",
 "control": "rand",
 "seeds": [0, 1],
 "arms": {
  "rand": {"set": {"import_weights": "runs/E467.rand_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "the control: E467 rand's networks byte for byte, predicted and scored again"},
  "skipgap": {"set": {"import_weights": "runs/e472_rand_skipgap_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "primary, named before the runs: the same weights with skip_suppress and close_gaps at E442's settings (t_short 0.3)"},
  "skipgapt04": {"set": {"import_weights": "runs/e472_rand_skipgap_t04_s{seed}", "decode": {"link_thr": 0.4}, "gpu_mb": {"predict": 2000}}, "note": "the layered system of E450 with the threshold 0.4: layers at t_short 0.4, read out at 0.4"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [],
 "note": "ordered by the owner in chat on 2026-12-04 (D220). No training: predict and evaluate of stored networks. The layers' settings are those of E442 / E450 (chosen on TRAIN for the former champion's heads), not re-tuned for this head. VAL was read often: a gain is a result on frames read before. No adoption without the owner"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

Card review: none. The arms are E468's, repeated on another network's weights.

## Why
- E468 (E457 `flat` with the layers, topo F1 0.768) is the highest VAL number on record, E467 `rand` (0.756) the best network without them. Whether
  the layers' gain also adds on `rand` is not measured; D219 names this gap.

## Imported networks
`<runs root>/lane_center/e472_rand_skipgap_s{0,1}` (model.pt sha256 7c14ee6593f5dadd / 0a3c091d6af37b26) and `e472_rand_skipgap_t04_s{0,1}`
(7b940d9d42bb66b3 / 01dbbcf068db194c): `E467.rand_s{0,1}` (4e5b52d090b672c3 / 7c8115de03be0680) with the layers' two settings added to the args, every
tensor equal to the source's (asserted by the writing script; `import.json` in each folder).

## Validity checks (before any verdict is used)
- `rand` repeats E467.rand's stored graph numbers (topo F1 0.7597 / 0.7526, there under evaluator 518b1fbe4116); else stop and find what differs.
- Per frame, the node positions, p_none, node type probabilities and kept nodes of both layered arms equal `rand`'s.

## Design delta
As E468: R1: two fixed soft layers on the wiring (`jtoken.skip_suppress`, `close_gaps`), no parameter, not learned; whether the hard top-8 successor search
inside the skip layer satisfies R1 is the owner's call at an adoption. R7: the read-out's thresholds are then also inside the forward. R3: the layers' time per
frame. DESIGN.md changes only at an adoption.

## Plan
- No new code: branch lane/e472 on top of lane/adopt-rand (f08ec7ed, the code of D219 on today's main; evaluator 28e6878b464e). Imports written as above.
- Runs: predict and evaluate of the three arms, both seeds (6 runs; predict reserves 2000 MiB). TEST is not touched.

## Conclusion
Judged 2026-12-04 (`research judge lane_center E472 --write`, records commit e9e32c59; snapshot 099340e5bd44). Score `graph.topo_F1`, split VAL (873 frames,
22 scenes: the judge warns that a scene bootstrap is narrow below about 30 scenes), 2 seeds, 2000 draws, band 0.010, control `rand`. TEST not used.

**`skipgap` KEEP**: topo F1 0.7768 against 0.7561, +0.0207 [+0.0173, +0.0242] (seeds +0.0177 / +0.0236). **`skipgapt04` KEEP**: 0.7762, +0.0201 [+0.0169, +0.0234]
(+0.0172 / +0.0230). No guard broken. The prediction (+0.018) is hit.

Means of the seeds; `flat + layers` (E468 `skipgap`) and the former champion (E466) are read beside, scored by the evaluator of before D218:

| metric | `rand` | `skipgap` | `skipgapt04` | `flat + layers` | former champion |
|---|---|---|---|---|---|
| topo F1 | 0.756 | 0.777 | 0.776 | 0.768 | 0.705 |
| topo precision / recall | 0.803 / 0.715 | 0.827 / 0.733 | 0.829 / 0.730 | 0.822 / 0.720 | 0.734 / 0.678 |
| junction F1 | 0.391 | 0.456 | 0.469 | 0.419 | 0.312 |
| junction precision / recall | 0.302 / 0.555 | 0.435 / 0.480 | 0.466 / 0.473 | 0.372 / 0.479 | 0.212 / 0.594 |
| F1@0.5 / F1@1.0 | 0.704 / 0.875 | 0.704 / 0.876 | 0.704 / 0.876 | 0.695 / 0.869 | 0.685 / 0.856 |
| lanes found | 0.743 | 0.748 | 0.747 | 0.743 | 0.717 |
| duplicates | 0.020 | 0.011 | 0.012 | 0.014 | 0.065 |
| vertices per 100 m | 15.2 | 13.2 | 12.9 | 14.1 | 17.4 |
| heading error (deg) | 8.02 | 8.05 | 8.01 | 8.63 | 8.74 |

**Validity.** `rand` repeats E467.rand: on both seeds the stored VAL dumps are equal in every field on all 873 frames except the cost block (times, memory, the
quiet flag), and the scores are the same (the evaluator moved from 518b1fbe4116 to 28e6878b464e without changing them). The layered arms differ from `rand` only
in the link candidates and link records, the wiring's none probability (`none_cls` of the predict dump) and the delivered headings (and times); positions,
existence, node type probabilities, flags, cells and sections are equal.

**Against `flat` with the layers** (a scratch paired scene bootstrap, not the judge): `skipgap` +0.0091 [+0.0042, +0.0144] (seeds +0.0098 / +0.0085, 18 of 22
scenes up). The interval lies above 0 and the gain below the band of 0.010: not a gain by the problem's rule. Per frame `skipgap` beats `rand` by more than 0.02
frame topo F1 in 342 / 432 of 873 frames (seeds 0 / 1) and loses in 7 / 11.

**Forks** (scratch, no record; the code of E450's diagnostic and of D202's own-lane reading, which on today's code repeat E450's recorded values for the champion
of then: forks found completely 0.51, false forks 10.6, own lane 0.828). Means of the seeds:

| | `rand` | `skipgap` | `skipgapt04` | `flat + layers` |
|---|---|---|---|---|
| whole picture (1993 GT forks): forks found completely | 0.457 | 0.357 | 0.354 | 0.346 |
| false forks per frame | 7.11 | 3.58 | 3.11 | 4.58 |
| GT entry-exit pairs joined / right among the joined | 0.563 / 0.581 | 0.572 / 0.569 | 0.571 / 0.572 | 0.550 / 0.571 |
| own lane (D202, 174 forks within 30 m): forks with all branches | 0.842 | 0.865 | 0.860 | 0.819 |
| own lane: branches found | 0.862 | 0.891 | 0.887 | 0.869 |
| own lane: precision / recall at 30 m | 0.878 / 0.853 | 0.915 / 0.872 | 0.915 / 0.870 | 0.898 / 0.849 |
| own lane: false forks per frame | 0.149 | 0.049 | 0.046 | 0.080 |

- Whole picture: the layers find forks completely less often, as on the former champion (0.525 to 0.330 there), and deliver half the false forks. The measure
  counts a jump link beside a path as a found fork, so it is read with the false forks.
- Own lane, as D202 counts it (a branch is there when the delivered graph reaches it): no cost seen; every row is a little better with the layers. The fork rows
  differ by a few of 174 forks and the seeds differ by as much (`rand` 0.868 / 0.816, `skipgap` 0.885 / 0.845): read as "not worse".
- This reading does not ask for a branch node where the branch opens. The champion review (D171, `review_skipgap.md`: doubt) finds that fork nodes are traded
  away on the own lane too: delivered branchings within 6 m of an own-lane GT fork -0.052 [-0.092, -0.006], and single frames of one seed lose an own-lane way
  outright.
- The level of D202's reading is much too kind (found after the verdict, scratch, `temp/fork_nodes_2026-12-04/ego_depth.py`): it tests 3 m into each branch,
  where a turn has hardly left the straight. On the same 174 forks, `rand` / `skipgap`: complete at 3 m 0.842 / 0.865, at 6 m 0.647 / 0.673, at 10 m 0.448 /
  0.457, at 16 m 0.368 / 0.377. The layers are not worse at any depth.
- Two limits on the line above (the review): its 3 m figures follow links to 30 m from the ego and the deeper ones to 46 m; at 46 m the 3 m figures are
  0.897 / 0.925. "Not worse at any depth" holds for the means of the seeds: seed 1 at 10 m reads 0.448 -> 0.437, and no interval at 6 m or deeper excludes 0.
- The diagnostics: `temp/_session_scratch_e467_layers/` (`compare.py`, `boot472.py`, `forks472.py`; not in git).

**Read.** `rand` with the layers is the highest VAL topo F1 on record, and its vertices per 100 m (13.2) are within R3's 14.3, which `rand` alone (15.2) is not.
The price is junction recall (0.555 to 0.480). The layers' settings were chosen for the former champion's heads and not re-tuned.

**Time per frame** (measured after the verdict, 2026-12-05 07:12 to 07:18, idle GPU, every pass quiet; `temp/_session_scratch_e467_layers/time_layers.py`):
the layers add 1.4 / 1.7 ms per frame (seeds 0 / 1, median of the per-frame differences) to about 21 ms; other statistics give 1.1 to 2.5 ms. The read-out
after the network is not timed.

**Champion review** (D171, 2026-12-05): `skipgap` **doubt** (`review_skipgap.md`). The gain holds on re-scoring. Open are the owner's calls on fork nodes
against precision and on R1, and a delivery-only option that writes the two settings into the model's args (no config can produce this network today).

**Follows.** Nothing is adopted; the champion stays as D219 sets it. An adoption needs the owner's word, the owner's call on the hard top-8 search inside the
skip layer (R1), the owner's acceptance of the time per frame (R3) and that delivery-only option.
