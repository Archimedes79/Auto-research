# E433 the path-loss network with the close-token step, timed on an idle GPU

The card is the json block below: `research check <problem> E433` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E433",
 "title": "the path-loss network with the close-token step, against the step alone, timed on an idle GPU",
 "question": "on VAL: does the network trained with the path loss (E431.reach), read with the close-token step, deliver a better graph than the champion read with the same step (E430.nms), and what do both cost on an idle GPU?",
 "hypothesis": "the path loss bought more true lanes (+0.031) with duplicate branches (+0.035); the close-token step removes duplicates, so the combination keeps part of the lanes and junction recall without the duplicates",
 "prediction": 0.005,
 "kind": "compare",
 "control": "nms",
 "seeds": [0, 1],
 "arms": {
  "nms": {"set": {"import_weights": "runs/e430_nms_s{seed}"}, "note": "E430.nms again (the same weights), measured on an idle GPU"},
  "reachnms": {"set": {"import_weights": "runs/e433_reachnms_s{seed}"}, "note": "the weights of E431.reach with args token_nms (qthin.PRESETS dir14) added"}
 },
 "rule": {},
 "kill": [],
 "note": "a combination chosen after the VAL read of E431: 'more lanes found' reads again, on the same frames, the effect that selected this arm, so it confirms nothing about new data; the predicted gain lies inside the band, so the expected verdict is TIE, not shown better; no adoption without the owner"
}
```

## Plan
- No code. Imports: `runs/e433_reachnms_s{0,1}` from E431.reach (its `import.json` records both files; every tensor asserted equal).
- Runs: predict and evaluate, one run at a time on an idle GPU, so that `cost.quiet` = 1. TEST is not touched.
- Check: `nms` should give E430.nms's graph numbers exactly (the same weights; the network code changed since E430 by options that are off for
  it). If it does not, the change altered this path and nothing here is compared with E430; E433's own two arms stay comparable.
- Time and memory are described, not judged: `cost.ms_median` per seed beside E428.snap's 19.96 / 20.10 ms (quiet 1). A run with
  `cost.quiet` = 0 supports no time statement.

## Prediction and what would refute it
VAL against `nms`: topo F1 +0.005, lanes found +0.015, duplicates within 0.01. The last needs the step to remove about 0.030 of duplicates
from `reach` (0.102 against `nms` 0.062); on the champion it removed only 0.006 and on the thinning head they stayed high (0.079 -> 0.092),
so this is the weakest part. Refuted: lanes found not higher on both seeds, or topo F1 not higher, or duplicates more than 0.01 above `nms`.

## Design delta
None: both arms read networks that exist.

## Conclusion
**Verdict** (`research judge`, 2026-11-28, `verdict.json`): `reachnms` **TIE** against `nms`: topo F1 0.7023 -> 0.6950, -0.0072 [-0.0138,
-0.0007] (seeds -0.0061 / -0.0083); the duplicates guard broken. **Refuted** (topo F1 not higher; duplicates +0.031). VAL 873 frames in 22
scenes; nothing adopted.

- `nms` gives E430.nms's graph numbers exactly.
- Means of the seeds, nms -> reachnms: lanes found 0.714 -> 0.745 (+0.031, both seeds; the effect that selected this arm, on the same
  frames), junction recall 0.586 -> 0.707, junction F1 0.323 -> 0.313, F1@0.5 0.682 -> 0.690, heading 8.99 -> 9.97 deg, duplicates 0.062 ->
  0.093, vertices 17.45 -> 18.32.
- Cost (`cost.quiet` = 1, described): median 21.53 / 21.33 ms for `nms`, 21.22 / 21.47 ms for `reachnms`, beside E428.snap's 19.96 / 20.10 ms;
  peak memory 95.3 MB for both.
- Learned: the close-token step does not remove the path loss's duplicates; the lanes it buys come with them.
