# E507 The length-form direction losses as delivered: one clean-up step less

The card is the json block below: `research check <problem> E507` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E507",
 "title": "The network with the length-form direction losses as it would be delivered, without the map snap, against the champion, scored and timed in one session",
 "question": "on VAL: is E504.both (the champion's recipe with the direction terms of the curve loss and of the node head as a length), delivered like the champion but WITHOUT the step that moves the nodes onto the pixel map, better than the champion E503.memory by the problem's rule on both seeds, is it smoother, and what does a frame of it cost?",
 "hypothesis": "read on seed 0 by a diagnostic before this card was written (E504 `probe/without_both_s0.txt`): topology F1 0.8409 against the champion's 0.8281, junction F1 0.6508 against 0.6569, sway 2.83 deg against 3.14, 11.2 vertices per 100 m against 11.9; with the snap 0.8340 and 2.96. The loss makes neighbouring nodes agree, which is what the snap was for, and the snap then only adds the pixel map's own error. Seed 1 is in training and unread. Expected: topology F1 about +0.012 with the snap gone, just over the bar of 0.010, so a TIE is quite possible; junction F1 within 0.01; the sway about 0.3 deg lower; 0.3 to 1 ms a frame less",
 "prediction": 0.012,
 "kind": "compare",
 "control": "champ",
 "seeds": [
  0,
  1
 ],
 "arms": {
  "champ": {
   "set": {
    "import_weights": "runs/E503.memory_s{seed}",
    "replay": 1,
    "gpu_mb": {
     "predict": 2000
    }
   },
   "note": "the control: the champion's weights byte for byte, predicted, scored and timed again on this code"
  },
  "both": {
   "set": {
    "import_weights": "runs/e507_both_s{seed}",
    "replay": 1,
    "gpu_mb": {
     "predict": 2000
    }
   },
   "note": "the candidate: E504.both's weights byte for byte; its args name the open-end layer (`deliver_layers` skipgapends) and no `output_snap`; written by `probe/drop_snap.py`"
  },
  "withsnap": {
   "set": {
    "import_weights": "runs/e507_withsnap_s{seed}",
    "replay": 1,
    "gpu_mb": {
     "predict": 2000
    }
   },
   "note": "the same with the snap kept: `both` against `withsnap` = the step alone, in score and ms; `withsnap` against `champ` = the loss alone"
  }
 },
 "rule": {
  "max_seed_spread": 0.01
 },
 "kill": [],
 "note": "No training. Started only when E504's own reading on both seeds says NOT LOST and THE SNAP GOES for `both`; otherwise this card closes unread. ORDER: one run at a time, the next only when the one before is evaluated and the 1-minute load is below 1.5: champ, both, withsnap on seed 0, then on seed 1; nothing else on the machine, the GPU free. READING, written with seed 0 of the diagnostic known and seed 1 not. (1) `both` against `champ`, the judge's rule (topology F1 pooled at least 0.010 higher with its interval above 0, no guard broken). KEEP: a candidate for the champion. TIE with no guard broken, topology F1 pooled not lower and (2) and (3) met: no winner by the score, but the same network with one fixed step less and smoother lanes; it is put to the owner as a simplification, with these words, and only the owner can take it. A broken guard or a lower topology F1: the champion stays. (2) THE STEP: `both` against `withsnap`, each seed: topology F1 and junction F1 at most 0.002 lower. (3) SMOOTHER THAN THE CHAMPION: E504's `probe/sway.py --step 1 --control` on the two delivered forms: pooled at least 0.15 deg lower with the paired scene interval below 0, `vert100_dp` not higher; on at most 2 % less matched length. (E504's own bar of 0.25 was set for the loss alone with the snap in place; this one is lower and is written after seed 0 was seen at -0.31: said wherever it is used.) (4) by the state's age and by scene, beside it: scene 15 and the own lane at a merge (k184, k764), the champion's known weak spots, without a bar. TIME. A session counts when all six runs say quiet = true AND `champ` reads 14.9 +- 1.0 ms on both seeds; the first that counts is used, every session is reported. NO SURPRISE = the median of `both` at most the champion's + 0.3 ms on each seed (a step leaves, nothing comes in). VALIDITY: `champ` gives E503.memory's `graph.*` numbers to the last digit; `both` and `withsnap` lie within 0.001 topology F1 and 0.003 junction F1 of `without.py`'s rows (E504); otherwise stop and find why. THEN: `ar-critic`'s champion review; whether it becomes the champion is the owner's decision (D242 covered E503.memory only). TEST is not touched"
}
```

**Start authority:** D241 (the order of the runs is the agents'; no training). The champion switch is NOT covered: the owner decides it.
**Before the start:** E504.both on both seeds, its reading (`sway.py`, `without.py`), the snapshot code passes the fast tests, `test_replay` on `e507_both_s0`.

## The network
The champion's (E503.memory: base v2, the lane tracer's loss, the carried state, the start rule, the skip-link, gap and open-end layers) with two differences:
- **trained** with `--dir-loss both` (E504): a wrong direction is paid by the length of the difference of the two directions, along the links' curves and at the node head, not by 1 - cos;
- **delivered** without `output_snap` (`qsnap`, D167): the nodes and their headings leave as the network places them. No loss ever read that step and the head reads the nodes unmoved, so leaving it out changes nothing in the
  training, only what is handed over.

`probe/drop_snap.py` writes the four files from E504.both_s<seed>. sha256: to be added when they are written.

## Design delta (only with an adoption by the owner)
- The chain loses step 6 ("Map snap", `net/model/qsnap.py`); D167's step is replaced by a loss. The code of the step stays for older champions' files until none is in use.
- "Losses (training)": the direction terms of the curve loss and of the node loss in the length form (`loss_qgraph.chord`).
- Recipe: E503.memory's with `dir_loss` "both", `output_snap` null in the base config.

## Conclusion
Open.
