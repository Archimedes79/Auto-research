# E507 The length-form direction losses as delivered: one clean-up step less

The card is the json block below: `research check <problem> E507` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E507",
 "title": "The network with the length-form direction losses as it would be delivered, without the map snap, against the champion, scored and timed in one session",
 "question": "on VAL: is E504.both (the champion's recipe with the direction terms of the curve loss and of the node head as a length), delivered like the champion but WITHOUT the step that moves the nodes onto the pixel map, better than the champion E503.memory by the problem's rule on both seeds, is it smoother, and what does a frame of it cost?",
 "hypothesis": "read on seed 0 by a diagnostic before this card was written (E504 `probe/without_both_s0.txt`): topology F1 0.8409 against the champion's 0.8281, junction F1 0.6508 against 0.6569, sway 2.83 deg against about 3.12 (3.140 was read without the open-end layer), 11.21 vertices per 100 m against 11.62; with the snap 0.8340 and 2.96. The loss makes neighbouring nodes agree, which is what the snap was for. The snap costs score on the champion's own weights too (+0.0055 / +0.0031 without it, every 3rd frame, but 0.2 deg more sway), so a KEEP is the gain of loss and step together, not of the loss; the arm `nosnap` says how much is the step's. Seed 1 is in training and unread. Expected: topology F1 about +0.012 with the snap gone, just over the bar of 0.010, so a TIE is quite possible; junction F1 within 0.01; the sway about 0.3 deg lower; a little less time a frame (not measured; E428 could not see the step's cost)",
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
  },
  "nosnap": {
   "set": {
    "import_weights": "runs/e507_nosnap_s{seed}",
    "replay": 1,
    "gpu_mb": {
     "predict": 2000
    }
   },
   "note": "the champion's weights with the snap left out, nothing else changed: `nosnap` against `champ` = what the step does to the old loss; `both` against `nosnap` = the loss, both without the step"
  }
 },
 "rule": {
  "max_seed_spread": 0.01
 },
 "kill": [],
 "note": "No training. Started only when E504's own reading on both seeds says NOT LOST and THE SNAP GOES for `both`; otherwise this card closes unread. E504's rule does not send `both` here by itself: SMOOTHER will probably fail, and THE NODE HALF STAYS cannot be read without a seed 1 of `curve`, for which case E504 names `curve`. `both` is taken on seed 0's sway alone (0.125 deg below `curve`, -0.214 .. -0.041), a choice made after seed 0; it is said in the Conclusion and to the owner. ORDER: one run at a time, the next only when the one before is evaluated and the 1-minute load is below 1.5: champ, both, withsnap, nosnap on seed 0, then on seed 1; nothing else on the machine, the GPU free. READING, written with seed 0 of the diagnostic known and seed 1 not. (1) `both` against `champ`, the judge's rule (topology F1 pooled at least 0.010 higher with its interval above 0, no guard broken). KEEP: a candidate for the champion. TIE with no guard broken, topology F1 not lower on either seed, (2) and (3) met and the median ms of `both` below the champion's on each seed (R3: simpler AND faster): no winner by the score, but a newly trained network of the same build with one fixed step less, smoother lanes and less time a frame; it is put to the owner as a simplification with these words, the junction F1 difference and seed 1's own numbers beside them, and only the owner can take it (`adopt --by-hand --decision`). A broken guard or a lower topology F1: the champion stays. (2) THE STEP: `both` against `withsnap`, each seed: topology F1 and junction F1 at most 0.002 lower. (3) SMOOTHER THAN THE CHAMPION: E504's `probe/sway.py --step 1 --control` on the two delivered forms: at least 0.15 deg lower on EACH seed, the pooled paired scene interval below 0, `vert100_dp` not higher on either seed; on at most 2 % less matched length. (E504's own bars were 0.25 pooled and 0.15 a seed, for the loss alone with the snap in place; the pooled one is dropped here, after seed 0 was seen at about -0.29: said wherever it is used.) SEED 0 IS NO TEST: `both` and the form without the snap were chosen on it, and its scores are known to 0.001. Every reading gives seed 1 on its own; with +0.0128 on seed 0 a KEEP needs about +0.0072 on seed 1. (4) by scene, beside it: scene 15 and the own lane at a merge (k184, k764), the champion's known weak spots, without a bar. TIME. The session counts when the four runs of `champ` and `both` say quiet = true AND `champ` reads 14.9 +- 1.0 ms on both seeds; the step's own ms (`withsnap` minus `both`) is read only where both are quiet. Otherwise `champ` and `both` are timed again, both seeds together, as a new card (`start` skips a run that exists); every session is reported, none is dropped. A surprise: no champion review before the reason is found. NO SURPRISE = the median of `both` at most the champion's + 0.3 ms on each seed (a step leaves, nothing comes in). VALIDITY: `champ` gives E503.memory's `graph.*` numbers to the last digit; `both` and `withsnap` lie within 0.001 topology F1 and 0.003 junction F1 of `without.py`'s rows (E504); otherwise stop and find why. THEN: `ar-critic`'s champion review; whether it becomes the champion is the owner's decision (D242 covered E503.memory only). TEST is not touched"
}
```

**Start authority:** D241 (the order of the runs is the agents'; no training). The champion switch is NOT covered: the owner decides it.
**Before the start:** E504.both on both seeds, its reading (`sway.py`, `without.py`), the snapshot code passes the fast tests, `test_replay` on `e507_both_s0`; the champion's own sway:
`sway.py E503.memory_s0 E503.memory_s1 --step 1 --forms "as delivered"` (stored predictions, CPU): read 2026-12-26, `probe/sway_champ.txt`: 3.103 / 3.049 deg, `vert100_dp` 11.62 / 11.42, matched 494 / 485 m a frame. So bar (3) asks for at most 2.95 / 2.90 deg.
Reviewed by `ar-critic` 2026-12-26 (revise; every point taken in, before seed 1 of E504.both was read).

## The network
The champion's (E503.memory: base v2, the lane tracer's loss, the carried state, the start rule, the skip-link, gap and open-end layers) with two differences:
- **trained** with `--dir-loss both` (E504): a wrong direction is paid by the length of the difference of the two directions, along the links' curves and at the node head, not by 1 - cos;
- **delivered** without `output_snap` (`qsnap`, D167): the nodes and their headings leave as the network places them. No loss ever read that step and the head reads the nodes unmoved, so leaving it out changes nothing in the
  training, only what is handed over.

`probe/drop_snap.py` writes the files: `e507_both_s<seed>` and `e507_withsnap_s<seed>` from E504.both_s<seed>, `e507_nosnap_s<seed>` from E503.memory_s<seed>. sha256: e507_both_s0 `243bd8e1cf32ef57`, e507_withsnap_s0
`8bf8ca807ddb9597`, e507_nosnap_s0 `4a3543441f338bae`, e507_nosnap_s1 `5702d59451448937`; the two of E504.both_s1 are added when they are written.

## Design delta (only with an adoption by the owner)
- The chain loses step 6 ("Map snap", `net/model/qsnap.py`); D167's step is replaced by a loss. The code of the step stays for older champions' files until none is in use.
- "Losses (training)": the direction terms of the curve loss and of the node loss in the length form (`loss_qgraph.chord`).
- **R6**: `output_snap` leaves the delivery steps. **R14**: no delivered node reads the pixel centre map any more; its sentence on the snap changes. **R3**: the ms and vertices of this card. Module table: row 6 goes, and the
  chain drawing with it.
- Recipe: `--recipe '{"replay": null, "stage2": {"dir_loss": "both", "output_snap": null}}'` on the base config of E503.memory.

## Conclusion
**2026-12-26: closed unread, nothing started.** The card's condition was that E504's reading on both seeds says NOT LOST and THE SNAP GOES for `both`. THE SNAP GOES holds on both seeds; NOT LOST does not, by junction F1 that
lies on its bar (E504, "`both` on both seeds"). What this card would have found is known in part from E504's diagnostic of the same delivery, 873 VAL frames, seed 0 / 1: topology F1 0.8409 / 0.8338 against the champion's
0.8281 / 0.8254, junction F1 0.6508 / 0.6382 against 0.6569 / 0.6514, sway 2.827 / 2.966 deg against 3.103 / 3.049. So bar (3), 0.15 deg on each seed, would have failed on seed 1 (0.083), and (1) would have stood on its two
limits at once: +0.0106 where 0.010 is asked, a guard at -0.010 where 0.010 is allowed. It is not proposed as a champion. If E506 brings the additional drives into the recipe, the pair (this loss, no snap) is a new card on
new trainings, not a second look at these. `e507_both_s0`, `e507_withsnap_s0`, `e507_nosnap_s0/_s1` stay until E506 is read (its control in between was scored from one of them).
