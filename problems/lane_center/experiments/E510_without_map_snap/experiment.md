# E510 The champion without the map snap: one step less

The card is the json block below: `research check <problem> E510` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E510",
 "title": "The champion without the map snap: one step less",
 "question": "on VAL: does the champion E503.memory tie with itself when the step that moves the delivered nodes onto the pixel map is left out (D245: a tie goes to the simpler system), and how much smoothness goes with the step?",
 "hypothesis": "read by a diagnostic on every 3rd VAL frame (291), on E499.carried, the champion's weights without its start rule (E504 `probe/without_carried_s0.txt`, `_s1.txt`): without the step topology F1 +0.0055 / +0.0031, junction F1 +0.002 on both seeds, F1@0.5 +0.003 / +0.006, and sway 0.20 / 0.22 deg MORE (3.325 / 3.315 against 3.130 / 3.092). So a TIE by the score, a little above zero, with less smooth lanes. HISTORY: E428 adopted the step on an older network with a KEEP (topology F1 +0.0104, +0.0059 .. +0.0142; F1@0.5 +0.038; heading error 11.6 -> 9.1 deg; D167). On today's network its sign in topology F1 has turned: the nodes have come nearer to the lane than the pixel map holds it, what the step still gives is smoothness",
 "prediction": 0.004,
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
  "nosnap": {
   "set": {
    "import_weights": "runs/e507_nosnap_s{seed}",
    "replay": 1,
    "gpu_mb": {
     "predict": 2000
    }
   },
   "note": "the champion's weights byte for byte, its args name no `output_snap`; one fixed step less and nothing else (`E507 probe/drop_snap.py`)"
  }
 },
 "rule": {
  "max_seed_spread": 0.01
 },
 "kill": [],
 "note": "No training. WHY NOW: E507 held this arm and closed unread for a reason that did not concern it (the junction F1 of another network). D245 (the owner, 2026-12-26) takes a simpler form on a TIE. KNOWN AGAINST IT: the champion without the step misses E504's bar THE SNAP GOES, which asked for a sway and a `vert100_dp` at most those of the network with it; both are higher (sway +0.20 / +0.22 deg, vertices +0.12 / +0.24 per 100 m). NOT IN THIS CARD: E504.both without the step (smoother, 2.827 / 2.966 deg). It changes the loss, which D245 does not cover; E504 closed it on junction F1; as a pair it needs new trainings (E507). It was in the first draft and is out after the review: these runs could not have decided it (its junction F1 lies 0.0003 inside the guard, on the frames it was chosen on). READING. The judge, `nosnap` against `champ`: topology F1 pooled, band 0.010, the guards of `problem.json`. TIE or KEEP with no guard broken: by the score the simpler form may go; CUT, INCONCLUSIVE, INVALID or a broken guard: the step stays, nothing is put to the owner. No guard sees the smoothness, so it is read beside it (E504 `probe/sway.py --step 1 --control`, 873 frames, paired over the scenes), and D243 asks for smooth lines: so a pass changes nothing by itself. It is put to the owner as ONE question for the recipe and the champion together, the lost smoothness named first: expected 0.2 deg of the 3.1, more than half of what the memory had brought (0.35). Up to 0.30 deg on each seed it is put as a tie with a price in smoothness; above that on either seed as a trade-off, not as a tie; not higher at all: as a plain tie. Until the answer the step stays in the recipe. A yes: `ar-critic`'s champion review, then `adopt --by-hand --decision`. ORDER: one run at a time, the 1-minute load below 1.5 before each, the GPU free: champ, nosnap on seed 0, then on seed 1. TIME: read when all four runs say quiet = true and `champ` reads 14.9 +- 1.0 ms on both seeds. D245 asks for no gain in time, and none below 0.3 ms is claimed (E428 could not see the step in the clock). A median of `nosnap` more than 0.3 ms above `champ` is a surprise (a step leaves, nothing comes in): nothing is put to the owner before the reason is found. A session that is not quiet is reported, the score is read all the same, and the time is taken again as a new card. VALIDITY, before any number is read: (a) `champ` gives E503.memory's `graph.*` numbers to the last digit; (b) the links (`cand`), `pnone` and `keep` of `nosnap` equal `champ`'s bit for bit on all 873 frames of both seeds, only positions and directions move (`probe/same_links.py`, E428's check). Else stop and find why. Beside it, no bar: F1@0.5, heading error, `vert100_dp`, scene 15 and the own lane at a merge (k184, k764). TEST is not touched"
}
```

**Start authority:** D241 (the order of the runs is the agents'; no training). The recipe and the champion are the owner's yes: the smoothness is a price that D245 does not settle.
**Before the start:** the fast tests and the anchor on the branch, D245 and the new R3 on the branch, `test_replay` on `e507_nosnap_s0` and `_s1`.
**Review** (`ar-critic`, 2026-12-26, before any run): revise; every point is in. The draft had E504.both without the step as a second candidate with lowered bars: it is out.
The files: `e507_nosnap_s0` `4a3543441f338bae`, `e507_nosnap_s1` `5702d59451448937` (written by E507 from E503.memory). `e507_both_s1` `4eb5744c6eae7af9` was written for the draft and is not used.

## Design delta (only with the owner's yes, champion and recipe together)
- The chain loses step 6 ("Map snap", `net/model/qsnap.py`), R6 its `output_snap`, R14 its sentence on the snap, R3 gets the new ms and vertices; the module table and the drawing lose the row. The code of the step stays for
  older champions' files until none is in use.

## Conclusion
Open.
