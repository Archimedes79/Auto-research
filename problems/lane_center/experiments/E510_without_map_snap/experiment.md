# E510 The champion without the map snap: one step less

The card is the json block below: `research check <problem> E510` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E510",
 "title": "The champion without the map snap: one step less",
 "question": "on VAL: does the champion E503.memory tie with itself when the step that moves the delivered nodes onto the pixel map is left out (D245: a tie goes to the simpler system), and is E504.both, delivered without that step, the better form to deliver so?",
 "hypothesis": "known from E504's diagnostics (`probe/without_carried_s*.txt`, every 3rd VAL frame; `probe/without_both_s*.txt`, all 873): the champion's own weights without the step read topology F1 +0.0055 / +0.0031, junction F1 +0.002 on both seeds, F1@0.5 +0.003 / +0.006, and sway 0.20 / 0.22 deg MORE. So `nosnap` ties and is less smooth, which is what the step was for (D167). `both` without the step: topology F1 0.8409 / 0.8338 against 0.8281 / 0.8254 (+0.0106 pooled), junction F1 0.6508 / 0.6382 against 0.6569 / 0.6514 (-0.0097 pooled, the guard is at 0.010), sway 2.827 / 2.966 against 3.103 / 3.049 deg",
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
   "note": "the candidate of the rule: the champion's weights byte for byte, its args name no `output_snap`; one fixed step less and nothing else (`E507 probe/drop_snap.py`)"
  },
  "both": {
   "set": {
    "import_weights": "runs/e507_both_s{seed}",
    "replay": 1,
    "gpu_mb": {
     "predict": 2000
    }
   },
   "note": "the second candidate, a second look at E504.both (see the note): the champion's recipe with the direction terms as a length, delivered with the open-end layer and without the map snap"
  }
 },
 "rule": {
  "max_seed_spread": 0.01
 },
 "kill": [],
 "note": "No training. WHY A SECOND LOOK: E507 asked nearly this and closed unread, because its start condition (E504: junction F1 not lost) failed on its bar, and it said that the pair (loss in, step out) would be a new card on new trainings. What changed since is the owner's rule, not a number: D245 (2026-12-26, 23:47) takes a simpler form on a TIE; until then R3 asked for simpler AND faster. The numbers above were known when this card was written, so it finds little new about the score: it makes the runs of record that a decision needs (the judge's verdict on all frames, the time). `nosnap` was never rejected by a reading. READING. The judge, each arm against `champ`: topology F1 pooled, band 0.010, the guards of `problem.json`. (1) THE STEP GOES when `nosnap` is a TIE or a KEEP with no guard broken: `output_snap` leaves the recipe and the next candidate (D245). CUT or a broken guard: the step stays. (2) WHICH FORM is put to the owner as the champion: `both`, when it too is a TIE or a KEEP with no guard broken AND sways less than `champ` on EACH seed (E504 `probe/sway.py --step 1 --control`, `vert100_dp` not higher by more than 0.2); else `nosnap`, with its sway beside it (expected 0.2 deg worse: the owner wants smooth lanes, so this is said first, not last). When neither passes nothing is put to them. `both` is a differently trained network, so with it the loss changes too; its junction F1 is said with its size, and that its form was chosen on these 873 frames. A TIE is called a tie: no word of better lanes. THE SWITCH ITSELF is the owner's yes (`adopt --by-hand --decision`), after `ar-critic`'s champion review. ORDER: one run at a time, the 1-minute load below 1.5 before each, the GPU free: champ, nosnap, both on seed 0, then on seed 1. TIME: read when the runs say quiet = true and `champ` reads 14.9 +- 1.0 ms on both seeds; NO SURPRISE = an arm's median at most the champion's + 0.3 ms on each seed (a step leaves, nothing comes in). D245 asks for no gain in time. A session that is not quiet is reported and timed again as a new card. VALIDITY: `champ` gives E503.memory's `graph.*` numbers to the last digit; `both` lies within 0.001 topology F1 and 0.003 junction F1 of the numbers above; else stop and find why. Beside it, no bar: F1@0.5, scene 15 and the own lane at a merge (k184, k764). TEST is not touched"
}
```

**Start authority:** D245 (the owner, 2026-12-26: "if its easier but a tie, I woult still ise it..."); D241 (the order of the runs is the agents'). The champion switch is NOT covered: the owner's yes.
**Before the start:** the fast tests and the anchor on the branch, `test_replay` on `e507_both_s0`, `e507_both_s1` written by `E507 probe/drop_snap.py`, this card reviewed by `ar-critic`.

## Design delta (only with an adoption by the owner)
- The chain loses step 6 ("Map snap", `net/model/qsnap.py`), R6 its `output_snap`, R14 its sentence on the snap, R3 gets the new ms and vertices; the module table and the drawing lose the row. The code of the step stays for
  older champions' files until none is in use.
- With `both` also: the direction terms of the curve loss and of the node loss in the length form (`loss_qgraph.chord`), recipe `dir_loss` both.

## Conclusion
Open.
