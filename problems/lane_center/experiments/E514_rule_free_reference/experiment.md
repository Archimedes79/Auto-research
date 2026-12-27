# E514 The champion without any fixed step behind the head: the lower reference

The card is the json block below: `research check <problem> E514` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E514",
 "title": "The champion without any fixed step behind the head: the lower reference",
 "question": "on VAL: where does the champion's head stand without its five fixed steps (close tokens, skip links, gaps, open ends, map snap), on all 873 frames?",
 "hypothesis": "E511 read it on every 3rd frame: topology F1 -0.036, junction F1 -0.296 against all five steps. The same here.",
 "prediction": -0.036,
 "kind": "compare",
 "control": "nosnap",
 "seeds": [
  0,
  1
 ],
 "arms": {
  "nosnap": {
   "from": "E510.nosnap",
   "note": "the champion's weights with the four rules, without the map snap"
  },
  "bare": {
   "set": {
    "import_weights": "runs/e512_bare_s{seed}",
    "gpu_mb": {
     "predict": 2000
    }
   },
   "note": "the champion's weights byte for byte, its args name no fixed step (`E512 probe/bare.py`)"
  }
 },
 "rule": {
  "max_seed_spread": 0.01
 },
 "kill": [],
 "note": "No training. A reference and no candidate: a CUT is expected. E512 reads its gap from it."
}
```

**Start authority:** D241; the critic's second look at E512 (2026-12-27): as an arm of E512 it would have been TRAINED (a card's steps hold for every arm), so it stands alone.
The files: `e512_bare_s0` `0afeedcb6b645e6e`, `e512_bare_s1` `ecfca61996c1bec0` (written from E503.memory, every tensor compared).

## Conclusion
Open.
