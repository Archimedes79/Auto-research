# E512 One lane point, one owner: the head without the four rules

The card is the json block below: `research check <problem> E512` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E512",
 "title": "One lane point, one owner: the head without the four rules",
 "question": "on VAL: when every ground-truth lane point has exactly ONE target token in training (its owner), how much of what the four rules behind the head do (close tokens, skip links, gaps, open ends) does the network do itself?",
 "hypothesis": "The rules repair doubles: points beside the owner of a lane point. The network makes them on known roads as well (NOT LEARNED), and it knows which of the two is the double (0.996 of the pairs on TRAIN) without being firm about it. The labels say two things about a double: as a point it is `none` (at weight 0.25), as the target of a link it is as right as the owner. With one owner it is wrong as a target too, at full weight. AGAINST IT: links to a double are 0.35 of the wrong links the rules remove on VAL (0.47 on TRAIN); the links that START at one (0.49, 0.43) are touched only through the shared features, and 15 of the 28 surplus points a frame on VAL lie beside no owner at all. So a part of the way is likelier than the whole.",
 "prediction": -0.02,
 "kind": "compare",
 "control": "nosnap",
 "seeds": [
  0
 ],
 "steps": [
  "stage2",
  "predict",
  "evaluate"
 ],
 "arms": {
  "nosnap": {
   "from": "E510.nosnap",
   "note": "the champion's weights with the four rules, without the map snap (E511: the one rule that can go): the upper reference"
  },
  "bare": {
   "set": {
    "import_weights": "runs/e512_bare_s{seed}",
    "gpu_mb": {
     "predict": 2000
    }
   },
   "note": "the champion's weights byte for byte without any fixed step behind the head (`probe/bare.py`): the lower reference, on the same frames"
  },
  "owner": {
   "set": {
    "stage2": {
     "one_owner": 1,
     "deliver_nms": null,
     "deliver_layers": null,
     "output_snap": null
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "the champion's recipe (base config: TRAIN, 20,000 steps, every loss) with `one_owner` 1, delivered as the head gives it: no close tokens, skip, gaps, open ends, snap"
  }
 },
 "rule": {
  "max_seed_spread": 0.01
 },
 "kill": [
  {
   "metric": "nll_s",
   "after_step": 10000,
   "above": 1.0
  },
  {
   "metric": "curve",
   "after_step": 12000,
   "above": 1.0
  },
  {
   "metric": "gate_node_prec_2m",
   "after_step": 8000,
   "below": 0.5
  },
  {
   "metric": "gt_cov",
   "after_step": 8000,
   "below": 0.8
  },
  {
   "metric": "n_valid",
   "after_step": 12000,
   "below": 150
  },
  {
   "metric": "b_dir",
   "after_step": 8000,
   "above": 0.3
  }
 ],
 "note": "Runs after E510 (its `nosnap` is the control) and E513. nll_s may end higher than the champion's 0.037 (one right token in place of several): its kill is at 1.0 in place of 0.5. The prediction is topology F1 against `nosnap`, about half of the way from `bare` (-0.04). READING below, written before the run."
}
```

**Start authority:** D241 (the order of the trainings is the agents'); the owner, 2026-12-27: "what about simplifying the network first?", "why cant a transformer just learn it with model assumptions and constrainints".
**Review** (`ar-critic`, 2026-12-27, before any run): revise (major). The first draft claimed that the network is never told which of two tokens carries the lane; that was wrong, the count below replaces it. In are: both references on the
same frames, topology AND junction F1 with numbers, a reading of the new network WITH the rules, the calm rule, the wider bar for seed 1, the design delta.

## What the rules repair (no training; VAL and TRAIN, 291 frames each, both seeds of the champion; every reading written before its numbers)
| `probe/` | question | read |
|---|---|---|
| E511 `rules.txt` | which of the five rules can go | the map snap alone. Without the other four: topology F1 -0.04, junction F1 -0.30 |
| `without_rules.txt` | does undoing the weight 0.25 of `none` replace them | **NO.** `none` x 2 and x 4 in the odds: topology F1 lower in every row (without rules 0.793 -> 0.785 -> 0.769). The network is not too shy about `none` in general |
| `known_roads_*.txt` | does it make the same mistakes on TRAIN | **NOT LEARNED.** The gap on TRAIN is 0.85 of VAL's in topology F1, 1.12 in junction F1. On TRAIN 0.73 of the kept points that own nothing are doubles beside an owner, on VAL 0.44 |
| `doubles_*.txt` | can the head tell the double from the owner | **told 0.996 on TRAIN**, 0.985 on VAL: the labels' order is sound. It drops 0.88 / 0.84 of the doubles; those it keeps lie 1.2 m further along the lane, at p_none 0.2 |
Links a frame that the rules remove, VAL: 7.5 to a double, 10.5 from a point that owns nothing, 3.3 others; and with them 4 right ones.
The first reading (the weight) said that no training of this kind starts by the weight's or the owner's share alone; the two after it, written before their numbers, say what to train: the force of the labels on the double, `one_owner` 1.

## What changes in the training
`stage2.one_owner` 1 (`lane_tokcache.owned`): the tokens take their ground-truth points as before (in the order of existence, each the nearest free one). A link's target is then the one token that owns the next point, not
every token near it; a point without an owner is stepped over, as a point without a near token is today. No new term, no new weight, nothing at run time.

## Reading (seed 0, all 873 VAL frames, written before the run). The gap = `nosnap` minus `bare`, in topology F1 and in junction F1
- **HOLDS so far:** topology F1 at most 0.015 and junction F1 at most 0.030 below `nosnap`, no other guard broken. Then seed 1; with both the judge decides (TIE or better, no guard broken), and the four rules leave the recipe (D245) as
  one question to the owner with E510's and E513's.
- **PART:** not HOLDS, and at least half of BOTH gaps is closed. Then `E511 probe/rules.py` on this run says which rules it still needs.
- **NO:** less.
- **The next card after PART or NO:** the points are thinned inside the training forward, before the labels and the head (`token_nms` dir14, which won +0.014 on an older network, E481), with one owner and nothing behind the head: one
  fixed step, one transformer.
- **WITH THE RULES** (`rules.py score` on this run, 291 frames, against the champion's row `CKGE`): at most 0.010 lower says that the training is as good and only the rules' work is missing; more says that the labels made the network worse.
- **DOUBLES** (`doubles.py` on this run): the share of the doubles it keeps, 0.12 on TRAIN and 0.16 on VAL today. If it does not fall, the change did not do what it is for, whatever the score says.
- **CALM:** no logged row of `b_dir` above 0.03 after step 15,000. A run that is not calm or was rolled back is read neither as HOLDS nor as NO.
- Thresholds (0.3 / 0.2 / 0.6) stay. A reading with thresholds chosen on TRAIN frames is a diagnostic and never the verdict.

## Design delta (only with the owner's yes)
Modules 3b (close tokens) and 4b (skip links, gaps, open ends) go from the delivery; R6: a link's target is the owner; R7 loses the settings of the layers. The code stays for older champions' files.

## Conclusion
Open.
