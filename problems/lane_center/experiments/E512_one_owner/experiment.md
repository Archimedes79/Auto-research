# E512 One lane point, one owner: the head without the four rules

The card is the json block below: `research check <problem> E512` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E512",
 "title": "One lane point, one owner: the head without the four rules",
 "question": "on VAL: when every ground-truth lane point has exactly ONE target token in training (its owner), how much of what the four rules behind the head do (close tokens, skip links, gaps, open ends) does the network do itself?",
 "hypothesis": "The rules repair doubles: points beside the owner of a lane point. The network makes them on known roads as well (NOT LEARNED), and it knows which of the two is the double (0.996 of the pairs on TRAIN) without being firm about it. The labels say two things about a double: as a point it is `none` (at weight 0.25), as the target of a link it is as right as the owner. With one owner it is wrong as a target too, at full weight. AGAINST IT: links to a double are 0.35 of the wrong links the rules remove on VAL (0.47 on TRAIN); the links that START at one (0.49, 0.43) are touched only through the shared features, and the 15 of the 28 surplus points a frame on VAL that lie beside no owner stay with the rules as without them. So a part of the way is likelier than the whole.",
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
   "from": "E514.bare",
   "note": "the champion's weights byte for byte without any fixed step behind the head: the lower reference, on the same frames"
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
 "note": "Runs after E510 (its `nosnap` is the control), E513 and E514 (`bare`). nll_s may end higher than the champion's 0.037 (one right token in place of several): its kill is at 1.0 in place of 0.5. The prediction is topology F1 against `nosnap`, about half of the way from `bare` (-0.04): at that value the judge will say CUT, which is no surprise and not the reading. READING below, written before the run."
}
```

**Start authority:** D241 (the order of the trainings is the agents'); the owner, 2026-12-27: "what about simplifying the network first?", "why cant a transformer just learn it with model assumptions and constrainints".
**Review** (`ar-critic`, 2026-12-27, before any run): revise (major). The first draft claimed that the network is never told which of two tokens carries the lane; that was wrong, the count below replaces it. In are: both references on the
same frames, topology AND junction F1 with numbers, a reading of the new network WITH the rules, the calm rule, the wider bar for seed 1, the design delta. Second look (the same day): revise; `bare` is a card of its own (E514), the
readings have numbers and ends, the claim on the labels' order is cut down to what the number says.

## What the rules repair (no training; both seeds of the champion; 291 frames of VAL and of TRAIN, `doubles` 97 and 101; every reading committed before its numbers, after a try on 2 to 4 frames)
| `probe/` | question | read |
|---|---|---|
| E511 `rules.txt` | which of the five rules can go | the map snap alone. Without the other four: topology F1 -0.04, junction F1 -0.30 |
| `without_rules.txt` | does undoing the weight 0.25 of `none` replace them | **NO.** `none` x 2 and x 4 in the odds: topology F1 lower in every row (without rules 0.793 -> 0.784 -> 0.769), junction F1 higher (0.360 -> 0.391 -> 0.415, with the rules 0.657). No replacement |
| `known_roads_*.txt` | does it make the same mistakes on TRAIN | **NOT LEARNED.** The gap on TRAIN is 0.85 of VAL's in topology F1, 1.12 in junction F1. On TRAIN 0.73 of the kept points that own nothing are doubles beside an owner, on VAL 0.44 |
| `doubles_*.txt` | can the head tell the double from the owner | **told 0.996 on TRAIN**, 0.985 on VAL: which one is the double can be PREDICTED. It is no proof that the choice is right: the order goes by the node head's existence, which the head reads. It drops 0.88 / 0.84 of the doubles; those it keeps lie 1.2 m further along the lane, at p_none 0.2, told clearly (by 0.1) in 0.73 / 0.63 |
Links a frame that the rules remove, VAL: 7.5 to a double, 10.5 from a point that owns nothing, 3.3 others; and with them 4 right ones.
**The first reading said NO, and by its words "no training of E512's kind starts". This card overrides that sentence:** the probe varied the weight of `none` and nothing else, so it could judge the weight and not the owner; the sentence
claimed more than it could show. The two readings after it are exploratory: they name the likeliest cause (the force of the labels on the double), the training tests it.

| what closes the gap `CKGE` minus none already, without a training (VAL, 291 frames) | topology F1 | junction F1 |
|---|---|---|
| close tokens alone | 0.61 | 0.51 |
| close tokens and skip links | 0.80 | 0.84 |
Would it help to thin the points INSIDE the training forward, before the labels and the head (`token_nms`, E481: +0.014 on an older network; on the nearer one, E489, +0.003 and junction F1 -0.017)? `thinned_first_step.txt` against
`thinned_first_tracer.txt` (E489, stored, both seeds): **AS NEEDED.** What the other three rules still give behind close tokens is 0.016 topology F1 and 0.184 junction F1 on the network trained behind the thinning, 0.022 and 0.150 on its
control. It teaches no wiring; no training is made for it.
## What changes in the training
`stage2.one_owner` 1 (`lane_tokcache.owned`): the tokens take their ground-truth points as before (in the order of existence, each the nearest free one). A link's target is then the one token that owns the next point, not
every token near it; a point without an owner is stepped over, as a point without a near token is today. No new term, no new weight, nothing at run time.

## Reading (seed 0, all 873 VAL frames, written before the run). The gap = `nosnap` minus `bare`, in topology F1 and in junction F1
- **HOLDS so far:** topology F1 at most 0.015 and junction F1 at most 0.030 below `nosnap`, no other guard broken. Then seed 1; with both the judge decides (TIE or better, no guard broken), and the four rules leave the recipe (D245) as
  one question to the owner with E510's and E513's.
- **PART:** not HOLDS, and at least half of BOTH gaps is closed (read against `bare`, not by the judge). That is no more than the one rule of close tokens gives for nothing, so PART takes nothing over: `E511 probe/rules.py`
  on this run says which rules it still needs, and it is worth a next step only if it needs fewer than four.
- **NO:** less. `one_owner` goes back to 0 and the labels stay as they are.
- **After PART or NO** no other change of this head's labels is trained without a new finding: the weight of `none` and the thinned forward are read (above). The way that is left to a graph without these four rules is another head: the
  lines that the tracer draws one step after the other (E499: more lanes found; about twice the time, a dozen thresholds of its own), which is the owner's open question.
- **WITH THE RULES** (`rules.py score` on this run, 291 frames, against seed 0's row `CKGE` of the champion, 0.8366 and junction F1 beside it): topology F1 at most 0.010 and junction F1 at most 0.030 lower says that the network is as good
  and only the rules' work is missing; more says that the labels made it worse.
- **DOUBLES** (`doubles.py` on this run): the share of the doubles it keeps, on seed 0 today 0.122 on TRAIN and 0.168 on VAL. The change does what it is for when both are at most half of that. HOLDS without it: seed 1 runs all the same, but the card then
  says that the reason is not the one it was built on, and no successor is built on that reason.
- **CALM:** no logged row of `b_dir` above 0.03 after step 15,000. A run that is not calm or was rolled back is repeated ONCE with the same settings; the repeat is read whatever it does.
- Thresholds (0.3 / 0.2 / 0.6) stay. A reading with thresholds chosen on TRAIN frames is a diagnostic and never the verdict.

## Design delta (only with the owner's yes)
Modules 3b (close tokens) and 4b (skip links, gaps, open ends) go from the delivery; R6: a link's target is the owner; R7 loses the settings of the layers. The code stays for older champions' files.

## Conclusion
Open.
