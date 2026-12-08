# E471 the champion of D219 scored by today's evaluator

The card is the json block below: `research check <problem> E471` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner's order of 2026-12-04 behind E470 and the rule of `autoresearch/REFERENCE.md` ("run the control again instead of reusing it"): E470's control.
No training, no code. Nothing is adopted by this card.

```json card
{
 "id": "E471",
 "title": "the champion of D219 predicted and scored by today's evaluator",
 "question": "on VAL: what are the champion's numbers (E467 rand's networks) under the evaluator 28e6878b464e? Its stored scoring is 518b1fbe4116, of before D218.",
 "hypothesis": "the same numbers as stored, 0.7597 and 0.7526: the change of the evaluator hash does not change what this network is scored on",
 "prediction": 0.0,
 "kind": "measure",
 "seeds": [0, 1],
 "arms": {
  "champ": {"set": {"import_weights": "runs/E467.rand_s{seed}"}, "note": "the champion's networks, predicted and scored again (delivered read-out D115)"}
 },
 "kill": [],
 "note": "predict and evaluate only (the problem's default steps)."
}
```

## Why
E470 compares a new training with the champion; the judge refuses arms scored by different evaluators.

## Plan
`research check lane_center E471`, `research start lane_center E471` on a free card, about 10 min a run.

## Conclusion
Not run.
