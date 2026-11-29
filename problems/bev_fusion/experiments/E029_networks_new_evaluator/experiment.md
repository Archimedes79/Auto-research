# E29 t21_ctl measured on the evaluator of the closing review

```json card
{
 "id": "E29", "title": "t21_ctl measured on the evaluator of the closing review",
 "question": "with the evaluator after the closing review of 2026-11-28 (8905f852, f3658e393ed2): what does t21_ctl give, and are its numbers those of E27 (evaluator 45ce547e36f2)?",
 "hypothesis": "the review moved and tidied code and changed no computation (the CPU probe of 9,674 values and the training clip are bit-equal to the commit before): per seed the numbers equal E27 within the GPU noise the anchor of this problem shows (counts differing by a few, rare rows by up to about 0.008; board7 0.4631 / 0.4635 to the fourth digit)",
 "kind": "measure", "seeds": [0, 1], "steps": ["import", "evaluate"],
 "arms": {"t21": {"set": {"_import": "runs/t21_ctl_s{seed}"}, "note": "the newest checkpoint of the run t21_ctl_s<seed> (ckpt_00001500.pt), as E27"}},
 "note": "D165's rule (measure again after a change of the evaluator instead of keeping old results compatible), applied by the lead of the quality round. No registration: the BEV champion is the owner's choice"
}
```

## Why
The closing review changed files of the BEV evaluator and of the prediction identity (`8905f852`: the evaluator's file list from an
import walk, `bev_adapter.reference` public, `chain.forward` timed). The judge refuses a control scored by another evaluator; until the
networks are measured on this code, a BEV experiment has no measured network to compare with.

## Plan
No code. `research start bev_fusion E29` (seed 0 and 1 one after the other when the GPU is shared), then `research judge --write`.

## Conclusion
MEASURED (records `fc179fab`), evaluator f3658e393ed2, the warm evaluation on ground truth v13, 1000 VAL frames over 82 scenes.
board7 0.463075 / 0.463509 against E27's 0.463076 / 0.463498 (differences 1e-6 and 1.1e-5). Of 7,201 numbers per seed 3,556 / 3,527 are
equal; the largest differences are rare rows of the time-shifted divider tables (0.0072 and 0.0055, below the 0.008 named): the GPU noise
of this problem, no change of a computation. The hypothesis holds.
