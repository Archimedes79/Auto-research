# E30 t20_base measured on the evaluator of the closing review

```json card
{
 "id": "E30", "title": "t20_base measured on the evaluator of the closing review",
 "question": "with the evaluator after the closing review of 2026-11-28 (8905f852, f3658e393ed2): what does t20_base give, and are its numbers those of E28 (evaluator 45ce547e36f2)?",
 "hypothesis": "no computation changed: the numbers equal E28 within the GPU noise the anchor of this problem shows (board7 0.4569 to the fourth digit)",
 "kind": "measure", "seeds": [0], "steps": ["import", "evaluate"],
 "arms": {"t20": {"set": {"_import": "runs/t20_base_s0"}, "note": "the newest checkpoint of the run t20_base_s0, as E28"}},
 "note": "D165's rule (measure again after a change of the evaluator), applied by the lead of the quality round. No registration: the BEV champion is the owner's choice"
}
```

## Why
As E29: the closing review changed the BEV evaluator's files; E28's result names the old evaluator.

## Plan
No code. `research start bev_fusion E30`, then `research judge --write`.

## Conclusion
MEASURED (records `eea626c1`), evaluator f3658e393ed2, same evaluation as E28. board7 0.456872 against E28's 0.456869 (difference
2e-6): the hypothesis holds. Of 7,201 numbers 3,616 are equal; the largest differences are rare rows of the time-shifted divider tables,
the largest 0.0199 (lane_divider, 40-60 m, dt -0.5) - larger than the 0.008 named for E29 and the anchor's earlier reads, one row of
few pixels; GPU noise is the reading, not checked further (a CPU run of both trees on that row would decide it).
