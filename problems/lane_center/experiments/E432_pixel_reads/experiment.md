# E432 the token head reading the pixel maps

The card is the json block below: `research check <problem> E432` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E432",
 "title": "the token head reading the pixel maps",
 "question": "on VAL: does the champion's stage 2, with the head also reading the pyramid's pixel maps (around each token along its heading, and along the curve of every pair), deliver a better graph than the same stage 2 without these reads, and at what time and memory?",
 "hypothesis": "the head wires the tokens from their features and geometry alone; reading the maps along the heading and along each candidate curve gives it evidence between the tokens, which should help most at junctions; the gain is expected small (TRAIN: map evidence alone scored long links with AUC 0.64 against the head's 0.79)",
 "prediction": 0.005,
 "kind": "compare",
 "control": "retrain",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "retrain": {"from": "E429.retrain", "note": "the same stage 2 without the reads"},
  "pix": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "output_snap": "map", "pix": 1}}, "note": "the same stage 2 with the reads; their parts start at zero (3000 steps)"}
 },
 "rule": {},
 "kill": [],
 "note": "step 5 of the chain the owner asked for on 2026-11-28 ('Mach alles'); a gain inside the band is read as descriptive only: TIE means not adopted (R3, the simpler system wins); time and memory are measured on an idle GPU and reported; no adoption without the owner"
}
```

## The reads (`net/model/qpix.py`, only with the head's `pix`)
1. Per token the 48 channels of B''s 1 m pyramid map (`feat1`) and the line map (probability, heading in the token's frame, offset) at -6 ... +6 m
   along its heading (7 points, 371 numbers), through a two-layer MLP added to the token embedding.
2. Per pair the line map at 6 points of the cubic curve from i to j: mean and smallest probability, heading agreement; through a pair MLP added
   to the wiring logits of both classes. Every pair is read; no candidate is chosen beforehand (in training the curve points are recomputed in
   the backward pass, not kept).
Both MLPs end in zeros: at the start of stage 2 the new parts change nothing (the head is the stage-1 head `e373_cb`, as in the control).

## Plan
- Checks: `test_lane_net` (the reads by hand, zero start, a head of width 48, another width refused), `test_jlive_train` (two steps, the new
  parts train), `test_lane_train`.
- Runs: stage 2 of both seeds one after the other (the reads add memory), predict, evaluate. TEST is not touched.
- Time and peak memory: from the predict steps if `cost.quiet` = 1, else measured again on an idle GPU; compared with E428.snap (about 20 ms,
  95 MB).

## Prediction and what would refute it
VAL against `retrain`: topo F1 +0.005, junction F1 +0.01, median time +1 ms or more. Refuted unless topo F1 is higher on both seeds.

## Design delta
R1 / R4: the head reads the pixel maps beside its tokens; the wiring remains the attention.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
