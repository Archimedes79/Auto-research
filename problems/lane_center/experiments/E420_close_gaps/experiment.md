# E420 a gap-closing layer on top of the soft skip-link layer, on the champion's weights

The card is the json block below: `research check <problem> E420` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E420",
 "title": "a gap-closing layer on top of the soft skip-link layer, on the champion's weights",
 "question": "on the champion's weights, without training: do the soft skip-link layer (E399) and a soft layer that delivers a weak link where it is the only way to continue an open end give a topo F1 gain on VAL against the champion without breaking a guard, in particular without the skip layer's loss of lanes found?",
 "hypothesis": "the skip layer gains topo F1 and loses lanes found; many true links are missing between delivered nodes and part of them are weak candidates whose source and target have no other delivered link; delivering the strongest of those wins the lanes found back and adds topo F1 at an unchanged junction F1",
 "prediction": 0.034,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "arms": {
  "champ": {"from": "E396.champ", "note": "the champion's stored runs"},
  "skip": {"from": "E399.skip", "note": "E399's runs with the skip layer alone"},
  "skipgap": {"set": {"import_weights": "runs/e420_skipgap_s{seed}"}, "note": "the champion's weights, the skip layer and the gap-closing layer (lo 0.03, lo_long 0.02, sigma 0.01, sigma_lo 0.01, gamma 16, the read-out's thresholds)"}
 },
 "rule": {},
 "kill": [],
 "note": "asked for by the owner in chat on 2026-11-28 (detail improvements of the existing system, check every stage, look at all errors, fix iteratively); the decode stays the champion's (0.3 / 0.2 / 0.6); the candidate is skipgap; no adoption without the owner"
}
```

## Why (champion with the soft skip layer, TRAIN sample, 291 frames, seeds 0 / 1; scratch scripts, no record)
- Error budget, one thing replaced by the truth at a time: removing the delivered nodes farther than 1.5 m from every lane +0.0005 /
  +0.0004 topo F1; moving delivered nodes within 2 m onto the lane +0.021 / +0.020; perfect wiring of the delivered nodes +0.116 / +0.109
  (junction F1 0.39 -> 0.94). Wiring is the limit.
- Wiring errors: 85 % of the delivered links follow the truth, 9 % touch a node off every lane, 4 % join two nodes of one place, 1.3 % go to
  another lane, 1.1 % jump ahead. 6.5 / 6.4 % of the true links between delivered nodes are missing; adding those alone: +0.074 / +0.068.
- Of the missing links 2 % are excluded by the geometry gate; after the skip layer 53 / 51 % are candidates with probability 0.05 or more.

Against the mechanism, from the same sample:
- only 16 / 13 % of the missing links have both ends open (source without a delivered successor and target without a delivered predecessor);
- the links a hard rule of that kind adds (lower threshold 0.05): 35 / 32 % follow the truth, 49 / 50 % touch a node off every lane, 12 /
  13 % join one place;
- one-sided rules lowered junction F1 by 0.038 to 0.049, "either end open" by 0.058 to 0.079; "both ends open" left it unchanged;
- the layer below gains +0.020 / +0.015 topo F1 on top of the skip layer, about a quarter of the headroom above;
- lanes found counts recall only, and topo F1 also credits links off every lane (dropping the wrong, backward and off-lane links costs
  0.031 topo F1 and 0.074 lanes found, seed 0). A KEEP therefore does not show that gaps are closed correctly; the lifted links of the VAL
  runs are classified after the run and reported in the conclusion.

## Chosen on TRAIN (the same sample; the network code, seeds 0 / 1)
| variant | topo F1 | junction F1 | lanes found |
|---|---|---|---|
| champion | 0.7192 / 0.7225 | 0.3399 / 0.3396 | 0.8095 / 0.8019 |
| skip layer | 0.7364 / 0.7414 | 0.3908 / 0.3821 | 0.7956 / 0.7903 |
| skip and gap, lo 0.02 | 0.7571 / 0.7570 | 0.3935 / 0.3814 | 0.8125 / 0.8055 |
| skip and gap, lo 0.03 | 0.7565 / 0.7567 | 0.3936 / 0.3815 | 0.8122 / 0.8050 |
| skip and gap, lo 0.05 | 0.7556 / 0.7558 | 0.3936 / 0.3813 | 0.8113 / 0.8033 |
| skip and gap, lo 0.03, sigma 0.03 | 0.7542 / 0.7543 | 0.3919 / 0.3811 | 0.8111 / 0.8030 |
| skip and gap, lo 0.03, and thinning (E399) | 0.7582 / 0.7569 | 0.3991 / 0.3932 | 0.8065 / 0.8036 |

Chosen on this sample: both ends open (against the one-sided forms, as hard rules), the lower threshold among 0.02 / 0.03 / 0.05 (they
differ by at most 0.0015; 0.03 is within 0.0006 of the best), sigma 0.01 against 0.03, exponent 16 (against 4, on an earlier form). Token
thinning is left out of the candidate: it drops tokens at a hard threshold inside the forward path (a rule step under R1) and, as built, only
masks them, so it saves no compute.

## The layer
`net/model/jtoken.close_gaps`, no parameter, applied after the skip layer. A pair is open when no OTHER delivered link leaves its source or
reaches its target (soft: sigmoids of probability minus class threshold times both ends kept), eligible above the lower threshold, and counted
only as far as it is the strongest such pair of both its ends (power 16 of its share of the maximum). With w the product of the three, its
probability p becomes p + w t (1 - p) with t the class threshold: at w = 1 above t and still ordered by p; the mass comes from the source's
none slot. The output never falls when the pair's own probability rises (tested for both classes below, at and above the thresholds). Open and
best are maxima (differentiable almost everywhere). At an open, best pair a link is delivered from about p = 0.050 (short) and 0.037 (long).
A delivered link with no other delivered link at its ends is raised too and stays delivered.

## Imported networks
`<runs root>/lane_center/e420_skipgap_s{0,1}`: the champion's `e372_s4_s{0,1}/model.pt` with `skip_suppress` and `close_gaps` added to its
args, weights and B' tensors equal (checked); `import.json` in each folder records both sha256.

## Prediction
VAL topo F1 gain of `skipgap` over the champion +0.034 (TRAIN +0.037 / +0.034; E399's skip layer carried its TRAIN gain to VAL almost one to
one). VAL lanes found about 0.001 below the champion (TRAIN +0.003 / +0.003; E399 lost 0.004 more on VAL than on TRAIN). A pass or a fail of
the lanes-found guard within 0.003 of its 0.010 is an edge result.

## How the verdict is read
The standard rule per arm against the champion; `skip` repeats E399's arm for context. What the gap layer adds to the skip layer is the
companion card E421 (control E399.skip, variant E420.skipgap), committed before the results are read; without it no claim about the third
layer. KEEP: a candidate; the owner decides an adoption.

## Critic (cards mode, 2026-11-28, on the first form of this card): revise
Taken in: (1) the first form's output fell with the pair's own probability below the class threshold: rebuilt (above), with a test; (2) the
thinning arm held a hard step: dropped from the candidate; (3) the marginal question got its own card (E421); (4) prediction with lanes found
and an edge zone; (5) the evidence against the mechanism and the off-lane credit (above); (6) wrong statements corrected; (7) design delta
extended, the earlier hysteresis attempt of v1 (E190, in the old assembly: small lanes-found gain, junction metric down) named.

## Design delta
R1: two fixed soft layers on the wiring, not learned; whether that satisfies R1 or the steps must be learned is the owner's call at an
adoption. R7: the read-out's thresholds are now also inside the forward path; a raised link's probability is p + w t (1 - p). R3: the layers'
time per frame is not measured; to be timed before an adoption. DESIGN.md changes only at an adoption.

## Plan
- Code on branch `lane/skip-links`: `jtoken.close_gaps`, `JTokenHead(gap=)`, `build_head` reads `close_gaps`; test `test_close_gaps`.
- Checks before the start: `test_jtoken` full, layering, drawing, anchor of `E396.champ_s0`.
- Runs: predict and evaluate of `skipgap` only (2 runs). TEST is not touched.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
