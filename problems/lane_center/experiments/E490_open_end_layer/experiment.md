# E490 the open-end layer at the delivery: a chain is led through the node it jumped over, other open ends beside a chain are cut

The card is the json block below: `research check lane_center E490` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Written on the owner's word** in the chat "Experiment III Bottom-up detection algorithm" on 2026-12-18: "Write the card", to the question
whether to write the card for the open-end delivery layer, after the junction diagnostic of that day ("Start the diagnostic"). **Not
started, no code yet:** the coding step and the start are each the owner's word; the tasks under "Before the start" come first.

```json card
{
 "id": "E490",
 "title": "the open-end layer at the delivery: a chain is led through the node it jumped over, other open ends beside a chain are cut",
 "question": "on VAL, at the delivery of stored networks (no training): (1) does a fixed soft layer that leads a chain through the node it jumped over and cuts the other short open ends beside a chain raise junction F1 of the champion E477.forkall by at least 0.025 on each seed while topo F1, F1@1.0 and lanes found each fall by at most 0.003? (2) the same on base v2 (E479.a)? (3) with the layer in both, does E481.geo (the close-token step in the training forward) keep its topo F1 gain of 0.014 over the champion without the junction F1 loss that stopped it?",
 "hypothesis": "about half of the false merges the champion delivers are an open end beside a chain: two short links into one node, one of them from a node without a predecessor (48 % of the false merges on VAL, 6 % of the true ones). In 60 to 62 % of these the open node lies on the chain's own link, between its two ends: the per-source softmax put the chain's mass on the farther of two accepted successors, and the node it jumped over links on by itself. As a hard rule on the stored VAL dumps (a diagnostic, no record) leading the chain through such a node and cutting the other short open ends, at nodes the node head does not mark as a merge or split, gave junction F1 +0.044 (champion), +0.048 (base v2), +0.064 (E481.geo), precision +0.09 to +0.11, recall -0.01, topo F1 within 0.0003, lanes found -0.001. The soft layer inside the forward keeps most of that: junction F1 +0.035 on the champion, topo F1 unchanged (the standard verdict of a layered arm against its own network: TIE)",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "arms": {
  "champ": {"set": {"import_weights": "runs/E477.forkall_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "the control: the champion's networks byte for byte, predicted and scored again on this code"},
  "ends": {"set": {"import_weights": "runs/e490_ends_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "primary, named before the runs: the same weights with `open_ends` on both sides in the args"},
  "endsin": {"set": {"import_weights": "runs/e490_endsin_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "attribution: the same with the incoming side only (merges); the simpler layer"},
  "v2": {"set": {"import_weights": "runs/E479.a_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "base v2's networks byte for byte, predicted and scored again: the reference of `v2ends`"},
  "v2ends": {"set": {"import_weights": "runs/e490_v2ends_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "base v2's weights with `open_ends` on both sides"},
  "geo": {"set": {"import_weights": "runs/E481.geo_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E481.geo's networks byte for byte, predicted and scored again: the reference of `geoends`"},
  "geoends": {"set": {"import_weights": "runs/e490_geoends_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E481.geo's weights with `open_ends` on both sides; read against `ends`, not against `champ`"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [],
 "note": "No training: predict and evaluate of stored networks. READING, written before the numbers, from the runs' records, per seed. QUESTION 1, `ends` against `champ`, and QUESTION 2, `v2ends` against `v2`: WORKS = on each seed junction F1 at least 0.025 higher AND topo F1, F1@1.0 and lanes found each at most 0.003 lower AND dup_frac at most 0.002 higher AND vertices per 100 m not higher; FAILS = junction F1 less than 0.015 higher on a seed, or topo F1 at least 0.005 lower on a seed, or a guard of the problem broken; anything between is WEAKER THAN THE RULE. QUESTION 3, `geoends` against `ends`, means of the two seeds: CLEARS = topo F1 at least 0.010 higher AND junction F1, F1@1.0 and lanes found each at most 0.010 lower AND dup_frac at most 0.01 higher AND vertices per 100 m at most 1 higher (the problem's guards applied to this pair) AND on each seed junction F1 at most 0.015 lower; STILL BLOCKED = junction F1 more than 0.010 lower; the judge's own line for `geoends` compares with the unlayered champion and says nothing about the step. ATTRIBUTION: where `ends` is less than 0.005 junction F1 above `endsin` on both seeds, the one-sided layer is the candidate (R3). The standard verdict on topo F1 is expected to be TIE for `ends`, `endsin`, `v2ends` against their own networks; `v2`, `geo` and their layered arms against `champ` repeat E479's and E481's comparison and are read beside. The layer's four geometric and flag settings are set on TRAIN before the start; the pattern and the rule's form were found on VAL frames, so a gain here is a result on frames read before. No adoption from this card without the owner (as D222)"
}
```

Card review: pending (`ar-critic`, cards).

## Why
The junction diagnostic of 2026-12-18 (scratch, no record: `temp/bu_junctions/` of the main checkout; the stored VAL dumps of
`E477.forkall_s0/_s1`, `E479.a_s0/_s1`, `E481.geo_s0/_s1`, 873 frames each; its base numbers equal the runs' records on all eight graph
numbers, and its junction counts equal the scorer's on every frame):

- A frame holds 5.4 true junctions; the champion and base v2 deliver 6.0 to 6.4, of them 2.9 to 3.4 false; 71 to 73 % of the false ones are
  merges. 75 to 77 % of the false ones have no unmatched true junction within 10 m: they are not misplaced junctions.
- 48 % of the false merges are two short links into one node with one of them from a node without a predecessor (true merges: 6 %; 93 to
  94 % of the true merges hold a long link). In 60 to 62 % of those the open node lies between the two ends of the other incoming link,
  on the lane (median length of that link 2.8 m): the chain jumped over a node of its own lane.
- Labels recomputed on the delivered tokens of `E477.forkall_s0` (an approximation): the missing link i -> i' is an accepted target in about
  half of these cases, as one of several of its source, and the head gives it a median probability of 0.10 (the link that jumps: 0.79).
- The link probability does not tell a false junction from a true one (AUC 0.53 to 0.57); the node head's merge / split flag does (0.89 to
  0.93): at the node or one link away it is at least 0.5 at 91 to 94 % of the true merges and at 18 to 23 % of the false ones.

The rule on those dumps, no ground truth in it, nothing varied (VAL, means of the two seeds; change against the network's own delivery):

| network (its junction F1) | variant | junction F1 (seed 0 / 1) | precision / recall | topo F1 | lanes found (worse seed) | vertices per 100 m |
|---|---|---|---|---|---|---|
| champion (0.5195) | led through only | +0.020 | +0.039 / -0.004 | -0.0000 | -0.0001 | -0.29 |
| | incoming side, with the cut (`endsin`) | +0.038 (+0.034 / +0.042) | +0.076 / -0.008 | -0.0000 | -0.0006 (-0.0007) | -0.57 |
| | **both sides (`ends`)** | **+0.044 (+0.050 / +0.039)** | +0.090 / -0.009 | +0.0003 | -0.0009 (-0.0010) | -0.65 |
| | both sides, the flags ignored | +0.040 | +0.098 / -0.024 | +0.0002 | -0.0013 (-0.0014) | -0.83 |
| base v2 (0.5514) | both sides (`v2ends`) | +0.048 (+0.048 / +0.049) | +0.103 / -0.008 | +0.0002 | -0.0005 (-0.0009) | -0.66 |
| E481.geo (0.5090) | both sides (`geoends`) | +0.064 (+0.063 / +0.066) | +0.109 / -0.010 | +0.0000 | -0.0009 (-0.0011) | -0.92 |

Per frame the rule led 0.71 links through a node and cut 0.60 (champion; E481.geo: 1.06 and 0.93). E481.geo delivers about one false
junction a frame more than the champion, of this kind. With the rule in both, its junction F1 is +0.0117 / +0.0075 against the champion's
(without: -0.0019 / -0.0189, the guard break of its record) and its topo F1 gain stays +0.014.

Ceilings from the same diagnostic: with the ground truth removing every false junction, topo F1 moves by at most +0.008 (champion seed 0).
So no clean-up of junctions can be a KEEP on the score; this layer's worth is junction F1, and question 3.

Tried before: the fork gate (E423: junction F1 +0.030 / +0.029, lanes found -0.015 / -0.012, its bar failed; E436 `fork`), which removes a
second successor by the head's type softmax; a hard gate at merges on TRAIN (E423's probes: junction F1 +0.24, topo F1 -0.026). This
diagnostic gives the same picture for a gate by the flags (junction F1 +0.084 to +0.088, lanes found -0.008 to -0.009, at the guard's
limit): a gate must choose which link stays, and chooses wrongly often enough. The layer here removes or moves a link only where the link's
own geometry says what it is (an open end beside a chain), so it has nothing to choose; the flag gate is not part of this card.

## The layer
`open_ends(logp, cand, pnone, chord, pos, flags, cfg)` in `net/model/jtoken.py`, in the forward after `close_gaps` and before `fork_gate`;
no parameter, differentiable, off unless a network's args hold the key `open_ends`. With P the probability of a pair in its class, t the
class threshold, k the soft "kept" of a node and q = sigmoid((P - t) / sigma) x k_i x k_j the soft "delivered" strength of a link, all as
in `close_gaps`:

- a node HAS A PREDECESSOR by in(u) = the largest q(k, u), HAS A SUCCESSOR by out(u) = the largest q(u, n);
- a node is MARKED as a merge by M(j) = the largest of g(j) and of q x g over its delivered neighbours on either side, with
  g = sigmoid((merge flag - flag) / sigma_f) of the node head's flag probability (the head's input `flags`); S(i) likewise, split flag.

Incoming side, at every node j, over its m strongest incoming links:
- the link a -> j is an OPEN END by e(a, j) = q(a, j) x [chord <= 8 m] x (1 - in(a)) x (1 - M(j));
- the link i -> j GOES ON by g(i, j) = q(i, j) x in(i);
- a LIES BETWEEN i and j by b(i, a, j) = [chord(i, j) <= 8 m] x [the gate holds the pair (i, a)] x sigmoid((f - lo) / sigma_frac) x
  sigmoid((hi - f) / sigma_frac) x sigmoid((side - s) / sigma_side); f = how far along i -> j the node a lies, as a share of the link's
  length, s = its distance from the link's line in m;
- LED THROUGH: r(i, a, j) = e(a, j) x g(i, j) x b(i, a, j). For the link i -> j the node a with the largest r takes the share r of
  p(i -> j): it moves inside the row of i from j to a (the chain then runs i -> a -> j);
- CUT: c(a, j) = e(a, j) x (G - B) with G = the largest g(i, j) over the other links into j and B = the largest g(i, j) x b(i, a, j);
  p'(a -> j) = p x (1 - c), the removed mass goes to the none slot of a's row.

Outgoing side (`sides` "both"), on the result, the mirror at every node i over its m strongest outgoing links, with `out` in the place of
`in` and the split mark S(i): an open end is a short link i -> b to a node without a successor that lies beside a link i -> j that goes on.
Led through: the share r of p(i -> j) goes to the none slot of i's row, and the pair b -> j is lifted by r x t x (1 - P(b -> j)) the way
`close_gaps` lifts a pair (the row of b makes room by scaling, at most `GAP_ROOM`). Cut as above.

Every row stays a probability distribution. With sigma -> 0 the layer is the diagnostic's rule wherever the gate holds the new pair.

| setting | value | where it is from |
|---|---|---|
| `t_short`, `t_long`, `keep` | 0.3, 0.2, 0.6 | the read-out's thresholds (R7), as in the two delivered layers |
| `sigma` | 0.01 | `close_gaps` |
| `m` | 8 | `skip_suppress` |
| `flag` | 0.5 | the diagnostic's value; set on TRAIN before the start |
| `lo`, `hi` | 0.15, 0.85 | the diagnostic's values; set on TRAIN before the start |
| `side` | 1.0 m | the diagnostic's value; set on TRAIN before the start |
| `sigma_f`, `sigma_frac`, `sigma_side` | 0.05, 0.02, 0.05 m | smoothing only, fixed here |
| `sides` | "both"; `endsin`: "in" | |

`flag`, `lo`, `hi` and `side` were written down while VAL frames were looked at and never varied. **The choice on TRAIN** (task 2): the
rule on the champion's two networks, TRAIN every-3 sample (291 frames), at `flag` in {0.3, 0.5, 0.7} x (`lo`, `hi`) in {(0.10, 0.90),
(0.15, 0.85), (0.25, 0.75)} x `side` in {0.5, 1.0, 1.5} m. Among the settings where lanes found fall by at most 0.002 and topo F1 by at most
0.001 on each seed, the one with the highest mean junction F1 is taken, but only when it is more than 0.005 above the values above;
otherwise those stay. One setting for all seven arms. The table of the 27 goes into this card before the start.

Where the layer differs from the rule that was measured, known before the code: the rule acted on the read-out's graph, the layer on the
wiring before it; leading through needs a pair the gate holds, the rule did not ask; each node sees its 8 strongest links; the rule tested
"between" on the going link nearest to the open node only, the layer on every going link.

## Arms and imported networks
Seven arms, two seeds, 14 runs of predict and evaluate. `champ`, `v2`, `geo` import the stored networks as they are (as E472, E488).
`<runs root>/lane_center/e490_ends_s{0,1}`, `e490_endsin_s{0,1}`, `e490_v2ends_s{0,1}`, `e490_geoends_s{0,1}`: the source network's
`model.pt` with the one key `open_ends` added to its args, every tensor equal to the source's (asserted by the writing script; `import.json`
with both sha256 in each folder; the hashes go into this card before the start).

## Prediction (VAL, per seed, the layered arm against its own network)
| pair | junction F1 | the rule gave | topo F1 | lanes found |
|---|---|---|---|---|
| `ends` - `champ` | +0.035 | +0.050 / +0.039 | 0.000 +- 0.001 | -0.001 |
| `endsin` - `champ` | +0.030 | +0.034 / +0.042 | 0.000 +- 0.001 | -0.001 |
| `v2ends` - `v2` | +0.038 | +0.048 / +0.049 | 0.000 +- 0.001 | -0.001 |
| `geoends` - `geo` | +0.050 | +0.063 / +0.066 | 0.000 +- 0.001 | -0.001 |
| `geoends` - `ends` | +0.010 | +0.012 / +0.008 | +0.014 | +0.016 |

The prediction is below the rule's numbers because of the four differences above. Junction precision rises by 0.07 or more, recall falls
by about 0.01, vertices per 100 m fall by about 0.5. Refuted: the reading FAILS of the card's note.

## How the verdict is read
The standard rule on topo F1 with the problem's guards, per arm against `champ`; then the READING of the card's note, from the runs'
records. Time a frame: the layered arm at most 1.0 ms above its own network (the bar B5 of `tools/take_over.py`), read only when the
runs were alone on the machine, one at a time; otherwise it is said to be not measured and an adoption waits for it.

## Validity checks (before any verdict is used)
- `champ`, `v2`, `geo` give their source runs' stored graph numbers again (topo F1 0.7841 / 0.7807, 0.8017 / 0.8017, 0.7979 / 0.7955; junction
  F1 0.5149 / 0.5240, 0.5491 / 0.5537, 0.5130 / 0.5051); else stop and find what differs.
- Per frame, the node positions, p_none, node type probabilities and kept nodes of each layered arm equal its own network's bit for bit:
  the layer touches the wiring only.
- Links led through and cut per frame, counted from the dumps of a layered arm and its own network, beside the rule's (champion: 0.71 and
  0.60): a count far off says the layer is not the rule that was measured.

## What this card cannot show
- **Fresh frames.** The pattern was found and the rule's form written on VAL frames. The settings come from TRAIN, the form does not. A
  number on frames not read before is a TEST evaluation, which only a decision of the owner opens (hard rule 1); this card does not ask.
- **A KEEP.** The score cannot move by the band. What to do with a WORKS is the owner's decision, as D222 was.
- **Whether the head can learn it.** The layer is a fixed rule the training never runs (R1). The trained alternative is a card of its own
  after this one: a likelihood that asks for the nearest accepted successor, so that a chain cannot jump over a node, and a none label that
  counts fully at a node without a true node; one training of 3 to 3.5 h a seed. This card says what such a training could gain at most
  at the junctions, and gives it its control.
- **The missed junctions** (recall 0.57 to 0.59: 29 to 33 % of them have every arm delivered and not joined) are not touched.
- **E489.** Its arm `step` holds the close-token step in the forward on base v2; whether the layer lifts it is a card after E489's verdict.

## Design delta
- R1: one more fixed soft layer on the wiring, no parameter, not learned, with a hard choice of each node's 8 strongest links inside the
  forward (as `skip_suppress`). New against the delivered layers: it reads the node head's merge and split flags, so the delivered wiring
  depends differentiably on them. D222 adopted two such layers on the owner's word against the agent's recommendation; whether a third
  satisfies R1 is again the owner's call at an adoption.
- R7: the read-out's three thresholds inside one more layer; four new hand-set values (`flag`, `lo`, `hi`, `side`), chosen on TRAIN.
- R3: the layer's time a frame; one more step in the delivery.
`DESIGN.md` changes only at an adoption.

## Plan
**Code** (`ar-coder`, in this worktree, branch `lane/open-ends`; the model code is shared: `ar-critic` in mode code before the start):
- `net/model/jtoken.py`: `open_ends` and its settings under a name of their own; the sets `soft_output` and `skipgap` stay as they are, so no
  stored network and not D222's delivery changes. `JTokenHead(ends=None)`; `lane_net.build_head` reads `args.get("open_ends")`. No new
  file (the drawing `training/architecture.json` stays).
- `net/model/lane_replay.py`: the replayed forward carries the layer, or refuses a head that has it by name; no silent eager path.
- Check that the head's input `flags` holds probabilities (the dumps' do).
- Tests, each failing without the code and each with its mutant: hand-built wirings for (1) an open node between the ends of a chain link:
  the read-out gives i -> a -> j and no link i -> j; (2) an open end beside the chain, not between: its link is gone, the chain unchanged;
  (3) a merge flag at j or one link away: unchanged; (4) the short link's source has a predecessor: unchanged; (5) a long link in the place
  of either: unchanged; (6) the pair (i, a) outside the gate: cut, not led through; (7) to (10) the mirrors of (1) to (4); (11) every row
  sums to 1, the none slot never empties; (12) a finite, non-zero gradient at the logits of the moved pairs; (13) `sides` "in" leaves the
  mirror cases unchanged; (14) without the key the forward is bit for bit today's.
- `research tests lane_center --all`; `research anchor lane_center E477.forkall_s0` and `_s1`.

**Before the start** (scratch in `<runs root>/lane_center/_scratch/E490/`; each GPU job is told to the chats that use the machine first):
1. TRAIN dumps of the six source networks (`jtoken_eval dump --split train --live --every 3`: 291 frames; about 2 GB of the GPU, minutes).
2. The rule on the champion's two TRAIN dumps at the 27 settings; the choice by the rule above; the table into this card. The rule's TRAIN
   numbers for all six networks at the chosen setting beside it.
3. The coded layer on the same TRAIN frames against the rule: junction F1 within 0.005 and lanes found within 0.002 of the rule's on each
   network, and the links led through and cut per frame beside the rule's. A larger difference is explained in this card before the start
   and never tuned away on VAL.
4. The eight imports written and their hashes in this card.
5. `research check lane_center E490` clean, the card critic's accept recorded above.

**Runs:** 14 x (predict, evaluate), 3 to 6 minutes each (E472, E488), one at a time on a machine that is otherwise idle: about 1 h, the GPU
at 2 GB. No training. TEST is not touched.

## Conclusion
None yet.
