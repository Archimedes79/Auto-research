# E490 the open-end layer at the delivery: short open ends beside a chain are cut

The card is the json block below: `research check lane_center E490` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Written on the owner's word** in the chat "Experiment III Bottom-up detection algorithm" on 2026-12-18: "Write the card", to the question
whether to write the card for the open-end delivery layer, after the junction diagnostic of that day ("Start the diagnostic"). Tasks 1 to 3
done on 2026-12-19 (the owner's word "rebase first, then run train bar"): both forms of the accepted card passed the TRAIN bar, and leading
through added nothing over the cut. **Cut down to the form `cut`** on the owner's word "Only the cut" (2026-12-19), the answer to "Which
form shall the coding step build?": that word is also the go for the coding step (task 4). Tasks 5 to 7 done on 2026-12-19 (the owner's
word "Run tasks 5 to 7"): `flag` stays 0.5, the coded layer equals its rule on all six TRAIN networks, the six imports are written. **Not
started:** the start is the owner's word.

```json card
{
 "id": "E490",
 "title": "the open-end layer at the delivery: short open ends beside a chain are cut",
 "question": "on VAL, at the delivery of stored networks (no training): (1) does a fixed soft layer that cuts the short open ends beside a chain (a short link from a node without a predecessor into a node that another link reaches from a node that has one, and the mirror on the outgoing side, at nodes the node head does not mark as a merge or split) raise junction F1 of the champion E477.forkall by at least 0.025 on each seed while topo F1, F1@1.0 and lanes found each fall by at most 0.003? (2) the same on base v2 (E479.a)? (3) with the layer in both, does E481.geo (the close-token step in the training forward) keep its topo F1 gain of 0.014 over the champion without the junction F1 loss that stopped it?",
 "hypothesis": "about half of the false merges are an open end beside a chain: two short links into one node, one of them from a node without a predecessor (base v2 seed 0 on VAL: 48 % of the false merges, 6 % of the true ones); in 52 to 56 % of these the open node lies on the chain's own short link, between its two ends, and in 46 % of the champion's cases it has no true node by the label rule. As a hard rule on the stored dumps (a diagnostic, no record), at nodes the node head does not mark as a merge or split, cutting the short open ends beside a chain gave junction F1 +0.045 / +0.049 / +0.065 on VAL (champion, base v2, E481.geo; precision +0.09 to +0.11, recall -0.01, lanes found -0.0006 to -0.0011, topo F1 within 0.0003) and +0.057 / +0.046 on the champion's TRAIN frames, which the rule's form was not written on; leading the chain through the node it jumped over instead added nothing (junction F1 -0.0011 to 0.0000, lanes found 0.0000 to +0.0003). A soft layer inside the forward keeps most of that: junction F1 +0.036 on the champion, topo F1 unchanged (the standard verdict of a layered arm: TIE)",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "arms": {
  "champ": {"set": {"import_weights": "runs/E477.forkall_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "the control: the champion's networks byte for byte, predicted and scored again on this code"},
  "cut": {"set": {"import_weights": "runs/e490_cut_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "the champion's weights with `open_ends` in the args: short open ends beside a chain are cut"},
  "v2": {"set": {"import_weights": "runs/E479.a_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "base v2's networks byte for byte, predicted and scored again: the reference of `v2cut`"},
  "v2cut": {"set": {"import_weights": "runs/e490_v2cut_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "base v2's weights with the layer"},
  "geo": {"set": {"import_weights": "runs/E481.geo_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E481.geo's networks byte for byte, predicted and scored again: the reference of `geocut`"},
  "geocut": {"set": {"import_weights": "runs/e490_geocut_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E481.geo's weights with the layer; read against `cut`, not against `champ`"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [],
 "note": "No training: predict and evaluate of stored networks. READING, written before the numbers, from the runs' records. The layer is read against its own network (`cut` against `champ`, `v2cut` against `v2`): WORKS = on each seed junction F1 at least 0.025 higher AND topo F1, F1@1.0 and lanes found each at most 0.003 lower AND dup_frac at most 0.002 higher AND vertices per 100 m not higher; FAILS = junction F1 less than 0.015 higher on a seed, or topo F1 at least 0.005 lower on a seed, or one of the problem's guards broken against its own network; anything else is WEAKER THAN THE RULE. QUESTION 1 is the reading of `cut`, QUESTION 2 that of `v2cut`. QUESTION 3, read only when `cut` WORKS: `geocut` against `cut`, means of the two seeds: CLEARS = topo F1 at least 0.010 higher AND junction F1, F1@1.0 and lanes found each at most 0.010 lower AND dup_frac at most 0.01 higher AND vertices per 100 m at most 1 higher (the problem's guards applied to this pair) AND on each seed junction F1 at most 0.015 lower; STILL BLOCKED = junction F1 more than 0.010 lower in the mean; anything else is OPEN and claims nothing. The judge's own lines compare every arm with the unlayered champion: TIE is expected for `cut`; the lines of `v2`, `geo` and their layered arms repeat E479's and E481's comparison and say nothing about the layer. The layer's one setting is chosen on TRAIN before the start. The pattern and the rule's form were found on VAL frames: a gain here is a result on frames read before. No adoption from this card without the owner (as D222)"
}
```

Card review (`ar-critic`, cards): first look (2026-12-18) **revise**: the simpler cut-only rule was left out; the flags are logits; the rule
read snapped positions and the layer does not; three cases where the formulas of the led-through form were not the rule; bars that
contradicted each other; five numbers. All taken in. Second look **accept** of the card with both forms (commit b6586b4c), with
clarifications taken in. Cut down to the form `cut` on the owner's word (above): the arms `ends`, `v2ends`, `geoends`, the led-through
form's specification, its settings and its tests are gone; they are in the accepted version. Third look of the cut-down card (2026-12-19)
**accept**: confirmed against the rule's code and outputs that the specified layer is the measured rule but for the soft edges (no top-m, both
sides from the same input, the flag hood, the predecessor test, the short-only filter); three findings for the plan taken in (a test of both
sides at once with the two sequential orders as mutants; minimum counts of every case in the random tests; how tasks 5 and 6 get their
layered networks), five clarifications taken in (the 0.009 a carry-over, "links at a soft edge" defined, the rule script's `--flag`, one
number, the `geocut` - `geo` row not read).

## Why
The junction diagnostic of 2026-12-18 (scratch, no record; its scripts and small outputs are kept in `diagnostic/` beside this card:
`node agg.js` and `node tax.js` there print the tables; the runners `*.sh` hold the scratch path they ran from). It
read the stored VAL dumps of `E477.forkall_s0/_s1`, `E479.a_s0/_s1`, `E481.geo_s0/_s1`, 873 frames each; its base numbers equal the runs'
records on all eight graph numbers, and its junction counts equal the scorer's on every frame.

- A frame holds 5.4 true junctions; the champion and base v2 deliver 6.0 to 6.4, of them 2.9 to 3.4 false; 71 to 73 % of the false ones are
  merges. 75 to 77 % of the false ones have no unmatched true junction within 10 m: they are not misplaced junctions.
- Base v2 seed 0 (`out/longlinks_E479.a_s0.txt`, the one stored output of this count): 48 % of the false merges are two short links into
  one node with one of them from a node without a predecessor (true merges: 6 %; 92 % of the true merges hold a long link).
- Where that open node lies (`out/openend_*.txt`, seed 0): champion 1038 such open ends, base v2 889. Between the two ends of the other
  incoming link, within 1 m of it, that link short: 56 % / 52 % (median length of the link 2.8 m); the same with that link long: 6 % / 8 %;
  beside its start: 15 % / 14 %.
- Labels recomputed on the delivered tokens of `E477.forkall_s0` (an approximation; `out/between_*.txt`, 582 nodes a chain jumped over):
  46 % have no true node by the label rule; the missing link i -> i' is an accepted target in 50 %, and in 31 % both it and the jumping
  link are. The head gives the missing link a median probability of 0.10, the jumping link 0.79.
- The link probability does not tell a false junction from a true one (AUC 0.53 to 0.57); the node head's merge / split flag does (0.89 to
  0.93): at the node or one link away its probability is at least 0.5 at 91 to 94 % of the true merges and at 18 to 23 % of the false ones.

Rules on those dumps, no ground truth in them, nothing varied, at nodes without a merge (split) flag of at least 0.5 at the node or one
link away. VAL, change against the network's own delivery, mean of the two seeds (seed 0 / seed 1):

| network (its junction F1) | rule | links a frame | junction F1 | precision / recall | topo F1 | lanes found | vertices per 100 m |
|---|---|---|---|---|---|---|---|
| champion (0.5195) | every open end cut, incoming side | 1.28 cut | +0.041 (+0.045 / +0.037) | +0.085 / -0.010 | -0.0002 | -0.0022 (-0.0019 / -0.0024) | -0.67 |
| | every open end cut, both sides | 1.53 cut | +0.051 (+0.055 / +0.046) | +0.107 / -0.012 | +0.0003 | -0.0039 (-0.0035 / -0.0043) | -0.80 |
| | **short open ends cut, both sides (`cut`; task 1)** | 1.32 cut | **+0.045 (+0.050 / +0.039)** | +0.091 / -0.009 | +0.0003 | -0.0011 (-0.0011 / -0.0010) | -0.72 |
| | led through only, incoming side | 0.66 led | +0.020 | +0.039 / -0.004 | -0.0000 | -0.0001 | -0.29 |
| | led through, other short open ends cut, incoming side | 0.66 led, 0.49 cut | +0.038 (+0.042 / +0.034) | +0.076 / -0.008 | -0.0000 | -0.0006 | -0.57 |
| | the same, both sides (the dropped form `ends`) | 0.71 led, 0.60 cut | +0.044 (+0.050 / +0.039) | +0.090 / -0.009 | +0.0003 | -0.0009 (worse seed -0.0010) | -0.65 |
| | the same, both sides, the flags ignored | | +0.040 | +0.098 / -0.024 | +0.0002 | -0.0013 | -0.83 |
| base v2 (0.5514) | every open end cut, both sides | 1.41 cut | +0.051 (+0.050 / +0.052) | +0.113 / -0.013 | +0.0004 | -0.0020 (-0.0026 / -0.0013) | -0.77 |
| | **short open ends cut, both sides (`v2cut`; task 1)** | 1.27 cut | +0.049 (+0.048 / +0.050) | +0.103 / -0.008 | +0.0002 | -0.0006 (-0.0009 / -0.0003) | -0.71 |
| | led through and cut, both sides | 0.72 led, 0.55 cut | +0.048 (+0.048 / +0.049) | +0.103 / -0.008 | +0.0002 | -0.0005 | -0.66 |
| E481.geo (0.5090) | every open end cut, both sides (task 1) | 2.20 cut | +0.069 (+0.067 / +0.071) | +0.121 / -0.014 | +0.0001 | -0.0031 (-0.0034 / -0.0027) | -1.14 |
| | **short open ends cut, both sides (`geocut`; task 1)** | 2.00 cut | +0.065 (+0.064 / +0.067) | +0.110 / -0.010 | +0.0002 | -0.0010 (-0.0013 / -0.0006) | -1.06 |
| | led through and cut, both sides | 1.06 led, 0.93 cut | +0.064 (+0.063 / +0.066) | +0.109 / -0.010 | +0.0000 | -0.0009 | -0.92 |

"Every open end cut" removes long links from open ends too; the form `cut` removes short ones only. Its rule, measured in task 1 (the rows
marked so, from `probe/open_end_rules.py`, which repeats the diagnostic's two rules to the last digit), gives 0.002 to 0.006 less
junction F1 than cutting every open end and loses about a third of the lanes found that it loses. Leading through adds nothing over it
that the scorer sees: led through and cut minus `cut`, per seed on the three networks, junction F1 -0.0011 to 0.0000, lanes found 0.0000
to +0.0003, topo F1 -0.0002 to 0.0000 (TRAIN, champion: junction F1 -0.0004 / -0.0001, lanes found 0.0000 / 0.0000). The node led
through lies within 1 m of the link it replaces, so the scored graph hardly differs whether the chain runs through it or past it. That is
why the form `ends` was dropped.

E481.geo delivers about one false junction a frame more than the champion, of this kind. With the short-only cut in both, its junction F1
is +0.0116 / +0.0083 against the champion's (without: -0.0019 / -0.0189, the guard break of its record), topo F1 +0.0135 / +0.0149, lanes
found +0.0179 / +0.0153.

Ceiling from the same diagnostic: with the ground truth choosing which link stays at every false junction, topo F1 moves by +0.0084
(champion seed 0). So no clean-up of junctions can be a KEEP on the score; this layer's worth is junction F1, and question 3.

Tried before: the fork gate (E423: junction F1 +0.030 / +0.029, lanes found -0.015 / -0.012, its bar failed; E436 `fork`), which removes a
second successor by the head's type softmax; a hard gate at merges on TRAIN (E423's probes: junction F1 +0.24, topo F1 -0.026). This
diagnostic gives the same picture for a gate by the flags (junction F1 +0.084 to +0.088, lanes found -0.008 to -0.009, at the guard's
limit): a gate must choose which link stays, and chooses wrongly often enough. The layer here touches a link only where the link's own
geometry says what it is (an open end beside a chain), so it has nothing to choose; the flag gate is not part of this card. No layer
against open ends is in the ledger (E399, E420, E423, E425, E430, E437, E480 are other steps).

## The layer
`open_ends(logp, cand, pnone, chord, flags, cfg)` in `net/model/jtoken.py` (its settings `ENDS_KEYS`: sigma, flag, t_short, t_long, keep),
in the forward after `close_gaps` and before `fork_gate`; no parameter, differentiable, no hard choice, off unless a network's args hold
the key `open_ends`. With P the probability of a pair in its class, t the class threshold, k the soft "kept" of a node and q = sigmoid((P -
t) / sigma) x k_i x k_j the soft "delivered" strength of a link, all as in `close_gaps`, and phi = the sigmoid of a flag's logit (the head's
input `flags` holds logits; the token cache makes the dumps' `flags_p` as their sigmoid, `lane_tokcache`):

- a node HAS A PREDECESSOR by in(u) = the largest q(k, u), HAS A SUCCESSOR by out(u) = the largest q(u, n);
- a node is MARKED as a merge by M(j) = the largest of mu(j), of q(n, j) x mu(n) and of q(j, n) x mu(n) over all nodes n, with
  mu = sigmoid((phi_merge - flag) / sigma); S(i) likewise with the split flag;
- **incoming side:** the link a -> j is an OPEN END by e(a, j) = q(a, j) x [chord(a, j) <= 8 m] x (1 - in(a)) x (1 - M(j)); a link i -> j
  GOES ON by w(i, j) = q(i, j) x in(i); the open end lies BESIDE A CHAIN by x(a, j) = e(a, j) x the largest w(i, j) over the other sources
  i != a of j;
- **outgoing side**, the mirror: e'(i, b) = q(i, b) x [chord(i, b) <= 8 m] x (1 - out(b)) x (1 - S(i)), w'(i, j) = q(i, j) x out(j),
  x'(i, b) = e'(i, b) x the largest w'(i, j) over the other targets j != b of i;
- p'(i -> j) = p x (1 - (1 - SKIP_FLOOR) c) with c = 1 - (1 - x(i, j)) (1 - x'(i, j)), in the pair's class; the removed mass goes to the
  none slot of the source's row (as `skip_suppress`), so every row stays a probability distribution and no none slot falls.

Both sides read the same input, as the rule did: a node's predecessors and successors are those of the wiring before the layer. The
largest-of over a node's other links is a maximum, not a choice of a link: nothing in the layer is hard.

| setting | value | where it is from |
|---|---|---|
| `t_short`, `t_long`, `keep` | 0.3, 0.2, 0.6 | the read-out's thresholds (R7), as in the two delivered layers |
| `sigma` | 0.01 | `close_gaps`; also the width of the flag's mark |
| `flag` | 0.5 | the rule's value; kept on TRAIN in task 5 (0.3 and 0.7 give the same numbers to 0.0001) |

Where the layer is not the rule that was measured, known before the code:
1. **Soft edges.** The rule acts on the read-out's graph (P at least t, p_none below `keep`, a flag at least 0.5); the layer on soft
   strengths of width `sigma`. Where a P, a p_none or a flag lies within about 0.03 of its threshold an open end is cut in part, and a link
   whose P is more than twice its threshold can stay delivered at c near 0.5. Counted in task 6 as **links at a soft edge**: from the
   source's dump and the layered network's dump of the same frames, the pairs of the source's delivered graph where the layered read-out
   and the rule disagree, plus the delivered pairs that the layer cuts in part (0.05 < 1 - p'/p < 0.95).
2. **Flags.** The rule read the dumps' `flags_p`, the layer reads the sigmoid of the head's input logits: equal by construction; a test
   holds the two columns.
3. **Positions do not enter.** The class of a pair (short, long) is the head's own chord of the tokens, which is also the dumps' `long`:
   the output snap that moved the dumps' positions changes nothing here.
4. **Headings** (found in task 6, not known before the code): the delivered heading is blended with the chords of the head's short links,
   so the layer's cut turns the headings at the cut link's ends; the rule kept the source's. Its effect is inside task 6's numbers.

## Arms and imported networks
Six arms, two seeds, 12 runs of predict and evaluate. `champ`, `v2`, `geo` import the stored networks as they are (as E472, E488).
`<runs root>/lane_center/e490_cut_s{0,1}`, `e490_v2cut_s{0,1}`, `e490_geocut_s{0,1}`: the source network's `model.pt` with the one key
`open_ends` added to its args, its value the dict of the layer's five settings (`jtoken.ENDS_KEYS`: sigma, flag, t_short, t_long, keep) at
the values of the table after task 5, so `flag` is in the args and in the hash; every tensor equal to the source's (asserted by the writing
script `probe/layered.py`; `import.json` with both sha256 and the added args in each folder). Written in task 7, `flag` 0.5: the hashes
are in "Tasks 5 to 7".

## Prediction (VAL, per seed, the layered arm against its own network)
| pair | junction F1 | the rule gave (seed 0 / 1) | topo F1 | lanes found |
|---|---|---|---|---|
| `cut` - `champ` | +0.036 | +0.050 / +0.039 | 0.000 +- 0.001 | -0.001 |
| `v2cut` - `v2` | +0.040 | +0.048 / +0.050 | 0.000 +- 0.001 | -0.001 |
| `geocut` - `geo` | +0.056 | +0.064 / +0.067 | 0.000 +- 0.001 | -0.001 |
| `geocut` - `cut` | +0.010 | +0.012 / +0.008 | +0.014 | +0.017 |

The layer is predicted about 0.009 below its rule: a conservative carry-over from the accepted card, where it covered eight differences of
the led-through form; for `cut` only the soft edges remain, and the read-out of the layer equals the rule wherever every value keeps 0.05
from its threshold (task 4, test 13). Task 6 allows 0.010. Junction precision rises by 0.07 or more, recall falls by about 0.01, vertices
per 100 m fall by about 0.5. Refuted: the reading FAILS of the card's note. `geocut` - `cut` is the rule's difference, as both arms carry
the same layer. The row `geocut` - `geo` is reported, not read (no question of the note reads it).

## How the verdict is read
The standard rule on topo F1 with the problem's guards, per arm against `champ`; then the READING of the card's note, from the runs'
records. Time a frame: the layered arm at most 1.0 ms above its own network (the bar B5 of `tools/take_over.py`), read only when the
runs were alone on the machine, one at a time; otherwise it is said to be not measured and an adoption waits for it.

## Validity checks (before any verdict is used)
- `champ`, `v2`, `geo` give their source runs' stored graph numbers again (topo F1 0.7841 / 0.7807, 0.8017 / 0.8017, 0.7979 / 0.7955; junction
  F1 0.5149 / 0.5240, 0.5491 / 0.5537, 0.5130 / 0.5051); else stop and find what differs.
- Per frame, the node positions, p_none, node type probabilities and kept nodes of each layered arm equal its own network's bit for bit
  (none of the three networks fuses; the output snap moves a node by its own token). The layer changes links and, through `chord_blend`,
  the delivered headings: the heading error of the records is reported beside.
- From the dumps of a layered arm and its own network: links cut a frame between 0.5 and 1.5 times the rule's on VAL (task 1: champion
  1.32, base v2 1.27, E481.geo 2.00; after task 5 replaced `flag`, the rule's VAL counts at the chosen value, from task 1's script).
  Outside: the layer is not the rule that was measured, and the conclusion says so before anything else.
- Counted per layered arm: links at a soft edge (difference 1).

## What this card cannot show
- **Fresh frames.** The pattern was found and the rule's form written on VAL frames. The TRAIN bar (task 3) was the one test of the form
  on frames not read for it, and those are frames the networks were trained on. A number on frames that neither were read nor trained on
  is a TEST evaluation, which only a decision of the owner opens (hard rule 1); this card does not ask.
- **A KEEP.** The score cannot move by the band. What to do with the layer is the owner's decision, as D222 was.
- **Whether the head can learn it.** The layer is a fixed rule the training never runs (R1). The trained alternative is a card of its own
  after this one: a likelihood that asks for the nearest accepted successor, so that a chain cannot jump over a node, and a none label that
  counts fully at a node without a true node; one training of 3 to 3.5 h a seed. This card says what such a training could gain at most
  at the junctions, and gives it its control.
- **The missed junctions** (recall 0.57 to 0.59: 29 to 33 % of them have every arm delivered and not joined) are not touched.
- **E489.** Its arm `step` holds the close-token step in the forward on base v2; whether the layer lifts it is a card after E489's verdict.

## Design delta
- R1: one more fixed soft layer on the wiring, no parameter, not learned, and no hard choice inside it. New against the delivered layers:
  it reads the node head's merge and split flags, so the delivered wiring depends differentiably on them. D222 adopted two such layers on
  the owner's word against the agent's recommendation; whether a third satisfies R1 is again the owner's call at an adoption.
- R7: the read-out's three thresholds inside one more layer; one new hand-set value, `flag`, chosen on TRAIN.
- R3: the layer's time a frame; one more step in the delivery.
`DESIGN.md` changes only at an adoption.

## Plan
**Before the start**, in this order (scratch in `<runs root>/lane_center/_scratch/E490/`; each job on the GPU or with much memory is told
to the chats that use the machine before it starts):
1. to 3. Done: see "Tasks 1 to 3".
4. **Code** (in this worktree, branch `lane/open-ends`; the model code is shared: `ar-critic` in mode code before the start):
   - `net/model/jtoken.py`: `open_ends` and `ENDS_KEYS`; the two flag columns as constants that a test holds against the token fields'
     order (`lane_tokcache.FLAGS`, `qtargets.FI`); `OUTPUT_LAYERS` and `DELIVER_LAYERS` stay as they are, so no stored network and not
     D222's delivery changes. `JTokenHead(ends=None)`; `lane_net.build_head` reads `args.get("open_ends")`. No new file (the drawing
     `training/architecture.json` stays).
   - `net/model/lane_replay.py` needs no change: the layer is tensor work inside the head's forward (no value read back, no index list
     made on the host), so the replayed forward carries it; `net/tests/test_replay.py` (GPU) gets a case with the layer on.
   - Tests, each failing without the code, and textual mutants of the layer that the hand cases kill (the flag mark dropped on either
     side, the mark at the node only, the flags read as probabilities, the flag columns swapped, long links cut too, the predecessor /
     successor test of the open end dropped, a going link that needs no predecessor / successor of its own, the outgoing side dropped, the
     outgoing side computed on the incoming side's result and the reverse order, the cut mass not put in the none slot): (1) an open end
     beside a chain, incoming side: its link is gone, the chain and every other link unchanged, the mass in the source's none slot; (2) a
     merge flag at j, at a predecessor and at a successor of j: unchanged; two links away, below the setting, the other side's flag: cut;
     above the setting (0.6) and the setting read (0.4 at `flag` 0.3): unchanged; (3) the open end's source has a predecessor: unchanged;
     that predecessor not kept: cut; (4) the open end's link long: unchanged; the going link long: cut; (5) no other link into j goes on:
     unchanged; (6) a node that is not kept is no predecessor and goes on nothing; (7) to (11) the mirrors of (1) to (6) on the outgoing
     side, with the split flag (the same graph with every link reversed); (19) both sides at once: the open node also has a short link to
     a node without a successor beside its going link: both links cut (a side computed on the other's result keeps one; the mirror holds
     the other order); (12) against a brute-force form (loops over every pair, numpy) on random graphs at wide settings, each side alone
     moving the graphs; (13) the read-out of the layer's output at the table's settings equals the hard rule (`stubs` of
     `probe/open_end_rules.py`, short only, written again in the test) on 300 random frames whose values keep 0.05 from every threshold,
     with at least 15 per side of the cuts and of each near miss (a predecessor present, a neighbour's mark, a long open end, no going
     link); (14) every row sums to 1 and no none slot falls; (15) a finite gradient, non-zero at the logits of the cut pair, of the going
     pair and of the going pair's predecessor, and at the flag logits, with their signs; (16) the flag columns are the merge and split
     columns of the token fields, and their `flags_p` is the sigmoid of the head's input `flags` (`lane_tokcache.select_tokens`); (17) a
     pair of length 0 and a frame without links: finite; (18) without the key the state has no new key and the forward takes today's path;
     the head applies the layer after `close_gaps` and before `fork_gate`; `build_head` reads it; a wrong set of settings is refused; no
     named set of `OUTPUT_LAYERS` / `DELIVER_LAYERS` holds it.
   - `research tests lane_center --all` (the mutants of the tree run again after a change of `jtoken.py`: 1.5 to 2 h and 10 GB or more of
     memory, never beside a training); `research anchor lane_center E477.forkall_s0` and `_s1`.
   **How tasks 5 and 6 get their layered networks** (written with task 4, before task 5): `probe/layered.py <source run> <out folder>
   --flag F` writes a copy of the source's `model.pt` with `open_ends` added to its args (the five settings of the table, `flag` = F),
   asserts every tensor equal to the source's and writes `import.json` (both sha256, the added args). Trial networks go to
   `<runs root>/lane_center/_scratch/E490/nets/<arm>_f<F>_s<seed>/` and go with the phase (no "other checkpoint" in the runs root); each
   is dumped there by `jtoken_eval dump --run _scratch/E490/nets/<name> --seed S --live --split train` (checked on 2026-12-19: the tool
   takes a path below `_scratch`; a two-frame CPU dump of `cut_f0.5_s0` was written there).
   `probe/open_end_rules.py` gets a mode `--layered <dump>` that scores the layered network's delivery against the source's TRAIN dump of
   the same frames (paired by frame, the scene bootstrap) beside the rule on the source's dump, and counts the links at a soft edge
   (difference 1), and an option `--flag F` for the rule's mark (default 0.5). Written: after the change the script repeats its stored VAL
   output of `E477.forkall_s0` (`probe/out/`) exactly, and `--layered` with the source's own TRAIN dump gives layer - base = 0 and layer -
   rule = -(the rule's TRAIN bar numbers), 1.50 links a frame at a soft edge = the rule's cuts (a pairing that the check added after the
   code review now refuses).
   **Code review** (`ar-critic`, mode code, 2026-12-19, commit 5c914666): **accept**, nothing to fix before the full tests. The formulas
   checked index for index against the card and `stubs`; no host sync; nothing changes without the key. Twelve more mutants of its own:
   the brute-force test kills all but `chord < SHORT`, which differs only at exactly 8 m. Six optional findings taken in: `--layered` checks
   the pairing (the layered args are the source's plus `open_ends`, at `--flag`); `layered.py` writes `<out>.part`, checks it (NaN-aware,
   also loaded as the predict step loads it) and only then renames it; the soft-edge count is a lower bound, with the links below the
   dump's floor counted apart; the replay test asserts a finite wiring; `short` is the head's own class mask; a usage line corrected.
   **Done** (2026-12-19, after the review's changes, rebased on main): the jlive_train mutants 190 of 190 killed (by hand, 83 min);
   `research tests lane_center --all` 20 of 20 pass; `test_replay` (GPU, by hand) passes with the layer on; `research anchor lane_center
   E477.forkall_s0` and `_s1` agree (no number differs at tolerance 0). A second trial network `nets/cut_f0.5_s1` was written with the
   reviewed `layered.py`.
5. **Done** (see "Tasks 5 to 7": `flag` stays 0.5). **The setting `flag`, with the coded layer**, on the champion's two TRAIN networks (all 873 frames, the layer's read-out scored): 0.3 /
   0.5 / 0.7. Another value replaces 0.5 only when on both seeds lanes found stays within 0.003 and topo F1 within 0.002 of the network's
   own delivery and the mean junction F1 is more than 0.005 above that of 0.5 on the same frames. When 0.5 is itself outside those
   limits, the value inside them with the highest mean junction F1 is taken; when none is inside, the card gets no runs. The table goes
   into this card. If another value replaces 0.5, the rule's numbers of task 6 and validity check 3 are taken with `--flag` at it.
6. **Done** (see "Tasks 5 to 7": passes on all six). **The coded layer against its rule** on the six TRAIN dumps at the chosen setting, from trial copies at that setting (written by the same
   script with the same args as the final imports): junction F1 within 0.010 and lanes found within 0.002 of the rule's on each network;
   links cut a frame between 0.5 and 1.5 times the rule's; the links at a soft edge counted. A larger difference is explained in this card
   before the start and never tuned away on VAL.
7. **Done** (see "Tasks 5 to 7", the hashes there). The six imports written by `probe/layered.py` at the chosen setting into `<runs root>/lane_center/e490_*_s{0,1}`, their added args
   equal to those of task 6's trial copies, and their hashes in this card.
8. `research check lane_center E490` clean, the card critic's accept recorded above.

**Runs:** 12 x (predict, evaluate), 3 to 6 minutes each (E472, E488), one at a time on a machine that is otherwise idle: about 1 h, the
GPU at 2 GB. No training. TEST is not touched.

**Cost before the start:** the coding step; the full tests (above); tasks 5 and 6, about 10 layered live dumps of the 873 TRAIN frames
(about 100 s each on the GPU) and their scoring on the CPU (about 3 minutes each), told to the other chats like every GPU job.

## Tasks 1 to 3 (done 2026-12-19, on the owner's word "rebase first, then run train bar")
The branch was first rebased onto `main` 0414fedf (D233's fence). Everything below ran through `research py` from this worktree, inside the
fence, with its outputs in `<runs root>/lane_center/_scratch/E490/` (the twelve result files copied to `probe/out/`). The other three chats
on the machine were told before the GPU job; none had anything running. The tasks were those of the accepted card with both forms.

- **Task 1.** `probe/open_end_rules.py` reads a TRAIN or VAL live dump and scores three rules against the network's own delivery:
  `cut_all` (every open end beside a chain, both sides: the diagnostic's `stubs_both`), `cut` (short ones only: the form `cut`) and `ends`
  (the diagnostic's `reroute_stubs_both`, the dropped form). On the six stored VAL dumps its base numbers equal the records on the eight
  graph numbers, and `cut_all` and `ends` equal the diagnostic's stored outputs to the last digit (numbers, bootstrap intervals and
  counts; E481.geo had no `stubs_both`, so there `cut_all` is new). Its VAL numbers are in the table of "Why" and in the prediction.
- **Task 2.** TRAIN live dumps of the six source networks, all 873 frames of the TRAIN sample (212 scenes):
  `runs/lane_center/<run>/token_train_live.pkl`, 93 to 105 s each on the GPU, 07:58 to 08:08.
- **Task 3, the TRAIN bar.** The champion, each rule at the table's values against its own delivery on TRAIN (base junction F1 0.716 /
  0.726, topo F1 0.864 / 0.868, lanes found 0.904 / 0.905: frames the networks were trained on). The bar, per seed: junction F1 at least
  +0.020, lanes found at least -0.003, topo F1 at least -0.002.

| form | seed | links a frame | junction F1 [95 %, scenes] | precision / recall | topo F1 | lanes found | F1@1.0 | dup_frac | vertices per 100 m | bar |
|---|---|---|---|---|---|---|---|---|---|---|
| `cut` | 0 | 1.50 cut | +0.057 [+0.050, +0.065] | +0.116 / -0.0035 | +0.0003 | -0.0007 | +0.0001 | -0.0003 | -0.74 | passes |
| `cut` | 1 | 1.22 cut | +0.046 [+0.039, +0.054] | +0.095 / -0.0029 | +0.0003 | -0.00045 | +0.0001 | -0.0006 | -0.60 | passes |
| `ends` (dropped) | 0 | 0.99 led, 0.51 cut | +0.057 [+0.050, +0.064] | +0.115 / -0.0034 | +0.0002 | -0.0006 | +0.0001 | -0.0003 | -0.65 | passes |
| `ends` (dropped) | 1 | 0.75 led, 0.47 cut | +0.046 [+0.039, +0.054] | +0.095 / -0.0026 | +0.0002 | -0.0004 | +0.0001 | -0.0006 | -0.55 | passes |

The pattern carries to frames not read for it at about the size seen on VAL (champion, `cut`: +0.057 / +0.046 on TRAIN, +0.050 / +0.039
on VAL), with a smaller loss of recall (-0.003 against -0.009).

The other four networks' TRAIN dumps, the same rules (the reference of task 6; not part of the bar):

| network | seed | `cut`: cut a frame, junction F1, topo F1, lanes found | `ends` (dropped): led / cut a frame, junction F1, topo F1, lanes found |
|---|---|---|---|
| base v2 | 0 | 1.41, +0.054, +0.0002, -0.0007 | 0.87 / 0.54, +0.054, -0.0000, -0.0007 |
| base v2 | 1 | 1.57, +0.064, +0.0004, -0.0003 | 1.04 / 0.53, +0.063, +0.0002, -0.0003 |
| E481.geo | 0 | 1.68, +0.061, +0.0001, -0.0008 | 0.99 / 0.69, +0.061, -0.0001, -0.0008 |
| E481.geo | 1 | 1.63, +0.063, +0.0001, -0.0009 | 0.96 / 0.67, +0.062, -0.0002, -0.0008 |

The owner's decision on these numbers: "Only the cut" (2026-12-19; the agent had recommended it).

## Tasks 5 to 7 (done 2026-12-19, on the owner's word "Run tasks 5 to 7")
On `main` fa0617a0 plus the probe's fix below. Everything ran through `research py` from this worktree, inside the fence. The trial
networks, their TRAIN dumps and the result files are in `<runs root>/lane_center/_scratch/E490/` (`nets/`, `task5/`, `task6/`, `logs/`).
The ten dumps took 89 to 96 s each on the GPU, one at a time, after the other three chats were told. All 873 TRAIN frames, 212 scenes.
Each number is the layer's read-out against its own network's delivery on the same frames, paired by frame, with 95 % intervals from the
scene bootstrap.

**A fix of the probe found on the way.** The first scoring stopped at the check that a layered network's nodes are its source's bit for
bit. Only the field `dirv` differed, at a few nodes of 840 of 873 frames. The dumped `dirv` is the delivered heading, blended with the
chords of the head's short links (`qsnap.chord_blend`, `lane_net.py`), so a cut link turns the headings at its ends, as validity check 2
says. The check had held `dirv` among the node fields; it now holds `cell`, `pos`, `flags_p`, `e_p`, `s_p`, `valid` of the tokens and
`pnone`, `ptype`, `keep` of the frame, and reports the turned headings beside. All of these were equal on all ten dumps. This is a fourth
difference between the layer and the rule: the rule cuts links of the source's graph and keeps the source's headings, the layer's
delivery re-blends them. Its effect is inside the "layer - rule" numbers of task 6 (heading error -0.008 to +0.003 degrees).

**Task 5, the setting `flag`** (`probe/layered.py E477.forkall_s<seed> _scratch/E490/nets/cut_f<F>_s<seed> --flag F`, then
`probe/open_end_rules.py ... --layered ... --flag F`):

| flag | seed | junction F1 [95 %, scenes] | topo F1 | lanes found | links cut a frame |
|---|---|---|---|---|---|
| 0.3 | 0 | +0.0585 [+0.0510, +0.0663] | +0.0004 | -0.0007 | 1.54 |
| 0.3 | 1 | +0.0463 [+0.0387, +0.0536] | +0.0003 | -0.0004 | 1.21 |
| **0.5** | 0 | +0.0585 [+0.0510, +0.0663] | +0.0004 | -0.0007 | 1.54 |
| **0.5** | 1 | +0.0464 [+0.0387, +0.0537] | +0.0004 | -0.0005 | 1.22 |
| 0.7 | 0 | +0.0586 [+0.0510, +0.0666] | +0.0003 | -0.0007 | 1.55 |
| 0.7 | 1 | +0.0463 [+0.0388, +0.0536] | +0.0004 | -0.0005 | 1.23 |

All three values are inside the limits on both seeds (lanes found within 0.003, topo F1 within 0.002). The mean junction F1 is 0.0524 /
0.0525 / 0.0525. No value is more than 0.005 above 0.5, so **`flag` stays 0.5**. The flag's probabilities lie mostly far from all three
values, so the mark hardly depends on where it is set.

**Task 6, the coded layer against its rule** at 0.5 (trial copies written by the same script with the same args as the imports):

| network | junction F1 against its delivery | layer - rule: junction F1 [95 %] | lanes found | topo F1 | links cut a frame, layer / rule | at a soft edge a frame (lower bound) | below the dump's floor a frame | headings turned a frame (median of the frames' largest / largest, degrees) |
|---|---|---|---|---|---|---|---|---|
| champion seed 0 | +0.0585 | +0.0011 [+0.0003, +0.0020] | -0.0000 | +0.0001 | 1.54 / 1.50 = 1.02 | 0.37 | 1.29 | 10.1 (2.2 / 52) |
| champion seed 1 | +0.0464 | -0.0001 [-0.0007, +0.0008] | 0.0000 | +0.0000 | 1.22 / 1.22 = 1.00 | 0.32 | 1.03 | 8.7 (1.1 / 50) |
| base v2 seed 0 | +0.0546 | +0.0006 [-0.0002, +0.0014] | -0.0002 | +0.0000 | 1.43 / 1.41 = 1.01 | 0.34 | 1.22 | 8.3 (2.5 / 69) |
| base v2 seed 1 | +0.0651 | +0.0008 [-0.0001, +0.0018] | -0.0001 | -0.0001 | 1.59 / 1.57 = 1.02 | 0.36 | 1.36 | 8.9 (2.2 / 51) |
| E481.geo seed 0 | +0.0622 | +0.0007 [-0.0001, +0.0016] | +0.0000 | +0.0000 | 1.70 / 1.68 = 1.01 | 0.41 | 1.45 | 11.0 (4.7 / 67) |
| E481.geo seed 1 | +0.0630 | +0.0001 [-0.0006, +0.0008] | 0.0000 | +0.0000 | 1.64 / 1.63 = 1.01 | 0.36 | 1.41 | 10.4 (4.2 / 46) |

**The layer passes on all six networks**:
- junction F1 within 0.0011 of the rule's (allowed 0.010);
- lanes found within 0.0002 (allowed 0.002);
- links cut a frame 1.00 to 1.02 times the rule's (allowed 0.5 to 1.5).

Most cut links fall below the dump's floor (p' < 0.05): the layer cuts them fully. The links at a soft edge, 0.32 to 0.41 a frame, are a
lower bound (the code review's finding 3). The headings change at 8 to 11 kept nodes a frame. The change is small at most of them, and up
to 46 to 69 degrees at a node that lost a short link pointing sideways. The mean heading error falls by 0.036 to 0.050 degrees against the
network's own delivery.

**Task 7, the six imports** (`probe/layered.py <source> e490_<arm>_s<seed> --flag 0.5`, in `<runs root>/lane_center/`). Each holds
`model.pt` and `import.json`. Every tensor and every other entry equals the source's (asserted by the script, also loaded as the predict
step loads it). The added args are `open_ends = {sigma 0.01, flag 0.5, t_short 0.3, t_long 0.2, keep 0.6}`, equal to those of task 6's
trial copies:

| import | source (sha256, first 16) | model.pt sha256 |
|---|---|---|
| `e490_cut_s0` | `E477.forkall_s0` (af07b772a79ae52b) | 01a69465a2152637e2c3749ccc94b921fc242d0aceadb455191183f59269bbf6 |
| `e490_cut_s1` | `E477.forkall_s1` (2c5381a503f1ecc1) | 65d1c50194e06edb675a50398cafb42d7a3838f56e6f0eb38296f3dff2c128df |
| `e490_v2cut_s0` | `E479.a_s0` (ea4ab9ab7a5e41d5) | 48d2612c2fcc5963a7fb236f19cccfeabbd6a53010496cb2a8645a4bd6c431b8 |
| `e490_v2cut_s1` | `E479.a_s1` (6d80b64270b12efb) | ddb51bfba54823c0a3c02f8021b8fde800a5d3fb41dcdf30e50beaba421df656 |
| `e490_geocut_s0` | `E481.geo_s0` (f90a916c1cd85546) | 6390f913f5cebfcbce3ecae28b25dd3878d1dd5b2d648de06e0019e6051abb2e |
| `e490_geocut_s1` | `E481.geo_s1` (7fc8e44ff142ee94) | c99225b9d7d7bbab1967d5daf84c2e7ce7e6df8d92d8e97a97226e448fb4487f |

Five imports are byte for byte their trial copies. `e490_cut_s0` differs in its bytes from `nets/cut_f0.5_s0` only in the zip's folder
name (`model` against `model.pt`): that trial copy was written before the code review, through a temporary `model.pt.part`. Its content
is equal entry for entry, tensors bit for bit (checked).

## Conclusion
**Verdict (2026-12-19, `research judge`, VAL 873 frames / 22 scenes, seeds 0 / 1, snapshot e36edbfe, records commit 46c1ef51).** The standard
lines, every arm against `champ` on topo F1 (band 0.01): `cut` TIE +0.0003 [+0.0001, +0.0005] (prediction 0.000: hit); `v2` KEEP +0.0193
[+0.0127, +0.0255]; `v2cut` KEEP +0.0196 [+0.0131, +0.0257]; `geo` TIE, +0.0143 [+0.0105, +0.0181] but the junction F1 guard broken (worse by
0.0103); `geocut` KEEP +0.0146 [+0.0108, +0.0184], no guard broken. The judge's warning stands: 22 scenes are too few to trust an interval.
As the note says, the lines of `v2`, `geo` and their layered arms repeat E479's and E481's comparison; the layer's own reading follows.

**The READING (the card's note, from the runs' records): Q1 WORKS, Q2 WORKS, Q3 CLEARS.**

| pair, VAL | junction F1 | junction P / R | topo F1 | F1@1.0 | lanes found | dup_frac | vert / 100 m | reading |
|---|---|---|---|---|---|---|---|---|
| `cut` - `champ` s0 / s1 | +0.0500 / +0.0397 | +0.101 / +0.083, -0.009 / -0.010 | +0.0005 / +0.0002 | +0.0001 / +0.0003 | -0.0012 / -0.0009 | -0.0005 / -0.0002 | -0.79 / -0.65 | WORKS / WORKS |
| `v2cut` - `v2` s0 / s1 | +0.0485 / +0.0503 | +0.105 / +0.105, -0.009 / -0.008 | +0.0003 / +0.0003 | +0.0001 / +0.0001 | -0.0009 / -0.0005 | -0.0002 / -0.0002 | -0.71 / -0.72 | WORKS / WORKS |
| `geocut` - `cut`, mean | +0.0100 (seeds +0.0117 / +0.0082) | -0.029, +0.053 | **+0.0143** | +0.0053 | +0.0164 | +0.0017 | +0.27 | CLEARS |
| `geocut` - `geo` s0 / s1 (reported, not read) | +0.0636 / +0.0669 | +0.108 / +0.113, -0.013 / -0.007 | +0.0003 / +0.0004 | +0.0003 / +0.0003 | -0.0014 / -0.0009 | -0.0008 / -0.0008 | -1.08 / -1.04 | |

The six arms in numbers (seed 0 / 1): topo F1 `champ` 0.7841 / 0.7807, `cut` 0.7846 / 0.7809, `v2` 0.8017 / 0.8017, `v2cut` 0.8021 / 0.8020,
`geo` 0.7979 / 0.7955, `geocut` 0.7982 / 0.7959; junction F1 0.5149 / 0.5240, 0.5649 / 0.5638, 0.5491 / 0.5537, 0.5975 / 0.6040, 0.5130 /
0.5051, 0.5766 / 0.5720. Against the prediction: the layer did not fall 0.009 below its rule, it equals it (junction F1 `cut` +0.050 / +0.040
against the rule's +0.050 / +0.039; `v2cut` +0.049 / +0.050 against +0.048 / +0.050; `geocut` - `geo` +0.064 / +0.067 against +0.064 / +0.067);
`geocut` - `cut` came out as predicted (+0.010 junction F1, +0.014 topo F1, +0.016 lanes found against +0.010 / +0.014 / +0.017).

**Validity checks: all passed.** (1) `champ`, `v2`, `geo` give their source runs' stored numbers again, to the fourth decimal (topo F1 0.7841 /
0.7807, 0.8017 / 0.8017, 0.7979 / 0.7955; junction F1 0.5149 / 0.5240, 0.5491 / 0.5537, 0.5130 / 0.5051). (2) Per frame, the kept nodes,
positions, p_none, node type probabilities and node flags of each layered arm's VAL dump equal its source network's bit for bit
(`probe/open_end_rules.py --layered`, which stops otherwise; outputs `probe/out/E490.<arm>_s<seed>_val.json`); the delivered headings turn at
9.4 to 13.5 nodes a frame (median of the frames' largest turn 1.0 to 6.6 degrees; difference 4); the heading error of the records falls by
0.04 to 0.06 degrees. (3) Links cut a frame, layer / the rule on the same VAL dump: 1.49 / 1.45, 1.21 / 1.18 (champion), 1.25 / 1.23, 1.31 /
1.30 (base v2), 2.06 / 2.06, 1.95 / 1.94 (E481.geo): 1.00 to 1.03 times the rule's, inside 0.5 to 1.5; layer - rule on VAL: junction F1 +0.0001
to +0.0008 (precision within 0.0015, recall within 0.0009), topo F1, F1@1.0, lanes found and dup_frac within 0.0003, heading within 0.006
degrees, vertices within 0.008 a 100 m. (4) Links at a soft edge: at least 0.32 to 0.53 a frame; links whose
p' fell below the dump's floor, counted apart: 1.00 to 1.75 a frame.

**Time a frame (median, the predict step; the twelve runs one at a time, the other chats' jobs held, the owner's LM Studio server idle on the
GPU):** `champ` 23.1 / 21.7 ms, `cut` 22.7 / 23.3; `v2` 22.2 / 22.4, `v2cut` 24.0 / 24.0; `geo` 22.6 / 22.3, `geocut` 23.3 / 24.1. The layer
costs -0.4 to +1.8 ms against its own network, +1.2 ms in the mean of the six pairs, while two runs of the same architecture differ by up to
1.4 ms (`champ` s0 / s1): the bar of at most 1.0 ms (B5 of `tools/take_over.py`) is not shown met and not shown broken. An adoption waits
for a timing on the quiet machine as E488's (`"replay": 1`, both arms in one session).

**What was learned.** A fixed soft layer in the head, at the delivery of stored networks and with no training, cuts the short open ends
beside a chain as its rule does on every network tried: junction F1 +0.040 to +0.067, junction precision +0.08 to +0.11 at a recall cost of
0.007 to 0.013, topo F1, F1@1.0 and lanes found unmoved (within 0.0014), fewer vertices (-0.65 to -1.08 a 100 m). It removes the block on
E481.geo: with the layer the close-token step in the training forward keeps its topo F1 gain over the champion (+0.0146, KEEP) with junction
F1 above the champion's (0.577 / 0.572 against 0.515 / 0.524). The best arm on both numbers is `v2cut` (topo F1 0.8021 / 0.8020, junction F1
0.598 / 0.604). The pattern and the rule's form were found on VAL frames; the TRAIN bar (task 3) gave the same size on frames not read for it.

**What follows.** No adoption from this card without the owner (as D222); the candidates the owner may take up are `v2cut` (base v2 with the
layer) and `geocut`; either needs the champion review (D171) and the quiet timing first. The trained alternative (a likelihood for the
nearest accepted successor and a full none label at nodes without a true node) stays a card of its own. The missed junctions, which this
layer leaves (recall -0.01), are E491: there the mirror rule (a second link where the node head marks a split or merge) adds recall on top of
this layer (`../E491_missed_junctions/experiment.md`).
