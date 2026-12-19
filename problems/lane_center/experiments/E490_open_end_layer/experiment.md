# E490 the open-end layer at the delivery: open ends beside a chain are cut, or the chain is led through the node it jumped over

The card is the json block below: `research check lane_center E490` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Written on the owner's word** in the chat "Experiment III Bottom-up detection algorithm" on 2026-12-18: "Write the card", to the question
whether to write the card for the open-end delivery layer, after the junction diagnostic of that day ("Start the diagnostic"). **Not
started, no code yet:** the coding step and the start are each the owner's word; the tasks under "Before the start" come first.
Tasks 1 to 3 are done (2026-12-19, the owner's word "rebase first, then run train bar"): both forms pass the TRAIN bar; see "Tasks 1 to 3".

```json card
{
 "id": "E490",
 "title": "the open-end layer at the delivery: open ends beside a chain are cut, or the chain is led through the node it jumped over",
 "question": "on VAL, at the delivery of stored networks (no training): (1) does a fixed soft layer against open ends beside a chain, in its simple form (`cut`: the open end's link is cut) or its fuller form (`ends`: a chain is led through the node it jumped over, the other open ends are cut), raise junction F1 of the champion E477.forkall by at least 0.025 on each seed while topo F1, F1@1.0 and lanes found each fall by at most 0.003, and which form is the candidate? (2) the same on base v2 (E479.a)? (3) with the candidate in both, does E481.geo (the close-token step in the training forward) keep its topo F1 gain of 0.014 over the champion without the junction F1 loss that stopped it?",
 "hypothesis": "about half of the false merges are an open end beside a chain: two short links into one node, one of them from a node without a predecessor (base v2 seed 0 on VAL: 48 % of the false merges, 6 % of the true ones). In 52 to 56 % of these the open node lies on the chain's own short link, between its two ends: the chain's link jumps over a node of its lane, and that node links on by itself. In 46 % of the champion's cases the node has no true node by the label rule (a surplus token, whose none label weighs 0.25); in 31 % the labels accept both the jumping link and the missing one. As hard rules on the stored VAL dumps (a diagnostic, no record), at nodes the node head does not mark as a merge or split: cutting every open end beside a link that goes on gave junction F1 +0.051 (champion and base v2) with lanes found -0.004 / -0.002; leading the chain through the node it jumped over and cutting the other short open ends gave +0.044 / +0.048 / +0.064 (champion, base v2, E481.geo) with lanes found -0.001; precision +0.09 to +0.11, recall -0.01, topo F1 within 0.0004. A soft layer inside the forward keeps most of that: junction F1 +0.035 on the champion, topo F1 unchanged (the standard verdict of a layered arm: TIE)",
 "prediction": 0.0,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "arms": {
  "champ": {"set": {"import_weights": "runs/E477.forkall_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "the control: the champion's networks byte for byte, predicted and scored again on this code"},
  "cut": {"set": {"import_weights": "runs/e490_cut_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "the simple form: the same weights with `open_ends` (`lead` 0) in the args: short open ends beside a chain are cut"},
  "ends": {"set": {"import_weights": "runs/e490_ends_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "the fuller form (`lead` 1): a chain is led through the node it jumped over, the other short open ends are cut"},
  "v2": {"set": {"import_weights": "runs/E479.a_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "base v2's networks byte for byte, predicted and scored again: the reference of `v2cut` and `v2ends`"},
  "v2cut": {"set": {"import_weights": "runs/e490_v2cut_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "base v2's weights with the simple form"},
  "v2ends": {"set": {"import_weights": "runs/e490_v2ends_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "base v2's weights with the fuller form"},
  "geo": {"set": {"import_weights": "runs/E481.geo_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E481.geo's networks byte for byte, predicted and scored again: the reference of `geocut` and `geoends`"},
  "geocut": {"set": {"import_weights": "runs/e490_geocut_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E481.geo's weights with the simple form; read against `cut`, not against `champ`"},
  "geoends": {"set": {"import_weights": "runs/e490_geoends_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E481.geo's weights with the fuller form; read against `ends`, not against `champ`"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [],
 "note": "No training: predict and evaluate of stored networks. READING, written before the numbers, from the runs' records. A FORM (`cut` or `ends`) is read against its own network (`cut`, `ends` against `champ`; `v2cut`, `v2ends` against `v2`): WORKS = on each seed junction F1 at least 0.025 higher AND topo F1, F1@1.0 and lanes found each at most 0.003 lower AND dup_frac at most 0.002 higher AND vertices per 100 m not higher; FAILS = junction F1 less than 0.015 higher on a seed, or topo F1 at least 0.005 lower on a seed, or one of the problem's guards broken against its own network; anything else is WEAKER THAN THE RULE; a form that got no runs (the TRAIN bar, task 5) counts as not WORKS. QUESTION 1 (champion) names THE CANDIDATE: `cut`, the simpler form (R3), when it WORKS, unless `ends` WORKS and beats `cut` by one of two margins, which must hold on both seeds: lanes found at least 0.002 higher on both, or junction F1 at least 0.010 higher on both: then `ends`; when only one form WORKS, that one; when none does, there is no candidate and question 3 is not read. QUESTION 2: the same reading on base v2, both forms reported. QUESTION 3, for the candidate form, `geocut` against `cut` or `geoends` against `ends`, means of the two seeds: CLEARS = topo F1 at least 0.010 higher AND junction F1, F1@1.0 and lanes found each at most 0.010 lower AND dup_frac at most 0.01 higher AND vertices per 100 m at most 1 higher (the problem's guards applied to this pair) AND on each seed junction F1 at most 0.015 lower; STILL BLOCKED = junction F1 more than 0.010 lower in the mean; anything else is OPEN and claims nothing. The judge's own lines compare every arm with the unlayered champion: TIE is expected for `cut` and `ends`; the lines of `v2`, `geo` and their layered arms repeat E479's and E481's comparison and say nothing about the layer. The settings are chosen on TRAIN before the start, and a form whose rule misses the TRAIN bar of the card's text gets no runs. The pattern and the rules' form were found on VAL frames: a gain here is a result on frames read before. No adoption from this card without the owner (as D222)"
}
```

Card review (`ar-critic`, cards, 2026-12-18): first look **revise**: the simpler cut-only rule was left out; the flags are logits; the rule read
snapped positions and the layer does not; three cases where the formulas were not the rule (two nodes between, both or neither link
delivered at a soft edge, the outgoing lift too weak); bars that contradicted each other; five numbers. All taken into this text. Second
look **accept**, with clarifications that are in this text and need no third look: an open node is led through once on a side (so a row
is lifted once); three wordings of the reading (guards against the arm's own network, the margin on both seeds, a form without runs);
the combined setting of task 5 and the count check's reference; the prediction rows of `geocut`; the helper scripts read their own folder.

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
| | **the same, both sides (`ends`)** | 0.71 led, 0.60 cut | **+0.044 (+0.050 / +0.039)** | +0.090 / -0.009 | +0.0003 | -0.0009 (worse seed -0.0010) | -0.65 |
| | the same, both sides, the flags ignored | | +0.040 | +0.098 / -0.024 | +0.0002 | -0.0013 | -0.83 |
| base v2 (0.5514) | every open end cut, both sides | 1.41 cut | +0.051 (+0.050 / +0.052) | +0.113 / -0.013 | +0.0004 | -0.0020 (-0.0026 / -0.0013) | -0.77 |
| | **short open ends cut, both sides (`v2cut`; task 1)** | 1.27 cut | +0.049 (+0.048 / +0.050) | +0.103 / -0.008 | +0.0002 | -0.0006 (-0.0009 / -0.0003) | -0.71 |
| | led through and cut, both sides (`v2ends`) | 0.72 led, 0.55 cut | +0.048 (+0.048 / +0.049) | +0.103 / -0.008 | +0.0002 | -0.0005 | -0.66 |
| E481.geo (0.5090) | every open end cut, both sides (task 1) | 2.20 cut | +0.069 (+0.067 / +0.071) | +0.121 / -0.014 | +0.0001 | -0.0031 (-0.0034 / -0.0027) | -1.14 |
| | **short open ends cut, both sides (`geocut`; task 1)** | 2.00 cut | +0.065 (+0.064 / +0.067) | +0.111 / -0.010 | +0.0002 | -0.0010 (-0.0013 / -0.0006) | -1.06 |
| | led through and cut, both sides (`geoends`) | 1.06 led, 0.93 cut | +0.064 (+0.063 / +0.066) | +0.109 / -0.010 | +0.0000 | -0.0009 | -0.92 |

"Every open end cut" removes long links from open ends too; the form `cut` removes short ones only. Its rule, measured in task 1 (the rows
marked so, from `probe/open_end_rules.py`, which repeats the diagnostic's two rules to the last digit), gives 0.002 to 0.006 less
junction F1 than cutting every open end and loses about a third of the lanes found that it loses. Leading through adds nothing over it
that the scorer sees:
`ends` minus `cut`, per seed on the three networks, junction F1 -0.0011 to 0.0000, lanes found 0.0000 to +0.0003, topo F1 -0.0002 to
0.0000 (TRAIN, champion: junction F1 -0.0004 / -0.0001, lanes found 0.0000 / 0.0000). The node led through lies within 1 m of the link it
replaces, so the scored graph hardly differs whether the chain runs through it or past it. What leading through changes is how many links
are touched (champion 0.71 led and 0.60 cut against 1.32 cut a frame) and the vertices per 100 m (+0.05 to +0.15 against `cut`).

E481.geo delivers about one false junction a frame more than the champion, of this kind. With the led-through rule in both, its junction F1
is +0.0117 / +0.0074 against the champion's (without: -0.0019 / -0.0189, the guard break of its record) and its topo F1 gain stays +0.014.
With the short-only cut in both: junction F1 +0.0116 / +0.0083, topo F1 +0.0135 / +0.0149, lanes found +0.0179 / +0.0153.

Ceiling from the same diagnostic: with the ground truth choosing which link stays at every false junction, topo F1 moves by +0.0084
(champion seed 0). So no clean-up of junctions can be a KEEP on the score; this layer's worth is junction F1, and question 3.

Tried before: the fork gate (E423: junction F1 +0.030 / +0.029, lanes found -0.015 / -0.012, its bar failed; E436 `fork`), which removes a
second successor by the head's type softmax; a hard gate at merges on TRAIN (E423's probes: junction F1 +0.24, topo F1 -0.026). This
diagnostic gives the same picture for a gate by the flags (junction F1 +0.084 to +0.088, lanes found -0.008 to -0.009, at the guard's
limit): a gate must choose which link stays, and chooses wrongly often enough. The layer here touches a link only where the link's own
geometry says what it is (an open end beside a chain), so it has nothing to choose; the flag gate is not part of this card. No layer
against open ends is in the ledger (E399, E420, E423, E425, E430, E437, E480 are other steps).

## The layer
`open_ends(logp, cand, pnone, chord, pos, flags, cfg)` in `net/model/jtoken.py`, in the forward after `close_gaps` and before `fork_gate`;
no parameter, differentiable, off unless a network's args hold the key `open_ends`. With P the probability of a pair in its class, t the
class threshold, k the soft "kept" of a node and q = sigmoid((P - t) / sigma) x k_i x k_j the soft "delivered" strength of a link, all as
in `close_gaps`, and phi = the sigmoid of a flag's logit (the head's input `flags` holds logits; the dumps hold their probabilities,
which the rules read):

- a node HAS A PREDECESSOR by in(u) = the largest q(k, u), HAS A SUCCESSOR by out(u) = the largest q(u, n);
- a node is MARKED as a merge by M(j) = the largest of mu(j), of q(n, j) x mu(n) and of q(j, n) x mu(n) over its neighbours n, with
  mu = sigmoid((phi_merge - flag) / sigma); S(i) likewise with the split flag.

**Incoming side**, at every node j, over its m strongest incoming links:
- the link a -> j is an OPEN END by e(a, j) = q(a, j) x [chord(a, j) <= 8 m] x (1 - in(a)) x (1 - M(j));
- the link i -> j GOES ON by w(i, j) = q(i, j) x in(i);
- the open end lies BESIDE A CHAIN by x(a, j) = e(a, j) x the largest w(i, j) over the other links into j.

Form `cut` (`lead` 0): p'(a -> j) = p x (1 - x); the removed mass goes to the none slot of a's row. Nothing else.

Form `ends` (`lead` 1) adds:
- a LIES BETWEEN i and j by beta(i, a, j) = [chord(i, j) <= 8 m] x [the gate holds the pair (i, a)] x [the link i -> j is at least 0.1 m
  long] x sigmoid((f - lo) / sigma_frac) x sigmoid((hi - f) / sigma_frac) x sigmoid((side - s) / sigma_side); f = how far along i -> j
  the node a lies, as a share of the link's length, s = its distance from the link's line in m;
- rho(i, a, j) = e(a, j) x w(i, j) x beta(i, a, j);
- THE PAIRING (hard): a is led through i -> j only when a has the largest rho among the open ends at j for this link and the triple has
  the largest rho of all triples of the open node a in the frame. So an open node is led through once on a side, as in the rule, and its
  open ends at other nodes are cut. The share is r = sigmoid((rho - 0.5) / sigma) for a paired triple, else 0;
- in the row of i the mass r x p(i -> j) moves from j to a (the chain then runs i -> a -> j);
- in the row of a, p'(a -> j) = p x (1 - x x (1 - r)): an open end that is not led through is cut.

**Outgoing side**, on the result, the mirror at every node i over its m strongest outgoing links: an open end is
e'(i, b) = q(i, b) x [chord <= 8 m] x (1 - out(b)) x (1 - S(i)), a link goes on by w'(i, j) = q(i, j) x out(j), x'(i, b) = e' x the
largest w'(i, j) over the other links from i. Form `cut`: p'(i -> b) = p x (1 - x'), to the none slot of i's row. Form `ends`: beta with
the gate on the pair (b, j), the pairing (an open node b is led through once, so its row is lifted once) and r as above; in the row of i, p'(i -> j) = p x (1 - r) and p'(i -> b) = p x (1 - x' x (1 - r)),
the removed mass to its none slot; the row of b is scaled by 1 - L with L = the smaller of r x P(i -> j) and `GAP_ROOM`, and L is added to
the pair b -> j, so that b -> j is delivered wherever i -> j was and r is near 1.

All shares of a side are computed from that side's input; on a row the moves come first, then the cuts. Every row stays a probability
distribution.

| setting | value | where it is from |
|---|---|---|
| `t_short`, `t_long`, `keep` | 0.3, 0.2, 0.6 | the read-out's thresholds (R7), as in the two delivered layers |
| `sigma` | 0.01 | `close_gaps`; also the width of the flag's gate and of the share r |
| `m` | 8 | `skip_suppress` |
| `lead` | 0 (`cut`), 1 (`ends`) | |
| `flag` | 0.5 | the rules' value; chosen on TRAIN before the start (task 5) |
| `lo`, `hi` | 0.15, 0.85 | form `ends` only; the rule's values; chosen on TRAIN (task 5) |
| `side` | 1.0 m | form `ends` only; the rule's value; chosen on TRAIN (task 5) |
| `sigma_frac`, `sigma_side` | 0.02, 0.05 m | form `ends` only; set by hand here, no data behind them, never varied |

Where the layer is not the rule that was measured, known before the code:
1. **Positions.** The rules read the dumps' positions, which are the delivered ones (after the output snap onto the pixel map,
   `LaneNet.delivered`); the layer reads the tokens unmoved, as the head does. So the settings are chosen with the coded layer (task 5).
2. The rules acted on the read-out's graph, the layer acts on the wiring before it (the same three thresholds).
3. The led-through rule went through the open ends of a node one after the other: a node led through counted as a predecessor for the
   next. The layer is one pass: of two open nodes between the ends of one link one is led through, the other is cut.
4. Leading through needs a pair the gate holds; the rule did not ask. Otherwise the open end is cut.
5. Each node sees its 8 strongest links of a side.
6. The rule tested "between" on the going link nearest to the open node; the layer pairs by the largest rho.
7. Soft edges. With rho within about 0.03 of 0.5 both i -> a and i -> j, or neither, can be above the threshold; with x near 0.5 an open
   end stays or goes by its remaining mass; the same holds where a q is within about 0.03 of its threshold. Counted in tasks 5 and 6.
8. The cut-only rule that was measured cut long open ends too; the form `cut` cuts short ones only (task 1 measures that rule).

## Arms and imported networks
Nine arms, two seeds, 18 runs of predict and evaluate. `champ`, `v2`, `geo` import the stored networks as they are (as E472, E488).
`<runs root>/lane_center/e490_cut_s{0,1}`, `e490_ends_s{0,1}`, `e490_v2cut_s{0,1}`, `e490_v2ends_s{0,1}`, `e490_geocut_s{0,1}`,
`e490_geoends_s{0,1}`: the source network's `model.pt` with the one key `open_ends` added to its args, every tensor equal to the source's
(asserted by the writing script; `import.json` with both sha256 in each folder; the hashes go into this card before the start).

## Prediction (VAL, per seed, the layered arm against its own network)
| pair | junction F1 | the rule gave (seed 0 / 1) | topo F1 | lanes found |
|---|---|---|---|---|
| `cut` - `champ` | +0.036 | +0.050 / +0.039 | 0.000 +- 0.001 | -0.001 |
| `ends` - `champ` | +0.035 | +0.050 / +0.039 | 0.000 +- 0.001 | -0.001 |
| `v2cut` - `v2` | +0.040 | +0.048 / +0.050 | 0.000 +- 0.001 | -0.001 |
| `v2ends` - `v2` | +0.040 | +0.048 / +0.049 | 0.000 +- 0.001 | -0.001 |
| `geoends` - `geo` | +0.055 | +0.063 / +0.066 | 0.000 +- 0.001 | -0.001 |
| `geoends` - `ends` | +0.010 | +0.012 / +0.007 | +0.014 | +0.016 |
| `geocut` - `geo` | +0.056 | +0.064 / +0.067 | 0.000 +- 0.001 | -0.001 |
| `geocut` - `cut` | +0.010 | +0.012 / +0.008 | +0.014 | +0.017 |

The layer is predicted about 0.009 below its rule (the differences above); task 6 allows 0.010. Junction precision rises by 0.07 or more,
recall falls by about 0.01, vertices per 100 m fall by about 0.5. Refuted: the reading FAILS of the card's note. Task 1 measured the rule
of `cut` (2026-12-19): the three `cut` rows are now its VAL number minus 0.009, their lanes found its own (-0.0006 to -0.0011, where
the row held -0.002 from the rule that cut long open ends too); `geocut` - `cut` keeps +0.010, the rule's difference, as both arms carry
the same layer.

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
- From the dumps of a layered arm and its own network: links led through and links cut a frame, between 0.5 and 1.5 times the rule's on
  VAL (`ends`: champion 0.71 and 0.60, base v2 0.72 and 0.55, E481.geo 1.06 and 0.93; `cut`, task 1: champion 1.32, base v2 1.27,
  E481.geo 2.00 cut; after task 5 replaced a
  value, the rule's VAL counts at the chosen values, from task 1's script). Outside: the layer is not the rule that was measured, and the
  conclusion says so before anything else.
- Counted per layered arm: open ends cut because the gate did not hold the pair (difference 4), second nodes between (3), links at a soft
  edge (7).

## What this card cannot show
- **Fresh frames.** The pattern was found and the rules' form written on VAL frames. The TRAIN bar (task 3) is the one test of the form on
  frames not read for it, and those are frames the networks were trained on. A number on frames that neither were read nor trained on is
  a TEST evaluation, which only a decision of the owner opens (hard rule 1); this card does not ask.
- **A KEEP.** The score cannot move by the band. What to do with a candidate is the owner's decision, as D222 was.
- **Whether the head can learn it.** The layer is a fixed rule the training never runs (R1). The trained alternative is a card of its own
  after this one: a likelihood that asks for the nearest accepted successor, so that a chain cannot jump over a node, and a none label that
  counts fully at a node without a true node; one training of 3 to 3.5 h a seed. This card says what such a training could gain at most
  at the junctions, and gives it its control.
- **The missed junctions** (recall 0.57 to 0.59: 29 to 33 % of them have every arm delivered and not joined) are not touched.
- **E489.** Its arm `step` holds the close-token step in the forward on base v2; whether the layer lifts it is a card after E489's verdict.

## Design delta
- R1: one more fixed soft layer on the wiring, no parameter, not learned. Hard choices inside the forward, which R1 allows on the output
  only: each node's 8 strongest links of a side (`skip_suppress` has this for outgoing links; for incoming links it is new) and, in the
  form `ends`, the pairing (two largest-of choices). New against the delivered layers: the layer reads the node head's merge and split
  flags, so the delivered wiring depends differentiably on them. D222 adopted two such layers on the owner's word against the agent's
  recommendation; whether a third satisfies R1 is again the owner's call at an adoption.
- R7: the read-out's three thresholds inside one more layer. New hand-set values: form `cut` one (`flag`); form `ends` six (`flag`, `lo`,
  `hi`, `side`, chosen on TRAIN; `sigma_frac`, `sigma_side`, set by hand) and the level 0.5 of the share r.
- R3: the layer's time a frame; one more step in the delivery. The simple form wins inside the margin of the reading.
`DESIGN.md` changes only at an adoption.

## Plan
**Before the start**, in this order (scratch in `<runs root>/lane_center/_scratch/E490/`; each job on the GPU or with much memory is told
to the chats that use the machine before it starts):
1. The rules as one script that reads a TRAIN or a VAL dump (the diagnostic's read VAL only), with the rule of the form `cut`: short open
   ends cut, nothing led through. Its VAL numbers on the six stored dumps go into the table of "Why" and into the prediction; they are a
   diagnostic on frames read before, and nothing is chosen from them.
2. TRAIN dumps of the six source networks, all 873 frames of the TRAIN sample (`jtoken_eval dump --split train --live --every 1`; about
   2 GB of the GPU, minutes each).
3. **The TRAIN bar**, written here before any TRAIN number of these rules exists: each rule at the values of the table above on the
   champion's two TRAIN dumps, against the network's own delivery. A form goes on when on each seed junction F1 is at least 0.020 higher
   and lanes found at most 0.003 and topo F1 at most 0.002 lower. A form that misses gets no code and no runs; when both miss, the card is
   not started and its conclusion says that the pattern did not carry to frames not read for it. The numbers go into this card.
4. **Code** (`ar-coder`, in this worktree, branch `lane/open-ends`; the model code is shared: `ar-critic` in mode code before the start):
   - `net/model/jtoken.py`: `open_ends` and its settings under a name of their own; the sets `soft_output` and `skipgap` stay as they are,
     so no stored network and not D222's delivery changes. `JTokenHead(ends=None)`; `lane_net.build_head` reads `args.get("open_ends")`.
     No new file (the drawing `training/architecture.json` stays).
   - `net/model/lane_replay.py`: the replayed forward carries the layer, or refuses a head that has it by name; no silent eager path.
   - Tests, each failing without the code and each with its mutant. Hand-built wirings, read out at the thresholds: (1) an open end
     beside a chain, form `cut`: its link is gone, the chain unchanged; (2) form `ends`, an open node between the ends of a chain link:
     i -> a -> j and no link i -> j; (3) form `ends`, an open end not between: cut; (4) a merge flag at j, and one link away: unchanged;
     (5) the open end's source has a predecessor: unchanged; (6) a long link in the place of either: unchanged; (7) the pair (i, a)
     outside the gate: cut, not led through; (8) two open nodes between the ends of one link: one led through, one cut, no merge left;
     (9) to (13) the mirrors of (1) to (5), and the lifted pair b -> j delivered from P(b -> j) = 0.01; (14) a sweep of rho, of x and of a
     link's P across their soft edges: the read-out never holds both i -> a and i -> j outside the band named in difference 7, and its
     width is asserted; (15) every row sums to 1 and no none slot empties; (16) a finite, non-zero gradient at the logits of the moved and
     the cut pairs and at the flag logits; (17) the sigmoid of the head's `flags` at the two columns the layer reads equals the merge and
     split columns of the dumps' `flags_p`; (18) a link of length 0; (19) without the key the forward is bit for bit today's; (20) an
     open node that is an open end at two nodes, and one behind two sources: led through once, its other open end cut, the lifted row
     sums to 1 and its lifted pair is delivered.
   - `research tests lane_center --all` (the mutants of the tree run again after a change of `jtoken.py`: 1.5 to 2 h and 10 GB or more of
     memory, never beside a training); `research anchor lane_center E477.forkall_s0` and `_s1`.
5. **The settings, with the coded layer** on the champion's two TRAIN networks (all 873 frames, the layer's read-out scored): one value
   at a time around the table's: `flag` 0.3 / 0.5 / 0.7 for both forms; (`lo`, `hi`) (0.10, 0.90) / (0.15, 0.85) / (0.25, 0.75) and `side`
   0.5 / 1.0 / 1.5 m for `ends`. Another value replaces the table's only when on both seeds lanes found stay within 0.003 and topo F1
   within 0.002 of the network's own delivery and the mean junction F1 is more than 0.005 above that of the table's value on the same
   frames. When the table's value is itself outside those limits, the value inside them with the highest mean junction F1 is taken; when
   none is inside, the form gets no runs. When more than one value of `ends` would be replaced, the combined setting is scored and must
   pass the same test against the table's setting; otherwise only the replacement with the larger gain is made. One setting per form
   for all its arms. The table of the runs goes into this card.
6. **The coded layer against its rule** on the six TRAIN dumps at the table's values: junction F1 within 0.010 and lanes found within
   0.002 of the rule's on each network; links led through and cut a frame between 0.5 and 1.5 times the rule's; the cases of the
   differences 3, 4 and 7 counted. A larger difference is explained in this card before the start and never tuned away on VAL.
7. The twelve imports written and their hashes in this card.
8. `research check lane_center E490` clean, the card critic's accept recorded above.

**Runs:** 18 x (predict, evaluate), 3 to 6 minutes each (E472, E488), one at a time on a machine that is otherwise idle: about 1.5 h, the
GPU at 2 GB. No training. TEST is not touched.

**Cost before the start:** the coding step; the full tests (above); the TRAIN dumps (minutes); tasks 5 and 6, about 30 layered read-outs
of 873 TRAIN frames, each a live dump on the GPU (the stored dumps keep only candidates above 0.05) and a scoring on the CPU: about 1.5 h,
one after the other, told to the other chats like every GPU job; the rule script on twelve dumps (CPU, about 10 minutes each at low
priority).

## Tasks 1 to 3 (done 2026-12-19, on the owner's word "rebase first, then run train bar")
The branch was first rebased onto `main` 0414fedf (D233's fence). Everything below ran through `research py` from this worktree, inside the
fence, with its outputs in `<runs root>/lane_center/_scratch/E490/` (the twelve result files copied to `probe/out/`). The other three chats
on the machine were told before the GPU job; none had anything running.

- **Task 1.** `probe/open_end_rules.py` reads a TRAIN or VAL live dump and scores three rules against the network's own delivery:
  `cut_all` (every open end beside a chain, both sides: the diagnostic's `stubs_both`), `cut` (short ones only: the form `cut`) and `ends`
  (the diagnostic's `reroute_stubs_both`). On the six stored VAL dumps its base numbers equal the records on the eight graph numbers, and
  `cut_all` and `ends` equal the diagnostic's stored outputs to the last digit (numbers, bootstrap intervals and counts; E481.geo had no
  `stubs_both`, so there `cut_all` is new). Its VAL numbers are in the table of "Why" and in the prediction.
- **Task 2.** TRAIN live dumps of the six source networks, all 873 frames of the TRAIN sample (212 scenes):
  `runs/lane_center/<run>/token_train_live.pkl`, 93 to 105 s each on the GPU, 07:58 to 08:08.
- **Task 3, the TRAIN bar.** The champion, each rule at the table's values against its own delivery on TRAIN (base junction F1 0.716 /
  0.726, topo F1 0.864 / 0.868, lanes found 0.904 / 0.905: frames the networks were trained on). The bar, per seed: junction F1 at least
  +0.020, lanes found at least -0.003, topo F1 at least -0.002.

| form | seed | links a frame | junction F1 [95 %, scenes] | precision / recall | topo F1 | lanes found | F1@1.0 | dup_frac | vertices per 100 m | bar |
|---|---|---|---|---|---|---|---|---|---|---|
| `cut` | 0 | 1.50 cut | +0.057 [+0.050, +0.065] | +0.116 / -0.0035 | +0.0003 | -0.0007 | +0.0001 | -0.0003 | -0.74 | passes |
| `cut` | 1 | 1.22 cut | +0.046 [+0.039, +0.054] | +0.095 / -0.0029 | +0.0003 | -0.00045 | +0.0001 | -0.0006 | -0.60 | passes |
| `ends` | 0 | 0.99 led, 0.51 cut | +0.057 [+0.050, +0.064] | +0.115 / -0.0034 | +0.0002 | -0.0006 | +0.0001 | -0.0003 | -0.65 | passes |
| `ends` | 1 | 0.75 led, 0.47 cut | +0.046 [+0.039, +0.054] | +0.095 / -0.0026 | +0.0002 | -0.0004 | +0.0001 | -0.0006 | -0.55 | passes |

Both forms go on to task 4 (the coding step, the owner's word). The pattern carries to frames not read for it at about the size seen on
VAL (champion, `cut`: +0.057 / +0.046 on TRAIN, +0.050 / +0.039 on VAL), with a smaller loss of recall (-0.003 against -0.009).

The other four networks' TRAIN dumps, the same rules (the reference of task 6; not part of the bar):

| network | seed | `cut`: cut a frame, junction F1, topo F1, lanes found | `ends`: led / cut a frame, junction F1, topo F1, lanes found |
|---|---|---|---|
| base v2 | 0 | 1.41, +0.054, +0.0002, -0.0007 | 0.87 / 0.54, +0.054, -0.0000, -0.0007 |
| base v2 | 1 | 1.57, +0.064, +0.0004, -0.0003 | 1.04 / 0.53, +0.063, +0.0002, -0.0003 |
| E481.geo | 0 | 1.68, +0.061, +0.0001, -0.0008 | 0.99 / 0.69, +0.061, -0.0001, -0.0008 |
| E481.geo | 1 | 1.63, +0.063, +0.0001, -0.0009 | 0.96 / 0.67, +0.062, -0.0002, -0.0008 |

**Open for the owner.** On VAL and on TRAIN, on every network and seed, `ends` scores as `cut` does within 0.0011 of junction F1 and
0.0003 of lanes found. By the card's reading `ends` becomes the candidate only by +0.002 lanes found or +0.010 junction F1 over `cut` on
both seeds; on the rules it is 0.0000 to +0.0003 and -0.0011 to 0.0000. `cut` is the much smaller layer: no pairing, no gate, no lift,
one hand-set value against seven, and about half of the tests of task 4. The agent's recommendation: code and run only `cut` (arms
`champ`, `cut`, `v2`, `v2cut`, `geo`, `geocut`: 12 runs). That changes the json block (a third look of the card critic) and is the
owner's call; until then the card stays as accepted.

## Conclusion
None yet.
