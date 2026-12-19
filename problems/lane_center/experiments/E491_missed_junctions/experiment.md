# E491 the flag-led second link at the delivery: a marked split or merge with one delivered link gets its missing arm

The card is the json block below: `research check lane_center E491` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Written on the owner's word** in the chat "Experiment III Bottom-up detection algorithm" on 2026-12-19: "Write the card", the answer to
"Write E491's card for the second link as a layer, like E490?", after the diagnostic and the probe below, which answered the owner's "Can
you create bottom up and potentially use position uncertainty and split and merges to generate the graph? Any way to not exclude the
intersection areas? look why junctions are missing and whether corresponding lane markings would be visible". The overlap test was chosen
on TRAIN for this card and committed (19a779bf) before its one VAL read. **Not coded, not started:** the coding step (task 1) is the owner's
word, as E490's "Only the cut" was; the start is the owner's word.

```json card
{
 "id": "E491",
 "title": "the flag-led second link at the delivery: a marked split or merge with one delivered link gets its missing arm",
 "question": "on VAL, at the delivery of stored networks (no training), each with E490's cut: (1) does a fixed soft layer that delivers a second link at a node the node head marks as a split (merge) where the wiring delivers one link on that side (the most probable undelivered candidate of probability 0.05 or more whose far node lies more than 2 m from the node's way on, that makes no merge (split) the head does not mark, and whose curve does not run along the delivered curves at its own two ends) raise junction F1 of the champion with the cut (E490 `cut`) by at least 0.025 on each seed while topo F1 rises by at least 0.003, lanes found by at least 0.008, F1@1.0 falls by at most 0.003 and dup_frac rises by at most 0.008? (2) the same on base v2 with the cut (E490 `v2cut`)? (3) the same on E481.geo with the cut (E490 `geocut`)? (4) against the unlayered champion, does each layered arm keep the problem's guards, dup_frac above all?",
 "hypothesis": "the networks miss 41 to 43 % of the true junctions, 58 % of the missed are splits, and the misses are no matter of what the cameras see or of paint (seen and painted as often at hits as at misses) nor of the labels (a node within 3 m for 99.9 %, two or more links on the side for 85 %): at the kept node nearest a missed junction the node head's split or merge flag is 0.5 or more at 59 %, 93 % deliver exactly one link on the junction's side, and the missing arm is a long link through the crossing whose probability stays below the read-out's threshold. As a hard rule on the stored dumps (no ground truth in it; lo 0.05, div 2 m and the overlap test at 0.7 against the curves at the candidate's two ends, all chosen on TRAIN), on top of E490's cut, the second link gave on VAL junction F1 +0.060 / +0.062 (champion), +0.055 / +0.046 (base v2), +0.043 / +0.057 (E481.geo), topo F1 +0.006 to +0.009, lanes found +0.016 to +0.021, junction precision kept (-0.005 to +0.015), recall +0.10 to +0.13, dup_frac +0.004 to +0.0075, vertices per 100 m +0.5, heading +0.4 to +0.7 degrees; on TRAIN, frames the networks were trained on, junction F1 +0.035 to +0.060. A soft layer in the forward keeps most of it, about 0.008 less junction F1 than the rule; against the unlayered champion the champion's layered arm is a TIE on the score (topo F1 +0.008), the arms of base v2 and E481.geo KEEP as their cut arms did",
 "prediction": 0.008,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "arms": {
  "champ": {"set": {"import_weights": "runs/E477.forkall_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "the control: the champion's networks byte for byte, predicted and scored again on this code"},
  "cut": {"set": {"import_weights": "runs/e490_cut_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E490's import, the champion's weights with `open_ends`: the reference of `cutlink`"},
  "cutlink": {"set": {"import_weights": "runs/e491_cutlink_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E490's `cut` import with `second_links` added to its args"},
  "v2cut": {"set": {"import_weights": "runs/e490_v2cut_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E490's import, base v2's weights with `open_ends`: the reference of `v2cutlink`"},
  "v2cutlink": {"set": {"import_weights": "runs/e491_v2cutlink_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E490's `v2cut` import with `second_links` added"},
  "geocut": {"set": {"import_weights": "runs/e490_geocut_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E490's import, E481.geo's weights with `open_ends`: the reference of `geocutlink`"},
  "geocutlink": {"set": {"import_weights": "runs/e491_geocutlink_s{seed}", "gpu_mb": {"predict": 2000}}, "note": "E490's `geocut` import with `second_links` added"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [],
 "note": "No training: predict and evaluate of stored networks. READING, written before the numbers, from the runs' records. The layer is read against its own network with the cut (`cutlink` against `cut`, `v2cutlink` against `v2cut`, `geocutlink` against `geocut`): WORKS = on each seed junction F1 at least 0.025 higher AND topo F1 at least 0.003 higher AND lanes found at least 0.008 higher AND F1@1.0 at most 0.003 lower AND dup_frac at most 0.008 higher AND vertices per 100 m at most 0.8 higher; FAILS = junction F1 less than 0.015 higher on a seed, or topo F1 lower on a seed, or one of the problem's guards broken against its own network; anything else is WEAKER THAN THE RULE. QUESTIONS 1 to 3 are the readings of `cutlink`, `v2cutlink`, `geocutlink`. QUESTION 4 is read from the judge's own lines against `champ`: KEEPS THE GUARDS = no guard broken. Expected there: `cutlink` TIE (topo F1 +0.008 against the band 0.01), `v2cut`, `v2cutlink`, `geocut`, `geocutlink` KEEP (as in E490); the guard at risk is dup_frac (at most 0.01 above the champion): by the rule +0.007 for `cutlink`, +0.001 for `v2cutlink`, +0.009 for `geocutlink`. Time a frame: each layered arm at most 1.0 ms above its cut network (the bar B5 of `tools/take_over.py`), read only when the runs were alone on the machine, one at a time; otherwise it is said to be not measured. The layer's settings were chosen on TRAIN before the start; the pattern and the rule's form were found on VAL frames, and the chosen rule was read once on VAL: a gain here is a result on frames read before. No adoption from this card without the owner (as D222)"
}
```

Card review (`ar-critic`, cards): not yet.

## Why
The diagnostic and the probe below ("Diagnostic", "Probe", "Where the added links duplicate"; scratch, no record; the scripts and their
outputs in `probe/`), on the stored dumps of the champion (`E477.forkall_s0`, `_s1`), base v2 (`E479.a_s0`, `_s1`), E481.geo and E490's
layered networks; every base number equals the runs' records (the scripts check it).

- **Why junctions are missed.** Recall 0.57 to 0.59 (5.4 true junctions a frame, 2.2 to 2.3 missed); 58 % of the missed are splits (splits
  0.46 to 0.50 recall, merges 0.65 to 0.68). Nearly every scored junction is the joint of a lane and the connectors of a crossing, and the
  missing arm is a long link through it (91 % / 100 % of the arm-missing causes). Not seeing and not paint: the junction's surroundings are
  seen (0.69 / 0.67) and painted (0.81 / 0.86) about as often at the missed as at the found, and recall does not fall where less is seen.
  Not the labels: the node table has a node within 3 m of 99.9 % of the missed, two or more links on the side for 85 %.
- **The head half says it.** At the kept node nearest a missed junction the split or merge flag is 0.5 or more at 59 % (found: 94 %), 93 %
  deliver exactly one link on the junction's side, 39 % have a candidate of 0.05 or more on that side (most of them 0.05 to 0.2).
- **A hard rule on the dumps** (`probe/second_link.py`, its docstring): at a kept node marked split (flag 0.5 or more at it or one delivered
  link away) that delivers one outgoing link, the most probable undelivered candidate of p >= 0.05 whose far node lies more than 2 m from
  the node's delivered way on, that makes no merge the head does not mark, and whose curve does not run along the delivered curves at its
  two ends (beyond 4 m from both ends, more than 70 % of its points within 1 m of them) is delivered as well; the mirror at a marked merge.
  `lo` and `div` were chosen on TRAIN (section "Probe"), the overlap form and `ov` on TRAIN (section "Where the added links duplicate").
  On VAL, read once with the chosen form, against the network's own delivery with E490's cut (a - b, interval of the paired scene bootstrap,
  300 draws; `probe/out/E490.*_val_overlap_f0.5_lo0.05_d2.0_ov0.7_ends2.json`):

| network with the cut | links added a frame | topo F1 | junction F1 | junction P / R | F1@1.0 | lanes found | dup_frac | vertices / 100 m | heading (deg) |
|---|---|---|---|---|---|---|---|---|---|
| champion s0 | 1.01 | +0.0079 [+0.0049, +0.0106] | +0.0598 [+0.0382, +0.0766] | +0.0042 / +0.1237 | +0.0069 | +0.0197 | +0.0074 | +0.53 | +0.66 |
| champion s1 | 0.98 | +0.0092 [+0.0056, +0.0128] | +0.0618 [+0.0452, +0.0773] | +0.0072 / +0.1254 | +0.0063 | +0.0208 | +0.0075 | +0.54 | +0.71 |
| base v2 s0 | 0.75 | +0.0082 [+0.0052, +0.0108] | +0.0546 [+0.0380, +0.0679] | +0.0029 / +0.1060 | +0.0054 | +0.0172 | +0.0045 | +0.48 | +0.49 |
| base v2 s1 | 0.74 | +0.0077 [+0.0041, +0.0105] | +0.0457 [+0.0295, +0.0611] | -0.0052 / +0.0989 | +0.0048 | +0.0163 | +0.0038 | +0.49 | +0.41 |
| E481.geo s0 | 0.94 | +0.0069 [+0.0032, +0.0101] | +0.0426 [+0.0248, +0.0588] | -0.0005 / +0.1079 | +0.0057 | +0.0185 | +0.0075 | +0.49 | +0.60 |
| E481.geo s1 | 0.86 | +0.0063 [+0.0030, +0.0092] | +0.0569 [+0.0343, +0.0789] | +0.0145 / +0.1164 | +0.0050 | +0.0163 | +0.0071 | +0.50 | +0.54 |

  Against the unlayered champion (topo F1 0.7841 / 0.7807, junction F1 0.5149 / 0.5240, dup_frac 0.0120 / 0.0113, vertices 13.68 / 13.32 a
  100 m), with the cut and the link: champion topo F1 0.7925 / 0.7901, junction F1 0.6247 / 0.6255, dup_frac 0.0188 / 0.0186 (+0.0068 /
  +0.0073), vertices -0.26 / -0.11; base v2 0.8103 / 0.8097, 0.6522 / 0.6497, 0.0127 / 0.0125 (+0.0007 / +0.0012), -0.89 / -0.48; E481.geo
  0.8051 / 0.8022, 0.6191 / 0.6289, 0.0209 / 0.0197 (+0.0089 / +0.0084), +0.01 / +0.08. Without the overlap test (section "Probe") the
  duplicates were +0.0094 / +0.0108 above the champion's for the champion and +0.0120 / +0.0123 for E481.geo (the guard broken), and junction
  F1 and topo F1 were a little lower on every network.
- **TRAIN** (the dumps of E490's trial networks, the champion and base v2 with the cut, 873 frames, frames the networks were trained on):
  the chosen form junction F1 +0.0600 / +0.0549 / +0.0402 / +0.0354, topo F1 +0.0136 / +0.0128 / +0.0104 / +0.0102, dup_frac +0.0041 /
  +0.0043 / +0.0028 / +0.0033.
- **It is the mirror of E490's cut.** The cut removes links at nodes the head does NOT mark (junction precision up, recall -0.01), the second
  link adds them where it DOES mark (recall +0.10 to +0.13, precision kept). Tried before, none of which adds a second arm: `close_gaps`
  (E420) lifts an OPEN pair, one that no other delivered link leaves or reaches, so never a second successor; the fork gate (E423) removes
  second successors by the head's type softmax; the cut (E490); the positions (E424). Nodes inside the crossings, the other way to the
  missing arms, are the owner's decision on the node table (section "Not excluding the crossings").

## The layer
`second_links(logp, cand, pnone, chord, flags, pos, dirv, scale, cfg)` in `net/model/jtoken.py` (its settings `LINK_KEYS`: sigma, sigma_lo,
sigma_d, sigma_ov, gamma, flag, lo, div, ov, margin, t_short, t_long, keep), in the forward after `open_ends` and before `fork_gate` (off
in every arm); no parameter, nothing learned, off unless a network's args hold the key `second_links`. When it is on, the head's handle
scales (`scale`) are computed before the layers: they read no wiring, so their values do not change. With P the probability of a pair in its
class, t the class threshold, k the soft "kept" of a node and q = sigmoid((P - t) / sigma) x k_i x k_j the soft "delivered" strength of a
link, all as in `close_gaps`, phi the sigmoid of a flag's logit and S, M the split and merge marks of `_marked` (E490: the flag at the node
or one delivered link away), all read from the wiring as it enters the layer (after the cut), and pos, dirv the head's input positions and
headings:

**Split side**, at a node t and a candidate t -> j:
- ONE LINK: o(t) = q1(t) x (1 - q2(t)), q1 and q2 the largest and the second largest q(t, n) over all n;
- ELIGIBLE: e(t, j) = sigmoid((P - lo) / sigma_lo) x k_t x k_j x [the pair in the gate] x (1 - q(t, j));
- NO UNMARKED MERGE: u(t, j) = max(1 - the largest q(i, j) over i != t, M(j));
- DIVERGES: t's way on is v_0 = t, v_(h+1) = the node n with the largest P(v_h, n) q(v_h, n), with the weight W_h = q(v_0, v_1) ... q(v_(h-1),
  v_h); its segment h (v_(h-1) -> v_h, h = 1 .. `LINK_HOPS` 32) counts while the segments before it are shorter than `WAY_ON` 30 m in all;
  d(t, j) = 1 - the largest W_h x sigmoid((div - dist(pos_j, segment h)) / sigma_d) over the counted segments;
- NO OVERLAP: the candidate's curve is the read-out's Hermite curve from (pos_t, dirv_t) to (pos_j, dirv_j), its handles a, b times the chord
  (the head's scales for a long pair, 1/3 for a short one, as `lane_readout.cand_of`), at `LINK_PTS` 32 points; its FAR points lie more than
  `TRIM` 4 m from both ends. The END LINKS are t's two strongest outgoing links (t, n) and, for each, n's two strongest outgoing links, and
  j's two strongest incoming links (i, j) and, for each, i's two strongest incoming links: 12 links, weighted by their q (the outer ones by
  their q times that of the inner link), each the polyline of its own Hermite curve at `LINK_EPTS` 16 points. near(x) = the largest weight
  x sigmoid((`OV_R` 1 m - dist(x, polyline)) / sigma_d) over the end links; s(t, j) = the mean of near over the far points (0 without far
  points); v(t, j) = sigmoid((ov - s) / sigma_ov);
- BEST: m = P x e x u x d x v and b(t, j) = (m / the largest m of t's tested candidates)^gamma;
- w_s(t, j) = o(t) x S(t) x e x u x d x v x b.

**Merge side**, the mirror at a node t and a candidate i -> t: o'(t) over t's incoming q, the mark M(t), u'(i, t) = max(1 - the largest q(i,
n) over n != t, S(i)), t's way back (the strongest delivered predecessors), as end links t's two strongest incoming links and their sources'
two strongest incoming links and i's two strongest outgoing links and their targets' two strongest outgoing links, BEST over t's tested
sources: w_m(i, t).

**Tested pairs.** On each side the `LINK_ROWS` 64 nodes of the largest o(t) x S(t) x k_t (merge: o'(t) x M(t) x k_t), and of each node the
`LINK_TOP` 8 candidates of the largest P x e x u; every other pair has w 0. These are hard indices, as the skip layer's 8 strongest links
(D222), as are the way on's successors and the two strongest links of an end; between their changes the output is smooth.

**The lift.** w = 1 - (1 - w_s)(1 - w_m) for every pair (a pair both sides choose is lifted once). The pair's lift is Delta = w x (t + margin -
P)+ in its class row (source, class). The row makes room from x_e = (1 - w_e) x [(1 - q_e) p_e + q_e (p_e - t_e - margin)+] of each of its
pairs and x = p_none of its none slot: with X their sum and L the sum of the lifts, the lifts are scaled to L' = min(L, `LINK_ROOM` 0.5 x X)
and every entry gives L' x_e / X. So every row stays a probability distribution, no entry gives more than half its room, a delivered link of
the row keeps at least t + margin, at least half of the none slot stays, and at w = 1 a lifted pair reaches t + margin when the room
suffices (its own room is 0).

| setting | value | where it is from |
|---|---|---|
| `t_short`, `t_long`, `keep` | 0.3, 0.2, 0.6 | the read-out's thresholds (R7), as in the delivered layers and E490 |
| `sigma`, `sigma_lo`, `gamma` | 0.01, 0.01, 16 | `close_gaps`; sigma is also the width of the flag's mark |
| `flag` | 0.5 | E490 and the probe |
| `lo`, `div` | 0.05, 2.0 m | the probe, TRAIN (section "Probe"); 0.05 is the dumps' floor, so the floor bound the choice |
| `ov` | 0.7 | TRAIN (section "Where the added links duplicate") |
| `margin` | 0.03 | 3 sigma: a lifted pair's q is 0.95 |
| `sigma_d` | 0.1 m | the width of the two distance tests |
| `sigma_ov` | 0.02 | the width of the share test (one of 20 far points moves the share by 0.05) |

Where the layer is not the rule that was measured, known before the code:
1. **Soft edges**, as E490's: where a P, a p_none, a flag, a distance or a share lies near its threshold the link is lifted in part. Counted
   in task 3 as links at a soft edge (E490's definition, with "lifted" for "cut").
2. **Positions and headings.** The layer reads the head's input positions and headings (the tokens unmoved); the rule read the delivered
   ones (moved by the output snap; headings blended with the chords of the short links, `qsnap.chord_blend`). They enter the divergence
   test, the overlap test and the curves. Inside task 3's numbers.
3. **Sampling.** 32 points a candidate curve (the rule: every 0.5 m) and the end links as 16-point polylines (the rule: their points every
   0.25 m, the nearest point).
4. **Caps.** 64 nodes a side, 8 candidates a node, two links an end and a ring; the rule has none. Counted in task 3: nodes of o S k (o' M k)
   above 0.5 outside the 64; additions of the rule whose candidate is not among its node's 8; ends with more than two delivered links.
5. **The room.** The rule adds a link and changes no other probability; the layer's lift comes out of its row. Counted in task 3: pairs
   with w above 0.9 that stay below t; links of the source's delivery that the layered network loses.
6. **Headings at short added links** (6 % of the added): the delivered heading is blended with the head's short links, so a short added
   link turns the headings at its ends, and the room changes the short masses of its row; the rule kept the dumps' headings.

## Arms and imported networks
Seven arms, two seeds, 14 runs of predict and evaluate. `champ` imports `runs/E477.forkall_s{seed}`, `cut`, `v2cut`, `geocut` E490's imports
`runs/e490_{cut,v2cut,geocut}_s{seed}` as they are (their hashes in E490's card). They are predicted again rather than taken from E490 by
`from`: the judge refuses a comparison of runs scored by different evaluator files, and the branch is rebased on `main` before the start.
`<runs root>/lane_center/e491_cutlink_s{0,1}`, `e491_v2cutlink_s{0,1}`, `e491_geocutlink_s{0,1}`: the E490 import's `model.pt` with the one
key `second_links` added to its args, its value the dict of the layer's settings (`LINK_KEYS`) at the table's values, every tensor and every
other arg equal to the source's (asserted by `probe/layered.py`, task 2; `import.json` with both sha256 and the added args). Written in task 4,
their hashes in this card.

## Prediction (VAL, per seed, the layered arm against its cut network)
| pair | junction F1 | the rule gave (seed 0 / 1) | topo F1 | lanes found | dup_frac |
|---|---|---|---|---|---|
| `cutlink` - `cut` | +0.052 | +0.060 / +0.062 | +0.007 | +0.018 | +0.007 |
| `v2cutlink` - `v2cut` | +0.042 | +0.055 / +0.046 | +0.007 | +0.015 | +0.004 |
| `geocutlink` - `geocut` | +0.042 | +0.043 / +0.057 | +0.006 | +0.015 | +0.007 |

The layer is predicted about 0.008 below its rule in junction F1. E490's layer gave its rule's numbers (+0.0500 / +0.0397 against +0.050 /
+0.039), but this one has more differences (positions, sampling, caps, the room); task 3 allows 0.010. Against `champ`: topo F1 +0.008
(`cutlink`, TIE), +0.026 (`v2cutlink`), +0.020 (`geocutlink`); dup_frac +0.006 / +0.001 / +0.008. Refuted: the reading FAILS of the card's note.

## How the verdict is read
The standard rule on topo F1 with the problem's guards, per arm against `champ`; then the READING of the card's note, from the runs'
records. Time a frame: each layered arm at most 1.0 ms above its cut network (B5), read only when the runs were alone on the machine, one at a
time; otherwise it is said to be not measured and an adoption waits for it.

## Validity checks (before any verdict is used)
- `champ`, `cut`, `v2cut`, `geocut` give E490's records again (topo F1 0.7841 / 0.7807, 0.7846 / 0.7809, 0.8021 / 0.8020, 0.7982 / 0.7959;
  junction F1 0.5149 / 0.5240, 0.5649 / 0.5638, 0.5975 / 0.6040, 0.5766 / 0.5720); else stop and find what differs.
- Per frame, the node positions, p_none, node type probabilities and kept nodes of each layered arm equal its cut network's bit for bit.
  The layer changes links and, through `chord_blend`, the delivered headings: the heading error of the records is reported beside.
- From the dumps of a layered arm and its cut network: links added a frame between 0.5 and 1.5 times the rule's on VAL (champion 1.01 /
  0.98, base v2 0.75 / 0.74, E481.geo 0.94 / 0.86), and links of the cut network's delivery lost at most 0.05 a frame. Outside: the layer
  is not the rule that was measured, and the conclusion says so before anything else.
- Counted per layered arm: links at a soft edge (difference 1).

## What this card cannot show
- **Fresh frames.** The pattern was found and the rule's form written on VAL frames, and the chosen rule was read once on VAL. TRAIN was the
  sample its settings were chosen on, frames the networks were trained on. A number on frames neither read nor trained on is a TEST
  evaluation, which only a decision of the owner opens (hard rule 1); this card does not ask.
- **Position uncertainty.** The owner asked for it. No network here has a position scale per node (`tok_sigma` off in all, the sigma chain
  of `PLAN_sigma_chain.md` unadopted), so `div` and the overlap radius are fixed metres. The scale-led form (div = k sqrt(b_t^2 + b_j^2),
  the radius from the two scales) needs a network trained with the sigma head: a card of its own after one exists.
- **A KEEP for the champion.** Its arm is predicted a TIE on the score. What to do with the layer is the owner's decision, as D222 was.
- **Whether the head can learn the second arm.** The layer is a fixed rule the training never runs (R1). A training in which the fork loss
  asks for both arms of a true split, at the node the flag marks, is the trained alternative, a card after this one.
- **The arms the head does not propose.** 61 % of the missed junctions have no candidate of 0.05 or more on that side; no read-out reaches
  them. They need the head to propose them (training) or nodes inside the crossings (the node table: the owner's decision).
- **The heading error** rises by 0.4 to 0.7 degrees by the rule (the added long curves): reported, not read.

## Diagnostic: why junctions are missed (2026-12-19)

`probe/missed_junctions.py` (its docstring defines every reading), on the stored VAL dumps of the champion (`E477.forkall_s0`, `_s1`) and base
v2 (`E479.a_s0`, `_s1`), 873 frames each. The junctions, the matching and the arm-cover test are the scorer's and E490's diagnostic's; the
script stops when a frame's junction counts differ from the scorer's. 5.362 true junctions a frame (4681 in VAL); missed 2.33 / 2.32 / 2.25
/ 2.18 a frame (recall 0.566 / 0.568 / 0.581 / 0.594).

**Where the junctions are.** Nearly every scored junction is a joint of a lane and the connectors of a crossing: 4668 of 4681 have a connector
arm; within 3 m of 2434 lies an `exit` event (connectors merge into the lane that leaves a crossing), of 2212 a `split` event (a lane splits into
the connectors that enter it), of 35 a `merge` on the open road; 52 lie inside a crossing polygon, the median distance from the polygon is 2.7 m
(hits) / 2.8 m (missed). Inside the crossings the score graph's connectors cross without a shared point, so there are no junctions to score
there. **The splits are the problem:** recall of the splits 0.46 / 0.48 / 0.48 / 0.50, of the merges 0.66 / 0.65 / 0.67 / 0.68; 58 % of the
missed are splits (39 % of the hits).

**What the cameras see and the paint (hit / missed, pooled over the four runs).**

| reading | hit | missed |
|---|---|---|
| lane GT points within 3 m of the junction: seen (DEMANDED) / hidden by a box / outside every view | 0.669 / 0.295 / 0.036 | 0.687 / 0.285 / 0.028 |
| arm points (10 m each way): seen / hidden | 0.686 / 0.276 | 0.698 / 0.271 |
| arm points with a painted divider within 2.5 m: lane arms / connector arms | 0.802 / 0.362 | 0.785 / 0.380 |
| arm points painted AND seen | 0.317 | 0.327 |
| a painted divider within 3 m of the junction | 0.855 | 0.813 |
| arm points with the road boundary within 3 m | 0.541 | 0.652 |
| distance from the car (mean, m) | 28.2 | 31.2 |

Recall by what is seen does not fall: arms seen under 0.5: 0.57 / 0.57 / 0.60 / 0.62; 0.9 and more: 0.55 / 0.55 / 0.55 / 0.55. Junctions all
of whose arms are painted are found LESS often (0.51 / 0.50 / 0.51 / 0.55) than those with some painted arms (0.59 / 0.61 / 0.62 / 0.63).
Beyond 30 m recall is 0.53 / 0.54 / 0.54 / 0.54, at 15 - 30 m 0.61 / 0.62 / 0.65 / 0.66. **So: the markings are there and seen as often at the
missed junctions as at the found ones; neither visibility nor paint tells a miss from a hit.** The way through a crossing (the connector arm)
has paint on about a third of its first 10 m at both, near the joint only: what decides a split there is not a painted line. The missed lie
nearer the road's boundary (right turns along the kerb) and a little further away.

**The labels have them.** The node table the networks learn from (`qtargets.node_table`, map intersections, `marker_dist` 0) has a node within
3 m of 99.9 % of the missed junctions, with two or more links on the junction's side for 85 % (hits 95 %), a long link among them for 83 %
(hits 97 %): the connectors through a crossing are long links in training (no nodes inside, `sparse_gt.py` "suppression").

**The network marks them but delivers one link.**

| at the kept node nearest the junction (within 3 m) | hit | missed |
|---|---|---|
| a kept node within 3 m | 1.000 | 0.938 |
| the node head's split / merge flag >= 0.5 (kept nodes within 3 m) | 0.942 | 0.587 |
| links delivered on the junction's side: 0 / 1 / 2+ | 0.029 / 0.262 / 0.709 | 0.063 / 0.928 / 0.009 |
| best undelivered candidate there: none >= 0.05 / 0.05 - 0.1 / 0.1 - 0.2 / 0.2+ | 0.703 / 0.122 / 0.166 / 0.009 | 0.612 / 0.125 / 0.246 / 0.016 |
| that candidate's far node on an arm the delivered graph misses | 0.335 | 0.578 |

By cause (n: missed junctions pooled over the four runs; share of splits; flag >= 0.5; of those with a kept node within 3 m, a candidate >= 0.05
on the side; an open arm that is a connector):

| cause | n | splits | flag | candidate | open arm a connector |
|---|---|---|---|---|---|
| arms_covered (all arms drawn, no junction within 3 m: the arms are separate chains) | 2407 | 0.67 | 0.64 | 0.35 | - |
| displaced (a delivered junction 3 - 10 m away) | 2170 | 0.52 | 0.48 | 0.35 | 0.49 |
| one_arm_missing | 1703 | 0.58 | 0.70 | 0.45 | 0.91 |
| more_arms_missing | 1566 | 0.53 | 0.52 | 0.42 | 1.00 |
| shared | 68 | | 0.79 | | 0.59 |

Where a displaced miss's delivered junction lies (along the flow, + = downstream; four runs): splits median -0.23 / +0.27 / -0.36 / -0.64 m,
downstream 0.49 / 0.53 / 0.47 / 0.47 of them, 3.5 - 3.7 m away along and 3.1 - 3.2 m across (median); merges median -0.5 / -1.7 / -0.9 / -3.0 m,
downstream 0.39 - 0.47, 3.7 - 3.9 m along and 1.1 - 2.7 m across. So the network does not put a split later, where the lanes are visibly
two (GtGenerator AGENTS.md 3h: the map splits a lane at the joint, often metres before that): the displaced splits lie as often before as after
the true one and as far to the side, which reads as a split formed on the wrong lane or between two lanes, not a later one.

What it says: the misses are not a seeing problem and not a label gap; at the right node the head says "split" (or "merge") more often than
not, but its second link stays below the read-out's threshold (0.3 short, 0.2 long) or is not proposed at all (61 % have no candidate of 0.05 or
more on that side). The missing arms are the long links through a crossing. Read-out of a second link where the flag says so: next section.

## Probe: the flag-led second link, a bottom-up read-out (2026-12-19)

`probe/second_link.py` (the rule in its docstring): at a kept node the node head marks split (at it or one link away, flag >= 0.5) that
delivers one outgoing link, the most probable undelivered candidate of p >= `lo` whose far node lies more than `div` m from the node's
delivered way on (30 m) and that makes no unmarked merge is delivered too; the mirror at a marked merge. No ground truth, no change of the
network; the stored dumps of the champion and base v2. `div` is a fixed number of metres: neither network has a position scale per node
(`tok_sigma` off), so the scale-led form div = k sqrt(b_i^2 + b_j^2) needs a network trained with the sigma head.

**TRAIN (873 frames, 212 scenes, the dumps of the same networks), grid flag 0.5 x lo {0.05, 0.1, 0.15} x div {0, 1, 2, 3} m.** Junction F1
rises with lower `lo` (0.05 is the dump's floor, so the floor binds) and with any `div` > 0 (precision); mean of the four networks: lo 0.05
with div 2 m +0.0455, div 1 m +0.0451, div 3 m +0.0445, div 0 +0.0412; lo 0.1: +0.039 to +0.041; lo 0.15: +0.022 to +0.023. **Chosen: lo 0.05,
div 2 m.** At it (a - the network's own delivery, interval of the scene bootstrap):

| TRAIN | topo F1 | junction F1 | junction P | junction R | lanes found | dup_frac | vert / 100 m | heading (deg) |
|---|---|---|---|---|---|---|---|---|
| champion s0 | +0.0130 [+0.0112, +0.0151] | +0.0575 [+0.0502, +0.0653] | +0.0088 | +0.1256 | +0.0227 | +0.0055 | +0.53 | +0.53 |
| champion s1 | +0.0125 [+0.0108, +0.0147] | +0.0532 [+0.0466, +0.0595] | +0.0032 | +0.1192 | +0.0209 | +0.0060 | +0.57 | +0.50 |
| base v2 s0 | +0.0097 [+0.0079, +0.0117] | +0.0373 [+0.0321, +0.0432] | +0.0008 | +0.0871 | +0.0168 | +0.0044 | +0.39 | +0.35 |
| base v2 s1 | +0.0100 [+0.0086, +0.0118] | +0.0341 [+0.0296, +0.0384] | -0.0016 | +0.0838 | +0.0170 | +0.0047 | +0.38 | +0.39 |

**VAL, read once with the chosen setting** (873 frames, 22 scenes; the base numbers equal each run's record, checked by the script; added
links 1.20 / 1.19 / 0.90 / 0.93 a frame):

| VAL | topo F1 | junction F1 | junction P | junction R | F1@1.0 | lanes found | dup_frac | vert / 100 m | heading (deg) |
|---|---|---|---|---|---|---|---|---|---|
| champion s0 | +0.0070 [+0.0040, +0.0093] | +0.0577 [+0.0356, +0.0745] | +0.0129 | +0.1325 | +0.0069 | +0.0202 | +0.0098 | +0.56 | +0.73 |
| champion s1 | +0.0085 [+0.0050, +0.0120] | +0.0599 [+0.0428, +0.0740] | +0.0126 | +0.1359 | +0.0060 | +0.0213 | **+0.0110** | +0.58 | +0.79 |
| base v2 s0 | +0.0079 [+0.0049, +0.0104] | +0.0522 [+0.0362, +0.0660] | +0.0100 | +0.1128 | +0.0055 | +0.0175 | +0.0071 | +0.51 | +0.52 |
| base v2 s1 | +0.0069 [+0.0032, +0.0098] | +0.0421 [+0.0249, +0.0567] | +0.0005 | +0.1053 | +0.0048 | +0.0170 | +0.0062 | +0.55 | +0.49 |

What it says: the flag-led second link recovers a quarter to a third of the junctions the networks miss (recall +0.11 to +0.14 against 0.41 to
0.43 missing) at no loss of junction precision, and raises topo F1 and lanes found with it; it pays in duplicates (dup_frac +0.006 to +0.011: on the
champion's seed 1 above the problem's guard of 0.01), vertices (+0.5 to +0.6 a 100 m, guard 1.0) and heading (+0.5 to +0.8 degrees). It is the
mirror of E490's cut: the cut takes links away at nodes the head does NOT mark (junction precision +0.08 to +0.10, recall -0.01), the second
link adds them where it DOES mark (recall up, precision kept). A read-out on VAL frames already read: no result.

**On top of E490's cut** (the dumps of the layered networks: TRAIN from E490's trial networks `_scratch/E490/nets/{cut,v2cut}_f0.5_s*`,
whose weights are E490's runs' own; VAL from the runs `E490.cut_s*`, `E490.v2cut_s*`, `E490.geocut_s*`; base = each run's record, checked).
TRAIN chooses the same setting (lo 0.05, div 2 m: mean +0.0457 over the cut alone; div 1 m +0.0451, 3 m +0.0447, 0 +0.0407). VAL, read once:

| VAL, a - the cut alone | topo F1 | junction F1 | junction P | junction R | lanes found | dup_frac | vert / 100 m | heading | topo F1 / junction F1 with both |
|---|---|---|---|---|---|---|---|---|---|
| champion + cut s0 | +0.0070 | +0.0589 [+0.0356, +0.0759] | -0.0039 | +0.1331 | +0.0203 | +0.0099 | +0.62 | +0.73 | 0.7916 / 0.6238 |
| champion + cut s1 | +0.0086 | +0.0621 [+0.0438, +0.0782] | -0.0005 | +0.1374 | +0.0214 | +0.0110 | +0.62 | +0.79 | 0.7895 / 0.6258 |
| base v2 + cut s0 | +0.0079 | +0.0530 [+0.0370, +0.0675] | -0.0058 | +0.1128 | +0.0175 | +0.0072 | +0.55 | +0.52 | 0.8100 / 0.6505 |
| base v2 + cut s1 | +0.0069 | +0.0423 [+0.0240, +0.0592] | -0.0173 | +0.1066 | +0.0170 | +0.0062 | +0.59 | +0.50 | 0.8089 / 0.6463 |
| E481.geo + cut s0 | +0.0058 | +0.0382 [+0.0198, +0.0547] | -0.0114 | +0.1162 | +0.0191 | +0.0107 | +0.61 | +0.66 | 0.8040 / 0.6148 |
| E481.geo + cut s1 | +0.0052 | +0.0523 [+0.0285, +0.0751] | +0.0033 | +0.1231 | +0.0168 | +0.0110 | +0.59 | +0.62 | 0.8010 / 0.6243 |

Against the unlayered networks both together give junction F1 +0.109 / +0.102 (champion: 0.515 / 0.524 -> 0.624 / 0.626) and +0.101 / +0.093
(base v2: 0.549 / 0.554 -> 0.651 / 0.646), topo F1 +0.008 / +0.009 and +0.008 / +0.007, vertices -0.03 to -0.17 a 100 m (the cut's -0.65 to -0.79
and the link's +0.55 to +0.62), dup_frac +0.009 / +0.011 and +0.007 / +0.006: **the duplicates are the binding guard** (0.01) and the heading error rises by
0.5 to 0.8 degrees. Where the added links duplicate a drawn lane and why their curves turn worse is the next thing to look at before a card.

## Where the added links duplicate: the overlap test (TRAIN, 2026-12-19)

Written on the owner's word "Write the card" (the answer to "Write E491's card for the second link as a layer, like E490?"), before the
card, on TRAIN only: the dumps of E490's trial networks `_scratch/E490/nets/{cut,v2cut}_f0.5_s{0,1}` (the champion and base v2 with E490's
cut; their weights are E490's runs' own), all 873 frames, against each network's own delivery.

**What the added links are.** In 200 TRAIN frames of the champion with the cut (seed 0), 209 of the 223 added links are long links (94 %): the
missing arm is a way through a crossing. A candidate PASSES OVER when the share of its own curve (the read-out's Hermite curve with the
candidate's handle scales, every 0.5 m), beyond 4 m from both its ends, that lies within 1 m of the delivered graph exceeds `ov`. At `ov` 0.7
71 of the 223 pass over; for 69 of them the delivered link nearest their far part is a long link, for 65 it runs the same way, and it is a
link at the candidate's source (27) or into its target (31), or one node further (16 / 10). The straight polyline of the source's way on (the
divergence test's) and of the target's chain on the candidate's side catch none of them (80 frames: dup_frac unchanged to the fourth digit):
the duplicate is a second long link drawn beside a curved long link at one of its own ends, which the chords do not follow.

**The forms** (`probe/second_link.py --grid overlap`; lo 0.05, div 2 m as chosen before; change against the network's own delivery; the four
networks cut s0 / cut s1 / v2cut s0 / v2cut s1 and their mean):

| test | links added a frame | junction F1 | topo F1 | dup_frac | mean jF1 / topo / dup |
|---|---|---|---|---|---|
| none | 1.18 / 1.18 / 0.86 / 0.87 | +0.0586 / +0.0533 / +0.0375 / +0.0334 | +0.0132 / +0.0126 / +0.0097 / +0.0100 | +0.0055 / +0.0057 / +0.0044 / +0.0047 | +0.0457 / +0.0114 / +0.0051 |
| whole graph, 0.7 | 0.84 / 0.84 / 0.58 / 0.61 | +0.0531 / +0.0511 / +0.0359 / +0.0325 | +0.0121 / +0.0114 / +0.0096 / +0.0091 | +0.0028 / +0.0020 / +0.0017 / +0.0019 | +0.0432 / +0.0106 / +0.0021 |
| whole graph, 0.5 | 0.58 / 0.59 / 0.41 / 0.43 | +0.0389 / +0.0381 / +0.0271 / +0.0233 | +0.0087 / +0.0084 / +0.0072 / +0.0065 | +0.0012 / +0.0007 / +0.0009 / +0.0010 | +0.0319 / +0.0077 / +0.0010 |
| links at both ends, 0.7 | 1.01 / 1.01 / 0.72 / 0.74 | +0.0599 / +0.0550 / +0.0395 / +0.0345 | +0.0136 / +0.0128 / +0.0104 / +0.0101 | +0.0044 / +0.0049 / +0.0034 / +0.0039 | +0.0472 / +0.0117 / +0.0042 |
| **links at both ends and one node further, 0.7** | 0.99 / 0.99 / 0.70 / 0.72 | +0.0600 / +0.0549 / +0.0402 / +0.0354 | +0.0136 / +0.0128 / +0.0104 / +0.0102 | +0.0041 / +0.0043 / +0.0028 / +0.0033 | **+0.0476 / +0.0118 / +0.0036** |
| links at both ends and one node further, 0.5 | 0.89 / 0.88 / 0.63 / 0.65 | +0.0539 / +0.0515 / +0.0378 / +0.0328 | +0.0127 / +0.0122 / +0.0099 / +0.0092 | +0.0035 / +0.0033 / +0.0022 / +0.0029 | +0.0440 / +0.0110 / +0.0030 |

(the whole graph at 0.3: +0.0154 / +0.0029 / +0.0002 in the mean.) The whole-graph test removes the most duplicates, but costs junction F1 on
every network: it also passes over true arms that run near other lanes in a crossing. The test against the links at the candidate's own ends
gains junction F1 and topo F1 on every network while it removes a fifth to a third of the added duplicates, and it is what a layer in the
head can compute (a candidate's curve against a few curves at its two ends, not against every delivered curve). **Chosen (TRAIN, before
any VAL read of an overlap form): the links at both ends and one node further, `ov` 0.7**, the form with the highest mean junction F1 and
topo F1 of the grid. The duplicates stay the risk of the card: on VAL the form without the test added 1.3 to 1.9 times the duplicates it
added on TRAIN (the tables above), and the test was chosen on TRAIN.

## Not excluding the crossings: what it would cost (2026-12-19)

The owner: "Any way to not exclude the intersection areas?" What is excluded today is the label, not the score: the scorer's junctions are
the joints at a crossing's edge (above), and the node table puts no node on a connector inside a crossing, so every way through one is a long
link. The missing arms of the missed junctions are exactly these long links (91 % / 100 % of the arm-missing causes), and for 55 to 58 % of
the arm-missing misses no candidate of 0.05 or more lies on that side.

What a node table without the suppression would hold (every third VAL frame, 291 frames; `in_intersection` cleared before `node_table`,
nothing else changed): nodes a frame 181 today (max 346) -> 265 (max 637), above the 512 tokens in 22 of 291 frames (7.6 %); links 178 -> 263,
long links 8.8 -> 2.1 a frame. Of the 2 m cells a connector passes inside a crossing (106 a frame), 28 % are passed by two or more connectors:
the table keeps one node a cell, so those connectors would lose nodes where they cross or fan out, unless a cell keeps one node per heading
(variant B of the peer plan in `PLAN_sigma_chain.md` section 7: nodes with an ambiguity label and slots by heading sector).

What was tried near it: the outline intersections (D221; E475, E476, E483, E484) change where the areas are, not whether connectors inside get
nodes; on base v2 they cost junction F1 (E483: 0.37 against 0.55), and E484 showed the stop / exit nodes inside the outline areas were the cause
(false forks inside 0.95 -> 0.29 a frame without them). `marker_dist` > 0 (nodes inside where a painted divider is near) was never trained.

Three ways, cheapest first: (1) the read-out above, which leaves the label alone and adds the long link the head already half proposes; (2) a
training with connector nodes inside: the plain form is a data-side option like D221's `gt_intersections` (the graph's `in_intersection`
cleared before the node table, in the data loaders), but it needs K > 512 or a cap, and the slots by heading would change the GT tool's node
table (`sparse_gt.py`, part of the evaluator): the owner's decision; (3) `marker_dist` 4 m as a smaller step of (2) (only near paint, few nodes; but the missed arms run where
there is no paint).

## Design delta
- R1: one more fixed soft layer on the wiring, no parameter, not learned. New against the delivered layers and E490's: it reads the node
  positions, headings and the head's handle scales (geometry enters the wiring), and it holds more named hard steps: the way on follows each
  node's strongest delivered successor, the tested pairs are the 64 strongest nodes and 8 candidates a node, the end links the two
  strongest, and the 30 m, 4 m and 1 m limits are hard in the positions. R1 says "A candidate that adds a rule step is no solution": D222
  adopted two such layers on the owner's word against the agent's recommendation, E490's cut would be a third; whether this one satisfies
  R1 is again the owner's call at an adoption.
- R7: the read-out's three thresholds inside one more layer; three new hand-set values, `lo`, `div` and `ov`, chosen on TRAIN, and three
  fixed lengths.
- R3: the layer's time a frame; one more step in the delivery.
`DESIGN.md` changes only at an adoption.

## Plan
**Before the start**, in this order (scratch in `<runs root>/lane_center/_scratch/E491/`; each job on the GPU or with much memory is told
to the chats that use the machine before it starts). E490's scratch stays until task 3 is done: its trial networks are the sources of
task 2.
1. **Code**, on the owner's word (this worktree, branch `lane/open-ends`; the model code is shared: `ar-critic` in mode code before the
   start):
   - `net/model/jtoken.py`: `second_links`, `LINK_KEYS` and the constants `WAY_ON`, `TRIM`, `OV_R`, `LINK_HOPS`, `LINK_ROWS`, `LINK_TOP`,
     `LINK_PTS`, `LINK_EPTS`, `LINK_ROOM`; `JTokenHead(links=None)`; `lane_net.build_head` reads `args.get("second_links")`; the forward
     applies it after `open_ends` and before `fork_gate`, with the handle scales computed before the layers when it is on; the curves by
     `qlinks.hermite_t` (a test holds it equal to the read-out's `qtargets.hermite` at the same points). `OUTPUT_LAYERS` and
     `DELIVER_LAYERS` stay as they are, so no stored network and not D222's delivery changes. No new file.
   - `net/model/lane_replay.py` needs no change if the layer is tensor work only (top-k and gather, no value read back, no index list made
     on the host); `net/tests/test_replay.py` (GPU) gets a case with the layer on.
   - Tests, each failing without the code, and textual mutants of the layer that the hand cases kill (the mark dropped on either side; the
     one-link test dropped, o = q1; u without the merge mark; the way on along the first rather than the strongest successor; the 30 m
     limit dropped; the divergence at the nodes only, not the segments; the overlap against t's end links only, j's only, without the
     outer ring; the far points not trimmed; the room taken from all of the row's mass, as `close_gaps`; the delivered links' room not
     held back; the merge side computed on the split side's result; the two sides' lifts added instead of combined): (1) a split marked at t
     with one delivered link and an eligible diverging candidate: lifted to t + margin, the delivered link stays delivered, what the read-out
     delivers elsewhere unchanged; (2) the mark at t, at its successor, at a predecessor: lifted; two links away, or below the setting: not;
     (3) two delivered links at t: not; (4) the target has another delivered incoming link: not, unless it is marked merge; (5) the target
     within `div` of a later segment of the way on: not; of another branch than the strongest: lifted; of a segment beyond 30 m: lifted; (6)
     the candidate's curve along a long delivered link at t, at j, one node further: not; at a share below `ov`: lifted; a short candidate
     (no far points) is never passed over by the overlap; (7) two eligible candidates: the more probable lifted, the other not; the more
     probable passed over by the overlap: the other lifted; (8) to (12) the mirrors of (1) to (7) on the merge side (the same graph with
     every link reversed, the flags swapped); (13) both sides choose the same pair: lifted once; (14) the room: every row a distribution,
     the row's delivered link at least t + margin, at least half of the none slot left, the cap at `LINK_ROOM` binding: the lift scaled;
     (15) against a brute-force form (loops over every pair, numpy) on random graphs at wide settings, each test alone moving the graphs;
     (16) the read-out of the layer's output at the table's settings equals the hard rule (`added_links` with `end_curves` of
     `probe/second_link.py`, written again in the test on the head's own positions and curves) on 300 random frames whose values keep 0.05
     from every threshold, whose distances keep 0.3 m from `div` and `OV_R` and whose shares keep 0.05 from `ov`, with at least 15 per side
     of the additions and of each near miss (a second delivered link, an unmarked merge, the way on, the overlap, a better candidate); (17) a
     finite gradient, non-zero at the lifted pair's logit, at the flag logits and at the delivered link's logit (through o and W), with
     their signs; (18) a frame without links, a pair of length 0, a way on that loops: finite; (19) without the key the state has no new
     key and the forward takes today's path; the head applies the layer after `open_ends` and before `fork_gate`; `build_head` reads it; a
     wrong set of settings is refused; no named set of `OUTPUT_LAYERS` / `DELIVER_LAYERS` holds it.
   - `research tests lane_center --all` (the jlive_train mutants run again after a change of `jtoken.py`: about 83 minutes, and the full
     tests need 10 GB or more of memory, never beside a training); `research anchor lane_center E477.forkall_s0` and `_s1`.
2. **The trial networks and the layered mode of the probe** (written with task 1, before task 3): `probe/layered.py <source> <out folder>`
   (after E490's) writes the source's `model.pt` with `second_links` added at the table's settings, asserts every tensor and every other
   arg equal to the source's, writes `<out>.part`, checks it (NaN-aware, also loaded as the predict step loads it), renames it, and writes
   `import.json` (both sha256, the added args). Trial copies of E490's trial networks `_scratch/E490/nets/{cut,v2cut,geocut}_f0.5_s{0,1}`
   go to `_scratch/E491/nets/<arm>_s<seed>/` and go with the phase; each is dumped there on TRAIN (`jtoken_eval dump --run
   _scratch/E491/nets/<name> --seed S --live --split train`, about 100 s each on the GPU). `probe/second_link.py` gets `--layered <dump>`:
   the layered network's delivery against the source's TRAIN dump of the same frames (paired by frame; the pairing checked: the layered
   args are the source's plus `second_links`), beside the rule on the source's dump, with the counts of the differences 1, 4 and 5.
3. **The coded layer against its rule** on the six TRAIN networks (the rule on `geocut`'s TRAIN dumps is new here): junction F1 within
   0.010 and lanes found within 0.002 of the rule's on each network; links added a frame between 0.5 and 1.5 times the rule's; links of the
   source's delivery lost at most 0.05 a frame; the counts of the caps reported. A larger difference is explained in this card before the
   start and never tuned away on VAL.
4. **The six imports** written by `probe/layered.py` into `<runs root>/lane_center/e491_*_s{0,1}`, their added args equal to those of task 3's
   trial copies; their hashes in this card.
5. `git rebase main`; `research check lane_center E491` clean, the card critic's accept recorded above.

**Runs:** 14 x (predict, evaluate), 3 to 6 minutes each (E490), one at a time on a machine that is otherwise idle: about 1 h 15 min, the GPU
at 2 GB. No training. TEST is not touched.

**Cost before the start:** the coding step and its tests (the full tests above); task 3, six layered TRAIN dumps of the 873 frames (about
100 s each on the GPU) and their scoring on the CPU (about 3 minutes each), told to the other chats like every GPU job.

## Conclusion
After `research judge`: the verdict, the numbers with split and denominator, what was learned, what follows.
