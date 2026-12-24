# E498 Both ends of a short link choose: a second softmax per target, and the link as probable as its more doubtful end

The card is the json block below: `research check <problem> E498` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** D241 (the owner in the master chat, 2026-12-23: end-to-end differentiable, simple, elegant; the GPU busy through the night). The choice of
this approach is the agent's.

```json card
{
 "id": "E498",
 "title": "Both ends of a short link choose: a second softmax per target, and the link as probable as its more doubtful end",
 "question": "on VAL: (1) does the lane graph of base v2 with the tracer in its run (E489.tracer) get better junctions, at the same topology F1, when the target of a SHORT link (chord up to 8 m) also chooses its predecessors (a second softmax of the same pair score, normalised per target, with its own none slot and its own likelihood) and the link is only as probable as the more doubtful of its two ends says? (2) can that learned choice replace the hand-set open-end layer (E490)?",
 "hypothesis": "today only the source chooses: p(j|i) is a softmax over the successors of i, so nothing at the target makes two incoming links compete. E479.a on VAL, seed 0 (a diagnostic): 1819 false and 1682 true merges are delivered; 63 % of the false ones have no long link, 8 % of the true ones, and about half of all false merges are a stub beside a chain. At the target the chain's own predecessor and the stub compete, and the stub loses. In the long class many links end in one node by right, and the pre-test suggests that the target's choice takes those away (junction recall 0.60 to 0.41 with the long class in), so the long links stay the source's choice. Pre-test (`probe/head_only.py`, CPU): the target side alone, fitted on 60 TRAIN frames with the stored E489.tracer_s0 fixed, gives on 146 VAL frames junction F1 0.583 against 0.545 (precision 0.50 to 0.59, recall 0.60 to 0.58) at topology F1 0.800 against 0.802; in both classes it gives 0.473 and 0.779. A trained network can also move what lies below the wiring. Guess: junction F1 +0.04 (0 to +0.07), topology F1 within 0.005",
 "prediction": 0.0,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "base": {"from": "E489.tracer", "note": "the control: base v2 with the tracer's loss in its run, compiled, as stored; topo F1 0.8031 / 0.8017, junction F1 0.5604 / 0.5553"},
  "mutual": {
   "set": {
    "stage1": {"fork_loss": "all"},
    "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap", "tracer_weight": 1.0, "tracer_start": 6000,
               "tracer_ramp": 2000, "tracer_ego": 0.15, "compile": 1, "mutual": 1},
    "gpu_mb": {"stage2": 8000, "predict": 2000}
   },
   "note": "E489.tracer's settings plus `mutual` 1: one switch"
  }
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [
  {"metric": "nll_s", "after_step": 10000, "above": 0.5},
  {"metric": "in_s", "after_step": 10000, "above": 0.5},
  {"metric": "curve", "after_step": 12000, "above": 0.8},
  {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5},
  {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3},
  {"metric": "gt_cov", "after_step": 8000, "below": 0.87},
  {"metric": "n_valid", "after_step": 12000, "below": 150}
 ],
 "note": "READING, written before the numbers; the judge's verdict on topology F1 stands beside it (a TIE is expected). QUESTION 1, `mutual` against `base`, seed against seed and pooled, with the paired scene bootstrap of both scores (`probe/intervals.py`): HELPS = junction F1 pooled at least 0.030 higher with its 95 % interval above 0 AND higher on each seed AND topology F1 pooled not more than 0.010 lower AND no guard of the problem broken AND junction F1 pooled at least 0.015 above `base` decoded again at the strictest short threshold of 0.3, 0.4, 0.5, 0.6 whose pooled topology F1 is not below `mutual`'s (`probe/thresholds.py`; 0.3 when none is); STRICTER, NOT BETTER = all of it but the last; KEEPS = topology F1 and junction F1 pooled each not more than 0.010 lower AND no guard broken, and neither of the two; LOST = anything else. The guard most at risk is lanes found: taking the false merges out by the ground truth costs it 0.012, the guard allows 0.010. QUESTION 2, a diagnostic at delivery, no training (E490's `probe/layered.py`, its settings, nothing tuned): `base` and `mutual`, each also with the open-end layer; the layer's gain is reported on each network. REPLACED = `mutual` without the layer at least at `base` with the layer minus 0.010 in junction F1; ADDS = the layer on `mutual` still adds 0.015 or more; both can be true, neither is a label of its own weight (the 0.010 lies inside the noise of two trainings). On E479.a the layer gave +0.049 / +0.050 without a training, so a HELPS at +0.030 lies below what the rule gives for free: `mutual`'s case is a learned choice in place of a rule (R1), not the higher number. BESIDE, no label: (a) merges and splits apart, precision and recall, the false merges with and without a long link (the mechanism: the false merges without a long link should fall, the recall of merges by at most 0.03); (b) the operating point, why HELPS asks for the last clause: a minimum lowers every probability at fixed thresholds, and strictness alone already buys junctions with topology: `base` seed 0 at the short threshold 0.4 / 0.5 instead of 0.3 reads junction F1 0.5844 / 0.5979 (at 0.3: 0.5604) at topology F1 0.7953 / 0.7844 (0.8031); (c) the trained `mutual` decoded by its source side alone (the output `logp_out` in the place of `logp`; the script joins `probe/` with the run) and as delivered (the training's share against the minimum's); (d) the tracer's graph against E489.tracer's (`road_eval --decode marks`); (e) question 1 on the 727 VAL frames that the pre-test did not read (it read every sixth and chose the short class on them, out of seven forms; the 727 are neighbours in the same 22 scenes, so not independent of that choice). NOT SEPARATED: the second likelihood also about doubles the weight of the wiring loss; a control with the source likelihood at weight 2 is a card of its own, written only after HELPS. SEEDS: the card starts with seed 0; seed 1 is added to `seeds` and started unless seed 0 has junction F1 below `base`'s 0.5604 (then HELPS is out of reach: the second seed alone would have to give +0.06) or topology F1 below 0.7931 (a cost rule, not out of reach); without it the card closes as NO GAIN ON ONE SEED. VAL was read often and 22 scenes make the bootstrap narrow. TEST is not touched; no champion change without the owner"
}
```

## The change
Today: p_out(j|i) = softmax over the successors j of i and i's none slot, of z_ij = s_ij + log w_j + b_j, with the pair score s_ij = q_i.k_j / sqrt(32) + bias(g_ij),
once for the short links (chord up to 8 m) and once for the long ones.
New (`mutual`), for the short links: the SAME pair score is read once more per target, p_in(i|j) = softmax over the predecessors i of j and j's own none slot, of
s_ij + log w_i + a_i. A link is as probable as its more doubtful end says, p(i -> j) = min(p_out(j|i), p_in(i|j)); what the target refuses goes to the source's
none slot, so the rows stay distributions and everything behind the wiring (the curve loss, the soft layers, the thresholds 0.3 / 0.2 / 0.6) reads the same kind
of number as before. The long links' wiring is as before (bit for bit); behind the soft layers, which read both classes together, a changed short link can move a
long probability a little (up to 0.017 on one VAL frame; the delivered long links were the same on the frames tried).
- Loss: the sources' likelihood as today, on p_out, plus the targets' likelihood on p_in at weight 1: the mean of -log p_in over the true short predecessors of j
  (every branch of a merge is asked for, as `fork_loss` all asks for every branch of a split), else none x 0.25, the same none weight. No new label: the same
  matrix y read column by column, without its skips: a token within 1.5 m of two GT nodes in a row is a true target of both their predecessors, a -> b -> c
  gives c both b and a; a leads to c over b, so only b is asked for (`_direct`: y without y y; the first form missed this, found by the code review; it also
  drops the farther branch of a merge whose other branch ends within 1.5 m of the merge's node, 0.2 % of the targets). The curve
  loss reads the minimum, so its gradient reaches the end that doubts.
- Size: one Linear(128, 1) and one none key: 162 parameters (2.95 M in all). One softmax more per frame; the time is measured in a quiet window.
- The minimum, not the product or the mean: the thresholds were set for a probability of one end; the minimum of two sure ends stays sure (a product of 0.6 and
  0.6 falls to 0.36), and the mean lets one sure end carry a link the other end refuses, which is the fault to remove. The pre-test also read p_in over its
  largest entry (an even merge keeps 1 for each branch): 0.578 / 0.574 against 0.583, no difference; the plain form is the simpler one.

## Why this one (and what was not taken)
Four literature scans of 2026-12-23 (`literature/topics/e2e-line-graph/`): the two-sided softmax is the matching rule of trackers and matchers (QDTrack's
bi-softmax, LoFTR and LightGlue's product of both directions; Trackastra normalises per target because cells may divide but not merge). Those are one to one or
one-sided; a lane graph splits AND merges, hence two softmaxes that each allow several, and the minimum. No published number is ours: a direct one- against
two-sided row was found for tracking only.
Tried here before: E274 (a dual softmax on the LONG links of the old chain: junction F1 +0.003 / +0.000, CUT), E287 (a pair head whose control used a dual
softmax: TIE), E302 (a Sinkhorn assignment, never run). Untrained, a column normalisation of base v2's probabilities hurts (topology F1 -0.038 / -0.040,
junction F1 -0.18 / -0.19): the target's side has to be learned.
The pre-test is why the card is this one (2026-12-23, `probe/head_only.txt`, `probe/head_only_short.txt`; 146 VAL frames, one network, a diagnostic):
| target side, fitted on 60 TRAIN frames, the network fixed | topo F1 | junction F1 | P | R | lanes found |
|---|---|---|---|---|---|
| none (the control) | 0.8019 | 0.5445 | 0.500 | 0.599 | 0.761 |
| none, short threshold 0.4 | 0.7937 | 0.5725 | 0.558 | 0.588 | 0.757 |
| none, short threshold 0.5 | 0.7845 | 0.5836 | 0.599 | 0.569 | 0.750 |
| both classes, 324 numbers | 0.7794 | 0.4725 | 0.554 | 0.412 | 0.722 |
| both classes, own projections | 0.7783 | 0.4720 | 0.546 | 0.416 | 0.723 |
| **short class** | **0.8003** | **0.5834** | 0.588 | 0.579 | 0.761 |
| short class, over its largest entry | 0.8012 | 0.5777 | 0.571 | 0.584 | 0.761 |
The first form of this card (both classes) would most likely have lost. A stricter threshold buys the same junctions at a higher price: 0.5 instead of 0.3 reaches
0.584 for topology F1 -0.017 (on all 873 frames +0.038 for -0.019, `probe/thresholds.txt`); the target's side reaches it for -0.002. The table was made with the
option's first, two-class code (commit 8f1c2de8 with `_direct`); `probe/head_only_check.txt` is the short row again with the code that trains.
Measured the same night and NOT taken (diagnostics on E479.a_s0, VAL, no record; `probe/geo.py`, `probe/second_look_*.py`): a learned second look across the lane.
With every kept node moved sideways onto its true lane topology F1 would be 0.841 (within 1.5 m) to 0.868 (within 3 m, with the true heading) instead of 0.804
(146 frames), the largest room there is; but a small read of the maps across the lane, trained on two thirds of the scenes and tested on the others, places the
nodes no better than they are. The features hold no more; that room is the perception's.
Dropped after the card's review: the arm with the close-token step in the training forward (E489.step with `mutual`): what it could have shown lies below the
resolution of two seeds, and E490's layer took the step's false junctions away without a training where it was measured (E481.geo, the champion's recipe).

## Design delta
R4 ("a `none` slot per class"): the short class has a none slot for each end. R1: the minimum is a fixed step with a gradient, no hard choice. R7: thresholds unchanged. R3: one
softmax more a frame, expected below 0.1 ms (a guess; measured in a quiet window, reported, no line). R8: no matching is added.

## Checked before the start (2026-12-23)
On the code that trains (the short class only), by the master chat; reviewed twice by a critic (the card: revise, its points taken in; the code: safe to train on):
- Off = main: two real training steps of E489.tracer's recipe (its stored weights, batch 2, CPU) on main and on this branch: 606 gradients, 0 differences.
- On: six real steps, 307 gradients, all finite, the four new tensors learn (`orig.weight` 3.0, `none_q` 0.05). Of 2621 short targets with a GT predecessor 732 had
  several, after `_direct` 19 (the merges), none lost all. The new likelihood starts at 0.55 beside the sources' 0.05.
- `research tests lane_center` (the fast list): all passed. `test_jtoken.py mutual`: by hand, by loops, the long class bit for bit, 21 mutants fail. The 190 mutants of
  `test_jlive_train` and `--all` follow in a quiet window, before a merge.
- Not checked before the start: `torch.compile` with the option on the GPU (the first minutes of the run show it; if it fails, the arm runs with `compile` 0: the same numbers, a slower run).

## Plan
1. Code on the branch `lane/mutual-wiring` (`net/model/jtoken.py` `agree`, `read_wiring`; `net/loss/loss_jtoken.py` `_direct`, `_target_nll`; `--mutual`). Done, reviewed.
2. After E494.lines_s1 and its reads: mutual_s0; read it against the seed line; mutual_s1 (about 3.05 h each as E489's).
3. Before or beside: the open-end layer on `base` (predict and evaluate, minutes), the reference of question 2.
4. The readings above, the cost in a quiet window, the verdict, the conclusion.

## Seed 0 (2026-12-23, VAL, `research compare` against E489.tracer_s0, a diagnostic)
Topology F1 0.8043 against 0.8031 (+0.0012, -0.0051 .. +0.0073), junction F1 0.5966 against 0.5604, lanes found 0.7756 / 0.7706, F1@1.0 0.8876 / 0.8868, dup_frac
0.0107 / 0.0076, vert100_dp 12.70 / 12.81: no guard broken. The seed line is met (junction F1 above 0.5604, topology F1 above 0.7931): seed 1 is added to `seeds`.

Question 2 on seed 0 (`probe/read_ends.py`, `probe/read_ends_s0.txt`; the 873 VAL frames decoded once more on the GPU: 0.8045 / 0.5974 for `mutual`, the stored
run reads 0.8043 / 0.5966):

| delivered graph | topo F1 | junction F1 | P | R | merges within 6 m P / R |
|---|---|---|---|---|---|
| `base` | 0.8031 | 0.5598 | 0.530 | 0.593 | 0.513 / 0.732 |
| `base` + open-end layer | 0.8033 | 0.6073 | 0.629 | 0.587 | 0.649 / 0.722 |
| `mutual` | 0.8045 | 0.5974 | 0.580 | 0.616 | 0.614 / 0.736 |
| `mutual` + open-end layer | 0.8049 | 0.6327 | 0.656 | 0.611 | 0.708 / 0.726 |
| `mutual`, its source side alone | 0.8046 | 0.5533 | 0.496 | 0.626 | 0.471 / 0.762 |

`mutual` against `base` with the layer: junction F1 -0.010 (-0.033 .. +0.015), at the edge of REPLACED. The layer on `mutual` still adds +0.035 (+0.027 .. +0.045):
ADDS. Both together against `base` with the layer: +0.025 (+0.0003 .. +0.0496). The gain is the target's side, not the training (the source side alone 0.5533).
On the 727 frames the pre-test did not read: 0.5995 against 0.5637. One seed; no label before both.

## Both seeds (2026-12-23, VAL; the judge, `probe/intervals.py`, `probe/thresholds.txt`)
| score | `base` s0 / s1 | `mutual` s0 / s1 | pooled difference (95 %, 22 scenes) |
|---|---|---|---|
| topology F1 | 0.8031 / 0.8017 | 0.8043 / 0.8060 | +0.0027 (-0.0010 .. +0.0071) |
| junction F1 | 0.5604 / 0.5553 | 0.5966 / 0.5892 | +0.0351 (+0.0165 .. +0.0525); s0 +0.0362, s1 +0.0339, each interval above 0 |

Guards, pooled: lanes found 0.7764 against 0.7720, F1@1.0 0.8878 / 0.8864, dup_frac 0.0105 / 0.0083, vert100_dp 12.56 / 12.89: none broken.
QUESTION 1: **HELPS**. The last clause: at the short threshold 0.4 `base` has topology F1 0.7946, already below `mutual`'s 0.8052, so 0.3 is the strictest that counts, and there `mutual` is +0.035.

QUESTION 2 (`probe/read_ends_s0.txt`, `read_ends_s1.txt`), junction F1:
| delivered graph | s0 | s1 | mean |
|---|---|---|---|
| `base` | 0.5598 | 0.5555 | 0.558 |
| `base` + open-end layer | 0.6073 | 0.6022 | 0.605 |
| `mutual` | 0.5974 | 0.5898 | 0.594 |
| `mutual` + open-end layer | 0.6327 | 0.6224 | 0.628 |
| `mutual`, its source side alone | 0.5533 | 0.5548 | 0.554 |

Not REPLACED: `mutual` is 0.011 below `base` with the layer (s0 -0.010, s1 -0.012; the line was 0.010, each interval holds 0). ADDS: the layer brings +0.035 / +0.033 on `mutual`.
Both together are +0.023 above `base` with the layer (s0 +0.025, +0.0003 .. +0.050; s1 +0.020, -0.005 .. +0.043) at topology F1 +0.003.
(a) The mechanism is the expected one: merges within 6 m, precision 0.614 / 0.636 against 0.513 / 0.509, recall 0.736 / 0.705 against 0.732 / 0.727. (c) The gain is the target's side, not
the training: decoded by the source side alone the same network reads as `base`. (e) On the 727 frames the pre-test did not read: 0.5995 / 0.5934 against 0.5637 / 0.5573. (d) The
tracer's graph of these runs is not read; the switch does not touch the tracer.

## Conclusion
HELPS (2026-12-23, two seeds, VAL): when both ends of a short link choose, the lane graph draws fewer false merges at the same lanes. The free clean-up of open ends after
the training (E490's layer) alone brings slightly more (+0.047 against +0.035 junction F1), so `mutual` is no reason for a new network by itself; it is worth taking where a
network is trained anyway, with the layer on top (+0.023 over the layer alone, one of two seeds clear of 0). It goes into the one network of E501. The switch stays, default off. Open: its
time in a quiet window, the 190 mutants of `test_jlive_train` and `--all` before a merge.

## Afterwards (2026-12-23, evening): the headings
E501 (the same switch on the memory network) lost a part of its headings late in the training, and a look back shows the same harm here: the share of VAL nodes whose heading is more than 90 deg off is
0.044 / 0.030 for `mutual` against 0.022 / 0.021 for `base` (`E501_one_network/probe/directions_s0.txt`, `directions_s1.txt`); seed 0's `b_dir` jumped at step 5600 (0.43 at 5800) and healed in the log only.
It did not cost this card's scores (the headings of `base` put in: -0.001 topology F1, -0.003 junction F1). HELPS stands for base v2; on the memory network the wiring brought nothing (E501), so the
switch rests: default off, not taken into the next network.

## Where the code is (2026-12-24)
The switch `mutual` does not enter main (D176: neither adopted nor kept by a decision). The tag `lane_center/E501` keeps its code; a stored run with `mutual` 1 is refused by the present code with that tag's name
(`lane_net.REMOVED`).
