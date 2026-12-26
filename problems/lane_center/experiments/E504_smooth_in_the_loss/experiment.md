# E504 Smooth, stable and clean lanes by the loss

The card is the json block below: `research check <problem> E504` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E504",
 "title": "Smooth, stable and clean lanes by the loss",
 "question": "on VAL: do the memory network's (E499) lanes sway less when the loss along their curves pays a wrong direction in proportion to its angle (`curve`), can the step that moves the nodes onto the pixel map then go, and does the same form on the node head's own heading (`both`) add anything?",
 "hypothesis": "`curve`. What sways (`probe/sway.py`, every 6th VAL frame, seeds 0 / 1): the delivered lanes run 3.12 / 3.10 deg off the true lane beside them. With the nodes put on the lane it is 2.21 / 2.19, with their headings put right 2.75 / 2.76, with both 1.32 / 1.30: the sway is made mostly by linked nodes that miss the lane by different amounts (0.16 m in the median, 0.46 m at 80 %), less by their headings. The curve loss sees exactly that, but its direction term is 1 - cos a, whose pull at 3 deg is a twentieth of its largest; as the length of the difference of the two directions it is fourteen times as strong there (`loss_qgraph.chord`), about a quarter of the pull of the distance term on the same nodes at 3 m between them. Can a loss reach it? On the TRAIN frames (`probe/headroom_s0.txt`, 201 of them) the nodes miss the lane by 0.07 m in the median, less than half of VAL's, and the lanes still sway 2.49 deg: four fifths of the sway is left over by the training itself, the rest and most of the misses belong to new places. Expected: neighbours agree on the side on which they miss, sway 2.7 to 2.9 (the whole memory brought 0.35), topology F1 the same or a little higher. THE SNAP (`probe/without.py`, every 3rd VAL frame): today the output moves the nodes onto the network's own pixel map and turns them along their links. Left out, topology F1 is 0.0055 / 0.0031 HIGHER, junction F1 0.002 / 0.002 higher, F1@0.5 0.003 / 0.006 higher, and what rises is the sway, 3.13 to 3.33 / 3.09 to 3.32 deg, and a little `vert100_dp`, 11.85 to 11.97 / 11.50 to 11.74: a step that is there for smoothness alone, which is what the loss should give. The other steps are needed (left out, topology or junction F1 falls by 0.008 to 0.12). `both`: the node head's heading, on its raw vector: |raw - t|, whose gradient has the same size at every angle, so that a small error is paid as well and a heading that has turned round is called back. Small errors: on TRAIN the node head's own headings (without the snap) are 1.7 deg off in the median, where 1 - cos is 0.0004; the curve reads them, so this half may add to the smoothness. Turned headings: E499.carried has few (0.017 of the cells, most far away and at a low score) and its two trainings were calm, so little is expected there on this recipe; NOT KNOWN: what it does where the raw vector is short (length about 1 in place of 9: the later losses pull at the heading about nine times harder; the length is logged). It is a different form from E501's `vector` (the squared difference, which was level with 1 - cos there); E501 also showed that 1 - cos can turn a heading back when the optimiser starts afresh",
 "prediction": 0.003,
 "kind": "compare",
 "control": "memory",
 "seeds": [
  0,
  1
 ],
 "steps": [
  "stage2",
  "predict",
  "evaluate"
 ],
 "arms": {
  "memory": {
   "from": "E499.carried",
   "note": "the control: the memory network as stored; topo F1 0.8277 / 0.8251, junction F1 0.6186 / 0.5951 (0.6601 / 0.6501 with the open-end layer), sway on all 873 frames 3.140 / 3.106 deg (`probe/sway_control_full.txt`)"
  },
  "curve": {
   "set": {
    "stage1": {
     "fork_loss": "all"
    },
    "stage2": {
     "fork_loss": "all",
     "node_d": 128,
     "head_d": 128,
     "head_ffn": 256,
     "ctx_append": "4,8",
     "deliver_layers": "skipgap",
     "tracer_weight": 1.0,
     "tracer_start": 6000,
     "tracer_ramp": 2000,
     "tracer_ego": 0.15,
     "compile": 1,
     "carried": 1,
     "dir_loss": "curve"
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "E499.carried's settings plus one switch, `dir_loss` curve: the direction term of the curve loss"
  },
  "both": {
   "set": {
    "stage1": {
     "fork_loss": "all"
    },
    "stage2": {
     "fork_loss": "all",
     "node_d": 128,
     "head_d": 128,
     "head_ffn": 256,
     "ctx_append": "4,8",
     "deliver_layers": "skipgap",
     "tracer_weight": 1.0,
     "tracer_start": 6000,
     "tracer_ramp": 2000,
     "tracer_ego": 0.15,
     "compile": 1,
     "carried": 1,
     "dir_loss": "both"
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "`curve` plus the same form in the node head's direction loss (`dir_loss` both)"
  }
 },
 "rule": {
  "max_seed_spread": 0.01
 },
 "kill": [
  {
   "metric": "nll_s",
   "after_step": 10000,
   "above": 0.5
  },
  {
   "metric": "curve",
   "after_step": 12000,
   "above": 1.0
  },
  {
   "metric": "gate_node_prec_2m",
   "after_step": 8000,
   "below": 0.5
  },
  {
   "metric": "gt_cov",
   "after_step": 8000,
   "below": 0.8
  },
  {
   "metric": "n_valid",
   "after_step": 12000,
   "below": 150
  },
  {
   "metric": "tr_t_curve",
   "after_step": 14000,
   "above": 2.0
  },
  {
   "metric": "b_dir",
   "after_step": 8000,
   "above": 0.3
  }
 ],
 "note": "READING, written before the numbers. The judge's verdict on topology F1 stands beside it (a TIE is expected and refutes nothing). All against `memory`, 873 VAL frames. NOT LOST = topology F1 pooled at most 0.005 lower and junction F1 pooled, with E490's open-end layer on both (`E501 probe/read_net.py`), at most 0.010 lower. SMOOTHER = the sway (`probe/sway.py --step 1 --control`, as delivered) pooled over both seeds at least 0.25 deg lower with its paired scene interval below 0, and at least 0.15 lower on each seed, on at most 2 % less matched length (the sway counts only length that has a true lane of its direction within 1.5 m; the control matches 496 / 488 m a frame). The noise: a neutral switch (E502.lines) moved it by +0.01 / +0.10, one interval is about +-0.11 wide. Beside it: the share of the length within 3 deg (control 0.717 / 0.722) and the mean angle below 12 deg (2.17 / 2.14), where this loss acts; `vert100_dp` (12.19 / 12.17). The scorer's own heading error is not the measure: 56 to 58 % of it comes from the 3 % of the length that lie nearer to a crossing or oncoming lane, two thirds of them right beside their own. THE SNAP GOES (`probe/without.py --step 1 --forms all \"without snap\"`) = an arm without the snap has, on each seed, a sway and a `vert100_dp` at most those of `memory` with it, and topology and junction F1 at most 0.002 below its own with it. THE NODE HALF STAYS = `both` NOT LOST against `curve` as well, and the share of headings more than 90 deg off (`E501 probe/directions.py --step 4`; control 0.0168 / 0.0170, the best of any form so far 0.0148) at least 0.002 below that of `curve` on each seed (at the seed noise: a hint, no proof), or a sway pooled at least 0.10 lower than `curve`'s with its interval below 0; else the simpler `curve` is the form that goes on. PAID BY LONGER LINKS? The same miss turns a longer link less, so the term could favour links that skip a node: `dup_frac`, junction precision and the row `without skip` of `without.py` are read for both arms; junction precision without the skip layer more than 0.03 below the control's says yes. CALM = no logged row of `b_dir` above 0.03 after step 15000 (both control seeds are); two calm seeds on a recipe that was always calm show no gain in stability, and none is claimed. SEEDS: `curve` seed 0, `both` seed 0; `curve` gets seed 1 when its seed 0 is NOT LOST and at least 0.15 deg smoother; `both` when its seed 0 is NOT LOST and lies below `curve`'s seed 0 by 0.002 in the turned headings or by 0.05 deg in the sway. WHAT FOLLOWS on both seeds: `curve` NOT LOST and SMOOTHER: it goes into the recipe of the next trainings and is proposed to the owner with the next champion; with THE SNAP GOES the output loses that step in the same proposal. Not SMOOTHER: read the arm's sway on TRAIN (`without.py --split train`); lower there and not on VAL, it is the features of new places and the front network's matter (E505); not lower there either, the form is not strong enough and its weight is the next question. TIME: no layer is added; without the snap one goes."
}
```

**Start authority:** D243 (the owner, 2026-12-25: the unstable training, the clean-up and the smooth lines should "make it somehow into the network, maybe with a loss"); D241 (order and choice of trainings are the agents').
**Before the start:** `lane/memory-merge` is on main, E503 has read its times, the code review is accepted, the control's sway on all 873 frames is in `probe/`.
**Checked (2026-12-25):** the mutant suites (199 of 199), the CPU step off (0 differences from main) and on (`probe/cpu_step.txt`). Open: E503's times, the 200 steps on the GPU (it has to be free: a run needs 8 GB).

## The change
`--dir-loss curve | both` (default off: the old losses, bit for bit). One function, `loss_qgraph.chord`: the length of a difference of two directions, sqrt(d^2 + 0.05^2) - 0.05 (the rounding keeps the tip, below about 3 deg, from jittering).
- `curve`: `curves.lane_cost`, DIR_W 2 sin(a / 2) at every sample of a link's curve in place of DIR_W (1 - cos a). Cost at 2 / 4 / 8 / 60 / 180 deg: 0.0055 / 0.018 / 0.049 / 0.48 / 0.98 in place of 0.0003 / 0.0012 / 0.0049 / 0.25 / 1.0.
  Its pull is larger than the old one below 60 deg and smaller above: a loss for small angles.
- `both`: also `loss_qgraph.node_loss`, 0.5 |raw - t| on the node head's raw vector in place of 0.5 (1 - cos). `b_len5`, `b_len50` log the length of the raw vectors.
- No layer, no parameter, no time per frame.

## What was tried first and what is left out
- The review of the first card (2026-12-25) asked where the error comes from before a loss is trained: `probe/sway.py`, `probe/without.py`. They changed the measure (the sway, not the scorer's heading error), split the
  switch in two, and put the snap into the question. Its second round asked for the TRAIN frames (`headroom_s0`), the matched length and the noise of the sway.
- The nodes' place on new roads (0.16 m off in the median against 0.07 on TRAIN; put right, F1@0.5 would rise from 0.76 to 0.90) is no matter of this loss: E505.
- The close-token step inside the training (`token_nms`; the first card's arm `clean`) is left out: in all six seed pairs on record (E481, E489, E493) the lines got more restless with it (heading error +0.10 to
  +0.45 deg, `vert100_dp` +0.39 to +0.76), and junction F1 fell. The step itself is needed: without it topology F1 falls by 0.018 / 0.015. How the network can learn not to make close tokens stays open.
- The skip-link, gap and open-end layers act on the wiring; a loss for them is not in this card.

## Design delta
- The curves' direction term (and with `both` the node head's): "the length of the difference of the two directions" in place of "1 - cos"; with THE SNAP GOES step 2 of the delivery (`output_snap`) leaves. Only with an adoption by the owner.

## Plan
Code: `lane/smooth-loss` (losses, option, 7 mutants, the known values of both terms). Before the start: the mutant suites of the changed files, a CPU step with the option off (E499.carried's step, bit for bit) and one with it on,
200 steps on the GPU. Budget: about 3.3 h a run, two runs, four if both go on; the readers after each run about 15 minutes.

## Read so far: `curve`, seed 0 (2026-12-26, `probe/sway_curve_s0.txt`, `probe/without_curve_s0.txt`; one seed, no verdict)
| 873 VAL frames, seed 0 | topology F1 | junction F1, open-end layer on | F1@0.5 | sway (deg) | `vert100_dp` |
|---|---|---|---|---|---|
| `memory` as delivered | 0.8277 (E503: 0.8281) | 0.6569 (E503) | 0.752 | 3.140 | 12.19 (11.85 with the layer, every 3rd frame) |
| `curve` as delivered | 0.8260 | 0.6510 | 0.755 | 3.101 | 12.06 (11.55 with the layer) |
| `curve` without the snap, with the layer | **0.8335** | 0.6525 | **0.766** | **3.012** | **11.46** |
| `memory` without the snap, with the layer (every 3rd frame) | 0.8355 (0.8300 with it) | 0.6594 | 0.758 | 3.325 (3.130 with it) | 11.97 |

- **NOT LOST: yes** (topology F1 -0.0017, junction F1 with the layer -0.006). **CALM: yes** (`b_dir` at most 0.010 after step 15000). **SMOOTHER: no.** -0.039 deg (-0.090 .. +0.006) as delivered; the bar was
  -0.15 on a seed. So by the card's rule `curve` gets no seed 1 for its smoothness.
- **THE SNAP GOES: yes on this seed.** Without the snap `curve` sways less than `memory` with it (3.012 against 3.140), has fewer vertices, and its topology F1 is 0.0076 HIGHER than with it (bar: at most 0.002
  below), junction F1 +0.0015. For `memory` the snap bought 0.2 deg of smoothness; for `curve` it costs 0.065. The loss did what the step was there for; as delivered the step hides it.
- The reading asks for "each seed", and the seed rule gives none: the two were written without seeing that they can part. Seed 1 of the form that goes on (`curve`, or `both` by its own reading) is therefore started for THE
  SNAP GOES alone, its bars unchanged; SMOOTHER stays refuted for `curve` whatever seed 1 says. This is decided after seed 0 was seen and is said wherever the result is used.

## Read so far: `both`, seed 0 (2026-12-26, `probe/sway_both_s0.txt`, `sway_both_curve_s0.txt`, `without_both_s0.txt`, `directions_s0.txt`; one seed, no verdict)
| 873 VAL frames, seed 0 | topology F1 | junction F1, open-end layer on | F1@0.5 | sway (deg) | `vert100_dp` |
|---|---|---|---|---|---|
| `both` as delivered | 0.8339 | 0.6502 | 0.756 | 2.976 | 11.85 (11.40 with the layer) |
| **`both` without the snap, with the layer** | **0.8409** | 0.6508 | **0.767** | **2.827** | **11.21** |

(`memory` and `curve`: the table above.)
- **NOT LOST: yes** against `memory` (topology F1 +0.0062, junction F1 with the layer -0.0067) and against `curve` (+0.0079, -0.0008). **CALM: yes** (`b_dir` at most 0.009 after step 15000, no rollback).
- **SMOOTHER: on this seed yes, pooled open.** -0.165 deg (-0.242 .. -0.093) as delivered: over the bar of a seed (0.15). The pooled bar (0.25) then needs -0.335 on seed 1, which nothing here makes likely.
- **THE NODE HALF STAYS: yes on this seed, by the sway:** 0.125 deg lower than `curve` (-0.214 .. -0.041). Not by the turned headings (0.0163 against 0.0167; the bar was 0.002). It cannot be
  completed: the rule pools both seeds and `curve` gets no seed 1.
- **THE SNAP GOES: yes on this seed,** clearer than for `curve` in the sway, alike in the score: without the snap 2.827 deg against `memory`'s 3.140 with it (read without the open-end layer; about 3.12 with the layer), `vert100_dp` 11.21, its own topology F1 +0.0069 and junction F1 +0.0006 against the form with the snap.
- **PAID BY LONGER LINKS: no.** `dup_frac` 0.0062 (`memory` 0.0087), junction precision without the skip layer 0.469 (`memory` 0.440); the skip layer itself is still needed (junction F1 0.548 without it).
- What it leaves: with the nodes put on the true lane it would sway 2.12 deg (`memory` 2.23), with places and headings right 1.24 (1.31). The nodes' miss (0.163 m in the median) has not moved: that is the front network's part.
- By the card's seed rule (`both` NOT LOST and at least 0.05 deg below `curve`'s sway) `both` gets seed 1, started 2026-12-26 06:04 from the same snapshot. `curve` gets none; the documented exception above is not used.

## `both` on both seeds (2026-12-26; `probe/lost_both.txt`, `sway_both_s1.txt`, `sway_both.txt`, `without_both_s1.txt`, `headroom_both.txt`)
Seed 1 ran 06:04 to 12:07: it stopped at step 4,316 by a failed read of the disk (ENOMEM), went on from step 4,000, and stood still from 09:08 to 11:46 while the PC slept.
| 873 VAL frames, seed 0 / 1 | topology F1 | junction F1, open-end layer on | F1@0.5 | sway (deg) | `vert100_dp` |
|---|---|---|---|---|---|
| `memory` as delivered (the junctions, the layer: E503.memory) | 0.8277 / 0.8251 | 0.6567 / 0.6518 | 0.752 / 0.754 | 3.140 / 3.106 | 12.19 / 12.17 |
| `both` as delivered | 0.8339 / 0.8254 | 0.6510 / 0.6375 | 0.756 / 0.754 | 2.976 / 3.082 | 11.85 / 12.02 |
| `both` without the snap, with the layer | 0.8409 / 0.8338 | 0.6508 / 0.6382 | 0.767 / 0.767 | 2.827 / 2.966 | 11.21 / 11.37 |

The junctions' `memory` row is E503.memory: E499.carried's weights with the start rule in the read, which `both` has in its file too; as the card names the control, without that rule, it reads 0.6601 / 0.6501.
- **NOT LOST: NO, on the bar.** Topology F1 pooled +0.0033. Junction F1 with the layer, pooled, bar -0.010: against the control as the card names it -0.0109; against the same weights with the start rule on both
  -0.0100 (-0.032 .. +0.013); in the way seed 0 was read above (`without.py` against E503's score) -0.0103. The card's own wording decides, so no. The interval is far wider than the bar: 22 scenes cannot tell this loss from none, nor from
  a real one of twice the size.
- **SMOOTHER: NO.** Pooled -0.094 deg (-0.140 .. -0.051), seed 1 alone -0.024 (-0.083 .. +0.030); the bars were -0.25 and -0.15 on each seed. The gain of seed 0 did not come back. A real but small effect.
- **THE SNAP GOES: yes on both seeds:** without it 2.827 / 2.966 deg against `memory`'s 3.140 / 3.106 with it, fewer vertices, and its own topology F1 0.007 / 0.008 higher than with it, junction F1 +0.001 on both.
- **THE NODE HALF STAYS:** cannot be read (`curve` has no seed 1). **CALM: yes** (`b_dir` at most 0.010 after step 15,000). **PAID BY LONGER LINKS: no** (junction precision without the skip layer 0.469 / 0.471, `dup_frac` 0.006 / 0.007).
- **On TRAIN** (201 frames, the question for the case Not SMOOTHER): as delivered 2.39 / 2.46 deg against 2.46 / 2.49: hardly lower there either. Without the snap 2.18 / 2.44 against 2.59 / 2.69: the loss does reach the network,
  and the snap, which moves the nodes onto the pixel map afterwards, takes most of it away again. So on the network's own lanes the form works; it is too weak where the lanes are handed over with the snap.

## Conclusion
**2026-12-26: the length form of the direction loss does not go into the recipe.** `curve` (seed 0) and `both` (seeds 0, 1) sway a little less, `both` pooled by 0.09 deg of 3.1, a third of what the card asked for, and `both`
reads a hundredth of junction F1 lower, on the bar. The judge has no verdict: `curve` seed 1 was not started, by the card's own rule. What stays from it:
- The map snap costs topology F1 on every network read so far (0.003 to 0.008) and is there for smoothness alone; with this loss the lanes without it are smoother than the champion's with it. As a pair (loss in, step out) the
  gain in topology F1 is about 0.011 against the champion at 0.010 less junction F1: just at two bars, not past them. E507, which would have measured it as a delivery, needed NOT LOST and closes unread.
- Smoother lanes need the nodes nearer to the lane (0.16 m off in the median on VAL, 0.07 on TRAIN; put right, the sway falls to 2.1 deg). That is a matter of new roads: E506 (more drives), E505 (the front network).
- Next for this loss, only if E506 leaves the sway where it is: its weight, trained and delivered without the snap.
