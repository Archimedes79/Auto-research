# E501 One network: the memory, the wiring that both ends choose, the tracer that reads the tokens

The card is the json block below: `research check <problem> E501` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** D241 (the owner in the master chat, 2026-12-23: "Pick the most promising ones and enhance them"; the choice and the order are the agents'; the GPU
busy through the night). **It starts only if** E499 closes as HELPS on two seeds (else its control is no network to build on) and E498 does not close as LOST.

```json card
{
 "id": "E501",
 "title": "One network: the memory, the wiring that both ends choose, the tracer that reads the tokens",
 "question": "on VAL: do the gains that three cards measured one by one on base v2 hold in ONE training: the carried state (E499: topology F1), the two-sided wiring (E498: junction F1 of the lane graph) and the tracer's token read with its own forks and merges (E492 `tok2`: junction F1 of the traced lines)?",
 "hypothesis": "they add for the most part, because they act at different places: the state on what the pyramid sees, the target's softmax on which links are drawn, the token read on where a traced line forks. They can overlap: the state alone already lifts the junction F1 of the lane graph by 0.058 (seed 0), so fewer false merges are left for the wiring to remove. Expected against E499.carried: topology F1 +0.00 to +0.01, junction F1 +0.02 to +0.03; the traced lines with their own marks +0.015 to +0.03 junction F1 over E499.carried's lines at the same topology F1",
 "prediction": 0.003,
 "kind": "compare",
 "control": "memory",
 "seeds": [0],
 "steps": [
  "stage2",
  "predict",
  "evaluate"
 ],
 "arms": {
  "memory": {
   "from": "E499.carried",
   "note": "the control: base v2 with the tracer's loss and the carried state, as stored; seed 0: topo F1 0.8277, junction F1 0.6186"
  },
  "one": {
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
     "mutual": 1,
     "tracer_read": "tok2"
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "E499.carried's settings plus E498's `mutual` 1 and E492's `tracer_read` tok2: two switches, each with a card of two seeds of its own"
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
   "above": 0.8
  },
  {
   "metric": "gate_node_prec_2m",
   "after_step": 8000,
   "below": 0.5
  },
  {
   "metric": "gate_node_rec_2m",
   "after_step": 8000,
   "below": 0.3
  },
  {
   "metric": "gt_cov",
   "after_step": 8000,
   "below": 0.87
  },
  {
   "metric": "n_valid",
   "after_step": 12000,
   "below": 150
  },
  {
   "metric": "in_s",
   "after_step": 10000,
   "above": 0.5
  },
  {
   "metric": "tr_t_curve",
   "after_step": 14000,
   "above": 2.0
  }
 ],
 "note": "READING, written before the numbers; the judge's verdict on topology F1 stands beside it (a TIE is expected). `one` against `memory`, seed against seed and pooled, paired scene bootstrap. QUESTION 1, the lane graph (it reads mostly `mutual`: tok2 left the lane graph of base v2 alone, junction F1 +0.0005): HELPS = junction F1 pooled at least 0.020 higher with its 95 % interval above 0 AND higher on each seed AND topology F1 pooled not more than 0.010 lower AND no guard of the problem broken AND junction F1 pooled at least 0.010 above `memory` decoded again at the strictest short threshold of 0.3, 0.4, 0.5, 0.6 whose pooled topology F1 is not below `one`'s (`E498 probe/thresholds.py`; 0.3 when none is: on base v2 the threshold 0.4 alone bought +0.022 junction F1 for 0.008 topology F1); STRICTER, NOT BETTER = all of it but the last; KEEPS = topology F1 and junction F1 pooled each not more than 0.010 lower AND no guard broken, and neither of the two; LOST = anything else. QUESTION 2, the traced lines (it reads mostly tok2), a diagnostic under the problem's scorer (`road_eval`, `road_score`): `one` with its own marks (`--decode own`) against `memory` with the node head's (`--decode marks`; it has no own marks), system against system: LINES BETTER = junction F1 pooled at least 0.015 higher with its interval above 0 AND higher on each seed AND topology F1 pooled not more than 0.005 lower; the same comparison on base v2 read +0.029 / +0.036 (E492). `one` with `--decode marks` is reported beside it: the training's share against the marks'. QUESTION 3, at delivery, no training: E490's open-end layer on BOTH networks (`probe/read_net.py`): `memory` + layer is the free competitor of the learned wiring (on base v2, seed 0, it read junction F1 0.6073 against `mutual`'s 0.5974). THE WIRING PAYS = the better of `one` and `one` + layer at least 0.010 junction F1 (pooled) above `memory` + layer at a topology F1 not more than 0.005 lower. WHAT FOLLOWS, a proposal to the owner, never an adoption, and none before E500 has said whose gain the memory is (THE MEMORY'S or BOTH; otherwise the memory itself is the question and this card is only a reading): (1) HELPS and THE WIRING PAYS and LINES BETTER: `one` is proposed, with the layer if it adds 0.015 or more. (2) HELPS and THE WIRING PAYS, not LINES BETTER: `carried` + `mutual` without the token read is the network to train next; tok2 costs time and brought nothing here. (3) LINES BETTER, but not (HELPS and THE WIRING PAYS): E499.carried (with the layer if it adds 0.015 or more) is the proposal for the lane graph; whether the traced lines are worth `one` in its place is a question for the owner, with both graphs beside each other. (4) neither: E499.carried is proposed, both switches stay with their own cards. LOST: as (3) or (4), and `carried` + `mutual` alone tells the two apart only if the wiring is still wanted. BESIDE, no label: whose gain the state's is on this network (`E499 probe/state_off.py`), the cost of an empty state, precision and recall of merges and splits, the share of steps whose pyramid gradient is clipped (the target's likelihood `in_s` adds to a gradient that is often at its limit of 3.0, which shrinks the shares of the tracer's and the pixel loss). SEEDS: the card starts with seed 0; seed 1 is added to `seeds` and started unless seed 0 reads topology F1 below 0.8177 or junction F1 below 0.6086 or breaks a guard: then the card is STOPPED ON ONE SEED, which is no LOST (at a true effect of zero that line stops one run in four). Noise: the junction F1 of one recipe moves by about 0.011 (standard deviation) from seed to seed. COST: the ms is measured in a quiet window: the state's step and the token read are not in the record. VAL was read often and 22 scenes make the bootstrap narrow. TEST is not touched; no champion change without the owner"
}
```

## The network
No new code: the branch `lane/one-network` holds E499's and E498's code in one line of commits (the union of the two, checked line by line on 2026-12-23), `tracer_read` is on `main`.
Frozen camera + radar features and the carried state enter one pyramid; the node head, the tokens, the self-attention and the wiring that both ends choose give the lane
graph; the tracer walks on the same pyramid, reads the tokens near and far and says itself where a line forks. One training, one loss sum, from the features to both
outputs differentiable (R1); what stays a rule is named in E490, E492 and `DESIGN.md`.

## Checked before the start (2026-12-23)
- The branch is the union of `lane/carried-state` and `lane/mutual-wiring`: what it adds to the second is what the first adds to `main`, line by line, but for the three option lists that both extend.
- Two real training steps on the CPU (`probe/cpu_one.json`) with all three switches (E499.carried_s0's stored weights, batch 2, the tracker's loss from step 1; `E499 probe/cpu_step.py`): finite, 323 tensors; the state's entrance,
  the target's likelihood (`in_s` 0.76 / 1.11 at its random start) and the tracer's read all have a gradient; without one are only the old link layers of B' that no run of this recipe uses.
- `research tests lane_center` (the fast list) and `test_jtoken mutual`: passed on this branch. The mutants of `test_jlive_train` and `--all`: in a quiet window, before a merge.
- Reviewed by a critic (cards and code, 2026-12-23): revise; every point taken in: the threshold clause, the free competitor (question 3), what follows for each answer, E500 first in the proposal, an
  interval for the lines, the kill rule on `in_s`, the one-seed stop. Not tried: the three together with `torch.compile` on the GPU (the first minutes of the run show it).
- `probe/read_net.py` tried on 9 frames with three networks, one of them with the state.

## Design delta
None of its own: those of E492, E498 and E499.

## Seed 0 (2026-12-23, VAL; diagnostics but for the run's own record): STOPPED ON ONE SEED
Topology F1 0.8212 against 0.8277 (-0.0065, -0.0125 .. +0.0001), junction F1 0.6041 against 0.6186: below the stop line of 0.6086, so seed 1 is not trained and no label is given.

| graph (`probe/read_one_s0.txt`, `tracer_s0_score.log`) | topo F1 | junction F1 | P | R |
|---|---|---|---|---|
| `memory` | 0.8277 | 0.6188 | 0.607 | 0.631 |
| `memory` + open-end layer | 0.8277 | 0.6601 | 0.698 | 0.626 |
| `one` | 0.8212 | 0.6038 | 0.609 | 0.599 |
| `one` + open-end layer | 0.8216 | 0.6347 | 0.679 | 0.596 |
| lines of `memory`, the node head's marks | 0.8590 | 0.6674 | 0.651 | 0.685 |
| lines of `one`, the node head's marks | 0.8613 | 0.6739 | 0.669 | 0.679 |
| lines of `one`, own marks | 0.8620 | 0.6902 | 0.685 | 0.696 |

Question 3: `one` + layer against `memory` + layer: junction F1 -0.025 (-0.065 .. +0.009). The wiring does not pay on the memory.
Question 2: the lines with own marks against `memory`'s: junction F1 +0.0228 (+0.0049 .. +0.0424), topology F1 +0.0030 (`probe/lines_own_s0.json`): over the line on this seed. With the node
head's marks +0.0065 (-0.0115 .. +0.0252): most of the gain is the tracer's own word on where a line forks.

### The headings broke (`probe/directions.py`, `repaired.py`, `recover*.py`, `who_turns.py`)
The training log shows it first: from step 16900 on `b_dir` (1 - cos of the node heads' heading) rose from 0.005 to about 0.09 and `gt_cov` fell from 0.995 to 0.96, and neither came back.
On every fourth VAL frame, the share of the cells with a GT node whose heading is more than 90 deg off:

| run | all | with the car | oncoming | across |
|---|---|---|---|---|
| base v2, `E489.tracer` s0 / s1 | 0.022 / 0.021 | 0.004 / 0.004 | 0.012 / 0.009 | 0.054 / 0.050 |
| `E492.tok2` s0 / s1 | 0.021 / 0.022 | 0.004 / 0.002 | 0.012 / 0.013 | 0.050 / 0.054 |
| `E499.carried` s0 / s1 | 0.017 / 0.017 | 0.005 / 0.002 | 0.013 / 0.014 | 0.034 / 0.037 |
| `E498.mutual` s0 / s1 | 0.044 / 0.030 | 0.053 / 0.014 | 0.023 / 0.029 | 0.055 / 0.051 |
| `E501.one` s0 | 0.052 | 0.006 | 0.120 | 0.034 |

- All three runs with `mutual` are worse than all six without it, in Boston (right-hand traffic) as in Singapore. Two of the three broke visibly in the log: E498 s0 from step 5600 (its log healed later),
  E501 too late to heal.
- What it cost, an estimate: with the memory network's heading put into the 8.6 cells a frame where the two disagree by more than 90 deg, `one` reads 0.8246 / 0.6096, with the layer 0.8249 / 0.6431:
  +0.003 topology F1, +0.008 junction F1. It stays 0.017 below `memory` + layer. In E498 s0 the same repair changes nothing (-0.001 / -0.003).
- A guess that was wrong: that 1 - cos cannot turn a heading back that is 180 deg off, its pull being zero there. The node loss alone heals the net in 100 steps at 1e-4 and in 200 at 1e-5, with
  1 - cos as with |raw - t|^2 / 2, and so does the whole loss with a fresh optimiser at 1e-4, batch 2 (0.053 to 0.018 in 100 steps; one arm, stopped there).
- Which term turns (`who_turns_s0.txt`, 30 batches of 2): on the 487 cells beyond 135 deg only the direction loss pulls, weakly, and no other term holds them. On the 56 cells between 45 and
  90 deg the "none" terms push away from the GT heading, and the target side's is the largest of them (-17 against +12 of the direction loss). A sill, but few cells: a hint, no proof.
- Open: why the last 3000 steps did not heal it (the late rate, the optimiser's state, the clipping).

## Conclusion
Stopped on one seed. The three gains do not add: the two-sided wiring brings nothing on top of the memory and the free open-end layer, and it harms the headings in every run that has it. It rests
(E498's switch stays off). The memory and the token-reading lines go on without it: E502.

**After E502 (2026-12-24):** its seed 1 turned headings too (0.029), without `mutual`. So the wiring is not the whole cause; see E502, "Both seeds".

**Logs (D247, 2026-12-28).** The `.log` outputs that were below `probe/` are out of git: 3 files, unchanged and under the same names, in
`<runs>/lane_center/_kept/E501/`.
