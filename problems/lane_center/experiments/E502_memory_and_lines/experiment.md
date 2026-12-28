# E502 The memory network whose lines read the tokens and fork by themselves

The card is the json block below: `research check <problem> E502` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** D241 (the owner in the master chat, 2026-12-23: "Pick the most promising ones and enhance them"; the choice and the order are the agents'; the GPU
busy through the night). **It starts only if** E500 reads THE MEMORY'S or BOTH; if E500 asks for its seed 1, that run goes first.

```json card
{
 "id": "E502",
 "title": "The memory network whose lines read the tokens and fork by themselves",
 "question": "on VAL: does the network with the carried state (E499) give better traced lines when its tracer reads the lane head's tokens and says itself where a line forks and merges (E492 `tok2`), and does its lane graph stay what it is?",
 "hypothesis": "yes to both. E501 trained the two with a third switch, the two-sided wiring (`mutual`), on one seed. Its lines had the best junction F1 read so far (own marks 0.8620 / 0.6902; the memory's lines with the node head's marks 0.8590 / 0.6674: junction F1 +0.023, +0.005 .. +0.042). Its lane graph lay below the memory's: topology F1 -0.0065 (-0.0129 .. -0.0001), junction F1 -0.015 (-0.055 .. +0.019: not shown). From step 16900 on it turned the heading of one oncoming node in eight around and did not heal. The switch that goes is `mutual`, for two reasons. It does not pay on the memory: with E490's layer on both it stays 0.025 junction F1 behind, by an estimate 0.017 with the headings put right (`E501 probe/repaired.py`). And it harms the headings: the share of VAL nodes more than 90 deg off is 0.030, 0.044 and 0.052 in the three runs with it, 0.021 to 0.022 in the four of base v2 and tok2, 0.017 in the two of the memory. NOT KNOWN: why E501 stayed broken (its whole loss heals the headings within 100 steps when the optimiser starts afresh at 1e-4: the late rate, the optimiser's state or the clipping are open, and this run shares all three), and whether a part of the lane graph's deficit comes from `carried` and tok2 together, which stay. On base v2 tok2 moved the lane graph by -0.003 topology F1 and +0.0005 junction F1 (pooled) and the lines by +0.029 / +0.036 junction F1 (seed 0 / seed 1)",
 "prediction": -0.002,
 "kind": "compare",
 "control": "memory",
 "seeds": [0, 1],
 "steps": [
  "stage2",
  "predict",
  "evaluate"
 ],
 "arms": {
  "memory": {
   "from": "E499.carried",
   "note": "the control: base v2 with the tracer's loss and the carried state, as stored; topo F1 0.8277 / 0.8251, junction F1 0.6186 / 0.5951"
  },
  "lines": {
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
     "tracer_read": "tok2"
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "E499.carried's settings plus one switch, E492's `tracer_read` tok2; E501.one without `mutual`"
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
   "metric": "tr_t_curve",
   "after_step": 14000,
   "above": 2.0
  }
 ],
 "note": "READING, written before the numbers; the judge's verdict on topology F1 stands beside it (a TIE is expected). `lines` against `memory`, seed against seed and pooled, paired scene bootstrap. QUESTION 1, the traced lines, a diagnostic under the problem's scorer (`road_eval`, `road_score`, `E501 probe/lines_pair.py`): `lines` with its own marks (`--decode own`) against `memory` with the node head's (`--decode marks`; it has no own marks), system against system: LINES BETTER = junction F1 pooled at least 0.015 higher with its 95 % interval above 0 AND at least 0.010 higher on seed 1 alone AND topology F1 pooled not more than 0.005 lower. `lines` with `--decode marks` is reported beside it: the training's share against the marks'. QUESTION 2, the lane graph as it would be delivered, with E490's open-end layer on BOTH networks (`E501 probe/read_net.py`; the seed noise of the junction F1 is about half as large there, standard deviation 0.006 of three pairs, against 0.011 without the layer): KEEPS = topology F1 pooled not more than 0.010 lower AND junction F1 with the layer pooled not more than 0.010 lower AND no guard of the problem broken other than the raw junction F1's; that guard (0.010, without the layer) is reported to the owner as it falls. LOST = anything else. QUESTION 3, the headings (`E501 probe/directions.py --step 4`: the share of the VAL cells with a GT node whose heading is more than 90 deg off): WHOLE = at most 0.025 on each seed that ran (above all six healthy networks, 0.017 to 0.022, two of them with a token read; below all three with `mutual`, 0.030 to 0.052); BROKEN = above it on any: then the break is not the two-sided wiring's alone, its cause comes first (ready for it: the direction loss `vector` of `E501 probe/recover.py`, whose pull does not vanish at 180 deg), and neither answer above leads to a proposal of `lines`. It does not hold back E499.carried, which stands on E499 and E500. WHAT FOLLOWS, a proposal to the owner, never an adoption: (1) WHOLE, KEEPS and LINES BETTER: `lines` is the one network that is proposed, its lane graph with E490's layer, its lines as the second output. (2) WHOLE and KEEPS, not LINES BETTER: E499.carried is proposed; the token read costs time and brought nothing beside the memory. (3) LOST: E499.carried is proposed for the lane graph; when the lines are better, both networks' graphs go to the owner beside each other. START: only when E500 reads THE MEMORY'S or BOTH; when E500 asks for its seed 1, that run takes the slot first; when E500 gives the gain to the entrance, this card does not start. SEEDS: the card starts with seed 0; seed 1 is added to `seeds` and started unless seed 0 reads topology F1 below 0.8177, or junction F1 with the layer below 0.640 (the memory's mean 0.655 less 0.015), or breaks a guard other than the raw junction F1's, or is BROKEN: then the card is STOPPED ON ONE SEED. E501.one's lines of seed 0 were seen before this card was written (the 0.015 line is older than they are), and this seed 0 is no rerun of them (another start of the token head): seed 1 carries the weight. BESIDE, no label: whose gain the state's is on this network (`E499 probe/state_off.py`), precision and recall of merges and splits, turns found, `b_dir`, `gt_cov` and `clip_nodes` in the training log. COST: the ms is measured in a quiet window: the state's step and the token read are not in the record. VAL was read often and 22 scenes make the bootstrap narrow. TEST is not touched; no champion change without the owner"
}
```

## The network
No new code. Frozen camera + radar features and the carried state enter one pyramid; the node head, the tokens, the self-attention and the sources' successor choice give the lane graph; the tracer walks on the
same pyramid, reads the tokens near and far and says itself where a line forks or merges. One training, one loss sum, and the losses of both outputs reach every trained
module (R1; the seeds, the stop and the join of the traced lines stay rule steps, see E492). Against E501 one switch, one softmax and one loss term fewer (R3).

## Checked before the start
- Every option was trained before: `carried` with the tracer's loss in E499, `tracer_read` tok2 in E492, the two together (with `mutual`) in E501, all with `torch.compile`.
- Reviewed by a critic (card, 2026-12-23): revise; every point taken in: the junction F1 is read with the layer (0.015 without it stood against the problem's guard of 0.010), the start
  condition on E500, the line of question 3 from nine networks in place of two, seed 1's own line in question 1, what is not known about the break.
- To look at in the first minutes: the log must name the token head ff4c8576aa93 (as E499.carried_s0 and E492.tok2_s0) and the start state cce9f04565fa (as E499.carried_s0); the code of this branch is newer than theirs.
- The number E502 was first given to a training with restarts of the state; it was withdrawn before its start (the start rule of E499's card needs no training) and nothing of it was committed.

## Design delta
None of its own: those of E492 and E499.

## The runs
- Seed 0: 2026-12-23, 23:38 to 2026-12-24, 02:58; seed 1: 03:22 to 06:41; no fault. Both start as their control does: seed 0 token head ff4c8576aa93 and start state cce9f04565fa, seed 1 cceb4fc96c03 and
  874f753497b4, each with the first batch of `E499.carried` of the same seed.
- After seed 0 was read, `read_net.py` and `lines_pair.py` learned to pool seeds; nothing else in them changed. The reading of both seeds computed seed 0 again: the same numbers in every digit.

## Seed 0 (2026-12-24, VAL, 873 frames, 22 scenes; diagnostics but for the run's own record)
No stop line is crossed (topology F1 >= 0.8177, junction F1 with the layer >= 0.640, off90 <= 0.025, the other guards): seed 1 is trained.

| graph (`probe/read_s0.txt`, `lines_*_s0.json`) | topo F1 | junction F1 | P | R |
|---|---|---|---|---|
| `memory` | 0.8277 | 0.6188 | 0.607 | 0.631 |
| `memory` + open-end layer | 0.8277 | 0.6601 | 0.698 | 0.626 |
| `lines` | 0.8247 | 0.6053 | 0.598 | 0.613 |
| `lines` + open-end layer | 0.8248 | 0.6479 | 0.692 | 0.609 |
| traced lines of `memory`, the node head's marks | 0.8590 | 0.6674 | 0.651 | 0.684 |
| traced lines of `lines`, the node head's marks | 0.8608 | 0.6732 | 0.656 | 0.691 |
| traced lines of `lines`, own marks | 0.8614 | 0.6862 | 0.669 | 0.704 |

- The traced lines, own marks against `memory`'s: junction F1 +0.0188 (-0.0040 .. +0.0444), topology F1 +0.0024 (-0.0028 .. +0.0078). Over the 0.015, but the interval holds 0: open until both seeds are pooled.
  With the node head's marks +0.0058 (-0.0126 .. +0.0283): as in E501, most of it is the tracer's own word on where a line forks.
- The lane graph with the layer on both: topology F1 -0.0029 (-0.0104 .. +0.0045), junction F1 -0.0122 (-0.0473 .. +0.0200). Inside the noise, the junction F1 a little past the 0.010 that counts pooled.
  The raw junction F1 falls by 0.0125, past the problem's guard of 0.010 on this seed; no other guard moves by more than 0.002 the wrong way.
- The headings: 0.0162 of the cells are more than 90 deg off, 0.0119 of the oncoming ones: as the memory network (0.017), not as the three with `mutual` (0.030 to 0.052). On this seed `carried` and tok2
  together do not turn headings.

## Both seeds (2026-12-24, 07:45, VAL, 873 frames, 22 scenes; `research judge`: TIE, -0.0018, -0.0068 .. +0.0035, no guard broken)
**By the note: not LINES BETTER (its interval just holds 0), KEEPS, BROKEN. `lines` is not proposed; E499.carried is.**

| graph (`probe/read_both.txt`, `lines_*_both.json`) | topo F1 s0 / s1 | junction F1 s0 / s1 |
|---|---|---|
| `memory` + open-end layer | 0.8277 / 0.8253 | 0.6601 / 0.6501 |
| `lines` + open-end layer | 0.8248 / 0.8251 | 0.6479 / 0.6473 |
| traced lines of `memory`, the node head's marks | 0.8590 / 0.8633 | 0.6674 / 0.6579 |
| traced lines of `lines`, the node head's marks | 0.8608 / 0.8642 | 0.6732 / 0.6579 |
| traced lines of `lines`, own marks | 0.8614 / 0.8648 | 0.6862 / 0.6725 |

1. **The traced lines**, own marks against `memory`'s: junction F1 pooled +0.0167 (-0.0006 .. +0.0353), seed 1 alone +0.0146 (-0.0112 .. +0.0485), topology F1 +0.0020 (-0.0016 .. +0.0059). The size is there on
   both seeds, the interval misses 0 by 0.0006: by the line written before the numbers this is no LINES BETTER. With the node head's marks +0.0030 (-0.0161 .. +0.0233): the training itself brings nothing on
   the memory; what there is comes from the tracer's own marks. On base v2 the same switch gave +0.029 / +0.036: the memory already gives the lines most of it.
2. **The lane graph** with the layer on both: topology F1 -0.0016 (-0.0066 .. +0.0033), junction F1 -0.0076 (-0.0282 .. +0.0110); the raw junction F1 -0.0034, inside the problem's guard. KEEPS.
3. **The headings**: 0.0162 on seed 0, **0.0286** on seed 1, over the line of 0.025: BROKEN. This time it is nodes with the car's own direction (0.035 of them, 0.002 to 0.005 in the healthy networks), in
   8 % of the frames. The two-sided wiring is not in this network: **E501's reading, that `mutual` turns the headings, was not the whole cause.**

What the break costs here, an estimate (`probe/repaired_s1.json`, E499.carried's heading where the two disagree by more than 90 deg, 4.5 cells a frame): topology F1 -0.003 (-0.011 .. +0.001), junction F1
with the layer +0.005 (-0.000 .. +0.011). Nothing that shows in the scores; it matters to whoever drives on the graph, and a third training may break worse.

**What the logs say about it** (`b_dir`, every 100 steps). Most networks have single bursts above 0.03 between step 5000 and 15000 and heal them; after step 15000 the eight healthy ones have none in 50. The two that stay broken burst late: E501 s0 from step 17000 (29 of 50), E502 s1 from step 15100 (12 of 50), at a learning rate below 1.6e-4. E498 s0 burst from step 5600 on, at 8.6e-4, and
its log healed. Of the networks with the carried state AND the token read, two of three broke; with one of the two alone none of four. Few trainings: a pointer, no cause.

The state's gain on this network (`probe/state_off_s*.txt`, against base v2 seed 0): +0.0215 (+0.0100 .. +0.0333) and +0.0216 (+0.0121 .. +0.0313) topology F1; an empty state costs 0.035 and 0.040, as in E499.

## Conclusion
The memory network stays the best lane graph, and it is the simpler one: E499.carried with E490's free open-end layer is what goes to the owner. The token-reading tracer gives a junction gain on top that two
seeds do not prove, and it came with turned headings once in two trainings. It rests as an option (`tracer_read` stays off).

**Open:** the cause of the late heading bursts, before the two are trained together again. Ready: the direction loss `vector` of `E501 probe/recover.py` (its pull does not vanish at 180 deg; that the present loss
cannot heal was refuted there, so it is one arm, not the known fix). The ms of the state's step and of the token read wait for a quiet window.

**Logs (D247, 2026-12-28).** The `.log` outputs that were below `probe/` are out of git: 4 files, unchanged and under the same names, in
`<runs>/lane_center/_kept/E502/`.
