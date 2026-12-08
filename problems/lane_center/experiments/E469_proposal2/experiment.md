# E469 proposal 2: today's best one run, wider, with context at the winners, exchange along the connections and a map class per connection

The card is the json block below: `research check <problem> E469` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner's order of 2026-12-03, about 23:50, in chat III: "Write this network completely with with a grown node size and test it", sent with the
drawing `temp/owner_sketch_2026-12-03/proposal2.png` (the chat's "Proposal 2"). Read as: code the drawing's network, test the code, train and judge it on VAL (never TEST).
The node size 128 is the chat's choice (it had proposed 128 for the owner's "64 is too little"). Nothing is adopted by this card.

```json card
{
 "id": "E469",
 "title": "proposal 2: node and token width 128, 4 m and 8 m context at the winners, two exchange rounds along the connections that move the winners, curve on the own path, map class per connection",
 "question": "on VAL: does the one run of E457 `flat`, changed to the owner's proposal 2, beat E457 `flat`?",
 "hypothesis": "wider tokens carry the appended context; the exchange along the first read of the connections learns part of what the soft output layers do by hand (E468: +0.026); the curve against the own path stops chains from drifting between turn paths",
 "prediction": 0.01,
 "kind": "compare",
 "control": "flat",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "flat": {"from": "E457.flat", "note": "stored: today's best one run (E457), scored by the same evaluator (518b1fbe4116)"},
  "p2": {"set": {"stage2": {"head_init": "random", "none_weight": 0.25, "b_init": "e271", "e271_from": "runs/e271_a_s{seed}/model.pt", "train_nodes": 1, "train_pyr": 1, "steps": 20000, "bs": 8, "lr": 0.001, "node_lr_mult": 1.0, "pyr_lr_mult": 0.2, "pixel_weight": 1.0, "token_ramp": 0, "pyr_shield": 0, "curve_weight": 1.0, "guard_ratio": 1.5, "node_pos": "none", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "xrounds": 2, "xloss": 0.5, "move": 1, "curve_own": 1, "assign_map": 1, "assign_level": "link", "assign_detach": 1}, "gpu_mb": {"stage2": 10500}},
          "note": "E457 flat's settings plus proposal 2"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}],
 "note": "Kill list, steps, batch and learning rates as E457 flat. gpu_mb 10500: batch 8 fitted a 20-step probe on the free card before the first start (below). Runs after the two E467 runs. The stored GT, as E457."
}
```

## Why
- The owner's design talk of 2026-12-03: context must not get lost on the way to the winners, few losses, the winners exchange information and move before they are connected,
  each connection is assigned to its map connection; and "64 is too little" for the node size.
- The control already is the best one-run network; the soft output layers add +0.026 on it (E468) and are the bar this design means to learn.

## Prediction and what would refute it
Topo F1 against `flat`: `p2` +0.010 (-0.020 .. +0.030). Refuted: `p2` below `flat` by more than 0.010 (the changes cost), or no gain and no better junction F1.
Read beside it (not the judge's control): `p2` against `flat` with the soft layers (0.768, E468), and `p2` with the soft layers.

## What was seen before
- E457 `flat` 0.7417 / 0.7411; with the soft layers 0.768 (E468), junction recall 0.585 -> 0.479.
- Exchange along early reads of the wiring (E392, tag v1, r2): +0.007 on the cached tokens of that time, inside the band. Context by cross-attention to 4 m (E463): +0.005, TIE.
- A position head on the tokens (E395, tag v1): F1@0.5 about +0.02. A wider token head (E367 a_wide) was planned and never run. Map assignment (E443): TIE on the lanes.

## Design delta
Only at an adoption: R4 (one wiring read, no messages) and R10 (heads keep 64 channels) change; R15 holds (the map assigns, detached). Nothing changes by this card.

## Validity checks (before any verdict is used)
- Every new option at its default is bit for bit today's code (tests). The evaluator hash stays 518b1fbe4116.
- In `train.log` / the run's args: widths 128, the appended levels, two rounds with the early losses, the position moves, the curve's own-path share of links, the map assignment per link, detached.
- Resumes, roll-backs and kills are reported; stage-0 gates of the final B' as E457.

## How the verdict is read
The standard rule against `flat` with the problem's guards, junction F1 and duplicates read beside, the own-lane reading (D202, both seeds), wall time and peak memory, parameters, inference ms
on an idle card if one can be had. A KEEP is not an adoption.

## What p2 is and is not (code review of 2026-12-04, before the start)
- **Not as the drawing:** the roles are not said in one place (both type losses of the token head stay) and B''s node flags and section losses stay; the drawing removes them only "if the score
  holds", which is a later test. The early connection reads get the wiring likelihood only, no curve.
- **Own path:** it reaches 3 m beyond both nodes, along every way. Only labelled pairs have one: a wrong link that jumps to another turn path is still measured against the nearest lane.
- **Map per connection:** a labelled pair gets its map label half way along its GT way (a fix after the review: at the chord's middle many long links got a wrong label or none); every other
  link at its chord's middle, as before. The assignment is detached and no scorer reads it per connection in this card: the run does not say how good it is.
- **Moves under the output snap:** the snap takes back most of a move across the lane (on E457 `flat`, median about a third of a 0.5 m shift is left). "The moves add nothing in the delivered graph"
  would not show that they are useless.
- **Reading with the soft layers:** not like for like with E468: the soft position layer pulls a moved node towards the cell centre of its new position.
- **4 m and 8 m context:** sampled as a uniform grid over +-50 m, as the decoder upsamples; the true cell centres of those maps lie up to about 2 m and 3.6 m away.
- **Cost:** more host work per step (map labels, own paths), about +0.1 to +0.4 s on 0.6 s per step.
- **GPU memory (probe of 2026-12-04 03:05, the real trainer, batch 8, 20 steps, all 512 tokens):** p2 peak 9.08 GiB allocated, 9.64 GiB reserved, 1.96 s per step; E457 `flat`'s settings
  in the same probe 6.18 / 6.89 GiB, 1.60 s. The card has about 10.7 GiB free beside the display. The long E457 `flat` runs reserved about 2.2 GiB more than their probe, so p2 may run at
  the card's limit in a long run: an out-of-memory failure is resumed and reported; a change of batch or settings would be a new card.

## Plan
Detail plan for the coder (branch `lane/e469-p2`, from `lane/e467-start` ffe98a73). All options are keys of `base.json` `stage2` (null = off), passed by `lane_train` to `jlive_train`, kept in the
run's recipe and in `model.pt` so that `predict` and `evaluate` rebuild the network. **Every option off = today's behaviour bit for bit** (same parameters in the same order, same numbers).
1. `node_d` (default 64): B' built with `QGraph(d=node_d)`: node head width, the token feature `tok`, and every consumer of it (head input width). Saved in `b_args`; `qgraph.from_args` reads it.
2. `head_d` (default 64), `head_ffn` (default 128): the token head's width and feed-forward size (heads 4, layers 3, wiring key width unchanged). `lane_net.arch` reads them; mind `REMOVED` (`d`, `ffn` there are the
   old options: new key names).
3. `ctx_append` (default off; "4,8"): the pyramid also returns `feat8` (the 8 m encoder output); at each token's position the 4 m (`feat4`) and 8 m features are sampled bilinearly (differentiable, as `qnodes.sample`) and handed to
   the head, which adds a LayerNorm + Linear projection (last layer zero-initialised) to the token embedding. The gradient reaches the pyramid. The delivered path (`LaneNet.graph`, predict) must carry them too.
4. `xrounds` (default 0), `xloss` (default 0): port `Round` and `message_weights` (msg 'real' only) of E392 from `git show v1:bev_fusion_lane_center/net/model/jtoken.py` and its loss from `.../net/loss/loss_jtoken.py`. After the 3 self-attention
   layers: read the connections (same weights as the final read), loss x `xloss` on that read; round 1 exchanges along it; read again (loss), round 2; then the final read. The soft output layers stay off.
5. `move` (default 0): in each round a position head predicts a shift across the node's heading, 0.5 m x tanh, last layer zero-initialised; the positions move before the next read; the pair geometry features are recomputed from them, but the
   candidate gate and the short / long classes stay those of the input positions (the labels were made on them). The head returns the final positions as `out["pos"]` (`lane_readout` already delivers them), and the curve loss uses them.
6. `curve_own` (default 0): for the links that are ground-truth links of the labels, the curve loss measures the curve's samples against the GT path between the two matched GT nodes (its own lane), not the nearest lane going the same way;
   all other measured links as today. The path data is made in `net/prep` (a new module or the live data), never in `qtargets.py` or another file of the evaluator hash. **If the GT store gives no clean path per GT link without touching such a
   file, leave this item out, set nothing for it, and report why.**
7. Map: `--b-init` must accept `--assign-map 1 --assign-level link --assign-detach 1` (today refused). The head's map encoder starts from B''s only if their widths agree (here B' is untrained anyway).
8. Tests: spec tests for each option (off = bit-equal; on = the stated behaviour, gradients reach what they should and nothing else), mutants in `test_jlive_train` for the new options, `test_jtoken`, `test_lane_train` (`keys = options`),
   `test_pyramid` / `test_lane_net` as needed. The evaluator hash unchanged (compare before and after).
9. A probe on the CPU: 2 training steps on real data with the card's `p2` settings through `jlive_train` (as E467's probe, smaller batch), then `model.pt` rebuilt by `LaneNet.from_checkpoint` and the delivered graph of two VAL frames.
Machine: trainings of other cards run all night. CPU only (`CUDA_VISIBLE_DEVICES=""`), one process at a time, 2 threads, check `free -g` shows 8 GB available before a test, **no mutant passes** (they come after the trainings); never touch another job.
Not in this step: the card's start, `research tests --all`, the merge, anything on TEST.

## Conclusion
Judged 2026-12-04 (`research judge lane_center E469 --write`, records commit f0d62c77; snapshot 4370346a8b09). Score `graph.topo_F1`, split VAL (873 frames, 22 scenes:
the judge warns that a scene bootstrap is narrow below about 30 scenes), 2 seeds, 2000 draws, band 0.010, control `flat` (stored E457 runs), evaluator 518b1fbe4116.
TEST not used.

**`p2` TIE**: topo F1 0.732 against 0.741, -0.0092 [-0.0202, +0.0002] (seeds -0.0060 / -0.0125). **Two guards broken**: junction F1 0.263 against 0.349 (-0.086) and
vertices per 100 m 20.4 against 16.5 (+3.9). The prediction (+0.01) is not hit.

Means of the seeds; `rand` (E467, the champion decided by D219, not this card's control) is read beside:

| metric | `flat` | `p2` | `rand` |
|---|---|---|---|
| topo F1 | 0.741 | 0.732 | 0.756 |
| topo precision / recall | 0.782 / 0.705 | 0.781 / 0.689 | 0.803 / 0.715 |
| junction F1 | 0.349 | 0.263 | 0.391 |
| junction precision / recall | 0.249 / 0.585 | 0.168 / 0.611 | 0.302 / 0.555 |
| F1@0.5 / F1@1.0 | 0.698 / 0.869 | 0.699 / 0.871 | 0.704 / 0.875 |
| lanes found | 0.737 | 0.742 | 0.743 |
| duplicates | 0.034 | 0.031 | 0.020 |
| vertices per 100 m | 16.5 | 20.4 | 15.2 |
| heading error (deg) | 8.43 | 8.20 | 8.02 |

**Own lane (D202, a scratch reading, no record; 174 forks, 353 branches; seed 0 / seed 1).** `p2` loses branches on the own route:

| reading | `flat` | `p2` | `rand` |
|---|---|---|---|
| forks with every branch | 0.874 / 0.816 | 0.672 / 0.603 | 0.868 / 0.816 |
| branches found | 0.884 / 0.858 | 0.739 / 0.652 | 0.881 / 0.844 |
| recall to 30 m | 0.836 / 0.833 | 0.726 / 0.709 | 0.863 / 0.843 |
| precision to 30 m | 0.830 / 0.837 | 0.848 / 0.846 | 0.883 / 0.872 |
| false forks per frame | 0.271 / 0.219 | 0.262 / 0.229 | 0.135 / 0.162 |

**Cost.** Parameters 3.63 M against 2.32 M. Training 328 / 313 min against 218 / 200 min (not on an idle machine), 0.99 / 0.94 s per step against 0.60, peak GPU
reserved 11.4 / 11.7 GB of 12 against 9.7 / 9.8. Prediction per frame (median, as recorded by each run) 37 / 34 ms against 24 / 21 ms, 146 MB against 95 MB.

**Validity.** `flat`'s stored scores repeat (0.7417 / 0.7411). Both `p2` runs: 20,000 steps, batch 8, no resume, no roll-back, no skipped step. The log states widths
128, the 4 m and 8 m context, two exchange rounds with the early losses, the position moves, the own-path curve (0.43 / 0.42 of the measured links) and the detached
map assignment per link. Node gates at the end as `flat` (precision / recall within 2 m 0.93 / 0.92).

**Not read.** `p2` with the soft output layers (needs imported weights and a card of its own; `p2` itself is 0.036 below `flat` with the layers, 0.768, E468); the
inference time on an idle GPU under control; the map assignment per connection (no scorer reads it). No D171 review: the verdict is not KEEP.

**Learned.** The six changes together do not help: the same line quality, worse branching, 56 % more parameters. Which change costs it is not known: the card
changes them all at once and no removal test was run.

**Follows.** Nothing is adopted. `p2`'s code stays on `lane/e469-p2`.
