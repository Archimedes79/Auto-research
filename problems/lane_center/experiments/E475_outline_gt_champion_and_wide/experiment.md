# E475 champion and champion with width and context, trained on the outline GT

The card is the json block below: `research check <problem> E475` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner's orders in chat III: 2026-12-04 about 23:20, "try 1 and 2 only from proposal 2 in a complete training. Train everything, speed up
training as much as possible before, if needed precompile"; 2026-12-05 about 00:05, "ok, train on the new gt the champion and then the new one". **Reading of "new
gt" (the chat's, asked, not answered at the start):** the outline GT of D221, whose words from the same night are "keep the original as old gt, but use the outline
version for everything from now on". Not the parted GT (D188 / D198). The camera / radar backbone stays frozen, as before.

```json card
{
 "id": "E475",
 "title": "champion and champion with width and context, trained on the outline GT",
 "question": "on VAL (the stored score GT, unchanged): does the champion with 128 features and the 4 m / 8 m context at the tokens, trained on the outline labels, beat the champion's recipe trained on the same labels?",
 "hypothesis": "little: no training target needs the wider vector, and the far context at the tokens adds what the 2 m node features may miss (E463's cross-attention to 4 m: +0.005, TIE; E469, six changes together: TIE and worse junctions)",
 "prediction": 0.005,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"set": {"gt_intersections": "outline", "stage2": {"compile": 1}, "gpu_mb": {"stage2": 8500}}, "note": "the champion's recipe (the base config) with the labels' stop / exit and intersection areas from the guessed outlines; compiled step"},
  "wide": {"set": {"gt_intersections": "outline", "stage2": {"node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "compile": 1}, "gpu_mb": {"stage2": 9500}}, "note": "champ with E469's changes 1 and 2 only; compiled step"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}],
 "note": "kill list as E457 / E467. The node gates read the stored VAL GT (the map's form), so the precision of outline-trained nodes reads lower by construction (the outline form has about 25 % more nodes). The champ runs are started first (--arms champ), wide after them"
}
```

## Why
The owner wants the width and far context of proposal 2 tried alone, on the new GT. The champion on the same labels is the only fair control. The outline form
changes the labels' stop and exit places and which connectors count as inside an intersection (nodes there: about 25 % more); the lane lines, splits and merges
and the lane score are unchanged, so the runs compare with every stored score on this score GT.

## Labels trained, score judged
- Trained: the stored lane graphs in outline form (`gt_intersections` outline, form 9ad1d4ce30-x2): token tables (a cache of their own,
  `e357_cache/l2_9ad1d4ce30_t1_outlinex2`), node targets, pixel targets (stop / exit event heats, intersection areas), curve centre lines (identical).
  VAL: 225 nodes a frame against 180, above 512 tokens in 3 of 873 frames (TRAIN sample: 1 of 200).
- Judged: the stored score GT (topo F1 and the guards do not read stop / exit).

## Prediction and what would refute it
`wide` minus `champ`: topo F1 +0.005. Refuted: `wide` below `champ` by more than 0.010. A gain inside the band 0.010 is a TIE, the expected outcome: then the
two changes are not worth their cost and nothing follows.
Read beside it: both against today's champion (E467 `rand`, 0.756 on this score GT; its stored numbers do not move under today's evaluator), the forks with
every branch delivered (`evaluation/split_eval.py`) and the own-lane reading (D202), since E469 lost there while its topo F1 was a TIE.

## Cost
About 0.50 s a step for `champ` and 0.53 s for `wide` on a loaded machine: about 2.8 / 2.9 h a run, 11.5 h for the four.

## Design delta
Only at an adoption: R10 (the heads keep 64 channels) changes; the base config would name the outline labels. Nothing changes by this card.

## Plan
- Branch `lane/w128`: E469's changes 1 and 2 ported as default-off settings (eaf62b29); `--compile` (3d63cf1e); the outline GT tool (cherry-pick of 6b71c3f2)
  and `gt_intersections` for the one run. Tests of the touched modules green; `test_jlive_train` selftests ok; the mutant pass and the full suite come before any
  merge, not before this start. Code review (ar-critic) of 14603eb3..3d63cf1e: no change needed before training; the outline switch was checked on the data, not
  reviewed.
- Speed: both arms with `compile` 1: torch.compile on the pyramid, the node head, the attention layers and the losses' element-by-element chains, and expandable
  GPU segments. Probes (the real trainer from random weights, load about 9): the champion plain 604 / 580 ms a step, compiled 481 ms (steps 20 - 250), `wide`
  525 ms; GPU kernel time of a champion step 418 -> 236 ms. Reserved GPU memory 5.4 GiB (champ) and 6.1 GiB (`wide`), plain 8.0 GiB.
- Equivalence: the compiled coverage terms give the eager values and gradients (3e-7 / 8e-8). Whole steps agree to rounding for the first 20 steps; later a
  compiled run is its own draw, like another seed. Both arms are compiled; E467 `rand` was not.
- Probes before the start (2026-12-05 02:09 - 02:21, the real trainer on the outline labels, compiled): `champ` 1050 steps, 490 ms a step, 5.52 GiB
  reserved, checkpoints written, the node gate at step 1000 in eval mode: node F1 0.901, precision 2 m 0.784, recall 2 m 0.927 (against the map's form);
  `wide` 250 steps, 430 ms a step, 6.22 GiB reserved. No recompile limit, no overflow, no skipped step in either. Frames fill all 512 tokens.
- While running: `train.log` of the first champ run at steps 500 and 1000 for "gate error" (the compiled node gate).

## Conclusion
**Verdict (2026-12-05, VAL 873 frames / 22 scenes, 2 seeds): `wide` is a TIE.** Topology F1 0.769 against `champ` 0.759 (+0.0097, interval +0.0052 to
+0.0142, band 0.010; seeds +0.015 / +0.004). Prediction +0.005: hit. No guard broken. The judge's warning stands: 22 scenes are too few to trust the
interval. By the rule the two changes are not shown worth their cost: nothing changes, nothing is adopted, no D171 review (no KEEP).

**Cost of `wide`:** 2.95 M trained parameters against 2.32 M (head 508 k / 127 k, node head 346 k / 99 k, pyramid 2.10 M in both), peak GPU 6.5 / 5.8 GB,
about the same time a step (0.43 / 0.42 s, loaded machine). Inference time not measured.

**Run note:** `wide_s0` crashed at step 5608 (CUDA "unknown error"; no other job on the GPU, no Windows driver event; cause unknown) and was resumed
from its checkpoint at step 5500. A resumed run draws its batches in another order than an uninterrupted one.

**Beside the verdict.** Mean of two seeds, the same score GT for all three; `rand` is E467, today's champion, trained on the stored GT (another snapshot,
evaluator hash 518b1fbe4116 against 28e6878b464e, not compiled); decode thresholds are the champion's for all, not tuned again.

| reading | `rand` | `champ` | `wide` |
|---|---|---|---|
| topology F1 (P / R) | 0.756 (0.803 / 0.715) | 0.759 (0.768 / 0.750) | 0.769 (0.781 / 0.756) |
| junction F1 (P / R) | 0.391 (0.302 / 0.555) | 0.337 (0.235 / 0.602) | 0.345 (0.243 / 0.598) |
| own lane, 30 m (D202): forks with every branch | 0.84 | 0.69 | 0.74 |
| own lane: branches found | 0.86 | 0.80 | 0.82 |
| own lane: false forks a frame | 0.15 | 0.37 | 0.30 |
| own lane: precision / recall 30 m | 0.88 / 0.85 | 0.82 / 0.84 | 0.84 / 0.84 |
| `split_eval`: score-GT forks with every branch | 0.48 | 0.53 | 0.53 |
| `split_eval`: delivered fork points a frame (share that rejoins) | 4.4 (0.54) | 7.2 (0.70) | 6.7 (0.70) |
| fork points a frame inside the map's intersection areas (false) | 0.93 (0.82) | 3.89 (3.65) | 3.53 (3.26) |
| fork points a frame outside them (false) | 3.44 (2.29) | 3.27 (2.10) | 3.19 (1.98) |

Inside / outside: a fork point is a delivered point with two or more successors on the 1 m graph inside the score box; inside = within a polygon of the
stored lane graph's `areas["intersection"]`; false = no score-GT fork within 3 m. The score GT itself has 0.05 forks a frame inside and 2.48 outside.

**What was learned**
- `wide` against `champ`: no loss like E469's. On the own lane it has fewer false forks and a better precision in both seeds; its share of forks with every
  branch spreads 0.82 / 0.66 over the seeds, so that number says nothing.
- Training on the outline labels, with either network, is a topology-F1 tie with today's champion and clearly worse on the owner's own-lane measure (D202).
  The additional fork points all lie inside the map's intersections; they are errors (the outline form leaves lane lines and links, hence the score GT,
  unchanged). Width and context do not remove them.
- Likely cause, not shown by a run: the outline form suppresses fewer nodes inside the map's larger intersections (about 25 % more nodes), where the stored
  form has one long link across.

**What follows (the owner's to decide)**
- The champion stays E467 `rand`. The outline GT is not recommended as the lane training default while these forks are open.
- Asked, not answered: one more champion run with the outline stop / exit flags and no nodes inside the map's intersections (two seeds, about 5 h). It
  would show whether the nodes are the cause; it departs from "use the outline version for everything".
- Also asked and not answered: that "new gt" means the outline GT.
