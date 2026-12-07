# E477 the champion's one run with every branch of a fork in the loss (fork_loss all)

The card is the json block below: `research check <problem> E477` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority (D225):** the owner, 2026-12-06, "E477 first" to "Which run may I start first once the GPU is free?": the two runs start once the
validity checks below pass, after E473's runs. D223 orders the card.

```json card
{
 "id": "E477",
 "title": "the champion's one run with every branch of a fork in the loss (fork_loss all)",
 "question": "on VAL: does the champion's one run, trained with a wiring loss that asks for every GT successor of a source instead of any one of them, beat the champion in topo F1 without breaking a guard?",
 "hypothesis": "today's wiring loss is -log of the SUM of the probabilities of a source's GT successors, so one branch satisfies it and the head gives the turn next to nothing. With -log of each successor's probability, averaged, a two-way fork's loss is lowest at an even split, which puts both branches above the link thresholds (0.3 short, 0.2 long) where each has one target token of the same length class. Junction turns are then delivered more often and topo recall rises. The risk is more false links where the head is unsure between two places",
 "prediction": 0.008,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E472.skipgap", "note": "the control: the champion of D222 as stored (E467 rand's networks with the soft output layers)"},
  "forkall": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "deliver_layers": "skipgap"}, "gpu_mb": {"stage2": 10000, "predict": 2000}},
              "note": "the champion's one run with one change in the training: every GT successor of a fork counts. deliver_layers is the champion's delivery (D222), no part of the training; the one run never reads stage1, which is set so that the arm's config is the recipe D223 asks for"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.5}, {"metric": "curve", "after_step": 12000, "above": 0.8}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.5}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.3}],
 "note": "ordered by the owner in chat on 2026-12-05 (D223: the every-branch loss shall be standard). One setting, no tuning: decode, thresholds and layers are the champion's. VAL was read often: a gain is a result on frames read before. No adoption without the owner"
}
```

Card review: ar-critic, 2026-12-05, **revise** (the mechanism reading had no reference for "more links alone", the rule for adoption was open, the
baselines were not the control's). The points are applied below.

## Why
- Champion's networks **without** the layers (`E472.rand`), VAL, both seeds (scratch `temp/turn_rank_2026-12-05/`, no record): 1787 of 3342 GT turn ways
  over a junction are not connected; in 82 % of those the link is too weak (17 % no node at an end). Of the weak links the true end is among the 4 most
  probable candidates in 70 %, and 64 % have p < 0.01. At the same forks the connected straight link has median p 0.78, the turn 0.007.
- E437 tried the loss in stage 2 only (3000 steps at lr 1e-4 on a head trained with today's loss): TIE +0.0026; same-class two-branch forks with both
  branches delivered 13 -> 27 %, the second branch's median mass 0.10, still under the thresholds. It has not been run from the start.
- Reach of the loss (the card review's count, no record, not re-run; `E472.rand_s0`, VAL, 733 weak turn links): 77 % sit in a fork row with a target of
  the branch's own (the loss acts there), 15 % have no target pair in the labels (it cannot act), 8 % sit in a single-successor row (same as today).
  Fork rows are 1.2 % of the target (source, class) rows.

## The champion's readings before the start (`E472.skipgap`, the control; VAL, 873 frames)
| reading | seed 0 | seed 1 |
|---|---|---|
| GT turn ways over a junction connected (of 1671) | 0.463 | 0.470 |
| the same on the own lane (of 131) | 0.710 | 0.611 |
| GT straight ways over a junction connected (of 1621) | 0.697 | 0.707 |
| links delivered per frame | 165.8 | 165.0 |
| own-lane forks (174) with all branches, 3 m into each | 0.885 | 0.845 |
| the same at 6 m / 10 m / 16 m | 0.667 / 0.477 / 0.368 | 0.678 / 0.437 / 0.385 |
| D202: own-lane branches found | 0.901 | 0.881 |
| D202: own-lane false forks per frame | 0.045 | 0.052 |
| D202: own-lane precision / recall at 15 m | 0.933 / 0.908 | 0.936 / 0.905 |
| D202: own-lane precision / recall at 30 m | 0.915 / 0.875 | 0.915 / 0.869 |
| whole picture: false forks per frame | 3.42 | 3.73 |
| whole picture: GT forks found completely | 0.355 | 0.359 |

Means of the seeds from E472's record: topo precision / recall 0.827 / 0.733, junction precision / recall 0.435 / 0.480, junction F1 0.456.

## Prediction and what would refute it
VAL, `forkall` against `champ`, pooled over the seeds: topo F1 +0.008 (-0.010 .. +0.025), inside or near the band of 0.010. The score alone will
probably not decide.

**Mechanism** (scratch readings, no record): the share of GT turn ways over a junction that are connected. A jump link also counts as connected, so more
links alone can raise it, and by much: the control's seed 0 read at the lowest thresholds its dump holds (0.05) delivers 178.8 links per frame instead
of 165.8 and connects 0.601 instead of 0.463. Therefore each reading is given as delivered AND **at equal links**: of `champ` and `forkall` of one seed,
the one that delivers more links per frame is read again with both link thresholds raised by one factor until it delivers as many as the other (stored
dumps, no GPU).
- **Shown:** on both seeds `forkall` is at least 10 points above `champ` as delivered AND at least 5 points above it at equal links.
- **Refuted:** on a seed `forkall` is less than 5 points above `champ` as delivered, or not above it at equal links.
- **Anything between:** not shown. More turns than before, but less than the loss's argument predicts; no claim of the mechanism.

Report only, no criterion: own-lane turn ways and own-lane forks at 3 / 6 / 10 / 16 m (131 and 174 cases; the champion's seeds differ by up to 10 points).

**Price:** more false forks. **Flag:** own-lane false forks per frame above 0.10 on a seed (the champion's: 0.045 / 0.052). A flag goes first in the
report, as precision comes before recall (D201); it does not change the judge's verdict.

## How the verdict is read
The standard rule against `champ` with the problem's guards. Beside it: topo and junction precision and recall, the mechanism readings above (as delivered and at equal links),
the whole D202 reading (recall and precision at 15 and 30 m, forks with all branches, branches found, false forks per frame), the whole-picture fork
reading, and the cost block.

D223 makes the loss the standard, so after the runs the owner is asked about adoption:
- **Not worse** = no guard broken and the lower bound of the pooled topo F1 gain's interval above -0.010. A TIE is not a KEEP: adopting it is
  `research adopt ... --by-hand <reason>` under a decision of the owner's.
- Not worse, mechanism shown, no flag: adoption is proposed.
- Not worse, mechanism not shown or refuted: the owner is told that the loss does not connect more turns than predicted (or than lower thresholds do) and
  does no measurable harm; adoption is not proposed, and whether D223's standard stays is asked.
- A flag, a broken guard or a drop: the numbers are put to the owner, adoption is not proposed.

## Validity checks (before any verdict is used)
- The control was trained from the branch `lane/e467-start`; the training code on `main` has changed since. Before the start, on the commit the runs will
  use (D227: this replaces the check of the card's first version, a GPU run of 200 steps that had to repeat `E467.rand_s0`'s log bit for bit, which cannot
  pass because this training does not repeat itself on the GPU, see the checks run below): one training step on the CPU with the champion's settings and
  the option off (`temp/fork_all_2026-12-05/cpu_step.py`: batch of 8, `E467.rand_s0`'s trained weights, float32) must give bit for bit the same batch,
  loss, logged numbers and gradients as the champion's training code 6ce655cf; and the frames of steps 1 - 5 (the data order, which does repeat) equal
  `E467.rand_s0`'s. If not, the cause is found before the start and this card changes.
- A short run with the option on, several hundred steps of the same schedule (valid tokens first come around step 50): no label mismatch, peak reserved
  memory within `gpu_mb` 10000.
- `E467.rand_s0` was resumed at step 2500 and drew a new batch order there: `forkall_s0` is not its batch-order twin. The seeds are not paired runs.
- `train.log` says `wiring loss at forks: 'all'` and `no stored network`; the delivered model's args hold `fork_loss` all and the champion's two layer
  settings. A resumed run (`resumed_at`), roll-backs and kills are reported.

**Checks run on 2026-12-06** (before the start; scratch `temp/fork_all_2026-12-05/`, no record):
- Parity as written above: **failed**. Main 8b8801d5 with the option off against `E467.rand_s0`: 41 of 53 numbers differ at step 100 and 48 of 55 at
  step 200; the frames of steps 1 - 5 are equal. The champion's own training code 6ce655cf, run twice back to back, differs from itself in 42 of 53
  numbers at step 100 (up to 6 %) and from `E467.rand_s0` by up to 9 %. This training does not repeat itself bit for bit on the GPU, so the check as
  written cannot pass on any code, and a retrained control would not change that.
- The same question on the CPU, which does repeat: one training step (batch of 8, `E467.rand_s0`'s trained weights, float32) of 6ce655cf (twice),
  main 8b8801d5, E478's code and E473's branch f2fea208 gives bit for bit the same batch, loss, 36 logged numbers and 175 gradients
  (`cpu_step.py`). Not covered: bf16, the loop over steps (`trainer.py` is unchanged), later batches.
- Option on: 600 steps, `wiring loss at forks: 'all'`, no error, peak reserved 9.46 GB: **passed**.
- **Decided (D227):** the owner does not think the GPU rule makes sense; the CPU step replaces it (first check above, rewritten). Not covered by it: bf16,
  the loop over steps, later batches; so the verdict reads both control seeds with the card's band, not one log. The CPU step is run again on the final
  commit before the start.

## Risks and limits
- The curve loss takes the expected cost over a source's successors (`net/loss/curves.py`), so it can push probability back to the branch that is cheaper
  to fit. E437 ran without it.
- "About half each" holds for a two-way fork of one length class with one target token per branch. Shared over more tokens, or over four or more branches,
  a branch can stay under its threshold.
- The champion's thresholds were tuned on TRAIN for a head of today's loss. A TIE or a drop covers these thresholds only.

## Design delta
The loss row of DESIGN.md: at a source with several GT successors, the mean over the successors of -log of the probability on that successor's
target tokens, not -log of the probability on all targets together. R6: unchanged (one run from random weights). A loss, no step of the
inference; no cost in time per frame.

## Plan
- No code: `fork_loss` is wired through the one run (`jlive_train --fork-loss` -> `labelled(groups=True)` -> `jtoken_loss(fork="all")`),
  tests `test_jtoken.test_fork_all`, `test_jlive_train`.
- Before the start: D222's export switch `stage2.deliver_layers` is on `main`; `research check lane_center E477`; the two short runs above.
- Runs: stage2 (20000 steps, batch 8), predict, evaluate, seeds 0 and 1, about 7 GPU hours, one training at a time (9.75 GB reserved).
- Readings (scratch, sha256 prefixes): turn ways, links per frame, the matched reference and own-lane depths `temp/fork_all_2026-12-05/mech.py`
  95d60bb6a03ea4ac (with `temp/fork_nodes_2026-12-04/fork_nodes.py` 7c344ad8b873573f and `temp/turn_rank_2026-12-05/rank.py` 01c8640a38e125d3); the
  whole-picture forks and delivered graphs `temp/_session_scratch_e467_layers/forks472.py` 9644b1c6f8c70639 with the run list changed (uses
  `temp/linker_check_2026-12-01/labels.py` d8d8e73774e7ae6a); D202's reading `temp/steps_explain_2026-12-01/ego_diag.py` cd41636be4873308.
- At an adoption the base config takes `stage1` and `stage2` `fork_loss` all (D223).

## Conclusion
**Verdict (`research judge`, 2026-12-07 03:34, records commit 1897739e): TIE.** VAL 873 frames, 22 scenes (the judge warns: a scene bootstrap is narrow below 30
scenes). Topo F1 against `champ` (E472.skipgap, seeds 0 / 1): pooled +0.0056 (-0.0011 .. +0.0121), seeds +0.0067 / +0.0045; the prediction (+0.008) holds. No
guard broken; the control check passes (seed spread 0.0012). Seed 1 was resumed from its checkpoint at step 11500 after a reboot of the PC (`resumed_at`,
new batch order from there); the seeds are not paired runs.
- Topo precision / recall (champ -> forkall): seed 0 0.8265 / 0.7338 -> 0.8300 / 0.7430, seed 1 0.8266 / 0.7315 -> 0.8245 / 0.7413: precision unchanged, recall +0.01.
  Junction F1 0.460 -> 0.515 and 0.453 -> 0.524 (judge's pooled guard 0.456 -> 0.519), junction precision / recall 0.446 / 0.476 -> 0.472 / 0.566 and
  0.424 / 0.485 -> 0.486 / 0.568.
- **Mechanism shown on both seeds** (GT turn ways over a junction that are connected, 1671 ways, `temp/fork_all_2026-12-05/mech_e477*.json`): as delivered
  0.463 -> 0.627 (+16.4 points) and 0.470 -> 0.607 (+13.7); at equal links per frame (forkall seed 0 read at 165.79 links, champ seed 1 at 164.85 - the
  two runs deliver the same number of links anyway) 0.609 vs 0.463 (+14.5) and 0.607 vs 0.466 (+14.2). Straight ways unchanged (0.697 -> 0.685, 0.707 -> 0.721).
- Whole picture (1993 GT forks): forks found completely 0.355 / 0.359 -> 0.484 / 0.492; false forks per frame 3.42 / 3.73 -> 3.55 / 3.41: no price in false forks.
  The champion's numbers of both readings reproduce the table above to the last digit.
- Own lane (D202; report only, no criterion), 174 forks, 353 branches: **no flag** (false forks per frame 0.044 / 0.054, champion 0.045 / 0.052, limit 0.10);
  recall / precision at 15 m 0.908 / 0.933 -> 0.919 / 0.943 and 0.905 / 0.936 -> 0.913 / 0.935, at 30 m 0.875 / 0.915 -> 0.874 / 0.932 and 0.869 / 0.915 -> 0.872 / 0.913.
  **But the own lane does not gain:** own-lane forks with all branches found to 3 m 0.885 -> 0.816 and 0.845 -> 0.908 (the seeds go opposite ways), to 6 / 10 / 16 m
  0.667 / 0.477 / 0.368 -> 0.477 / 0.379 / 0.310 and 0.678 / 0.437 / 0.385 -> 0.603 / 0.420 / 0.339: lower on both seeds; own-lane turn ways
  connected 0.710 -> 0.840 and 0.611 -> 0.489 (the seeds again go opposite ways). The gain sits at the junctions of the other lanes; the own lane (D201) is flat to lower within seed noise.
**Rule of the card:** not worse (no guard broken, lower bound -0.0011 above -0.010), mechanism shown, no flag: **adoption is proposed to the owner** (D223); a TIE
is no KEEP, so it would be `research adopt ... --by-hand <reason>` under a decision of the owner's, and the base config would take `stage1` / `stage2`
`fork_loss` all. The owner decides (D171); nothing is adopted, TEST not read, nothing pushed. The own-lane reading above goes with the question.
