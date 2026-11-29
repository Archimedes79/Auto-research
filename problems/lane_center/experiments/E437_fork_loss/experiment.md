# E437 stage 2 trained with every successor of a fork (`fork_loss` all)

The card is the json block below: `research check <problem> E437` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E437",
 "title": "stage 2 trained with every successor of a fork (fork_loss all)",
 "question": "on VAL: does the champion's stage 2, trained with a wiring loss that asks for every GT successor of a source instead of any one of them, give a topo F1 gain over the champion without breaking a guard?",
 "hypothesis": "within one link class today's likelihood is -log of the summed probability of all GT successors, so one branch of a same-class fork satisfies it; with the mean over the successors the head splits its mass there, same-class forks deliver both branches far more often, junction recall rises at about the same precision and topo F1 gains",
 "prediction": 0.01,
 "kind": "compare",
 "control": "champ",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E436.champ", "note": "the champion (E435's networks), predicted and scored tonight"},
  "forkall": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "fork_loss": "all"}, "gpu_mb": {"stage2": 5200}}, "note": "the champion's stage 2 from the same stage-1 heads with fork_loss all; delivered with the map snap and the close-token step as the champion"}
 },
 "rule": {},
 "kill": [],
 "note": "ordered by the owner in chat on 2026-11-29 (investigate where the problems are, look at the results, find improvements, run experiments overnight); the change is a loss, default off; one new arm, no setting tuned; the idea comes from a VAL diagnosis of the champion's links (and a TRAIN check); no adoption without the owner"
}
```

## Why
- TRAIN sample (291 frames, the champion, seeds 0 / 1; scratch, no record). Forks with two successors that share a link class (short <= 8 m
  or long; the new loss acts here): both branches delivered in 12.6 / 13.1 % of 525 / 533 sources, the second branch's mass median 0.000
  (candidates with p >= 0.05 only, as the dump stores them). Forks split over the two classes (today's loss already asks for both, one per
  class softmax): both delivered in 65.0 / 68.2 % of 177 / 179. A natural comparison (the branch geometry differs), not a causal one.
  Single successors: median mass 0.995, delivered 93 %.
- VAL diagnosis of the champion's dump (scratch, seed 0): of the GT links between delivered nodes, lane links up to 3 m are delivered at
  97.8 %, longer junction connectors at 44 / 60 / 43 % (3 - 8, 8 - 20, over 20 m). Direct reach of this change: about 1040 of the 8430
  missed links (12 %) are a GT fork whose source reaches another GT successor. (The wiring oracle's 0.70 -> 0.81 also removes false links
  and is not the ceiling of this change.)
- Share the option acts on (400 TRAIN frames, cached tokens): 1.5 % of the (source, class) target rows have two or more successors; 20.5 %
  of the fork sources have no class with two or more successors and are unchanged.
- Prior art (tag `v1`): E376 / E378 changed the same term the other way (the maximum over the successor group, more concentration): both
  NO; E376 deferred a fork-aware variant because the labels had no successor groups, which is what is new here. E376 also measured that
  77 - 78 % of token-level points of degree >= 3 touch a link from a source without a GT successor, which this loss does not target. E431, a
  reachability loss that raised recall, broke the duplicates guard (0.068 -> 0.102).

## The change
`net/loss/loss_jtoken.jtoken_loss(fork="all")`: per source and class the mean over its GT successor nodes of -log of the mass on that
successor's target tokens (`lane_live_data.successor_groups`: the label step's target pairs split by successor, checked at run time to cover
exactly them); a source with one successor keeps today's loss bit for bit, one without keeps the none term. Each class keeps its own
softmax. Only stage 2 trains with it (stage 1, on cached tokens with today's loss, is reused as stored). Decode and delivery stay the
champion's (0.3 / 0.2 / 0.6, snap, close-token step). The hashed evaluator files are untouched (bf49712e5977).

## Prediction and what would refute it
VAL, `forkall` against `champ`, pooled over the seeds: topo F1 +0.01; junction recall +0.05 at junction precision within -0.01 .. +0.03,
so junction F1 +0.01 or more; duplicates up at most 0.005; F1@1.0 within -0.005; lanes found +0.005. **Mechanism check (TRAIN sample,
seeds apart):** same-class two-branch forks with both branches delivered at least 0.35 (champion 0.126 / 0.131).
The mechanism is refuted if that check fails on a seed. The gain is not shown if the topo F1 gain is below 0.010 (inside the band). A
higher junction recall alone shows nothing: the champion's thresholds alone buy +0.07 recall on TRAIN at -0.04 junction F1.

## How the verdict is read
The standard rule against `champ` with the problem's guards. Beside it (diagnostics, no record): the mechanism check above, the VAL link
diagnosis. A TIE or CUT covers only this form (stage 2 only, the champion's decode), not the loss in stage 1 nor thresholds chosen again on
TRAIN. A KEEP is a candidate; the owner decides an adoption. Whether the E436 layers add on top is a later question. The trainer's own kills
apply (B' loss rise, GT coverage, active cells, late head-loss rise, label overflow); no card kill.

## Control
`champ` was trained at commit 94c38c591483 and the training code has changed since. Checked before the start (2026-11-29, scratch run, seed
0): stage 2 with the option off on this commit repeats `E429.retrain_s0`'s logged numbers at steps 100 and 200 of the 3000-step schedule
bit for bit (12 numbers each: losses, gradient norm, learning rate, update norm, nearest tokens). So no retrained control arm.

## Design delta
The loss row of DESIGN.md: "Losses (training): the token likelihood with the `none` slot, at a source with several GT successors the mean
over the successors (fork 'all')". R1 unaffected (a loss, no step). R6: stage 2 trains with it; stage 1 unchanged.

## Plan
- Code on branch `lane/fork-loss`, commit 18339ca9a7fa (default off), main merged: `loss_jtoken`, `lane_live_data` (`successor_groups`,
  `label_batch(groups)`), `lane_net.labelled`, `jlive_train --fork-loss`, `jtoken_train.make_loss(fork)`, base config `stage2.fork_loss`;
  tests `test_jtoken.test_fork_all` (with mutants), `test_jlive_train`, `test_lane_train`; reviewed (ar-critic code mode: revise, the tests
  strengthened and a run-time check added).
- Runs: stage2 (3000 steps), predict, evaluate, both seeds. 100-step smoke: 0.29 s/step against 0.27 without the option (label step 62
  against 41 ms), 4.76 GB reserved; `gpu_mb.stage2` 5200 lets the two trainings run one after the other. TEST is not touched.

## Conclusion
**Verdict** (`research judge`, 2026-11-29, `verdict.json`): `forkall` **TIE**, topo F1 +0.0026 [+0.0012, +0.0041] (seeds +0.0014 /
+0.0037), no guard broken. VAL 873 frames in 22 scenes. TEST not touched. Nothing adopted.

| metric (means of the seeds) | champ | forkall |
|---|---|---|
| topo F1 | 0.7023 | 0.7049 |
| topo precision / recall | 0.734 / 0.673 | 0.742 / 0.672 |
| junction F1 | 0.322 | 0.326 |
| junction precision / recall | 0.223 / 0.586 | 0.227 / 0.581 |
| lanes found | 0.7139 | 0.7132 |
| duplicates | 0.062 | 0.057 |
| heading error deg | 8.99 | 8.79 |

- **Mechanism check (TRAIN, refuted by the card's bar):** same-class two-branch forks with both branches delivered 0.273 / 0.276
  (champion 0.126 / 0.131; bar 0.35); the second branch's mass median 0.103 / 0.092 (champion 0.000); split-class forks unchanged
  (0.670 / 0.676). Single diagnostic scripts, no record.
- **VAL link diagnosis (seed 0):** missed GT links of a fork whose source reaches another GT successor 1051 -> 991; the share of GT links
  found between delivered nodes stays 93.4 %, junction connectors unchanged.
- **Predictions:** topo F1 +0.01 not reached (inside the band); junction recall -0.005 (predicted +0.05); duplicates down.
- **Cost:** none at run time (a loss). Training: 0.30 - 0.34 s/step, 4.8 GB reserved.
- Learned: the loss moves the head in the predicted direction, but stage 2 (3000 steps at lr 1e-4, from a stage-1 head trained 12000 steps
  with today's loss) shifts it too little to pass the decode thresholds in most forks. The form tested is stage 2 only: whether the loss in
  stage 1 (which needs the successor groups in the cached data path) changes more is open.
- Follows: no adoption. A next step, if the owner wants it: the same loss in stage 1 and stage 2.
