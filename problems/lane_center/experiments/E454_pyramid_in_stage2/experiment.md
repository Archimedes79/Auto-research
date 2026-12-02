# E454 the pyramid also trained by stage 2's losses: E393's arm on today's recipe

The card is the json block below: `research check <problem> E454` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E454",
 "title": "the pyramid also trained by stage 2's losses: E393's arm on today's recipe",
 "question": "on VAL: with the link curve loss of D182 and no node position loss, does a stage 2 that also trains the pyramid of B' (train_pyr 1, pyr_lr_mult 0.1, as E393's arm p) hold the champion (topo F1 inside the band, no guard broken), and does it bring the link curves closer to the lane lines?",
 "hypothesis": "E393 (2026-11-25, tag v1, summarised in training/architecture.md) trained the pyramid in stage 2 on the recipe of then (with the node position loss): p minus the matched control +0.0016 topo F1 on seed 0 (seed 1 void, a resume), the token loss alone +0.0012 / -0.0004, verdict 'stays frozen'; the pyramid's output moved 2.7 - 2.9 %; the pyramid's gradient at step 50 was 3.345 in total against 0.641 from the head's loss, so B''s own node loss, not the token loss, moves it. What is new since: the link curve loss of D182 and no node position target (the curves move the nodes and headings), and D204 (the owner wants one differentiable training). A gain above the band is not expected after E393. The honest question is non-inferiority: does the pyramid in the loss break nothing, so that E456 may use it? The new mechanism a repeat can show is the curves: the champion's delivered link curves lie 0.231 / 0.227 m from the line (seeds 0 / 1), its node head's 0.257 / 0.257 m (E441.curves, lateral_eval); the pyramid's maps and features could pull the node head's positions closer. That reading can be falsified (as a hand-run diagnostic, not a run record); the topo F1 prediction mostly cannot. The repeat differs from E393's arm p in more than the recipe: p continued a finished champion (its head and node head from e372_s4), pyr01 starts stage 2 from the stage-1 head and the stored B' (e292_a), where the pyramid's gradient is largest.",
 "prediction": 0.002,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "champ": {"from": "E450.champ", "note": "reference, no candidate: the champion of D182 (E441.curves' networks) as predicted and scored in E450 (the current evaluator)"},
  "base": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "node_pos": "none", "curve_weight": 1.0}, "gpu_mb": {"stage2": 6000}},
           "note": "the control: the champion's stage 2 (E441.curves' recipe: the stage-1 head e373_cb, no node position loss, the link curve loss, snap and close-token step at delivery) trained again, the pyramid frozen. Same code and time as the arm, so the retraining noise is in the control"},
  "pyr01": {"set": {"stage2": {"head_run": "e373_cb_s{seed}", "node_pos": "none", "curve_weight": 1.0, "train_pyr": 1, "pyr_lr_mult": 0.1}, "gpu_mb": {"stage2": 6000}},
            "note": "as base, the pyramid trained with a tenth of the stage-2 learning rate (1e-5), its own clip group; E393 measured +22 / +37 % per step and 5.27 GB reserved against 4.63 GB, so gpu_mb 6000 holds (peak reserved x 954 + 400 = about 5400)"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "curve", "after_step": 500, "above": 1.5}, {"metric": "total", "after_step": 500, "above": 2.6}],
 "note": "D204 (the owner, 2026-12-02: differentiable and trainable end to end in one step). Started under D205 (the lane chats start their prepared cards by themselves, E454 and E455 first; D195 is read as: training on the stored GT is allowed as a comparison with the champion; the D189 timing step is done and reported in the commit). What each outcome triggers: a TIE (or a KEEP) with `guards_broken` empty and the paired interval's lower end above -0.010 = E456 may add a pyramid arm (a TIE adopts nothing); a CUT, or a TIE with a lower end below -0.010 or a broken guard = the pyramid stays frozen in the one-run cards; INCONCLUSIVE = a third seed first. The GT is the stored one (the champion's labels); the same arms repeat on the refined parted GT once E453 has decided its chain. Outside the loss, as in the champion (D167): the map snap, the close-token step, the soft layers and every hard step (R1, named). The trainer's own kills (GT-node coverage, active cells, B rise) stay on"
}
```
Keys: `prediction` = the expected gain of the score over the control; `rule` may set `min_effect` (default: the problem's band),
`max_seed_spread` (the control's seeds further apart make the verdict INVALID) or `boot` (bootstrap draws); `kill` =
`[{"metric": "total", "after_step": 400, "above": 0.7}]` on the training's log.jsonl; an arm can reuse stored runs (`"from": "E12.a"`)
or take weights from a stored run through a setting (`"{runs}/E12.a_s0"`); `"kind": "measure"` measures arms without a control and without a verdict; `steps` and `split` override the problem's defaults.

## Why
- D204: one differentiable training from the cached BEV features to the graph. This is its smallest step; the pyramid is the one trainable module the
  stage-2 loss does not reach. E393 said "stays frozen" on an older recipe; D204 asks again with the curve loss, and the answer decides whether the
  one-run cards (E456, E457) may let the pyramid move.
- Cost of the question is small: stage 2 only, no new code, no new stage 0 or stage 1.

## What was seen before
- E393 (tag v1: `bev_fusion_lane_center/experiments/E393_pyramid-trained-by-the-token-loss`; `training/architecture.md`, the row "B' pixel stage pyramid, frozen"):
  topo F1 +0.0012 / -0.0004 for the token loss alone against the same recipe frozen (intervals include 0); arm p +0.0016 [+0.0003, +0.0029] on seed 0, seed 1 void;
  pyramid output moved 2.7 - 2.9 %; step time +22 % / +37 %; 5.27 GB reserved.
- E372 / R6: stage 2 (head + node head) not worse than B' frozen, no gain shown.
- E441.curves (the champion of D182; `lateral_eval.json` of both seeds): the delivered link curves lie 0.231 / 0.227 m from the lane line (seeds 0 / 1), the node head alone 0.257 / 0.257 m.
- Time (E447): stage 2 at 0.33 s a step alone (steps 600 - 1900), 0.39 at the end, 0.65 beside the other seed's stage 1; 20 / 39 min for 3000 steps.

## Prediction and what would refute it
Topo F1 of `pyr01` over `base`: +0.002 (-0.010 .. +0.008). Link-curve distance to the line (`lateral_eval`, a hand-run diagnostic on each run's dump, not a run record) against `base`: -0.010 m (-0.020 .. 0.0); the champion's own seed spread is 0.004 m. Step time
+20 to +40 %, peak GPU about 5.3 GB reserved. Refuted: `pyr01` 0.010 or more below `base` (the drift reading: CUT, the pyramid stays frozen), or the curve distance not lower than `base`'s by more than 0.004 m while topo F1 is flat (then the pyramid brings nothing the curves can use; a reading of the diagnostic).

## Validity checks (before any verdict is used)
- `net/tests/test_e2e_reach.py` green on the files of the snapshot (with `train_pyr 1` the token loss reaches the pyramid's tensors, `lines05` excepted by design; it runs on the older run e372_s4 without the curve loss, so the gradient-norm check in the log below is the one that covers today's recipe).
- `base` repeats the champion: topo F1 within 0.010 of `champ` on both seeds (E447's retrain, which also retrained stage 0: +0.0101 / +0.0010 per seed, +0.0055 pooled); reported, no gate, since the verdict is against `base`; the seeds of `base` within 0.010 (`max_seed_spread`).
- In `base` the pyramid tensors of the written `b_state` equal the stored B''s bit for bit; in `pyr01` they differ (E393: the weights moved 0.7 %, the pyramid's output 2.7 - 2.9 %).
- The log shows the pyramid's gradient norm above 0 from the first step in `pyr01`; no ROLLBACK in `train.log` of either arm.

## How the verdict is read
The standard rule against `base`, with the problem's guards. Reported with the verdict: every ratio of E450's table, the link-curve distance to the line
(`evaluation/lateral_eval.py` on each run's dump, as E441), the own-lane reading (D202) for both seeds once its tool exists (until then the scratch script
`temp/steps_explain_2026-12-01/ego_diag.py`), seconds per step and peak GPU memory, and the node gate numbers of B' before and after stage 2.

## Design delta
At an adoption only. R1's last sentence ("today GaussianCaR and the pyramid are frozen (train_pyr 0)") and R6 ("stage 2 head and B' node head together")
change. Inference is unchanged (R3).

## Plan
- No code. D205: this chat starts the card, before E455 and E453. D189 timing step (2026-12-02, about 200 steps each, load 4 - 16 from other chats, no code changed): `base` 0.59 s a step, `pyr01` 0.80 (+36 %, 5.27 GB reserved); the profile of `base` shows backward 0.215 s, labels 0.12 s and the curve loss 0.11 s a step (a python loop over the frames with GPU syncs); no waste that can be removed bit for bit in half an hour, so no change.
  `research check lane_center E454`; `research start lane_center E454` (both seeds; the worker waits for the GPU slots and memory itself).
- Budget: two trained arms x two seeds x (stage 2 25 - 40 min + predict 3 + evaluate 3) = about 2.5 - 3 GPU hours.

## Conclusion
Judged 2026-12-02 08:18 (`research judge lane_center E454 --write`, records commit 7dc6393e). Score `graph.topo_F1`, split VAL (873 frames, 22 scenes: the judge warns that
a scene bootstrap is narrow below about 30 scenes), 2 seeds, 2000 draws, band 0.010, control `base`. The runs: all four finished stage 2, predict and evaluate; no ROLLBACK in any `train.log`.

**Verdict: `pyr01` TIE, `champ` TIE** (reference only). `guards_broken` is empty for both.

| arm | pooled topo F1 | gain over `base` | interval | seed 0 / seed 1 gain |
|---|---|---|---|---|
| `base` (control) | 0.7050 | | | 0.7022 / 0.7078 (spread 0.0056, rule 0.010) |
| `pyr01` | 0.7060 | +0.0010 | [+0.0000, +0.0020] | +0.0014 / +0.0005 |
| `champ` (E450.champ) | 0.7048 | -0.0003 | [-0.0008, +0.0002] | +0.0000 / -0.0006 |

- Prediction (+0.002, range -0.010 .. +0.008): hit; the gain is +0.001, a tenth of the band and below the seed spread of the control (0.0056). Both seeds have the same sign, the pooled interval's lower end is +0.00004.
- Guards, `pyr01` against `base` (pooled): junction F1 0.3126 -> 0.3134, F1@1.0 0.8554 -> 0.8554, lanes found 0.7169 -> 0.7171, duplicates 0.0637 -> 0.0621, vertices per 100 m 17.45 -> 17.41. None broken.
- Validity checks: (1) `base` repeats the champion: topo F1 within 0.0003 of `champ` (seed 0 +0.00003, seed 1 -0.0006; E447, which also retrained stage 0, was +0.0101 / +0.0010); the control's seeds are within 0.0056. (2) Pyramid tensors of `b_state` (hand check, scratch): in `base` 57 of 57 equal the stored B' (`e292_a_s0` / `_s1`) bit for bit; in `pyr01` 55 of 57 differ (the two that do not are `lines05.weight/bias`, which the loss does not reach by design), the relative L2 change of the pyramid is 0.77 % / 0.79 % (E393: 0.7 %). (3) The pyramid's gradient is above 0 from step 1 (0.716 from the head's loss alone, then `gn_pyr` 3.9 / 5.7 at step 100 and 3.3 / 4.0 at step 3000 in the log), no ROLLBACK. The pyramid's output change (E393: 2.7 - 2.9 %) and the node gate numbers of B' before and after stage 2 were not measured here.
- Link curves (hand-run diagnostic `lateral_eval` on the four dumps, not a run record; main's code): the delivered links lie 0.231 / 0.227 m from the lane line in `base` (seeds 0 / 1; the champion's numbers of E441.curves, 0.231 / 0.227, are reproduced) and 0.230 / 0.227 m in `pyr01`; the node head's links 0.256 / 0.257 m in both arms. The change is -0.001 / 0.000 m against the predicted -0.010 m (-0.020 .. 0.0) and the champion's own seed spread of 0.004 m: the second refutation condition of the card (curve distance not lower by more than 0.004 m while topo F1 is flat) is met. Nodes within 0.15 m of the line after the snap: 0.393 -> 0.393 (seed 0), 0.398 -> 0.399 (seed 1).
- Own-lane reading (D202, `ego_diag.py` copied to scratch, 873 frames with a start, start found 0.97 in every run): recall at 30 m 0.786 -> 0.789 (seed 0), 0.825 -> 0.818 (seed 1); precision at 30 m 0.787 -> 0.785 / 0.786 -> 0.785; forks complete 0.822 -> 0.828 / 0.753 -> 0.736; false forks per frame 0.281 -> 0.289 / 0.355 -> 0.346. Recall and precision move by at most 0.007; the largest change, forks complete -0.017 in seed 1 (0.753 -> 0.736), is of the size of the difference between `base` and `champ` of that seed (0.012) and far below the difference between the two seeds (0.822 against 0.753): flat, no sign.
- Cost: peak GPU allocated 4.13 -> 4.82 GB (+17 %), reserved 4.64 -> 5.27 GB (+14 %), as E393 (5.27 GB). Seconds per step cannot be read from these runs (the machine was shared: `base` 0.33 s in the quiet part, 0.91 s beside other jobs; `pyr01` 0.41 to 0.91 s); the D189 timing step measured +36 % (0.59 -> 0.80 s a step, same load).

What was learned: training the pyramid with the stage-2 losses (head loss, link curve loss, no node position loss) on the stage-1 head and the stored B' breaks nothing and
brings nothing: +0.001 topo F1, no change of the link-curve distance, own-lane reading flat, +17 % GPU memory and about a third more time per step. E393's answer ("stays
frozen") holds on today's recipe, too, for the champion's quality; what is new is only that the pyramid in the loss is safe (non-inferiority shown within +-0.002), so the
differentiable end-to-end claim of D204 does not cost anything at stage 2. The mechanism the card named (the pyramid's features pulling the node head's positions towards the
line through the curve loss) is not seen.

What follows (card rule): a TIE with `guards_broken` empty and the interval's lower end above -0.010 means E456 **may** add a pyramid arm; nothing is adopted, nothing in
the champion changes. The data give no reason to spend the +36 % time and the memory on a pyramid arm in the first one-run training: E456 stays as it is (one arm, frozen
pyramid), the arm can be added later if the one-run training shows a gap the pyramid could close. Not run: a third seed (not INCONCLUSIVE), the repeat on the refined parted GT (waits for E453's decision, see the note).
