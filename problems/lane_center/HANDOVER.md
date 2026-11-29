# HANDOVER - lane_center (rewritten, not appended)

**State 2026-11-29.** The champion is `champions/lane_center/E435.champ/` (D167): the weights of E372 S4 (D120) delivered with the map snap
of the nodes (`qsnap`, E428) and the close-token step before the head (`qthin`, E430); the base config's stage 2 delivers with both (trained
without them). VAL topo F1 0.700721 / 0.703830 (seed 0 / 1), junction F1 0.329 / 0.316, 21 ms per frame, evaluator bf49712e5977. The former
champion `E396.champ` (0.668 / 0.681) is a comparison network. Measured and not adopted on 2026-11-28: stage 2 with random token thinning
(E429), a path loss through junctions (E431: +0.031 lanes found, more duplicates; E433 with the close-token step: duplicates stay), the head
reading the pixel maps (E432). E397 (keep threshold 0.5 against 0.6) is a TIE.

**Next.**
1. New work starts from the champion's settings in `training/configs/base.json`: a change enters the code default-off with its test, the
   card switches it on; `research tests lane_center` and `research anchor lane_center E435.champ_s0` after a change of the code.
2. Open since v1 (`PROBLEM.md` "Known gaps"): the SD-map association as a stage of the delivered chain, the past at token level, speed.
   The step `predict` reads no GT of its frames (`LiveData(tables=False)`: no table, no GT store; `test_jtoken_eval` `live_gt_free`), but it
   still runs on the frames of B''s token cache (order, tokens_exact), a file built with GT labels (its name holds the GT store key, its GT
   fields are memory-mapped, never read): TEST or unlabelled frames need a frame source without that cache. On TRAIN the row list is the
   length of `graph_gt_train.pkl` (`frames.Frames`).
3. The close-token step ends in a hard cut (R1 names it): a soft form of it is open.

**Know.** VAL has 22 scenes: the judge warns that a scene bootstrap below about 30 scenes is narrow. Training: the step `stage0` trains B'
from random weights as in v1 (`training/train/qgraph_train.py`: the E271 grid head, the E273 phases, the E292 a phases with the Matrix-NMS
layer, a gate after each), the step `tokens` caches the run's own tokens; both are off by default (`stage0.enabled`, `tokens.enabled`), and
then `stage1` / `stage2` train from the kept B' (E292 a) and its stored token cache. The step `predict` dumps the delivered tokens (B' at
batch 4), the evaluation step decodes and scores them: the `cost` in `result.json` is that read-out, not the network's time (16.21 ms per
frame, v1). The anchor re-scores the stored dump; it does not run the network again. The evaluator files (`adapter.py` `EVALUATOR_FILES`:
every lane module on the scored path stored dump -> prediction -> numbers; `evaluation/tests/test_evaluator_hash.py` keeps the list
complete) are hashed into every result: a change, even of a comment, makes old runs incomparable (the judge refuses a `from` control). A
refused argument, config or stored file raises `LaneError` (`net/prep/errors.py`). A TEST evaluation is not built yet:
`-m lane_center.net.prep.lane_tokcache build` takes train and val only and the token loaders refuse `test`, so `research test lane_center`
ends in the step `predict`; that path (the test rows are in the val features) is built before the owner's TEST row. The same holds for BEV
Fusion (`evaluation/bev_sets.py`). Owner of the code: the lead chat of a round.
