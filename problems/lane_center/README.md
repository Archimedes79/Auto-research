# lane_center - Spurmitte

A lane-centre-line graph from camera + radar (GaussianCaR features), end to end differentiable, planner-ready, good and fast. The goal and
its metrics: `PROBLEM.md`; the modules and the rules they obey: `DESIGN.md`; the owner's decisions: `DECISIONS.md`; where things stand:
`HANDOVER.md`; the champion (the two-stage token head on the lane head B') and its numbers: `../../champions/lane_center/`.

| folder | what |
|---|---|
| `net/prep/` | data: the token cache (`lane_tokcache.py`) and its loader (`lane_ptok_data.py`), the frames and the label step of the live token path (`lane_live_data.py`), the frames and the graph ground truth (`frames.py`, `lane_gt_data.py`, `lane_tok_data.py`), targets; `LaneError` (`errors.py`), the refusal of an argument, a config, a stored file or a path |
| `net/prep/foundation/` | the GaussianCaR features made again from raw nuScenes (`gcar_features.py`) and a check against the stored ones (`check_features.py`); its `README.md` names what must exist outside the repository |
| `net/model/` | the network as one module (`lane_net.py`: `LaneNet` builds it, loads a checkpoint and runs features -> tokens -> graph; the trainers, the predict step and the evaluation use it), its parts: the lane head B' (`qgraph.py` and its parts), the token head (`jtoken.py`, the pair geometry `jtok.py`), the read-out as a named output step (`lane_readout.py`), the fusion of the sigma chain (`qfuse.py`: a token takes the lateral offset of its more certain neighbour; off in the base config) |
| `net/loss/` | the token loss (`loss_jtoken.py`) and the losses of B', the curve loss of the links (`curves.py`), the Laplace NLL of the sigma chain (`laplace.py`) |
| `training/` | `train/lane_train.py` (the stages from a run's config: its blocks `stage0` (the parts e271, e273, e292 and e293, the last off while its phases are empty) / `stage1` / `stage2` are the trainers' options, key by key, `tokens` the cache step; test `net/tests/test_lane_train.py`), `train/qgraph_train.py` (stage 0: B' from random weights, its gates `train/qgates.py`; data of its E271 phase `net/prep/grid_data.py`; test `net/tests/test_qgraph_train.py`), `train/jtoken_train.py` (stage 1), `train/jlive_train.py` (stage 2, with B' live in the loop; options of E456, off by default: `head_init random` = no stage 1, `node_lr_mult`, `curve_ramp`, `guard_ratio`; options of E457, off by default: `b_init e271` + `e271_from` = ONE run from the E271 grid head (no stage 0, no stage 1: B' built as stage 0 builds it, pyramid + node head + token head trained together), `pixel_weight`, `token_ramp`, `pyr_shield`; test `net/tests/test_jlive_train.py`), `trainer.py`, `bflc_paths.py` (where code, data and runs are), `configs/base.json`, the drawing `architecture.*` |
| `evaluation/` | `lane_predict.py` (the step `predict`: the live dump), `lane_dump.py` (the dump's checked reader, on the scored path), `adapter.py` (the evaluation step: decode and score through `Evaluation`), `jtoken_eval.py` (diagnostics: cards, decode sweep, cell rule, timing), `jtiming.py` (the timing protocol), `calib_eval.py` (a diagnostic beside a record: is the token scale of a sigma-chain run a calibrated uncertainty, from its dump; test `net/tests/test_calib.py`), `qgraph_eval.py` + `sparse_lanes/` + `lane_task/` (the scorer and its metrics) |
| `tools/viz/` | pictures of graphs over BEV and camera |
| `tools/take_over.py`, `tools/own_lane.py` | two read-only tools of the base v2 round, each with a test in `tools/tests/` (not listed in `problem.json`: protected, the owner adds the lines). `take_over.py <card folder>`: the take-over of a part of base v2 from a finished card's `verdict.json`: by D228 / D230 (the default, `--rule d228`) the judge's verdict TIE or better and no guard broken decide; the budget's readings B1 - B3, the cost B5 (from `result.json`) and the third-seed flag lo135 are printed as information, and decide only with `--rule budget`; `--composed` takes the composed cost bars, every threshold is a parameter. `own_lane.py <control runs> <variant runs>`: the own-lane reading of D202 (precision / recall at 15 and 30 m, forks with every branch, false forks a frame) of two sets of runs, both and the difference, flags at 0.02 / 0.05. Run: `python3 -m research py lane_center -m lane_center.tools.take_over ...` |
| `tools/protocol/` | a graph of this problem under a published nuScenes centreline protocol (`PLAN_nuscenes_protocol.md`; diagnostics, no record). The work is done by the suite [`NuscenesCompare/`](../../NuscenesCompare/README.md) at the top of the repository (the protocol's own evaluator and ground truth, the change of frame, the table beside the published numbers); `compare.py` is only this problem's part: the frames of TRAIN and VAL (TEST is refused, and its sample tokens are handed to the suite as its closed list), the stored outputs, and how a delivered graph is read. `ceiling`: our score ground truth against the protocol's; `run RUN ...`: the delivered graphs of lane runs; `road PKL ...`: the road graphs of `road_eval`; `table`: every result beside the published rows. Test `tools/tests/test_protocol_compare.py` (not listed in `problem.json`). Run: `python3 -m research py lane_center -m lane_center.tools.protocol.compare ...` |
| `data/splits.json` | the splits by row: TRAIN, VAL and TEST (the holdout) |
| `experiments/` | one folder per experiment |

**Road output (D199, off in the base config).** The network can put out a road-level graph per direction of travel beside the lanes, from the pyramid's
2 m and 4 m levels (`DESIGN.md` R16; `net/model/road.py`). It is trained on a lane network that stays as it is, its ground truth the GT tool's road level
(`python -m GtGenerator generate-road --rig lane_center`): a card sets `road.enabled` 1, and the road head is trained after stage 2 on the run's own
network (stage 2's CONTROL stops it; kill rules do not read its phase logs). On a stored network, by hand only (no research step):
`python -P -m lane_center.training.train.lane_train road <config>` with `road.base` set and a run name of its own (the base is never rewritten). Then
`python -P -m lane_center.evaluation.road_eval --model <model.pt>`. Test: `net/tests/test_road.py`.

**Sigma chain (off in the base config; `PLAN_sigma_chain.md`, cards E459 / E460).** A scale across the lane line for every token (`stage2.tok_sigma`; `tok_sigma_pix` 0: without the pixel scale of B' as an input), the fusion of a
token's lateral offset with its more certain neighbour's (`stage2.fuse`, `fuse_window`, `fuse_thr`, `fuse_rounds`; `net/model/qfuse.py`), a Laplace NLL on the output curve in
place of its distance term (`stage2.nll`, `nll_beta`) and on the token (`stage2.anchor_weight`); with the new pyramid (a pixel scale) trained in the extra stage 0
part `stage0.e293` (phase 10) on the stored B' (`stage0.e292_from`). A run with `tok_sigma` writes the scales into its dump (`btok` fused, `btok0` raw) and the fused position and direction before the output snap (`pos_pre`, `dirv_pre`); whether
they are an uncertainty: `python -P -m lane_center.evaluation.calib_eval <run>` -> `<run>/calib_eval.json` (mean |r| / b, the coverage of one and two scales, the rank correlation, inside
and outside the GT intersections and near the GT forks, on the matched samples and with the unmatched ones counted at the loss's cap, also on the curve before the snap (`pre`) with
the median shift of the snap (`snap_shift_median_m`); the pass line is in its docstring), by hand after the evaluation step.

**4 m context and road tokens (D200, off in the base config; card E458, `PLAN_road_tokens.md`).** The owner's sketch: stage 2 can add a self-attention over the 625 cells
of the pyramid's 4 m level to the node features (`stage2.ctx` "attn"), and road tokens on that grid, trained on the road-level GT as a cell graph and read by the lane
head through a cross-attention (`stage2.ctx` "road", `road_weight`; `net/model/context.py`, `jtoken.RoadFuse`, targets `net/prep/road_cells.py`, loss `net/loss/loss_context.py`).
Every new branch ends in a zero-initialised projection: the network starts as the champion. The arm `road` first trains the road tokens alone (`phase_r.steps`,
`training/train/ctx_pretrain.py`, inside the step `stage2`). Tests: `net/tests/test_road_tokens.py`, `net/tests/test_road_cells.py`.

## Data and runs (not in git; where the machine file says)
- `<data root>/lane_center/b123/`: the GaussianCaR features (`feats/{train,val}_{dec32,logit7}.npy`, tokens), the graph ground truth the
  headline numbers are scored against (`graph_gt_{train,val}.pkl`), poses (the scene of a frame). The features are made again by one
  command (`net/prep/foundation/README.md`: the GaussianCaR clone at a named commit, its weights by hash, raw nuScenes, the environment). A
  new extraction is not bit-identical, the rasteriser is not deterministic: measured on 44 frames (2026-11-28), dec32 differs from the
  stored arrays by 0.018 - 0.031 in the mean (mean absolute value 0.8; two new extractions differ by 0.016 - 0.020), correlation per frame
  0.993 - 0.999 in the median. So these files are kept.
- `<data root>/groundtruth/lane/9ad1d4ce30/`: the lane ground truth of GtGenerator; `<data root>/nuscenes/`: raw nuScenes (cameras for
  pictures).
- `<runs root>/lane_center/`: the runs of the experiments, the imported networks of the champion's chain (`e372_s4_s*`, `e373_cb_s*`,
  `e292_a_s*` = B', `e273_p_s*`, `e271_a_s*`), the token cache `e365_cache/`, the label tables `e357_cache/`, `e365_planb/`,
  `refiner_stats_dec32_logit7.npz`.

## What the evaluation reports (`evaluation/adapter.py`)
| measure | meaning |
|---|---|
| `graph.topo_F1` (the score), `graph.junction_F1` | connectivity along the driving direction (30 m from seeds every 5 m); forks and merges matched within 3 m |
| `graph.F1@0.5`, `graph.F1@1.0`, `graph.lanes_found`, `graph.false_len_frac` | position of the delivered lines; share of true lanes covered; delivered length off every lane |
| `graph.heading_err_deg` | zig-zag: mean angle between the delivered line and the nearest true lane (delivered length within 1.5 m of one) |
| `graph.dup_frac`, `graph.vert100_dp` | parallel duplicates; vertices per 100 m |
| `cost.ms_median`, `cost.ms_p90` | time per frame of B' + head with its layers, batch 1, RTX 3060 (the foundation features are cached and not part of it); comparable only between runs with `cost.quiet` = 1 |
| `cost.peak_MB`, `cost.params_M` | peak GPU memory of the network (weights + activations of one frame); parameters |

Results of another evaluator or ground truth are not comparable: the judge refuses them and `ledger.csv` marks them (`comparable`). Nothing is
kept compatible for old results; a number that matters is measured again.

## Use (from `autoresearch/`, under WSL)
```
python3 -m research new lane_center <slug> "<title>"     # arms are settings of training/configs/base.json (decode, import_weights, every option of the two trainers in stage1 / stage2; from_run = a finished run)
python3 -m research start lane_center E<n>               # steps predict + evaluate; a training card names "steps": ["stage1", "stage2", "predict", "evaluate"]
                                                         # (B' from the repository: "stage0", "tokens" first, with stage0.enabled and tokens.enabled 1)
python3 -m research judge lane_center E<n> --write
```
Tests: `python3 -m research tests lane_center` (the list in `problem.json`), among them `net/tests/test_net_layering.py`: the layers `net/prep` <
`net/model` < `net/loss` < `training/` | `evaluation/` for every import (DESIGN.md R13) and the style of a package, and `net/tests/test_lane_net.py`: the network as one module, `net/tests/test_e2e_reach.py`: the output loss reaches every trained module (DESIGN.md R1), `evaluation/tests/test_evaluator_hash.py`: the scored path is the evaluator hash. By
hand on the GPU: `-m lane_center.net.tests.test_lane_net fixture --gpu` (features -> tokens equals the cache bit for bit) and `-m lane_center.evaluation.tests.test_champion_gpu`
(the champion's files give the stored dump and its graphs).

The problem is the Python package `lane_center` (every code folder has an empty `__init__.py`; a module imports another as
`from lane_center.net.model import lane_net as LN`; nothing edits `sys.path`). A module is started as a module, with the module path the research
system gives (`problems/`, `autoresearch/`, the repository), never by its file:
```
python3 -m research py lane_center -m lane_center.net.tests.test_jtoken            # from autoresearch/: the problem's interpreter and module path
PYTHONPATH=..:../../autoresearch:../.. ~/miniconda3/envs/gcar/bin/python -P -m lane_center.net.tests.test_jtoken     # the same from this folder
```
