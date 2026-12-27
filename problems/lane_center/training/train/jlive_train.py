"""Trainer of E372 (stage S4 of the token champion, D113): the JOINT fine-tune of the champion token head with B' in the loop (`net/model/lane_net.LaneNet`: B''s tokens and the labels made live in every step). A run starts it through the research worker (`training/train/lane_train.py stage2`).

    python -P -m lane_center.training.train.jlive_train --name e372_s4_s0 --seed 0 --head-run e373_cb_s0 --train-nodes 1 --steps 3000 --bs 8 --lr 1e-4 --workers 4 [--live-inputs 1] [--b-run runs/e292_a_s0] [--b-weight 1.0] [--head-seed N] [--b-state-from R] [--train-pyr 1 --pyr-lr-mult 0.1]
        [--token-nms dir14] [--deliver-nms dir14] [--output-snap map] [--fork-loss all] [--node-pos lateral|none] [--assign-map 1]
        [--curve-weight 1.0] [--assign-level link] [--assign-detach 1] [--node-lr-mult 0.1] [--curve-ramp 5000] [--guard-ratio 2.0]
        [--ctx attn|road] [--ctx-rounds 1] [--road-weight 1.0] [--ctx-lr-mult 1.0] [--ctx-init <run>]
        [--tok-sigma 1 [--tok-sigma-pix 0] [--fuse 1 --fuse-window 3.0 --fuse-thr 0.3 --fuse-rounds 1] [--nll 1] [--nll-beta 0.5] [--anchor-weight 0.3]]
    python -P -m lane_center.training.train.jlive_train --name R --seed 0 --head-init random --none-weight 0.25 [--ident e292_a] [--head-seed N] --train-nodes 1 ...      (E456: no --head-run)
    python -P -m lane_center.training.train.jlive_train --name R --seed 0 --head-init random --none-weight 0.25 --train-nodes 1 --train-pyr 1 --b-init e271 --e271-from runs/e271_a_s0/model.pt
        [--pixel-weight 1.0] [--token-ramp 4000] [--pyr-shield 4000] --node-pos none --curve-weight 1.0 --steps 20000 --lr 5e-4 ...      (E457: no --head-run, no --b-run)

The options in brackets (all off by default): --curve-weight W (D177): + W x the curve loss (`curves`: every link's curve between two tokens lies on
the GT lane centre and runs in its direction; each item carries its GT centre lines); with --node-pos none B''s node loss has no position term, so the
positions move only through the curves; --assign-level link (D177, with --assign-map 1): the links instead of the tokens are assigned to the map's pieces
(`link_assign`); --assign-map 1 (D172): the head assigns every token to the pieces of the frame's map (`jtoken` amap, its map
encoder started from B''s); each training item carries a random map of its lane GT (`map_sim` 'train' mode), the labels come from the GT lane a token lies on
(`map_store.assign_targets`) and `loss_jtoken.assign_nll` (weight 1) joins the loss; --node-pos lateral (D172): B''s node loss measures a node's position across the GT line only (`loss_qgraph.node_loss`
pos='lateral'; event nodes keep the full offset); --fork-loss all: a source with several GT successors learns each of them (`loss_jtoken` fork='all', the
live labels split by successor: `lane_live_data.successor_groups`); without it any one of them satisfies the loss; --token-nms: the named directional
close-token step in the network's forward (`qthin.PRESETS`, kept in the model); --output-snap: the model delivers its nodes moved onto the pixel map
(`qsnap.PRESETS`; no loss reads it); --deliver-nms: the model delivers WITH the named close-token step (its args `token_nms`), the training runs without
it (the champion's recipe, D167); not together with --token-nms; --assign-detach 1 (D184, with --assign-map 1): the assignment reads the tokens
detached, so its loss trains the two map modules alone (the map assigns, it sets no geometry), and they are clipped on their own. The sigma chain (PLAN_sigma_chain.md, the `--tok-sigma` line of the usage: each option
off by default, the run is then the champion's): --tok-sigma 1: the head gives every token a scale across its lane line (`jtoken` `sigma`, `out["btok"]`, 0.3 m at the start; with `pix_sigma` in B''s args the pixel scale at the
token is an input too: `sigma_pix`, derived in `resolve`; --tok-sigma-pix 0 leaves it out, the head is then the one of a B' without the pixel scale and the pyramid's `logb1` is not read); --fuse 1: after the head the tokens' positions are fused to the more certain neighbour along the short links (`LaneNet.fused`, `qfuse.fuse`: window, link threshold,
rounds), the curve loss reads the fused positions, the labels / nn_min / the assignment the unfused tokens; --nll 1: the curve loss measures a sample by the Laplace NLL across the GT line with the scale of the curve
(`curves.curve_loss` sigma=) in place of the distance; --anchor-weight W: + W x `curves.anchor_loss` (each kept token's lateral miss against its own scale: the scale trains, the position does not). Logged: btok_mean,
btok_lo / btok_hi (the kept tokens at a bound), bhit (their sum), fuse_share (the kept tokens with a parent), anchor, anchor_z, curve_nll, curve_b, curve_z. The kill `sigma pinned`: from step 500 the mean of `bhit` over
the last 200 steps above 0.5.

Arms (card section 0): z = `--train-nodes 0` (B' frozen, the head's loss only), s4 = `--train-nodes 1` (B''s node head trains on the head's loss + b_weight x its own node loss `loss_qgraph.node_loss`; the head keeps the graph of its inputs: `--live-inputs 0`
with `--train-nodes 1`, E372's control arm b, is refused: the tag v1 has it). `--seed` = B''s seed (the default `--b-run` runs/e292_a_s<S>, the frame order of the E365 cache; the head run must be of the same seed), `--head-seed` = the data order (default: the head run's).
One step: `no, tk = net.tokens(x)`; the head on `head_inputs(tk)` (queued before the labels: its forward overlaps with the CPU label step); `net.labelled(tk, ..., gate=False)`; loss = `loss_jtoken.jtoken_loss` with the head run's none weight (stage 2 takes
stage 1's loss; a head run of a removed option is refused: `lane_net.check_removed`) + b_weight x B''s node loss (s4; computed in float32 outside the autocast, logged in every arm, under no_grad in z). The head runs in fit's bf16 autocast as in S1, B' in float32 (`LaneNet.tokens`); no cudnn / TF32 flag is set.
`trainer.fit` trains `Joint` (the `LaneNet` + the record of the kill rules): its optimiser gets the head and B''s node head (the frozen tensors are left out), one cosine schedule (5 % warm-up), the same lr for both; its checkpoint holds both (resume, roll-back) and the record of the kill rules (extra state).
fit's joint clip is OFF (clip=0: it only measures, `grad_norm` of the log); the CLIP IS PER GROUP: the head's gradients at 3.0 on their own, the node head's at 3.0 on their own (B''s node gradient is 8.7 - 17.6 against the head's ~0.5: one clip would scale the head's step
by ~0.17 in s4 only), done in `StepHook`, torch's global optimiser pre-step hook (fit keeps its optimiser to itself: the hook runs after fit's backward, right before AdamW's step). The kill rules (card), each stops the run with `Kill` (non-zero exit):
  live        the head's `live_inputs` is the arm's in every step (s4: a silent False would train B' on its own loss only); at the first step of a process the head's loss gives the node head a gradient of norm > 0 (s4);
              at the first update of a process no tensor of B' outside the trained node head (z: none of B') holds a gradient
  finite      the head's loss and B''s node loss are finite in every step (fit alone would skip such a step)
  overflow    a frame over `lane_tokcache.PMAX` target pairs (`lane_live_data.LabelOverflow`): the step is skipped (a NaN loss: fit's skip, no optimiser step) and counted; kill when the count exceeds 1 % of the steps done, from step 100 on
  B rise      (s4) the mean of B''s node loss over the most recent 200 steps above 1.2 x its mean over steps 1 - 200, checked at every step after step 200
  learning    the head's update norm (AdamW's step from its state, the decoupled weight decay left out) finite and > 0 on every logged step; the mean of the HEAD's loss over steps 1500 - 2000 at most 1.10 x its mean over steps 1 - 200 (every arm)
A kill writes its reason into the file KILLED and status.json (`killed`); such a folder is never resumed.
Logs (every logged step, fit's row of log.jsonl): the head's loss parts, `head` (the head's loss), `b_loss` and its parts b_*, b_start / b_mean (the start mean and the running mean of B''s loss), h_start, overflow (the count), clip_head / clip_nodes (the two clip factors), upd_head (the
head's update norm); over the last 100 steps of the process: label_s (seconds of the label loop per step) and the moving labels pair_cov (in-gate GT pairs / GT links), n_valid (valid tokens per frame), gt_cov (GT nodes with a token / GT nodes); of the step: nn_min (the smallest
distance in m between two valid live tokens of a frame) and pos_grad_max (the largest |gradient| of the head's loss on the live token positions; s4 only, NaN in z); s4 every 200 steps and at the last step: ushare (the one-step
preconditioned share |g_head / (sqrt(v_hat) + eps)| / (that + |g_b / (sqrt(v_hat) + eps)|) on the node head, g_b = the gradient of b_weight x B''s loss, g_head = the full gradient - g_b, v_hat = AdamW's second moment of the state) and gshare (the same with the raw gradient norms).
Pairing: the frame tokens of the first 5 batches are logged; a resume and a roll-back of fit's guard (lr x 0.7) are logged and listed in status.json (`resumed_at`, `rollbacks_at`): the pair with the twin arm is broken from there.
model.pt: the head in the format of `jtoken_train` (state, args with live_inputs) + b_state (the complete `QGraph` state of B' after training) + b_args (the B' run's args) + rec; `lane_net.LaneNet.from_checkpoint` rebuilds the network. It is written, read back and checked
(the head and B' as trained, bit for bit; B' outside the node head, and in z all of B', as at the start); with --deliver-layers (D222) its args also hold the named soft output layers (`jtoken.DELIVER_LAYERS`), which the training never runs; a failure renames fit's .done to .done.FALSE and sets status.json `state` failed. A folder that holds another recipe is refused; the same recipe is resumed. `main` needs a GPU (no smoke run: the
50-step gate runs the real data); `train(a, runs, ckpt_every)` is the loop without that check (`ckpt_every` TEST-ONLY). Tests: net/tests/test_jlive_train.py

THE SKETCH'S CONTEXT (D200, PLAN_road_tokens.md; all off by default, the network is then the champion's bit for bit): --ctx attn = blocks 5 + 6 of the owner's sketch (a self-attention
over the 625 cells of the 4 m level, its result added to the 2 m node features through a zero-initialised projection: `context.Context`); --ctx road = + the road tokens
(blocks 7, 12 - 14) and the head's cross-attention onto them (block 15, `context.RoadFuse`, a zero-initialised projection); --ctx-rounds 1|2 the rounds of block 5;
--road-weight W: + W x the road-token loss (`loss_context`: the road-level GT as a cell graph on the 4 m grid, `road_cells`; 0 = the road tokens are trained by the lane
loss only, their loss is logged without a gradient); --ctx-lr-mult: the new modules' lr = this x the schedule's (their own AdamW group and clip group); --ctx-init R: the
context module starts from the `ctx_state` of the run R (phase R, `ctx_pretrain`). The head's old tensors start at the head run's weights, `rfuse` fresh (output at 0).
Kill rules added: the zero-initialised output projections hold a gradient at step 1, every other new tensor but the road loss's own heads (the named gap) at step 50;
the road loss (--road-weight > 0) falls below 0.8 x its first-200-step mean by step 1500 (with --ctx-init, a pre-trained start: it must not rise above 1.5 x). model.pt adds `ctx_state` + `ctx_args`.
Logged beside (the card's 'engaged or not'): `proj_norm` (the zero-initialised projections' norm = their movement from 0; `proj_norm_fuse` / `proj_norm_rfuse` apart), `gn_ctx`, `clip_ctx`, and with --ctx road `fuse_out` / `fuse_x` / `fuse_ratio` (the cross-attention's output norm against the lane token's) and `fuse_att_max`; the road loss and its cell-graph scores (`road_*`).
E393 (the pyramid trained by the token loss): `--b-state-from R` starts B' from R's b_state (R made on the same base B' file `--b-run`, whose sha256 still checks the cache; R's file sha256 in the recipe); `--train-pyr 1` trains B''s pyramid too
(`LaneNet(train_pyr=)`: out of no_grad, no pixel loss) in its own AdamW group at `--pyr-lr-mult` x the schedule's lr (`trainer.fit`'s per-group lr_mult) and its own clip group (CLIP); at the first step its gradient from the head's loss must be
finite and > 0 (Kill), the tensors it does not reach are logged; logged steps add gn_head / gn_nodes / gn_pyr (before the clip), pshare (the pyramid's share of the three), clip_pyr, upd_nodes / upd_pyr. Two kills of every arm on the per-step
record cov / nact (GT-node coverage; ACTIVE cells per frame: existence above P_ACTIVE before the top-K cut, uncapped, since the valid tokens saturate at K): the mean of the last 200 steps below 0.95 x / above 1.25 x the mean of steps 1 - 200 (cov_start / cov_mean / nact_start / nact_mean in the log). The B-rise kill acts only where B''s node
loss is in the loss (train_nodes and b_weight > 0). The export lets `pyr.*` move with train_pyr; the base of every check is the start state (after --b-state-from).

E456 (one run from a random head, all off by default; D204): --head-init random starts the head from a seeded random init instead of the weights of a head run and trains it on the live tokens from the first step: no --head-run, no stage 1. What a head run gives
otherwise comes from the options: --ident (the cache of B', default e292_a = stage 1's; --b-run defaults to runs/<ident>_s<seed> as with a head run), --none-weight (needed: stage 1's loss weight), --head-seed (the data order and the init; default --seed, as `jtoken_train`: the
champion's chain draws its stage-1 head with seed + 2, so the default is NOT that init, and --head-seed 2 is exactly it). The init is `seed_all(head seed)`, then `lane_net.build_head`: the head's own training-forward counter `step` is 0, so its key weights switch from the input
existence to its own p_none at forward 1000 of this run. The log names the seed and the sha256 of the start state. --node-lr-mult M: B''s node head's lr = M x the schedule's, in an AdamW group of its own (trainer.fit's `lr_mult`; the head keeps the schedule's; with --train-pyr
the pyramid is a third group); 1 = one group with the head as before. --curve-ramp N: the weight of the curve loss grows linearly from 0 to --curve-weight over the first N steps (`curve_weight_at`: weight x min(1, step / N), step = fit's step number of the row), logged as `curve_w`;
0 = the constant weight. fit's loss-spike guard (a roll-back at 1.2 x the best 100-step mean of the TOTAL loss, judged at the logged steps from 400 on once a checkpoint exists: step 600) reads the total with the ramped term in it, so the ramp can trip it. --guard-ratio R (> 1; default off = fit's own 1.2) is passed to fit's `guard_ratio`: the roll-back
at R x the best; fit and its guard are not changed.

E457 (ONE run from the E271 grid head, all off by default; D204; the owner's standard: a network trained from scratch in one run): --b-init e271 --e271-from <the E271 head's model.pt> trains the pyramid, B''s node head and the token head TOGETHER in this one stage-2 run:
no stage 0, no token cache tensors, no stage 1. (E467, --b-init random: the same run, but the pyramid keeps its seeded init as well: no --e271-from, e271_sha256 None, no stored network enters the weights, and the node gate is read without the E271 comparison, `qgates.NO_REF`. The pyramid then learns from scratch: give --pyr-lr-mult accordingly.) B' is built as stage 0 builds it (`B_ARGS` = width 48 and the champion's Matrix-NMS layer; `seed_all(--seed)`, `lane_net.build_b`), its pyramid loaded from the E271 head (`PyramidHead.load_e271`; the file's sha256 is in the recipe), its node head
at the seeded init. B''s link, section, map-encoder and assignment heads stay as built and are NOT trained (the card drops them; model.pt carries them in `b_state`, which `LaneNet.from_checkpoint` needs complete). The head starts random: --head-init random is required, and --train-nodes 1,
--train-pyr 1; no --head-run, --b-run, --b-state-from, --assign-map, --ctx. The frames are those of the stored cache of --ident (as E456): the live loader still checks that cache's frames.json, no B' sha is checked (there is no base B'). The losses are the stages' own functions (imported):
--pixel-weight W: + W x `loss_qgraph.pixel_loss(P, ...)` (stage 0's pixel loss, pos l1) on the pyramid output of the step with the pixel targets of the frame (`LiveData(pixels=True)`: `batch['pixels']`), so the maps stay maps while the head's losses move the pyramid; 0 = off;
(--centre-width S, E478: the pixel loss's centre map learns the soft target exp(-d^2 / 2 S^2) in place of `losses.SIGMA` = 1 m, in its cross-entropy, its Dice term and the weight of its direction term; the offset term, the coverage and precision terms and the other maps are as without it; off by default: absent from the run's args.)
--token-ramp N: the weight of ALL the head's terms (its loss, the curve loss, the assignment loss) grows linearly from 0 to 1 over the first N steps (`curve_weight_at`, logged as `head_w`); B''s node loss and the pixel loss are at full weight from step 1; 0 = no ramp;
--pyr-shield N: in the first N steps the head's branch (the tokens the head and the label step read) comes from a SECOND node-stage pass on the DETACHED pyramid output, while B''s node loss and the pixel loss read the attached one: the head's loss gives the pyramid exactly nothing,
B''s own losses train it, the node head gets both; from step N + 1 on one pass (head and node loss on the same attached output); `shield` in the log is 1 while it holds; 0 = no shield. Optimiser: the head at --lr, B''s node head at --lr x --node-lr-mult, the pyramid at --lr x --pyr-lr-mult
(`param_groups`), a clip group each, as above.
Gate: every GATE_EVERY steps and at the last step B''s node gate of stage 0 (`qgates.gate`, phase 3: `gate_nodes` on GATE_N evenly spaced VAL frames, float32) is read and `gate_node_f1`, `gate_node_prec_2m`, `gate_node_rec_2m` ride in fit's row of that step (B' as it stands at the START of the step); the model's modes
and the torch RNGs are put back (`gate_row`), so the training batches do not depend on it. A gate that cannot be read gives NaN (a kill rule on the metric fires on it).
Kill rules of this mode (`verdict` with relative=False): the four rules RELATIVE to the mean over steps 1 - 200 (B''s node loss rise, the GT-node coverage, the active cells, the head's late loss) are OFF: a random node head and a ramp move those numbers on purpose. Kept: a non-finite loss (the pixel loss too);
the LabelOverflow count, loosely inside the ramp (more than OVERFLOW_RAMP_MAX = 20 % of the steps since step 100, judged once 100 of them are done: the tokens of a not yet trained node head may overlap) and as before after it (1 % of the steps since the ramp's end, judged 100 steps after it); a LabelOverflow step does NOT skip the update here: B''s own terms (the node loss and the pixel loss do not read the labels) are computed and trained on it, only the head's terms are left out (else a high overflow rate would be a fixed point: the same state, a new batch, the same skip; only fit's `max_bad` would stop it, as a crash), and `rec["b"]` / `rec["nact"]` hold its B' numbers; `live` (the head's live_inputs; at the first step the head's loss reaches the node head);
the pyramid at the first step: B''s node loss gives it a gradient > 0, and the head's loss gives it exactly 0 while --pyr-shield holds (else finite and > 0); the frozen-tensor check of the first update. A node head at its init makes no valid token (its existence starts at sigmoid(-4) = 0.018 against the bar `lane_tokcache.P_ACTIVE` 0.05), so the head's loss is an empty sum, a zero with a graph, until B''s own loss has lifted some cell: the head's first-step checks (above, and "the head's loss reaches the node head") and its update-norm rule ("not learning") wait for the first step whose batch holds a valid token (`tokens` in the hook's record). Two kills of the mode that are not relative to steps 1 - 200 (`verdict`, relative=False): no active cell at all in the first TOKENS_BY = 1000 steps ("the node head made no valid token"), and B''s node loss over the last 200 steps above B_BLOW = 1.5 x the lowest 200-step mean of the windows that end at step 400 or later (`b_blow`).
The card's own `kill` list (levels set from a seed-0 probe on the gate rows) is the kill rule of this mode.
The evaluation's `check_b` compares every tensor of B' that stays as built with a START state, named by args b_state_from / b_state_sha256: in this mode it is the run's own file <name>/start/model.pt (b_state = B' as it starts: the E271 pyramid (random: the seeded one), the seeded node head, the rest as built; `start_file`), written once, checked at a resume.
Limits of this mode, to be read with its log: fit's loss-spike guard reads the TOTAL loss, the ramped head terms included, so a ramp can trip it (--guard-ratio is to be set and `rollbacks_at` of status.json read, as E456); a resume draws a new batch order (`resumed_at` flags it), the resume test (test_jlive_train) is state-exact only for the same batches; a gate row rides in the row that fit logs, so the gate row of a step that fit skips (a
non-finite loss or gradient) is lost, the next one comes 1000 steps later; --curve-ramp and --token-ramp together are refused (two ramps on the curve loss multiply).
"""
import argparse
import collections
import contextlib
import hashlib
import json
import math
import os

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

from lane_center.training import bflc_paths as BP  # where code, data and runs are
from lane_center.training.train import jlive_tracer as JTR
from lane_center.training.train import jtoken_train as JKT
from lane_center.net.prep import carried as CR
from lane_center.net.prep import more_frames as MF
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.model import context as CX
from lane_center.net.model import jtoken as JK
from lane_center.net.model import lane_net as LN
from lane_center.net.model import pyramid as PY
from lane_center.net.prep import lane_ptok_data as LP
from lane_center.net.prep import lane_tokcache as LC
from lane_center.net.loss import curves as LCV
from lane_center.net.loss import loss_jtoken as LJ
from lane_center.net.loss import loss_qgraph as LQG
from lane_center.net.loss import loss_context as LRT
from lane_center.net.prep import map_store as MST
from lane_center.net.model import qfuse as QF
from lane_center.net.model import qsnap as QS
from lane_center.net.model import qthin as QTH
from lane_center.training import trainer as T

RECIPE = ("seed", "head_run", "head_sha256", "b_run", "b_sha256", "train_nodes", "live_inputs", "b_weight", "none_weight", "head_seed", "bs", "steps", "lr",
          "b_state_from", "b_state_sha256", "train_pyr", "pyr_lr_mult",
          "token_nms", "output_snap", "deliver_nms", "deliver_layers", "fork_loss", "node_pos", "assign_map", "curve_weight", "assign_level", "assign_detach",
          "ctx", "ctx_rounds", "road_weight", "ctx_lr_mult", "ctx_init", "ctx_init_sha256", "road_signature", "gt_splits", "gt_table", "gt_intersections",
          "tok_sigma", "fuse", "fuse_window", "fuse_thr", "fuse_rounds", "nll", "nll_beta", "anchor_weight", "tok_sigma_pix",
          "head_init", "ident", "node_lr_mult", "curve_ramp", "guard_ratio",
          "node_d", "head_d", "head_ffn", "ctx_append", "compile",
          "b_init", "e271_from", "e271_sha256", "pixel_weight", "token_ramp", "pyr_shield", "centre_width",
          "tracer_weight", "tracer_start", "tracer_ramp", "tracer_ego", "tracer_signature", "backward", "quarter", "tracer_read", "carried", "dir_loss", "more", "one_owner")
RECIPE_DEFAULTS = dict(b_state_from=None, b_state_sha256=None, train_pyr=0, pyr_lr_mult=1.0,       # E393's keys as a config of before them reads (the other keys: `lane_net.ARCH_DEFAULTS`)
                       token_nms=None, output_snap=None, deliver_nms=None, deliver_layers=None, fork_loss=None, node_pos=None, assign_map=0, curve_weight=0.0, assign_level="node",
                       assign_detach=0, ctx=None, ctx_rounds=1, road_weight=0.0, ctx_lr_mult=1.0, ctx_init=None, ctx_init_sha256=None, road_signature=None, gt_splits="joint", gt_table=None, gt_intersections="map",
                       tok_sigma=0, fuse=0, fuse_window=3.0, fuse_thr=0.3, fuse_rounds=1, nll=0, nll_beta=0.5, anchor_weight=0.0, tok_sigma_pix=1,
                       head_init="stage1", node_lr_mult=1.0, curve_ramp=0, guard_ratio=None,
                       node_d=None, head_d=None, head_ffn=None, ctx_append=None, compile=None,
                       b_init=None, e271_from=None, e271_sha256=None, pixel_weight=0.0, token_ramp=0, pyr_shield=0, centre_width=None,
                       tracer_weight=None, tracer_start=None, tracer_ramp=None, tracer_ego=None, tracer_signature=None, backward=None, quarter=None, tracer_read=None, carried=None, dir_loss=None, more=None, one_owner=None)
B_ARGS = dict(width=48, soft_nms=["mnms", 1.75, 0.1])  # E457: the B' that stage 0 builds for the champion (qgraph_train's width, E292 a's Matrix-NMS layer; test_lane_train pins it to base.json)
GATE_EVERY, GATE_N = 1000, 150                      # E457: the node gate every GATE_EVERY steps (and at the last) on GATE_N VAL frames
K = 512                     # tokens per frame, as the cache
CLIP = 3.0                  # the clip of each group (the head, the node head)
LOG_EVERY = 100             # fit's logged steps
WIN = 200                   # the start window (steps 1 - 200) of B''s and the head's loss, and the running window of B''s loss
B_RISE = 1.2                # kill: B''s node loss of the most recent WIN steps above B_RISE x its start mean (where it is in the loss: train_nodes and b_weight > 0)
COV_DROP = 0.95             # kill (E393, every arm): the GT-node coverage of the most recent WIN steps below COV_DROP x its mean over steps 1 - WIN
NACT_RISE = 1.25            # kill (E393, every arm): the ACTIVE cells per frame (existence above lane_tokcache.P_ACTIVE on the whole 2 m map, before the top-K cut: uncapped; the valid tokens are this count capped at K, so they cannot show a blow-up past the budget) of the most recent WIN steps above NACT_RISE x its mean over steps 1 - WIN
H_LATE, H_RISE = (1500, 2000), 1.10                 # kill: the head's loss over steps 1500 - 2000 above H_RISE x its start mean (every arm)
BHIT_FROM, BHIT_MAX = 500, 0.5                      # kill (the sigma chain): from step 500 the mean of `bhit` over the last WIN steps above BHIT_MAX (a scale at a bound for more than half of the kept tokens)
BHIT_BANDS = (1.1, 0.97)                            # `bhit`: a scale below 1.1 x the lower bound or above 0.97 x the upper bound counts as at a bound
OVERFLOW_MAX, OVERFLOW_FROM = 0.01, 100             # kill: more LabelOverflow steps than 1 % of the steps done, from step 100 on
OVERFLOW_RAMP_MAX = 0.20                            # kill (E457): inside the ramp (`start` > 0) the bound is this share of the steps since step OVERFLOW_FROM, judged once OVERFLOW_FROM of them are done
TOKENS_BY = 1000                                    # kill (E457): not one active cell (`rec["nact"]`) in the first TOKENS_BY steps: the node head made no valid token
B_BLOW, B_BLOW_FROM = 1.5, 400                      # kill (E457): B''s node loss over the most recent WIN steps above B_BLOW x the lowest WIN-step mean of the windows that end at step B_BLOW_FROM or later
SHARE_EVERY = 200           # s4: the update share every 200 steps (and at the last step)
FRAMES_LOGGED = 5           # the frame tokens of the first 5 batches are logged (the pairing of the arms)
R_BY, R_DROP, R_UP = 1500, 0.8, 1.5     # kill (D200, --road-weight > 0): the road loss over the WIN steps before step R_BY below R_DROP x its first-WIN mean (above R_UP x with --ctx-init: a pre-trained start must not blow up)
GRAD_OUT, GRAD_INNER = 1, 50            # kill (D200): the step by which the zero-initialised output projections / every other new tensor (but the named gap) must hold a gradient


class Kill(RuntimeError):
    """a kill rule of the card fired (module docstring): the run stops with a non-zero exit"""


def arm(train_nodes):
    return "s4" if train_nodes else "z"


def levels(text):
    """--ctx-append: '4,8' -> [4, 8], distinct levels (m) of `pyramid.CONTEXT`"""
    out = [int(v) for v in text.split(",")]
    if len(set(out)) != len(out) or not set(out) <= set(PY.CONTEXT):
        raise argparse.ArgumentTypeError(f"{text!r}: distinct levels of {sorted(PY.CONTEXT)}")
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0, help="B''s seed: the default --b-run, the frame order of its E365 cache; the head run must be of this seed")
    ap.add_argument("--head-run", default=None, dest="head_run", help="the champion head under runs/ (e.g. e373_cb_s0): the start weights and the loss options (needed unless --head-init random)")
    ap.add_argument("--head-init", default="stage1", choices=("stage1", "random"), dest="head_init", help="E456: 'stage1' = the weights of --head-run; 'random' = a seeded random head (--head-seed, default --seed) that learns on the live tokens: "
                    "no head run and no stage 1, --none-weight needed, --ident its cache")
    ap.add_argument("--ident", default=None, help="E456, with --head-init random: the cache of B' (stage 1's ident, default e292_a: --b-run defaults to runs/<ident>_s<seed>); a head run gives its own")
    ap.add_argument("--none-weight", type=float, default=None, dest="none_weight", help="E456, with --head-init random: the head's none weight (stage 1's --none-weight); a head run gives its own")
    ap.add_argument("--b-run", default=None, dest="b_run", help="B''s run folder relative to the problem folder (default runs/<the head run's ident>_s<seed>)")
    ap.add_argument("--train-nodes", type=int, choices=(0, 1), required=True, dest="train_nodes", help="1: B''s node head trains (arm s4); 0: B' frozen (arm z)")
    ap.add_argument("--live-inputs", type=int, choices=(0, 1), default=1, dest="live_inputs", help="1: the head keeps its inputs' graph (s4); 0: it cuts them (only with --train-nodes 0)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--b-weight", type=float, default=1.0, dest="b_weight", help="the weight of B''s node loss in the loss (s4)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--head-seed", type=int, default=None, dest="head_seed", help="the data order (default: the head run's head seed); with --head-init random also the init (default: --seed)")
    ap.add_argument("--b-state-from", default=None, dest="b_state_from", help="E393: a jlive run under runs/ whose b_state is the start B' (its base B' file must be --b-run's); default: --b-run's own state")
    ap.add_argument("--train-pyr", type=int, choices=(0, 1), default=0, dest="train_pyr", help="E393: 1 = B''s pyramid trains too (on the loss of the step; it has no pixel loss here); needs --train-nodes 1")
    ap.add_argument("--pyr-lr-mult", type=float, default=1.0, dest="pyr_lr_mult", help="E393: the pyramid's lr = this x the schedule's (its own AdamW group); only with --train-pyr 1")
    ap.add_argument("--token-nms", default=None, choices=sorted(QTH.PRESETS), dest="token_nms", help="the network trains WITH the named directional close-token step in its forward (qthin.PRESETS) and keeps it")
    ap.add_argument("--output-snap", default=None, choices=sorted(QS.PRESETS), dest="output_snap", help="the model delivers its nodes moved onto the pixel map (qsnap.PRESETS); no loss reads it")
    ap.add_argument("--fork-loss", default=None, choices=("all",), dest="fork_loss", help="'all': a source with several GT successors learns each of them (loss_jtoken fork='all'); off = any one of them satisfies the loss")
    ap.add_argument("--assign-map", type=int, choices=(0, 1), default=0, dest="assign_map", help="D172: 1 = the head assigns every token to the map's pieces (jtoken amap; a random map of the lane GT per item, the loss loss_jtoken.assign_nll); kept in the model")
    ap.add_argument("--node-pos", default=None, choices=("lateral", "none"), dest="node_pos", help="D172: B''s node loss measures the position across the GT line only (loss_qgraph node_loss pos='lateral'; event nodes keep the full offset); "
                    "D177 'none': no position term (the positions move through the curve loss); off = the offset to the target point")
    ap.add_argument("--curve-weight", type=float, default=0.0, dest="curve_weight", help="D177: + this x the curve loss of the links (curves: the link's curve on the GT lane centre, in its direction; each item carries its GT centre lines); 0 = off")
    ap.add_argument("--assign-level", default="node", choices=("node", "link"), dest="assign_level", help="D177, with --assign-map 1: 'link' assigns every link (the section between two tokens) to the map's pieces "
                    "((P_i + P_j) / 2, labelled at its midpoint, weighted by its probability) instead of every token")
    ap.add_argument("--assign-detach", type=int, choices=(0, 1), default=0, dest="assign_detach", help="D184, with --assign-map 1: the assignment reads the tokens' features, positions and headings detached: "
                    "its loss trains the two map modules only (the map assigns, it sets no geometry), which are clipped on their own")
    ap.add_argument("--ctx", default=None, choices=("attn", "road"), help="D200: the sketch's context: attn = blocks 5 + 6, road = + the road tokens and the head's cross-attention (blocks 7, 12 - 15); kept in the model")
    ap.add_argument("--ctx-rounds", type=int, choices=(1, 2), default=1, dest="ctx_rounds", help="D200: the rounds of the self-attention on the 4 m level (the owner: one, at most two)")
    ap.add_argument("--road-weight", type=float, default=0.0, dest="road_weight", help="D200, with --ctx road: + this x the road-token loss (the cell graph of the road-level GT); 0 = logged, not trained")
    ap.add_argument("--ctx-lr-mult", type=float, default=1.0, dest="ctx_lr_mult", help="D200: the new modules' lr = this x the schedule's (their own AdamW group and clip group)")
    ap.add_argument("--ctx-init", default=None, dest="ctx_init", help="D200: a run under runs/ whose model.pt holds the ctx_state to start the context module from (phase R, `ctx_pretrain`)")
    ap.add_argument("--deliver-nms", default=None, choices=sorted(QTH.PRESETS), dest="deliver_nms", help="the model delivers WITH the named close-token step (qthin.PRESETS); the training runs without it")
    ap.add_argument("--deliver-layers", default=None, choices=sorted(JK.DELIVER_LAYERS), dest="deliver_layers", help="D222: the model delivers WITH the named soft output layers (jtoken.DELIVER_LAYERS), written into its args at the export; the training runs without them")
    ap.add_argument("--gt-splits", default="joint", choices=("joint", "parting"), dest="gt_splits", help="D188: the GT's splits and merges at the map's joint (as stored) or where two branches are 0.5 m apart ('parting', `lane_parting.parted`): the labels and the centre lines")
    ap.add_argument("--gt-table", default=None, choices=("refined",), dest="gt_table", help="D198: the refined training table (`lane_table`) for a run on the stored lane GT (the parted GT has it always)")
    ap.add_argument("--gt-intersections", default="map", choices=("map", "outline"), dest="gt_intersections", help="D221: stop / exit and the intersection areas of the labels: the map's (the stored GT) or the "
                    "guessed outlines' (D221): node tables, pixel targets and centre lines; with --b-init, the stored splits and no refined table")
    ap.add_argument("--tok-sigma", type=int, choices=(0, 1), default=0, dest="tok_sigma", help="the sigma chain (PLAN_sigma_chain.md): 1 = the head gives every token a scale across its lane line (`jtoken` sigma head, 0.3 m at the start); "
                    "reads the pixel scale at the token too when B''s pyramid has one (--tok-sigma-pix)")
    ap.add_argument("--tok-sigma-pix", type=int, choices=(0, 1), default=1, dest="tok_sigma_pix", help="with --tok-sigma 1: 1 = the head reads the pixel scale at the token when B''s pyramid has one (`sigma_pix`, derived from B''s args); "
                    "0 = it does not (the head has no pixel input, the pyramid's `logb1` is not read)")
    ap.add_argument("--fuse", type=int, choices=(0, 1), default=0, help="the sigma chain: 1 = the delivered positions are fused to the more certain neighbour along the short links (`qfuse.fuse`); needs --tok-sigma 1")
    ap.add_argument("--fuse-window", type=float, default=3.0, dest="fuse_window", help="--fuse: the neighbours within this distance in m")
    ap.add_argument("--fuse-thr", type=float, default=0.3, dest="fuse_thr", help="--fuse: the neighbours whose short-link probability is at least this")
    ap.add_argument("--fuse-rounds", type=int, default=1, dest="fuse_rounds", help="--fuse: the rounds of the fusion (a round fuses the previous round's values)")
    ap.add_argument("--nll", type=int, choices=(0, 1), default=0, help="the sigma chain: 1 = the curve loss measures each sample by the Laplace NLL across the GT line with the scale of the curve (`curves.curve_loss` sigma=) in place of the distance; "
                    "needs --tok-sigma 1 and --curve-weight > 0")
    ap.add_argument("--nll-beta", type=float, default=0.5, dest="nll_beta", help="the beta of the beta-NLL (`laplace.laplace_nll`) of the curve NLL and the token anchor")
    ap.add_argument("--anchor-weight", type=float, default=0.0, dest="anchor_weight", help="the sigma chain: + this x the token anchor (`curves.anchor_loss`: the Laplace NLL of each token's lateral miss against its scale; trains the scale only); needs --tok-sigma 1")
    ap.add_argument("--node-lr-mult", type=float, default=1.0, dest="node_lr_mult", help="E456: B''s node head's lr = this x the schedule's (its own AdamW group, trainer.fit's lr_mult); 1 = one group with the head; needs --train-nodes 1")
    ap.add_argument("--curve-ramp", type=int, default=0, dest="curve_ramp", help="E456: the weight of the curve loss grows linearly from 0 to --curve-weight over the first N steps (N <= --steps); 0 = constant; needs --curve-weight")
    ap.add_argument("--guard-ratio", type=float, default=None, dest="guard_ratio", help="E456: fit's loss-spike guard rolls back at this x the best 100-step mean of the total loss (must be > 1); default: fit's own 1.2")
    ap.add_argument("--b-init", default=None, choices=("e271", "random"), dest="b_init", help="E457: 'e271' = ONE run from the E271 grid head: B' built as stage 0 builds it, its pyramid from --e271-from, its node head from the seeded init; the pyramid, the node head and the token head train together "
                    "(needs --head-init random --train-nodes 1 --train-pyr 1; no --head-run / --b-run / --b-state-from). E467: 'random' = the same one run, but the pyramid keeps its seeded init too: no stored network, no --e271-from")
    ap.add_argument("--e271-from", default=None, dest="e271_from", help="E457, with --b-init e271: the E271 grid head's model.pt (e.g. runs/e271_a_s0/model.pt) that the pyramid starts from")
    ap.add_argument("--pixel-weight", type=float, default=0.0, dest="pixel_weight", help="E457, with --b-init e271 or random: + this x stage 0's pixel loss (`loss_qgraph.pixel_loss`) on the pyramid output; 0 = off")
    ap.add_argument("--centre-width", type=float, default=None, dest="centre_width", help="E478, with --pixel-weight: the sigma in m of the centre map's soft target in the pixel loss (its cross-entropy, Dice and direction weight); default: losses.SIGMA (1 m)")
    ap.add_argument("--token-ramp", type=int, default=0, dest="token_ramp", help="E457, with --b-init e271 or random: the weight of all the head's losses grows linearly from 0 to 1 over the first N steps (N <= --steps); 0 = no ramp")
    ap.add_argument("--pyr-shield", type=int, default=0, dest="pyr_shield", help="E457, with --b-init e271 or random: for the first N steps the head's loss gives the pyramid no gradient (its tokens come from a second node-stage pass on the detached pyramid output); 0 = no shield")
    ap.add_argument("--node-d", type=int, default=None, dest="node_d", help="E469, with --b-init: the width of B''s node head and node token (default 64)")
    ap.add_argument("--head-d", type=int, default=None, dest="head_d", help="E469, with --head-init random: the token head's width (default 64)")
    ap.add_argument("--head-ffn", type=int, default=None, dest="head_ffn", help="E469, with --head-init random: the token head's feed-forward size (default 128)")
    ap.add_argument("--ctx-append", type=levels, default=None, dest="ctx_append", help="E469, with --b-init: pyramid levels in m (e.g. 4,8) sampled at every token and appended to the head's token embedding")
    ap.add_argument("--tracer-weight", type=float, default=0.0, dest="tracer_weight", help="with --b-init: the lane tracer's head on the step's pyramid (`jlive_tracer`): its pixel loss from the first step, the tracker's loss from "
                    "--tracer-start, the whole x this; 0 = off")
    ap.add_argument("--tracer-start", type=int, default=6000, dest="tracer_start", help="the first step with the tracker's loss")
    ap.add_argument("--tracer-ramp", type=int, default=2000, dest="tracer_ramp", help="the steps over which the tracker's loss grows from 0 to its weight")
    ap.add_argument("--tracer-ego", type=float, default=0.15, dest="tracer_ego", help="the share of the tracer's training paths that begin under the car")
    ap.add_argument("--tracer-read", default=None, dest="tracer_read", choices=sorted(JTR.READS), help="with --tracer-weight: the tracker's step also reads the lane head's node tokens by attention "
                    "(PLAN_token_tracer.md; `jlive_tracer.READS`): tok2 = the pixel maps and two reads of the tokens, tok1 = one read, tokonly2 = the tokens alone, two reads, "
                    "land2 = tok2 whose step says its stride and puts its control point on the fork, the merge or the end of the way")
    ap.add_argument("--backward", type=float, default=0.0, help="E487: the share of the training items that come turned back to front with every lane driven the other way (`lane_live_data.backward`; 0 = off)")
    ap.add_argument("--quarter", type=float, default=0.0, help="E487: the share of the training items that come turned by one, two or three quarter turns (`lane_live_data.quartered`; 0 = off)")
    ap.add_argument("--carried", type=int, choices=tuple(CR.OPTION), default=0, help="E499, with --b-init: 1 = the pyramid also reads the carried state (`net/prep/carried.py`: what the features of the earlier frames of the scene said about every place, moved with the car), "
                    "one convolution that starts at zero; the model delivers with the start rule (`carried.DELIVERED`), written into its b_args at the export; 2 = the same on the features and states of the front network that reads half pictures (E509, `carried.FRONTS`)")
    ap.add_argument("--more", default=None, choices=MF.SETS, help="D244: a set of TRAIN frames beside the split (`net/prep/more_frames.py`), shuffled in with it: more drives, the same number of steps")
    ap.add_argument("--dir-loss", default=None, choices=("curve", "both"), dest="dir_loss", help="a wrong direction is paid in proportion to its angle (`loss_qgraph.DIRECTION` chord) in place of 1 - cos: "
                    "'curve' = in the curve loss (lines that sway), 'both' = in B''s node loss as well (headings that turned round)")
    ap.add_argument("--one-owner", type=int, choices=(0, 1), default=0, dest="one_owner", help="1 = a link's target is the one token assigned to the next GT node, not every token near it (E512, `lane_tokcache.owned`): "
                    "a second token beside it is a wrong answer")
    ap.add_argument("--compile", type=int, choices=(0, 1), default=0, help="1 = torch.compile on the step's heavy element-by-element chains (`compile_step`) and expandable GPU segments; "
                    "the first step compiles for 1 - 2 minutes")
    a = ap.parse_args(argv)
    assert a.tracer_weight >= 0 and (a.b_init or not a.tracer_weight), f"--tracer-weight {a.tracer_weight}: not negative, and only with --b-init (the step's pyramid is what the tracer reads)"
    assert not a.tracer_weight or (0 < a.tracer_start <= a.steps and a.tracer_ramp >= 0 and 0 <= a.tracer_ego <= 1), \
        f"--tracer-start {a.tracer_start} in (0, --steps], --tracer-ramp {a.tracer_ramp} >= 0, --tracer-ego {a.tracer_ego} in [0, 1]"
    assert not a.tracer_weight or (a.gt_splits == "joint" and a.gt_intersections == "map" and not a.gt_table), \
        "--tracer-weight: the tracer's targets are the stored lane GT's (without --gt-splits, --gt-intersections, --gt-table)"
    assert a.tracer_weight or not a.tracer_read, "--tracer-read needs --tracer-weight (it is the step of the tracer's head)"
    assert not (a.tracer_read and a.token_nms), ("--tracer-read with --token-nms is not built: the tracer would read the thinned tokens in the training and, as `LaneNet.roads` "
                                                 "gives them to it, the tokens before the close-token step at the delivery")
    assert a.gt_intersections == "map" or (a.b_init and a.gt_splits == "joint" and not a.gt_table), \
        "--gt-intersections outline is built for the one run (--b-init) on the stored splits, without --gt-table"
    assert a.b_init or not (a.node_d or a.ctx_append), "--node-d and --ctx-append need --b-init (B' and its pyramid are built by the run; a stored B' has its own widths)"
    assert a.b_init or not a.carried, "--carried needs --b-init (the run builds the pyramid that reads the state)"
    assert not (a.carried and (a.backward or a.quarter)), "--carried and the turned items (--backward, --quarter) do not go together"
    assert a.head_init == "random" or not (a.head_d or a.head_ffn), "--head-d and --head-ffn need --head-init random (a head run's weights are the default head's)"
    assert a.node_d is None or (a.node_d > 0 and a.node_d % 8 == 0), f"--node-d {a.node_d}: a positive multiple of 8 (the node head's group norm and attention heads)"
    assert (a.head_d is None or (a.head_d > 0 and a.head_d % LN.ARCH["heads"] == 0)) and (a.head_ffn is None or a.head_ffn > 0), \
        f"--head-d {a.head_d} --head-ffn {a.head_ffn}: positive, the width a multiple of the {LN.ARCH['heads']} heads"
    assert a.ctx or (a.ctx_rounds == 1 and a.road_weight == 0 and a.ctx_lr_mult == 1.0 and not a.ctx_init), "--ctx-rounds, --road-weight, --ctx-lr-mult and --ctx-init need --ctx"
    assert a.road_weight >= 0 and (a.ctx == "road" or a.road_weight == 0), f"--road-weight {a.road_weight}: not negative, and only with --ctx road"
    assert a.ctx_lr_mult > 0, f"--ctx-lr-mult {a.ctx_lr_mult}: > 0"
    assert (a.head_init == "random") == (a.head_run is None), "--head-init random takes no --head-run (the head starts from a random init); --head-init stage1 needs one"
    assert a.head_init == "random" or (a.ident is None and a.none_weight is None), "--ident and --none-weight go with --head-init random: a head run gives its own"
    assert a.head_init == "stage1" or a.none_weight is not None, "--head-init random needs --none-weight (there is no head run to take it from)"
    assert a.head_init == "stage1" or a.ctx in (None, "attn"), "--head-init random takes --ctx attn only (--ctx road starts from a stage 1 head and phase R; that pair is not tested)"
    assert a.assign_map or not a.assign_detach, "--assign-detach 1 needs --assign-map 1"
    assert not (a.token_nms and a.deliver_nms), "--token-nms trains with the step, --deliver-nms only delivers with it: give one"
    assert a.curve_weight >= 0, f"--curve-weight {a.curve_weight}: not negative"
    assert a.assign_level == "node" or a.assign_map, "--assign-level link needs --assign-map 1"
    assert a.steps > 0 and a.bs > 0 and a.lr > 0 and a.b_weight >= 0, f"--steps {a.steps} --bs {a.bs} --lr {a.lr} --b-weight {a.b_weight}"
    assert a.live_inputs or not a.train_nodes, "--live-inputs 0 with --train-nodes 1 (E372's control arm b: B''s node head on its own loss only) no longer exists (the tag v1 keeps it)"
    assert not a.train_pyr or a.train_nodes, "--train-pyr 1 needs --train-nodes 1 (the pyramid learns from the head's loss through the node head)"
    assert a.pyr_lr_mult > 0 and (a.train_pyr or a.pyr_lr_mult == 1.0), f"--pyr-lr-mult {a.pyr_lr_mult}: > 0, and only with --train-pyr 1"
    assert a.tok_sigma or not (a.fuse or a.nll or a.anchor_weight), "--fuse, --nll and --anchor-weight need --tok-sigma 1 (the scale they use)"
    assert a.tok_sigma or a.tok_sigma_pix, "--tok-sigma-pix 0 needs --tok-sigma 1 (it is the head's pixel input it leaves out)"
    assert not a.nll or a.curve_weight > 0, "--nll replaces the distance of the curve loss: it needs --curve-weight > 0"
    # --fuse-thr 0 (review N5) would let every pair pass the link gate (`qfuse`: g >= thr): an unlinked, more certain token could shadow a linked parent with w = 0
    assert a.fuse_window > 0 and 0 < a.fuse_thr < 1 and a.fuse_rounds >= 1, f"--fuse-window {a.fuse_window} > 0, --fuse-thr {a.fuse_thr} in (0, 1), --fuse-rounds {a.fuse_rounds} >= 1"
    assert a.nll_beta >= 0 and a.anchor_weight >= 0, f"--nll-beta {a.nll_beta} --anchor-weight {a.anchor_weight}: not negative"
    assert a.node_lr_mult > 0 and (a.train_nodes or a.node_lr_mult == 1.0), f"--node-lr-mult {a.node_lr_mult}: > 0, and only with --train-nodes 1"
    assert 0 <= a.curve_ramp <= a.steps and (a.curve_weight > 0 or a.curve_ramp == 0), f"--curve-ramp {a.curve_ramp}: not negative, not above --steps {a.steps}, and only with --curve-weight > 0"
    assert a.guard_ratio is None or a.guard_ratio > 1.0, f"--guard-ratio {a.guard_ratio}: above 1 (a roll-back at or below the best loss would fire at once)"
    assert (a.b_init == "e271") == (a.e271_from is not None), "--b-init e271 and --e271-from go together (--b-init random takes no --e271-from)"
    assert a.b_init or not (a.pixel_weight or a.token_ramp or a.pyr_shield), "--pixel-weight, --token-ramp and --pyr-shield need --b-init e271 (or random)"
    assert not a.b_init or (a.head_init == "random" and a.train_nodes and a.train_pyr and not (a.b_run or a.b_state_from or a.assign_map or a.ctx)), \
        f"--b-init {a.b_init} needs --head-init random --train-nodes 1 --train-pyr 1 and takes no --head-run, --b-run, --b-state-from, --assign-map or --ctx (B' is built here, its link / map heads are not trained)"
    assert not (a.b_init and a.curve_ramp and a.token_ramp), f"--b-init {a.b_init}: --curve-ramp and --token-ramp are two ramps on the curve loss (they multiply): give one"
    assert a.pixel_weight >= 0 and 0 <= a.token_ramp <= a.steps and 0 <= a.pyr_shield <= a.steps, f"--pixel-weight {a.pixel_weight} --token-ramp {a.token_ramp} --pyr-shield {a.pyr_shield}: not negative, the steps not above --steps {a.steps}"
    assert not (a.b_init and a.tok_sigma), "--tok-sigma 1 with --b-init e271 was never built together (that B' has no pixel scale, the ramps and the token anchor were never joined)"
    assert not (a.dir_loss and a.nll), "--dir-loss with --nll was never built together (the NLL curve loss has its own direction term)"
    assert not a.dir_loss or (a.train_nodes and a.curve_weight > 0), "--dir-loss needs --train-nodes 1 and --curve-weight > 0 (the losses it is a form of)"
    assert a.centre_width is None or (a.centre_width > 0 and a.pixel_weight > 0), f"--centre-width {a.centre_width}: above 0, and only with --pixel-weight (it is the pixel loss's target)"
    return a


def _abs(p):
    return BP.resolve(p)


def road_signature():
    """the signature of the road-level GT store (`GtGenerator.road_signature`): what the road-token loss reads"""
    import GtGenerator
    return GtGenerator.road_signature()


def head_args(a, runs):
    """the args of the start head that the run takes over: the head run's (the seed it learned on checked; its removed options refused: `lane_net.check_removed`, among them a cache root or K of its own: this trainer builds the tokens of the one cache at K;
    `build_head` builds the champion architecture); with --head-init random (E456) there is no head run, the options say it: --ident, --none-weight, the head seed (default --seed)"""
    if a.head_init == "random":
        return dict(seed=a.seed, ident=a.ident, none_weight=a.none_weight)
    h = LN.load_checkpoint(os.path.join(runs, a.head_run, "model.pt"))["args"]
    assert h.get("seed") == a.seed, f"--seed {a.seed}: the head run {a.head_run} learned on the tokens of B' seed {h.get('seed')}"
    LN.check_removed(h, f"the head run {a.head_run}")
    return h


def resolve(a, runs):
    """the run's args: the CLI + the start head's none weight, ident and seed (`head_args`) + the paths and sha256 of both start checkpoints (a random head has no file: head_sha256 None). --b-init e271 (E457): no base B' (b_run None, no b_sha256 key), the
    E271 head's sha256, and the run's own start file (`start_file`) as b_state_from"""
    h = head_args(a, runs)
    one = bool(a.b_init)
    b_run = None if one else a.b_run or LP.b_run(h.get("ident") or "e292_a", a.seed)            # the B' of the head's cache (a run's own: its stage 0)
    b_sha = None if one else BP.file_sha256(os.path.join(_abs(b_run), "model.pt"))
    s_sha = None
    if a.b_state_from:                                                                          # E393: the start B' = the b_state of a jlive run made on the same base B' file (the architecture, the cache check)
        p = os.path.join(runs, a.b_state_from, "model.pt")
        s = LN.load_checkpoint(p)
        assert "b_state" in s, f"--b-state-from {a.b_state_from}: its model.pt carries no b_state"
        assert s["args"].get("b_sha256") == b_sha, f"--b-state-from {a.b_state_from}: its base B' file (b_sha256 {str(s['args'].get('b_sha256'))[:12]}) is not --b-run {b_run} ({b_sha[:12]})"
        s_sha = BP.file_sha256(p)
    steps = dict(token_nms=QTH.PRESETS[a.token_nms] if a.token_nms else None, output_snap=QS.PRESETS[a.output_snap] if a.output_snap else None,      # the settings the model keeps
                 deliver_nms=QTH.PRESETS[a.deliver_nms] if a.deliver_nms else None,
                 deliver_layers=JK.DELIVER_LAYERS[a.deliver_layers] if a.deliver_layers else None)
    if a.tok_sigma:                                                                             # the sigma chain: the head reads the pixel scale at the token when B''s pyramid has one (stored) and --tok-sigma-pix is 1
        steps["sigma_pix"] = int(bool((LN.load_checkpoint(os.path.join(_abs(b_run), "model.pt")).get("args") or {}).get("pix_sigma")) and a.tok_sigma_pix == 1)
    out = dict(dict(vars(a), **steps), ident=h.get("ident") or "e292_a",
               none_weight=LN.ARCH_DEFAULTS["none_weight"] if h.get("none_weight") is None else h["none_weight"],          # (a key stored as None means the default, as `lane_net.build_head` reads it)
               head_seed=a.head_seed if a.head_seed is not None else (h["seed"] if h.get("head_seed") is None else h["head_seed"]),
               b_run=b_run, head_sha256=None if a.head_init == "random" else BP.file_sha256(os.path.join(runs, a.head_run, "model.pt")), b_sha256=b_sha, b_state_sha256=s_sha,
               ctx_init_sha256=BP.file_sha256(os.path.join(runs, a.ctx_init, "model.pt")) if a.ctx_init else None,
               road_signature=road_signature() if a.ctx == "road" else None,            # the road GT of the run, pinned: a GT change after the start is another experiment
               e271_sha256=None)
    if a.centre_width is None:                                                                  # E478: a run without it keeps the args of before the option
        out.pop("centre_width")
    if a.tracer_weight:                                                                         # the tracer's GT form, pinned as the road GT is
        from lane_center.net.prep import road_targets as RT
        out["tracer_signature"] = RT.signature("lane")
    else:                                                                                       # a run without the tracer keeps the args of before the option
        for k in ("tracer_weight", "tracer_start", "tracer_ramp", "tracer_ego"):
            out.pop(k)
    if not a.tracer_read:                                                                       # a tracer that does not read the tokens keeps the args of before the option
        out.pop("tracer_read")
    for k in ("node_d", "head_d", "head_ffn", "ctx_append"):                                    # E469: so does a run without the widths and the appended context
        if out[k] is None:
            out.pop(k)
    out["carried"] = CR.OPTION[a.carried] or None                                                      # E499: which state the run reads: a resume under another one is refused
    out["more"] = MF.signature(a.more) if a.more else None                                          # D244: the list of scenes is part of the recipe
    for k in ("compile", "backward", "quarter", "carried", "dir_loss", "more", "one_owner"):                                                           # E487: and a run without the compiled step and the turned items
        if not out[k]:
            out.pop(k)
    if one:                                                                                     # E457: the evaluation's `check_b` reads b_sha256 where it is a key, and the start state from b_state_from
        out.pop("b_sha256")
        sp = start_path(runs, a.name)
        out.update(e271_sha256=BP.file_sha256(_abs(a.e271_from)) if a.e271_from else None, b_state_from=f"{a.name}/start", b_state_sha256=BP.file_sha256(sp) if os.path.exists(sp) else None)
    return out


def check_start(args, folder):
    """before anything is written: a folder that a kill rule stopped (its KILLED file) is never resumed; a folder that already holds a run is only RESUMED (the same recipe), never another run's; a run of a removed
    option is refused (`lane_net.check_removed`)"""
    killed = os.path.join(folder, "KILLED")
    assert not os.path.exists(killed), f"{folder} was stopped by a kill rule ({open(killed, encoding='utf-8').read().strip()}): it is not resumed, use another --name"
    held = [f for f in ("config.json", "ckpt.pt", "model.pt") if os.path.exists(os.path.join(folder, f))]
    if held:
        c = json.load(open(os.path.join(folder, "config.json"))) if "config.json" in held else {}
        LN.check_removed(c.get("args") or {}, folder)
        old = {k: (c.get("args") or {}).get(k, RECIPE_DEFAULTS.get(k, LN.ARCH_DEFAULTS.get(k))) for k in RECIPE}                    # a run of before an option has its default
        assert c.get("design") == "jlive" and old == {k: args.get(k) for k in RECIPE}, f"{folder} holds {held} of another run ({c.get('design')}, {old}): use another --name"


class Joint(LN.LaneNet):
    """what `trainer.fit` trains: the lane network (the token head + B'). `rec` = the record of the kill rules (b / h: B''s node loss and the head's loss of every step done, NaN on a skipped one; overflow: the steps skipped by LabelOverflow;
    E393: cov / nact: the GT-node coverage (GT nodes with a token / GT nodes of the batch, NaN without GT) and the active cells per frame (existence above P_ACTIVE, before the top-K cut) of every step done, NaN on a skipped one) rides in the
    checkpoint as extra state, so that a resume and a roll-back keep the rules right"""

    def __init__(self, b, head, K, train_nodes, train_pyr, nms=None, out_snap=None, ctx=None, chain=None):
        super().__init__(b, head, K, train_nodes, train_pyr, nms=nms, out_snap=out_snap, ctx=ctx, chain=chain)
        self.rec = dict(b=[], h=[], overflow=[], cov=[], nact=[])                             # a run with a token scale also records `bhit` (the share of kept tokens whose scale sits at a bound), from its first step
        if ctx is not None and ctx.road is not None:
            self.rec["r"] = []                                                  # D200: the road-token loss of every step done where it is in the loss, NaN on a skipped one

    def get_extra_state(self):
        return {k: list(v) for k, v in self.rec.items()}

    def set_extra_state(self, s):
        self.rec = {k: list(v) for k, v in s.items()}
        if self.ctx is not None and self.ctx.road is not None:
            self.rec.setdefault("r", [])                                        # a checkpoint of before the road loss has no r


def build(args, runs):
    """-> (Joint: the head of the head run with the arm's live_inputs and its weights (--head-init random: the seeded init of `build_head`, its `step` counter 0), B' of the B' run with the node head trainable in s4 (and its pyramid with train_pyr), its state the
    b_state of `b_state_from` when given (strict); B''s run args). --b-init e271 (E457): B' of `B_ARGS` as stage 0 builds it (`seed_all(seed)`, then `build_b`: its node head, links, map encoder and assigner are the seeded init) with the E271 head's pyramid; no B' file"""
    rand = args.get("head_init") == "random"
    if rand:
        T.seed_all(args["head_seed"])                                                           # the init is the seed's alone, as `jtoken_train.train` draws it
    elif args.get("ctx"):
        torch.manual_seed(int(args["head_seed"]) + 7919)                                        # D200: the new modules' start weights are a function of the data seed (the default path draws nothing)
    head = LN.build_head(args, B_ARGS["width"])                                                 # the width: of the appended context (E469, with --b-init only: B' of B_ARGS)
    if rand:
        new = list(head.state_dict())                                                           # all of it starts here (--assign-map: the map encoder starts as B''s, below)
    else:
        state = LN.load_checkpoint(os.path.join(runs, args["head_run"], "model.pt"))["state"]
        new = [k for k in head.state_dict() if k not in state]                                  # --assign-map: the new parts of the head keep their start; --ctx road: its cross-attention layer; --tok-sigma: its scale head
        fresh = lambda k: ((args.get("assign_map") and k.startswith(("amap_enc.", "amap_asg."))) or (args.get("ctx") == "road" and k.startswith("rfuse."))      # noqa: E731
                           or (args.get("tok_sigma") and k.startswith(("sigma_head.", "sigma_common"))))
        assert all(fresh(k) for k in new), f"the head run {args['head_run']} lacks {new[:4]}"
        head.load_state_dict(dict({k: head.state_dict()[k] for k in new}, **state))
    if args.get("b_init"):                                                                      # E457: B' as stage 0 builds it, its pyramid the E271 head's (E467, 'random': the pyramid keeps its seeded init)
        p = _abs(args["e271_from"]) if args["b_init"] == "e271" else None
        assert p is None or BP.file_sha256(p) == args["e271_sha256"], f"{p} changed since the run was resolved"
        one_b = dict(B_ARGS, **({"node_d": args["node_d"]} if args.get("node_d") else {}), **({"carried": args["carried"]} if args.get("carried") else {}))      # E469: B''s node head and node token wider; E499: its pyramid reads the carried state
        T.seed_all(args["seed"])
        b_args, b = dict(one_b), LN.build_b(one_b)
        if p is not None:
            n_e271, want = b.pyr.load_e271(p), len(LN.load_checkpoint(p)["state"]) - 2         # (`load_e271` skips a tensor whose name or shape differs: all but the grid head's out.weight / out.bias must fit)
            assert n_e271 == want, f"{p}: {n_e271} of the {want} body tensors of the E271 head fit B''s pyramid (width {B_ARGS['width']}): another width or another head"
    else:
        b_args = LN.load_checkpoint(os.path.join(_abs(args["b_run"]), "model.pt")).get("args") or {}
        b = LN.load_b(_abs(args["b_run"]))
    c = 3 * b.pyr.w                                                                            # the 4 m level (feat4) and the 2 m node features (feat2) are 3 x the pyramid's width wide
    ctx = CX.Context(mode=args["ctx"], rounds=args["ctx_rounds"], c4=c, c2=c, seed=int(args["head_seed"]) + 7919) if args.get("ctx") else None
    if ctx is not None and args.get("ctx_init"):                                                # phase R: the context module starts from its pre-training (strict)
        p = os.path.join(runs, args["ctx_init"], "model.pt")
        assert BP.file_sha256(p) == args["ctx_init_sha256"], f"{p} changed since the run was resolved"
        ck = LN.load_checkpoint(p)
        assert ck["ctx_args"] == ctx.args, f"--ctx-init {args['ctx_init']}: its context module {ck['ctx_args']} is not this run's {ctx.args}"
        ctx.load_state_dict(ck["ctx_state"])
    joint = Joint(b, head, K, train_nodes=bool(args["train_nodes"]), train_pyr=bool(args.get("train_pyr")), nms=args.get("token_nms"), out_snap=args.get("output_snap"), ctx=ctx,
                  chain=LN.chain_of(args))
    if args.get("tracer_weight"):                                                               # the lane tracer in the one run: its head at its own seeded start, the other modules' start untouched
        joint.road = JTR.head(args["seed"], joint.b.pyr.w, args.get("tracer_read"), b_args.get("node_d") or 64)
    joint.e271_tensors = n_e271 if args.get("b_init") == "e271" else None                        # E457: the tensors that the E271 head gave the pyramid (logged)
    if args.get("assign_map") and any(k.startswith("amap_enc.") for k in new):                 # D172: the map encoder starts as B''s (trained in its stage 0), the assigner geometric
        joint.head.amap_enc.load_state_dict(joint.b.menc.state_dict())
    if args.get("b_state_from") and not args.get("b_init"):                                    # (E457: b_state_from names the run's own start file, made from this build, `start_file`)
        p = os.path.join(runs, args["b_state_from"], "model.pt")
        assert BP.file_sha256(p) == args["b_state_sha256"], f"{p} changed since the run was resolved"
        joint.b.load_state_dict(LN.load_checkpoint(p)["b_state"])
    return joint, b_args


def state_sha256(state):
    """the sha256 of a state dict's tensors in key order (the start head of a random head, named in the log)"""
    h = hashlib.sha256()
    for k, v in state.items():
        h.update(k.encode() + v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def start_path(runs, name):
    """E457: the run's own start file (`start_file`)"""
    return os.path.join(runs, name, "start", "model.pt")


def start_file(runs, args, start, b_args):
    """E457: the start B' of a one-run training (`start` = its state dict when built) as a model.pt of the run's own, <name>/start/model.pt (b_state + b_args + args: E393's start-run format): the evaluation's `check_b` (evaluation/lane_dump.py) compares the tensors of
    the exported B' that stay as built, and the pyramid and node head that moved, with the start state that args b_state_from names, and this mode has no base B' file. Written once, atomically; one that exists (a resume) must hold exactly this process's start state -> its sha256"""
    p = start_path(runs, args["name"])
    if os.path.exists(p):
        held = LN.load_checkpoint(p)["b_state"]
        assert list(held) == list(start) and all(torch.equal(held[k], start[k].cpu()) for k in start), f"{p} is not the start state of this run (another E271 head, seed or code)"
    else:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save(dict(b_state=start, b_args=b_args, args=dict(seed=args["seed"], e271_sha256=args["e271_sha256"])), p + ".tmp")
        os.replace(p + ".tmp", p)
    return BP.file_sha256(p)


@contextlib.contextmanager
def rng_kept():
    """the torch RNGs as they were at the entry (a gate's data loader draws its seed from them: the training batches must not depend on whether a gate ran)"""
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def gate_row(joint, args, run):
    """E457: the node gate of stage 0 (`qgates.gate`, phase 3, the E271 head `e271_from` as its reference; a run without one, E467: `qgates.NO_REF`) on GATE_N VAL frames for B' as it stands, in float32 as B' runs here -> dict(gate_node_f1, gate_node_prec_2m, gate_node_rec_2m), NaN where the gate could not be read (it
    fails closed: its reason is in the log). The gate leaves B' in eval mode (the node head trains) and its loader draws a seed: both are put back"""
    from lane_center.training.train import qgates as QGt                                        # lazily: stage 0's reader of VAL, needed in this mode only
    with rng_kept(), torch.autocast(device_type=next(joint.b.parameters()).device.type, enabled=False):
        res = QGt.gate(joint.b, 3, _abs(args["e271_from"]) if args.get("e271_from") else QGt.NO_REF, GATE_N, log=run.log)
    joint.train()
    return {"gate_" + k: float(res.get(k, float("nan"))) for k in ("node_f1", "node_prec_2m", "node_rec_2m")}


def param_groups(joint, a):
    """what `trainer.fit` optimises: one flat list (the head and B''s trained tensors, one lr: the champion's recipe), or the head's group and groups at a multiple of the schedule's lr (fit's per-group `lr_mult`): B''s node head with --node-lr-mult (E456),
    the new modules of the sketch with --ctx (D200: `ctx_params`, their own group, lr x --ctx-lr-mult; the head's group then leaves them out), the pyramid with --train-pyr (E393; with a node multiple of 1 the head and the node head stay one group)"""
    head = joint.head_params() if a.ctx else list(joint.head.parameters())
    nodes = joint.node_params()
    tracer = [dict(params=list(joint.road.parameters()))] if getattr(joint, "road", None) is not None else []    # the lane tracer's head: a group of its own (its own clip)
    if a.node_lr_mult != 1.0:
        groups = [dict(params=head), dict(params=nodes, lr_mult=a.node_lr_mult)]
    elif a.train_pyr or a.ctx:
        groups = [dict(params=head + (nodes if a.train_pyr else joint.trainable()))]
    else:
        return [dict(params=head + joint.trainable())] + tracer if tracer else head + joint.trainable()
    if a.ctx:
        groups.append(dict(params=joint.ctx_params(), lr_mult=a.ctx_lr_mult))
    return groups + ([dict(params=joint.pyr_params(), lr_mult=a.pyr_lr_mult)] if a.train_pyr else []) + tracer


def batches(seed, bs, workers, b_run, ident, maps=None, lines=False, rcells=False, splits="joint", table=None, pixels=False, intersections="map", tracer=None, back=0.0, quarter=0.0, carried=False, more=None):
    """the TRAIN batches of the live path (`lane_live_data.loader`: the frames of the E365 cache of B' seed `seed`, in its order) after the check that `b_run`/model.pt is the checkpoint that cache was made from (the head learned on its tokens; b_run None, E457: B' is
    not that one, the loader's check of the cache's frames.json stays); maps 'train' (D172): each item with a random map of its lane GT; lines (D177): each item with its GT centre lines (the curve loss); rcells (D200): each item with
    the cell graph of its road-level GT (the road-token loss); splits (D188): where the GT's splits and merges lie (tables, lines and pixel targets); pixels (E457): each item with its pixel-stage targets;
    back, quarter (E487): the shares of the items that come turned back to front and by quarter turns; carried (E499): x with the carried state; more (D244): with the frames of this set"""
    if b_run:
        LLD.check_run_sha(LP.cache_dir("train", seed, ident, K), b_run)
    return LLD.loader("train", seed, bs, workers, ident=ident, maps=maps, lines=lines, rcells=rcells, splits=splits, table=table, pixels=pixels, intersections=intersections, tracer=tracer, back=back, quarter=quarter, carried=carried, **({"more": more} if more else {}))[1]


def link_assign(P, out, pos, items):
    """D177, --assign-level link: the assignment of every link (the section between two tokens) to the map's pieces. The links: per source and class the
    `curves.TOP` most probable successors above `curves.P_MIN` (held fixed); a link's distribution is (P_i + P_j) / 2 of its two tokens' (`assign`),
    labelled at the midpoint of its chord on the host (`map_store.assign_targets`, the rule of the token labels) and weighted by the link's probability
    -> (`loss_jtoken.assign_nll` of the links, its accuracy, the labelled links per frame)"""
    logp, cand, valid = out["logp"], out["cand"], out["valid"]
    B, _, Kt, _ = logp.shape
    p = (logp[..., :Kt].float().exp() * cand).detach()
    val, idx = p.topk(min(LCV.TOP, Kt), dim=-1)                                                  # (B, 2, K, top)
    keep = (val > LCV.P_MIN) & valid[:, None, :, None]
    src = torch.arange(Kt, device=P.device)[None, None, :, None].expand_as(idx)
    src, dst, keep, val = src.flatten(1), idx.flatten(1), keep.flatten(1), val.flatten(1)          # (B, N)
    Pf = P.float()
    take = lambda ix: Pf.gather(1, ix[..., None].expand(-1, -1, Pf.shape[-1]))                     # noqa: E731
    Pl = 0.5 * (take(src) + take(dst))
    pd = pos.detach().float()
    mid = 0.5 * (pd.gather(1, src[..., None].expand(-1, -1, 2)) + pd.gather(1, dst[..., None].expand(-1, -1, 2)))
    tgt, dust, w = MST.assign_targets(mid.cpu().numpy(), keep.cpu().numpy(), items, P.shape[-1] - 1)
    tgt, dust, w = (torch.from_numpy(x).to(P.device) for x in (tgt, dust, w))
    loss, acc = LJ.assign_nll(Pl, tgt, dust, w * val)
    return loss, acc, float((w > 0).sum()) / B


# ------------------------------------------------------------------------------------------------------------------------------ the rules
def _mean(xs):
    xs = np.asarray(xs, float)
    return float(np.nanmean(xs)) if xs.size and not np.isnan(xs).all() else float("nan")


def _norm(ts):
    return math.sqrt(sum(float(t.double().square().sum()) for t in ts if t is not None))


def b_blow(b):
    """E457: B''s node loss `b` (a NaN step left out of its window) -> (the mean over the last WIN steps, the lowest WIN-step mean of the windows that end at step B_BLOW_FROM or later), None before the first such window"""
    x = np.asarray(b, float)
    first = max(B_BLOW_FROM, WIN)
    if len(x) < first:
        return None
    ok = ~np.isnan(x)
    sums, counts = np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))]), np.concatenate([[0], np.cumsum(ok)])
    end = np.arange(first, len(x) + 1)
    n = counts[end] - counts[end - WIN]
    mean = np.where(n > 0, (sums[end] - sums[end - WIN]) / np.maximum(n, 1), np.nan)
    return None if np.isnan(mean).all() or np.isnan(mean[-1]) else (float(mean[-1]), float(np.nanmin(mean)))


def verdict(rec, b_rise, relative=True, start=0):
    """the card's kill rules on the record of the steps done (`Joint.rec`) -> None or the reason (module docstring); `b_rise`: B''s node loss is in the loss (train_nodes and b_weight > 0), so its rise is a kill (otherwise only logged). E457 (the one-run mode): relative=False
    leaves out the four rules that compare with the mean over steps 1 - 200 (a random node head and a ramp move those numbers on purpose) and adds the two rules that do not (no valid token in TOKENS_BY steps; B''s node loss above B_BLOW x its lowest WIN-step mean since step B_BLOW_FROM);
    start = the ramp's end: the overflow steps inside it are judged loosely (OVERFLOW_RAMP_MAX of the steps since OVERFLOW_FROM), the steps after it by the rule as before, counted from there"""
    b, h, n = rec["b"], rec["h"], len([s for s in rec["overflow"] if s > start])
    cov, na = rec["cov"], rec["nact"]
    done = len(b)
    if done <= start:                                                                           # E457, inside the ramp: a loose bound from step OVERFLOW_FROM on (an overflow step still trains B')
        m, since = len([s for s in rec["overflow"] if s > OVERFLOW_FROM]), done - OVERFLOW_FROM
        if since >= OVERFLOW_FROM and m > OVERFLOW_RAMP_MAX * since:
            return f"{m} of the {since} steps since step {OVERFLOW_FROM} hit LabelOverflow (more than {OVERFLOW_RAMP_MAX:.0%} of them, inside the ramp)"
    elif done - start >= OVERFLOW_FROM and n > OVERFLOW_MAX * (done - start):
        return f"{n} of the {done - start} steps hit LabelOverflow (more than {OVERFLOW_MAX:.0%} of the steps)"
    if not relative:                                                                            # E457: the rules of the one-run mode, none of them relative to steps 1 - WIN
        if len(na) >= TOKENS_BY and not any(x > 0 for x in na[:TOKENS_BY]):
            return f"the node head made no valid token in {TOKENS_BY} steps: no active cell (existence above {LC.P_ACTIVE}) in any of them"
        blow = b_blow(b) if b_rise else None
        if blow is not None and blow[0] > B_BLOW * blow[1]:
            return f"B''s node loss blew up: its mean over the last {WIN} steps {blow[0]:.4f} > {B_BLOW} x the lowest {WIN}-step mean since step {B_BLOW_FROM} {blow[1]:.4f}"
        return None
    if b_rise and done > WIN and _mean(b[-WIN:]) > B_RISE * _mean(b[:WIN]):
        return f"B''s node loss rose: its mean over the last {WIN} steps {_mean(b[-WIN:]):.4f} > {B_RISE} x its mean over steps 1 - {WIN} {_mean(b[:WIN]):.4f} (B is being destroyed)"
    if len(cov) > WIN and _mean(cov[-WIN:]) < COV_DROP * _mean(cov[:WIN]):
        return f"the GT-node coverage fell: its mean over the last {WIN} steps {_mean(cov[-WIN:]):.4f} < {COV_DROP} x its mean over steps 1 - {WIN} {_mean(cov[:WIN]):.4f}"
    if len(na) > WIN and _mean(na[-WIN:]) > NACT_RISE * _mean(na[:WIN]):
        return f"the token set blew up: the active cells per frame (uncapped) over the last {WIN} steps {_mean(na[-WIN:]):.1f} > {NACT_RISE} x its mean over steps 1 - {WIN} {_mean(na[:WIN]):.1f}"
    lo, hi = H_LATE
    if done >= hi and _mean(h[lo - 1:hi]) > H_RISE * _mean(h[:WIN]):
        return f"the head's loss over steps {lo} - {hi} {_mean(h[lo - 1:hi]):.4f} > {H_RISE} x its mean over steps 1 - {WIN} {_mean(h[:WIN]):.4f}"
    bh = rec.get("bhit") or []                                                                  # the sigma chain's record (a run without a token scale holds none)
    if len(bh) >= BHIT_FROM and _mean(bh[-WIN:]) > BHIT_MAX:
        return f"sigma pinned: the share of the kept tokens whose scale sits at a bound, its mean over the last {WIN} steps {_mean(bh[-WIN:]):.3f} > {BHIT_MAX} (from step {BHIT_FROM}): the scale collapsed or inflated"
    return None


def road_verdict(rec, start_pretrained):
    """D200: the road loss's kill rule on the record `rec["r"]` (only steps where it is in the loss; NaN on a skipped step): None or the reason. From scratch the mean over the WIN steps before
    step R_BY must lie below R_DROP x its mean over steps 1 - WIN; a start from phase R must only not rise above R_UP x it"""
    r = rec["r"]
    if len(r) < R_BY:
        return None
    head, tail = _mean(r[:WIN]), _mean(r[R_BY - WIN:R_BY])
    if start_pretrained and tail > R_UP * head:
        return f"the road loss rose after its pre-training: its mean over steps {R_BY - WIN + 1} - {R_BY} {tail:.4f} > {R_UP} x its mean over steps 1 - {WIN} {head:.4f}"
    if not start_pretrained and not tail < R_DROP * head:
        return f"the road loss does not learn: its mean over steps {R_BY - WIN + 1} - {R_BY} {tail:.4f} is not below {R_DROP} x its mean over steps 1 - {WIN} {head:.4f}"
    return None


def ctx_reach(joint, road_weight, step):
    """D200 (the card's gate G2 b, as a kill rule of the run): the zero-initialised output projections hold a non-zero finite gradient at step GRAD_OUT, every other new tensor at step GRAD_INNER, except the
    named gap (the road loss's own heads when the road loss is not trained) -> None or the reason; read in the optimiser's pre-step hook, where the step's gradients stand"""
    named = {f"ctx.{n}": p for n, p in joint.ctx.named_parameters()} if joint.ctx is not None else {}
    rf = getattr(joint.head, "rfuse", None)
    named.update({f"head.rfuse.{n}": p for n, p in rf.named_parameters()} if rf is not None else {})
    out = {"ctx.fuse.out.weight", "ctx.fuse.out.bias", "head.rfuse.o.weight", "head.rfuse.o.bias"} & set(named)
    gap = set() if road_weight > 0 or joint.ctx is None else {"ctx." + n for n in joint.ctx.reads_road_loss_only()}
    if step == GRAD_OUT:
        want = out
    elif step == GRAD_INNER:
        want = set(named) - out - gap
    else:
        return None
    dead = sorted(n for n in want if named[n].grad is None or not bool(torch.isfinite(named[n].grad).all()) or not bool(named[n].grad.ne(0).any()))
    return f"step {step}: new tensors without a finite non-zero gradient: {dead[:6]} ({len(dead)} of {len(want)})" if dead else None


def sigma_stats(out, fz):
    """the sigma chain's numbers of one step on the KEPT tokens (valid, p_none < 0.5) -> btok_mean (the head's scale in m), btok_lo / btok_hi (the share whose scale
    lies below BHIT_BANDS[0] x the lower bound / above BHIT_BANDS[1] x the upper one), bhit = lo + hi (the share at a bound: the kill `sigma pinned`), fuse_share (the share
    that has a parent in the fusion); 0 without a kept token"""
    with torch.no_grad():
        keep = out["valid"] & (out["types"].float().softmax(-1)[..., 0] < 0.5)
        raw = out["btok"].float()
        lo, hi = BHIT_BANDS[0] * QF.SIG_LO, BHIT_BANDS[1] * QF.SIG_HI
        parts = torch.stack([(raw * keep).sum(), ((raw < lo) & keep).sum().float(), ((raw > hi) & keep).sum().float(), ((fz["parent"] >= 0) & keep).sum().float()]) / keep.sum().clamp_min(1)
    mean, lo_share, hi_share, fused = parts.tolist()
    return dict(btok_mean=mean, btok_lo=lo_share, btok_hi=hi_share, bhit=lo_share + hi_share, fuse_share=fused)


def nn_min(pos, valid):
    """the smallest distance in m between two different valid tokens of one frame (pos (B, K, 2), valid (B, K)): exact differences in float64, no matmul (near-duplicates); NaN without such a pair"""
    with torch.no_grad():
        v = valid.bool()
        ok = v[:, :, None] & v[:, None] & ~torch.eye(v.shape[1], dtype=torch.bool, device=v.device)
        p = pos.detach().double()
        d2 = (p[:, :, None] - p[:, None]).square().sum(-1)
        return float(d2[ok].min().sqrt()) if bool(ok.any()) else float("nan")


def adam_update(g, state, group):
    """the step that AdamW makes for one tensor with the gradient g, from its state and group BEFORE the step (bias-corrected moments as torch's AdamW; the decoupled weight decay is left out: it does not depend on the gradient)"""
    assert not group.get("amsgrad") and not group.get("maximize"), "plain AdamW only"
    b1, b2 = group["betas"]
    t = float(state["step"]) + 1 if state else 1.0
    m = (1 - b1) * g + (b1 * state["exp_avg"] if state else 0.0)
    v = (1 - b2) * g * g + (b2 * state["exp_avg_sq"] if state else 0.0)
    return group["lr"] / (1 - b1 ** t) * m / (v.sqrt() / math.sqrt(1 - b2 ** t) + group["eps"])


def shares(params, gb, opt):
    """the card's secondary numbers on one step: params = the node head (.grad = the step's full gradient, before the clip), gb = the gradient of b_weight x B''s loss on them (autograd.grad on the same step), g_head = .grad - gb, v_hat = AdamW's
    bias-corrected second moment of the state before the step -> dict(ushare = |g_head / (sqrt(v_hat) + eps)| / (that + |gb / (sqrt(v_hat) + eps)|), NaN without a state (the first step, after a roll-back); gshare = |g_head| / (|g_head| + |gb|))"""
    groups = {id(p): g for g in opt.param_groups for p in g["params"]}
    hp, bp, hr, br, have = [], [], [], [], True
    for p, b in zip(params, gb):
        if p.grad is None:
            continue
        b = torch.zeros_like(p) if b is None else b
        hd = p.grad - b
        st, grp = opt.state.get(p, {}), groups[id(p)]
        hr.append(hd)
        br.append(b)
        if st:
            d = (st["exp_avg_sq"] / (1 - grp["betas"][1] ** float(st["step"]))).sqrt() + grp["eps"]
            hp.append(hd / d)
            bp.append(b / d)
        else:
            have = False
    u_h, u_b, g_h, g_b = _norm(hp), _norm(bp), _norm(hr), _norm(br)
    return dict(ushare=u_h / (u_h + u_b) if have and u_h + u_b > 0 else float("nan"), gshare=g_h / (g_h + g_b) if g_h + g_b > 0 else float("nan"))


class StepHook:
    """what `trainer.fit` does not offer, run by torch's global optimiser pre-step hook (after fit's backward and its clip, which is off here, right before AdamW's step), on fit's optimiser only (the one that holds the head): at the first update of a process no
    tensor of B' outside the trained node head holds a gradient (z: none of B'); on a share step (s4) the shares (`shares`, on the gradient before the clip); THE CLIP PER GROUP (the head, the node head: CLIP each); on a logged step the clip factors and the head's
    update norm into the step's info (kill when it is not finite and > 0). `cur` = what `loss_fn` hands over for this step (i, info, gb, logged)"""

    def __init__(self, run, joint, road_w=0.0):
        self.run, self.cur, self.first = run, None, True
        self.nodes, self.pyrs = joint.node_params(), joint.pyr_params()
        # D184: with a detached assignment the map modules are a group of their own, so that the map's gradient never scales the head's step
        self.maps = [p for n, p in joint.head.named_parameters() if n.startswith(("amap_enc.", "amap_asg."))] if getattr(joint.head, "amap_detach", False) else []
        self.ctxs = joint.ctx_params()                                                          # D200: the sketch's new modules are a clip group of their own (none: no-op)
        self.joint, self.road_w = joint, road_w
        self.tracer = list(joint.road.parameters()) if getattr(joint, "road", None) is not None else []
        apart = {id(p) for p in self.maps + self.ctxs}
        self.heads = [p for p in joint.head.parameters() if id(p) not in apart]
        self.own = {id(p) for p in self.heads}
        trained = {id(p) for p in self.nodes + self.pyrs}
        self.frozen = [(n, p) for n, p in joint.b.named_parameters() if id(p) not in trained]

    def __call__(self, opt, args, kwargs):
        if not any(id(p) in self.own for g in opt.param_groups for p in g["params"]):
            return                                                                              # another optimiser
        cur, self.cur = self.cur or {}, None
        info = cur.get("info", {})
        if self.first:
            held = [n for n, p in self.frozen if p.grad is not None and bool(p.grad.ne(0).any())]
            if held:
                raise Kill(f"B''s tensors outside the trained node head hold a gradient: {held[:5]} ({len(held)})")
            self.first = False
        if cur.get("gb") is not None:
            sh = shares(self.nodes, cur["gb"], opt)
            info.update(sh)
            self.run.log(f"step {cur['i']}: update share of the head's loss on B''s node head {sh['ushare']:.3f} (one step, preconditioned by AdamW's v_hat), gradient-norm share {sh['gshare']:.3f}")
        nh, nn_, np_ = (torch.nn.utils.clip_grad_norm_([p for p in ps if p.grad is not None], CLIP) for ps in (self.heads, self.nodes, self.pyrs))
        if self.tracer:                                                                         # the lane tracer's head: its own clip (its size would else shrink the lane head's step)
            nt = torch.nn.utils.clip_grad_norm_([p for p in self.tracer if p.grad is not None], CLIP)
            if cur.get("logged"):
                info.update(gn_tracer=float(nt))
        torch.nn.utils.clip_grad_norm_([p for p in self.maps if p.grad is not None], CLIP)       # D184: the map modules' own clip (none of them: no-op)
        if self.ctxs:                                                                           # D200: the new modules' gradient check, their own clip and their numbers on a logged step
            why = ctx_reach(self.joint, self.road_w, cur.get("i"))
            if why:
                raise Kill(why)
            nc = torch.nn.utils.clip_grad_norm_([p for p in self.ctxs if p.grad is not None], CLIP)
            if cur.get("logged"):
                proj = lambda *pre: _norm([p.detach() for n, p in self.joint.named_parameters() if n.startswith(pre)])      # noqa: E731
                info.update(gn_ctx=float(nc), clip_ctx=min(1.0, CLIP / (float(nc) + 1e-6)), proj_norm=proj("ctx.fuse.out.", "head.rfuse.o."),
                            proj_norm_fuse=proj("ctx.fuse.out."), proj_norm_rfuse=proj("head.rfuse.o."))                  # the two zero-initialised projections apart: their norm = their movement from 0
        if cur.get("logged"):
            groups = {id(p): g for g in opt.param_groups for p in g["params"]}
            upd = lambda ps: _norm([adam_update(p.grad, opt.state.get(p, {}), groups[id(p)]) for p in ps if p.grad is not None])  # noqa: E731
            u = upd(self.heads)
            info.update(clip_head=min(1.0, CLIP / (float(nh) + 1e-6)), clip_nodes=min(1.0, CLIP / (float(nn_) + 1e-6)), upd_head=u)
            if self.pyrs:                                                                       # E393: the pyramid's group (its gradient norm before the clip, its share, its clip factor, the update norms of both B' groups)
                info.update(gn_head=float(nh), gn_nodes=float(nn_), gn_pyr=float(np_), pshare=float(np_) / max(float(nh) + float(nn_) + float(np_), 1e-12), clip_pyr=min(1.0, CLIP / (float(np_) + 1e-6)),
                            upd_nodes=upd(self.nodes), upd_pyr=upd(self.pyrs))
            if not (math.isfinite(u) and u > 0) and cur.get("tokens", True):                           # (E457: a head that has had no valid token has no gradient yet)
                raise Kill(f"step {cur.get('i')}: the head's update norm is {u} (not learning)")


class Ran:
    """the head's output of this step as `jtoken_train.make_loss` calls the head, m(b): the head ran on the live tokens before the labels existed (the overlap)"""

    def __init__(self, head, out):
        self.head, self.out = head, out

    def __call__(self, b):
        return self.out

    def parameters(self):
        return self.head.parameters()

    @property
    def _step_py(self):
        return self.head._step_py


def flag(run, key, step, text):
    """a broken pair with the twin arm made visible: the log line and the step appended to status.json[key]"""
    run.log(text)
    run.status(**{key: list(run._status.get(key, [])) + [step]})


def curve_weight_at(step, weight, ramp):
    """the weight of the curve loss in step `step` (1 = the first step: fit's step number, the one of the log row): `weight` x min(1, step / ramp) (E456: 0 at step 0, half at ramp / 2, `weight` from step `ramp` on); ramp 0 = `weight` throughout"""
    return weight * min(1.0, step / ramp) if ramp else weight


def make_loss(run, joint, args, hook):
    """the loss of one step (module docstring) with the kill rules and the log; the head's loss and its log lines (first loss, clock, peak memory) are `jtoken_train.make_loss`'s"""
    fork, node_pos, amap = args.get("fork_loss") or "any", args.get("node_pos"), bool(args.get("assign_map"))
    curve_w, alevel, ramp = args.get("curve_weight") or 0.0, args.get("assign_level") or "node", args.get("curve_ramp") or 0
    ctx_road, road_w, pre = args.get("ctx") == "road", args.get("road_weight") or 0.0, bool(args.get("ctx_init"))      # D200: the road tokens' loss (road_w 0: logged, no gradient)
    if ctx_road:
        joint.head.rfuse.track = True                                                           # the head keeps the numbers of its last forward (`context.RoadFuse.last`), read on logged steps
    nll, nll_beta, anchor_w = bool(args.get("nll")), args.get("nll_beta", 0.5), args.get("anchor_weight") or 0.0         # the sigma chain's losses (off)
    if args.get("ctx"):
        joint.ctx.fuse.track = True                                                             # E463: the map fusion keeps the sizes of its last delta (`context.MapFuse.last`), read on logged steps
    base = JKT.make_loss(run, none_weight=args["none_weight"], fork=fork)
    tn, live, w, steps = bool(args["train_nodes"]), bool(args["live_inputs"]), args["b_weight"], args["steps"]
    b_rise = tn and w > 0                                                                       # B''s node loss is in the loss: its rise is a kill (E393 n / e: logged only)
    nodes, pyrs = joint.node_params(), joint.pyr_params()
    one, pixel_w, token_ramp, shield_n = bool(args.get("b_init")), args.get("pixel_weight") or 0.0, args.get("token_ramp") or 0, args.get("pyr_shield") or 0       # E457 (module docstring): all off = the stage-2 step as before
    centre_w = args.get("centre_width")                                                          # E478: None = the pixel loss of before
    curve_dir, node_dir = ({"direction": "chord"} if args.get("dir_loss") in on else {} for on in (("curve", "both"), ("both",)))      # the form of the direction terms
    tracer_w = args.get("tracer_weight") or 0.0                                                  # the lane tracer in the one run (`jlive_tracer`)
    win, st = collections.deque(maxlen=LOG_EVERY), dict(last=None, checked=False, tokens=not one)    # win: the label numbers of the last 100 steps of the process; tokens: the head's loss has had a valid token (E457: not before)

    def b_terms(no_b, Pyr, b):
        """B''s own terms of the step, none of them reads the labels: the node loss (float32 outside the autocast, a graph only where B' trains) and, E457, stage 0's pixel loss on the pyramid output -> (loss_b, info_b, (loss_px, info_px) or None)"""
        with torch.autocast(device_type=no_b["e"].device.type, enabled=False), torch.set_grad_enabled(tn):
            loss_b, info_b = LQG.node_loss(no_b, b["targets"], pos=node_pos, **node_dir) if node_pos else LQG.node_loss(no_b, b["targets"], **node_dir)
        assert loss_b.dtype == torch.float32, f"B''s node loss in {loss_b.dtype}, not float32"
        if pixel_w > 0:
            with torch.autocast(device_type=Pyr["centre1"].device.type, enabled=False):
                return loss_b, info_b, LQG.pixel_loss(Pyr, b["pixels"], centre_width=centre_w)
        return loss_b, info_b, None

    def loss_fn(m, b):
        i = len(m.rec["b"]) + 1                                                                 # this step, the skipped ones counted (= fit's step after it)
        if st["last"] is None and i > 1:
            flag(run, "resumed_at", i - 1, f"RESUMED at step {i - 1}: a new process draws a new batch order, the pair with the twin arm is broken from here")
        elif st["last"] is not None and i <= st["last"]:
            flag(run, "rollbacks_at", i - 1, f"ROLL-BACK to step {i - 1} (fit's guard: weights and Adam moments of the checkpoint, lr x 0.7): the pair with the twin arm is broken from here")
        st["last"], hook.cur = i, None
        if m.head.live_inputs != live:
            raise Kill(f"the head's live_inputs is {m.head.live_inputs}, arm {arm(tn)} needs {live}")
        gate = gate_row(m, args, run) if one and (i % GATE_EVERY == 0 or i == steps) else {}  # E457: B' after i - 1 updates, read before this step's graph exists
        if gate:
            run.log(f"step {i}: node gate on {GATE_N} VAL frames (B' after {i - 1} updates): " + ", ".join(f"{k} {v:.4f}" for k, v in gate.items()))
        hw, shielded = curve_weight_at(i, 1.0, token_ramp), i <= shield_n                       # E457: the weight of the head's terms (1.0 without a ramp); the head's branch reads the detached pyramid
        Pyr = m.pyramid(b["x"]) if one else None                                                  # E457: the pyramid once per step (None: `tokens` runs it, as before)
        no, tk = m.tokens(b["x"], P={k: v.detach() for k, v in Pyr.items()} if shielded else Pyr)
        no_b = m.tokens(b["x"], P=Pyr)[0] if shielded else no                                  # the node stage that B''s node loss reads: E457, while the shield holds a second pass (`tokens`: the network runs from features to tokens in lane_net only) on the attached pyramid output
        out = m.head(LN.head_batch(tk, b["maps"] if amap else None))                            # queued before the labels
        fz = m.fused(tk, out)                                                                   # the sigma chain: the fused positions and scales (None: no scale head); the labels and the assignment read the unfused tokens
        n_act = (no["e"].detach().float().flatten(1).sigmoid() > LC.P_ACTIVE).sum(1).float().mean()     # the active cells per frame before the top-K cut (read back after the label step's sync)
        if i <= FRAMES_LOGGED:
            run.log(f"step {i} frames {list(b['token'])}")
        try:
            lb = m.labelled(tk, b["table"], b["token"], b["row"], gate=False, groups=fork == "all", owner=bool(args.get("one_owner")))
        except LLD.LabelOverflow as e:
            for k in ("b", "h", "cov", "nact"):
                m.rec[k].append(float("nan"))
            if road_w > 0:
                m.rec["r"].append(float("nan"))
            if fz is not None:
                m.rec.setdefault("bhit", []).append(float("nan"))
            m.rec["overflow"].append(i)
            own = loss_own = None
            if one:                                                                             # E457: B''s own terms do not read the labels: the step still trains B' (a skipped step would be the same state and a new batch: a fixed point of a high overflow rate)
                loss_b, info_b, px = b_terms(no_b, Pyr, b)
                if not (math.isfinite(float(loss_b)) and (px is None or math.isfinite(float(px[0])))):
                    raise Kill(f"step {i}: a loss is not finite (B''s node loss {float(loss_b)}" + ("" if px is None else f", the pixel loss {float(px[0])}") + ")")
                m.rec["b"][-1], m.rec["nact"][-1] = float(loss_b), float(n_act)
                own = ([w * loss_b] if b_rise else []) + ([pixel_w * px[0]] if px is not None else [])
                loss_own = dict(overflow=float(len(m.rec["overflow"])), b_loss=float(loss_b), **({} if px is None else dict(px=float(px[0]))), **gate)
            run.log(f"step {i}: LabelOverflow ({e}): " + ("the head's terms skipped, B''s own terms trained" if own else "skipped") + f", {len(m.rec['overflow'])} so far")
            why = verdict(m.rec, b_rise, not one, token_ramp)
            if why:
                raise Kill(why)
            if own:
                return sum(own), loss_own
            return torch.full((), float("nan")), dict(overflow=float(len(m.rec["overflow"])))
        loss_h, info = base(Ran(m.head, out), lb)
        loss_b, info_b, px = b_terms(no_b, Pyr, b)
        if not (math.isfinite(float(loss_h)) and math.isfinite(float(loss_b))):
            raise Kill(f"step {i}: a loss is not finite (the head's {float(loss_h)}, B''s node loss {float(loss_b)})")
        loss = hw * loss_h + w * loss_b if b_rise else hw * loss_h                              # (b_weight 0: B''s loss stays out of the backward, a non-finite gradient there cannot reach the step)
        if pixel_w > 0:                                                                         # E457: stage 0's pixel loss on the pyramid output of the step, at full weight from step 1
            loss_px, info_px = px
            if not math.isfinite(float(loss_px)):
                raise Kill(f"step {i}: the pixel loss is not finite ({float(loss_px)})")
            loss = loss + pixel_w * loss_px
            info.update(px=float(loss_px), **{"px_" + k: v for k, v in info_px.items()})
        if curve_w > 0:                                                                         # D177: the links' curves on the GT lane centre, in float32; the sigma chain: on the fused positions, with the NLL
            sigma = dict(b=fz["b"], common=out["bcommon"], beta=nll_beta) if nll else None
            with torch.autocast(device_type=out["logp"].device.type, enabled=False):
                loss_c, info_c = LCV.curve_loss(out, tk["pos"] if fz is None else fz["pos"], tk["dirv"], b["lines"], sigma=sigma, **curve_dir)
            if not math.isfinite(float(loss_c)):
                raise Kill(f"step {i}: the curve loss is not finite ({float(loss_c)})")
            cw = curve_weight_at(i, curve_w, ramp)
            loss = loss + hw * cw * loss_c
            info.update(info_c)
            if ramp:                                                                            # E456: the weight of this step in the log
                info.update(curve_w=cw)
        if args.get("ctx") and (i % LOG_EVERY == 0 or i == steps):                              # E463 'engaged or not': the delta that block 7 adds to feat2 over feat2 (the card's rule reads its mean over the last 1000 steps)
            lf = m.ctx.fuse.last
            info.update(fuse_delta=float(lf["delta_norm"] / lf["x_norm"].clamp_min(1e-9)))
        if ctx_road:                                                                            # D200: the road tokens' cell graph against the frame's road-level GT (float32)
            if i % LOG_EVERY == 0 or i == steps:                                                # 'engaged or not' (the card): the cross-attention's output against the lane token's, the sharpest attention weight
                lf = m.head.rfuse.last
                info.update(fuse_out=float(lf["out_norm"]), fuse_x=float(lf["x_norm"]), fuse_ratio=float(lf["out_norm"] / lf["x_norm"].clamp_min(1e-9)), fuse_att_max=float(lf["att_max"]))
            rt = {k: v.to(tk["pos"].device, non_blocking=True) for k, v in b["rcells"].items()}
            with torch.autocast(device_type=tk["pos"].device.type, enabled=False), torch.set_grad_enabled(road_w > 0):
                loss_r, info_r = LRT.road_cell_loss(no["road_cells"], rt)
            if not math.isfinite(float(loss_r)):
                raise Kill(f"step {i}: the road-token loss is not finite ({float(loss_r)})")
            info.update({"road_" + k: float(v) for k, v in info_r.items()})
            if i % LOG_EVERY == 0 or i == steps:
                with torch.no_grad():
                    info.update({"road_" + k: float(v) for k, v in LRT.cell_scores({k: v.detach() for k, v in no["road_cells"].items()}, rt).items()})
            if road_w > 0:
                loss = loss + road_w * loss_r
                m.rec["r"].append(float(loss_r))
        if anchor_w > 0:                                                                        # the sigma chain: each kept token's lateral miss against its scale, the scale trained alone (the position is detached inside)
            wt = out["valid"].float() * (1.0 - out["types"].float().softmax(-1)[..., 0]).detach()
            with torch.autocast(device_type=out["logp"].device.type, enabled=False):
                loss_n, info_n = LCV.anchor_loss(out["btok"], tk["pos"], tk["dirv"], wt, b["lines"], nll_beta)
            if not math.isfinite(float(loss_n)):
                raise Kill(f"step {i}: the token anchor is not finite ({float(loss_n)})")
            loss = loss + anchor_w * loss_n
            info.update(info_n)
        if amap:                                                                                # D172: the tokens' assignment to the map's pieces, labelled on the host
            P = out["assign"]
            tn_ = lb["tokens_np"]
            if alevel == "link":                                                                # D177: the links' assignment (the section between two tokens)
                loss_a, acc_a, n_lab = link_assign(P, out, tk["pos"], b["amap"])
            else:
                lab = MST.assign_targets(np.stack([t["pos"] for t in tn_]), np.stack([t["valid"] for t in tn_]), b["amap"], P.shape[-1] - 1)
                tgt, dust, wl = (torch.from_numpy(x).to(P.device) for x in lab)
                loss_a, acc_a = LJ.assign_nll(P.float(), tgt, dust, wl)
                n_lab = float((wl > 0).float().sum() / max(len(tn_), 1))
            if not math.isfinite(float(loss_a)):
                raise Kill(f"step {i}: the assignment loss is not finite ({float(loss_a)})")
            loss = loss + hw * loss_a
            info.update(asg=float(loss_a), asg_acc=acc_a, asg_labelled=n_lab)
        if tracer_w > 0:                                                                        # the lane tracer on the step's own pyramid: its loss trains the pyramid too
            loss_t, info_t = JTR.loss(m.road, Pyr, b["tracer"], i, steps, args["tracer_start"], args["tracer_ramp"], tk)
            if not math.isfinite(float(loss_t)):
                raise Kill(f"step {i}: the tracer's loss is not finite ({float(loss_t)})")
            loss = loss + tracer_w * loss_t
            info.update(info_t)
            if args.get("tracer_read") and tn and info_t.get("tr_part") and not st.get("read"):       # the first step with the tracker's loss: does it reach the node head through the tokens its step reads (the point of the read)?
                n_r = _norm(torch.autograd.grad(tracer_w * loss_t, nodes, retain_graph=True, allow_unused=True))
                if not (math.isfinite(n_r) and n_r > 0):
                    raise Kill(f"step {i}: the tracer's loss gives B''s node head no gradient (norm {n_r}) although its step reads the node tokens (--tracer-read {args['tracer_read']})")
                run.log(f"step {i}: the tracer's loss gives B''s node head a gradient of norm {n_r:.4g} through the tokens its step reads (> 0)")
                st["read"] = True
        info.update(gate, **({"shield": float(shielded)} if shield_n else {}), **({"head_w": hw} if token_ramp else {}))                   # E457: the gate rows, the shield (1 while it holds) and the head's weight of this step
        st["tokens"] = st["tokens"] or sum(float(x["n_valid"]) for x in lb["lab"]) > 0                  # E457: a node head at its init makes no valid token (its existence is 0.018, the bar 0.05): the head's loss is an empty sum, no check of it can pass yet
        gb = None
        if tn and not st["checked"] and st["tokens"]:                                           # the first step of the process: does the head's loss reach the node head (s4)?
            n_h = _norm(torch.autograd.grad(loss_h, nodes, retain_graph=True, allow_unused=True))
            if not n_h > 0:
                raise Kill(f"refused at the start: the head's loss gives B''s node head no gradient (norm {n_h}): the head is not live")
            run.log(f"step {i}: the head's loss gives B''s node head a gradient of norm {n_h:.4g} (> 0: s4)")
            if pyrs:                                                                            # E393: the head's loss reaches the pyramid (its norm finite and > 0); the tensors it does not reach are listed (lines05, by design)
                gp = torch.autograd.grad(loss_h, pyrs, retain_graph=True, allow_unused=True)
                n_p = _norm(gp)
                if shielded:                                                                    # E457: the head's branch reads the detached pyramid: its loss gives the pyramid exactly nothing
                    if n_p != 0.0:
                        raise Kill(f"refused at the start: the head's loss gives B''s pyramid a gradient (norm {n_p}) although --pyr-shield {shield_n} cuts it for the first {shield_n} steps")
                    run.log(f"step {i}: --pyr-shield {shield_n}: the head's loss gives B''s pyramid no gradient (norm 0), B''s own losses train it")
                else:
                    if not (math.isfinite(n_p) and n_p > 0):
                        raise Kill(f"refused at the start: the head's loss gives B''s pyramid no gradient (norm {n_p})")
                    pn = [n_ for n_, p in joint.b.pyr.named_parameters() if p.requires_grad]
                    zero = [n_ for n_, g_ in zip(pn, gp) if g_ is None or not bool(g_.ne(0).any())]
                    run.log(f"step {i}: the head's loss gives B''s pyramid a gradient of norm {n_p:.4g}; pyramid tensors without it: {zero}")
                if one and b_rise:                                                              # E457: B''s own node loss trains the pyramid (the pixel loss: its own check is the first update's frozen-tensor check and the test)
                    n_b = _norm(torch.autograd.grad(w * loss_b, pyrs, retain_graph=True, allow_unused=True))
                    if not (math.isfinite(n_b) and n_b > 0):
                        raise Kill(f"refused at the start: B''s node loss gives B''s pyramid no gradient (norm {n_b})")
                    run.log(f"step {i}: B''s node loss gives B''s pyramid a gradient of norm {n_b:.4g} (> 0)")
            if tracer_w > 0:                                                                    # the lane tracer: does its loss reach the pyramid (the point of training it in the one run)?
                n_t = _norm(torch.autograd.grad(tracer_w * loss_t, pyrs, retain_graph=True, allow_unused=True))
                if not (math.isfinite(n_t) and n_t > 0):
                    raise Kill(f"refused at the start: the tracer's loss gives the pyramid no gradient (norm {n_t})")
                run.log(f"step {i}: the tracer's loss gives the pyramid a gradient of norm {n_t:.4g} (> 0)")
            st["checked"] = True
        if tn and (i % SHARE_EVERY == 0 or i == steps):
            gb = torch.autograd.grad(w * loss_b, nodes, retain_graph=True, allow_unused=True)
        logged = i % LOG_EVERY == 0 or i == steps
        hook.cur = dict(i=i, info=info, gb=gb, logged=logged, tokens=st["tokens"])
        if logged:                                                                              # the numeric hazards of moving tokens: the closest pair, the head's pull on the positions (set by fit's backward)
            info.update(nn_min=nn_min(tk["pos"], tk["valid"]), pos_grad_max=float("nan"))
            if live and tk["pos"].requires_grad:
                tk["pos"].register_hook(lambda g_: info.__setitem__("pos_grad_max", float(g_.abs().max())))
        m.rec["b"].append(float(loss_b))
        m.rec["h"].append(float(loss_h))
        lab = lb["lab"]
        win.append((info["pos_pairs"], info["gt_links"], sum(float(x["n_gt_assigned"]) for x in lab), sum(float(x["n_gt"]) for x in lab), sum(float(x["n_valid"]) for x in lab), len(lab), lb["label_s"]))
        m.rec["cov"].append(win[-1][2] / win[-1][3] if win[-1][3] > 0 else float("nan"))
        m.rec["nact"].append(float(n_act))
        if fz is not None:                                                                      # the sigma chain: the scale's numbers of the step, and the share at a bound for the kill
            stats = sigma_stats(out, fz)
            m.rec.setdefault("bhit", []).append(stats["bhit"])
            info.update(stats)
        s = [sum(c) for c in zip(*win)]
        info.update(head=float(loss_h), b_loss=float(loss_b), **{"b_" + k: float(v) for k, v in info_b.items()}, b_start=_mean(m.rec["b"][:WIN]) if i >= WIN else float("nan"), b_mean=_mean(m.rec["b"][-WIN:]),
                    h_start=_mean(m.rec["h"][:WIN]) if i >= WIN else float("nan"), overflow=float(len(m.rec["overflow"])),
                    pair_cov=s[0] / max(s[1], 1.0), gt_cov=s[2] / max(s[3], 1.0), n_valid=s[4] / s[5], label_s=s[6] / len(win),
                    cov_start=_mean(m.rec["cov"][:WIN]) if i >= WIN else float("nan"), cov_mean=_mean(m.rec["cov"][-WIN:]), nact_start=_mean(m.rec["nact"][:WIN]) if i >= WIN else float("nan"), nact_mean=_mean(m.rec["nact"][-WIN:]))
        why = verdict(m.rec, b_rise, not one, token_ramp)
        if why:
            raise Kill(why)
        why = road_verdict(m.rec, pre) if road_w > 0 else None                                  # D200
        if why:
            raise Kill(why)
        return loss, info
    return loss_fn


# ------------------------------------------------------------------------------------------------------------------------------ model.pt
def export(run, joint, args, b_args, start):
    """model.pt (module docstring) written, read back and checked: the head and B' as trained, bit for bit, the head's live_inputs the arm's; B''s tensors outside the node head (z: all of them) as at the start (`start`: B''s state when it was loaded).
    Any failure (a check, the write, the strict load) renames fit's .done to .done.FALSE and sets status.json `state` failed (fit wrote done before the export)"""
    p = run.path("model.pt")
    same = lambda x, y: list(x) == list(y) and all(torch.equal(x[k].cpu(), y[k].cpu()) for k in x)  # noqa: E731
    try:
        kept = dict(args, token_nms=args["deliver_nms"]) if args.get("deliver_nms") else args          # delivered with the step, trained without it
        layers = args.get("deliver_layers") or {}
        kept = dict(kept, **layers)                                                                     # D222: delivered with the layers, trained without them
        b_args = dict(b_args, carried=CR.delivered(b_args["carried"])) if b_args.get("carried") else b_args      # E503: delivered by the start rule, trained on the plain read
        tracer = {} if joint.road is None else dict(road_state={k: v.cpu() for k, v in joint.road.state_dict().items()}, road_args=joint.road.args,
                                                    road_train=dict(graph="lane", road_signature=args["tracer_signature"], joint=True, ego=args["tracer_ego"]))
        torch.save(dict(tracer, state=joint.head.state_dict(), args=kept, steps=args["steps"], b_state=joint.b.state_dict(), b_args=b_args, rec=joint.get_extra_state(),
                        **(dict(ctx_state=joint.ctx.state_dict(), ctx_args=joint.ctx.args) if joint.ctx is not None else {})), p + ".tmp")
        os.replace(p + ".tmp", p)
        back = LN.LaneNet.from_checkpoint(p)[0]
        b = back.b.state_dict()
        assert same(back.head.state_dict(), joint.head.state_dict()) and back.head.live_inputs == bool(args["live_inputs"]), "model.pt: the head read back is not the trained head"
        assert same(b, joint.b.state_dict()), "model.pt: B' read back is not the trained B'"
        assert not layers or (back.head.skip, back.head.gap, back.head.ends) == (layers["skip_suppress"], layers["close_gaps"], layers.get("open_ends")), "model.pt: the head read back lacks the layers it delivers with"
        assert joint.road is None or (back.road is not None and same(back.road.state_dict(), joint.road.state_dict())), "model.pt: the tracer's head read back is not the trained one"
        assert joint.ctx is None or (back.ctx is not None and same(back.ctx.state_dict(), joint.ctx.state_dict())), "model.pt: the context module read back is not the trained one"
        moved = [k for k in b if not torch.equal(b[k].cpu(), start[k].cpu()) and not (args["train_nodes"] and k.startswith("nodes.")) and not (args.get("train_pyr") and k.startswith("pyr."))]
        assert not moved, f"model.pt: B''s tensors that must stay as at the start moved: {moved[:5]}"
    except Exception as e:
        if os.path.exists(run.path(".done")):
            os.replace(run.path(".done"), run.path(".done.FALSE"))
        run.status(state="failed", error=repr(e))
        raise


# ------------------------------------------------------------------------------------------------------------------------------ the loop
def compile_step(joint):
    """--compile 1 (2026-12-05): the same step with its heavy element-by-element chains fused by torch.compile. Compiled: the pyramid, the node head and the token
    head's self-attention layers (`Module.compile`: the state dict keeps its names, so checkpoints and model.pt are as without it) and, with dynamic shapes
    (the GT points of a batch vary), the pixel loss's coverage and vertex terms (`losses.sparse_terms`), its cell targets, its dice and focal BCE, and the curve
    loss's Hermite samples. Not `curves.lane_terms`: its Python loop over chunks recompiles for every size. Not the head's forward: its Python step counter.
    Measured on a champion step: GPU kernel time 418 -> 236 ms, wall 665 -> 478 ms on a loaded machine.
    The tracker's step of a road head that reads the tokens (2026-12-19): a roll-out is some hundred small kernels a step, 12 steps a batch, and its backward
    as many again; compiled, the tracker's loss of a batch takes 127 instead of 156 ms (one read) and 168 instead of 204 ms (two). The step of a head without
    the read stays as it was (the recipe of the runs that have it)"""
    from torch._functorch import config as functorch_config
    from lane_center.net.loss import losses as GL
    from lane_center.net.prep import targets as TG
    functorch_config.donated_buffer = False      # the step reads gradients with retain_graph (the live checks, the update share): compiled graphs must keep their buffers
    joint.b.pyr.compile()
    joint.b.nodes.compile()
    for layer in joint.head.layers:
        layer.compile()
    fused = lambda f: torch.compile(f, dynamic=True)  # noqa: E731
    GL.sparse_terms, TG.cell_targets = fused(GL.sparse_terms), fused(TG.cell_targets)
    LQG.dice, LQG.focal_bce, LCV.hermite = fused(LQG.dice), fused(LQG.focal_bce), fused(LCV.hermite)
    road = getattr(joint, "road", None)
    if road is not None and road.read is not None:
        road.step = fused(road.step)             # an attribute of this object: the state dict and the checkpoint are as without it


def train(a, runs=T.RUNS, ckpt_every=500):
    """the loop of the parsed arguments `a` (no GPU check: `main` has it)"""
    args = resolve(a, runs)
    check_start(args, os.path.join(runs, a.name))
    joint, b_args = build(args, runs)
    start = {k: v.clone() for k, v in joint.b.state_dict().items()}
    if a.b_init:                                                                                # E457: the start state is a file of the run's own (`start_file`); its sha256 is part of the recipe the run keeps
        args["b_state_sha256"] = start_file(runs, args, start, b_args)
    if a.compile:
        compile_step(joint)
    loader = batches(a.seed, a.bs, a.workers, args["b_run"], args["ident"], **({"maps": "train"} if a.assign_map else {}), **({"lines": True} if a.curve_weight or a.anchor_weight else {}),
                     **({"rcells": True} if a.ctx == "road" else {}), **({"splits": a.gt_splits} if a.gt_splits != "joint" else {}), **({"table": a.gt_table} if a.gt_table else {}), **({"intersections": a.gt_intersections} if a.gt_intersections != "map" else {}),
                     **({"pixels": True} if a.pixel_weight else {}), **({"tracer": a.tracer_ego} if a.tracer_weight else {}), **({"back": a.backward} if a.backward else {}), **({"quarter": a.quarter} if a.quarter else {}), **({"carried": CR.OPTION[a.carried]} if a.carried else {}), **({"more": a.more} if a.more else {}))
    run = T.Run(a.name, root=runs)
    params = param_groups(joint, a)                                                             # E393 / E456: the pyramid and B''s node head at their multiples of the schedule's lr, each its own AdamW group (trainer.fit's lr_mult)
    tn = bool(a.train_nodes)
    n_par = lambda ps: sum(p.numel() for p in ps)  # noqa: E731
    start_head = (f"head from a random init (seed {args['head_seed']}, sha256 of its start state {state_sha256(joint.head.state_dict())[:12]}, head step {joint.head._step_py})" if a.head_init == "random"
                  else f"head {a.head_run} (sha256 {args['head_sha256'][:12]}, head step {joint.head._step_py})")
    from_head = (f"its pyramid from the E271 head {a.e271_from} ({joint.e271_tensors} tensors, sha256 {args['e271_sha256'][:12]}), its node head at the seeded init" if a.b_init == "e271"
                 else "its pyramid and its node head at the seeded init (no stored network)")
    start_b = (f"B' built as stage 0 builds it ({B_ARGS}, seed {a.seed}), {from_head}, the rest as built and not trained, "
               f"start state {args['b_state_from']} (sha256 {args['b_state_sha256'][:12]})" if a.b_init else f"B' {args['b_run']} (sha256 {args['b_sha256'][:12]})")
    run.log(f"jlive arm {arm(tn)}{' + pyramid' if a.train_pyr else ''}: {start_head}, {start_b}"
            + (f", its state from {a.b_state_from} (b_state, sha256 {args['b_state_sha256'][:12]})" if a.b_state_from else "") + f", live_inputs {joint.head.live_inputs}, train_nodes {a.train_nodes}, train_pyr {a.train_pyr}; "
            f"trained: the head ({n_par(joint.head.parameters())} parameters)" + (f" + B''s node head ({n_par(joint.node_params())} parameters, {len(joint.node_params())} tensors)" if tn else ", B' frozen")
            + (f" + B''s pyramid ({n_par(joint.pyr_params())} parameters, {len(joint.pyr_params())} tensors, lr x {a.pyr_lr_mult}, its own clip group)" if a.train_pyr else "")
            + f"; loss: the head's (none weight {args['none_weight']})" + (f" + {a.b_weight} x B''s node loss" if tn else ", B''s node loss logged only")
            + f"; {a.steps} steps, bs {a.bs}, lr {a.lr} (cosine, 5 % warm-up, " + (f"B''s node head at lr x {a.node_lr_mult} in its own group" if a.node_lr_mult != 1.0 else "every group")
            + f"), clip {CLIP} per group (fit's joint clip off), head seed {args['head_seed']} (data order), B' seed {a.seed}, K {K}, label gate off")
    if a.b_init:
        run.log(("E457 one run from the E271 grid head" if a.b_init == "e271" else "E467 one run from a random init") + f": the pyramid, B''s node head and the head train together; + {a.pixel_weight} x the pixel loss; the head's terms ramped over the first {a.token_ramp} steps, the pyramid shielded from the head's loss for the first "
                f"{a.pyr_shield} steps; the node gate on {GATE_N} VAL frames every {GATE_EVERY} steps; the relative kill rules are off (the card's own kill list)")
    if a.tracer_weight:
        run.log(f"+ the lane tracer in the one run (weight {a.tracer_weight}): a road head of {n_par(joint.road.parameters())} parameters on the step's pyramid ({'/'.join(f'{x:g}' for x in JTR.LEVELS)} m), its pixel loss from step 1, "
                f"the tracker's loss from step {a.tracer_start}, ramped over {a.tracer_ramp} steps; lane GT form {args['tracer_signature']}, {a.tracer_ego} of the paths from under the car"
                + (f"; its step reads the node tokens (--tracer-read {a.tracer_read}: {JTR.READS[a.tracer_read]}), and its loss trains the node head through them" if a.tracer_read else ""))
    if a.centre_width is not None:
        run.log(f"the pixel loss's centre-line target at sigma {a.centre_width} m (E478; without --centre-width: 1 m)")
    if a.more:
        run.log(f"D244: TRAIN and the set {args['more']} beside it, {len(loader.dataset)} frames in all")
    if a.one_owner:
        run.log("E512: a link's target is the one token that owns the next GT node (without --one-owner: every token near it)")
    if a.dir_loss:
        run.log(f"a wrong direction is paid in proportion to its angle in {'the curve loss' if a.dir_loss == 'curve' else 'the curve loss and the node loss'} (without --dir-loss: 1 - cos); b_dir stays the mean of 1 - cos")
    if a.token_nms or a.deliver_nms or a.output_snap:
        run.log(f"steps on top: token_nms {args['token_nms']}, deliver_nms {args['deliver_nms']}, output_snap {args['output_snap']}")
    if a.deliver_layers:
        run.log(f"delivered with the soft output layers '{a.deliver_layers}' (D222): written into the model's args at the export, the training runs without them: {args['deliver_layers']}")
    if a.fork_loss:
        run.log(f"wiring loss at forks: '{a.fork_loss}' (every GT successor of a source counts)")
    if a.node_pos:
        run.log(f"B''s node position loss: '{a.node_pos}' " + ("(no position term: the positions move through the curve loss, D177)" if a.node_pos == "none" else "(across the GT line; event nodes keep the full offset)"))
    if a.curve_weight:
        run.log(f"+ {a.curve_weight} x the curve loss (D177): every link's curve on the GT lane centre, in its direction (curves: {LCV.S} samples, top {LCV.TOP} successors per source and class)"
                + (f", its weight ramped linearly from 0 over the first {a.curve_ramp} steps (`curve_w` in the log)" if a.curve_ramp else ""))
    if a.tok_sigma:
        run.log(f"the sigma chain (PLAN_sigma_chain.md): every token's scale across its lane line (head {'with' if args['sigma_pix'] else 'without'} the pixel scale as input; 0.3 m at the start)"
                + (f", fused to the more certain neighbour (window {a.fuse_window} m, short-link probability >= {a.fuse_thr}, {a.fuse_rounds} round(s))" if a.fuse else "")
                + (f", the curve loss as the Laplace NLL (beta {a.nll_beta})" if a.nll else "") + (f", + {a.anchor_weight} x the token anchor (beta {a.nll_beta})" if a.anchor_weight else ""))
    if a.node_d or a.head_d or a.head_ffn:
        run.log(f"widths (E469): B''s node head and node token {a.node_d or 64}, the token head {joint.head.proj.out_features} with feed-forward {joint.head.layers[0].ffn[0].out_features} ({n_par(joint.head.parameters())} parameters)")
    if a.ctx_append:
        run.log(f"appended context (E469): the pyramid's {' and '.join(f'{x} m' for x in a.ctx_append)} maps sampled at every token ({joint.head.cnorm.normalized_shape[0]} channels), added to its embedding through a zero-initialised projection")
    if a.carried:
        run.log(f"carried state (E499), {CR.OPTION[a.carried]}: the pyramid adds a zero-initialised convolution of the earlier frames' features ({joint.b.pyr.past.in_channels} channels at 1 m) to its 1 m stem; {n_par(joint.b.pyr.past.parameters())} parameters; the export names the read with the start rule, {CR.delivered(CR.OPTION[a.carried])}")
    if a.gt_intersections != "map":
        import GtGenerator
        run.log(f"the labels' stop / exit and intersection areas: the guessed outlines (D221, form {GtGenerator.outline_lane_signature()}); the node gate reads the stored VAL GT")
    if a.backward:
        run.log(f"turned items (E487): a share of {a.backward:g} of the training items comes turned back to front with every lane driven the other way, features and targets")
    if a.quarter:
        run.log(f"quarter turns (E487): a share of {a.quarter:g} of the training items comes turned by one, two or three quarter turns, features and targets")
    if a.compile:
        run.log("compiled (--compile 1): the pyramid, the node head, the self-attention layers and the element-by-element chains of the losses; expandable GPU segments")
    if a.guard_ratio:
        run.log(f"fit's loss-spike guard rolls back at {a.guard_ratio} x the best 100-step mean of the total loss (fit's own: 1.2)")
    if a.assign_map:
        run.log(f"the head assigns every {'link' if a.assign_level == 'link' else 'token'} to the map's pieces (D172{', D177' if a.assign_level == 'link' else ''}): a random map of the lane GT per item, + the assignment loss (weight 1)")
    if a.ctx:
        run.log(f"the sketch's context (D200): ctx {a.ctx}, {a.ctx_rounds} round(s) of self-attention on the 4 m level, {n_par(joint.ctx_params())} new parameters in a group of their own (lr x {a.ctx_lr_mult}, clip {CLIP}); "
                + (f"road loss weight {a.road_weight} on the cell graph of the road-level GT (signature {args['road_signature']})" if a.road_weight > 0 else ("the road loss is logged, not trained" if a.ctx == "road" else "no road tokens"))
                + (f"; the context module starts from {a.ctx_init} (sha256 {args['ctx_init_sha256'][:12]})" if a.ctx_init else ""))
    hook = StepHook(run, joint, a.road_weight)
    handle = register_optimizer_step_pre_hook(hook)
    try:
        T.fit(joint, make_loss(run, joint, args, hook), run, steps=a.steps, loader=loader, lr=a.lr, sched="cosine", warmup=0.05, clip=0, ckpt_every=ckpt_every, seed=args["head_seed"], args=args, params=params,
              **({"guard_ratio": a.guard_ratio} if a.guard_ratio else {}), log_every=LOG_EVERY, device="cuda" if torch.cuda.is_available() else "cpu", config=dict(design="jlive", clip_per_group=CLIP))
    except Kill as e:                                                                           # never resumed: the reason in KILLED (`check_start`) and in status.json
        with open(run.path("KILLED"), "w", encoding="utf-8") as fh:
            fh.write(str(e) + "\n")
        run.status(killed=str(e))
        raise
    finally:
        handle.remove()
    export(run, joint, args, b_args, start)
    run.log(f"done {a.name}: model.pt holds the head and B' (b_state), read back and checked")


def main(argv=None, runs=T.RUNS):
    a = parse_args(argv)
    if a.compile:                                                                              # before the first GPU allocation, which reads it
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    assert torch.cuda.is_available(), "no GPU visible: a run of the card trains on the GPU (bf16)"
    train(a, runs)


if __name__ == "__main__":
    main()
