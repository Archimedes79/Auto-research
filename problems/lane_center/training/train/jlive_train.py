"""Trainer of E372 (stage S4 of the token champion, D113): the JOINT fine-tune of the champion token head with B' in the loop (`net/model/lane_net.LaneNet`: B''s tokens and the labels made live in every step). A run starts it through the research worker (`training/train/lane_train.py stage2`).

    python -P -m lane_center.training.train.jlive_train --name e372_s4_s0 --seed 0 --head-run e373_cb_s0 --train-nodes 1 --steps 3000 --bs 8 --lr 1e-4 --workers 4 [--live-inputs 1] [--b-run runs/e292_a_s0] [--b-weight 1.0] [--head-seed N] [--b-state-from R] [--train-pyr 1 --pyr-lr-mult 0.1]
        [--token-nms dir14] [--deliver-nms dir14] [--output-snap map] [--fork-loss all] [--node-pos lateral|none] [--assign-map 1]
        [--curve-weight 1.0] [--assign-level link] [--assign-detach 1]
        [--ctx attn|road] [--ctx-rounds 1] [--road-weight 1.0] [--ctx-lr-mult 1.0] [--ctx-init <run>]
        [--tok-sigma 1 [--tok-sigma-pix 0] [--fuse 1 --fuse-window 3.0 --fuse-thr 0.3 --fuse-rounds 1] [--nll 1] [--nll-beta 0.5] [--anchor-weight 0.3]]

The options of the last lines (all off by default): --curve-weight W (D177): + W x the curve loss (`curves`: every link's curve between two tokens lies on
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
detached, so its loss trains the two map modules alone (the map assigns, it sets no geometry), and they are clipped on their own. The sigma chain (PLAN_sigma_chain.md, the last line of the usage: each option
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
(the head and B' as trained, bit for bit; B' outside the node head, and in z all of B', as at the start); a failure renames fit's .done to .done.FALSE and sets status.json `state` failed. A folder that holds another recipe is refused; the same recipe is resumed. `main` needs a GPU (no smoke run: the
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
"""
import argparse
import collections
import json
import math
import os

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

from lane_center.training import bflc_paths as BP  # where code, data and runs are
from lane_center.training.train import jtoken_train as JKT
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.model import context as CX
from lane_center.net.model import lane_net as LN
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
          "token_nms", "output_snap", "deliver_nms", "fork_loss", "node_pos", "assign_map", "curve_weight", "assign_level", "assign_detach",
          "ctx", "ctx_rounds", "road_weight", "ctx_lr_mult", "ctx_init", "ctx_init_sha256", "road_signature", "gt_splits", "gt_table",
          "tok_sigma", "fuse", "fuse_window", "fuse_thr", "fuse_rounds", "nll", "nll_beta", "anchor_weight", "tok_sigma_pix")
RECIPE_DEFAULTS = dict(b_state_from=None, b_state_sha256=None, train_pyr=0, pyr_lr_mult=1.0,       # E393's keys as a config of before them reads (the other keys: `lane_net.ARCH_DEFAULTS`)
                       token_nms=None, output_snap=None, deliver_nms=None, fork_loss=None, node_pos=None, assign_map=0, curve_weight=0.0, assign_level="node",
                       assign_detach=0, ctx=None, ctx_rounds=1, road_weight=0.0, ctx_lr_mult=1.0, ctx_init=None, ctx_init_sha256=None, road_signature=None, gt_splits="joint", gt_table=None,
                       tok_sigma=0, fuse=0, fuse_window=3.0, fuse_thr=0.3, fuse_rounds=1, nll=0, nll_beta=0.5, anchor_weight=0.0, tok_sigma_pix=1)       # the sigma chain's keys (off; tok_sigma_pix 1 = the head reads B''s pixel scale where there is one)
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
SHARE_EVERY = 200           # s4: the update share every 200 steps (and at the last step)
FRAMES_LOGGED = 5           # the frame tokens of the first 5 batches are logged (the pairing of the arms)
R_BY, R_DROP, R_UP = 1500, 0.8, 1.5     # kill (D200, --road-weight > 0): the road loss over the WIN steps before step R_BY below R_DROP x its first-WIN mean (above R_UP x with --ctx-init: a pre-trained start must not blow up)
GRAD_OUT, GRAD_INNER = 1, 50            # kill (D200): the step by which the zero-initialised output projections / every other new tensor (but the named gap) must hold a gradient


class Kill(RuntimeError):
    """a kill rule of the card fired (module docstring): the run stops with a non-zero exit"""


def arm(train_nodes):
    return "s4" if train_nodes else "z"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0, help="B''s seed: the default --b-run, the frame order of its E365 cache; the head run must be of this seed")
    ap.add_argument("--head-run", required=True, dest="head_run", help="the champion head under runs/ (e.g. e373_cb_s0): the start weights and the loss options")
    ap.add_argument("--b-run", default=None, dest="b_run", help="B''s run folder relative to the problem folder (default runs/<the head run's ident>_s<seed>)")
    ap.add_argument("--train-nodes", type=int, choices=(0, 1), required=True, dest="train_nodes", help="1: B''s node head trains (arm s4); 0: B' frozen (arm z)")
    ap.add_argument("--live-inputs", type=int, choices=(0, 1), default=1, dest="live_inputs", help="1: the head keeps its inputs' graph (s4); 0: it cuts them (only with --train-nodes 0)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--b-weight", type=float, default=1.0, dest="b_weight", help="the weight of B''s node loss in the loss (s4)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--head-seed", type=int, default=None, dest="head_seed", help="the data order (default: the head run's head seed)")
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
    ap.add_argument("--gt-splits", default="joint", choices=("joint", "parting"), dest="gt_splits", help="D188: the GT's splits and merges at the map's joint (as stored) or where two branches are 0.5 m apart ('parting', `lane_parting.parted`): the labels and the centre lines")
    ap.add_argument("--gt-table", default=None, choices=("refined",), dest="gt_table", help="D198: the refined training table (`lane_table`) for a run on the stored lane GT (the parted GT has it always)")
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
    a = ap.parse_args(argv)
    assert a.ctx or (a.ctx_rounds == 1 and a.road_weight == 0 and a.ctx_lr_mult == 1.0 and not a.ctx_init), "--ctx-rounds, --road-weight, --ctx-lr-mult and --ctx-init need --ctx"
    assert a.road_weight >= 0 and (a.ctx == "road" or a.road_weight == 0), f"--road-weight {a.road_weight}: not negative, and only with --ctx road"
    assert a.ctx_lr_mult > 0, f"--ctx-lr-mult {a.ctx_lr_mult}: > 0"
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
    return a


def _abs(p):
    return BP.resolve(p)


def road_signature():
    """the signature of the road-level GT store (`GtGenerator.road_signature`): what the road-token loss reads"""
    import GtGenerator
    return GtGenerator.road_signature()


def resolve(a, runs):
    """the run's args: the CLI + the head run's none weight (its removed options checked: `lane_net.check_removed`, among them a cache root or K of its own: this trainer builds the tokens of the one cache at K;
    `build_head` builds the champion architecture) + the paths and sha256 of both start checkpoints"""
    h = LN.load_checkpoint(os.path.join(runs, a.head_run, "model.pt"))["args"]
    assert h.get("seed") == a.seed, f"--seed {a.seed}: the head run {a.head_run} learned on the tokens of B' seed {h.get('seed')}"
    LN.check_removed(h, f"the head run {a.head_run}")
    b_run = a.b_run or LP.b_run(h.get("ident") or "e292_a", a.seed)                             # the B' of the head's cache (a run's own: its stage 0)
    b_sha = BP.file_sha256(os.path.join(_abs(b_run), "model.pt"))
    s_sha = None
    if a.b_state_from:                                                                          # E393: the start B' = the b_state of a jlive run made on the same base B' file (the architecture, the cache check)
        p = os.path.join(runs, a.b_state_from, "model.pt")
        s = LN.load_checkpoint(p)
        assert "b_state" in s, f"--b-state-from {a.b_state_from}: its model.pt carries no b_state"
        assert s["args"].get("b_sha256") == b_sha, f"--b-state-from {a.b_state_from}: its base B' file (b_sha256 {str(s['args'].get('b_sha256'))[:12]}) is not --b-run {b_run} ({b_sha[:12]})"
        s_sha = BP.file_sha256(p)
    steps = dict(token_nms=QTH.PRESETS[a.token_nms] if a.token_nms else None, output_snap=QS.PRESETS[a.output_snap] if a.output_snap else None,      # the settings the model keeps
                 deliver_nms=QTH.PRESETS[a.deliver_nms] if a.deliver_nms else None)
    if a.tok_sigma:                                                                             # the sigma chain: the head reads the pixel scale at the token when B''s pyramid has one (stored) and --tok-sigma-pix is 1
        steps["sigma_pix"] = int(bool((LN.load_checkpoint(os.path.join(_abs(b_run), "model.pt")).get("args") or {}).get("pix_sigma")) and a.tok_sigma_pix == 1)
    return dict(dict(vars(a), **steps), ident=h.get("ident") or "e292_a",
                none_weight=LN.ARCH_DEFAULTS["none_weight"] if h.get("none_weight") is None else h["none_weight"],          # (a key stored as None means the default, as `lane_net.build_head` reads it)
                head_seed=a.head_seed if a.head_seed is not None else (h["seed"] if h.get("head_seed") is None else h["head_seed"]),
                b_run=b_run, head_sha256=BP.file_sha256(os.path.join(runs, a.head_run, "model.pt")), b_sha256=b_sha, b_state_sha256=s_sha,
                ctx_init_sha256=BP.file_sha256(os.path.join(runs, a.ctx_init, "model.pt")) if a.ctx_init else None,
                road_signature=road_signature() if a.ctx == "road" else None)           # the road GT of the run, pinned: a GT change after the start is another experiment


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
    """-> (Joint: the head of the head run with the arm's live_inputs and its weights, B' of the B' run with the node head trainable in s4 (and its pyramid with train_pyr), its state the b_state of `b_state_from` when given (strict); B''s run args)"""
    if args.get("ctx"):
        torch.manual_seed(int(args["head_seed"]) + 7919)                                        # D200: the new modules' start weights are a function of the data seed (the default path draws nothing)
    head = LN.build_head(args)
    state = LN.load_checkpoint(os.path.join(runs, args["head_run"], "model.pt"))["state"]
    new = [k for k in head.state_dict() if k not in state]                                      # --assign-map: the new parts of the head keep their start; --ctx road: its cross-attention layer; --tok-sigma: its scale head
    fresh = lambda k: ((args.get("assign_map") and k.startswith(("amap_enc.", "amap_asg."))) or (args.get("ctx") == "road" and k.startswith("rfuse."))      # noqa: E731
                       or (args.get("tok_sigma") and k.startswith(("sigma_head.", "sigma_common"))))
    assert all(fresh(k) for k in new), f"the head run {args['head_run']} lacks {new[:4]}"
    head.load_state_dict(dict({k: head.state_dict()[k] for k in new}, **state))
    b_args = LN.load_checkpoint(os.path.join(_abs(args["b_run"]), "model.pt")).get("args") or {}
    b = LN.load_b(_abs(args["b_run"]))
    c = 3 * b.pyr.w                                                                             # the 4 m level (feat4) and the 2 m node features (feat2) are 3 x the pyramid's width wide
    ctx = CX.Context(mode=args["ctx"], rounds=args["ctx_rounds"], c4=c, c2=c, seed=int(args["head_seed"]) + 7919) if args.get("ctx") else None
    if ctx is not None and args.get("ctx_init"):                                                # phase R: the context module starts from its pre-training (strict)
        p = os.path.join(runs, args["ctx_init"], "model.pt")
        assert BP.file_sha256(p) == args["ctx_init_sha256"], f"{p} changed since the run was resolved"
        ck = LN.load_checkpoint(p)
        assert ck["ctx_args"] == ctx.args, f"--ctx-init {args['ctx_init']}: its context module {ck['ctx_args']} is not this run's {ctx.args}"
        ctx.load_state_dict(ck["ctx_state"])
    joint = Joint(b, head, K, train_nodes=bool(args["train_nodes"]), train_pyr=bool(args.get("train_pyr")), nms=args.get("token_nms"), out_snap=args.get("output_snap"), ctx=ctx,
                  chain=LN.chain_of(args))
    if args.get("assign_map") and any(k.startswith("amap_enc.") for k in new):                 # D172: the map encoder starts as B''s (trained in its stage 0), the assigner geometric
        joint.head.amap_enc.load_state_dict(joint.b.menc.state_dict())
    if args.get("b_state_from"):
        p = os.path.join(runs, args["b_state_from"], "model.pt")
        assert BP.file_sha256(p) == args["b_state_sha256"], f"{p} changed since the run was resolved"
        joint.b.load_state_dict(LN.load_checkpoint(p)["b_state"])
    return joint, b_args


def batches(seed, bs, workers, b_run, ident, maps=None, lines=False, rcells=False, splits="joint", table=None):
    """the TRAIN batches of the live path (`lane_live_data.loader`: the frames of the E365 cache of B' seed `seed`, in its order) after the check that `b_run`/model.pt is the checkpoint that cache was made from (the head learned on its tokens);
    maps 'train' (D172): each item with a random map of its lane GT; lines (D177): each item with its GT centre lines (the curve loss); rcells (D200): each item with
    the cell graph of its road-level GT (the road-token loss); splits (D188): where the GT's splits and merges lie (tables and lines)"""
    LLD.check_run_sha(LP.cache_dir("train", seed, ident, K), b_run)
    return LLD.loader("train", seed, bs, workers, ident=ident, maps=maps, lines=lines, rcells=rcells, splits=splits, table=table)[1]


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


def verdict(rec, b_rise):
    """the card's kill rules on the record of the steps done (`Joint.rec`) -> None or the reason (module docstring); `b_rise`: B''s node loss is in the loss (train_nodes and b_weight > 0), so its rise is a kill (otherwise only logged)"""
    b, h, n = rec["b"], rec["h"], len(rec["overflow"])
    cov, na = rec["cov"], rec["nact"]
    done = len(b)
    if done >= OVERFLOW_FROM and n > OVERFLOW_MAX * done:
        return f"{n} of the {done} steps hit LabelOverflow (more than {OVERFLOW_MAX:.0%} of the steps)"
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
            if not (math.isfinite(u) and u > 0):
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


def make_loss(run, joint, args, hook):
    """the loss of one step (module docstring) with the kill rules and the log; the head's loss and its log lines (first loss, clock, peak memory) are `jtoken_train.make_loss`'s"""
    fork, node_pos, amap = args.get("fork_loss") or "any", args.get("node_pos"), bool(args.get("assign_map"))
    curve_w, alevel = args.get("curve_weight") or 0.0, args.get("assign_level") or "node"
    ctx_road, road_w, pre = args.get("ctx") == "road", args.get("road_weight") or 0.0, bool(args.get("ctx_init"))      # D200: the road tokens' loss (road_w 0: logged, no gradient)
    if ctx_road:
        joint.head.rfuse.track = True                                                           # the head keeps the numbers of its last forward (`context.RoadFuse.last`), read on logged steps
    nll, nll_beta, anchor_w = bool(args.get("nll")), args.get("nll_beta", 0.5), args.get("anchor_weight") or 0.0         # the sigma chain's losses (off)
    base = JKT.make_loss(run, none_weight=args["none_weight"], fork=fork)
    tn, live, w, steps = bool(args["train_nodes"]), bool(args["live_inputs"]), args["b_weight"], args["steps"]
    b_rise = tn and w > 0                                                                       # B''s node loss is in the loss: its rise is a kill (E393 n / e: logged only)
    nodes, pyrs = joint.node_params(), joint.pyr_params()
    win, st = collections.deque(maxlen=LOG_EVERY), dict(last=None, checked=False)               # win: the label numbers of the last 100 steps of the process

    def loss_fn(m, b):
        i = len(m.rec["b"]) + 1                                                                 # this step, the skipped ones counted (= fit's step after it)
        if st["last"] is None and i > 1:
            flag(run, "resumed_at", i - 1, f"RESUMED at step {i - 1}: a new process draws a new batch order, the pair with the twin arm is broken from here")
        elif st["last"] is not None and i <= st["last"]:
            flag(run, "rollbacks_at", i - 1, f"ROLL-BACK to step {i - 1} (fit's guard: weights and Adam moments of the checkpoint, lr x 0.7): the pair with the twin arm is broken from here")
        st["last"], hook.cur = i, None
        if m.head.live_inputs != live:
            raise Kill(f"the head's live_inputs is {m.head.live_inputs}, arm {arm(tn)} needs {live}")
        no, tk = m.tokens(b["x"])
        out = m.head(LN.head_batch(tk, b["maps"] if amap else None))                            # queued before the labels
        fz = m.fused(tk, out)                                                                   # the sigma chain: the fused positions and scales (None: no scale head); the labels and the assignment read the unfused tokens
        n_act = (no["e"].detach().float().flatten(1).sigmoid() > LC.P_ACTIVE).sum(1).float().mean()     # the active cells per frame before the top-K cut (read back after the label step's sync)
        if i <= FRAMES_LOGGED:
            run.log(f"step {i} frames {list(b['token'])}")
        try:
            lb = m.labelled(tk, b["table"], b["token"], b["row"], gate=False, groups=fork == "all")
        except LLD.LabelOverflow as e:
            for k in ("b", "h", "cov", "nact"):
                m.rec[k].append(float("nan"))
            if road_w > 0:
                m.rec["r"].append(float("nan"))
            if fz is not None:
                m.rec.setdefault("bhit", []).append(float("nan"))
            m.rec["overflow"].append(i)
            run.log(f"step {i}: LabelOverflow ({e}): skipped, {len(m.rec['overflow'])} so far")
            why = verdict(m.rec, b_rise)
            if why:
                raise Kill(why)
            return torch.full((), float("nan")), dict(overflow=float(len(m.rec["overflow"])))
        loss_h, info = base(Ran(m.head, out), lb)
        with torch.autocast(device_type=no["e"].device.type, enabled=False), torch.set_grad_enabled(tn):
            loss_b, info_b = LQG.node_loss(no, b["targets"], pos=node_pos) if node_pos else LQG.node_loss(no, b["targets"])
        assert loss_b.dtype == torch.float32, f"B''s node loss in {loss_b.dtype}, not float32"
        if not (math.isfinite(float(loss_h)) and math.isfinite(float(loss_b))):
            raise Kill(f"step {i}: a loss is not finite (the head's {float(loss_h)}, B''s node loss {float(loss_b)})")
        loss = loss_h + w * loss_b if b_rise else loss_h                                        # (b_weight 0: B''s loss stays out of the backward, a non-finite gradient there cannot reach the step)
        if curve_w > 0:                                                                         # D177: the links' curves on the GT lane centre, in float32; the sigma chain: on the fused positions, with the NLL
            sigma = dict(b=fz["b"], common=out["bcommon"], beta=nll_beta) if nll else None
            with torch.autocast(device_type=out["logp"].device.type, enabled=False):
                loss_c, info_c = LCV.curve_loss(out, tk["pos"] if fz is None else fz["pos"], tk["dirv"], b["lines"], sigma=sigma)
            if not math.isfinite(float(loss_c)):
                raise Kill(f"step {i}: the curve loss is not finite ({float(loss_c)})")
            loss = loss + curve_w * loss_c
            info.update(info_c)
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
            loss = loss + loss_a
            info.update(asg=float(loss_a), asg_acc=acc_a, asg_labelled=n_lab)
        gb = None
        if tn and not st["checked"]:                                                            # the first step of the process: does the head's loss reach the node head (s4)?
            n_h = _norm(torch.autograd.grad(loss_h, nodes, retain_graph=True, allow_unused=True))
            if not n_h > 0:
                raise Kill(f"refused at the start: the head's loss gives B''s node head no gradient (norm {n_h}): the head is not live")
            run.log(f"step {i}: the head's loss gives B''s node head a gradient of norm {n_h:.4g} (> 0: s4)")
            if pyrs:                                                                            # E393: the head's loss reaches the pyramid (its norm finite and > 0); the tensors it does not reach are listed (lines05, by design)
                gp = torch.autograd.grad(loss_h, pyrs, retain_graph=True, allow_unused=True)
                n_p = _norm(gp)
                if not (math.isfinite(n_p) and n_p > 0):
                    raise Kill(f"refused at the start: the head's loss gives B''s pyramid no gradient (norm {n_p})")
                pn = [n_ for n_, p in joint.b.pyr.named_parameters() if p.requires_grad]
                zero = [n_ for n_, g_ in zip(pn, gp) if g_ is None or not bool(g_.ne(0).any())]
                run.log(f"step {i}: the head's loss gives B''s pyramid a gradient of norm {n_p:.4g}; pyramid tensors without it: {zero}")
            st["checked"] = True
        if tn and (i % SHARE_EVERY == 0 or i == steps):
            gb = torch.autograd.grad(w * loss_b, nodes, retain_graph=True, allow_unused=True)
        logged = i % LOG_EVERY == 0 or i == steps
        hook.cur = dict(i=i, info=info, gb=gb, logged=logged)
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
        why = verdict(m.rec, b_rise)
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
        torch.save(dict(state=joint.head.state_dict(), args=kept, steps=args["steps"], b_state=joint.b.state_dict(), b_args=b_args, rec=joint.get_extra_state(),
                        **(dict(ctx_state=joint.ctx.state_dict(), ctx_args=joint.ctx.args) if joint.ctx is not None else {})), p + ".tmp")
        os.replace(p + ".tmp", p)
        back = LN.LaneNet.from_checkpoint(p)[0]
        b = back.b.state_dict()
        assert same(back.head.state_dict(), joint.head.state_dict()) and back.head.live_inputs == bool(args["live_inputs"]), "model.pt: the head read back is not the trained head"
        assert same(b, joint.b.state_dict()), "model.pt: B' read back is not the trained B'"
        assert joint.ctx is None or (back.ctx is not None and same(back.ctx.state_dict(), joint.ctx.state_dict())), "model.pt: the context module read back is not the trained one"
        moved = [k for k in b if not torch.equal(b[k].cpu(), start[k].cpu()) and not (args["train_nodes"] and k.startswith("nodes.")) and not (args.get("train_pyr") and k.startswith("pyr."))]
        assert not moved, f"model.pt: B''s tensors that must stay as at the start moved: {moved[:5]}"
    except Exception as e:
        if os.path.exists(run.path(".done")):
            os.replace(run.path(".done"), run.path(".done.FALSE"))
        run.status(state="failed", error=repr(e))
        raise


# ------------------------------------------------------------------------------------------------------------------------------ the loop
def train(a, runs=T.RUNS, ckpt_every=500):
    """the loop of the parsed arguments `a` (no GPU check: `main` has it)"""
    args = resolve(a, runs)
    check_start(args, os.path.join(runs, a.name))
    joint, b_args = build(args, runs)
    start = {k: v.clone() for k, v in joint.b.state_dict().items()}
    loader = batches(a.seed, a.bs, a.workers, args["b_run"], args["ident"], **({"maps": "train"} if a.assign_map else {}), **({"lines": True} if a.curve_weight or a.anchor_weight else {}),
                     **({"rcells": True} if a.ctx == "road" else {}), **({"splits": a.gt_splits} if a.gt_splits != "joint" else {}), **({"table": a.gt_table} if a.gt_table else {}))
    run = T.Run(a.name, root=runs)
    if a.train_pyr:                                                                             # E393: the pyramid in its own AdamW group at pyr_lr_mult x the schedule's lr (trainer.fit's lr_mult)
        params = [dict(params=list(joint.head.parameters()) + joint.node_params()), dict(params=joint.pyr_params(), lr_mult=a.pyr_lr_mult)]
    else:
        params = list(joint.head.parameters()) + joint.trainable()
    if a.ctx:                                                                                   # D200: the new modules in a group of their own (lr multiplier; their clip is the hook's)
        params = [dict(params=joint.head_params() + (joint.node_params() if a.train_pyr else joint.trainable())), dict(params=joint.ctx_params(), lr_mult=a.ctx_lr_mult)] \
            + ([params[1]] if a.train_pyr else [])                                              # (the pyramid's group of the line above)
    tn = bool(a.train_nodes)
    n_par = lambda ps: sum(p.numel() for p in ps)  # noqa: E731
    run.log(f"jlive arm {arm(tn)}{' + pyramid' if a.train_pyr else ''}: head {a.head_run} (sha256 {args['head_sha256'][:12]}, head step {joint.head._step_py}), B' {args['b_run']} (sha256 {args['b_sha256'][:12]})"
            + (f", its state from {a.b_state_from} (b_state, sha256 {args['b_state_sha256'][:12]})" if a.b_state_from else "") + f", live_inputs {joint.head.live_inputs}, train_nodes {a.train_nodes}, train_pyr {a.train_pyr}; "
            f"trained: the head ({n_par(joint.head.parameters())} parameters)" + (f" + B''s node head ({n_par(joint.node_params())} parameters, {len(joint.node_params())} tensors)" if tn else ", B' frozen")
            + (f" + B''s pyramid ({n_par(joint.pyr_params())} parameters, {len(joint.pyr_params())} tensors, lr x {a.pyr_lr_mult}, its own clip group)" if a.train_pyr else "")
            + f"; loss: the head's (none weight {args['none_weight']})" + (f" + {a.b_weight} x B''s node loss" if tn else ", B''s node loss logged only")
            + f"; {a.steps} steps, bs {a.bs}, lr {a.lr} (cosine, 5 % warm-up, every group), clip {CLIP} per group (fit's joint clip off), head seed {args['head_seed']} (data order), B' seed {a.seed}, K {K}, label gate off")
    if a.token_nms or a.deliver_nms or a.output_snap:
        run.log(f"steps on top: token_nms {args['token_nms']}, deliver_nms {args['deliver_nms']}, output_snap {args['output_snap']}")
    if a.fork_loss:
        run.log(f"wiring loss at forks: '{a.fork_loss}' (every GT successor of a source counts)")
    if a.node_pos:
        run.log(f"B''s node position loss: '{a.node_pos}' " + ("(no position term: the positions move through the curve loss, D177)" if a.node_pos == "none" else "(across the GT line; event nodes keep the full offset)"))
    if a.curve_weight:
        run.log(f"+ {a.curve_weight} x the curve loss (D177): every link's curve on the GT lane centre, in its direction (curves: {LCV.S} samples, top {LCV.TOP} successors per source and class)")
    if a.tok_sigma:
        run.log(f"the sigma chain (PLAN_sigma_chain.md): every token's scale across its lane line (head {'with' if args['sigma_pix'] else 'without'} the pixel scale as input; 0.3 m at the start)"
                + (f", fused to the more certain neighbour (window {a.fuse_window} m, short-link probability >= {a.fuse_thr}, {a.fuse_rounds} round(s))" if a.fuse else "")
                + (f", the curve loss as the Laplace NLL (beta {a.nll_beta})" if a.nll else "") + (f", + {a.anchor_weight} x the token anchor (beta {a.nll_beta})" if a.anchor_weight else ""))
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
              log_every=LOG_EVERY, device="cuda" if torch.cuda.is_available() else "cpu", config=dict(design="jlive", clip_per_group=CLIP))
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
    assert torch.cuda.is_available(), "no GPU visible: a run of the card trains on the GPU (bf16)"
    train(a, runs)


if __name__ == "__main__":
    main()
