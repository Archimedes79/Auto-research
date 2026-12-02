"""The loss of the road tokens (D200, PLAN_road_tokens.md sections 3 and 4): their output on the 4 m cell grid against the cell graph of the road-level GT
(`road_cells`).

    loss, info = road_cell_loss(ro, rt, w=WEIGHTS)     # loss: float32 tensor with the graph; info: floats, the unweighted parts and the total
    scores = cell_scores(ro, rt, thr=0.5)              # floats: exist_f1, succ_f1, succ_pred, succ_true

ro = the output (B = batch, 25 x 25 cells as `road_cells`): exist (B, 25, 25) logit, dir (B, 16, 25, 25) logits, flags (B, 3, 25, 25) logits (fork, merge,
crossing), off (B, 2, 25, 25) m (tanh-scaled to +-2 by the model), succ (B, 8, 25, 25) logits (one per `road_cells.NEIGH`). rt = `road_cells.stack` of the cell graphs;
nothing but rt is read of the ground truth.
Parts, each over a batch: EXIST focal BCE (gamma 2, alpha 0.25, summed over the cells, divided by the cells with a road); DIR the 16 bits and FLAGS the 3 flags, BCE
averaged over their bits at the cells with a road (summed, divided by their number); OFF the L1 distance (x and y summed) at the cells with a road; SUCC BCE per
neighbour at the cells with a road and the neighbours that lie inside the window (averaged over these pairs). A set of successors is no selection: a sigmoid per
neighbour, no softmax and no none slot. WEIGHTS: exist 1, dir 1, off 0.5, flags 1, succ 1. Everything in float32; the floats are read in one go.
Tested by net/tests/test_road_cells.py.
"""
import functools

import torch
import torch.nn.functional as F

from lane_center.net.prep import road_cells as RC

WEIGHTS = dict(exist=1.0, dir=1.0, off=0.5, flags=1.0, succ=1.0)
PARTS = tuple(WEIGHTS)
GAMMA, ALPHA = 2.0, 0.25                                            # the focal loss of the cell existence


@functools.lru_cache(maxsize=None)
def neighbour_mask(device="cpu"):
    """(8, 25, 25) float32: 1 where the neighbour `NEIGH[k]` of the cell [ix, iy] lies inside the window"""
    g = torch.arange(RC.N)
    ok = lambda d: ((g + d >= 0) & (g + d < RC.N))  # noqa: E731
    return torch.stack([ok(dx)[:, None] & ok(dy)[None] for dx, dy in RC.NEIGH]).float().to(device)


def focal(logit, target):
    """the focal loss of Lin et al. (gamma 2, alpha 0.25) of logits against {0, 1} targets, summed and divided by the number of positives (at least 1)"""
    p = logit.sigmoid()
    pt = p * target + (1 - p) * (1 - target)
    alpha = ALPHA * target + (1 - ALPHA) * (1 - target)
    ce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    return (alpha * (1 - pt) ** GAMMA * ce).sum() / target.sum().clamp_min(1)


def road_cell_loss(ro, rt, w=WEIGHTS):
    """-> (loss, info): loss = sum of w[part] * part (float32 tensor); info = {part: float, ..., "total": float}"""
    ro = {k: v.float() for k, v in ro.items()}
    rt = {k: v.float() for k, v in rt.items()}
    ex = rt["exist"]                                                # (B, 25, 25)
    n = ex.sum().clamp_min(1)
    bce = lambda k: F.binary_cross_entropy_with_logits(ro[k], rt[k], reduction="none")  # noqa: E731
    pairs = ex[:, None] * neighbour_mask(ex.device)                 # (B, 8, 25, 25): a cell with a road and a neighbour inside the window
    parts = dict(exist=focal(ro["exist"], ex),
                 dir=(bce("dir").mean(1) * ex).sum() / n,
                 off=((ro["off"] - rt["off"]).abs().sum(1) * ex).sum() / n,
                 flags=(bce("flags").mean(1) * ex).sum() / n,
                 succ=(bce("succ") * pairs).sum() / pairs.sum().clamp_min(1))
    loss = sum(w[k] * parts[k] for k in PARTS)
    values = torch.stack([v.detach() for v in (*(parts[k] for k in PARTS), loss)]).tolist()
    return loss, dict(zip(PARTS + ("total",), values))


def _f1(pred, true, mask):
    """F1 of the 0 / 1 tensor `pred` against `true` over the cells of `mask`; 1 where there is nothing to find and nothing found"""
    tp, fp, fn = (pred * true * mask).sum(), (pred * (1 - true) * mask).sum(), ((1 - pred) * true * mask).sum()
    return torch.where(tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn).clamp_min(1), torch.ones_like(tp))


@torch.no_grad()
def cell_scores(ro, rt, thr=0.5):
    """-> floats: exist_f1 (F1 of the cells' existence at probability `thr`, over all cells), succ_f1 (F1 of the successor bits over the pairs of a cell with a road
    and a neighbour inside the window), succ_pred / succ_true (the mean number of predicted / true successors per cell with a road)"""
    ex = rt["exist"].float()
    pairs = ex[:, None] * neighbour_mask(ex.device)
    n = ex.sum().clamp_min(1)
    pe = (ro["exist"].float().sigmoid() >= thr).float()
    ps, ts = (ro["succ"].float().sigmoid() >= thr).float(), rt["succ"].float()
    values = torch.stack([_f1(pe, ex, torch.ones_like(ex)), _f1(ps, ts, pairs), (ps * pairs).sum() / n, (ts * pairs).sum() / n]).tolist()
    return dict(zip(("exist_f1", "succ_f1", "succ_pred", "succ_true"), values))
