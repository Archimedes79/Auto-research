"""Fewer tokens along a lane, two ways.

soft_nms: the directional close-token step, a layer of the forward without a parameter (off unless a run's args hold `token_nms`). A token loses existence
when a stronger token of its direction lies within an ellipse along that stronger token's heading. With r_ij the elliptical distance of token i from the
stronger token j (along / side in metres):

    s_ij = sigmoid((1 - r_ij) / width)                      j stronger than i (a hard order, without gradient), h_i . h_j > SAME, j valid
    x_i  = gamma x max_j s_ij x (1 - protect x p_i)         p_i = the larger of the token's own split and merge probability (B''s flags)
    e_i' = e_i x exp(-x_i)                                   the logit is rewritten; a token whose e' falls to the active threshold is no longer valid

Differentiable in the existence, the positions, the headings and the flags (not in the order and not in the same-direction gate).

random_thin: a TRAINING augmentation, never in the delivered path: in every step each frame draws a spacing r in [0, rmax] and tokens are marked invalid
greedily (order: existence plus noise) until no two kept tokens of one direction lie within the ellipse (r along, min(r, SIDE) sideways). The head learns to
wire any spacing; the labels are made of the kept tokens, so a GT link through a token that was removed is bridged to the next kept one
(`lane_tok_data.sub_table`). The draw depends on (seed, step, frame token) only, so a resumed run draws the same. Tests: net/tests/test_lane_net.py"""
import zlib

import numpy as np
import torch

from lane_center.net.prep import lane_tokcache as LC

NMS_KEYS = ("along", "side", "width", "gamma", "protect")
SAME = 0.5                  # two tokens thin each other only when the cosine of their headings is above this
SIDE = 1.5                  # random_thin: the largest sideways radius (m), below a lane's width
NOISE = 1.0                 # random_thin: the order is existence + U(0, NOISE)
SPLIT, MERGE = 2, 3         # B''s flag channels
# named settings of the close-token step, as a run's args hold them (`lane_net.LaneNet`, jlive_train --token-nms); chosen on the TRAIN sample
PRESETS = {"dir14": dict(along=1.4, side=1.4, width=0.02, gamma=12.0, protect=1.0)}


def soft_nms(tk, cfg):
    """tk: the live tokens (`lane_net.live_tokens`) -> the same dict with e, e_p and valid after the directional close-token step"""
    assert sorted(cfg) == sorted(NMS_KEYS), cfg
    along, side, width, gamma, protect = (float(cfg[k]) for k in NMS_KEYS)
    assert along > 0 and side > 0 and width > 0 and gamma >= 0 and 0 <= protect <= 1, cfg
    e, pos, d, valid = tk["e"].float(), tk["pos"].float(), tk["dirv"].float(), tk["valid"].bool()
    B, K = e.shape
    rel = pos[:, :, None] - pos[:, None]                                    # rel[i, j] = p_i - p_j
    dj = d[:, None]                                                          # the heading of the stronger token j
    a = (rel * dj).sum(-1)
    s = dj[..., 0] * rel[..., 1] - dj[..., 1] * rel[..., 0]
    r = ((a / along).square() + (s / side).square() + 1e-8).sqrt()
    idx = torch.arange(K, device=e.device)
    ei, ej = e.detach()[:, :, None], e.detach()[:, None]
    stronger = (ej > ei) | ((ej == ei) & (idx[None, None, :] < idx[None, :, None]))
    gate = stronger & ((d.detach() @ d.detach().transpose(1, 2)) > SAME) & valid[:, None, :]
    hit = torch.sigmoid((1.0 - r) / width) * gate
    prot = tk["flags_p"].float()[..., [SPLIT, MERGE]].amax(-1)
    x = gamma * hit.amax(-1) * (1.0 - protect * prot)
    # logit(e x exp(-x)) without leaving the log space (as `qmnms.matrix_nms_logit`); where nothing decays the logit stays as it is
    has = x > 1e-6
    ld = torch.where(has, -x, torch.full_like(x, -1.0))
    new = torch.where(has, ld - torch.logaddexp(torch.log(-torch.expm1(ld)), -e), e)
    ep = new.sigmoid()
    return dict(tk, e=new, e_p=ep, valid=valid & (ep > LC.P_ACTIVE))


def thin_keep(pos, d, score, valid, r, side=SIDE):
    """one frame, numpy: greedy in the order of `score` over the valid tokens: a token is kept unless a kept token of its direction holds it in its ellipse
    (r along, min(r, side) sideways) -> keep (K,) bool"""
    keep = np.zeros(len(score), bool)
    if r <= 0:
        return valid.copy()
    sd = min(r, side)
    rel = pos[:, None] - pos[None]
    a = (rel * d[None]).sum(-1)
    s = d[None, :, 0] * rel[..., 1] - d[None, :, 1] * rel[..., 0]
    near = ((a / r) ** 2 + (s / sd) ** 2 < 1) & (d @ d.T > SAME)
    for i in np.argsort(-score, kind="stable"):
        if valid[i] and not (near[i] & keep).any():
            keep[i] = True
    return keep


def random_thin(tk, token, rmax, seed, step):
    """the training augmentation (module docstring): tk the live tokens, token the frames' names -> tk with `valid` reduced"""
    pos, d, ep = (tk[k].detach().float().cpu().numpy() for k in ("pos", "dirv", "e_p"))
    valid = tk["valid"].detach().cpu().numpy().astype(bool)
    keep = []
    for b, name in enumerate(token):
        rng = np.random.default_rng([int(seed), int(step), zlib.crc32(name.encode())])
        r = rng.uniform(0.0, rmax)
        keep.append(thin_keep(pos[b], d[b], ep[b] + rng.uniform(0.0, NOISE, len(ep[b])), valid[b], r))
    return dict(tk, valid=tk["valid"] & torch.as_tensor(np.stack(keep), device=tk["valid"].device))
