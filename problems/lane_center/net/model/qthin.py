"""The directional close-token step: a layer of the forward without a parameter (off unless a run's args hold `token_nms`). A token loses existence when a
stronger token of its direction lies within an ellipse along that stronger token's heading. With r_ij the elliptical distance of token i from the stronger
token j (along / side in metres):

    s_ij = sigmoid((1 - r_ij) / width)                      j stronger than i (a hard order, without gradient), h_i . h_j > SAME, j valid
    x_i  = gamma x max_j s_ij x (1 - protect x p_i)         p_i = the larger of the token's own split and merge probability (B''s flags)
    e_i' = e_i x exp(-x_i)                                   the logit is rewritten; a token whose e' falls to the active threshold is no longer valid

Differentiable in the existence, the positions, the headings and the flags (not in the order and not in the same-direction gate). Tests: net/tests/test_lane_net.py
The pieces that `qlearn.LearnedNms` (the same step with a learned shift of the radius, off by default) shares are functions of their own: `settings`, `ellipse`, `outranks`, `decay`."""
import torch

from lane_center.net.prep import lane_tokcache as LC

NMS_KEYS = ("along", "side", "width", "gamma", "protect")
SAME = 0.5                  # two tokens thin each other only when the cosine of their headings is above this
SPLIT, MERGE = 2, 3         # B''s flag channels
# named settings of the close-token step, as a run's args hold them (`lane_net.LaneNet`, jlive_train --token-nms); chosen on the TRAIN sample
PRESETS = {"dir14": dict(along=1.4, side=1.4, width=0.02, gamma=12.0, protect=1.0)}


def settings(cfg):
    """the five numbers of a close-token step (`NMS_KEYS`), checked -> (along, side, width, gamma, protect) as floats"""
    assert sorted(cfg) == sorted(NMS_KEYS), cfg
    along, side, width, gamma, protect = (float(cfg[k]) for k in NMS_KEYS)
    assert along > 0 and side > 0 and width > 0 and gamma >= 0 and 0 <= protect <= 1, cfg
    return along, side, width, gamma, protect


def ellipse(rel, dj, along, side):
    """rel = p_i - p_j (..., 2) and dj = the heading of the stronger token j (..., 2) -> (a, s, r): the offset along and across that heading in metres and the elliptical distance r"""
    a = (rel * dj).sum(-1)
    s = dj[..., 0] * rel[..., 1] - dj[..., 1] * rel[..., 0]
    r = ((a / along).square() + (s / side).square() + 1e-8).sqrt()
    return a, s, r


def outranks(ei, ej, ix_i, ix_j):
    """the order of the step, a hard one: j is stronger than i when its existence logit (detached by the caller) is larger, at equal logits when its index is lower"""
    stronger = (ej > ei) | ((ej == ei) & (ix_j < ix_i))
    return stronger


def decay(tk, hit, gamma, protect):
    """hit (B, K, J) = how far each token i is covered by each of its J candidate suppressors, 0 where a gate is closed -> the tokens `tk` with e, e_p and valid after the decay"""
    valid = tk["valid"].bool()
    prot = tk["flags_p"].float()[..., [SPLIT, MERGE]].amax(-1)
    x = gamma * hit.amax(-1) * (1.0 - protect * prot)
    # logit(e x exp(-x)) without leaving the log space (as `qmnms.matrix_nms_logit`); where nothing decays the logit stays as it is
    e = tk["e"].float()
    has = x > 1e-6
    ld = torch.where(has, -x, torch.full_like(x, -1.0))
    new = torch.where(has, ld - torch.logaddexp(torch.log(-torch.expm1(ld)), -e), e)
    ep = new.sigmoid()
    return dict(tk, e=new, e_p=ep, valid=valid & (ep > LC.P_ACTIVE))


def soft_nms(tk, cfg):
    """tk: the live tokens (`lane_net.live_tokens`) -> the same dict with e, e_p and valid after the directional close-token step"""
    along, side, width, gamma, protect = settings(cfg)
    e, pos, d, valid = tk["e"].float(), tk["pos"].float(), tk["dirv"].float(), tk["valid"].bool()
    B, K = e.shape
    rel = pos[:, :, None] - pos[:, None]                                    # rel[i, j] = p_i - p_j
    dj = d[:, None]                                                          # the heading of the stronger token j
    r = ellipse(rel, dj, along, side)[2]
    idx = torch.arange(K, device=e.device)
    ei, ej = e.detach()[:, :, None], e.detach()[:, None]
    stronger = outranks(ei, ej, idx[None, :, None], idx[None, None, :])
    gate = stronger & ((d.detach() @ d.detach().transpose(1, 2)) > SAME) & valid[:, None, :]
    hit = torch.sigmoid((1.0 - r) / width) * gate
    return decay(tk, hit, gamma, protect)
