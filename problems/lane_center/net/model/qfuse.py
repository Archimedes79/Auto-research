"""The sigma chain's fusion layer, and its shared constants and helpers (PLAN_sigma_chain.md 6.2, 6.3): the bounded scale across the lane line, its logit,
the gates of the fusion, and the fusion to the more certain neighbour (Quick Shift on the certainty, Vedaldi and Soatto 2008, with a lateral information-form fuse).

    scale(raw)    the scale b in metres from a logit: SIG_LO + (SIG_HI - SIG_LO) * sigmoid(raw); any shape, the dtype of the input
    raw_of(b)     the logit that gives the scale b (a float): raw_of(0.3) = -2.9178
    fuse(pos, dirv, b, link, valid, window, thr, rounds) -> dict(pos, b, parent)

A token i with scale b_i (certainty c_i = 1 / b_i^2) looks at its neighbours j: those with a short-link probability of at least `thr` in either direction,
a distance of at most `window` metres, headings within 60 degrees (COS_MIN) and a line within LAT_MAX of i. The parent of i is the most certain of them, if it is
more certain than i (a token is never its own parent: the comparison is strict); i has none otherwise. The parent's line (through x_j along d_j) is cut at i's
along-track place: its lateral offset there is o = n_i . (x_j - x_i) - (n_i . d_j / d_i . d_j) (d_i . (x_j - x_i)), n the left normal; the slope term keeps a
tilted parent from adding a bias of slope x distance. With the weight w = g c_j (g = the link probability) the information form gives the lateral move
u = w o / (c_i + w), the new position x_i + u n_i and the new scale (c_i + w)^-1/2. The place along the line and the direction are not changed.
The choice of the parent is an index and a mask (named hard steps: argmax, `window`, `thr`, COS_MIN, LAT_MAX; no gradient); the values are differentiable in
`pos`, `dirv`, `b` and `link`. No dtype cast: a float64 input gives float64 (gradcheck). A token without a parent, and K = 1, return their input unchanged.
`rounds` > 1 fuses the previous round's values and chooses the parents again (a fused token has gained certainty: it can pull its own neighbours, and a
neighbour that has absorbed a sure token can pull that token back); the returned parent is the last round's.
"""
import math

import torch

SIG_LO, SIG_HI = 0.1, 4.0                       # m: the bounds of every scale across a line
SIG_INIT = 0.3                                  # m: where the scale of a token and of a pixel starts (the champion's median miss is 0.27 m)
COMMON_INIT = 0.05                              # m: the common-mode scale of a curve sample at the start
COS_MIN, LAT_MAX = 0.5, 1.5                     # the fusion's gates: the two headings within 60 degrees; the parent's line within 1.5 m of the token
FUSE_KEYS = ("window", "thr", "rounds")         # the keys of a chain dict (`LaneNet(chain=)`)


def scale(raw):
    """b in (SIG_LO, SIG_HI) metres from a logit (a tensor of any shape and float dtype)"""
    return SIG_LO + (SIG_HI - SIG_LO) * raw.sigmoid()


def raw_of(b):
    """the logit whose scale is b (SIG_LO < b < SIG_HI)"""
    p = (b - SIG_LO) / (SIG_HI - SIG_LO)
    return math.log(p / (1.0 - p))


def fuse_round(pos, dirv, b, link, valid, window, thr):
    """one round of the module docstring -> (pos (B, K, 2), b (B, K), parent (B, K) long, -1 none)"""
    c = 1.0 / b ** 2
    rel = pos[:, None] - pos[:, :, None]                                             # rel[i, j] = x_j - x_i
    n = torch.stack([-dirv[..., 1], dirv[..., 0]], -1)                               # the left normal of every token
    a, lat = (dirv[:, :, None] * rel).sum(-1), (n[:, :, None] * rel).sum(-1)         # i's along-track and lateral coordinate of x_j
    dd, nd = (dirv[:, :, None] * dirv[:, None]).sum(-1), (n[:, :, None] * dirv[:, None]).sum(-1)
    o = lat - nd / dd.clamp_min(COS_MIN) * a                                         # the lateral offset of j's LINE at i's along-track place
    g = torch.maximum(link, link.transpose(1, 2))
    ok = (g.detach() >= thr) & (rel.detach().norm(dim=-1) <= window) & valid[:, :, None] & valid[:, None] & (dd.detach() >= COS_MIN) & (o.detach().abs() <= LAT_MAX)
    cd = c.detach()
    jbest = torch.where(ok, cd[:, None, :], -1.0).argmax(-1, keepdim=True)          # the most certain neighbour (a tie: the lower index): an index, no gradient
    has = ok.gather(2, jbest)[..., 0] & (cd.gather(1, jbest[..., 0]) > cd)           # a parent, if one exists and is more certain than the token itself
    w = torch.where(has, g.gather(2, jbest)[..., 0] * c.gather(1, jbest[..., 0]), 0.0)
    u = torch.where(has, w * o.gather(2, jbest)[..., 0] / (c + w), 0.0)
    return pos + u[..., None] * n, torch.where(has, (c + w) ** -0.5, b), torch.where(has, jbest[..., 0], -1)


def fuse(pos, dirv, b, link, valid, window=3.0, thr=0.3, rounds=1):
    """the module docstring. pos, dirv (B, K, 2) (dirv unit), b (B, K) > 0, link (B, K, K) the short-link probability i -> j, valid (B, K) bool; window in
    metres, thr the link floor, rounds >= 1 -> dict(pos (B, K, 2), b (B, K), parent (B, K) long, -1 = none)"""
    assert rounds >= 1, rounds
    for _ in range(rounds):
        pos, b, parent = fuse_round(pos, dirv, b, link, valid, window, thr)
    return dict(pos=pos, b=b, parent=parent)
