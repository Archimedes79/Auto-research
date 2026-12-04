"""The map snap: the position and the direction of a token moved softly onto the dense centre-line map of the pyramid; no parameter. The network applies it to
the nodes it delivers (a run whose args hold `output_snap`, `lane_net.LaneNet.delivered`: the head reads the tokens unmoved).

    pos, dirv = snap(pos, dirv, centre1, cfg)          # pos (B, K, 2) m, dirv (B, K, 2) unit, centre1 (B, >= 5, N, N) raw; cfg: KEYS

The map holds per 1 m pixel (x = first grid axis, y = second): channel 0 the centre-line logit, 1 / 2 the heading (cos, sin, raw), 3 / 4 the offset of the line
from the pixel centre (0.5 x tanh, m). A token reads the (2 half + 1)^2 pixels around its own; with t_k the line point of pixel k, h_k its unit heading and
p_k its probability:

    w_k = p_k x exp(-|t_k - pos|^2 / (2 sigma^2)) x max(0, h_k . dirv)          c = sum w / (sum w + mass0)
    pos'  = pos + c x (sum w_k t_k / sum w - pos)
    dirv' = unit( heading x c x unit(sum w_k h_k) + (1 - heading x c) x dirv )

Differentiable in pos, dirv and the map; the window of pixels follows the token's own pixel (a piecewise choice, as in a bilinear read). A token with no pixel
of its direction nearby keeps its position and direction. Tests: net/tests/test_lane_net.py"""
import torch

KEYS = ("sigma", "half", "mass0", "heading")
# the output layer adds the share of the delivered direction taken from the links (`chord_blend`)
OUT_KEYS = KEYS + ("chord", "chord_mass0")
# the settings of the first use (chosen on TRAIN, the scratch probes of 2026-11-28)
DEFAULT = dict(sigma=1.0, half=1, mass0=0.1, heading=1.0)
OUT_DEFAULT = dict(DEFAULT, chord=0.8, chord_mass0=0.2)
# named settings of the output snap, as a run's args hold them (`lane_net.LaneNet`, jlive_train --output-snap)
PRESETS = {"map": OUT_DEFAULT}


def unit(v):
    return v / (v.square().sum(-1, keepdim=True) + 1e-12).sqrt()


def chord_blend(dirv, pos, out, chord, mass0):
    """the direction of every token blended with the chords of its short links, softly: out = the head's output (logp (B, 2, K, K + 1), cand (B, 2, K, K),
    types (B, K, 7)); the weight of the link i -> j is its short-class probability x (1 - p_none) of both ends, u_ij the unit chord. With m_i the weight sum of
    the links that leave or reach i: dirv'_i = unit((1 - a_i) dirv_i + a_i unit(sum of w u over those links)), a_i = chord x m_i / (m_i + mass0)"""
    assert 0 <= chord <= 1 and mass0 > 0, (chord, mass0)
    keep = 1.0 - out["types"].float().softmax(-1)[..., 0]
    if "pick" in out:                                                       # the node pick: a token that is not delivered bends no direction
        keep = keep * out["pick"]
    K = keep.shape[1]
    w = out["logp"][:, 0, :, :K].float().exp() * out["cand"][:, 0] * keep[:, :, None] * keep[:, None]       # (B, K, K): i -> j, short
    u = unit(pos.float()[:, None] - pos.float()[:, :, None])                                                  # u[i, j] = unit(p_j - p_i)
    acc = (w[..., None] * u).sum(2) + (w[..., None] * u).sum(1)
    mass = (w.sum(2) + w.sum(1))[..., None]
    a = chord * mass / (mass + mass0)
    return unit((1 - a) * dirv.float() + a * unit(acc))


def snap(pos, dirv, centre1, cfg):
    assert sorted(cfg) == sorted(KEYS), cfg
    sigma, half, mass0, heading = float(cfg["sigma"]), int(cfg["half"]), float(cfg["mass0"]), float(cfg["heading"])
    assert sigma > 0 and half >= 0 and mass0 > 0 and 0 <= heading <= 1, cfg
    B, K, _ = pos.shape
    N = centre1.shape[-1]
    assert centre1.shape[-2] == N and centre1.shape[1] >= 5, centre1.shape
    pos, dirv, m = pos.float(), dirv.float(), centre1[:, :5].float().flatten(2)                      # (B, 5, N * N)
    base = (pos.detach() + N / 2).floor().long().clamp(half, N - 1 - half)                            # the token's own pixel, pushed inside the map
    r = torch.arange(-half, half + 1, device=pos.device)
    shift = torch.stack(torch.meshgrid(r, r, indexing="ij"), -1).reshape(-1, 2)                        # (W, 2)
    ij = base[:, :, None] + shift[None, None]                                                         # (B, K, W, 2)
    W = ij.shape[2]
    flat = (ij[..., 0] * N + ij[..., 1]).reshape(B, 1, K * W).expand(-1, 5, -1)
    v = m.gather(2, flat).reshape(B, 5, K, W).permute(0, 2, 3, 1)                                     # (B, K, W, 5)
    centre = ij.float() - N / 2 + 0.5
    t = centre + 0.5 * v[..., 3:5].tanh()
    h = unit(v[..., 1:3])
    near = (-(t - pos[:, :, None]).square().sum(-1) / (2 * sigma ** 2)).exp()
    w = v[..., 0].sigmoid() * near * (h * dirv[:, :, None]).sum(-1).clamp(0, 1)
    mass = w.sum(-1, keepdim=True)
    c = mass / (mass + mass0)
    target = (w[..., None] * t).sum(2) / mass.clamp_min(1e-9)
    p2 = pos + c * (target - pos)
    mix = heading * c * unit((w[..., None] * h).sum(2)) + (1 - heading * c) * dirv
    return p2, unit(mix)
