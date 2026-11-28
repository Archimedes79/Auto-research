"""What the token head may read from the pyramid's 1 m pixel maps beside its tokens (off unless the head's args hold `pix`):

token_samples: per token the maps at points 2, 4 and 6 m behind and ahead of it along its heading, and at it: the channels of `feat1` (the pyramid's
width: 48 in the champion's B') and the first five
of `centre1` as the line probability, the heading in the token's own frame and the line offset.
curve_evidence: per ordered pair (i, j) the line map along the cubic curve that leaves i along h_i and reaches j along h_j (control points a third of the
chord from the ends): at M points the mean and the smallest line probability and the probability-weighted agreement of the map's heading with the curve's.

Both are bilinear reads: differentiable in the positions, the headings and the maps. Maps (B, C, N, N): 1 m pixels, x = the first grid axis, centres at
-N / 2 + 0.5 + i. Tests: net/tests/test_lane_net.py"""
import torch
import torch.nn.functional as F

from lane_center.net.model.qsnap import unit

ALONG = (-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0)          # m along the heading
NC = 5                                                   # channels of centre1 read: p, the heading as two numbers in the token's frame, the offset
NCURVE, M = 3, 6                                         # numbers per pair; points per curve


def read(m, pts):
    """m (B, C, N, N), pts (B, P, Q, 2) metres (x, y) -> (B, P, Q, C) bilinear, 0 outside the map"""
    N = m.shape[-1]
    grid = torch.stack([pts[..., 1], pts[..., 0]], -1) * (2.0 / N)
    return F.grid_sample(m.float(), grid.float(), mode="bilinear", padding_mode="zeros", align_corners=False).permute(0, 2, 3, 1)


def nsample(nf1):
    """the numbers per token of `token_samples` for a feat1 of nf1 channels"""
    return len(ALONG) * (nf1 + NC)


def token_samples(pos, dirv, feat1, centre1):
    """pos, dirv (B, K, 2), feat1 (B, C, N, N), centre1 (B, >= NC, N, N) raw -> (B, K, nsample(C))"""
    assert centre1.shape[1] >= NC, centre1.shape
    pos, dirv = pos.float(), dirv.float()
    s = torch.tensor(ALONG, device=pos.device)
    pts = pos[:, :, None] + s[None, None, :, None] * dirv[:, :, None]                     # (B, K, S, 2)
    f = read(feat1, pts)
    c = read(centre1[:, :NC], pts)
    h = unit(c[..., 1:3])
    d = dirv[:, :, None]
    rel = torch.stack([(h * d).sum(-1), d[..., 0] * h[..., 1] - d[..., 1] * h[..., 0]], -1)
    v = torch.cat([f, c[..., :1].sigmoid(), rel, c[..., 3:5].tanh()], -1)                  # (B, K, S, C + NC)
    return v.flatten(2)


def curve_points(pos, dirv, t):
    """-> (points, unit tangents) (B, K, K, len(t), 2) of the cubic curve from every token i to every token j"""
    pos, dirv = pos.float(), dirv.float()
    p0 = pos[:, :, None].expand(-1, -1, pos.shape[1], -1)
    p3 = pos[:, None].expand(-1, pos.shape[1], -1, -1)
    third = (p3 - p0).square().sum(-1, keepdim=True).add(1e-8).sqrt() / 3.0
    p1 = p0 + third * dirv[:, :, None]
    p2 = p3 - third * dirv[:, None]
    t = t[None, None, None, :, None]
    p0, p1, p2, p3 = (q[:, :, :, None] for q in (p0, p1, p2, p3))
    u = 1 - t
    pts = u ** 3 * p0 + 3 * u ** 2 * t * p1 + 3 * u * t ** 2 * p2 + t ** 3 * p3
    tan = 3 * u ** 2 * (p1 - p0) + 6 * u * t * (p2 - p1) + 3 * t ** 2 * (p3 - p2)
    return pts, unit(tan)


def curve_evidence(pos, dirv, line, m=M):
    """pos, dirv (B, K, 2), line (B, 5, N, N) = the first five channels of centre1 raw -> (B, K, K, NCURVE): mean p, smallest p, heading agreement"""
    B, K, _ = pos.shape
    t = (torch.arange(m, device=pos.device, dtype=torch.float32) + 0.5) / m
    pts, tan = curve_points(pos, dirv, t)                                                  # (B, K, K, m, 2)
    c = read(line[:, :3], pts.reshape(B, K * K, m, 2)).reshape(B, K, K, m, 3)
    p = c[..., 0].sigmoid()
    agree = (unit(c[..., 1:3]) * tan).sum(-1)
    return torch.stack([p.mean(-1), p.amin(-1), (p * agree).sum(-1) / (p.sum(-1) + 1e-6)], -1)
