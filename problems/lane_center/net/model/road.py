"""The road head: the road-level graph (one line per direction of travel), read from coarse levels of the SAME pyramid the lane head reads at 0.5 - 2 m,
in the base config 2 and 4 m (DESIGN.md R16, D199). The lanes are untouched by it.

    head = RoadHead(levels=(4.0,))                      # of_args(road_args) for a checkpoint
    maps, feat = head(P)                                # P = PyramidHead(x): maps (B, OUT, 100, 100) at 1 m, feat (B, NF, 100, 100)
    o = head.step(maps, feat, frame, pts, th, kappa, mem, intent)     # one step of the tracker: the next control point of N traces

PIXEL LAYER. The chosen pyramid levels (1, 2 or 4 m) are fused at the finest of them and unfolded to 1 m by a pixel shuffle, so that a coarse cell can place
what lies inside it. Channels of `maps` (1 m, rows x right, columns y forward, as the pyramid): ON a road line (logit), OFF the offset to the line (x, y, m),
BINS travel directions (16 logits, several where roads cross), ENTRY a road with nothing before it, FORK a road with two or more after it (logits).
TRACKER. One continuous Catmull-Rom spline per way through the road graph, a control point every STEP m. State: the last three points, the heading, its change,
a memory, the intent (0 left, 1 straight, 2 right: the branch taken last). Each step: predict by constant curvature, measure the pixel maps and features across
the prediction, correct within BOUND the new point and the two before it, say whether the way goes on and which branches leave here. It is learned end to end
through the pixel layer (`net/loss/loss_road.py`); the read-out (`net/model/road_readout.py`) turns traces into the delivered graph.
Self-test: python -P -m lane_center.net.model.road
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HALF = 50.0                                                  # m: the window |x|, |y| <= HALF around the ego
BINS = 16                                                    # travel directions
ON, OFF, DIR, ENTRY, FORK = 0, slice(1, 3), slice(3, 3 + BINS), 3 + BINS, 4 + BINS
OUT = 5 + BINS
LEVELS = (1.0, 2.0, 4.0)                                     # the pyramid levels a head can read (m)
STEP = 3.0                                                   # m between the control points of a trace
OFFS = (-4.0, -2.5, -1.5, -0.75, 0.0, 0.75, 1.5, 2.5, 4.0)   # m across the predicted way that a step measures
ALONG = (-0.5, 0.0, 1.0, 2.2)                                # in steps from the predicted point: halfway, there, one and two steps ahead
BOUND = (1.5, 0.5, 0.6, 0.3)                                 # a correction's bounds: new point across (m), heading (rad), last point, the one before (m)
ARGS = ("levels", "width", "nf", "hidden", "pyramid_width")


def unit(a):
    return torch.stack([torch.cos(a), torch.sin(a)], -1)


def normal(d):
    return torch.stack([-d[..., 1], d[..., 0]], -1)


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def sample(maps, xy):
    """maps (B, C, n x, n y), xy (B, ..., 2) in metres (the pyramid's axes) -> (B, ..., C), bilinear, the border held"""
    B, C = maps.shape[:2]
    g = torch.stack([xy[..., 1], xy[..., 0]], -1).reshape(B, -1, 1, 2) / HALF
    out = F.grid_sample(maps, g.to(maps.dtype), mode="bilinear", padding_mode="border", align_corners=False)
    return out[..., 0].transpose(1, 2).reshape(*xy.shape[:-1], C)


def slots(frame, B):
    """frame (N,) the frame of every trace -> (the running number of every trace within its frame, the most traces of one frame)"""
    count = torch.bincount(frame, minlength=B)
    order = torch.argsort(frame, stable=True)
    first = torch.cumsum(count, 0) - count
    slot = torch.zeros_like(frame)
    slot[order] = torch.arange(len(frame), device=frame.device) - first[frame[order]]
    return slot, int(count.max())


def _conv(i, o):
    return [nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.GroupNorm(8, o), nn.ReLU(inplace=True)]


class RoadHead(nn.Module):
    def __init__(self, levels=(4.0,), width=96, nf=16, hidden=192, pyramid_width=48):
        super().__init__()
        self.levels = tuple(float(v) for v in levels)
        assert self.levels and list(self.levels) == sorted(set(self.levels)) and set(self.levels) <= set(LEVELS), f"levels {levels}: some of {LEVELS}, rising"
        self.args = dict(levels=list(self.levels), width=width, nf=nf, hidden=hidden, pyramid_width=pyramid_width)
        self.channels = {1.0: pyramid_width, 2.0: 2 * pyramid_width, 4.0: 3 * pyramid_width}
        r = int(self.levels[0])
        fuse = _conv(sum(self.channels[v] for v in self.levels), width) + _conv(width, width)
        if r > 1:
            fuse += [nn.Conv2d(width, width * r * r, 1), nn.PixelShuffle(r), nn.GroupNorm(8, width), nn.ReLU(inplace=True)] + _conv(width, width)
        self.fuse = nn.Sequential(*fuse)
        self.maps = nn.Sequential(*_conv(width, width), nn.Conv2d(width, OUT, 1))
        self.feat = nn.Conv2d(width, nf, 1)
        n_in = len(ALONG) * len(OFFS) * (4 + BINS + nf)
        self.meas = nn.Sequential(nn.Linear(n_in, 320), nn.LayerNorm(320), nn.ReLU(), nn.Linear(320, 224), nn.ReLU())
        self.gru = nn.GRUCell(224 + 4, hidden)
        self.out = nn.Sequential(nn.Linear(224 + hidden, 160), nn.ReLU(), nn.Linear(160, 8))
        self.hidden = hidden
        with torch.no_grad():
            nn.init.normal_(self.maps[-1].weight, std=0.01)
            self.maps[-1].bias.zero_()
            self.maps[-1].bias[ON] = -2.0
            self.maps[-1].bias[DIR] = -2.0
            self.maps[-1].bias[ENTRY:] = -4.5
            self.out[-1].weight.mul_(0.05)
            self.out[-1].bias.copy_(torch.tensor([0, 0, 0, 0, 2.0, -3.0, -3.0, -3.0]))
        # constants kept on the device: making them from lists in every step costs a copy that waits for the GPU
        self.register_buffer("c_along", torch.tensor(ALONG) * STEP, persistent=False)
        self.register_buffer("c_offs", torch.tensor(OFFS), persistent=False)
        self.register_buffer("c_bound", torch.tensor(BOUND), persistent=False)

    @classmethod
    def of_args(cls, args):
        assert sorted(args) == sorted(ARGS), f"road head args {sorted(args)}: {sorted(ARGS)}"
        return cls(**args)

    def pixel_params(self):
        return [p for m in (self.fuse, self.maps, self.feat) for p in m.parameters()]

    def tracker_params(self):
        return [p for m in (self.meas, self.gru, self.out) for p in m.parameters()]

    def forward(self, P):
        """the pyramid's outputs -> (maps (B, OUT, 100, 100), features (B, nf, 100, 100)), both float32"""
        w = self.channels[1.0]
        level = {1.0: lambda: P["feat1"], 2.0: lambda: P["feat2"][:, : 2 * w], 4.0: lambda: P["feat4"]}      # feat2: the 2 m decoder level first
        f = [level[v]() for v in self.levels]
        size = f[0].shape[-2:]
        f = [t if t.shape[-2:] == size else F.interpolate(t, size=size, mode="bilinear", align_corners=False) for t in f]
        h = self.fuse(torch.cat(f, 1))[..., : P["feat1"].shape[-2], : P["feat1"].shape[-1]]
        return self.maps(h).float(), self.feat(h).float()

    def sampled(self, maps, feat):
        """the maps a step reads, made once for a frame (a step does not change them): (B, 4 + BINS + nf, 100, 100)"""
        return torch.cat([maps[:, ON : ON + 1].sigmoid(), maps[:, OFF], maps[:, FORK : FORK + 1].sigmoid(), maps[:, DIR].sigmoid(), feat], 1)

    def step(self, maps, feat, frame, pts, th, kappa, mem, intent, layout=None, pm=None):
        """one step of N traces: frame (N,) the batch frame of each, pts (N, 3, 2) its last three points, th (N,) the direction of its last segment, kappa
        (N,) its change, mem (N, hidden), intent (N,); layout = `slots(frame, B)` where known beforehand; pm = `sampled(maps, feat)` where made beforehand (then
        maps and feat may be None) -> dict(new, last, prev (N, 2) the corrected points, th, kappa, mem, on (N,) logit the way goes on, branch (N, 3) logits
        left / straight / right)"""
        N = len(th)
        thp = th + kappa
        d = unit(thp)
        pred = pts[:, 2] + STEP * d
        q = pred[:, None, None] + self.c_along[None, :, None, None] * d[:, None, None] + self.c_offs[None, None, :, None] * normal(d)[:, None, None]
        if pm is None:
            pm = self.sampled(maps, feat)
        B = pm.shape[0]
        slot, most = layout if layout is not None else slots(frame, B)
        grid = q.new_zeros(B, most, len(ALONG), len(OFFS), 2).index_put((frame, slot), q)
        v = sample(pm, grid)[frame, slot]                    # (N, along, offs, channels)
        nrm = normal(d)
        off = torch.stack([(v[..., 1:3] * d[:, None, None]).sum(-1), (v[..., 1:3] * nrm[:, None, None]).sum(-1)], -1)
        # the direction bins turned so that bin 0 is the predicted heading (circular, between two bins)
        shift = (thp / (2 * math.pi) * BINS)[:, None] + torch.arange(BINS, device=d.device)[None]
        low = torch.floor(shift)
        w = (shift - low)[:, None, None]
        low = (low.long() % BINS)[:, None, None].expand(-1, len(ALONG), len(OFFS), -1)
        bins = v[..., 4 : 4 + BINS]
        turned = (1 - w) * bins.gather(-1, low) + w * bins.gather(-1, (low + 1) % BINS)
        z = torch.cat([v[..., :1], off, v[..., 3:4], turned, v[..., 4 + BINS :]], -1)
        z = self.meas(z.reshape(N, -1))
        want = (intent[:, None] == torch.arange(3, device=intent.device)).to(z.dtype)
        mem = self.gru(torch.cat([z, want, kappa[:, None]], 1), mem)
        o = self.out(torch.cat([z, mem], 1))
        c = torch.tanh(o[:, :4]) * self.c_bound
        thn = thp + c[:, 1]
        new = pts[:, 2] + STEP * unit(thn) + c[:, 0:1] * normal(unit(thn))
        last = pts[:, 2] + c[:, 2:3] * normal(unit(th))
        prev = pts[:, 1] + c[:, 3:4] * normal(unit(th))
        seg = new - last
        th2 = torch.atan2(seg[:, 1], seg[:, 0])
        s1 = last - prev
        kappa2 = wrap(th2 - torch.atan2(s1[:, 1], s1[:, 0])).clamp(-0.5, 0.5)
        return dict(new=new, last=last, prev=prev, th=th2, kappa=kappa2, mem=mem, on=o[:, 4], branch=o[:, 5:8])


def _selftest():
    from lane_center.net.model.pyramid import PyramidHead

    torch.manual_seed(0)
    pyr = PyramidHead(width=16, f05=16)
    P = {k: v.detach() for k, v in pyr(torch.randn(2, 42, 200, 200)).items()}
    for levels in ((4.0,), (2.0, 4.0), (1.0, 2.0, 4.0)):
        head = RoadHead(levels, width=32, hidden=24, pyramid_width=16)
        maps, feat = head(P)
        assert maps.shape == (2, OUT, 100, 100) and feat.shape == (2, 16, 100, 100), (maps.shape, feat.shape)
        frame = torch.tensor([0, 0, 1])
        th = torch.zeros(3)
        pts = torch.zeros(3, 3, 2)
        o = head.step(maps, feat, frame, pts, th, th, torch.randn(3, 24), torch.ones(3, dtype=torch.long))
        assert all((o["new"] - pts[:, 2]).norm(dim=1) < STEP + BOUND[0] + 1e-3), "a step stays within its bounds"
        (maps.square().mean() + o["new"].square().mean() + o["on"].mean() + o["branch"].mean()).backward()
        dead = [n for n, p in head.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
        assert not dead, (levels, dead)
        again = RoadHead.of_args(head.args)
        again.load_state_dict(head.state_dict())
        print("levels", levels, "params", sum(p.numel() for p in head.parameters()))
    # the head reads only its levels: with 4 m alone, a change of the finer levels changes nothing
    head = RoadHead((4.0,), width=32, hidden=24, pyramid_width=16).eval()
    Q = dict(P, feat1=P["feat1"] + 1.0, feat2=P["feat2"] + 1.0)
    assert torch.equal(head(P)[0], head(Q)[0]) and not torch.equal(head(P)[0], head(dict(P, feat4=P["feat4"] + 1.0))[0])
    print("road selftest ok")


if __name__ == "__main__":
    _selftest()
