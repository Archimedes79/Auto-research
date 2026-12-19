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
THE TOKEN READ (`read`, off by default; PLAN_token_tracer.md): a step also reads the lane head's node tokens by attention, near and far (READ below), and then
says as well whether another lane merges here and where the fork and the merge lie along the way. A head that LANDS (`land`) says instead how far the step
goes (STEP +- SBOUND): its control point is put ON the fork, the merge or the end of the way, and what it says of the point (goes on, the branches, a merge) is
the class of that point.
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
# THE TOKEN READ (PLAN_token_tracer.md; off unless a head's args hold `read`: the head is then the one of before, parameter for parameter). A step also reads the
# lane head's node tokens by attention, near ones for the place and far ones for what comes (the exits of a crossing): per head a softmax over ALL tokens of the
# frame and a none slot, its logit = content + a window in the trace's own frame + log(existence). Nothing is selected: a token far outside a window or with
# no existence only weighs little. With two reads the second one looks again from the corrected point, with the same weights (the first point is an address:
# no gradient through it; it has its own loss, `loss_road`). The step then also says whether another lane merges here and where the fork and the merge lie
# along the way (within JBOUND of the control point).
# A head that LANDS: a step with a fixed stride passes a fork up to STEP / 2 beside its control point and reports it as an offset, which the read-out then puts
# on the spline by a rule. A landing step says its stride instead, so the control point itself is the fork, the merge or the end (`loss_road.landing` is
# the schedule it is trained on), and the read-out's marks are control points.
READ = ("tok_d", "reads", "maps", "land")                     # the width of a node token, 1 or 2 reads a step, whether the pixel maps are read too, whether the step lands
R_D, R_HEADS, R_DV, R_OUT, FLAGS = 32, 4, 32, 96, 8          # key width, heads, value width, the width a read gives the step; the flags of a node token
# per head at the start (all learned): the window's centre ahead of the read point (m), its scale along and across (m), the weight of a token heading the same way
WINDOW = ((0.0, 3.0, 1.5, 1.0), (6.0, 6.0, 3.0, 1.0), (20.0, 12.0, 8.0, 0.5), (30.0, 20.0, 20.0, 0.0))
JBOUND = STEP / 2                                            # m along the way from a control point to the split or merge it reports
SBOUND = 2.0                                                 # m: a landing step goes STEP +- SBOUND (1 to 5 m)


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


# A step's N rows are spread onto a (frames, most rows of a frame) grid for every product with a frame's maps or tokens, and gathered back. slot None says
# the rows ARE that grid, frame by frame and every frame with its `most` rows (the training roll-out of a batch whose frames all have their paths: 9 of 10
# batches): then both are views of what the index gives, without its kernels (an indexed write or read is several launches, 20 us each on the host). The
# values are the same bit for bit on the CPU (`test_jlive_tracer.test_the_rows_as_the_grid`: the loss); the gradients agree to rounding, for every kind of
# head (measured 1e-7 of the largest entry, in one process and not in the next; 3e-16 in float64; either form twice in one process gives the same bits. The
# cause was not found). On a GPU the backward of the map sampling sums in no fixed order, so two runs of EITHER form differ in the last digits (measured:
# 8e-5 of the largest gradient entry, the same between the two forms).
def spread(x, frame, slot, B, most):
    """rows x (N, ...) -> (B, most, ...): each row at its frame and slot, zeros where a frame has fewer rows"""
    if slot is None:
        return x.reshape(B, most, *x.shape[1:])
    return x.new_zeros(B, most, *x.shape[1:]).index_put((frame, slot), x)


def rows(y, frame, slot):
    """the rows of `spread` back: y (B, most, ...) -> (N, ...)"""
    return y.flatten(0, 1) if slot is None else y[frame, slot]


def _conv(i, o):
    return [nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.GroupNorm(8, o), nn.ReLU(inplace=True)]


class RoadHead(nn.Module):
    def __init__(self, levels=(4.0,), width=96, nf=16, hidden=192, pyramid_width=48, read=None):
        super().__init__()
        self.levels = tuple(float(v) for v in levels)
        assert self.levels and list(self.levels) == sorted(set(self.levels)) and set(self.levels) <= set(LEVELS), f"levels {levels}: some of {LEVELS}, rising"
        self.args = dict(levels=list(self.levels), width=width, nf=nf, hidden=hidden, pyramid_width=pyramid_width)
        assert read is None or (sorted(read) == sorted(READ) and read["reads"] in (1, 2) and int(read["tok_d"]) > 0), f"read {read}: None or a dict of {READ}, reads 1 or 2"
        self.read = None if read is None else dict(tok_d=int(read["tok_d"]), reads=int(read["reads"]), maps=bool(read["maps"]), land=bool(read["land"]))
        if self.read is not None:                                 # a head without the read keeps the args of before it
            self.args["read"] = dict(self.read)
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
        if self.read is None:
            self.gru = nn.GRUCell(224 + 4, hidden)
            self.out = nn.Sequential(nn.Linear(224 + hidden, 160), nn.ReLU(), nn.Linear(160, 8))
        else:
            if not self.read["maps"]:                             # the tokens alone: no measurement of the pixel maps, a learned constant in its place
                self.meas = None
                self.z0 = nn.Parameter(torch.zeros(224))
            self.tok_in = nn.Sequential(nn.Linear(self.read["tok_d"] + 1 + FLAGS, R_OUT), nn.LayerNorm(R_OUT), nn.ReLU())   # a token: its node token, existence, flags
            self.tok_k = nn.Linear(R_OUT, R_D)                    # one key per token; every head asks with a query of its own
            self.tok_v = nn.Linear(R_OUT, R_DV)
            self.query = nn.Linear(224 + hidden, R_HEADS * R_D)
            self.none = nn.Parameter(torch.zeros(R_HEADS))        # the logit of the none slot of every head
            w = torch.tensor(WINDOW)
            self.window = nn.Parameter(torch.stack([w[:, 0], w[:, 1].log(), w[:, 2].log(), w[:, 3]], 1))   # (heads, 4): centre, log scale along, log scale across, same-way weight
            self.read_in = nn.Sequential(nn.Linear(R_HEADS * (R_DV + FLAGS + 5), R_OUT), nn.ReLU())
            self.register_buffer("c_place", torch.tensor([1 / 16.0, 1 / 8.0, 1.0, 1.0]), persistent=False)
            self.gru = nn.GRUCell(224 + 4 + R_OUT, hidden)
            # + merges here (logit), then the fork and the merge along the way; of a head that lands: + merges here, the stride, and one output it does not
            # read (the layer is as wide as a fixed-stride head's: at one seed the two start from the same weights, drawn in the same order)
            self.out = nn.Sequential(nn.Linear(224 + hidden + R_OUT, 160), nn.ReLU(), nn.Linear(160, 11))
        self.hidden = hidden
        with torch.no_grad():
            nn.init.normal_(self.maps[-1].weight, std=0.01)
            self.maps[-1].bias.zero_()
            self.maps[-1].bias[ON] = -2.0
            self.maps[-1].bias[DIR] = -2.0
            self.maps[-1].bias[ENTRY:] = -4.5
            self.out[-1].weight.mul_(0.05)
            self.out[-1].bias.copy_(torch.tensor([0, 0, 0, 0, 2.0, -3.0, -3.0, -3.0] + ([] if self.read is None else [-3.0, 0, 0])))
        # constants kept on the device: making them from lists in every step costs a copy that waits for the GPU
        self.register_buffer("c_along", torch.tensor(ALONG) * STEP, persistent=False)
        self.register_buffer("c_offs", torch.tensor(OFFS), persistent=False)
        self.register_buffer("c_bound", torch.tensor(BOUND), persistent=False)

    @classmethod
    def of_args(cls, args):
        assert sorted(k for k in args if k != "read") == sorted(ARGS), f"road head args {sorted(args)}: {sorted(ARGS)}, and `read` for a head that reads the tokens"
        return cls(**args)

    def pixel_params(self):
        return [p for m in (self.fuse, self.maps, self.feat) for p in m.parameters()]

    def tracker_params(self):
        own = {id(p) for p in self.pixel_params()}
        return [p for p in self.parameters() if id(p) not in own]

    def token_cache(self, tk):
        """the node tokens as a step reads them, made once for a frame (`LaneNet.tokens`: tok (B, K, tok_d), e (B, K) logits, flags (B, K, FLAGS) logits, pos,
        dirv (B, K, 2)) -> dict(kt (B, R_D + 1, K) the keys, their last row log(existence + 1e-3); val (B, K, R_DV + FLAGS) what a read brings back of a
        token: its content and its flag probabilities; geo (B, K, 4) its place and heading; wb (5, heads), wc (heads) the windows as weights of (along,
        across, cos, along^2, across^2) and a constant). Everything a step needs of the tokens that does not depend on the trace: a step is a few kernels.
        The node token keeps its graph: the tracker's loss reaches the node head and the pyramid through it. What the node head ANSWERS is read as it is, without
        a gradient: the places (addresses; R14: no term besides the curve loss moves a node), and the existence and the flags (their ground truth has no node
        inside a crossing, where a trace runs on: a gradient from the trace would raise nodes there that the lane graph counts as false)"""
        e, flags = tk["e"].float().detach().sigmoid(), tk["flags"].float().detach().sigmoid()
        c = self.tok_in(torch.cat([tk["tok"].float(), e[..., None], flags], -1))
        kt = torch.cat([self.tok_k(c) / math.sqrt(R_D), torch.log(e + 1e-3)[..., None]], -1).transpose(1, 2)
        w = self.window
        centre, ia2, ic2 = w[:, 0], torch.exp(-2 * w[:, 1]), torch.exp(-2 * w[:, 2])
        # -(along - centre)^2 / (2 sa^2) - across^2 / (2 sc^2) + same * cos, as a sum over (along, across, cos, along^2, across^2) and a constant
        wb = torch.stack([centre * ia2, torch.zeros_like(centre), w[:, 3], -0.5 * ia2, -0.5 * ic2], 0)
        return dict(kt=kt.contiguous(), val=torch.cat([self.tok_v(c), flags], -1), geo=torch.cat([tk["pos"].float(), tk["dirv"].float()], -1).detach(),
                    wb=wb, wc=-0.5 * centre**2 * ia2)

    def attend(self, zq, ref, th, frame, layout, T, at=None):
        """the weights of one read: N traces at the points ref (N, 2) heading th (N,), zq (N, 224 + hidden) what each knows, the tokens T (`token_cache`) ->
        (a (N, heads, K) the share of every token of the trace's frame in every head, the rest of 1 is the none slot's; geo (N, K, 4) where each token
        lies in the trace's frame: m along, m across, the cosine and the sine of its heading against the trace's). at = T["geo"][frame] where made
        already (the two reads of a step read the same rows)"""
        N, (slot, most) = len(th), layout
        B, _, K = T["kt"].shape
        co, si = torch.cos(th), torch.sin(th)
        zero = torch.zeros_like(co)
        # one turn for a place and for a heading: (x, y, dx, dy) @ turn = (along, across, cos, sin)
        turn = torch.stack([co, -si, zero, zero, si, co, zero, zero, zero, zero, co, -si, zero, zero, si, co], 1).view(N, 4, 4)
        geo = torch.bmm((T["geo"][frame] if at is None else at) - torch.cat([ref, torch.zeros_like(ref)], 1)[:, None], turn)
        bias = (torch.cat([geo[..., :3], geo[..., :2] ** 2], -1) @ T["wb"] + T["wc"]).transpose(1, 2)           # (N, heads, K): the window of every head
        q = torch.cat([self.query(zq).view(N, R_HEADS, R_D), co.new_ones(N, R_HEADS, 1)], -1)                    # (the 1 takes the keys' row of the existence)
        Q = spread(q, frame, slot, B, most).view(B, most * R_HEADS, R_D + 1)
        content = rows(torch.bmm(Q, T["kt"]).view(B, most, R_HEADS, K), frame, slot)
        logit = torch.cat([content + bias, self.none[None, :, None].expand(N, -1, -1)], -1)
        return logit.softmax(-1)[..., :K], geo                                                      # the none slot takes its share and gives nothing

    def _read(self, zq, ref, th, frame, layout, T, at=None):
        """one read of the tokens: `attend` -> (N, R_OUT): per head the attended content and flags, where the attended tokens lie in the trace's frame (along,
        across, heading), and the share that did not go to the none slot"""
        N, (slot, most) = len(th), layout
        B, _, K = T["kt"].shape
        a, geo = self.attend(zq, ref, th, frame, layout, T, at)
        A = spread(a, frame, slot, B, most).view(B, most * R_HEADS, K)
        val = rows(torch.bmm(A, T["val"]).view(B, most, R_HEADS, -1), frame, slot)
        place = torch.bmm(a, geo * self.c_place)
        return self.read_in(torch.cat([val, place, a.sum(-1, keepdim=True)], -1).reshape(N, -1))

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

    def step(self, maps, feat, frame, pts, th, kappa, mem, intent, layout=None, pm=None, tok=None):
        """one step of N traces: frame (N,) the batch frame of each, pts (N, 3, 2) its last three points, th (N,) the direction of its last segment, kappa
        (N,) its change, mem (N, hidden), intent (N,); layout = `slots(frame, B)` where known beforehand ((None, most): the rows are the grid, `spread`); pm = `sampled(maps, feat)` where made beforehand (then
        maps and feat may be None) -> dict(new, last, prev (N, 2) the corrected points, th, kappa, mem, on (N,) logit the way goes on, branch (N, 3) logits
        left / straight / right). A head that reads the tokens (`read`) needs tok = `token_cache` and adds: merge (N,) logit another lane merges here,
        fork_at, merge_at (N,) m along the way from the new point to the fork and to the merge, first (N, 2) the new point after the first of two reads (None
        with one). A head that lands: stride (N,) how far the new point lies ahead of the last one (m, within STEP +- SBOUND); the fork, the merge and the
        end are the new point itself (fork_at, merge_at 0)"""
        if self.read is not None:
            return self._step_read(maps, feat, frame, pts, th, kappa, mem, intent, layout, pm, tok)
        N = len(th)
        thp = th + kappa
        z, _ = self._measure(maps, feat, frame, pts, thp, layout, pm)
        want = (intent[:, None] == torch.arange(3, device=intent.device)).to(z.dtype)
        mem = self.gru(torch.cat([z, want, kappa[:, None]], 1), mem)
        o = self.out(torch.cat([z, mem], 1))
        return self._moved(o, pts, th, thp, mem)

    def _moved(self, o, pts, th, thp, mem, go=STEP):
        """the step's output o (N, 8 or more) -> the corrected points and the state of the next step; go: how far the new point lies ahead (m; (N, 1) of a
        head that lands)"""
        c = torch.tanh(o[:, :4]) * self.c_bound
        thn = thp + c[:, 1]
        new = pts[:, 2] + go * unit(thn) + c[:, 0:1] * normal(unit(thn))
        last = pts[:, 2] + c[:, 2:3] * normal(unit(th))
        prev = pts[:, 1] + c[:, 3:4] * normal(unit(th))
        seg = new - last
        th2 = torch.atan2(seg[:, 1], seg[:, 0])
        s1 = last - prev
        kappa2 = wrap(th2 - torch.atan2(s1[:, 1], s1[:, 0])).clamp(-0.5, 0.5)
        return dict(new=new, last=last, prev=prev, th=th2, kappa=kappa2, mem=mem, on=o[:, 4], branch=o[:, 5:8])

    def _step_read(self, maps, feat, frame, pts, th, kappa, mem, intent, layout, pm, tok):
        """`step` of a head that reads the tokens: measure the maps once (where it reads them), then per read: attend to the tokens from where the step
        stands (first the predicted point, then the corrected one), update the memory, say the output"""
        assert tok is not None, "a head that reads the tokens steps with tok = `token_cache`"
        N = len(th)
        thp = th + kappa
        if self.meas is not None:
            z, layout = self._measure(maps, feat, frame, pts, thp, layout, pm)
        else:
            z = self.z0[None].expand(N, -1)
            layout = layout if layout is not None else slots(frame, tok["kt"].shape[0])
        want = (intent[:, None] == torch.arange(3, device=intent.device)).to(z.dtype)
        ref, ang, first, land = pts[:, 2] + STEP * unit(thp), thp, None, self.read["land"]
        at = tok["geo"][frame]                                    # every trace's tokens: the same rows for both reads
        for k in range(self.read["reads"]):
            r = self._read(torch.cat([z, mem], 1), ref, ang, frame, layout, tok, at)
            mem = self.gru(torch.cat([z, want, kappa[:, None], r], 1), mem)
            o = self.out(torch.cat([z, mem, r], 1))
            go = STEP + torch.tanh(o[:, 9:10]) * SBOUND if land else STEP      # a head that lands says how far the step goes
            if k + 1 < self.read["reads"]:                        # the point of this read: where the next one looks from (an address), with a loss of its own
                c = torch.tanh(o[:, :2]) * self.c_bound[:2]
                ang = thp + c[:, 1]
                first = pts[:, 2] + go * unit(ang) + c[:, 0:1] * normal(unit(ang))
                ref, ang = first.detach(), ang.detach()
        out = dict(self._moved(o, pts, th, thp, mem, go), merge=o[:, 8], first=first)
        if land:                                                  # the fork, the merge and the end are the new point itself
            zero = torch.zeros_like(o[:, 8])
            return dict(out, fork_at=zero, merge_at=zero, stride=go[:, 0])
        return dict(out, fork_at=torch.tanh(o[:, 9]) * JBOUND, merge_at=torch.tanh(o[:, 10]) * JBOUND)

    def _measure(self, maps, feat, frame, pts, thp, layout, pm):
        """what a step measures of the pixel maps across its predicted way -> ((N, 224), the layout)"""
        N = len(thp)
        d = unit(thp)
        pred = pts[:, 2] + STEP * d
        q = pred[:, None, None] + self.c_along[None, :, None, None] * d[:, None, None] + self.c_offs[None, None, :, None] * normal(d)[:, None, None]
        if pm is None:
            pm = self.sampled(maps, feat)
        B = pm.shape[0]
        slot, most = layout if layout is not None else slots(frame, B)
        v = rows(sample(pm, spread(q, frame, slot, B, most)), frame, slot)        # (N, along, offs, channels)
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
        return self.meas(z.reshape(N, -1)), (slot, most)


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
