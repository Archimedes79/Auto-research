"""The 4 m context of the lane tokens and the road tokens (the owner's sketch of 2026-12-01, D200; plan: PLAN_road_tokens.md). Default off: a network without
`Context` is the champion bit for bit.

    ctx = Context(mode="road", rounds=1, seed=None)  # mode "attn": blocks 5 + 6; "road": 5 + 6 + 7 and the road tokens 12 - 14; seed: the start weights of each part from its own state
    P2, road = ctx(P)                               # P = the pyramid's outputs; P2 = P with feat2 + the context; road = None | dict(tok, out)
    road["tok"]  (B, 625, 64)                       # the road tokens, the keys / values of the lane head's cross-attention (`RoadFuse`, block 15)
    road["out"]  dict of the cell grid (B, ., 25, 25): exist, dir (16), flags (3: fork, merge, crossing), off (m), succ (8: `road_cells.NEIGH`)

Blocks (numbers of the sketch, redrawn in temp/road_dir_2026-12-01/graph/sketch_v2.png):
  5  `ContextAttn`: the 4 m decoder level (feat4, 144 ch, 25 x 25 cells) -> d = 64 -> `rounds` pre-norm self-attention rounds over the 625 cells (every cell sees the
     whole map; a learned bias per relative offset of two cells)
  6  `MapFuse`: [feat2, the context of the 4 m cell above] -> two convolutions -> a ZERO-initialised projection, added to feat2 before the node head
  7  the same `MapFuse` with the road token of the 4 m cell above as a third input (mode "road"): the lane token's own features see the road token directly above it
  12 `RoadTokens`: an embedding of the context per cell with the heads exist / direction bits / flags / offset (the road loss `loss_context`)
  13 one more self-attention round over the road tokens
  14 the connection estimate: per cell and neighbour (`road_cells.NEIGH`) a logit that a way goes on from the cell into that neighbour
  15 `RoadFuse` (this module), used by the lane head as `jtoken.JTokenHead.rfuse`
Zero-initialisation: every branch that adds to an existing tensor ends in ONE zero-initialised projection (weight and bias); nothing else starts at 0 (a zero gate in
series with a zero layer would get no gradient on either). With the projections at 0 the lane output equals the champion's bit for bit (`net/tests/test_road_tokens.py`).
Axes as the pyramid: rows = x (right), columns = y (forward), 4 m cells, origin -50 m. Self-test: python -P -m lane_center.net.model.context"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lane_center.net.prep import road_cells as RC

GRID, CELL, HALF = 25, 4.0, 50.0                               # cells per side, their side (m), the window |x|, |y| <= HALF
N = GRID * GRID
D = 64                                                         # the width of the context and road tokens
NDIR, NFLAG, NNEI = 16, 3, len(RC.NEIGH)
ARGS = ("mode", "rounds", "c4", "c2", "d", "heads")


def cell_centres(device="cpu"):
    """(625, 2) the centres of the 4 m cells in metres, cell i = ix * 25 + iy (rows = x, columns = y)"""
    c = -HALF + (torch.arange(GRID, device=device, dtype=torch.float32) + 0.5) * CELL
    return torch.stack([c.view(GRID, 1).expand(GRID, GRID), c.view(1, GRID).expand(GRID, GRID)], -1).reshape(N, 2)


def fourier(pos, bands=4):
    """(..., 2) m -> (..., 4 bands) sin / cos of pos / HALF at `bands` octaves"""
    k = math.pi * 2.0 ** torch.arange(bands, device=pos.device, dtype=pos.dtype)
    x = pos[..., None] / HALF * k
    return torch.cat([x.sin(), x.cos()], -1).flatten(-2)


class RelBias(nn.Module):
    """a learned attention bias per head for the relative offset (dx, dy) of two cells of the 25 x 25 grid: (heads, 625, 625)"""

    def __init__(self, heads):
        super().__init__()
        i = torch.arange(N)
        ix, iy = i // GRID, i % GRID
        rel = (ix[:, None] - ix[None] + GRID - 1) * (2 * GRID - 1) + (iy[:, None] - iy[None] + GRID - 1)
        self.register_buffer("rel", rel, persistent=False)
        self.table = nn.Parameter(torch.zeros(heads, (2 * GRID - 1) ** 2))

    def forward(self):
        return self.table[:, self.rel]


class CellSelf(nn.Module):
    """one pre-norm self-attention round over the 625 cells (every cell attends to every cell) with the relative-offset bias, then a feed-forward"""

    def __init__(self, d=D, heads=4, ffn=128):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.bias = RelBias(heads)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))

    def forward(self, x):
        B, n, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, n, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = ((q @ k.transpose(-1, -2)).float() / math.sqrt(self.dh) + self.bias().float()[None]).softmax(-1)
        x = x + self.o((a.to(v.dtype) @ v).transpose(1, 2).reshape(B, n, -1))
        return x + self.ffn(self.ln2(x))


class ContextAttn(nn.Module):
    """block 5: feat4 (B, c4, 25, 25) -> (B, 625, d), `rounds` self-attention rounds (also the cell context of the road nodes, `road_nodes.RoadNodes`)"""

    def __init__(self, c4=144, d=D, rounds=1, heads=4, ffn=128):
        super().__init__()
        assert 1 <= rounds <= 2, f"rounds {rounds}: the owner asked for one round, at most two"
        self.proj, self.pos, self.ln = nn.Linear(c4, d), nn.Linear(16, d, bias=False), nn.LayerNorm(d)
        self.rounds = nn.ModuleList([CellSelf(d, heads, ffn) for _ in range(rounds)])
        self.register_buffer("centres", cell_centres(), persistent=False)

    def forward(self, f4):
        x = self.ln(self.proj(f4.flatten(2).transpose(1, 2)) + self.pos(fourier(self.centres)))
        for r in self.rounds:
            x = r(x)
        return x


def shifted(t, dix, diy):
    """t (B, C, 25, 25) -> the map of the neighbour (ix + dix, iy + diy) of every cell, zeros outside the window"""
    p = F.pad(t, (1, 1, 1, 1))
    return p[:, :, 1 + dix:1 + dix + GRID, 1 + diy:1 + diy + GRID]


class RoadTokens(nn.Module):
    """blocks 12 - 14: the road token of every 4 m cell, its heads, a self-attention round over the road tokens and the connection estimate.
    forward(ctx4 (B, 625, d)) -> (the road tokens (B, 625, d) after block 13, dict of the cell grid: exist, dir, flags, off, succ)"""

    def __init__(self, d=D, heads=4):
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.read = nn.Linear(d, 1 + NDIR + NFLAG + 2)                       # block 12: exist, direction bits, flags, offset
        self.sa = CellSelf(d, heads)                                         # block 13
        self.nb_i, self.nb_j, self.nb_k, self.nb_o = nn.Linear(d, 32), nn.Linear(d, 32, bias=False), nn.Embedding(NNEI, 32), nn.Linear(32, 1)   # block 14
        with torch.no_grad():
            self.read.bias.zero_()
            self.read.bias[0] = -2.0                                         # most cells hold no road

    def forward(self, ctx4):
        B = ctx4.shape[0]
        r0 = ctx4 + self.embed(ctx4)                                         # block 12: the road tokens
        h = self.read(r0).float()
        grid = lambda t: t.transpose(1, 2).reshape(B, -1, GRID, GRID)        # noqa: E731
        r = self.sa(r0)                                                      # block 13
        pi, pj = self.nb_i(r), grid(self.nb_j(r))                            # block 14: a pair's logit from the cell, its neighbour and the neighbour's direction
        succ = torch.stack([self.nb_o(F.gelu(pi + shifted(pj, *d).flatten(2).transpose(1, 2) + self.nb_k.weight[k])).squeeze(-1) for k, d in enumerate(RC.NEIGH)], 1)
        out = dict(exist=grid(h[..., :1])[:, 0], dir=grid(h[..., 1:1 + NDIR]), flags=grid(h[..., 1 + NDIR:1 + NDIR + NFLAG]),
                   off=2.0 * torch.tanh(grid(h[..., 1 + NDIR + NFLAG:])), succ=succ.float().reshape(B, NNEI, GRID, GRID))
        return r, out


def up2(t):
    """a 4 m grid (B, C, 25, 25) -> the 2 m grid (B, C, 50, 50): every 2 m cell takes the value of the 4 m cell above it (nearest, the same -50 m origin)"""
    return t.repeat_interleave(2, 2).repeat_interleave(2, 3)


class MapFuse(nn.Module):
    """blocks 6 and 7: feat2 (B, c2, 50, 50) + a zero-initialised projection of two convolutions on [feat2, the context of the 4 m cell above (nearest, 25 -> 50),
    with `road` the road token of that cell]"""

    def __init__(self, c2=144, d=D, road=False, hid=96):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c2 + d + (d if road else 0), hid, 1), nn.GroupNorm(8, hid), nn.GELU(),
                                  nn.Conv2d(hid, hid, 3, padding=1), nn.GroupNorm(8, hid), nn.GELU())
        self.out = nn.Conv2d(hid, c2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.track, self.last = False, None                                  # E463: with `track` the sizes of the last forward's delta, read on logged steps (`fuse_delta` = delta over feat2)

    def forward(self, feat2, ctx_grid, road_grid=None):
        x = [feat2, up2(ctx_grid).to(feat2.dtype)] + ([up2(road_grid).to(feat2.dtype)] if road_grid is not None else [])
        delta = self.out(self.body(torch.cat(x, 1)))
        if self.track:
            self.last = dict(delta_norm=delta.detach().float().norm(), x_norm=feat2.detach().float().norm())
        return feat2 + delta


class Context(nn.Module):
    """the context module (module docstring): `args` (ARGS) rebuild it (`of_args`), the checkpoint keys are `ctx_state` and `ctx_args`"""

    def __init__(self, mode="road", rounds=1, c4=144, c2=144, d=D, heads=4, seed=None):
        super().__init__()
        assert mode in ("attn", "road"), f"mode {mode!r}: attn (blocks 5 + 6) or road (all)"
        self.mode, self.d = mode, d
        self.args = dict(mode=mode, rounds=rounds, c4=c4, c2=c2, d=d, heads=heads)
        # with `seed` every part draws its start weights from a generator state of its own: the self-attention of the arm `ctx` and of the arms `roadnosup` / `road` start equal
        seeded = (lambda k: torch.manual_seed(seed + k)) if seed is not None else (lambda k: None)
        seeded(1)
        self.attn = ContextAttn(c4, d, rounds, heads)
        seeded(2)
        self.road = RoadTokens(d, heads) if mode == "road" else None
        seeded(3)
        self.fuse = MapFuse(c2, d, road=mode == "road")

    @classmethod
    def of_args(cls, args):
        return cls(**{k: args[k] for k in ARGS})

    def forward(self, P):
        f4 = P["feat4"]
        B = f4.shape[0]
        ctx4 = self.attn(f4)
        grid = lambda t: t.transpose(1, 2).reshape(B, self.d, GRID, GRID)    # noqa: E731
        road = None
        if self.road is not None:
            r, out = self.road(ctx4)
            road = dict(tok=r, out=out)
        feat2 = self.fuse(P["feat2"], grid(ctx4), grid(road["tok"]) if road is not None else None)
        return dict(P, feat2=feat2), road

    def road_only(self, P):
        """blocks 5 and 12 - 14 without the map fusion (phase R trains these alone) -> (road tokens (B, 625, d), the cell grid outputs)"""
        assert self.road is not None, "mode attn has no road tokens"
        return self.road(self.attn(P["feat4"]))

    def zero_projections(self):
        """the tensors that start at 0 here (the lane head's `rfuse.o` is the other one)"""
        return [("fuse.out.weight", self.fuse.out.weight), ("fuse.out.bias", self.fuse.out.bias)]

    def reads_road_loss_only(self):
        """the tensors that the road loss reaches and the lane loss does not (the named gap of PLAN_road_tokens.md section 1: block 12's heads and block 14's wiring)"""
        if self.road is None:
            return []
        mods = (self.road.read, self.road.nb_i, self.road.nb_j, self.road.nb_k, self.road.nb_o)
        return [f"road.{n}.{p}" for n, m in zip(("read", "nb_i", "nb_j", "nb_k", "nb_o"), mods) for p, _ in m.named_parameters()]


class RoadFuse(nn.Module):
    """block 15, a layer of the lane head (`jtoken.JTokenHead.rfuse`): the K lane tokens are the queries, the 625 road tokens (+ a Fourier code of their cell centre)
    the keys and values; the attention logit of a pair is q.k / sqrt(dh) + a geometry term per head, a Gaussian window of the road cell's place in the lane token's frame
    (along its heading: centre mu_h, width sa_h; across: width sc_h; all learned, started at 0 - 18 m ahead so that the heads look at different distances), and the output
    goes through ONE zero-initialised projection, added to the lane tokens. forward(x (B, K, d), pos (B, K, 2) m, dirv (B, K, 2), rtok (B, 625, d)) -> (B, K, d).
    `last` (set when `track`): the diagnostics 'engaged or not' of the card: the norm of the output against the token's, the mean of the largest attention weight"""

    def __init__(self, d=D, heads=4):
        super().__init__()
        assert d % heads == 0 and heads <= 4, (d, heads)
        self.h, self.dh = heads, d // heads
        self.lnq, self.lnk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d, bias=False), nn.Linear(d, d)       # a key bias is the same for every key: the softmax ignores it
        self.kpos = nn.Linear(16, d, bias=False)
        self.mu = nn.Parameter(torch.tensor([0.0, 6.0, 12.0, 18.0])[:heads])
        self.log_sa = nn.Parameter(torch.log(torch.tensor([6.0, 8.0, 10.0, 14.0])[:heads]))
        self.log_sc = nn.Parameter(torch.log(torch.tensor([6.0, 6.0, 8.0, 8.0])[:heads]))
        self.o = nn.Linear(d, d)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)
        self.register_buffer("centres", cell_centres(), persistent=False)
        self.track, self.last = False, None

    def forward(self, x, pos, dirv, rtok):
        B, K, d = x.shape
        q = self.q(self.lnq(x)).view(B, K, self.h, self.dh).transpose(1, 2)
        kv = self.lnk(rtok)
        k = self.k(kv + self.kpos(fourier(self.centres))).view(B, N, self.h, self.dh).transpose(1, 2)
        v = self.v(kv).view(B, N, self.h, self.dh).transpose(1, 2)
        rel = self.centres[None, None] - pos.float()[:, :, None]                                   # (B, K, 625, 2) from the token to the cell
        d_ = dirv.float()[:, :, None]
        along = (rel * d_).sum(-1)
        across = rel[..., 1] * d_[..., 0] - rel[..., 0] * d_[..., 1]
        geo = -0.5 * (((along[..., None] - self.mu) / self.log_sa.exp()) ** 2 + (across[..., None] / self.log_sc.exp()) ** 2)       # (B, K, 625, h)
        a = ((q @ k.transpose(-1, -2)).float() / math.sqrt(self.dh) + geo.permute(0, 3, 1, 2)).softmax(-1)
        out = self.o((a.to(v.dtype) @ v).transpose(1, 2).reshape(B, K, d))
        if self.track:
            with torch.no_grad():
                self.last = dict(out_norm=out.float().norm(dim=-1).mean(), x_norm=x.float().norm(dim=-1).mean(), att_max=a.max(-1).values.mean())
        return out


def _selftest():
    torch.manual_seed(0)
    B = 2
    fz = RoadFuse()
    xx, pp, dd, rr = torch.randn(B, 7, D), torch.randn(B, 7, 2) * 20, F.normalize(torch.randn(B, 7, 2), dim=-1), torch.randn(B, N, D)
    with torch.no_grad():
        assert float(fz(xx, pp, dd, rr).abs().max()) == 0.0, "RoadFuse starts at 0"
    fz.o.weight.data.normal_(0, 0.05)
    fz.track = True
    (fz(xx, pp, dd, rr).square().mean()).backward()
    dead = [n for n, p in fz.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert not dead and fz.last["att_max"] > 1.0 / N, dead
    ahead = torch.tensor([[[0.0, 0.0]]]), torch.tensor([[[0.0, 1.0]]])                              # a token at the origin heading +y: cells ahead are nearer in its frame
    along = ((cell_centres()[None, None] - ahead[0][:, :, None]) * ahead[1][:, :, None]).sum(-1)
    assert float(along.max()) == 48.0 and float(along.min()) == -48.0
    P = dict(feat4=torch.randn(B, 144, GRID, GRID), feat2=torch.randn(B, 144, 50, 50))
    for mode in ("attn", "road"):
        m = Context(mode=mode)
        P2, road = m(P)
        assert torch.equal(P2["feat2"], P["feat2"]), f"{mode}: the zero projection must leave feat2 as it is"
        assert (road is None) == (mode == "attn")
        if road is not None:
            o = road["out"]
            assert road["tok"].shape == (B, N, D) and o["exist"].shape == (B, GRID, GRID) and o["dir"].shape == (B, NDIR, GRID, GRID)
            assert o["flags"].shape == (B, NFLAG, GRID, GRID) and o["off"].shape == (B, 2, GRID, GRID) and o["succ"].shape == (B, NNEI, GRID, GRID)
            assert float(o["off"].detach().abs().max()) <= 2.0
        for n, p in m.zero_projections():                                    # one small step: everything but the road loss's own heads gets a gradient
            p.data.normal_(0, 0.05)
        P2, road = m(P)
        P2["feat2"].square().mean().backward()
        gap = set(m.reads_road_loss_only())
        dead = [n for n, p in m.named_parameters() if (p.grad is None or float(p.grad.abs().sum()) == 0.0) and n not in gap]
        assert not dead, f"{mode}: {dead[:6]}"
    s = shifted(torch.arange(GRID * GRID, dtype=torch.float32).view(1, 1, GRID, GRID), 1, -1)
    assert float(s[0, 0, 3, 4]) == 4 * GRID + 3 and float(s[0, 0, GRID - 1, 4]) == 0 and float(s[0, 0, 3, 0]) == 0, "shifted(): the neighbour (ix + 1, iy - 1)"
    assert torch.allclose(cell_centres()[0], torch.tensor([-48.0, -48.0])) and torch.allclose(cell_centres()[GRID], torch.tensor([-44.0, -48.0]))
    print("params", sum(p.numel() for p in Context("road").parameters()) / 1e6, "M")
    print("context selftest ok")


if __name__ == "__main__":
    _selftest()
