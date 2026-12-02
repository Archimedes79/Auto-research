"""Building blocks of the pyramid's structure options (`pyramid.PyramidHead(r8=, r4=, conv4=, no8=, cm=, x_stem=, x_e1=, x_e2=)`; plan: PLAN_pyramid.md).

    Top(c, g, rounds, d=64, conv=True)(t (B, c, g, g)) -> t + out(rounds of self-attention on the g x g cells)
        the cells become d-channel tokens (a 3 x 3 conv + GroupNorm + GELU when `conv`, else a linear map) plus a Fourier code of the cell, pass `rounds` pre-norm
        self-attention rounds over ALL g x g cells (4 heads, a learned bias per relative offset of two cells, a Mix-FFN: a depthwise 3 x 3 conv between the
        feed-forward's two linears), and come back through `out`, a linear map to c channels that starts at ZERO: the block is the identity at the start, so a
        trained pyramid with the block added gives its own maps until the block learns something.
    Res(c)(x) -> x + two 3 x 3 convs of x, the last GroupNorm gain 0: an extra block in the down path that is the identity at the start.
Run the self-test: python -P -m lane_center.net.model.pyr_top"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelBias(nn.Module):
    """a learned attention bias per head for the relative offset (dx, dy) of two cells of the g x g grid -> (heads, g * g, g * g)"""

    def __init__(self, heads, g):
        super().__init__()
        i = torch.arange(g * g)
        ix, iy = i // g, i % g
        self.register_buffer("rel", (ix[:, None] - ix[None] + g - 1) * (2 * g - 1) + (iy[:, None] - iy[None] + g - 1), persistent=False)
        self.table = nn.Parameter(torch.zeros(heads, (2 * g - 1) ** 2))

    def forward(self):
        return self.table[:, self.rel]


class Round(nn.Module):
    """one pre-norm self-attention round over the g x g cells (every cell attends to every cell) + a Mix-FFN"""

    def __init__(self, g, d=64, heads=4, ffn=128):
        super().__init__()
        self.g, self.h, self.dh = g, heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.bias = RelBias(heads, g)
        self.f1, self.f2 = nn.Linear(d, ffn), nn.Linear(ffn, d)
        self.dw = nn.Conv2d(ffn, ffn, 3, padding=1, groups=ffn)

    def forward(self, x):
        B, n, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, n, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = ((q @ k.transpose(-1, -2)).float() / math.sqrt(self.dh) + self.bias().float()[None]).softmax(-1)
        x = x + self.o((a.to(v.dtype) @ v).transpose(1, 2).reshape(B, n, -1))
        h = self.dw(self.f1(self.ln2(x)).transpose(1, 2).reshape(B, -1, self.g, self.g)).flatten(2).transpose(1, 2)
        return x + self.f2(F.gelu(h))


class Top(nn.Module):
    def __init__(self, c, g, rounds, d=64, conv=True):
        super().__init__()
        self.g, self.conv = g, conv
        self.proj = nn.Sequential(nn.Conv2d(c, d, 3, padding=1), nn.GroupNorm(8, d), nn.GELU()) if conv else nn.Linear(c, d)
        self.code, self.out = nn.Linear(8, d, bias=False), nn.Linear(d, c)
        self.rounds = nn.ModuleList([Round(g, d) for _ in range(rounds)])
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        u = torch.linspace(-1, 1, g)
        xy = torch.stack([u.view(g, 1).expand(g, g), u.view(1, g).expand(g, g)], -1).reshape(g * g, 2)
        k = math.pi * torch.tensor([1.0, 2.0])
        self.register_buffer("xyf", torch.cat([(xy[..., None] * k).sin(), (xy[..., None] * k).cos()], -1).flatten(-2), persistent=False)

    def forward(self, t):
        B, C, g, _ = t.shape
        x = (self.proj(t).flatten(2).transpose(1, 2) if self.conv else self.proj(t.flatten(2).transpose(1, 2))) + self.code(self.xyf)
        for r in self.rounds:
            x = r(x)
        return t + self.out(x).transpose(1, 2).reshape(B, C, g, g)


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.GroupNorm(8, c), nn.ReLU(inplace=True), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.GroupNorm(8, c))
        nn.init.zeros_(self.f[4].weight)

    def forward(self, x):
        return x + self.f(x)


def _selftest():
    torch.manual_seed(0)
    for conv in (True, False):
        top = Top(32, 13, 2, conv=conv)
        t = torch.randn(2, 32, 13, 13)
        assert torch.equal(top(t), t), "Top starts as the identity"
        top.out.weight.data.normal_(0, 0.05)
        (top(t).square().mean()).backward()
        dead = [n for n, p in top.named_parameters() if (p.grad is None or float(p.grad.abs().sum()) == 0.0) and "bias.table" not in n]
        assert not dead, dead
        assert float(top.rounds[0].bias.table.grad.abs().sum()) > 0.0, "the relative-position bias must learn"
    r = Res(32)
    x = torch.randn(2, 32, 8, 8)
    assert torch.equal(r(x), x), "Res starts as the identity"
    r.f[4].weight.data.fill_(1.0)
    (r(x).square().mean()).backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in r.parameters())
    # the attention sees every cell: a change of one corner cell changes every output cell once `out` is not 0
    top = Top(32, 13, 1)
    top.out.weight.data.normal_(0, 0.5)
    t = torch.randn(1, 32, 13, 13)
    t2 = t.clone()
    t2[:, :, 0, 0] += 5.0
    diff = (top(t) - top(t2)).abs().sum(1)[0]
    assert float(diff[12, 12]) > 0.0 and float(diff[6, 6]) > 0.0, "global reach"
    print("pyr_top selftest ok")


if __name__ == "__main__":
    _selftest()
