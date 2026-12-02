"""Stage A of the lane head (E273): the pixel maps, one shared encoder-decoder with three taps (0.5 m lines, 1 m centres + event heats, 2 m road +
intersection).

    PyramidHead(width=48)(x (B, 39, 200, 200)) -> dict
        centre1  (B, 12, 100, 100)  E271's six channels (p logit, cos, sin, ox, oy, keep gate; `soft_lines.sparsify` reads them) + six event-heat logits
            (split, merge, stop, exit, start, end)
        lines05  (B, 6, 200, 200)   logits of lane divider, road divider, road boundary (0-2) and their truncated distances in metres x 1 (3-5, raw: 2 m x
            sigmoid is applied by the loss)
        road2    (B, 2, 50, 50)     logits of road (drivable area) and intersection
        feat2    (B, 144, 50, 50)   the 2 m feature map of the node grid (decoder level at 2 m + the pooled 1 m level)
        feat1    (B, w, 100, 100)   the 1 m features, feat05 (B, 32, 200, 200) the 0.5 m features (the nodes sample them at their positions)
        feat4   (B, 144, 25, 25)   the 4 m decoder level: what the road head reads (`road.py`, D199); the lane head does not
        logb1   (B, 1, 100, 100)   only with pix_sigma: the logit of the Laplace scale across the lane line (see the addition below)
The body is E271's `GridHead` (same module names), so the weights of a trained E271 head load with `load_e271(path)`; the 1 m tap starts from them.
One addition of the sigma chain (PLAN_sigma_chain.md 6.5; off by default: then the network, its state dict, its random stream and its outputs are the old ones, bit
for bit; it is made after the old layers and touches none of the maps, so a stored B' loads into the network with it and its maps come out unchanged):
    logb1 = Conv2d(w, 1, 1)  on the 1 m features: the logit of the Laplace scale across the lane line at every 1 m pixel, `qfuse.scale(logb1)` metres, weight 0 and a
                           bias that gives 0.3 m; returned as `logb1` (B, 1, 100, 100) beside the maps; a separate conv, not a 13th channel of centre1, so that
                           every stored state dict and `load_e271` still fit
`added_params()` lists its tensors (stage 0's phase 10 trains only these: the stored body stays as it is).
Axes: rows = x (right), columns = y (forward), 0.5 m cells on the input, origin -50 m.
Run the self-test: python -P -m lane_center.net.model.pyramid
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from lane_center.net.model import qfuse as QF
from lane_center.net.model.head import C_IN, block
from lane_center.net.model.pyr_top import Res, Top

PYR_DEFAULT = dict(no8=False, cm=None, r8=0, r4=0, conv4=True, x_stem=0, x_e1=0, x_e2=0)    # the structure options; every default = the stored pyramid


class PyramidHead(nn.Module):
    def __init__(self, c_in=C_IN, width=48, f05=32, pix_sigma=False, no8=False, cm=None, r8=0, r4=0, conv4=True, x_stem=0, x_e1=0, x_e2=0):
        """Structure options (plan: PLAN_pyramid.md; `pyr_top.py`), every default is the stored pyramid, value for value (no extra module, the same operations):
        r8 / r4 = rounds of self-attention on the 8 m features (after `e3`) / on the 4 m decoder level (after `d2`), added as zero-initialised residuals;
        conv4 = the 4 m tokens come from a 3 x 3 conv (else a linear map); x_stem / x_e1 / x_e2 = extra residual blocks in the down path at 1 / 2 / 4 m (identity at
        the start); no8 = no 8 m level: `e3` and `d2` are replaced by a 4 m neck of `cm` channels (two 3 x 3 convs), r4 rounds of self-attention at 4 m and a 1 x 1 conv
        back to 3 * width channels, so `feat4` keeps its shape; `no8` is not an identity at the start (a retrain). `opts()` gives the options that differ from the default.
        pix_sigma is the sigma chain's addition (`logb1`, below); it is not a structure option and is read by `qgraph.from_args` from args['pix_sigma']."""
        super().__init__()
        w = width
        self.c_in, self.w, self.f05 = c_in, w, f05
        self.no8, self.cm = no8, cm or 4 * w
        assert not (no8 and r8), "no8 has no 8 m level to put self-attention on (r8)"
        self.stem = block(c_in, w, stride=2)                            # 200 -> 100 (1 m)
        self.e1 = block(w, 2 * w, stride=2)                             # 50 (2 m)
        self.e2 = block(2 * w, 3 * w, stride=2)                         # 25
        if not no8:
            self.e3 = block(3 * w, 4 * w, stride=2)                     # 13
            self.d2 = block(4 * w + 3 * w, 3 * w)
        self.d1 = block(3 * w + 2 * w, 2 * w)
        self.d0 = block(2 * w + w, w)
        self.centre1 = nn.Conv2d(w, 12, 1)
        self.road2 = nn.Conv2d(2 * w, 2, 1)
        self.s05 = nn.Sequential(nn.Conv2d(c_in, f05, 3, 1, 1, bias=False), nn.GroupNorm(8, f05), nn.ReLU(inplace=True))      # the full-resolution skip
        self.m05 = block(w + f05, f05)
        self.lines05 = nn.Conv2d(f05, 6, 1)
        for m in (self.centre1, self.road2, self.lines05):
            nn.init.normal_(m.weight, std=0.01)
        with torch.no_grad():
            self.centre1.bias.copy_(torch.tensor([-3.0, 1.0, 0.0, 0.0, 0.0, 2.0] + [-4.0] * 6))
            self.road2.bias.copy_(torch.tensor([0.0, -2.0]))
            self.lines05.bias.copy_(torch.tensor([-3.0, -3.0, -3.0, 2.0, 2.0, 2.0]))
        # the addition of the sigma chain, made after the old layers (the random stream of the old ones is the old one); none when off: no module, no key
        self.logb1 = None
        if pix_sigma:
            self.logb1 = nn.Conv2d(w, 1, 1)
            nn.init.zeros_(self.logb1.weight)
            nn.init.constant_(self.logb1.bias, QF.raw_of(QF.SIG_INIT))
        # the structure options, built last so that a default pyramid draws the same random numbers as before
        self.top8 = Top(4 * w, 13, r8) if r8 else None
        self.top4 = Top(3 * w, 25, r4, conv=conv4) if r4 and not no8 else None
        if no8:
            self.neck = block(3 * w, self.cm)
            self.top = Top(self.cm, 25, r4, conv=conv4) if r4 else None
            self.to_d = nn.Conv2d(self.cm, 3 * w, 1)
        mk = lambda n, c: nn.Sequential(*[Res(c) for _ in range(n)]) if n else None  # noqa: E731
        self.xs, self.xe1, self.xe2 = mk(x_stem, w), mk(x_e1, 2 * w), mk(x_e2, 3 * w)
        self._opts = {k: v for k, v in dict(no8=no8, cm=cm, r8=r8, r4=r4, conv4=conv4, x_stem=x_stem, x_e1=x_e1, x_e2=x_e2).items() if v != PYR_DEFAULT[k]}

    def opts(self):
        """the structure options that differ from the stored pyramid (the checkpoint's args['pyr']; `qgraph.from_args` builds the pyramid from them)"""
        return dict(self._opts)

    def forward(self, x):
        x = x[:, : self.c_in]
        s = self.stem(x)
        if self.xs is not None:
            s = self.xs(s)
        a = self.e1(s)
        if self.xe1 is not None:
            a = self.xe1(a)
        b = self.e2(a)
        if self.xe2 is not None:
            b = self.xe2(b)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)  # noqa: E731
        if self.no8:
            n = self.neck(b)
            d = self.to_d(self.top(n) if self.top is not None else n)
        else:
            c = self.e3(b)
            if self.top8 is not None:
                c = self.top8(c)
            d = self.d2(torch.cat([up(c, b), b], 1))
            if self.top4 is not None:
                d = self.top4(d)
        d1 = self.d1(torch.cat([up(d, a), a], 1))
        d0 = self.d0(torch.cat([up(d1, s), s], 1))
        f05 = self.m05(torch.cat([up(d0, x), self.s05(x)], 1))
        out = dict(centre1=self.centre1(d0), lines05=self.lines05(f05), road2=self.road2(d1), feat2=torch.cat([d1, F.avg_pool2d(d0, 2)], 1), feat1=d0,
                   feat05=f05, feat4=d)
        if self.logb1 is not None:
            out["logb1"] = self.logb1(d0)
        return out

    def added_params(self):
        """the tensors of the addition (logb1: weight and bias): what phase 10 of stage 0 trains; an empty list when it is off"""
        return list(self.logb1.parameters()) if self.logb1 is not None else []

    def load_e271(self, path):
        """the body and the six centre channels from a trained E271 head (`runs/e271_a_s<seed>/model.pt`)"""
        sd = torch.load(path, map_location="cpu")["state"]
        own = self.state_dict()
        n = 0
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape:
                own[k] = v
                n += 1
        own["centre1.weight"][:6] = sd["out.weight"]
        own["centre1.bias"][:6] = sd["out.bias"]
        self.load_state_dict(own)
        return n


def _selftest():
    torch.manual_seed(0)
    m = PyramidHead(width=16, f05=16)
    x = torch.randn(2, 42, 200, 200)
    y = m(x)
    shapes = {k: tuple(v.shape) for k, v in y.items()}
    assert shapes == dict(centre1=(2, 12, 100, 100), lines05=(2, 6, 200, 200), road2=(2, 2, 50, 50), feat2=(2, 48, 50, 50), feat1=(2, 16, 100, 100),
                          feat05=(2, 16, 200, 200), feat4=(2, 48, 25, 25)), shapes
    loss = sum(v.square().mean() for v in y.values())
    loss.backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert not dead, dead
    n = sum(p.numel() for p in PyramidHead().parameters())
    print("params", n / 1e6, "M")
    # the addition: logb1 is a map of the same pixels, its two tensors get a gradient
    torch.manual_seed(0)
    m = PyramidHead(width=16, f05=16, pix_sigma=True)
    y = m(x)
    assert tuple(y["logb1"].shape) == (2, 1, 100, 100) and set(y) == set(shapes) | {"logb1"}
    sum(v.square().mean() for v in y.values()).backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert not dead, dead
    assert len(m.added_params()) == 2 and not PyramidHead(width=16, f05=16).added_params()
    # the structure options: the default is the stored pyramid (no extra module, the stored key names), the additive options are the identity at the start (the
    # stored weights loaded into them give the stored outputs bit for bit), every option keeps the ports' shapes and gives every new tensor a gradient
    base = PyramidHead(width=16, f05=16)
    assert base.opts() == {} and not [k for k in base.state_dict() if k.split(".")[0] in ("top8", "top4", "neck", "top", "to_d", "xs", "xe1", "xe2")]
    base.eval()
    x = torch.randn(1, 42, 200, 200)
    with torch.no_grad():
        y0 = base(x)
    for opts in (dict(r8=2), dict(r4=1), dict(r4=2, conv4=False), dict(r8=2, r4=1), dict(x_stem=1, x_e1=1, x_e2=1), dict(r8=1, r4=1, x_e2=1)):
        m = PyramidHead(width=16, f05=16, **opts)
        assert m.opts() == {k: v for k, v in opts.items() if v != PYR_DEFAULT[k]}
        m.load_state_dict(base.state_dict(), strict=False)
        m.eval()
        with torch.no_grad():
            y = m(x)
        assert all(torch.equal(y[k], y0[k]) for k in y0), f"{opts}: not the stored maps at the start"
        m.train()
        for mod in (m.top8, m.top4):
            if mod is not None:
                mod.out.weight.data.normal_(0, 0.05)
        for mod in (m.xs, m.xe1, m.xe2):
            if mod is not None:
                for r in mod:
                    r.f[4].weight.data.fill_(0.5)
        out = m(torch.randn(2, 42, 200, 200))
        assert {k: tuple(v.shape[1:]) for k, v in out.items()} == {k: tuple(v.shape[1:]) for k, v in y0.items()}, opts
        sum(v.square().mean() for v in out.values()).backward()
        new = [(k, p) for k, p in m.named_parameters() if k.split(".")[0] in ("top8", "top4", "xs", "xe1", "xe2")]
        dead = [k for k, p in new if (p.grad is None or float(p.grad.abs().sum()) == 0.0) and "bias.table" not in k]
        assert not dead, (opts, dead[:4])
    for opts in (dict(no8=True, cm=24, r4=2), dict(no8=True, cm=16, r4=0), dict(no8=True, cm=24, r4=1, conv4=False, x_e2=1)):
        m = PyramidHead(width=16, f05=16, **opts)
        assert not hasattr(m, "e3") and not hasattr(m, "d2"), "no8 has neither e3 nor d2"
        if m.top is not None:
            m.top.out.weight.data.normal_(0, 0.05)
        for mod in (m.xs, m.xe1, m.xe2):
            if mod is not None:
                for r in mod:
                    r.f[4].weight.data.fill_(0.5)
        out = m(torch.randn(2, 42, 200, 200))
        assert {k: tuple(v.shape[1:]) for k, v in out.items()} == {k: tuple(v.shape[1:]) for k, v in y0.items()}, opts
        sum(v.square().mean() for v in out.values()).backward()
        dead = [k for k, p in m.named_parameters() if (p.grad is None or float(p.grad.abs().sum()) == 0.0) and "bias.table" not in k]
        assert not dead, (opts, dead[:4])
    print("pyramid selftest ok")


if __name__ == "__main__":
    _selftest()
