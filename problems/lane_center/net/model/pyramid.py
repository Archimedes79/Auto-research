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
        feat4   (B, 144, 25, 25)   the 4 m decoder level: what the road head reads (`road.py`, D199)
        feat8   (B, 4 w, 13, 13)   the 8 m encoder output
        logb1   (B, 1, 100, 100)   only with pix_sigma: the logit of the Laplace scale across the lane line (see the addition below)
    context_at(P, pos, (4, 8))     (B, K, 7 w): feat4 and feat8 read at the positions pos (B, K, 2) m, for a token head with appended context (`LaneNet.tokens`)
The body is E271's `GridHead` (same module names), so the weights of a trained E271 head load with `load_e271(path)`; the 1 m tap starts from them.
One addition of the sigma chain (PLAN_sigma_chain.md 6.5; off by default: then the network, its state dict, its random stream and its outputs are the old ones, bit
for bit; it is made after the old layers and touches none of the maps, so a stored B' loads into the network with it and its maps come out unchanged):
    logb1 = Conv2d(w, 1, 1)  on the 1 m features: the logit of the Laplace scale across the lane line at every 1 m pixel, `qfuse.scale(logb1)` metres, weight 0 and a
                           bias that gives 0.3 m; returned as `logb1` (B, 1, 100, 100) beside the maps; a separate conv, not a 13th channel of centre1, so that
                           every stored state dict and `load_e271` still fit
`added_params()` lists its tensors (stage 0's phase 10 trains only these: the stored body stays as it is).
The carried state (E499; `carried`, off by default; every other tensor of the network starts as without it): the input has 10 channels more, the packed read of
what the EARLIER frames said about every place (`net/prep/carried.py`: 39 features and their weight at 1 m, a pixel shuffle to 0.5 m), and one convolution of it,
zero at its start, is added to the stem's 1 m features: s = stem(x) + past(state). From there it reaches every map and the node grid.
Axes: rows = x (right), columns = y (forward), 0.5 m cells on the input, origin -50 m.
Run the self-test: python -P -m lane_center.net.model.pyramid
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from lane_center.net.model import qfuse as QF
from lane_center.net.model import qnodes as QN
from lane_center.net.model.head import C_IN, block


PAST = C_IN + 1                                                              # the carried state at 1 m: the features' weighted mean and its weight

# the levels a token head can read beside its node token: metres -> (the output of the forward, its channels per width)
CONTEXT = {4: ("feat4", 3), 8: ("feat8", 4)}


def context_channels(levels, width):
    """the channels of `context_at` for a pyramid of this width"""
    return sum(CONTEXT[m][1] for m in levels) * width


def context_at(P, pos, levels):
    """the maps of the levels (metres, keys of CONTEXT) of the pyramid outputs P sampled bilinearly at pos (B, K, 2) m (differentiable in the maps and the
    positions; `qnodes.sample`: every map spans +-50 m, as the decoder's own upsampling reads it) -> (B, K, `context_channels`), the levels in the given order"""
    xy = pos.transpose(1, 2)[..., None]                                    # (B, 2, K, 1)
    return torch.cat([QN.sample(P[CONTEXT[m][0]], xy)[..., 0] for m in levels], 1).transpose(1, 2)


class PyramidHead(nn.Module):
    def __init__(self, c_in=C_IN, width=48, f05=32, pix_sigma=False, carried=False):
        super().__init__()
        w = width
        self.c_in, self.w, self.f05 = c_in, w, f05
        self.stem = block(c_in, w, stride=2)                            # 200 -> 100 (1 m)
        self.e1 = block(w, 2 * w, stride=2)                             # 50 (2 m)
        self.e2 = block(2 * w, 3 * w, stride=2)                         # 25
        self.e3 = block(3 * w, 4 * w, stride=2)                         # 13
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
        self.past = None
        if carried:
            with torch.random.fork_rng(devices=[]):                         # draws nothing from the run's random numbers: what is built after the pyramid (the node head) starts as without it
                self.past = nn.Conv2d(PAST, w, 3, 1, 1)
            nn.init.zeros_(self.past.weight)
            nn.init.zeros_(self.past.bias)

    def forward(self, x):
        state, x = x[:, self.c_in:], x[:, : self.c_in]
        s = self.stem(x)
        if self.past is not None:
            assert state.shape[1] == PAST // 4, f"{state.shape[1]} channels after the {self.c_in} features: a pyramid with the carried state reads {PAST // 4} (`net/prep/carried.py`)"
            s = s + self.past(F.pixel_unshuffle(state, 2))
        a = self.e1(s)
        b = self.e2(a)
        c = self.e3(b)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)  # noqa: E731
        d = self.d2(torch.cat([up(c, b), b], 1))
        d1 = self.d1(torch.cat([up(d, a), a], 1))
        d0 = self.d0(torch.cat([up(d1, s), s], 1))
        f05 = self.m05(torch.cat([up(d0, x), self.s05(x)], 1))
        out = dict(centre1=self.centre1(d0), lines05=self.lines05(f05), road2=self.road2(d1), feat2=torch.cat([d1, F.avg_pool2d(d0, 2)], 1), feat1=d0,
                   feat05=f05, feat4=d, feat8=c)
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
                          feat05=(2, 16, 200, 200), feat4=(2, 48, 25, 25), feat8=(2, 64, 13, 13)), shapes
    # context_at: a 4 m map equal to the x coordinate (rows = x) is read back as x, an 8 m map equal to y as y; the channels in the order of the levels
    c4 = (-48.0 + 4.0 * torch.arange(25.0)).view(1, 1, 25, 1).expand(1, 3, 25, 25)
    c8 = (-50.0 + 100.0 / 13 * (torch.arange(13.0) + 0.5)).view(1, 1, 1, 13).expand(1, 4, 13, 13)
    got = context_at(dict(feat4=c4, feat8=c8), torch.tensor([[[12.0, -20.0], [-30.0, 7.0]]]), (4, 8))
    want = torch.tensor([[[12.0] * 3 + [-20.0] * 4, [-30.0] * 3 + [7.0] * 4]])
    assert got.shape == (1, 2, context_channels((4, 8), 1)) and torch.allclose(got, want, atol=1e-4), (got, want)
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
    # the carried state: every other tensor starts as without it; at the start (weight 0) the maps are the old ones whatever the state says; it learns, and then the state moves the maps
    torch.manual_seed(0)
    old = PyramidHead(width=16, f05=16)
    torch.manual_seed(0)
    m = PyramidHead(width=16, f05=16, carried=True)
    assert set(m.state_dict()) - set(old.state_dict()) == {"past.weight", "past.bias"} and all(torch.equal(v, m.state_dict()[k]) for k, v in old.state_dict().items())
    x = torch.cat([x[:, :C_IN], torch.randn(2, PAST // 4, 200, 200)], 1)
    y, z = m(x), old(x)
    assert all(torch.equal(y[k], z[k]) for k in z)
    sum(v.square().mean() for v in y.values()).backward()
    assert float(m.past.weight.grad.abs().sum()) > 0
    with torch.no_grad():
        m.past.weight[:, 7, 1, 1] = 1.0                                     # reads channel 7 of the state in place: a mark at the 1 m cell (30, 60) moves the maps there and not far away
        st = torch.zeros(2, PAST, 100, 100)
        a = m(torch.cat([x[:, :C_IN], F.pixel_shuffle(st, 2)], 1))["feat1"]
        st[:, 7, 30, 60] = 100.0
        seen = []
        hook = m.past.register_forward_hook(lambda mod, i, o: seen.append(o))
        d = (m(torch.cat([x[:, :C_IN], F.pixel_shuffle(st, 2)], 1))["feat1"] - a).abs().sum(1)[0]
        hook.remove()
    assert seen[0].abs().sum((0, 1)).nonzero().tolist() == [[30, 60]], "what is added to the stem lies on the state's own cell"
    assert max(abs(int(d.argmax()) // 100 - 30), abs(int(d.argmax()) % 100 - 60)) <= 1, divmod(int(d.argmax()), 100)
    for bad in (x[:, :C_IN], torch.cat([x, x[:, :1]], 1)):
        try:
            m(bad)
            raise SystemExit("an input without its carried state was accepted")
        except AssertionError:
            pass
    print("pyramid selftest ok")


if __name__ == "__main__":
    _selftest()
