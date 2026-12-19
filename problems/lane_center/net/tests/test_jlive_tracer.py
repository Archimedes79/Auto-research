"""The lane tracer inside the one training run (`training/train/jlive_tracer.py`): the schedule, the loss on a step's own pyramid (its gradient reaches the
pyramid, the tracker's part only from its start), the head's start weights (they leave the process's RNG alone) and the optimiser groups of a run without the
tracer (unchanged). CPU, no data.

    python -P -m lane_center.net.tests.test_jlive_tracer
"""
import argparse

import numpy as np
import torch

from lane_center.net.model.pyramid import PyramidHead
from lane_center.net.prep import road_targets as RT
from lane_center.training.train import jlive_tracer as JTR
from lane_center.training.train import jlive_train as J


def toy_batch(frames=2, paths=4, join=False):
    """a lane that splits into a straight and a right branch, as the tracer's targets; join: two lanes that become one instead"""
    line = lambda a, b: np.linspace(a, b, int(np.hypot(*np.subtract(b, a))) + 1)  # noqa: E731
    gt = dict(roads=[line((0, -30), (0, 0)), line((0, 10), (0, 40)), line((10, 10), (40, 10))], conn=np.array([(0, 1), (0, 2)]), curves=[line((0, 0), (0, 10)), line((0, 0), (10, 10))])
    if join:
        gt = dict(roads=[line((0, -30), (0, 0)), line((-40, 0), (-10, 0)), line((0, 10), (0, 40))], conn=np.array([(0, 2), (1, 2)]), curves=[line((0, 0), (0, 10)), line((-10, 0), (0, 10))])
    roads, succ, curves = RT.road_graph(gt)
    one = dict(maps=torch.from_numpy(RT.targets(roads, curves)))
    one.update({k: torch.from_numpy(v) for k, v in RT.sample_paths(roads, succ, curves, paths, np.random.default_rng(0)).items()})
    return {k: torch.stack([one[k]] * frames) for k in one}


def test_schedule():
    assert JTR.schedule(99, 1000, 100, 50) == (0.0, 0)
    part, roll = JTR.schedule(100, 1000, 100, 50)
    assert abs(part - 0.02) < 1e-9 and roll == 3, (part, roll)
    assert JTR.schedule(149, 1000, 100, 50)[0] == 1.0 and JTR.schedule(1000, 1000, 100, 50) == (1.0, 12)
    assert JTR.schedule(100, 1000, 100, 0)[0] == 1.0


def test_head_and_loss():
    torch.manual_seed(5)
    before = torch.get_rng_state().clone()
    head = JTR.head(seed=0, pyramid_width=16)
    assert torch.equal(before, torch.get_rng_state()), "the head's start weights drew from the process's RNG"
    again = JTR.head(seed=0, pyramid_width=16)
    assert all(torch.equal(a, b) for a, b in zip(head.state_dict().values(), again.state_dict().values()))
    pyr = PyramidHead(width=16, f05=16)
    P = pyr(torch.randn(2, 42, 200, 200))
    batch = toy_batch()
    early, info = JTR.loss(head, P, batch, step=1, steps=1000, start=100, ramp=50)
    assert torch.isfinite(early) and "tr_track" not in info
    late, info = JTR.loss(head, P, batch, step=900, steps=1000, start=100, ramp=50)
    assert torch.isfinite(late) and info["tr_roll"] == 12 and info["tr_part"] == 1.0 and info["tr_track"] > 0, info
    late.backward()
    assert any(p.grad is not None and bool(p.grad.ne(0).any()) for p in pyr.parameters()), "the tracer's loss gives the pyramid no gradient"
    assert all(p.grad is not None for p in head.tracker_params()), "a tracker tensor without a gradient"


def test_tracker_loss_alone_reaches_the_pyramid():
    torch.manual_seed(1)
    head, pyr = JTR.head(seed=0, pyramid_width=16), PyramidHead(width=16, f05=16)
    real = JTR.LR.pixel_loss
    JTR.LR.pixel_loss = lambda maps, maps_t: (maps.new_zeros(()), {})          # no pixel loss: what is left is the tracker's
    try:
        JTR.loss(head, pyr(torch.randn(2, 42, 200, 200)), toy_batch(), step=900, steps=1000, start=100, ramp=50)[0].backward()
    finally:
        JTR.LR.pixel_loss = real
    assert any(p.grad is not None and bool(p.grad.ne(0).any()) for p in pyr.parameters()), "the tracker's loss gives the pyramid no gradient"


def toy_tokens(frames=2, d=24):
    """node tokens along the toy lane (x = 0, a token every 2 m from y = -30 to 40) and four far beside it, as `LaneNet.tokens` gives them"""
    y = torch.arange(-30.0, 41.0, 2.0)
    pos = torch.cat([torch.stack([torch.zeros_like(y), y], 1), torch.tensor([[20.0, 10.0], [30.0, 10.0], [-20.0, 0.0], [-30.0, 0.0]])])
    K = len(pos)
    g = torch.Generator().manual_seed(4)
    tk = dict(tok=torch.randn(frames, K, d, generator=g), e=torch.full((frames, K), 2.0), flags=torch.randn(frames, K, 8, generator=g),
              pos=pos[None].repeat(frames, 1, 1), dirv=torch.tensor([[[0.0, 1.0]]]).repeat(frames, K, 1))
    return {k: v.requires_grad_(True) for k, v in tk.items()}


def test_a_head_that_reads_the_tokens():
    """every form of --tracer-read: the loss with its further terms; the gradient reaches the node tokens and nothing the node head answers; a head without
    the read is the head of before"""
    plain = JTR.head(seed=0, pyramid_width=16)
    assert "read" not in plain.args and plain.read is None and not [k for k in plain.state_dict() if k.startswith(("tok_", "query", "none", "window", "read_in", "z0"))]
    assert plain.out[-1].out_features == 8
    pyr = PyramidHead(width=16, f05=16)
    for name, read in JTR.READS.items():
        torch.manual_seed(2)
        head = JTR.head(seed=0, pyramid_width=16, read=name, tok_d=24)
        assert head.args["read"] == dict(read, tok_d=24) and (head.meas is None) == (not read["maps"]), head.args
        back = JTR.RD.RoadHead.of_args(head.args)
        back.load_state_dict(head.state_dict())                              # the checkpoint's form: the args build the same head
        tk = toy_tokens()
        loss, info = JTR.loss(head, pyr(torch.randn(2, 42, 200, 200)), toy_batch(), step=900, steps=1000, start=100, ramp=50, tk=tk)
        assert torch.isfinite(loss) and {"tr_t_merge", "tr_t_at", "tr_merges_found", "tr_at_error"} <= set(info), (name, sorted(info))
        assert ("tr_t_first" in info) == (read["reads"] == 2), (name, sorted(info))
        loss.backward()
        assert tk["tok"].grad is not None and bool(tk["tok"].grad.ne(0).any()), f"{name}: the tracker's loss gives the node tokens no gradient"
        for k in ("e", "flags", "pos", "dirv"):
            assert tk[k].grad is None or not bool(tk[k].grad.ne(0).any()), f"{name}: the tracker's loss reaches the node head's {k}"
        assert all(p.grad is not None for p in head.tracker_params()), f"{name}: a tracker tensor without a gradient"
        try:
            JTR.loss(head, pyr(torch.randn(2, 42, 200, 200)), toy_batch(), step=900, steps=1000, start=100, ramp=50)
            raise SystemExit("a head that reads the tokens stepped without them")
        except (AssertionError, AttributeError, TypeError):
            pass


def test_the_windows_of_a_read():
    """`RoadHead.attend` with no content (the query's weights at 0): what is left is the window of every head, the existence and the none slot"""
    head = JTR.head(seed=0, pyramid_width=16, read="tok2", tok_d=24)
    with torch.no_grad():
        head.query.weight.zero_()
        head.query.bias.zero_()
    pos = torch.tensor([[0.0, 0.0], [0.0, 20.0], [15.0, 0.0], [0.0, 0.0], [0.0, 0.0]])       # here; 20 m ahead; 15 m beside; here with no existence; here heading back
    dirv = torch.tensor([[0.0, 1.0]] * 4 + [[0.0, -1.0]])
    e = torch.tensor([6.0, 6.0, 6.0, -30.0, 6.0])
    tk = dict(tok=torch.zeros(2, 5, 24), e=torch.stack([e, e]), flags=torch.zeros(2, 5, 8), pos=torch.stack([pos, pos + 500.0]), dirv=torch.stack([dirv, dirv]))
    T = head.token_cache(tk)
    frame, north = torch.tensor([0, 0, 1]), torch.full((3,), float(np.pi / 2))
    ref = torch.tensor([[0.0, 0.0], [200.0, -200.0], [0.0, 0.0]])          # a trace at the first token; one far from every token; one in the frame whose tokens are 500 m off
    a, geo = head.attend(torch.zeros(3, 224 + head.hidden), ref, north, frame, JTR.RD.slots(frame, 2), T)
    assert a.shape == (3, JTR.RD.R_HEADS, 5) and abs(float(geo[0, 1, 0]) - 20.0) < 1e-4 and abs(float(geo[0, 2, 1]) + 15.0) < 1e-4 and float(geo[0, 4, 2]) < -0.99, geo[0]
    # the windows as the cache holds them (a sum of five terms) are the windows as they are defined: -(along - centre)^2 / (2 sa^2) - across^2 / (2 sc^2) + same * cos
    w = head.window.detach()
    want = -0.5 * ((geo[0, :, None, 0] - w[:, 0]) / w[:, 1].exp()) ** 2 - 0.5 * (geo[0, :, None, 1] / w[:, 2].exp()) ** 2 + w[:, 3] * geo[0, :, None, 2]
    got = torch.cat([geo[0, :, :3], geo[0, :, :2] ** 2], -1) @ T["wb"] + T["wc"]
    assert torch.allclose(got, want, atol=1e-3, rtol=1e-4), (got, want)
    near, far = a[0, 0], a[0, 2]
    assert near[0] > 0.5 and near[1] < 1e-6 and near[2] < 1e-6, ("the near head reads the token where the trace stands", near)
    assert far[1] > 3 * far[0] and far[1] > 0.4, ("a far head reads the token 20 m ahead before the one under the trace (its window is wide: 12 m along)", far)
    assert near[3] < near[0] / 500 and near[4] < near[0] / 5, ("a token without existence (the floor 1e-3), and one heading back, weigh less", near)
    assert float(a[1].sum(-1).max()) < 1e-3 and float(a[2].sum(-1).max()) < 1e-3, "no token in reach: the none slot takes the read; the tokens of another frame are not read"
    # a step changes nothing of a trace when the tokens of ANOTHER frame change (the rows are laid out per frame)
    torch.manual_seed(3)
    maps, feat = torch.randn(2, JTR.RD.OUT, 100, 100), torch.randn(2, 16, 100, 100)
    pts = torch.tensor([[[0.0, -6.0], [0.0, -3.0], [0.0, 0.0]]]).repeat(3, 1, 1)
    state = (frame, pts, north, torch.zeros(3), torch.zeros(3, head.hidden), torch.ones(3, dtype=torch.long))
    one = head.step(maps, feat, *state, tok=T)
    other = head.token_cache(dict(tk, tok=torch.cat([tk["tok"][:1], torch.ones(1, 5, 24)]), pos=torch.stack([pos, pos])))
    two = head.step(maps, feat, *state, tok=other)
    assert torch.equal(one["new"][:2], two["new"][:2]) and not torch.equal(one["mem"][2], two["mem"][2]), "the tokens of frame 1 reach the trace of frame 1 and no other"
    assert one["first"] is not None and one["merge"].shape == (3,) and float(one["fork_at"].abs().max()) <= JTR.RD.JBOUND


def test_the_rows_as_the_grid():
    """a batch whose frames all have their paths rolls out without the indexed writes and reads (`road.spread`, `loss_road.GRID`): the same loss bit for
    bit and the same gradients to rounding, for the head of before and for every head that reads the tokens. (The gradients were asked bit for bit until
    2026-12-19: that held in most processes and failed in some, for the head of before as for the others, by 1e-7 of the largest entry; in float64 by
    3e-16, and either form twice in one process gives the same bits. The cause was not found.) A batch with a path missing takes the indexed way"""
    pyr, LR = PyramidHead(width=16, f05=16), JTR.LR
    torch.manual_seed(5)
    P = {k: v.detach().requires_grad_(True) for k, v in pyr(torch.randn(2, 42, 200, 200)).items() if k in ("feat1", "feat2")}
    batch = toy_batch()
    assert bool(batch["ok"].all()), "the toy batch has every path"
    for name in (None,) + tuple(JTR.READS):
        head, got = JTR.head(seed=0, pyramid_width=16, read=name, tok_d=24), []
        for grid in (True, False):
            LR.GRID = grid
            try:
                tk = toy_tokens()
                maps, feat = head(P)
                loss, _, _ = LR.tracker_loss(head, maps, feat, batch, 6, noise=False, tok=head.token_cache(tk) if name else None)
            finally:
                LR.GRID = True
            got.append((loss.detach(), torch.autograd.grad(loss, list(head.parameters()) + list(P.values()) + ([tk["tok"]] if name else []), allow_unused=True)))
        assert torch.equal(got[0][0], got[1][0]), (name, got[0][0], got[1][0])
        same = lambda a, b: float((a - b).abs().max()) <= 1e-5 * float(a.abs().max())  # noqa: E731
        assert all((a is None and b is None) or same(a, b) for a, b in zip(got[0][1], got[1][1])), f"{name}: the rows as the grid give another gradient"
        short = {k: v.clone() for k, v in batch.items()}
        short["ok"][1, -1] = False                                           # a frame with a path less: the rows are no grid
        loss, _, _ = LR.tracker_loss(head, *head(P), short, 6, noise=False, tok=head.token_cache(toy_tokens()) if name else None)
        assert torch.isfinite(loss) and float(loss) != float(got[0][0]), name
    x = torch.arange(24.0).view(6, 4)
    frame, slot = torch.tensor([0, 0, 0, 1, 1, 1]), torch.tensor([0, 1, 2, 0, 1, 2])
    assert torch.equal(JTR.RD.spread(x, frame, None, 2, 3), JTR.RD.spread(x, frame, slot, 2, 3)) and torch.equal(JTR.RD.rows(x.view(2, 3, 4), frame, None), JTR.RD.rows(x.view(2, 3, 4), frame, slot))


class _Stands:
    """in the place of a head that lands: a trace that says, step by step, the points and answers it was given (the point of the first of two reads: its new
    point), and keeps the intent every step was asked with"""

    read, hidden, meas = dict(tok_d=1, reads=2, maps=False, land=True), 4, None

    def __init__(self, new, on, branch, merge):
        self.says, self.k, self.intents = (new, on, branch, merge), 0, []

    def step(self, maps, feat, frame, pts, th, kappa, mem, intent, layout=None, pm=None, tok=None):
        new, on, branch, merge = (v[:, self.k] for v in self.says)
        self.k += 1
        self.intents.append(intent.clone())
        seg = new - pts[:, 2]
        return dict(new=new, last=pts[:, 2], prev=pts[:, 1], th=torch.atan2(seg[:, 1], seg[:, 0]), kappa=torch.zeros_like(th), mem=mem, on=on, branch=branch, merge=merge,
                    fork_at=torch.zeros_like(on), merge_at=torch.zeros_like(on), first=new, stride=seg.norm(dim=1))


def hand_batch(forks=(), merges=(), end=False, s0=0.0, length=40):
    """one frame with one straight path north, a point every metre, in the form of `road_targets.sample_paths` and made without it: forks [(arclength, which
    of left / straight / right exist, the one taken)], merges [arclength], the way truly ends at `length` m or goes on"""
    P, D = RT.POINTS, RT.DECISIONS
    out = dict(pts=torch.zeros(1, 1, P, 2), n=torch.tensor([[length + 1]]), s0=torch.tensor([[float(s0)]]), end=torch.tensor([[bool(end)]]), ok=torch.ones(1, 1, dtype=torch.bool),
               dpos=torch.full((1, 1, D), 1e6), davail=torch.zeros(1, 1, D, 3), dpick=torch.ones(1, 1, D, dtype=torch.long), mpos=torch.full((1, 1, D), 1e6))
    out["pts"][0, 0, :, 1] = torch.arange(P) - 20.0
    for j, (pos, avail, pick) in enumerate(forks):
        out["dpos"][0, 0, j], out["dpick"][0, 0, j], out["davail"][0, 0, j] = pos, pick, torch.tensor(avail, dtype=torch.float32)
    for j, pos in enumerate(merges):
        out["mpos"][0, 0, j] = pos
    return out


def _stood(batch, places, late=0):
    """what a trace that stands on `places` (N, steps + 1; arclengths of each usable path) says at every step, made from the batch's paths without the loss's
    own code: the path's point at the place, goes on, the branches of a fork and a merge that lie on the place or at most NEAR further along the way. late:
    the answers come that many steps after their place"""
    near = JTR.LR.NEAR
    keep = batch["ok"].reshape(-1).nonzero()[:, 0]
    path, n, end, dpos, davail, mpos = (batch[k].flatten(0, 1)[keep].numpy() for k in ("pts", "n", "end", "dpos", "davail", "mpos"))
    N, steps = len(n), places.shape[1] - 1
    new, on, branch, merge = np.zeros((N, steps, 2), np.float32), np.zeros((N, steps), np.float32), np.zeros((N, steps, 3), np.float32), np.zeros((N, steps), np.float32)
    for i in range(N):
        x = path[i, : n[i]].astype(float)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])
        for k in range(steps):
            r = float(places[i, k + 1])
            new[i, k] = [np.interp(r, s, x[:, 0]), np.interp(r, s, x[:, 1])] if r <= s[-1] else x[-1] + (r - s[-1]) * (x[-1] - x[-2]) / np.linalg.norm(x[-1] - x[-2])
            on[i, k] = 20.0 if not end[i] or r <= s[-1] + 1e-4 else -20.0
            a = float(places[i, k + 1 - late]) if k >= late else -1e9
            branch[i, k] = 40.0 * davail[i][(dpos[i] >= a - 1e-4) & (dpos[i] <= a + near)].max(0, initial=0.0) - 20.0
            merge[i, k] = 20.0 if ((mpos[i] >= a - 1e-4) & (mpos[i] <= a + near)).any() else -20.0
    return tuple(torch.from_numpy(v) for v in (new, on, branch, merge))


def test_a_step_that_lands():
    """a head that lands (`road.READ` land, --tracer-read land2): the places its roll-out is to reach (`loss_road.landing`), its stride, and its loss: a
    trace that stands on those places with the right answers has none of it (answers, places, the first read's point), one that walks a place every STEP
    or answers a step late has; the way a step is asked with (its intent); forks close together; a step whose place lies further than its stride reaches.
    NOT tested here: the stretch of the path each piece of the curve is held against (`expect`), beyond what the curve loss of a standing trace shows"""
    LR, RD = JTR.LR, JTR.RD
    row, none = lambda *v: torch.tensor([v], dtype=torch.float32), 1e6  # noqa: E731
    # forks 2.0 and 2.9 m along (0.9 apart: one node), a merge at 10, the way ends at 11 (1 m further along than the merge's place, less than NEAR: no place of its own)
    places, hit = LR.landing(row(0.0)[0], 6, row(2.0, 2.9, none), row(10.0, none, none), row(11.0)[0], torch.tensor([True]))
    assert torch.equal(places, row(0.0, 2.0, 5.0, 8.0, 10.0, 13.0, 16.0)) and hit.tolist() == [[True, False, False, True, False, False]], (places, hit)
    places, hit = LR.landing(row(1.0)[0], 3, row(none, none), row(none, none), row(5.0)[0], torch.tensor([True]))          # the end of a way that ends is a place
    assert torch.equal(places, row(1.0, 5.0, 8.0, 11.0)) and hit.tolist() == [[True, False, False]], (places, hit)
    places, hit = LR.landing(row(1.0)[0], 2, row(none, none), row(none, none), row(5.0)[0], torch.tensor([False]))         # ... the end of the stored path of a way that goes on is none
    assert torch.equal(places, row(1.0, 4.0, 7.0)) and not bool(hit.any()), (places, hit)
    places, hit = LR.landing(row(0.0)[0], 2, row(4.6, none), row(none, none), row(50.0)[0], torch.tensor([False]))         # further than FAR: a plain step first, which leaves it in reach
    assert torch.equal(places, row(0.0, 3.0, 4.6)) and hit.tolist() == [[False, True]], (places, hit)
    places, hit = LR.landing(row(0.0)[0], 2, row(4.4, none), row(none, none), row(50.0)[0], torch.tensor([False]))         # within FAR: one long step
    assert torch.equal(places, row(0.0, 4.4, 7.4)) and hit.tolist() == [[True, False]], (places, hit)
    # the step: the start weights of the head with a fixed stride at the same seed (its output layer as wide), the stride about STEP at the start weights
    # and within STEP +- SBOUND, no offset to a fork or merge
    head, twin = JTR.head(seed=0, pyramid_width=16, read="land2", tok_d=24), JTR.head(seed=0, pyramid_width=16, read="tok2", tok_d=24)
    assert head.read["land"] and not twin.read["land"] and list(head.state_dict()) == list(twin.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(head.state_dict().values(), twin.state_dict().values())), "a landing head and a fixed-stride head of one seed start apart"
    torch.manual_seed(3)
    maps, feat = torch.randn(2, RD.OUT, 100, 100), torch.randn(2, 16, 100, 100)
    pts = torch.tensor([[[0.0, -6.0], [0.0, -3.0], [0.0, 0.0]]]).repeat(3, 1, 1)
    state = (torch.tensor([0, 0, 1]), pts, torch.full((3,), float(np.pi / 2)), torch.zeros(3), torch.zeros(3, head.hidden), torch.ones(3, dtype=torch.long))
    with torch.no_grad():
        T = head.token_cache(toy_tokens())
        o = head.step(maps, feat, *state, tok=T)
        assert not bool(o["fork_at"].any()) and not bool(o["merge_at"].any()) and float((o["stride"] - RD.STEP).abs().max()) < 0.5, o["stride"]
        far = []
        for bias, want in ((50.0, RD.STEP + RD.SBOUND), (-50.0, RD.STEP - RD.SBOUND)):
            head.out[-1].bias[9] = bias
            o = head.step(maps, feat, *state, tok=T)
            assert float((o["stride"] - want).abs().max()) < 1e-3 and float(((o["first"] - pts[:, 2]).norm(dim=1) - want).min()) > -1e-3, (bias, o["stride"], o["first"])
            far.append((o["new"] - pts[:, 2]).norm(dim=1))
        head.out[-1].bias[9] = 0.0
        assert float((far[0] - far[1]).min()) > 2 * RD.SBOUND - 2 * RD.BOUND[0], ("the new point lies as far ahead as the stride says", far)
    # the loss of the real head: its terms, and the stride gets a gradient
    pyr = PyramidHead(width=16, f05=16)
    torch.manual_seed(2)
    tk = toy_tokens()
    loss, parts, info = LR.tracker_loss(head, *head(pyr(torch.randn(2, 42, 200, 200))), toy_batch(), 12, noise=False, tok=head.token_cache(tk))
    assert torch.isfinite(loss) and {"at", "merge", "first", "progress"} <= set(parts) and float(parts["at"]) > 0, parts
    assert {"at_error", "stride_hit", "stride_plain", "stride_error"} <= set(info) and abs(float(info["stride_plain"]) - RD.STEP) < 0.5, info
    g = torch.autograd.grad(loss, head.out[-1].weight)[0]
    assert bool(g[9].ne(0).any()) and not bool(g[10].ne(0).any()), "the stride of a head that lands gets no gradient, or the output it does not read gets one"
    # a trace that stands on the places: no loss of its answers and none of its places; the fork and the merge are among them
    blank = torch.zeros(1, RD.OUT, 4, 4)
    for join in (False, True):
        batch = toy_batch(frames=1, paths=24, join=join)
        keep = batch["ok"].reshape(-1).nonzero()[:, 0]
        s0, dpos, mpos, end, path, n = (batch[k].flatten(0, 1)[keep] for k in ("s0", "dpos", "mpos", "end", "pts", "n"))
        total = torch.cat([torch.zeros(len(n), 1), (path[:, 1:] - path[:, :-1]).norm(dim=-1).cumsum(1)], 1).gather(1, (n - 1)[:, None])[:, 0]
        places, hit = LR.landing(s0, 12, dpos, mpos, total, end)
        event = mpos if join else dpos
        ahead = ((event > (s0 + LR.NEAR)[:, None]) & (event < places[:, -1:] - RD.STEP)).any(1)             # paths whose fork (merge) lies in reach of the roll-out
        on_it = (places[:, 1:, None] == event[:, None]).any(2)
        assert int(ahead.sum()) >= 4 and bool((on_it & hit).any(1)[ahead].all()), ("every fork and merge in reach is a place, and a hit", join, ahead, on_it.any(1))
        stands = _Stands(*_stood(batch, places))
        loss, parts, info = LR.tracker_loss(stands, blank, None, batch, 12, noise=False)
        small = {k: float(parts[k]) for k in ("on", "branch", "merge", "progress", "at", "first")}
        assert max(small.values()) < 1e-3 and float(info["at_error"]) < 1e-3 and float(info["forks_found" if not join else "merges_found"]) == 1.0, (join, small, info)
        assert float(info["stride_error"]) < 0.02 and abs(float(info["stride_plain"]) - RD.STEP) < 0.02, (join, info)      # (a stride is a chord: shorter than the way around a corner)
        # the way every step was asked with: straight ahead until the trace stands on (or at most NEAR before) a fork, from then on the way taken at the last such fork
        dp, pick, stand = dpos.numpy(), batch["dpick"].flatten(0, 1)[keep].numpy(), places.numpy()
        want = np.ones((len(n), 12), np.int64)
        for i, k in np.ndindex(want.shape):
            behind = np.flatnonzero(dp[i] <= stand[i, k] + np.float32(LR.NEAR))
            want[i, k] = pick[i, behind.max()] if len(behind) else 1
        asked = torch.stack(stands.intents, 1).numpy()
        assert np.array_equal(asked, want) and (join or (asked != 1).any()), ("the intent of a step", join, asked, want)
        walk = torch.cat([s0[:, None], s0[:, None] + RD.STEP * torch.arange(1, 13)[None]], 1)                   # a place every STEP: beside the fork, the merge and the end
        _, parts, info = LR.tracker_loss(_Stands(*_stood(batch, walk)), blank, None, batch, 12, noise=False)
        assert float(parts["at"]) > 0.1 and float(info["at_error"]) > 0.3 and float(info["stride_error"]) > 0.3 and float(parts["first"]) > 0.005, (join, parts, info)
        _, parts, _ = LR.tracker_loss(_Stands(*_stood(batch, places, late=1)), blank, None, batch, 12, noise=False)
        assert float(parts["merge" if join else "branch"]) > 0.5, (join, parts)
    # forks close together on a way made by hand: 5.0 and 5.9 m are one place (its step goes the way taken at the LAST of them), 6.8 m is the next place,
    # 1.8 m on, with the branches of its own fork only; the merge at 5.9 m is the first place's; the way ends at 30 m, which is a place, and no step after it
    batch = hand_batch([(5.0, (1, 1, 0), 0), (5.9, (0, 1, 1), 2), (6.8, (1, 1, 0), 0)], merges=[5.9], end=True, length=30)
    places, hit = LR.landing(batch["s0"][0], 12, batch["dpos"][0], batch["mpos"][0], torch.tensor([30.0]), batch["end"][0])
    assert torch.allclose(places, row(0.0, 3.0, 5.0, 6.8, 9.8, 12.8, 15.8, 18.8, 21.8, 24.8, 27.8, 30.0, 33.0), atol=1e-4), places
    assert hit.tolist() == [[False, True, True] + [False] * 7 + [True, False]], hit
    stands = _Stands(*_stood(batch, places))
    assert stands.says[2][0, :3].gt(0).tolist() == [[False, False, False], [True, True, True], [True, True, False]] and stands.says[3][0, :3].gt(0).tolist() == [False, True, False]
    assert stands.says[1][0].gt(0).tolist() == [True] * 11 + [False], "the hand-made answers: goes on up to the end"
    _, parts, info = LR.tracker_loss(stands, blank, None, batch, 12, noise=False)
    small = {k: float(parts[k]) for k in ("on", "branch", "merge", "progress", "at", "first", "curve", "head", "smooth")}      # (a straight way: the curve lies on it)
    assert max(small.values()) < 1e-3 and float(info["at_error"]) < 1e-3 and float(info["forks_found"]) == 1.0 and float(info["merges_found"]) == 1.0, (small, info)
    assert float(info["stride_error"]) < 1e-4 and abs(float(info["stride_plain"]) - RD.STEP) < 1e-4 and abs(float(info["stride_hit"]) - (2.0 + 1.8 + 2.2) / 3) < 1e-4, info
    assert torch.stack(stands.intents, 1)[0].tolist() == [1, 1, 2] + [0] * 9, stands.intents
    # a step is asked for its place as far as its stride reaches, from where the trace stood: the trace stands at 4 m instead of 6 (a step of 1 m: 2 short),
    # so the fork at 9 m is 5 m on, further than HIGH = 4.8. On the fork it is 0.2 m past what it was asked for and 0 from the fork; at 8.8 m the reverse
    batch = hand_batch([(9.0, (0, 1, 1), 1)])
    sl1 = lambda x: 0.5 * x * x if abs(x) < 1 else abs(x) - 0.5  # noqa: E731  (smooth L1, beta 1)
    short = sl1(2.0)                                                         # the 2 m the short step lacks
    for stand, over, off in ((9.0, 0.2, 0.0), (8.8, 0.0, 0.2)):
        places = row(0.0, 3.0, 4.0, *(stand + 3.0 * k for k in range(10)))
        _, parts, info = LR.tracker_loss(_Stands(*_stood(batch, places)), blank, None, batch, 12, noise=False)
        want = dict(progress=(short + sl1(over)) / 12, at=over**2, first=LR.TRACK["progress"] * (short + sl1(over)) / 12)      # (`at`: smooth L1 with beta 0.5, one step)
        assert all(abs(float(parts[k]) - v) < 1e-4 for k, v in want.items()) and abs(float(info["at_error"]) - off) < 1e-4, (stand, {k: float(parts[k]) for k in want}, want, info)
        assert max(float(parts[k]) for k in ("on", "branch", "merge")) < 1e-3, (stand, parts)
    # ... and a plain step for one STEP from where the trace stood, the start as it was disturbed along the way (drawn here as `tracker_loss` draws it:
    # across, then along)
    batch, noise = hand_batch(s0=10.0, length=60), dict(LR.START_NOISE)
    places = row(*(10.0 + 3.0 * k for k in range(13)))
    LR.START_NOISE.update(across=0.0, heading=0.0, keep_curve=1.0)
    try:
        torch.manual_seed(8)
        _, parts, _ = LR.tracker_loss(_Stands(*_stood(batch, places)), blank, None, batch, 12, noise=True)
    finally:
        LR.START_NOISE.update(noise)
    torch.manual_seed(8)
    torch.randn(1, 1)
    shift = float(torch.randn(1, 1)) * noise["along"]
    assert abs(shift) > 0.05 and abs(float(parts["progress"]) - sl1(shift) / 12) < 1e-4, ("a first step of 3 m - the start's shift", shift, parts["progress"])


def test_groups_without_the_tracer_are_unchanged():
    class Net:
        head = torch.nn.Linear(2, 2)
        road = None

        def node_params(self):
            return []

        def trainable(self):
            return []

        def pyr_params(self):
            return []

    a = argparse.Namespace(ctx=None, node_lr_mult=1.0, train_pyr=0, pyr_lr_mult=1.0)
    flat = J.param_groups(Net(), a)
    assert isinstance(flat, list) and all(isinstance(p, torch.nn.Parameter) for p in flat) and len(flat) == 2
    Net.road = torch.nn.Linear(3, 3)
    groups = J.param_groups(Net(), a)
    assert [len(g["params"]) for g in groups] == [2, 2], groups
    b = argparse.Namespace(ctx=None, node_lr_mult=1.0, train_pyr=1, pyr_lr_mult=1.0)        # the champion's path (the pyramid trains)
    Net.road = None
    without = J.param_groups(Net(), b)
    Net.road = torch.nn.Linear(3, 3)
    with_ = J.param_groups(Net(), b)
    assert len(without) == 2 and len(with_) == 3 and [len(g["params"]) for g in with_[:2]] == [len(g["params"]) for g in without] and len(with_[2]["params"]) == 2, with_


def main():
    for f in (test_schedule, test_head_and_loss, test_tracker_loss_alone_reaches_the_pyramid, test_a_head_that_reads_the_tokens, test_the_windows_of_a_read,
              test_the_rows_as_the_grid, test_a_step_that_lands, test_groups_without_the_tracer_are_unchanged):
        f()
        print(f.__name__, "ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
