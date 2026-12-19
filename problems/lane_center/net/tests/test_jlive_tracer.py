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


def toy_batch(frames=2, paths=4):
    """a lane that splits into a straight and a right branch, as the tracer's targets"""
    line = lambda a, b: np.linspace(a, b, int(np.hypot(*np.subtract(b, a))) + 1)  # noqa: E731
    gt = dict(roads=[line((0, -30), (0, 0)), line((0, 10), (0, 40)), line((10, 10), (40, 10))], conn=np.array([(0, 1), (0, 2)]), curves=[line((0, 0), (0, 10)), line((0, 0), (10, 10))])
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
    """a batch whose frames all have their paths rolls out without the indexed writes and reads (`road.spread`, `loss_road.GRID`): the same loss and the
    same gradients bit for bit, for the head of before and for every head that reads the tokens; a batch with a path missing takes the indexed way"""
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
        assert all((a is None and b is None) or torch.equal(a, b) for a, b in zip(got[0][1], got[1][1])), f"{name}: the rows as the grid give another gradient"
        short = {k: v.clone() for k, v in batch.items()}
        short["ok"][1, -1] = False                                           # a frame with a path less: the rows are no grid
        loss, _, _ = LR.tracker_loss(head, *head(P), short, 6, noise=False, tok=head.token_cache(toy_tokens()) if name else None)
        assert torch.isfinite(loss) and float(loss) != float(got[0][0]), name
    x = torch.arange(24.0).view(6, 4)
    frame, slot = torch.tensor([0, 0, 0, 1, 1, 1]), torch.tensor([0, 1, 2, 0, 1, 2])
    assert torch.equal(JTR.RD.spread(x, frame, None, 2, 3), JTR.RD.spread(x, frame, slot, 2, 3)) and torch.equal(JTR.RD.rows(x.view(2, 3, 4), frame, None), JTR.RD.rows(x.view(2, 3, 4), frame, slot))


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
              test_the_rows_as_the_grid, test_groups_without_the_tracer_are_unchanged):
        f()
        print(f.__name__, "ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
