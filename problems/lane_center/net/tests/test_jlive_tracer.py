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
    for f in (test_schedule, test_head_and_loss, test_tracker_loss_alone_reaches_the_pyramid, test_groups_without_the_tracer_are_unchanged):
        f()
        print(f.__name__, "ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
