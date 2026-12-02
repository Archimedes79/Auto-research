"""Test of the pyramid review (`evaluation/pyramid_review.py`) on a synthetic lane: the perfect map reads as perfect, a shifted heading and a shifted position read as such,
and the inside / outside split puts the numbers into the right zone. python -P -m lane_center.evaluation.tests.test_pyramid_review"""
import numpy as np
import torch

from lane_center.evaluation import pyramid_review as PR
from lane_center.net.prep import targets as TG


def _batch():
    ys = torch.linspace(-45.0, 45.0, 181)
    g = torch.stack([torch.full((181,), 0.4), ys], 1)[None]                           # a lane along y at x = 0.4 (a cell centre at 0.5: offsets inside +-0.5), heading +y
    t = torch.tensor([0.0, 1.0]).expand(181, 2)[None]
    b = dict(g05=g, t05=t, lines_mask=torch.zeros(1, 3, 200, 200), events1=torch.zeros(1, 6, 100, 100), road2=torch.zeros(1, 2, 50, 50))
    return b


def _perfect(b, head_shift_deg=0.0, off_shift=0.0):
    d, off, head, _ = TG.cell_targets(b["g05"], b["t05"], n=100)
    c1 = torch.zeros(1, 12, 100, 100)
    c1[:, 0] = torch.where(d <= 0.75, torch.tensor(8.0), torch.tensor(-8.0))
    a = torch.deg2rad(torch.tensor(head_shift_deg))
    hx, hy = head[:, 0], head[:, 1]
    c1[:, 1] = hx * torch.cos(a) - hy * torch.sin(a)
    c1[:, 2] = hx * torch.sin(a) + hy * torch.cos(a)
    c1[:, 3:5] = torch.atanh(((off + off_shift) / 0.5).clamp(-0.99, 0.99))
    c1[:, 6:] = -8.0
    return dict(centre1=c1, lines05=torch.full((1, 6, 200, 200), -8.0), road2=torch.full((1, 2, 50, 50), -8.0))


def test_perfect_and_shifted():
    b = _batch()
    ins = torch.zeros(1, 100, 100, dtype=torch.bool)
    ins[:, :, 60:] = True                                                             # the cells with y >= 10 m are "inside"
    for shift, off in ((0.0, 0.0), (40.0, 0.0), (0.0, 0.2)):
        acc = PR.new_acc()
        PR.accumulate(acc, _perfect(b, shift, off), b, ins)
        r = PR.summarize(acc)
        for z in PR.ZONES:
            assert r[z]["n_matched"] > 0 and r[z]["recall"] > 0.99 and r[z]["precision"] > 0.99, (z, r[z])
            if shift == 0.0 and off == 0.0:
                assert r[z]["head_med"] < 0.5 and r[z]["head_gt30"] == 0.0 and r[z]["pos_med"] < 0.02, r[z]
            if shift == 40.0:
                assert abs(r[z]["head_med"] - 40.0) < 0.5 and r[z]["head_gt30"] == 1.0, r[z]
            if off:
                assert r[z]["pos_med"] > 0.1, r[z]
        assert r["road_iou"] == 0.0                                                    # no road in the target and none predicted: 0 / 1 -> 0, never a crash
    # the zones: a map that is right outside and empty inside has the recall of 0 only inside
    P = _perfect(b)
    P["centre1"][:, 0][:, :, 60:] = -8.0
    acc = PR.new_acc()
    PR.accumulate(acc, P, b, ins)
    r = PR.summarize(acc)
    assert r["outside"]["recall"] > 0.99 and r["inside"]["recall"] == 0.0 and r["inside"]["f1"] == 0.0, (r["outside"], r["inside"])


if __name__ == "__main__":
    np.random.seed(0)
    test_perfect_and_shifted()
    print("test_pyramid_review ok")
