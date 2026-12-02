"""Spec test of the road tokens' targets and their loss (D200, PLAN_road_tokens.md sections 3 and 6, gate G1 part 1): the cell graph on synthetic roads (the self-tests of
`road_cells` and of the pixel targets it follows), the loss (the gradient reaches every output, a perfect output costs next to nothing and scores 1, zero logits cost the
BCE value computed by hand, a neighbour outside the window costs nothing, the weights, the scores), and, where the GT road store is readable, the cell graph of real TRAIN
frames (shapes, values) with its statistics. CPU, seconds; the real-data part needs the data and prints `skipped: <reason>` without it.
    python -P -m lane_center.net.tests.test_road_cells
"""
import math
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                  # CPU only

import numpy as np  # noqa: E402
import torch  # noqa: E402

import GtGenerator  # noqa: E402
from lane_center.net.loss import loss_context as LRT  # noqa: E402
from lane_center.net.prep import road_cells as RC  # noqa: E402
from lane_center.net.prep import road_targets as RT  # noqa: E402
from lane_center.training import bflc_paths as BP  # noqa: E402

LN2 = math.log(2.0)


def line(a, b):
    return np.linspace(a, b, int(round(np.hypot(*np.subtract(b, a)))) + 1)


def crossing():
    """two roads that cross in the cell [12, 12]: every target is 0 or 1"""
    return RC.cell_graph([line((1, -50), (1, 50)), line((-50, 1), (50, 1))], {0: [], 1: []}, {})


def two_way():
    return RC.cell_graph([line((1.5, -50), (1.5, 50)), line((-1, 50), (-1, -50))], {0: [], 1: []}, {})


def fork():
    """a road that splits into a straight and a turn (the targets of the direction bins are fractional)"""
    ox, oy = 0.3, 0.1
    roads = [line((ox, oy - 50), (ox, oy)), line((ox, oy + 10), (ox, 49.1)), line((ox + 6, oy + 8), (ox + 30, oy + 40))]
    curves = {(0, 1): line((ox, oy), (ox, oy + 10)), (0, 2): line((ox, oy), (ox + 6, oy + 8))}
    return RC.cell_graph(roads, {0: [1, 2], 1: [], 2: []}, curves)


def sign(t):
    """logits +-20 at the 0 / 1 targets"""
    return t * 40 - 20


def perfect(rt):
    return dict(exist=sign(rt["exist"]), dir=sign(rt["dir"]), flags=sign(rt["flags"]), off=rt["off"].clone(), succ=sign(rt["succ"]))


def test_gradient():
    torch.manual_seed(0)
    rt = RC.stack([crossing(), fork()])
    assert rt["flags"].sum() == 2 and rt["flags"][0, 2].sum() == 1 and rt["flags"][1, 0].sum() == 1, "the batch holds a crossing and a fork"
    ro = {k: torch.randn(v.shape, requires_grad=True) for k, v in rt.items() if k != "off"}
    ro["off"] = (2 * torch.randn(rt["off"].shape).tanh()).requires_grad_()
    loss, info = LRT.road_cell_loss(ro, rt)
    assert loss.dtype == torch.float32 and loss.ndim == 0 and torch.isfinite(loss)
    assert list(info) == list(LRT.WEIGHTS) + ["total"] and all(isinstance(v, float) and math.isfinite(v) for v in info.values())
    assert abs(info["total"] - loss.item()) < 1e-4 and abs(info["total"] - sum(LRT.WEIGHTS[k] * info[k] for k in LRT.WEIGHTS)) < 1e-4
    loss.backward()
    for k, v in ro.items():
        assert v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum() > 0, f"no gradient at {k}"
    half = LRT.road_cell_loss({k: v.detach().half() for k, v in ro.items()}, rt)[0]
    assert half.dtype == torch.float32 and abs(half.item() - loss.item()) < 0.05, "half-precision outputs are read in float32"
    s = LRT.cell_scores(ro, rt)
    assert list(s) == ["exist_f1", "succ_f1", "succ_pred", "succ_true"] and all(isinstance(v, float) and math.isfinite(v) for v in s.values())


def test_values():
    rt = RC.stack([crossing(), two_way()])
    assert all(((rt[k] < 1e-6) | (rt[k] > 0.999999)).all() for k in ("exist", "dir", "flags", "succ")), "binary targets"
    P, M = float(rt["exist"].sum()), rt["exist"].numel()
    # a perfect output: next to no loss, F1 1, as many successors as true ones, and a neighbour outside the window costs nothing
    ro = perfect(rt)
    outside = LRT.neighbour_mask(rt["exist"].device) == 0
    assert outside.any() and (rt["succ"][:, outside] == 0).all(), "no target successor leads out of the window"
    ro["succ"] = torch.where(outside, torch.full_like(ro["succ"], 20.0), ro["succ"])
    loss, info = LRT.road_cell_loss(ro, rt)
    s = LRT.cell_scores(ro, rt)
    assert float(loss) < 1e-4 and max(info[k] for k in LRT.WEIGHTS) < 1e-4, info
    assert s["exist_f1"] == 1.0 and s["succ_f1"] == 1.0 and abs(s["succ_pred"] - s["succ_true"]) < 1e-6 and abs(s["succ_true"] - float(rt["succ"].sum()) / P) < 1e-6, s
    # all logits 0: the BCE values by hand (the focal loss at p = 0.5, ln 2 for every other bit, the L1 of the offset to 0)
    zero = {k: torch.zeros_like(v) for k, v in rt.items()}
    loss, info = LRT.road_cell_loss(zero, rt)
    want = dict(exist=LN2 * 0.25 * (LRT.ALPHA * P + (1 - LRT.ALPHA) * (M - P)) / P, dir=LN2, flags=LN2, succ=LN2, off=float((rt["off"].abs().sum(1) * rt["exist"]).sum()) / P)
    assert all(abs(info[k] - want[k]) < 1e-5 for k in want), (info, want)
    total = sum(LRT.WEIGHTS[k] * want[k] for k in want)
    assert abs(float(loss) - total) < 1e-5 and abs(info["total"] - total) < 1e-5 and LRT.WEIGHTS == dict(exist=1.0, dir=1.0, off=0.5, flags=1.0, succ=1.0)
    only = LRT.road_cell_loss(zero, rt, dict(exist=0.0, dir=0.0, off=0.0, flags=0.0, succ=2.0))
    assert abs(float(only[0]) - 2 * LN2) < 1e-5 and abs(only[1]["exist"] - want["exist"]) < 1e-5, "the weights scale the parts; the info stays unweighted"
    s = LRT.cell_scores(zero, rt)
    assert abs(s["exist_f1"] - 2 * P / (P + M)) < 1e-6, "everything predicted: tp = P, fp = M - P"
    # one cell missed, one successor missed: the F1 and the mean numbers
    ro = perfect(rt)
    (b, i, j), = np.argwhere(rt["exist"].numpy() > 0)[:1].tolist()
    ro["exist"][b, i, j] = -20.0
    k = int(np.flatnonzero(rt["succ"][b, :, i, j].numpy() > 0)[0])
    ro["succ"][b, k, i, j] = -20.0
    s = LRT.cell_scores(ro, rt)
    assert abs(s["exist_f1"] - 2 * (P - 1) / (2 * (P - 1) + 1)) < 1e-6 and abs(s["succ_pred"] - (s["succ_true"] - 1 / P)) < 1e-6 and s["succ_f1"] < 1.0, s
    # an empty frame: finite, nothing at the cells with a road, F1 1 for the empty output
    rt = RC.stack([RC.cell_graph([], {}, {})])
    loss, info = LRT.road_cell_loss({k: torch.zeros_like(v) for k, v in rt.items()}, rt)
    assert math.isfinite(float(loss)) and info["dir"] == info["off"] == info["flags"] == info["succ"] == 0.0, info
    assert LRT.cell_scores({k: torch.full_like(v, -20.0) for k, v in rt.items()}, rt)["exist_f1"] == 1.0


def test_real_data():
    try:
        GtGenerator.road_signature()
    except Exception as e:  # noqa: BLE001 - any failure of the store is a reason to skip
        print(f"skipped: the GT road store is not readable ({type(e).__name__}: {e})")
        return
    if not os.path.isfile(os.path.join(BP.ROOT, "data", "splits.json")):
        print("skipped: data/splits.json is missing")
        return
    try:
        tokens = RC.train_tokens(5)
    except OSError as e:
        print(f"skipped: the TRAIN frames are not readable ({type(e).__name__}: {e})")
        return
    assert len(tokens) == 5, "no TRAIN frame with a stored road level"
    inside = LRT.neighbour_mask("cpu").numpy()
    for t in tokens:
        g = RC.cells_of_token(t)
        assert {k: v.shape for k, v in g.items()} == dict(exist=(25, 25), dir=(16, 25, 25), flags=(3, 25, 25), off=(2, 25, 25), succ=(8, 25, 25)), t
        assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in g.values()), t
        assert all(np.isin(g[k], (0, 1)).all() for k in ("exist", "flags", "succ")) and g["dir"].min() >= 0 and g["dir"].max() <= 1 and np.abs(g["off"]).max() <= 2.0, t
        assert not (g["succ"] * (1 - inside)).any() and not (g["succ"].sum(0) * (1 - g["exist"])).any() and not (g["dir"].sum(0) * (1 - g["exist"])).any(), t
        assert not (g["flags"].sum(0) * (1 - g["exist"])).any() and not (np.abs(g["off"]).sum(0) * (1 - g["exist"])).any(), t
    b = RC.stack([RC.cells_of_token(t) for t in tokens])
    assert b["exist"].shape == (5, 25, 25) and b["succ"].shape == (5, 8, 25, 25)
    loss, _ = LRT.road_cell_loss({k: torch.zeros_like(v) for k, v in b.items()}, b)
    assert torch.isfinite(loss)
    s = RC.cell_statistics(200)
    assert s["frames"] > 0 and all(math.isfinite(v) for v in s.values()) and 0 < s["road_cells"] < 1, s
    pc = lambda k: f"{100 * s[k]:.1f} %"  # noqa: E731
    print(f"cell graph of {s['frames']} TRAIN frames (road level {GtGenerator.road_signature()}): {pc('road_cells')} of the 625 cells have a road; of these cells "
          f"{pc('multi_line')} have two or more lines through them, {s['succ_mean']:.2f} successor bits on average, flags: fork {pc('fork')}, merge {pc('merge')}, "
          f"crossing {pc('crossing')} (two or more successor / predecessor cells whatever the direction: {pc('fork_any')} / {pc('merge_any')})")


def main():
    RT._selftest()
    RC._selftest()
    for t in (test_gradient, test_values, test_real_data):
        t()
        print(t.__name__, "ok", flush=True)
    print("test_road_cells ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
