"""The lane path replayed as a CUDA graph (`lane_replay`, E488) gives the eager path's outputs bit for bit, and the close-token step's flag pick is the one of
before its index list went (`qthin.soft_nms`). The first part runs on the CPU; the replay needs a GPU and a stored run (default: the champion's seed 0).
A run with a road head: the tracer's graphs with the network part replayed (`lane_replay.Roads`) are the eager ones (`LaneNet.roads`), node for node.
A run with the carried state: the state's own step on the GPU and in the clock (`timed_with_state`, E503).
The same run with the open-end layer in its head (E490): replay = eager, and the layer moves links.

    python -P -m lane_center.net.tests.test_replay [run [frames]]"""
import os
import sys

import torch

from lane_center.net.model import qthin as QTH
from lane_center.training import bflc_paths as BP


def flags_as_before():
    """the protection of a token = the larger of its split and merge flag, values and gradients, as the index list gave them (ties included)"""
    torch.manual_seed(0)
    f = torch.rand(3, 40, 8)
    f[0, :5, QTH.SPLIT] = f[0, :5, QTH.MERGE]                                # ties
    a, b = f.clone().requires_grad_(), f.clone().requires_grad_()
    old, new = a[..., [QTH.SPLIT, QTH.MERGE]].amax(-1), torch.maximum(b[..., QTH.SPLIT], b[..., QTH.MERGE])
    w = torch.rand_like(old)
    (old * w).sum().backward()
    (new * w).sum().backward()
    assert torch.equal(old, new) and torch.equal(a.grad, b.grad), "the flag pick changed"
    tk = dict(e=torch.randn(2, 30), pos=torch.rand(2, 30, 2) * 20, dirv=torch.nn.functional.normalize(torch.randn(2, 30, 2), dim=-1), valid=torch.rand(2, 30) > 0.2, flags_p=torch.rand(2, 30, 8))
    out = QTH.soft_nms(tk, QTH.PRESETS["dir14"])
    r = tk["pos"][:, :, None] - tk["pos"][:, None]                           # the step itself, with the old pick, written out
    dj = tk["dirv"][:, None]
    rr = (((r * dj).sum(-1) / 1.4).square() + ((dj[..., 0] * r[..., 1] - dj[..., 1] * r[..., 0]) / 1.4).square() + 1e-8).sqrt()
    i = torch.arange(30)
    ei, ej = tk["e"][:, :, None], tk["e"][:, None]
    gate = ((ej > ei) | ((ej == ei) & (i[None, None, :] < i[None, :, None]))) & ((tk["dirv"] @ tk["dirv"].transpose(1, 2)) > QTH.SAME) & tk["valid"][:, None, :]
    x = 12.0 * (torch.sigmoid((1.0 - rr) / 0.02) * gate).amax(-1) * (1.0 - tk["flags_p"][..., [QTH.SPLIT, QTH.MERGE]].amax(-1))
    want = torch.where(x > 1e-6, -x - torch.logaddexp(torch.log(-torch.expm1(torch.where(x > 1e-6, -x, torch.full_like(x, -1.0)))), -tk["e"]), tk["e"])
    assert torch.equal(out["e"], want), "the close-token step changed"


def replayed(run, n):
    import numpy as np
    from lane_center.net.model import lane_net as LN
    from lane_center.net.model import lane_replay as LRP
    from lane_center.net.prep import lane_tok_data as LT
    net = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, run, "model.pt"))[0].cuda()
    td = LT.TokData("val", res=2.0, feats=True, tables=False, carried=net.b.carried)
    xs = [td[int(i)]["x"][None].cuda() for i in np.linspace(0, len(td) - 1, n).astype(int)]
    for bf16 in (True, False):
        fast = LRP.Replay(net, xs[0].shape, bf16)
        for k, x in enumerate(xs):
            off = LRP.check(net, fast, x)
            assert not off, f"{run}, frame {k}, bf16 {bf16}: the replay differs from the eager path in {off}"
        first = {k: v.clone() for k, v in fast(xs[0]).items() if torch.is_tensor(v)}
        fast(xs[-1])
        assert LRP.differing(first, fast.delivered) and not LRP.differing(first, fast(xs[0])), "a replay reads its input: another frame, another output; the same frame, the same"
    return len(xs)


def ends_replayed(run, n):
    """E490: the network of `run` with the open-end layer in its head (`jtoken.open_ends` at the card's settings, as a layered import's args give it): the
    replay is the eager path bit for bit, and the layer changes the head's wiring"""
    import numpy as np
    from lane_center.net.model import lane_net as LN
    from lane_center.net.model import lane_replay as LRP
    from lane_center.net.prep import lane_tok_data as LT
    net = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, run, "model.pt"))[0].cuda()
    td = LT.TokData("val", res=2.0, feats=True, tables=False, carried=net.b.carried)
    xs = [td[int(i)]["x"][None].cuda() for i in np.linspace(0, len(td) - 1, n).astype(int)]
    net.head.ends = None                                                    # a run may deliver with the layer already
    plain = [LRP.forward(net, x, False)[0]["logp"].clone() for x in xs]
    net.head.ends = dict(sigma=0.01, flag=0.5, t_short=0.3, t_long=0.2, keep=0.6)
    for bf16 in (True, False):
        fast = LRP.Replay(net, xs[0].shape, bf16)
        for k, x in enumerate(xs):
            off = LRP.check(net, fast, x)
            assert not off, f"{run} with open_ends, frame {k}, bf16 {bf16}: the replay differs from the eager path in {off}"
    layered = [LRP.forward(net, x, bf16)[0]["logp"] for x in xs for bf16 in (True, False)]
    assert all(bool(torch.isfinite(lp[..., :-1].exp()).all() and torch.isfinite(lp[..., -1]).all()) for lp in layered), "the layer gives a non-finite wiring"
    # pairs whose probability fell by more than 0.1 (cuts in part included; not a count of cut links: task 6 of E490 counts those)
    moved = sum(int(((LRP.forward(net, x, False)[0]["logp"][..., :-1].exp() - p[..., :-1].exp()).abs() > 0.1).sum()) for x, p in zip(xs, plain))
    assert moved, "the layer moves no link of these frames: nothing was compared"
    return moved


def timed_with_state(run, n):
    """E499, a network with the carried state: the predict step's clock (`lane_predict.measure_cost`) holds the state's own step, on the GPU the step gives what the stored states give (a drive of `n`
    frames of one scene from its first one, the real motion), and the replay is still the eager path"""
    import json
    import numpy as np
    from lane_center.evaluation import lane_predict as LPR
    from lane_center.net.model import lane_net as LN
    from lane_center.net.prep import carried as CR
    from lane_center.net.prep import lane_tok_data as LT
    net = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, run, "model.pt"))[0].cuda()
    td = LT.TokData("val", res=2.0, feats=True, tables=False, carried=CR.DELIVERED)
    P = CR._poses(td.tokens, json.load(open(os.path.join(BP.ROOT, "data", "splits.json")))["scenes"]["val"])
    drive = sorted((i for i in range(len(P)) if P[i][1] == P[0][1]), key=lambda i: P[i][2])[:n]
    last = before = None
    for i in drive:
        x = td[i]["x"].cuda()
        last, y = CR.advance(last, x[:CR.C], None if last is None else np.linalg.inv(before) @ P[i][0])
        assert torch.allclose(y.float(), x.float(), atol=2e-2), f"frame {i}: a live system's state is not the stored one"
        before = P[i][0]
    steps, advance = [], CR.advance
    CR.advance = lambda *a: steps.append(1) or advance(*a)
    try:
        ms, cost = LPR.measure_cost(net, td, drive * 3, replay=True)
    finally:
        CR.advance = advance
    warm = min(LPR.WARMUP, 3 * len(drive))
    assert len(steps) == warm + 2 * 3 * len(drive), f"{len(steps)} state steps for {warm} warm-up frames, {3 * len(drive)} timed ones and as many of the step alone: the clock does not hold the step"
    assert len(ms) == 3 * len(drive) and cost["replay_checked"] > 0 and 0.0 < cost["state_ms"] < min(ms), (cost, min(ms))
    return len(drive), cost["state_ms"], float(np.median(ms))


def roads_replayed(net, xs):
    """the tracer's graphs of a network with a road head: replayed against eager, with and without the marks; another frame, another graph"""
    from lane_center.net.model import lane_replay as LRP
    from lane_center.net.model import road_readout as RR
    fast, drawn = LRP.Roads(net, xs[0].shape), 0
    for d in (RR.LANE_MARKS, RR.LANE_DECODE):
        for k, x in enumerate(xs):
            assert not LRP.roads_check(net, fast, x, d), f"frame {k}, marks {d['marks']}: the replayed tracer's graph is not the eager one"
        drawn += sum(len(fast(x, d)[0]["pts"]) for x in xs)
    assert drawn, "no frame with a graph: nothing was compared"
    a, b = fast(xs[0], RR.LANE_MARKS)[0], fast(xs[-1], RR.LANE_MARKS)[0]
    assert a["pts"].shape != b["pts"].shape or not (a["pts"] == b["pts"]).all(), "a replay reads its input: another frame, another graph"


def main(argv):
    flags_as_before()
    if not torch.cuda.is_available():
        print("test_replay ok (the flag pick; no GPU: the replay itself is not tested)")
        return 0
    run = argv[0] if argv else "E477.forkall_s0"
    n = replayed(run, int(argv[1]) if len(argv) > 1 else 12)
    print(f"test_replay ok: {run}, {n} VAL frames, bf16 and float32: every output of the replayed path is the eager path's bit for bit")
    moved = ends_replayed(run, n)
    print(f"test_replay ok: {run} with the open-end layer (E490), the same frames: the replay is the eager path bit for bit, the wiring finite; {moved} pairs "
          f"fall by more than 0.1")
    import numpy as np
    from lane_center.net.model import lane_net as LN
    from lane_center.net.prep import lane_tok_data as LT
    net = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, run, "model.pt"))[0].cuda()
    if net.b.carried:
        k, state, ms = timed_with_state(run, n)
        print(f"test_replay ok: {run}, the carried state: a live system's step on {k} frames of a drive gives the stored states; the clock holds it ({state:.2f} of {ms:.2f} ms, not a quiet measurement)")
    if net.road is not None:
        td = LT.TokData("val", res=2.0, feats=True, tables=False, carried=net.b.carried)
        roads_replayed(net, [td[int(i)]["x"][None].cuda().float() for i in np.linspace(0, len(td) - 1, n).astype(int)])
        print(f"test_replay ok: {run}, the tracer's graphs of {n} VAL frames, with and without the marks: the replayed network part gives the eager graphs")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
