"""Test of the lane head as one module (`net/model/qgraph.QGraph`) with its loss (`net/loss/loss_qgraph.qgraph_loss`) on a toy batch of the real shapes: every
phase gives a finite loss, the gradient reaches the trainable groups of the phase and none of its frozen stages, with and without the Matrix-NMS layer; a stored
run's args with a removed option at its off value build the head, another value is refused (`from_args`). CPU, about a minute.

The additions of the sigma chain to the pyramid (E293, PLAN_sigma_chain.md 6.5), each with a known answer and a textual mutant that must fail it (`mutated`,
`killed`): `zero_init` (off = today's keys; on = those + 9 tensors; the maps and the node stage's outputs equal bit for bit, also under bf16 autocast; the
parameters), `attention` (the relative-position bias by hand), `logb1` (the scale starts at 0.3 m), `pixel_nll` (the Laplace NLL of the pixel scale by hand, r
detached, the residual across the line), `phase10` (only the additions train), `args` (`from_args`)."""
import hashlib
import math
import types

import numpy as np
import torch

from lane_center.net.prep import lane_gt_data as LD
from lane_center.net.prep import map_sim as MS
from lane_center.net.prep import qtargets as QT
from lane_center.net.prep import targets as TG
from lane_center.net.loss import loss_qgraph as LQG
from lane_center.net.loss import losses as GL
from lane_center.net.loss.loss_qgraph import qgraph_loss
from lane_center.net.model import pyramid as PY
from lane_center.net.model import qfuse as QF
from lane_center.net.model import qgraph as QG
from lane_center.net.model.qgraph import PHASE_FROZEN, PHASE_TRAIN, REMOVED, QGraph, from_args, trainable_params
from lane_center.net.tests.merged_source import merged

# today's QGraph (width-independent): the number of state-dict keys and the hash of the sorted list (before E293: no key may be added to the off network)
OFF_KEYS = (192, "28c585353ee9b5e5")
ADDED = {"pyr.ctx4.norm.weight", "pyr.ctx4.norm.bias", "pyr.ctx4.qkv.weight", "pyr.ctx4.qkv.bias", "pyr.ctx4.proj.weight", "pyr.ctx4.proj.bias", "pyr.ctx4.bias",
         "pyr.logb1.weight", "pyr.logb1.bias"}


def toy_batch(B=2):
    """a synthetic batch with the real shapes (two lane pieces A -> B along x = 0, two window events)"""
    ys = lambda a, b: np.stack([np.zeros(int((b - a) / 0.5) + 1), np.arange(a, b + 1e-9, 0.5)], 1)
    A_ = QT._piece("A", ys(-40, 0), succ=["B"], start_open=True)
    B_ = QT._piece("B", ys(0, 40), pred=["A"], end_open=True)
    ev = [dict(type="window", io="in", pos=[0.0, -40.0], **{"in": [], "out": ["A"]}, dirs_in=[], dirs_out=[[0, 1]], partial=False),
          dict(type="window", io="out", pos=[0.0, 40.0], **{"in": ["B"], "out": []}, dirs_in=[[0, 1]], dirs_out=[], partial=False)]
    g = dict(pieces=[A_, B_], events=ev, lines=dict(lane_divider=[], road_divider=[], boundary=[]), sample="x")
    nt = QT.node_table(g)
    gt = QT.grid_targets(nt)
    lk, lkl = QT.link_array(nt)
    mp = MS.make_map(g, "exact")
    pm, pr = MS.piece_targets(g, mp), MS.road_targets(g, mp)
    item = dict(x=torch.randn(39, 200, 200).half(), row=0, k=0, token="t", lk=torch.from_numpy(lk), lk_long=torch.from_numpy(lkl), piece_map=pm, piece_road=pr,
                mp=mp, n_pieces=2,
                g05=torch.from_numpy(np.concatenate([p["pts"] for p in g["pieces"]]).astype(np.float32)), t05=torch.zeros(len(A_["pts"]) + len(B_["pts"]), 2),
                lines_mask=torch.zeros(3, 200, 200), lines_dist=torch.full((3, 200, 200), 2.0), events1=torch.zeros(6, 100, 100), road2=torch.zeros(2, 50, 50))
    item["t05"][:, 1] = 1.0
    item.update({k: torch.from_numpy(v) for k, v in gt.items()})
    item["lk_scale"] = torch.full((len(lk), 2), float("nan"))
    b = LD.collate([item] * B)
    b["lk_scale"] = torch.full((B, b["lk"].shape[1], 2), float("nan"))
    return b


def main():
    from lane_center.net.prep import targets as TG
    TG._selftest()                                                  # the cell targets, also the GPU's fast distance against cdist bit for bit
    torch.manual_seed(0)
    B = 2
    m = QGraph(width=16, f05=16, d=32)
    b = toy_batch(B)
    for phase in (2, 3, 4, 5, 6, 7, 9):
        m.zero_grad()
        loss, info = qgraph_loss(m, b, phase)
        assert torch.isfinite(loss), (phase, info)
        loss.backward()
        ps = trainable_params(m, phase)
        got = sum(float(p.grad.abs().sum()) for p in ps if p.grad is not None)
        assert got > 0, f"phase {phase}: no gradient reaches the trainable parameters"
        frozen_got = [n for n in PHASE_FROZEN[phase] if any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in {"pyr": m.pyr, "nodes": m.nodes, "links": m.links}[n].parameters())]
        assert not frozen_got, f"phase {phase}: frozen stage {frozen_got} got a gradient"
        print("phase", phase, "loss", round(float(loss), 3), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in list(info.items())[:8]})
    # E292: the Matrix-NMS layer: no new parameters, every phase finite, the gradient reaches the trainable groups, none the frozen ones (phase 9 included)
    mm = QGraph(width=16, f05=16, d=32, soft_nms=["mnms", 1.75, 0.1])
    assert mm.mnms == (1.75, 0.1) and set(mm.state_dict()) == set(m.state_dict())
    # a stored run's args: removed options at their off values load, another value is refused by name
    stored = dict(REMOVED, width=16, soft_nms=["mnms", 1.75, 0.1], phases=[3, 4, 5, 6, 9])
    assert from_args(stored).mnms == (1.75, 0.1) and from_args({}).mnms is None
    for bad in (dict(ends=True), dict(node_loss="zone"), dict(tier_w=[1.0, 0.5, 0.2]), dict(long_match=0.5), dict(sparse=[0.3, 7.5])):
        try:
            from_args(dict(stored, **bad))
        except AssertionError as e:
            assert list(bad)[0] in str(e) and "tag v1" in str(e), e
        else:
            raise RuntimeError(f"accepted the removed option {bad}")
    try:
        QGraph(width=16, f05=16, d=32, soft_nms=(1.5, 0.1, 3))
    except AssertionError as e:
        assert "E277" in str(e) and "tag v1" in str(e), e
    else:
        raise RuntimeError("accepted the soft close-node step of E277")
    mm.load_state_dict(m.state_dict())
    for phase in (3, 4, 5, 6, 7, 9):
        mm.zero_grad()
        loss, info = qgraph_loss(mm, b, phase)
        assert torch.isfinite(loss), ("mnms", phase, info)
        loss.backward()
        assert sum(float(p.grad.abs().sum()) for p in trainable_params(mm, phase) if p.grad is not None) > 0, f"mnms, phase {phase}: no gradient reaches the trainable parameters"
        frozen_got = [n for n in PHASE_FROZEN[phase] if any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in {"pyr": mm.pyr, "nodes": mm.nodes, "links": mm.links}[n].parameters())]
        assert not frozen_got, f"mnms, phase {phase}: frozen stage {frozen_got} got a gradient"
    assert {n for n in PHASE_TRAIN[9]} == {"nodes", "links", "menc", "asg"} and PHASE_FROZEN[9] == ("pyr",)
    print("E292 Matrix-NMS layer ok: every phase finite incl. phase 9, the gradient reaches the trainable groups, none the pyramid")
    node_pos_lateral()
    grid_pos_lateral()
    qgraph_loss_pos(m, b)
    qraster_is_the_tool()
    sigma_chain(b)
    print("test_qgraph ok")


def qraster_is_the_tool():
    """the pixel targets of the loaders are the GT tool's pixel maps (`GtGenerator.pixel_maps`): every name of `net/prep/qraster` gives what the tool gives for the
    same graph and options, `box` and `dilate` reach it, and the tangents of the centre points are those of `qtargets` (the node targets) on a curved piece"""
    import GtGenerator
    from lane_center.net.prep import qraster as QR
    a = np.arange(0.0, np.pi / 2 + 1e-9, 0.05)
    arc = np.stack([10 * np.sin(a), 10 * (1 - np.cos(a)) - 49.5], 1).astype(np.float32)            # reaches y = -49.5: beyond the 48 m box, inside the window
    sq = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    line = lambda pts: dict(pts=pts, start_open=False, end_open=False, corners=[])
    g = dict(frame="lane", half=50.0, pieces=[dict(pts=arc)], events=[dict(type="split", pos=[0.5, -48.5])],
             lines=dict(lane_divider=[line(arc[::3])], road_divider=[], boundary=[line(np.array([[-6, -50], [-6, -30]], np.float32))]),
             areas=dict(road=[dict(exterior=sq(-6, -50, 6, -30), holes=[], area=0.0)], intersection=[dict(exterior=sq(-3, -45, 3, -40), holes=[], area=0.0)]))
    got, want = QR.pixel_targets(g, dilate=2.0), GtGenerator.pixel_maps(g, dilate=2.0)
    for k in ("lines_mask", "lines_dist", "g05", "t05", "events1", "road2"):
        assert np.array_equal(got[k], want[k]) and got[k].dtype == want[k].dtype, k
    mask, dist = QR.lines05(g)
    assert np.array_equal(mask, want["lines_mask"]) and np.array_equal(dist, want["lines_dist"]) and mask.any() and QR.LINES == GtGenerator.PIXEL_LINES
    assert np.array_equal(QR.events1(g), want["events1"]) and QR.events1(g).max() == 1.0 and QR.EVENTS == GtGenerator.PIXEL_EVENTS
    assert np.array_equal(QR.areas2(g, dilate=2.0), want["road2"]) and QR.areas2(g, dilate=2.0)[1].sum() > QR.areas2(g)[1].sum(), "dilate grows the intersections"
    p48, t48 = QR.centre_points(g)
    p50, t50 = QR.centre_points(g, box=50.0)
    assert np.abs(p48[:, 1]).max() < 48.0 < np.abs(p50[:, 1]).max() and len(p50) > len(p48), "box reaches the points between 48 and 50 m"
    keep = np.abs(p50).max(1) < 48.0
    assert np.array_equal(p48, p50[keep]) and np.array_equal(t48, t50[keep]), "box 48 is box 50 without the outer points"
    assert np.allclose(t50, QT._tangents(arc.astype(float)), atol=1e-6), "the tangents of the centre points are those of qtargets"


def grid_pos_lateral():
    """D175: the offset term of the pixel map's loss (`losses.sparse_terms`, the grid head and the pyramid's centre map) with pos='lateral' is the distance across
    the GT line through the nearest point, by hand: zero for an offset slid along the line, the shift for one moved across it; its gradient points across the
    line only; the default is the clipped L1 of before"""
    from lane_center.net.loss import losses as GL
    from lane_center.net.prep import targets as TG
    s = torch.arange(-30.0, 30.0, 0.5)
    c = torch.tensor([0.8, 0.6])                                                                 # a straight lane at an angle to the grid, unit tangent c
    g = (s[:, None] * c + torch.tensor([0.3, -0.2]))[None]
    t = c.expand(len(s), 2)[None].clone()
    m05 = torch.ones(1, len(s))
    d, off_t, head_t, _ = TG.cell_targets(g, t)
    nrm = torch.stack([-c[1], c[0]])
    sp = torch.zeros(1, 5, 100, 100)
    terms = lambda o, pos: GL.sparse_terms(torch.cat([sp[:, :3], o], 1), d, off_t, g, t, m05, head_t=head_t, pos=pos)["off"]  # noqa: E731
    along = off_t + 0.2 * c[:, None, None]
    across = off_t + 0.2 * nrm[:, None, None]
    assert float(terms(along, "lateral")) < 1e-5 and abs(float(terms(across, "lateral")) - 0.2) < 1e-4, (float(terms(along, "lateral")), float(terms(across, "lateral")))
    l1 = TG.heat(d, GL.SIGMA)
    l1 = float((((along - off_t.clamp(-0.5, 0.5)).abs().sum(1)) * l1 / l1.sum()).sum())
    assert abs(float(terms(along, "l1")) - l1) < 1e-4 and float(terms(along, "l1")) > 0.1, (float(terms(along, "l1")), l1)
    o = (off_t + 0.1 * torch.randn_like(off_t)).requires_grad_(True)
    terms(o, "lateral").backward()
    assert float((o.grad * c[:, None, None]).sum(1).abs().max()) < 1e-6 and float(o.grad.abs().sum()) > 0, "the lateral offset term pulls along the line"
    try:
        GL.sparse_terms(sp, d, off_t, g, t, m05, pos="lateral")
    except AssertionError:
        pass
    else:
        raise RuntimeError("pos 'lateral' without the tangents was accepted")
    print("grid pos lateral ok: zero along the line, the shift across it, the gradient across the line only, the default is the L1")


def qgraph_loss_pos(m, b):
    """D175: qgraph_loss(pos=) reaches the position terms of its phases: the pixel map's (phases 2, 7) and the node head's (3, 5, 7, 9); the default is the L1"""
    from lane_center.net.loss import loss_qgraph as LQG
    from lane_center.net.loss import losses as GL
    seen, keep_g, keep_n = [], GL.grid_loss, LQG.node_loss
    spy = lambda fn, what: lambda *a, **kw: seen.append((what, kw.get("pos", "l1"))) or fn(*a, **kw)  # noqa: E731
    try:
        GL.grid_loss, LQG.node_loss = spy(keep_g, "pixel"), spy(keep_n, "node")
        for phase, want in ((2, {"pixel"}), (3, {"node"}), (5, {"node"}), (7, {"pixel", "node"}), (9, {"node"})):
            seen.clear()
            LQG.qgraph_loss(m, b, phase, pos="lateral")
            assert {w for w, _ in seen} == want and all(p == "lateral" for _, p in seen), (phase, seen)
        seen.clear()
        LQG.qgraph_loss(m, b, 7)
        assert seen and all(p == "l1" for _, p in seen), seen
    finally:
        GL.grid_loss, LQG.node_loss = keep_g, keep_n
    print("qgraph_loss pos ok: 'lateral' reaches the pixel map's and the node head's position terms of every phase that has them")


def mutated(path, *edits, model=False):
    """a textual mutant: the module of `path` (model=True: with its loss module as one text, `merged_source.merged`) with each (old, new) edit applied (old found
    exactly once), as a module of its own"""
    if model:
        src = merged(path)
    else:
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
    for old, new in edits:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    mod = types.ModuleType("mutant")
    mod.__file__ = path
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


def killed(name, check, mod, *args):
    """the mutant `mod` must fail `check` (an assertion or any error of it)"""
    try:
        check(mod, *args)
    except Exception as e:
        print(f"  mutant '{name}' fails {check.__name__}: {type(e).__name__} {str(e)[:90]!r}")
        return
    raise RuntimeError(f"the mutant '{name}' passed {check.__name__}")


def zero_init(py):
    """E293: the pyramid with its additions off is today's (no key, no module); on, it has the 9 tensors of ctx4 and logb1 and every other tensor of a seed is the
    same (the additions are made after the old layers); the maps of the old network and the new one, loaded with the old state, are equal bit for bit, also
    under bf16 autocast; the additions are 93,412 + 49 parameters at the champion's width 48"""
    torch.manual_seed(0)
    off = py.PyramidHead(width=16, f05=16)
    torch.manual_seed(0)
    on = py.PyramidHead(width=16, f05=16, ctx4=True, pix_sigma=True)
    so, sn = off.state_dict(), on.state_dict()
    assert set(sn) - set(so) == {k[4:] for k in ADDED} and set(so) < set(sn), sorted(set(sn) ^ set(so))
    assert off.ctx4 is None and off.logb1 is None and not off.added_params()
    assert all(torch.equal(so[k], sn[k]) for k in so), "the old tensors of a seed differ: the additions were made before them"
    x = torch.randn(1, off.c_in, 200, 200)
    for autocast in (False, True):
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            yo, yn = off(x), on(x)
        assert set(yn) == set(yo) | {"logb1"} and all(torch.equal(yo[k], yn[k]) for k in yo), (autocast, [k for k in yo if not torch.equal(yo[k], yn[k])])
    wide = py.PyramidHead(width=48, ctx4=True, pix_sigma=True)
    assert [sum(p.numel() for p in m.parameters()) for m in (wide.ctx4, wide.logb1)] == [93412, 49] and sum(p.numel() for p in wide.added_params()) == 93461


def node_stage_equal(b):
    """E293: a QGraph with the additions that loads the old state gives the old node stage's outputs bit for bit (also under bf16 autocast); the old network's
    state-dict keys are today's (the number and the hash of the sorted list)"""
    torch.manual_seed(0)
    nms = ["mnms", 1.75, 0.1]
    off, on = QGraph(width=16, f05=16, d=32, soft_nms=nms).eval(), QGraph(width=16, f05=16, d=32, soft_nms=nms, ctx4=True, pix_sigma=True).eval()
    keys = sorted(off.state_dict())
    assert (len(keys), hashlib.sha256("\n".join(keys).encode()).hexdigest()[:16]) == OFF_KEYS, "the keys of the network without the additions are not today's"
    got = on.load_state_dict(off.state_dict(), strict=False)
    assert set(got.missing_keys) == ADDED and not got.unexpected_keys, got
    for autocast in (False, True):
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            o, n = off(b, upto="nodes"), on(b, upto="nodes")
        for part in ("P", "no"):
            same = {k: torch.equal(v, n[part][k]) for k, v in o[part].items() if torch.is_tensor(v)}
            assert same and all(same.values()), (autocast, part, [k for k, v in same.items() if not v])


def attention(py):
    """E293, `CtxAttn`: with q = k = 0 the logits are the relative-position bias; a bias that favours the offset (+1 row, 0) in head 0 and (0, +1 column) in head 1
    makes cell (i, j) read the value of (i + 1, j) / (i, j + 1) (v = the group-normalised input, `proj` the identity): out = x + that, by hand on a ramp"""
    c, heads, n = 8, 2, 5
    m = py.CtxAttn(c, heads, n)
    with torch.no_grad():
        m.qkv.weight.zero_(), m.qkv.bias.zero_(), m.bias.zero_()
        m.qkv.weight[2 * c:, :, 0, 0] = torch.eye(c)
        m.proj.weight[:, :, 0, 0] = torch.eye(c)
        m.bias[0, n, n - 1] = 40.0                                                 # the table's index of the offset (+1, 0) is (1 + n - 1, 0 + n - 1)
        m.bias[1, n - 1, n] = 40.0
    x = (1 + torch.arange(c)).view(1, c, 1, 1) * torch.arange(n * n).view(1, 1, n, n).float()
    x = torch.cat([x, x.sqrt()])
    vn = (x - x.mean((1, 2, 3), keepdim=True)) / (x.var((1, 2, 3), unbiased=False, keepdim=True) + 1e-5).sqrt()
    with torch.no_grad():
        y = m(x)
    h0, h1 = slice(0, c // 2), slice(c // 2, c)
    assert torch.allclose(y[:, h0, :-1, :], x[:, h0, :-1, :] + vn[:, h0, 1:, :], atol=1e-4), "head 0 does not read the cell one row on"
    assert torch.allclose(y[:, h1, :, :-1], x[:, h1, :, :-1] + vn[:, h1, :, 1:], atol=1e-4), "head 1 does not read the cell one column on"


def logb1(py):
    """E293, the pixel scale: it starts at 0.3 m everywhere (weight 0, the bias `raw_of(0.3)`; bf16: to its rounding), and `qfuse.scale` of any logit lies in (0.1, 4)"""
    m = py.PyramidHead(width=16, f05=16, pix_sigma=True)
    x = torch.randn(1, m.c_in, 200, 200)
    with torch.no_grad():
        b1 = QF.scale(m(x)["logb1"])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            b1_bf = QF.scale(m(x)["logb1"].float())
    assert tuple(b1.shape) == (1, 1, 100, 100) and torch.allclose(b1, torch.full_like(b1, 0.3), atol=1e-6), (float(b1.min()), float(b1.max()))
    assert float((b1_bf - 0.3).abs().max()) < 5e-3
    z = QF.scale(torch.randn(1000) * 100)
    assert 0.1 <= float(z.min()) and float(z.max()) <= 4.0


def pixel_nll(gl):
    """E293, the pixel scale's NLL (`losses.scale_nll`, `lateral_residual`, `grid_loss(b1=)`): the residual across the GT line by hand (zero for an offset slid along
    the line, 0.2 across it), `sparse_terms`' l_off is the sum of it with the weights; the NLL by hand (r = 0: only the log term; two pixels with r = 0.6 and 0.15
    at b = 0.3), r detached (no gradient on it, the one on b by hand); through `grid_loss`: constant b gives `b (L_off / b + log b)`, the weight is applied, the other
    terms and the loss without b1 are those of before (no extra key)"""
    s = torch.arange(-30.0, 30.0, 0.5)
    c = torch.tensor([0.8, 0.6])                                                                 # a straight lane at an angle to the grid, unit tangent c
    g = (s[:, None] * c + torch.tensor([0.3, -0.2]))[None]
    t = c.expand(len(s), 2)[None].clone()
    m05 = torch.ones(1, len(s))
    d, off_t, head_t, _ = TG.cell_targets(g, t)
    nrm = torch.stack([-c[1], c[0]])
    along, across = off_t + 0.2 * c[:, None, None], off_t + 0.2 * nrm[:, None, None]
    r_along, r_across = gl.lateral_residual(along, off_t, head_t), gl.lateral_residual(across, off_t, head_t)
    assert float(r_along.max()) < 1e-5 and float((r_across - 0.2).abs().max()) < 1e-5, (float(r_along.max()), float(r_across.min()), float(r_across.max()))
    assert torch.equal(gl.lateral_residual(across, off_t, head_t, res=2.0), r_across * 2.0)
    wt = TG.heat(d, gl.SIGMA)
    wt = wt / (wt.sum((1, 2), keepdim=True) + 1e-6)
    sp = torch.zeros(1, 5, 100, 100)
    for o in (along, across, off_t + 0.1 * torch.randn_like(off_t)):                             # the old l_off of `sparse_terms`, written out
        err = o - off_t
        old = ((err[:, 0] * head_t[:, 1] - err[:, 1] * head_t[:, 0]).abs() * wt).sum((1, 2)).mean()
        assert torch.equal(gl.sparse_terms(torch.cat([sp[:, :3], o], 1), d, off_t, g, t, m05, head_t=head_t, pos="lateral")["off"], old)
    # the NLL by hand: two weighted pixels (and two without weight)
    w2 = torch.tensor([[[0.5, 0.5], [0.0, 0.0]]])
    r = torch.tensor([[[0.6, 0.15], [9.0, 9.0]]], requires_grad=True)
    b = torch.full((1, 2, 2), 0.3, requires_grad=True)
    nll, z = gl.scale_nll(r, b, w2, 0.5)
    want = 0.5 * 0.3 * (0.6 / 0.3 + math.log(0.3)) + 0.5 * 0.3 * (0.15 / 0.3 + math.log(0.3))
    assert abs(float(nll) - want) < 1e-6 and abs(float(z) - (0.5 * 2.0 + 0.5 * 0.5)) < 1e-6, (float(nll), want, float(z))
    nll.backward()
    gb = b.grad[0]
    assert r.grad is None and torch.allclose(gb[0], torch.tensor([-0.5, 0.25]), atol=1e-5) and float(gb[1].abs().sum()) == 0.0, (r.grad, gb)
    zero_r, _ = gl.scale_nll(torch.zeros(1, 1, 1), torch.full((1, 1, 1), 0.3), torch.ones(1, 1, 1), 0.5)
    assert abs(float(zero_r) - 0.3 * math.log(0.3)) < 1e-6, float(zero_r)                         # r = 0: b^(2 beta) log b only
    # through grid_loss: a random head output on the lane, constant b = 0.3
    torch.manual_seed(1)
    n = 100
    out = torch.randn(1, 6, n, n) * 0.5
    batch = dict(g05=g, t05=t, m05=m05)
    l0, i0 = gl.grid_loss(out, batch, pos="lateral")
    l1, i1 = gl.grid_loss(out, batch, pos="lateral", b1=torch.full((1, n, n), 0.3), w=dict(gl.W, nll=2.0))
    assert set(i0) == {"p", "dice", "dir", "off", "cov", "prec", "bud", "vgt100"} and abs(float(l0) - sum(gl.W[k] * i0[k] for k in gl.W)) < 1e-4
    assert {k: i1[k] for k in i0} == i0 and set(i1) == set(i0) | {"nll", "b1_mean", "z1"}, "b1 changed another term"
    assert abs(i1["nll"] - 0.3 * (i1["off"] / 0.3 + math.log(0.3))) < 1e-5 and abs(i1["z1"] - i1["off"] / 0.3) < 1e-5 and abs(i1["b1_mean"] - 0.3) < 1e-5, i1
    assert abs(float(l1) - float(l0) - 2.0 * i1["nll"]) < 1e-4, (float(l1), float(l0), i1["nll"])
    # the term trains the scale only: the gradient on the head output is zero, on b non-zero
    o, bb = out.clone().requires_grad_(True), torch.full((1, n, n), 0.3, requires_grad=True)
    only_nll = dict(p=0.0, dice=0.0, dir=0.0, off=0.0, cov=0.0, prec=0.0, bud=0.0, nll=1.0)
    gl.grid_loss(o, batch, pos="lateral", b1=bb, w=only_nll)[0].backward()
    assert float(o.grad.abs().sum()) == 0.0 and float(bb.grad.abs().sum()) > 0, (float(o.grad.abs().sum()), float(bb.grad.abs().sum()))


def phase10(mod, b):
    """E293 phase 10: `trainable_params` are exactly the 9 tensors of ctx4 and logb1 (93,461 at width 48); with a zero projection the pixel loss's gradient reaches
    the projection and logb1 only, with a small one the attention's qkv, bias and norm too; one AdamW step (no decay) changes those tensors and no other of the
    network, the node, link and assignment heads included; the pixel scale's NLL is in the loss"""
    torch.manual_seed(0)
    m = mod.QGraph(width=16, f05=16, d=32, ctx4=True, pix_sigma=True)
    ps = mod.trainable_params(m, 10)
    names = {n for n, p in m.named_parameters() if any(p is q for q in ps)}
    assert names == ADDED and len(ps) == len(ADDED), sorted(names ^ ADDED)
    for p in m.parameters():
        p.requires_grad_(False)
    for p in ps:
        p.requires_grad_(True)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    loss, info = mod.qgraph_loss(m, b, 10, pix_nll=0.1)
    assert torch.isfinite(loss) and {"px_pix_nll", "px_pix_b", "px_pix_z"} <= set(info), info
    loss.backward()
    got = {n for n, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert got == {"pyr.ctx4.proj.weight", "pyr.ctx4.proj.bias", "pyr.logb1.weight", "pyr.logb1.bias"}, sorted(got)
    torch.optim.AdamW(ps, lr=1e-3, weight_decay=0.0).step()
    after = m.state_dict()
    assert {k for k in before if not torch.equal(before[k], after[k])} == {"pyr.ctx4.proj.weight", "pyr.ctx4.proj.bias", "pyr.logb1.weight", "pyr.logb1.bias"}
    with torch.no_grad():
        m.pyr.ctx4.proj.weight.normal_(0.0, 0.02)
    m.zero_grad()
    mod.qgraph_loss(m, b, 10, pix_nll=0.1)[0].backward()
    got = {n for n, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert got == ADDED, sorted(ADDED - got)
    loss0, i0 = mod.qgraph_loss(m, b, 10)
    assert not {"px_pix_nll", "px_pix_b", "px_pix_z"} & set(i0), "pix_nll 0 logged the pixel scale"


def args_build(qg):
    """E293, `from_args`: the args' ctx4 / pix_sigma build the additions, absent or 0 (every stored run) the old network, which a stored state loads strictly"""
    on = qg.from_args(dict(width=16, ctx4=1, pix_sigma=1))
    one = qg.from_args(dict(width=16, ctx4=1, pix_sigma=0))
    assert on.pyr.ctx4 is not None and on.pyr.logb1 is not None and one.pyr.ctx4 is not None and one.pyr.logb1 is None
    state = qg.from_args(dict(width=16)).state_dict()
    for args in (dict(width=16), dict(width=16, ctx4=0, pix_sigma=0)):
        m = qg.from_args(args)
        assert m.pyr.ctx4 is None and m.pyr.logb1 is None
        m.load_state_dict(state)


def sigma_chain(b):
    """E293: the tests above, on the real modules, then each mutant (a text edit of the module) must fail the test of its rule"""
    real = types.SimpleNamespace(QGraph=QGraph, trainable_params=trainable_params, qgraph_loss=qgraph_loss)
    zero_init(PY)
    node_stage_equal(b)
    attention(PY)
    logb1(PY)
    pixel_nll(GL)
    phase10(real, b)
    args_build(QG)
    py = lambda *edits: mutated(PY.__file__, *edits)  # noqa: E731
    killed("proj weight std 0.01", zero_init, py(("nn.init.zeros_(self.proj.weight)", "nn.init.normal_(self.proj.weight, std=0.01)")))
    killed("residual dropped", zero_init, py(("return x + self.proj(out)", "return self.proj(out)")))
    killed("ctx4 built when off", zero_init, py(("self.ctx4 = CtxAttn(3 * w) if ctx4 else None", "self.ctx4 = CtxAttn(3 * w)")))
    killed("offset index negated", attention, py(("(row[None, :] - row[:, None] + n - 1) * (2 * n - 1) + (col[None, :] - col[:, None] + n - 1)",
                                                  "(row[:, None] - row[None, :] + n - 1) * (2 * n - 1) + (col[:, None] - col[None, :] + n - 1)")))
    killed("bias table not used", attention, py((" + self.bias.flatten(1)[:, self.rel]", "")))
    killed("scale bias 0", logb1, py(("nn.init.constant_(self.logb1.bias, QF.raw_of(QF.SIG_INIT))", "nn.init.zeros_(self.logb1.bias)")))
    gl = lambda *edits: mutated(GL.__file__, *edits)  # noqa: E731
    killed("r is the full distance", pixel_nll, gl(("return (err[:, 0] * head_t[:, 1] - err[:, 1] * head_t[:, 0]).abs() * res", "return err.norm(dim=1) * res")))
    killed("r not detached", pixel_nll, gl(("    r = r.detach()\n", "")))
    killed("weights not applied", pixel_nll, gl(("(laplace_nll(r, b, beta) * wt).sum((1, 2)).mean()", "laplace_nll(r, b, beta).mean()")))
    qg = lambda *edits: mutated(QG.__file__, *edits, model=True)  # noqa: E731
    killed("phase 10 trains the whole pyramid", phase10, qg(('PHASE_TRAIN[10] = ("pyr_new",)', 'PHASE_TRAIN[10] = ("pyr",)')), b)
    killed("PHASE_UPTO[10] missing", phase10, qg((', 10: "pyr"}', "}")), b)
    killed("from_args ignores ctx4", args_build, mutated(QG.__file__, ('ctx4=bool(args.get("ctx4"))', "ctx4=False")))
    print("sigma chain ok: the additions off are today's network, on they reproduce the stored maps and node stage bit for bit (also bf16), the attention reads the "
          "cell its bias names, the pixel scale starts at 0.3 m, its NLL is right by hand and trains the scale only, phase 10 trains the 9 tensors and no other; "
          "12 mutants fail their test")


def node_pos_lateral():
    """D172: the position term of the node loss with pos='lateral' is the distance across the GT line through the target point (its tangent), by hand; an
    event node keeps the full L1; the default is the L1 of before; the gradient points across the line only"""
    from lane_center.net.loss.loss_qgraph import node_loss
    n = 4
    tg = dict(exists=torch.zeros(1, n, n), flags=torch.zeros(1, 8, n, n), offset=torch.zeros(1, 2, n, n), dirv=torch.zeros(1, 2, n, n), sstart=torch.zeros(1, n, n),
              uout=torch.zeros(1, n, n), uin=torch.zeros(1, n, n))
    c = 0.6 ** 0.5, 0.4 ** 0.5                                                                  # the tangent of the line at both nodes (unit)
    for i, j in ((1, 1), (2, 3)):
        tg["exists"][0, i, j] = 1.0
        tg["dirv"][0, :, i, j] = torch.tensor(c)
    tg["flags"][0, 3, 2, 3] = 1.0                                                               # the node (2, 3) is a merge
    off = torch.zeros(1, 2, n, n)
    along, across = 0.3, 0.2
    step = along * torch.tensor(c) + across * torch.tensor([-c[1], c[0]])                       # 0.3 m along the tangent, 0.2 m across it
    off[0, :, 1, 1] = off[0, :, 2, 3] = step
    off.requires_grad_(True)
    no = dict(e=torch.zeros(1, n, n), flags=torch.zeros(1, 8, n, n), off=off, dir_raw=tg["dirv"].clone() + 1e-3, s=torch.zeros(1, n, n), uout=torch.zeros(1, n, n),
              uin=torch.zeros(1, n, n))
    _, i1 = node_loss(no, tg)
    _, il = node_loss(no, tg, pos="lateral")
    l1 = float(step.abs().sum())
    assert abs(i1["off"] - l1) < 1e-5, (i1["off"], l1)                                         # both nodes: the L1 of the offset error
    assert abs(il["off"] - (across + l1) / 2) < 1e-5, (il["off"], (across + l1) / 2)            # the lane point: 0.2 across; the merge: the full L1
    tg["flags"].zero_()
    loss, il2 = node_loss(no, tg, pos="lateral")
    assert abs(il2["off"] - across) < 1e-5, il2["off"]
    off.grad = None
    loss.backward()
    gr = off.grad[0, :, 1, 1]
    assert abs(float(gr @ torch.tensor(c))) < 1e-6 and float(gr.norm()) > 0, gr                 # no pull along the line
    try:
        node_loss(no, tg, pos="cross")
    except AssertionError:
        pass
    else:
        raise RuntimeError("an unknown position loss was accepted")
    print("node_pos lateral ok: across the line by hand, events keep the L1, the default is the L1, the gradient points across the line only")


if __name__ == "__main__":
    main()
