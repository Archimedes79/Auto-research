"""Test of the lane head as one module (`net/model/qgraph.QGraph`) with its loss (`net/loss/loss_qgraph.qgraph_loss`) on a toy batch of the real shapes: every
phase gives a finite loss, the gradient reaches the trainable groups of the phase and none of its frozen stages, with and without the Matrix-NMS layer; a stored
run's args with a removed option at its off value build the head, another value is refused (`from_args`). CPU, about a minute."""
import numpy as np
import torch

from lane_center.net.prep import lane_gt_data as LD
from lane_center.net.prep import map_sim as MS
from lane_center.net.prep import qtargets as QT
from lane_center.net.loss.loss_qgraph import qgraph_loss
from lane_center.net.model.qgraph import PHASE_FROZEN, PHASE_TRAIN, REMOVED, QGraph, from_args, trainable_params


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
    qtargets_is_the_tool()
    print("test_qgraph ok")


def _same(a, b):
    """equal tables: the same keys, arrays bit for bit (NaN = NaN), lists of arrays one by one, counts by value"""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def qtargets_is_the_tool():
    """D206: the node and link table of the lane problem is the GT tool's sparse map (`GtGenerator.sparse_map`): every name of `net/prep/qtargets` gives what the tool gives for
    the same graph and options, on the 2 m lattice and inside `lattice(1.0)` (restored after the block, also after an error), the flags and the curve function are the tool's,
    and the tables of the token cache were made with the version of the tool's table that is there now (else: bump `lane_tok_data.TABLE_VERSION`, then `TABLE_SPARSE`)"""
    import GtGenerator
    from lane_center.net.prep import lane_tok_data as LT
    ys = lambda a, b: np.stack([np.zeros(int((b - a) / 0.5) + 1), np.arange(a, b + 1e-9, 0.5)], 1)
    s = np.linspace(0, 1, 61)[:, None]
    cpts = np.concatenate([20 * s ** 2, 30 * s], 1)
    A_, B_ = QT._piece("A", ys(-40, 0), succ=["B", "C"], start_open=True), QT._piece("B", ys(0, 40), end_open=True, pred=["A"])
    C_ = QT._piece("C", cpts, kind="connector", pred=["A"], end_open=True, inter=True)
    ev = lambda t, x, y, ins, outs, **kw: dict(type=t, pos=[x, y], **{"in": ins, "out": outs}, **kw)  # noqa: E731
    g = dict(frame="lane", half=50.0, pieces=[A_, B_, C_], lines=dict(lane_divider=[], road_divider=[], boundary=[]),
             events=[ev("window", 0.0, -40.0, [], ["A"], io="in"), ev("split", 0.0, 0.0, ["A"], ["B", "C"]), ev("stop", 0.0, 0.0, ["A"], ["B", "C"], on="A", s=40.0, n_succ=2),
                     ev("window", 0.0, 40.0, ["B"], [], io="out"), ev("window", float(cpts[-1, 0]), float(cpts[-1, 1]), ["C"], [], io="out")])
    nt = QT.node_table(g)
    assert _same(nt, GtGenerator.sparse_map(g, res=2.0, marker_dist=0.0, short=8.0)) and len(nt["src"]) and nt["long"].any()
    assert _same(QT.node_table(g, marker_dist=1.0, short=4.0), GtGenerator.sparse_map(g, res=2.0, marker_dist=1.0, short=4.0)), "the options reach the tool"
    assert _same(QT.grid_targets(nt), GtGenerator.sparse_grid_maps(nt, n=50, res=2.0))
    fit = QT.fit_long_scales(nt)
    assert _same(fit, GtGenerator.sparse_link_scales(nt)) and np.isnan(fit[~nt["long"]]).all() and not np.isnan(fit[nt["long"]]).any()
    assert _same(QT.decode(nt, fit=fit), GtGenerator.sparse_link_curves(nt, fit=fit)) and _same(QT.decode(nt, fit_long=False), GtGenerator.sparse_link_curves(nt, fit_long=False))
    assert QT.FLAGS == GtGenerator.SPARSE_FLAGS and QT.hermite is GtGenerator.hermite_curve and (QT.N, QT.RES) == (50, 2.0)
    with QT.lattice(1.0):
        assert (QT.N, QT.RES) == (100, 1.0)
        n1 = QT.node_table(g)
        assert _same(n1, GtGenerator.sparse_map(g, res=1.0)) and len(n1["pos"]) > len(nt["pos"]) and _same(QT.grid_targets(n1, n=100), GtGenerator.sparse_grid_maps(n1, n=100, res=1.0))
    try:
        with QT.lattice(1.0):
            raise KeyError("an error inside the block")
    except KeyError:
        pass
    assert (QT.N, QT.RES) == (50, 2.0), "the lattice is back after an error"
    assert GtGenerator.sparse_signature().rsplit("-s", 1)[1] == LT.TABLE_SPARSE, (
        f"the GT tool's sparse map is now {GtGenerator.sparse_signature()}, the token cache tables are of s{LT.TABLE_SPARSE}: if the tables differ (they do when the version moved), "
        "bump lane_tok_data.TABLE_VERSION, then set TABLE_SPARSE")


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
    table = QT.node_table(dict(frame="lane", half=50.0, pieces=[QT._piece("A", arc.astype(float))], events=[], lines={}))
    assert np.allclose(t50, table["tan"], atol=1e-6), "the tangents of the centre points are those of the node table (qtargets)"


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
