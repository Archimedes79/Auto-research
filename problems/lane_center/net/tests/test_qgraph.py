"""Test of the lane head as one module (`net/model/qgraph.QGraph`) with its loss (`net/loss/loss_qgraph.qgraph_loss`) on a toy batch of the real shapes: every
phase gives a finite loss, the gradient reaches the trainable groups of the phase and none of its frozen stages, with and without the Matrix-NMS layer; a stored
run's args with a removed option at its off value build the head, another value is refused (`from_args`). CPU, about a minute.

The addition of the sigma chain to the pyramid (E293, PLAN_sigma_chain.md 6.5: the pixel scale `logb1`), each rule with a known answer and a textual mutant that must
fail it (`mutated`, `killed`): `zero_init` (off = today's keys; on = those + logb1's two; the maps and the node stage's outputs equal bit for bit, also under bf16
autocast; the 49 parameters), `logb1` (the scale starts at 0.3 m), `pixel_nll` (the Laplace NLL of the pixel scale by hand, r detached, the residual across the
line), `phase10` (only logb1 trains), `args` (`from_args`)."""
import hashlib
import math
import types

import numpy as np
import torch

from lane_center.net.prep import carried as CR
from lane_center.net.prep import more_frames as MF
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
ADDED = {"pyr.logb1.weight", "pyr.logb1.bias"}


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
    carried_state()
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


def carried_state():
    """E499: the recursion of the carried state and the pyramid's entrance by hand (the two modules' self-tests), `from_args`, and textual mutants of the recursion that its self-test must fail"""
    CR._selftest()
    MF._selftest()
    PY._selftest()
    on, off = from_args(dict(width=16, carried=CR.SIGNATURE)), from_args(dict(width=16))
    assert on.pyr.past is not None and off.pyr.past is None and set(on.state_dict()) - set(off.state_dict()) == {"pyr.past.weight", "pyr.past.bias"}
    for w in (16, 48):                                                                          # the whole network starts as without the state, and so does what is drawn after it
        torch.manual_seed(3)
        off, r0 = from_args(dict(width=w, node_d=32)), torch.rand(3)
        torch.manual_seed(3)
        on, r1 = from_args(dict(width=w, node_d=32, carried=CR.SIGNATURE)), torch.rand(3)
        assert all(torch.equal(v, on.state_dict()[k]) for k, v in off.state_dict().items()) and torch.equal(r0, r1), "the option moves the other tensors' start or the random numbers after them"
    selftest = lambda mod: mod._selftest()      # noqa: E731
    selftest.__name__ = "the self-test"
    for name, old, new in (("the car's motion the other way", "np.linalg.inv(last[0]) @ T)", "np.linalg.inv(T) @ last[0])"), ("a scene's state goes on in the next one", "and last[1] == scene", ""),
                           ("the present frame in its own state", "        yield i, read(state)\n        last = (T, scene, x1(i))", "        last = (T, scene, x1(i))\n        yield i, read(torch.cat([last[2], last[2][:1]]))"),
                           ("the list's order for the time's", "key=lambda i: (P[i][1], P[i][2])", "key=lambda i: P[i][1]"), ("no fading", "new = KEEP * state + new", "new = state + new"),
                           ("left and right swapped", "_AXES = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])", "_AXES = torch.tensor([[0.0, 1.0], [1.0, 0.0]])"),
                           ("the start rule without its weight", "torch.full_like(x1[:1], 1.0 - KEEP)", "torch.zeros_like(x1[:1])"), ("the start rule in every place", "r[C:] > W_MIN * (1.0 - KEEP)", "r[C:] > 2.0"),
                           ("the start rule nowhere", "r[C:] > W_MIN * (1.0 - KEEP)", "r[C:] > -1.0"), ("the start rule for a run in training too", "self.look, self.folder = read == DELIVERED, ", "self.look, self.folder = True, "),
                           ("the start rule for no run", "self.look, self.folder = read == DELIVERED, ", "self.look, self.folder = False, "), ("a live system without the start rule", "pack(first_look(read(state).to(own), own))", "pack(read(state).to(own))"),
                           ("a live system hands on the present frame's state for the next one's", "return (state, own), ", "return (None, own), "),
                           ("no threshold", "KEEP, W_MIN, VERSION = 0.9, 0.05, 1", "KEEP, W_MIN, VERSION = 0.9, 0.0, 1"), ("a ten times larger threshold", "KEEP, W_MIN, VERSION = 0.9, 0.05, 1", "KEEP, W_MIN, VERSION = 0.9, 0.5, 1"),
                           ("a sliver of a look read as one", " * (w > W_MIN), w * (1.0 - KEEP)", ", w * (1.0 - KEEP)"), ("the nearest cell for the mean of four", 'mode="bilinear"', 'mode="nearest"'),
                           ("states of other numbers accepted", "if any(have.get(k) != v for k, v in MADE_BY.items()):", "if False:"), ("the states of any front network", "if have.get(\"front\") != FRONTS.get(front):", "if False:"), ("the published network's features with the other's states", "read == DELIVERED, folder(front)", "read == DELIVERED, folder()"),
                           ("an unknown front network", "or front and front not in FRONTS", ""), ("the published network's states for every front network's", "self.path, meta = at or paths(part, front)", "self.path, meta = at or paths(part)"),
                           ("a sum for the mean", "state[:C] / w.clamp_min(W_MIN)", "state[:C]"), ("the motion's shift halved", "+ R[:2, 3]) @ _AXES", "+ R[:2, 3] / 2) @ _AXES")):
        killed(name, selftest, mutated(CR.__file__, (old, new)))
    state_of_the_readers()


def state_of_the_readers():
    """E503: which read of the carried state a network's name brings to it, on real VAL frames through every data set that takes one (`lane_predict.live_data` = the predict step, `road_targets.RoadData`,
    `lane_gt_data.QData` = the gate): at the first frame of a drive the plain read is empty and the delivered one is the frame's own features with the weight of one look; elsewhere both hold a past"""
    import os
    from lane_center.evaluation import lane_predict as PR
    from lane_center.net.prep import road_targets as RT
    if not os.path.exists(CR.paths("val")[1]):
        print(f"state_of_the_readers: SKIPPED (no stored states {CR.paths('val')[1]})")
        return
    plain, stored = PR.live_data("val", 0, "e292_a", CR.SIGNATURE), CR.Carried("val")
    past = lambda i: float(CR.unpack(torch.from_numpy(np.array(stored[plain.rows[i]])).float())[CR.C].max())      # noqa: E731
    first = next(i for i in range(len(plain)) if past(i) == 0.0)
    later = next(i for i in range(first, len(plain)) if past(i) > 0.3)
    for want in (CR.SIGNATURE, CR.DELIVERED):
        for name, ds in (("predict", PR.live_data("val", 0, "e292_a", want)), ("road", RT.RoadData("val", paths=0, truth=False, carried=want)),
                         ("gate", LD.QData("val_clean", map_mode="exact", pixels=False, held=False, carried=want))):
            for i in (first, later):
                x = ds[i]["x"].float()
                assert x.shape[0] == CR.C + CR.PACKED and torch.equal(x[:CR.C], plain[i]["x"][:CR.C].float()), (name, want, "the frame's own features")
                M, own, there = CR.unpack(x[CR.C:]), CR.at_1m(x[:CR.C]), past(i) > 0
                if there:
                    assert float(M[CR.C].max()) > 0.3 and not torch.allclose(M[:CR.C], own, atol=2e-3), (name, want, "a later frame reads its past")
                elif want == CR.DELIVERED:
                    assert torch.allclose(M[:CR.C], own, atol=2e-3) and torch.allclose(M[CR.C], torch.tensor(1 - CR.KEEP), atol=1e-4), (name, "the start rule did not reach this reader")
                else:
                    assert not M.any(), (name, "the plain read of a first frame is empty")
    half = CR.OPTION[2]                                                     # E509: the input of another front network: its features and its states, never a mix
    if not os.path.exists(CR.paths("val", "half1")[1]):
        print("state_of_the_readers: the front network on half pictures SKIPPED (no stored states)")
        return
    raw = [np.load(os.path.join(CR.folder("half1"), f"val_{g}.npy"), mmap_mode="r") for g in ("dec32", "logit7")]
    mean, std = (v[:CR.C, None, None] for v in LD.FR.norm_stats())
    for want in (half, CR.delivered(half)):
        mine = CR.Carried("val", want)
        for name, ds in (("predict", PR.live_data("val", 0, "e292_a", want)), ("road", RT.RoadData("val", paths=0, truth=False, carried=want)),
                         ("gate", LD.QData("val_clean", map_mode="exact", pixels=False, held=False, carried=want))):
            for i in (first, later):
                x, row = ds[i]["x"].numpy(), plain.rows[i]
                own = ((np.concatenate([np.asarray(m[row], np.float32) for m in raw]) - mean) / std).astype(np.float16)
                assert np.array_equal(x, mine.behind(own, row)) and not np.array_equal(own, plain[i]["x"][:CR.C].numpy()), (name, want, "the features and the state of the front network that the input names")


def zero_init(py):
    """E293: the pyramid with the pixel scale off is today's (no key, no module); on, it has logb1's weight and bias and every other tensor of a seed is the same
    (the addition is made after the old layers); the maps of the old network and the new one, loaded with the old state, are equal bit for bit, also under bf16
    autocast; the addition is 49 parameters at the champion's width 48 (a 1 x 1 conv from 48 channels, weight and bias)"""
    torch.manual_seed(0)
    off = py.PyramidHead(width=16, f05=16)
    torch.manual_seed(0)
    on = py.PyramidHead(width=16, f05=16, pix_sigma=True)
    so, sn = off.state_dict(), on.state_dict()
    assert set(sn) - set(so) == {k[4:] for k in ADDED} and set(so) < set(sn), sorted(set(sn) ^ set(so))
    assert off.logb1 is None and not off.added_params()
    assert all(torch.equal(so[k], sn[k]) for k in so), "the old tensors of a seed differ: the addition was made before them"
    x = torch.randn(1, off.c_in, 200, 200)
    for autocast in (False, True):
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            yo, yn = off(x), on(x)
        assert set(yn) == set(yo) | {"logb1"} and all(torch.equal(yo[k], yn[k]) for k in yo), (autocast, [k for k in yo if not torch.equal(yo[k], yn[k])])
    wide = py.PyramidHead(width=48, pix_sigma=True)
    assert sum(p.numel() for p in wide.parameters()) == 2096708 + 49 and sum(p.numel() for p in wide.added_params()) == 49


def node_stage_equal(b):
    """E293: a QGraph with the pixel scale that loads the old state gives the old node stage's outputs bit for bit (also under bf16 autocast); the old network's
    state-dict keys are today's (the number and the hash of the sorted list)"""
    torch.manual_seed(0)
    nms = ["mnms", 1.75, 0.1]
    off, on = QGraph(width=16, f05=16, d=32, soft_nms=nms).eval(), QGraph(width=16, f05=16, d=32, soft_nms=nms, pix_sigma=True).eval()
    keys = sorted(off.state_dict())
    assert (len(keys), hashlib.sha256("\n".join(keys).encode()).hexdigest()[:16]) == OFF_KEYS, "the keys of the network without the pixel scale are not today's"
    got = on.load_state_dict(off.state_dict(), strict=False)
    assert set(got.missing_keys) == ADDED and not got.unexpected_keys, got
    for autocast in (False, True):
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            o, n = off(b, upto="nodes"), on(b, upto="nodes")
        for part in ("P", "no"):
            same = {k: torch.equal(v, n[part][k]) for k, v in o[part].items() if torch.is_tensor(v)}
            assert same and all(same.values()), (autocast, part, [k for k, v in same.items() if not v])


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
    """E293 phase 10: `trainable_params` are exactly the two tensors of logb1; the pixel loss (the stored taps' terms + the pixel scale's NLL) is finite and logs
    the scale; its gradient reaches both of them; one AdamW step (no decay) changes those two tensors and no other of the network, the stored pyramid, the node,
    link and assignment heads included; with no NLL weight the scale is not in the loss"""
    torch.manual_seed(0)
    m = mod.QGraph(width=16, f05=16, d=32, pix_sigma=True)
    ps = mod.trainable_params(m, 10)
    names = {n for n, p in m.named_parameters() if any(p is q for q in ps)}
    assert names == ADDED and len(ps) == len(ADDED), sorted(names ^ ADDED)
    for p in m.parameters():
        p.requires_grad_(False)
    for p in ps:
        p.requires_grad_(True)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    loss, info = mod.qgraph_loss(m, b, 10, pix_nll=0.1)
    assert torch.isfinite(loss) and {"px_centre", "px_pix_nll", "px_pix_b", "px_pix_z"} <= set(info), info
    loss.backward()
    got = {n for n, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert got == ADDED, sorted(got)
    torch.optim.AdamW(ps, lr=1e-3, weight_decay=0.0).step()
    after = m.state_dict()
    assert {k for k in before if not torch.equal(before[k], after[k])} == ADDED
    assert not {"px_pix_nll", "px_pix_b", "px_pix_z"} & set(mod.qgraph_loss(m, b, 10)[1]), "pix_nll 0 logged the pixel scale"


def args_build(qg):
    """E293, `from_args`: the args' pix_sigma builds logb1, absent or 0 (every stored run) the old network, which a stored state loads strictly"""
    assert qg.from_args(dict(width=16, pix_sigma=1)).pyr.logb1 is not None
    state = qg.from_args(dict(width=16)).state_dict()
    for args in (dict(width=16), dict(width=16, pix_sigma=0)):
        m = qg.from_args(args)
        assert m.pyr.logb1 is None
        m.load_state_dict(state)


def sigma_chain(b):
    """E293: the tests above, on the real modules, then each mutant (a text edit of the module) must fail the test of its rule"""
    real = types.SimpleNamespace(QGraph=QGraph, trainable_params=trainable_params, qgraph_loss=qgraph_loss)
    zero_init(PY)
    node_stage_equal(b)
    logb1(PY)
    pixel_nll(GL)
    phase10(real, b)
    args_build(QG)
    py = lambda *edits: mutated(PY.__file__, *edits)  # noqa: E731
    killed("logb1 built when off", zero_init, py(("        if pix_sigma:\n", "        if True:\n")))
    killed("scale bias 0", logb1, py(("nn.init.constant_(self.logb1.bias, QF.raw_of(QF.SIG_INIT))", "nn.init.zeros_(self.logb1.bias)")))
    killed("scale weight not 0", logb1, py(("nn.init.zeros_(self.logb1.weight)", "nn.init.normal_(self.logb1.weight, std=0.1)")))
    gl = lambda *edits: mutated(GL.__file__, *edits)  # noqa: E731
    killed("r is the full distance", pixel_nll, gl(("return (err[:, 0] * head_t[:, 1] - err[:, 1] * head_t[:, 0]).abs() * res", "return err.norm(dim=1) * res")))
    killed("r not detached", pixel_nll, gl(("    r = r.detach()\n", "")))
    killed("weights not applied", pixel_nll, gl(("(laplace_nll(r, b, beta) * wt).sum((1, 2)).mean()", "laplace_nll(r, b, beta).mean()")))
    qg = lambda *edits: mutated(QG.__file__, *edits, model=True)  # noqa: E731
    killed("phase 10 trains the whole pyramid", phase10, qg(('PHASE_TRAIN[10] = ("pyr_new",)', 'PHASE_TRAIN[10] = ("pyr",)')), b)
    killed("PHASE_UPTO[10] missing", phase10, qg((', 10: "pyr"}', "}")), b)
    killed("from_args ignores pix_sigma", args_build, mutated(QG.__file__, ('pix_sigma=bool(args.get("pix_sigma"))', "pix_sigma=False")))
    print("sigma chain ok: the pixel scale off is today's network, on it reproduces the stored maps and node stage bit for bit (also bf16), it starts at 0.3 m, its NLL "
          "is right by hand and trains the scale only, phase 10 trains its two tensors and no other; 9 mutants fail their test")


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
