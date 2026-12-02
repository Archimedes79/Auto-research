"""Tests of the sparse map GT (sparse_gt.py).  python -m GtGenerator selftest --only sparse_gt

Data-free: a made-up lane graph with a known node table (a lane that splits into a straight piece and a curved connector through an intersection: the events, the flags,
the piece of a node, the suppression of the connector, the one long link over it, the section starts), the rules one by one (events at one place are one node, a cross is a
split and a merge, two event places in one cell are one node, a painted divider lifts the suppression, the short limit, the tier labels and the demanded-vis rule), the cell
size as a parameter (1 m lattice, a size that does not divide the window refused), the maps of a node head, the Hermite curves and their fitted scales, a graph of another
frame refused, a digest of the made-up cases pinned to SPARSE_VERSION, and `load` on a made-up lane store.
With nuScenes mini: real lane graphs give tables whose nodes, links and maps agree with each other and with the graph, and a digest of every product of 10 real keyframes (the
table, the maps at 2 m and 1 m, the curves with their fitted scales, the options marker_dist and short) is pinned to SPARSE_VERSION: the digest of the code that made the table in
the lane problem, from the same graphs. The rules that only real graphs reach are held by this pin.
"""
import gzip
import hashlib
import os
import pickle
import tempfile

import numpy as np

from . import pixel_map as PM
from . import sparse_gt as S


def _piece(pid, pts, kind="lane", succ=(), pred=(), start_open=False, end_open=False, inter=False):
    pts = np.asarray(pts, float)
    return dict(id=pid, piece=pid, part=0, kind=kind, pts=pts, start_open=start_open, end_open=end_open, length=float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()),
                tokens=[pid], succ=list(succ), pred=list(pred), segments=[dict(token=pid, kind=kind, i0=0, i1=len(pts) - 1, in_intersection=inter)], road="r",
                roads_along=["r"], left=[], right=[], opposite=[], lane_count=1, lane_index=0)


def _ev(t, x, y, **kw):
    return dict(type=t, pos=[x, y], **{"in": kw.pop("ins", []), "out": kw.pop("outs", [])}, **kw)


def _split_graph():
    """a lane A that splits into B (straight on) and C (a curved connector inside an intersection), window events at the ends"""
    ys = lambda a, b: np.stack([np.zeros(int((b - a) / 0.5) + 1), np.arange(a, b + 1e-9, 0.5)], 1)
    A = _piece("A", ys(-40, 0), succ=["B", "C"], start_open=True)
    B = _piece("B", ys(0, 40), end_open=True, pred=["A"])
    s = np.linspace(0, 1, 61)
    cpts = np.stack([20 * s ** 2, 30 * s], 1)
    C = _piece("C", cpts, kind="connector", pred=["A"], end_open=True, inter=True)
    ev = [_ev("window", 0.0, -40.0, io="in", outs=["A"]), _ev("split", 0.0, 0.0, ins=["A"], outs=["B", "C"]),
          _ev("stop", 0.0, 0.0, on="A", s=40.0, n_succ=2, ins=["A"], outs=["B", "C"]), _ev("window", 0.0, 40.0, io="out", ins=["B"]),
          _ev("window", float(cpts[-1, 0]), float(cpts[-1, 1]), io="out", ins=["C"])]
    return dict(frame="lane", half=50.0, pieces=[A, B, C], events=ev, lines=dict(lane_divider=[], road_divider=[], boundary=[]))


def table():
    g = _split_graph()
    nt = S.build(g)
    st = nt["stats"]
    f = lambda name: nt["flags"][:, S._FI[name]]
    assert st["nodes"] >= 20 and f("split").sum() == 1 and f("stop").sum() == 1, st
    assert f("win_in").sum() == 1 and f("win_out").sum() == 2, "window events"
    assert (nt["piece"] == 2).sum() == 1, "a suppressed connector keeps only its window event node"
    m = int(np.where(f("split"))[0][0])
    assert nt["piece"][m] == 0 and (nt["src"] == m).sum() == 2 and f("stop")[m], "the split node belongs to A, which ends there, and has two out-links; the stop is the same node"
    assert nt["long"].sum() == 1 and nt["dist"][nt["long"]][0] > 8.0, "the link over the suppressed connector is the one long link"
    assert nt["sstart"].sum() == 3 - 1 or nt["sstart"].sum() == 3, nt["sstart"].sum()
    assert (nt["cell"] == np.floor((nt["pos"] + 50.0) / 2.0).astype(int).clip(0, 49)).all() and nt["dirv"].shape == (len(nt["pos"]), 2)
    assert np.allclose(np.linalg.norm(nt["dirv"], axis=1), 1) and nt["gid"].shape == nt["piece"].shape and set(nt["stats"]) >= {"nodes", "links", "long", "dropped"}
    gm = S.grid_maps(nt)
    assert gm["exists"].sum() == st["nodes"] and gm["uout"].sum() == 1 and gm["uin"].sum() == 1 and np.abs(gm["offset"]).max() <= 1.0 + 1e-6, "an offset leaves its cell"
    assert gm["flags"].shape == (8, 50, 50) and gm["piece"].dtype == np.int32 and (gm["piece"] >= -1).all() and gm["piece"].max() == 2
    return "nodes, flags, pieces, suppression, one long link, section starts, node head maps"


def rules():
    base = _split_graph()
    # events at one place are one node; a cross is a split and a merge; two event places in one cell are one node whose flags add up
    g = dict(base, events=base["events"] + [_ev("cross", 0.1, 0.1, ins=["A"], outs=["B"]), _ev("exit", 0.5, 0.9, ins=["A"], outs=["B"])])
    nt = S.build(g)
    f = lambda name: nt["flags"][:, S._FI[name]]
    m = int(np.where(f("split"))[0][0])
    assert f("merge")[m] and f("stop")[m] and f("exit")[m] and f("split").sum() == 1 and nt["stats"]["ev_merged"] >= 1, "split + stop + cross + exit in one cell: one node"
    # the painted divider lifts the suppression of the connector's points that lie within marker_dist of it
    line = dict(pts=np.stack([np.linspace(0, 20, 41) ** 2 / 20.0, np.linspace(0, 30, 41)], 1) + [1.0, 0.0], start_open=False, end_open=False, corners=[])
    free = S.build(dict(base, lines=dict(lane_divider=[line], road_divider=[], boundary=[])), marker_dist=2.0)
    assert (free["piece"] == 2).sum() > 1 and free["supp"].sum() < S.build(base)["supp"].sum(), "a painted divider near the connector gives nodes on it"
    # the short limit: every link is long below it, none above
    assert S.build(base, short=0.1)["long"].all() and not S.build(base, short=1000.0)["long"].any()
    # tier labels: a point within the blind zone is demanded unless a box hides it; labels without `occ` count as not hidden
    A = base["pieces"][0]
    lab = dict(A, tier=np.full(len(A["pts"]), 2, np.uint8), vis=np.zeros(len(A["pts"]), bool), occ=np.ones(len(A["pts"]), bool))
    got = S.build(dict(base, pieces=[lab] + base["pieces"][1:]))
    pts_of_a = got["pts"][got["off"][0]: got["off"][1]]
    near = np.linalg.norm(pts_of_a, axis=1) <= 8.0                                                  # the blind zone: 8 m, written out here
    assert S.NEAR_BLIND == 8.0
    assert got["pvis"][got["off"][0]: got["off"][1]].sum() == 0 and (got["ptier"][got["off"][0]: got["off"][1]] == 2).all() and near.any(), "hidden: not demanded, also near"
    on_a = got["piece"] == 0
    assert on_a.any() and (got["tier"][on_a] == 2).all() and not got["vis"][on_a].any(), "a node carries the tier and the demanded flag of its own point"
    lab2 = dict(A, tier=np.full(len(A["pts"]), 2, np.uint8), vis=np.zeros(len(A["pts"]), bool))
    got2 = S.build(dict(base, pieces=[lab2] + base["pieces"][1:]))
    pv = got2["pvis"][got2["off"][0]: got2["off"][1]]
    assert (pv == near).all(), "not seen, not hidden: demanded only within the blind zone"
    on_a2 = got2["piece"] == 0
    node_near = np.linalg.norm(got2["pts"][got2["gid"][on_a2]], axis=1) <= 8.0
    assert node_near.any() and not node_near.all() and (got2["vis"][on_a2] == node_near).all(), "a node is demanded as its own point is"
    assert S.build(base)["pvis"].all() and not S.build(base)["ptier"].any(), "without labels: demanded, tier 0"
    return "one node per place, cross, painted dividers, the short limit, tier labels and the demanded rule"


def lattice():
    g = _split_graph()
    n1 = S.build(g, res=1.0)
    n2 = S.build(g)
    assert n1["cell"].max() <= 99 and n1["cell"].max() > 49 and len(n1["pos"]) > len(n2["pos"]), "a 1 m lattice has more nodes and 100 cells a side"
    assert (n1["cell"] == np.floor((n1["pos"] + 50.0).clip(0, 99.999)).astype(int)).all()
    gm = S.grid_maps(n1, n=100, res=1.0)
    assert gm["exists"].shape == (100, 100) and gm["exists"].sum() == len(n1["pos"]) and np.abs(gm["offset"]).max() <= 0.5 + 1e-6
    for bad in (3.0, 0.7):
        try:
            S.build(g, res=bad)
        except ValueError as e:
            assert "divide" in str(e), e
        else:
            raise AssertionError("a cell size that does not divide the window")
    return "the cell size is a parameter, a size that does not divide the window is refused"


def curves():
    nt = S.build(_split_graph())
    fit = S.link_scales(nt)
    assert fit.shape == (len(nt["src"]), 2) and np.isnan(fit[~nt["long"]]).all() and not np.isnan(fit[nt["long"]]).any(), "scales only for the long links"
    assert set(np.unique(fit[nt["long"]])) <= {0.1, 0.25, 0.4, 0.55, 0.7, 0.85}
    cur = S.link_curves(nt, fit=fit)
    assert len(cur) == len(nt["src"]) and all(c.shape[1] == 2 and len(c) >= 3 for c in cur)
    for k, (a, b) in enumerate(zip(nt["src"], nt["dst"])):
        assert np.allclose(cur[k][0], nt["pos"][a]) and np.allclose(cur[k][-1], nt["pos"][b]), "a curve joins its two nodes"
    assert len(S.link_curves(nt, fit_long=False)) == len(cur) and not np.allclose(S.link_curves(nt, fit_long=False)[int(np.argmax(nt["long"]))], cur[int(np.argmax(nt["long"]))])
    h = S.hermite(np.array([0.0, 0.0]), np.array([0.0, 1.0]), np.array([0.0, 10.0]), np.array([0.0, 1.0]))
    assert np.allclose(h[:, 0], 0) and np.allclose(np.diff(h[:, 1]), np.diff(h[:, 1])[0]) and len(h) == 22 and abs(h[-1, 1] - 10) < 1e-12, "a straight pair of poses gives a straight line"
    # the curves cover the GT: the lane points are within 0.3 m of them (the representation check of the card)
    from scipy.spatial import cKDTree
    dec = cKDTree(np.concatenate(cur))
    lane = np.concatenate([np.asarray(p["pts"], float) for p in _split_graph()["pieces"][:2]])
    assert (dec.query(lane)[0] <= 0.3).mean() > 0.999
    return "handle scales fitted for the long links, curves join their nodes and cover the lane"


def refused():
    g = _split_graph()
    for bad in (dict(g, frame="ego"), dict(g, half=60.0)):
        try:
            S.build(bad)
        except ValueError as e:
            assert "lane frame" in str(e), e
        else:
            raise AssertionError("another frame or window")
    assert len(S.build(dict(g, half=None))["pos"]) == len(S.build(g)["pos"]), "a graph without a window size is the rig's"
    empty = S.build(dict(frame="lane", pieces=[], events=[], lines={}))
    assert len(empty["pos"]) == 0 and len(empty["src"]) == 0 and S.grid_maps(empty)["exists"].sum() == 0 and not S.link_curves(empty)
    return "another frame refused, an empty graph gives an empty table"


def same_tangents():
    """the tangents of the sparse map and of the pixel maps are one rule in two files"""
    rng = np.random.RandomState(3)
    for n in (0, 1, 2, 5, 40):
        p = np.cumsum(rng.uniform(-1, 1, (n, 2)), axis=0)
        assert np.array_equal(S._tangents(p), PM._tangents(p)), n
    return "the same tangents as the pixel maps"


def corners():
    """the rules at their edges, each found by a mutant of the code: the window's border cells, a link of exactly the limit's length, events that name only the piece they are on,
    the start events of a piece, a painted divider at exactly marker_dist and of each kind, a node that would link to itself, the shortest Hermite curve"""
    assert (S._cell_of([[-50.4, 50.4], [-50.0, 49.99], [49.99, -50.4]], 50, 2.0) == [[0, 49], [0, 49], [49, 0]]).all(), "a point outside the window is in the border cell"
    assert np.allclose(S._centre_of([0, 49], 2.0), [-49.0, 49.0])
    base = _split_graph()
    nt = S.build(base, short=2.0)
    two = nt["dist"] == 2.0
    assert two.sum() > 5 and not nt["long"][two].any() and nt["long"].any(), "a link as long as the limit is short"
    # an event that names no piece of its own: the piece it is on (`on`) for a stop, the piece it starts for a start / exit
    extra = [_ev("stop", 0.0, -20.0, on="A", s=20.0, n_succ=2), _ev("start", 0.0, 12.0, on="B"), _ev("start", 0.0, 22.0, outs=["B"]), _ev("exit", 0.0, 30.0, outs=["B"])]
    got = S.build(dict(base, events=base["events"] + extra))
    f = lambda name: got["flags"][:, S._FI[name]]
    stop = np.where(f("stop") & (np.abs(got["pos"][:, 1] + 20.0) < 1e-9))[0]
    assert len(stop) == 1 and got["piece"][stop[0]] == 0, "a stop with no in-pieces is on its piece"
    for name, y, n in (("start", 12.0, 1), ("start", 22.0, 1), ("exit", 30.0, 1)):
        m = np.where(f(name) & (np.abs(got["pos"][:, 1] - y) < 1e-9))[0]
        assert len(m) == n and got["piece"][m[0]] == 1, f"{name} at {y}: the piece it starts"
    # a painted divider frees the connector's points within marker_dist, at exactly marker_dist too; a lane divider and a road divider do, a boundary does not
    line = lambda x: dict(pts=np.stack([np.full(61, x), np.linspace(0, 30, 61)], 1), start_open=False, end_open=False, corners=[])
    s = np.linspace(0, 30, 61)
    C = _piece("C", np.stack([np.full(61, 5.0), s], 1), kind="connector", pred=["A"], end_open=True, inter=True)
    straight = dict(base, pieces=[base["pieces"][0], base["pieces"][1], C], events=base["events"][:4] + [_ev("window", 5.0, 30.0, io="out", ins=["C"])])
    held = S.build(straight)["supp"].sum()
    assert held == 61, held
    for kind, freed in (("lane_divider", True), ("road_divider", True), ("boundary", False)):
        lines = dict(lane_divider=[], road_divider=[], boundary=[])
        lines[kind] = [line(6.0)]
        assert (S.build(dict(straight, lines=lines), marker_dist=1.0)["supp"].sum() < held) == freed, kind
    assert S.build(dict(straight, lines=dict(lane_divider=[line(6.0)], road_divider=[], boundary=[])), marker_dist=0.99)["supp"].sum() == held, "one metre away is not within 0.99 m"
    # a closed loop inside one cell has one node and no link from it to itself
    a = np.linspace(0, 2 * np.pi, 13)[:-1]
    ring = _piece("R", np.stack([1 + 0.6 * np.cos(a), 1 + 0.6 * np.sin(a)], 1), succ=["R"])
    loop = S.build(dict(frame="lane", half=50.0, pieces=[ring], events=[], lines={}))
    assert len(loop["pos"]) == 1 and len(loop["src"]) == 0, "a node does not link to itself"
    selfsucc = S.build(dict(frame="lane", half=50.0, pieces=[_piece("P", [[1.0, 1.0]], succ=["P"])], events=[], lines={}))
    assert len(selfsucc["pos"]) == 1 and len(selfsucc["src"]) == 0, "a point that is its own successor gives no link"
    # a fit that holds numbers for every link (the learned scales of a link head do) moves the long links only: a short link keeps the handles of a third of its chord
    nt = S.build(_split_graph())
    cur, plain = S.link_curves(nt, fit=np.full((len(nt["src"]), 2), 0.85)), S.link_curves(nt, fit_long=False)
    short, long_ = np.where(~nt["long"])[0], np.where(nt["long"])[0]
    assert len(short) and len(long_) and all(np.array_equal(cur[k], plain[k]) for k in short) and not any(np.array_equal(cur[k], plain[k]) for k in long_)
    h = S.hermite(np.zeros(2), np.array([0.0, 1.0]), np.array([0.0, 0.3]), np.array([0.0, 1.0]))
    assert len(h) == 3 and np.allclose(h[[0, -1]], [[0, 0], [0, 0.3]]), "a curve has at least three points"
    return "border cells, the limit's length, events by their piece, start events, divider kinds and distance, no self-link, the shortest curve"


PINS = {"1": "36a8f72f51"}          # s1 is the output of `net/prep/qtargets.py` of the lane problem as it was before the table moved here (the same digest, 2026-12-02)


def pinned():
    """the made-up cases give the sparse map pinned to SPARSE_VERSION: other output is another version"""
    h = hashlib.sha1()
    base = _split_graph()
    for g, opts in ((base, {}), (base, dict(res=1.0)), (base, dict(short=4.0)), (dict(base, events=base["events"] + [_ev("cross", 0.1, 0.1, ins=["A"], outs=["B"])]), {})):
        nt = S.build(g, **opts)
        for k in ("cell", "pos", "dirv", "flags", "piece", "j", "ev", "sstart", "tier", "vis", "src", "dst", "long", "dist", "pts", "tan", "pid", "pj", "supp", "off", "gid"):
            h.update(np.round(np.asarray(nt[k], float) * 1e6).astype(np.int64).tobytes())
        for p in nt["path"]:
            h.update(np.asarray(p, np.int64).tobytes())
        gm = S.grid_maps(nt, *(((100, 1.0)) if opts.get("res") == 1.0 else ()))
        for k in sorted(gm):
            h.update(np.round(np.asarray(gm[k], float) * 1e6).astype(np.int64).tobytes())
        for c in S.link_curves(nt):
            h.update(np.round(np.asarray(c, float) * 1e6).astype(np.int64).tobytes())
    got = h.hexdigest()[:10]
    assert PINS.get(S.SPARSE_VERSION) == got, f"sparse map s{S.SPARSE_VERSION}: the made-up cases give {got}, pinned {PINS.get(S.SPARSE_VERSION)}: bump SPARSE_VERSION and pin it"
    return f"s{S.SPARSE_VERSION} = {got}"


def store():
    """load on a made-up lane store: the table of the stored graph, a missing keyframe names the command, only the rig lane_center"""
    from . import lane_gt
    with tempfile.TemporaryDirectory() as root:
        folder = os.path.join(root, "lane", lane_gt.signature(rig="lane_center"))
        os.makedirs(folder)
        token, graph = "a" * 32, dict(_split_graph(), sample="a" * 32, rig="lane_center")
        with gzip.open(os.path.join(folder, token + ".pkl.gz"), "wb") as f:
            pickle.dump(graph, f)
        got, want = S.load(token, data=root), S.build(graph)
        assert all(np.array_equal(got[k], want[k]) for k in ("cell", "pos", "flags", "src", "dst", "long", "pts"))
        assert S.load(token, data=root, res=1.0)["cell"].max() > 49
        try:
            S.load("b" * 32, data=root)
        except FileNotFoundError as e:
            assert "generate-lane" in str(e), e
        else:
            raise AssertionError("a keyframe without lane GT")
        assert S.signature() == lane_gt.signature(rig="lane_center") + "-s" + S.SPARSE_VERSION == S.signature("lane_center")
        for call in (lambda: S.signature("bev_fusion"), lambda: S.load(token, rig="bev_fusion", data=root)):
            try:
                call()
            except ValueError as e:
                assert "lane_center" in str(e), e
            else:
                raise AssertionError("the sparse map is made for the rig lane_center only")
    return "made from the stored lane graph; the signature names lane GT and version; another rig is refused"


def toy():
    return "; ".join(f() for f in (table, rules, corners, lattice, curves, refused, same_tangents, pinned, store))


REAL_PINS = {"1": "6bd3bed099"}   # s1 is the output of `net/prep/qtargets.py` on the lane graphs of scene-0061 (every 4th keyframe) before the table moved here (the same digest, 2026-12-02)


def real_digest(graphs, api):
    """sha1 over every product of `api` for every lane graph: the table (all its arrays, the paths, the counts), the node head's maps at 2 m and 1 m, the Hermite curves with the
    fitted handle scales, and the options marker_dist and short. `api` has build, grid_maps, link_scales, link_curves: this module's `S`, or a shim over the old table code"""
    h = hashlib.sha1()
    num = lambda x: np.round(np.asarray(x, float) * 1e6).astype(np.int64).tobytes()                  # noqa: E731
    for g in graphs:
        for opts in ({}, dict(res=1.0), dict(short=4.0), dict(marker_dist=1.0)):
            nt = api.build(g, **opts)
            for k in sorted(set(nt) - {"stats", "path"}):
                h.update(k.encode() + num(nt[k]))
            for p in nt["path"]:
                h.update(np.asarray(p, np.int64).tobytes())
            h.update(repr(sorted((k, float(v)) for k, v in nt["stats"].items())).encode())
            gm = api.grid_maps(nt, *((100, 1.0) if opts.get("res") == 1.0 else ()))
            for k in sorted(gm):
                h.update(k.encode() + num(gm[k]))
            for c in api.link_curves(nt, fit=api.link_scales(nt)):
                h.update(num(c))
    return h.hexdigest()[:10]


def mini(root):
    """real lane graphs: the table, its maps and its curves agree with each other and with the graph, and the products of all of them are pinned to SPARSE_VERSION"""
    from . import lane_gt
    from .suite import scene_tokens
    tokens = scene_tokens("scene-0061", "v1.0-mini", dataroot=root)[::4]
    maker = lane_gt.LaneGT(root, "v1.0-mini", scenes=["scene-0061"])
    graphs = [maker.graph(t) for t in tokens]
    got = real_digest(graphs, S)
    assert REAL_PINS.get(S.SPARSE_VERSION) == got, f"sparse map s{S.SPARSE_VERSION}: the real lane graphs give {got}, pinned {REAL_PINS.get(S.SPARSE_VERSION)}: bump SPARSE_VERSION and pin it"
    nodes = links = longs = 0
    for g in graphs:
        nt = S.build(g)
        M, L = len(nt["pos"]), len(nt["src"])
        assert M and (nt["cell"] == np.floor((nt["pos"] + 50.0) / 2.0).astype(int).clip(0, 49)).all(), "a node lies in its cell"
        assert len({tuple(c) for c in nt["cell"]}) == M, "at most one node per cell"
        assert (nt["src"] < M).all() and (nt["dst"] < M).all() and (nt["src"] != nt["dst"]).all() and len(nt["path"]) == L
        assert np.allclose(np.linalg.norm(nt["pos"][nt["src"]] - nt["pos"][nt["dst"]], axis=1), nt["dist"]) and ((nt["dist"] > 8.0) == nt["long"]).all()
        assert not nt["supp"][nt["gid"]][~nt["ev"]].any(), "only an event node lies on a suppressed point"
        for e in g["events"]:                               # every event that has a piece in the graph has a node within its cell's reach
            if any(c in {p["id"] for p in g["pieces"]} for c in list(e.get("in", [])) + list(e.get("out", []))):
                assert np.linalg.norm(nt["pos"] - np.asarray(e["pos"]), axis=1).min() < 3.0, e["type"]
        gm = S.grid_maps(nt)
        assert gm["exists"].sum() == M and np.abs(gm["offset"]).max() <= 1.0 + 1e-6 and (gm["flags"].sum(0) >= 0).all()
        cur = S.link_curves(nt, fit_long=False)
        assert len(cur) == L and all(np.allclose(c[0], nt["pos"][a]) and np.allclose(c[-1], nt["pos"][b]) for c, a, b in zip(cur, nt["src"], nt["dst"]))
        nodes, links, longs = nodes + M, links + L, longs + int(nt["long"].sum())
    assert nodes and links, "the mini frames have nodes and links"
    return f"{len(tokens)} real lane graphs: {nodes} nodes, {links} links ({longs} long); cells, links, maps and curves agree"
