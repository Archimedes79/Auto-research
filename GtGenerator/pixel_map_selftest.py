"""Tests of the pixel maps (pixel_map.py).  python -m GtGenerator selftest --only pixel_map

Data-free: made-up lane graphs with known rasters (a straight divider on exact cells, a diagonal through cell corners, random segments against a dense walk,
the distance to a line against the exact value, events with the peak 1 and no peak for a window event, a road square with a hole against the exact cell
coverage, an intersection that touches a cell by 1 cm, a polygon edge on a cell edge, the two dilations, the centre points), empty and degenerate graphs,
the groups asked for, a graph of another frame refused, a digest of the made-up cases pinned to PIXEL_VERSION, and `load` on a made-up lane store.
With nuScenes mini: real lane graphs give maps of the right shape and range whose cells agree with their own graph.
"""
import gzip
import hashlib
import os
import pickle
import tempfile

import numpy as np

from . import pixel_map as P


def _sq(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def _line(*p):
    return dict(pts=np.array(p, np.float32), start_open=False, end_open=False, corners=[])


def _event(t, x, y):
    return dict(type=t, pos=[x, y], **{"in": [], "out": []})


def lines():
    g = dict(lines=dict(lane_divider=[_line((3.4, -20.0), (3.4, 20.0))], road_divider=[_line((-10.0, -10.0), (10.0, 10.0))], boundary=[]), pieces=[], events=[],
             areas={})
    mask, dist = P._lines(g)
    assert mask.shape == dist.shape == (3, 200, 200) and mask.dtype == dist.dtype == np.float32
    assert set(zip(*np.nonzero(mask[0]))) == {(106, j) for j in range(60, 140)}, "divider cells"
    assert set(zip(*np.nonzero(mask[1]))) == {(80 + k, 80 + k) for k in range(40)}, "a diagonal through the cell corners passes only the diagonal cells"
    assert mask[2].sum() == 0 and (dist[2] == 2.0).all(), "a class without lines: mask 0, dist = trunc"
    xc = -50 + 0.5 * (np.arange(200) + 0.5)
    ref = np.minimum(np.abs(xc[:, None] - 3.4), 2.0) * np.ones((1, 200))          # exact distance to the infinite line, valid where the foot point is
    inner = (np.abs(xc[None, :]) < 19.0) * np.ones((200, 1), bool)
    err = np.abs(dist[0] - ref)[inner]
    assert err.max() < 0.0085 and (dist[0][inner] >= ref[inner] - 1e-6).all(), err.max()       # sampled every 0.1 m
    assert abs(dist[0, 106, 140] - np.hypot(0.15, 0.25)) < 1e-5 and dist[0, 0, 100] == 2.0, "beyond the end: the distance to the end point; far away: trunc"
    rng = np.random.RandomState(0)
    for _ in range(30):                                                          # random segments against a dense walk along them
        a, b = rng.uniform(-45, 45, (2, 2))
        w = a + np.linspace(0, 1, int(np.linalg.norm(b - a) / 1e-4) + 2)[:, None] * (b - a)
        ref = np.zeros((200, 200), bool)
        c = np.floor((w + 50) / 0.5).astype(int)
        ref[c[:, 0], c[:, 1]] = True
        assert (P._cells_on([np.stack([a, b])], 200, 0.5) == ref).all(), (a, b)
    return "line cells exact, distance within 0.0085 m"


def events():
    g = dict(events=[_event("split", 0.5, 0.5), _event("split", 1.5, 0.5), _event("cross", 10.5, 10.5), _event("window", -20.5, -20.5),
                     _event("exit", -20.5, 20.5), _event("stop", 30.5, -30.5), _event("merge", 5.5, -5.5), _event("start", -40.5, 0.5),
                     _event("end", 40.5, 0.5), _event("unknown_kind", 0.5, 40.5)])
    h = P._events(g)
    assert h.shape == (6, 100, 100) and abs(h[0, 50, 50] - 1.0) < 1e-6 and abs(h[0, 51, 50] - 1.0) < 1e-6 and abs(h[0, 50, 51] - np.exp(-1 / 4.5)) < 1e-6, \
        "peak 1, maximum not sum"
    assert abs(h[0, 60, 60] - 1) < 1e-6 and abs(h[1, 60, 60] - 1) < 1e-6, "a cross is a split and a merge"
    assert abs(h[3, 29, 70] - 1) < 1e-6 and abs(h[2, 80, 19] - 1) < 1e-6
    for channel, cell in ((1, (55, 44)), (4, (9, 50)), (5, (90, 50)), (3, (29, 70)), (2, (80, 19))):       # merge, start, end, exit, stop: the channel in the order of PIXEL_EVENTS
        assert abs(h[channel][cell] - 1) < 1e-6 and np.delete(h[(slice(None),) + cell], channel).max() < 1e-3, (P.PIXEL_EVENTS[channel], cell)
    assert h[:, 29, 29].max() < 1e-3 and h[:, 50, 90].max() < 1e-3, "a window event and an unknown kind draw nothing (only the tails of other events)"
    assert h.max() == 1.0
    return "event heat"


def areas():
    # a road square [0.5, 9]^2 with the hole [2, 6]^2 against the exact cell coverage (edges on the 0.5 m sub-cell grid, so 4 x 4 sub-cells are exact);
    # the intersection square [1.99, 6] x [0, 6] touches the column x in [0, 2] by 1 cm
    cov = lambda lo, hi: np.clip(np.minimum(hi, 2 * np.arange(-25, 25) + 2) - np.maximum(lo, 2 * np.arange(-25, 25)), 0, 2)
    exp = ((cov(0.5, 9)[:, None] * cov(0.5, 9)[None] - cov(2, 6)[:, None] * cov(2, 6)[None]) / 4 >= 0.5)
    road = dict(exterior=_sq(0.5, 0.5, 9, 9), holes=[_sq(2, 2, 6, 6)], area=56.0)
    g = dict(areas=dict(road=[road], intersection=[dict(exterior=_sq(1.99, 0, 6, 6), holes=[], area=24.0)]))
    r2 = P._areas(g)
    assert r2.shape == (2, 50, 50) and (r2[0] == exp).all() and exp.sum() == 18 and r2[0, 26, 26] == 0 and r2[0, 29, 29] == 0 and r2[0, 25, 25] == 1
    assert set(zip(*np.nonzero(r2[1]))) == {(i, j) for i in (25, 26, 27) for j in (25, 26, 27)}, "any coverage, 1 cm counts"
    g["areas"]["intersection"] = [dict(exterior=_sq(2, 0, 6, 6), holes=[], area=24.0)]
    assert set(zip(*np.nonzero(P._areas(g)[1]))) == {(i, j) for i in (26, 27) for j in (25, 26, 27)}, "a polygon edge on a cell edge does not mark the neighbour"
    r3 = P._areas(g, dilate=2.0)
    assert r3[1].sum() > P._areas(g)[1].sum() and (r3[0] == P._areas(g)[0]).all(), "dilate grows the INTERSECTION polygons only"
    r4 = P._areas(g, dilate_road=2.0)
    assert r4[0].sum() > r2[0].sum() and (r4[1] == P._areas(g)[1]).all(), "dilate_road grows the road polygons only"
    # a self-intersecting polygon (a bow tie) is made valid and gives what its two triangles give; a hole of two points is no hole
    tri = lambda *p: dict(exterior=np.array(p, float), holes=[], area=0.0)
    bow = dict(exterior=np.array([[0, 0], [12, 12], [12, 0], [0, 12]], float), holes=[], area=0.0)
    pair = [tri((0, 0), (6, 6), (0, 12)), tri((6, 6), (12, 12), (12, 0))]
    both = P._areas(dict(areas=dict(road=pair, intersection=pair)))
    knot = P._areas(dict(areas=dict(road=[bow], intersection=[bow])))
    assert both[0].sum() > 0 and both[1].sum() > 0 and (knot == both).all(), "a bow tie = its two triangles"
    flat = dict(road, holes=[np.array([[3.0, 3.0], [4.0, 4.0]])])
    assert (P._areas(dict(areas=dict(road=[flat], intersection=[])))[0] == P._areas(dict(areas=dict(road=[dict(road, holes=[])], intersection=[])))[0]).all()
    return "road coverage exact, intersection by any touch, bow ties made valid"


def centre():
    pc = lambda pts: dict(pts=np.array(pts, np.float32))
    g = dict(pieces=[pc([(0, y) for y in np.arange(-10, 10.1, 0.5)]), pc([(1.0, 1.0)]), pc([(48.0, 0.0), (49.0, 0.0)]),
                     pc([(40.0, y) for y in np.arange(46.0, 50.1, 0.5)])])
    p, t = P._centre(g)
    assert p.dtype == t.dtype == np.float32 and len(p) == 41 + 4 + 0 and np.allclose(np.linalg.norm(t, axis=1), 1) and np.allclose(t[:41], [0, 1]), len(p)
    p, t = P._centre(g, box=50.0)
    assert len(p) == 41 + 2 + 8, "a box of 50 m keeps the points below 50 m: the one at y = 50 is out"
    # a curved piece: the tangent is the central difference (the analytic direction of the arc to 0.001 rad inside, the one-sided difference at the two ends)
    a = np.arange(0.0, np.pi / 2 + 1e-9, 0.5 / 10.0)
    arc = 10.0 * np.stack([np.sin(a), 1 - np.cos(a)], 1) - [0, 10.0]
    p, t = P._centre(dict(pieces=[pc(arc)]))
    want = np.stack([np.cos(a), np.sin(a)], 1)
    assert len(p) == len(a) and np.abs(t[1:-1] - want[1:-1]).max() < 1e-3 and np.abs(t[[0, -1]] - want[[0, -1]]).max() < 0.03, np.abs(t - want).max()
    return "centre points"


def empty():
    e = P.build(dict(lines=dict(lane_divider=[_line((1.0, 1.0))], road_divider=[], boundary=[]), pieces=[], events=[],
                     areas=dict(road=[dict(exterior=np.zeros((2, 2)), holes=[], area=0.0), dict(exterior=_sq(0, 0, 0, 0), holes=[], area=0.0)], intersection=[])))
    assert not e["lines_mask"].any() and (e["lines_dist"] == 2.0).all() and not e["events1"].any() and not e["road2"].any() and e["g05"].shape == (0, 2)
    assert set(e) == {"lines_mask", "lines_dist", "g05", "t05", "events1", "road2", "ms", "ms_parts"}
    return "empty and degenerate graphs give zeros"


def groups():
    g = _crossing_like()
    full = P.build(g)
    for only, keys in (("lines", {"lines_mask", "lines_dist"}), ("centre", {"g05", "t05"}), ("events", {"events1"}), ("areas", {"road2"})):
        part = P.build(g, only=(only,))
        assert set(part) == keys | {"ms", "ms_parts"} and set(part["ms_parts"]) == {only}, only
        assert all(np.array_equal(part[k], full[k]) for k in keys), f"the group {only} alone gives what the whole gives"
    assert set(P.build(g, only=("events", "areas"))) == {"events1", "road2", "ms", "ms_parts"}
    assert set(P.build(g, only="lines")) == {"lines_mask", "lines_dist", "ms", "ms_parts"}, "a bare string names one group"
    # the options reach their groups through `build` (the loaders call it so): box 50 keeps the four points of the piece at y = -49.5 .. -48 that 48 drops
    assert len(P.build(g, only=("centre",), box=50.0)["g05"]) - len(P.build(g, only=("centre",))["g05"]) == 4
    base = P.build(g, only=("areas",))["road2"]
    wide_road, wide_inter = P.build(g, only=("areas",), dilate_road=2.0)["road2"], P.build(g, only=("areas",), dilate=2.0)["road2"]
    assert wide_road[0].sum() > base[0].sum() and (wide_road[1] == base[1]).all(), "dilate_road reaches the road polygons only"
    assert wide_inter[1].sum() > base[1].sum() and (wide_inter[0] == base[0]).all(), "dilate reaches the intersection polygons only"
    assert P.build(dict(g, half=None))["road2"].shape == (2, 50, 50), "a graph without a window size is the rig's"
    try:
        P.build(g, only=("lines", "nope"))
    except ValueError as e:
        assert "nope" in str(e)
    else:
        raise AssertionError("an unknown group")
    for bad in (dict(g, frame="ego"), dict(g, half=60.0)):
        try:
            P.build(bad)
        except ValueError as e:
            assert "lane frame" in str(e), e
        else:
            raise AssertionError("another frame or window")
    assert P.build(dict(g, frame="lane", half=50.0))["road2"].shape == (2, 50, 50)
    assert P.PIXEL_LINES == ("lane_divider", "road_divider", "boundary") and P.PIXEL_EVENTS == ("split", "merge", "stop", "exit", "start", "end")
    return "groups alone equal the whole; another frame refused"


def _crossing_like():
    ys = np.stack([np.zeros(101), np.arange(-50, 0.1, 0.5)], 1)
    return dict(frame="lane", half=50.0, pieces=[dict(pts=ys.astype(np.float32)), dict(pts=np.stack([np.arange(0, 20.1, 0.5) / 4, np.arange(0, 20.1, 0.5)], 1))],
                events=[_event("split", 0.0, 0.0), _event("stop", 0.0, -3.0)],
                lines=dict(lane_divider=[_line((-1.75, -50.0), (-1.75, 0.0))], road_divider=[], boundary=[_line((-5.0, -50.0), (-5.0, 30.0)), _line((5.0, -50.0), (5.0, 30.0))]),
                areas=dict(road=[dict(exterior=_sq(-5, -50, 5, 30), holes=[], area=0.0)], intersection=[dict(exterior=_sq(-6, -6, 6, 6), holes=[], area=0.0)]))


def _curved():
    """a curved piece, a divider with bends and a one-point line, merge / start / end / window events, a road with a hole and a bow tie, the bow tie as an intersection"""
    a = np.arange(0.0, np.pi / 2 + 1e-9, 0.05)
    arc = 10.0 * np.stack([np.sin(a), 1 - np.cos(a)], 1) - [0, 10.0] + [3.0, 0.0]
    bow = dict(exterior=np.array([[8, 8], [14, 14], [14, 8], [8, 14]], float), holes=[], area=0.0)
    road = dict(exterior=_sq(-20, -20, 20, 20), holes=[_sq(-4, -4, 4, 4)], area=0.0)
    return dict(frame="lane", half=50.0, pieces=[dict(pts=arc.astype(np.float32))],
                events=[_event("merge", 5.5, -5.5), _event("start", -40.5, 0.5), _event("end", 40.5, 0.5), _event("window", 0.5, 0.5)],
                lines=dict(lane_divider=[_line((-3.0, -30.0), (-2.0, -10.0), (6.0, 20.0))], road_divider=[_line((0.0, 0.0))], boundary=[]),
                areas=dict(road=[road, bow], intersection=[bow]))


PINS = {"1": "f7a9dc7622"}          # x1 is the output of `net/prep/qraster.py` of the lane problem as it was before the maps moved here (the same digest, 2026-12-01)


def pinned():
    """the made-up cases give the pixel maps pinned to PIXEL_VERSION: other output is another version"""
    h = hashlib.sha1()
    for g in (_crossing_like(), dict(_crossing_like(), areas={}), _curved()):
        for dilate in (0.0, 2.0):
            r = P.build(g, dilate=dilate)
            for k in ("lines_mask", "lines_dist", "g05", "t05", "events1", "road2"):
                h.update(np.round(np.asarray(r[k], float) * 1e4).astype(np.int32).tobytes())
    got = h.hexdigest()[:10]
    assert PINS.get(P.PIXEL_VERSION) == got, f"pixel maps x{P.PIXEL_VERSION}: the made-up cases give {got}, pinned {PINS.get(P.PIXEL_VERSION)}: bump PIXEL_VERSION and pin it"
    return f"x{P.PIXEL_VERSION} = {got}"


def deterministic():
    a, b = P.build(_crossing_like()), P.build(_crossing_like())
    assert all(np.array_equal(a[k], b[k]) for k in ("lines_mask", "lines_dist", "g05", "t05", "events1", "road2"))
    return "the same graph, the same maps"


def store():
    """load on a made-up lane store: the maps of the stored graph, a missing keyframe names the command"""
    from . import lane_gt
    with tempfile.TemporaryDirectory() as root:
        folder = os.path.join(root, "lane", lane_gt.signature(rig="lane_center"))
        os.makedirs(folder)
        token, graph = "a" * 32, dict(_crossing_like(), sample="a" * 32, rig="lane_center")
        with gzip.open(os.path.join(folder, token + ".pkl.gz"), "wb") as f:
            pickle.dump(graph, f)
        got, want = P.load(token, data=root), P.build(graph)
        assert all(np.array_equal(got[k], want[k]) for k in ("lines_mask", "lines_dist", "g05", "t05", "events1", "road2"))
        assert set(P.load(token, data=root, only=("events",))) == {"events1", "ms", "ms_parts"}
        try:
            P.load("b" * 32, data=root)
        except FileNotFoundError as e:
            assert "generate-lane" in str(e), e
        else:
            raise AssertionError("a keyframe without lane GT")
        assert P.signature() == lane_gt.signature(rig="lane_center") + "-x" + P.PIXEL_VERSION == P.signature("lane_center")
        for call in (lambda: P.signature("bev_fusion"), lambda: P.load(token, rig="bev_fusion", data=root)):
            try:
                call()
            except ValueError as e:
                assert "lane_center" in str(e), e
            else:
                raise AssertionError("the maps are made for the rig lane_center only")
    return "made from the stored lane graph; the signature names lane GT and version; another rig is refused"


def toy():
    return "; ".join(f() for f in (lines, events, areas, centre, empty, groups, deterministic, pinned, store))


def mini(root):
    """real lane graphs: the maps have the shape and range of the contract and agree with the graph they are made from"""
    from . import lane_gt
    from .suite import scene_tokens
    tokens = scene_tokens("scene-0061", "v1.0-mini", dataroot=root)[::4]
    maker = lane_gt.LaneGT(root, "v1.0-mini", scenes=["scene-0061"])
    pieces = cells = 0
    for t in tokens:
        g = maker.graph(t)
        r = P.build(g)
        assert r["lines_mask"].shape == r["lines_dist"].shape == (3, 200, 200) and r["events1"].shape == (6, 100, 100) and r["road2"].shape == (2, 50, 50)
        assert set(np.unique(r["lines_mask"])) <= {0.0, 1.0} and r["lines_dist"].min() >= 0 and r["lines_dist"].max() <= 2.0
        on = r["lines_mask"] > 0
        if on.any():                                    # a cell a line passes through: its centre is at most half a cell diagonal (+ the 0.1 m sampling) from it
            assert r["lines_dist"][on].max() <= 0.5 * np.sqrt(2) / 2 + 0.06, "a line cell is near its line"
        assert r["events1"].min() >= 0 and r["events1"].max() <= 1.0 + 1e-6 and set(np.unique(r["road2"])) <= {0.0, 1.0}
        assert r["g05"].shape == r["t05"].shape and np.abs(r["g05"]).max(initial=0) < 48.0 and np.allclose(np.linalg.norm(r["t05"], axis=1), 1, atol=1e-5)
        for e in g["events"]:                           # the heat peaks where an event of a drawn type lies (within its cell)
            c = _channels(e["type"])
            if c and np.abs(np.asarray(e["pos"])).max() < 49.0:
                i, j = np.clip(np.floor(np.asarray(e["pos"]) + 50.0).astype(int), 0, 99)
                assert max(r["events1"][k, i, j] for k in c) > np.exp(-(2 * 0.5 ** 2) / (2 * 1.5 ** 2)) - 1e-5, "event heat at the event"
        pieces += len(g["pieces"])
        cells += int(on.sum())
    assert pieces and cells, "the mini frames have lanes and lines"
    return f"{len(tokens)} real lane graphs: shapes, ranges, line cells near their lines, event peaks at the events"


def _channels(kind):
    """the channels of an event type, written out here and not read from the module under test"""
    return {"split": (0,), "merge": (1,), "stop": (2,), "exit": (3,), "start": (4,), "end": (5,), "cross": (0, 1)}.get(kind, ())
