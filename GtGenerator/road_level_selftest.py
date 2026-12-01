"""Tests of the road-level GT (road_level.py).  python -m GtGenerator selftest --only road_level

Data-free: made-up lane graphs with a known road level (a two-lane street, both directions, a crossing with a through way and turns, two turning lanes into
one road, a slanted street at the window edge, a way through a crossing that leaves the window), and the store on a made-up lane store.
With nuScenes mini: the road level of real lane graphs holds every lane, its ways start and end on their roads, and nothing jumps.
"""
import gzip
import os
import pickle
import tempfile

import numpy as np

from . import road_level as R


def _line(a, b, step=0.5):
    a, b = np.array(a, float), np.array(b, float)
    n = int(round(np.linalg.norm(b - a) / step)) + 1
    return a + np.linspace(0, 1, n)[:, None] * (b - a)


def _arc(centre, radius, a0, a1, step=0.5):
    n = int(round(abs(a1 - a0) * radius / step)) + 1
    t = np.linspace(a0, a1, n)
    return np.array(centre, float) + radius * np.stack([np.cos(t), np.sin(t)], 1)


def _graph(pieces, succ, connectors=(), areas=(), half=50.0):
    """pieces {id: points}, succ {id: [ids]}, the ids that are lane connectors, intersection rectangles (x0, x1, y0, y1)"""
    out = []
    for name, x in pieces.items():
        kind = "connector" if name in connectors else "lane"
        out.append(dict(id=name, pts=x.astype(np.float32), succ=list(succ.get(name, ())), segments=[dict(kind=kind, i0=0, i1=len(x) - 1)]))
    polys = [dict(exterior=np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float), holes=[]) for x0, x1, y0, y1 in areas]
    return dict(half=half, pieces=out, areas=dict(intersection=polys), sample="toy", frame="lane", location="toy", signature="0" * 10)


def _near(line, points, tol):
    """every point has a place of the polyline within tol"""
    dense = R._resample(line, max(int(R._length(line) * 10), 2))
    return all(np.linalg.norm(dense - p, axis=1).min() <= tol for p in points)


def _sound(r):
    """what every road level must hold"""
    assert r["conn"].shape == (len(r["curves"]), 2), "one curve per connection"
    for x in r["roads"]:
        assert x.dtype == np.float32 and x.ndim == 2 and len(x) >= 2 and np.isfinite(x).all(), "a road is a polyline"
        assert np.linalg.norm(np.diff(x, axis=0), axis=1).max() <= 1.6, "a point about every metre"
    for (a, b), c in zip(r["conn"].tolist(), r["curves"]):
        assert a != b and 0 <= a < len(r["roads"]) and 0 <= b < len(r["roads"]), "a connection joins two roads"
        assert np.allclose(c[0], r["roads"][a][-1], atol=1e-4) and np.allclose(c[-1], r["roads"][b][0], atol=1e-4), "from the end of a to the start of b"
        assert len(c) < 3 or np.linalg.norm(np.diff(c, axis=0), axis=1).max() <= 1.6, "no jump on the way"


def street():
    """two lanes of one direction become one road in their middle; the other direction is its own road"""
    g = _graph({"a": _line((-1.75, -50), (-1.75, 50)), "b": _line((1.75, -50), (1.75, 50)), "c": _line((-5.25, 50), (-5.25, -50))}, {})
    r = R.build(g)
    _sound(r)
    assert len(r["roads"]) == 2 and not len(r["conn"]), [R._length(x) for x in r["roads"]]
    up = next(x for x in r["roads"] if x[-1, 1] > x[0, 1])
    down = next(x for x in r["roads"] if x[-1, 1] < x[0, 1])
    assert np.abs(up[:, 0]).max() < 0.1 and np.abs(down[:, 0] + 5.25).max() < 0.1, "the middle of the two lanes; the opposite lane alone"
    assert min(R._length(up), R._length(down)) > 99, "the whole window"
    return "one road per direction"


def _crossing(extra=False):
    """a street from the south: its two lanes go straight on (to the north road); the right one also turns right to the east"""
    p = {"in1": _line((-1.75, -50), (-1.75, -10)), "in2": _line((1.75, -50), (1.75, -10)),
         "on1": _line((-1.75, -10), (-1.75, 10)), "on2": _line((1.75, -10), (1.75, 10)),
         "out1": _line((-1.75, 10), (-1.75, 50)), "out2": _line((1.75, 10), (1.75, 50)),
         "turn": _arc((11.75, -10), 10.0, np.pi, np.pi / 2), "east": _line((11.75, 0), (50, 0))}
    s = {"in1": ["on1"], "in2": ["on2", "turn"], "on1": ["out1"], "on2": ["out2"], "turn": ["east"]}
    if extra:                                                               # the left lane turns right too, into the same east road
        p["turn2"] = np.concatenate([_line((-1.75, -10), (-1.75, -9.0))[:-1], _arc((11.75, -9.0), 13.5, np.pi, np.pi / 2 + 0.0)])
        p["east2"] = _line((11.75, 4.5), (50, 4.5))
        s["in1"] = ["on1", "turn2"]
        s["turn2"] = ["east2"]
    return _graph(p, s, connectors=("on1", "on2", "turn", "turn2"), areas=[(-8, 11, -9.5, 9.5)])


def crossing():
    r = R.build(_crossing())
    _sound(r)
    south = [k for k, x in enumerate(r["roads"]) if x[0, 1] < -45]
    assert len(south) == 1, "the two lanes from the south are one road"
    a = south[0]
    assert np.abs(r["roads"][a][:, 0]).max() < 0.2 and -13 < r["roads"][a][-1, 1] < -8, ("it ends at the way into the crossing", r["roads"][a][-1])
    ways = [b for x, b in r["conn"].tolist() if x == a]
    assert len(ways) == 2, "one way straight on, one to the right: the two straight lanes are ONE way"
    north = next(b for b in ways if r["roads"][b][-1, 1] > 45)
    east = next(b for b in ways if r["roads"][b][-1, 0] > 45)
    assert np.abs(r["roads"][north][:, 0]).max() < 0.2 and np.abs(r["roads"][east][-20:, 1]).max() < 0.2, "the roads behind the crossing, each in its middle"
    turn = r["curves"][r["conn"].tolist().index([a, east])]
    assert _near(turn, _arc((11.75, -10), 10.0, np.pi * 0.85, np.pi * 0.65), 2.5), "the way to the right follows the turning lane"
    y0 = r["roads"][a][-1, 1]
    first = turn[(turn[:, 1] < y0 + 2.0) & (turn[:, 1] >= y0)]
    assert len(first) >= 2 and np.abs(first[:, 0]).max() < 0.8, ("it leaves the road from its line and in its direction, not from the lane's", first)
    return "a road ends where its lanes enter the crossing; one way per pair of roads"


def two_turns():
    """two lanes turning into one carriageway are one connection"""
    r = R.build(_crossing(extra=True))
    _sound(r)
    a = next(k for k, x in enumerate(r["roads"]) if x[0, 1] < -45)
    ways = [b for x, b in r["conn"].tolist() if x == a]
    assert len(ways) == 2, ("straight on and ONE way to the right", [r["roads"][b][-1] for b in ways])
    east = next(b for b in ways if r["roads"][b][-1, 0] > 45)
    assert np.abs(r["roads"][east][-20:, 1] - 2.25).max() < 0.3, "the middle of the two lanes to the east"
    return "two turning lanes, one way"


def edge():
    """a slanted street: at the window's side its lanes stop one after the other, the road line does not bend there"""
    d = np.array((1.0, 0.8)) / np.hypot(1, 0.8)
    n = np.array((-d[1], d[0]))
    lanes = {}
    for name, off in (("a", -3.5), ("b", 0.0), ("c", 3.5)):
        x = _line(n * off - d * 90, n * off + d * 90, 0.5)
        lanes[name] = x[(np.abs(x) <= 50).all(1)]
    r = R.build(_graph(lanes, {}))
    _sound(r)
    assert len(r["roads"]) == 1, len(r["roads"])
    assert np.abs(r["roads"][0] @ n).max() < 0.3, ("the middle lane up to the edge", np.abs(r["roads"][0] @ n).max())
    assert np.abs(r["roads"][0]).max() <= 50.0 and np.abs(r["roads"][0][[0, -1]]).max(1).min() > 49.0, "cut at the window, from side to side"
    two = {k: lanes[k] for k in ("a", "b")}                                 # the middle of two lanes lies between the places where they are cut
    r = R.build(_graph(two, {}))
    _sound(r)
    assert len(r["roads"]) == 1 and np.abs(r["roads"][0]).max() <= 50.0 and np.abs(r["roads"][0] @ n + 1.75).max() < 0.3, [x[[0, -1]] for x in r["roads"]]
    return "straight up to the window's side"


def open_way():
    """a way into a crossing that leaves the window is not lost"""
    g = _graph({"in": _line((0, -50), (0, 20)), "turn": np.concatenate([_arc((10, 20), 10.0, np.pi, np.pi / 2)[:-1], _line((10, 30), (50, 30))])},
               {"in": ["turn"]}, connectors=("turn",), areas=[(-10, 60, 20.5, 45)])
    r = R.build(g)
    _sound(r)
    ends = [x[-1] for x in r["roads"]]
    assert len(r["roads"]) == 2 and len(r["conn"]) == 1 and any(e[0] > 49 for e in ends), (len(r["roads"]), ends)
    a, b = r["conn"][0].tolist()
    assert r["roads"][a][0, 1] < -45 and r["roads"][b][-1, 0] > 49, "the way leads from the road into the crossing out of the window"
    assert R.build(dict(g, pieces=[]))["roads"] == [], "an empty graph is an empty road level"
    return "ways out of the window are roads of their own"


def deterministic():
    a, b = R.build(_crossing(extra=True)), R.build(_crossing(extra=True))
    assert np.array_equal(a["conn"], b["conn"]) and all(np.array_equal(x, y) for x, y in zip(a["roads"] + a["curves"], b["roads"] + b["curves"]))
    return "the same graph, the same road level"


def store():
    """generate / load on a made-up lane store"""
    from . import lane_gt
    with tempfile.TemporaryDirectory() as root:
        folder = os.path.join(root, "lane", lane_gt.signature(rig="lane_center"))
        os.makedirs(folder)
        tokens = ["a" * 32, "b" * 32]
        for t in tokens:
            with gzip.open(os.path.join(folder, t + ".pkl.gz"), "wb") as f:
                pickle.dump(dict(_crossing(), sample=t, rig="lane_center"), f)
        try:
            R.load(tokens[0], data=root)
        except FileNotFoundError as e:
            assert "generate-road" in str(e), e
        else:
            raise AssertionError("nothing is stored yet")
        first = R.generate(data=root, tokens=tokens[:1], verbose=False)
        assert first["made"] == 1 and not first["complete"] and R.held(data=root) == set(tokens[:1])
        second = R.generate(data=root, verbose=False)
        assert second["made"] == 1 and second["complete"] and second["keyframes"] == 2, second
        assert R.generate(data=root, verbose=False)["made"] == 0 and R.generate(data=root, force=True, verbose=False)["made"] == 2
        got = R.load(tokens[1], data=root)
        assert got["sample"] == tokens[1] and got["signature"] == R.signature() == lane_gt.signature(rig="lane_center") + "-r" + R.ROAD_VERSION
        assert np.array_equal(got["conn"], R.build(_crossing())["conn"])
        assert sorted(os.listdir(R.store_dir(data=root))) == sorted([t + ".pkl.gz" for t in tokens] + ["index.json"]), "no tmp files left"
        try:
            R.generate(data=root, tokens=["c" * 32], verbose=False)
        except ValueError as e:
            assert "no stored lane GT" in str(e)
        else:
            raise AssertionError("a keyframe without lane GT")
    return "resumable; made only from stored lane GT"


def toy():
    return "; ".join(f() for f in (street, crossing, two_turns, edge, open_way, deterministic, store))


def mini(root):
    """real lane graphs: every lane has a road beside it, the ways hold, no road leads nowhere inside the window"""
    from . import lane_gt
    from .suite import scene_tokens
    tokens = scene_tokens("scene-0061", "v1.0-mini", dataroot=root)[::4]
    maker = lane_gt.LaneGT(root, "v1.0-mini", scenes=["scene-0061"])
    total, bare, frames = 0, 0, 0
    for t in tokens:
        g = maker.graph(t)
        r = R.build(g)
        _sound(r)
        lines = [R._resample(x, max(int(R._length(x) * 2), 2)) for x in r["roads"] + r["curves"] if len(x) >= 2]
        pts = np.concatenate(lines) if lines else np.zeros((0, 2))
        heads = np.concatenate([R._heading(x) for x in lines]) if lines else np.zeros((0, 2))
        for pc in g["pieces"]:
            x = np.asarray(pc["pts"], float)
            if len(x) < 2:
                continue
            h = R._heading(x)
            for p, d in zip(x[::2], h[::2]):
                if np.abs(p).max() < g["half"] - 1:
                    near = (np.linalg.norm(pts - p, axis=1) < 8.0) & (heads @ d > np.cos(np.radians(30)))
                    total += 1
                    bare += not near.any()
        frames += 1
    assert total > 1000 and bare / total < 0.01, (bare, total)
    return f"{frames} keyframes: {100 * (1 - bare / total):.2f} % of the lane points have a road within 8 m the same way"
