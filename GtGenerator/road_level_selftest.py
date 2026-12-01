"""Tests of the road-level GT (road_level.py).  python -m GtGenerator selftest --only road_level

Data-free: made-up lane graphs with a known road level (a two-lane street, both directions, a crossing with a through way and turns, two turning lanes into
one road, a slanted street at the window edge, a way through a crossing that leaves the window, a leg that is all intersection), the two rules that once
cut ways (a repeated way, a shortcut), a digest of those outputs pinned to ROAD_VERSION, and the store on a made-up lane store.
With nuScenes mini: the road level of real lane graphs holds every lane and every way of a lane through a crossing, no road lies on another, its ways
start and end on their roads, and nothing jumps.
"""
import gzip
import hashlib
import json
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


def _street():
    return _graph({"a": _line((-1.75, -50), (-1.75, 50)), "b": _line((1.75, -50), (1.75, 50)), "c": _line((-5.25, 50), (-5.25, -50))}, {})


def street():
    """two lanes of one direction become one road in their middle; the other direction is its own road"""
    r = R.build(_street())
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


def _slanted(names="abc"):
    d = np.array((1.0, 0.8)) / np.hypot(1, 0.8)
    n = np.array((-d[1], d[0]))
    lanes = {}
    for name, off in (("a", -3.5), ("b", 0.0), ("c", 3.5)):
        x = _line(n * off - d * 90, n * off + d * 90, 0.5)
        lanes[name] = x[(np.abs(x) <= 50).all(1)]
    return {k: lanes[k] for k in names}, n


def edge():
    """a slanted street: at the window's side its lanes stop one after the other, the road line does not bend there"""
    lanes, n = _slanted()
    r = R.build(_graph(lanes, {}))
    _sound(r)
    assert len(r["roads"]) == 1, len(r["roads"])
    assert np.abs(r["roads"][0] @ n).max() < 0.3, ("the middle lane up to the edge", np.abs(r["roads"][0] @ n).max())
    assert np.abs(r["roads"][0]).max() <= 50.0 and np.abs(r["roads"][0][[0, -1]]).max(1).min() > 49.0, "cut at the window, from side to side"
    r = R.build(_graph(_slanted("ab")[0], {}))                              # the middle of two lanes lies between the places where they are cut
    _sound(r)
    assert len(r["roads"]) == 1 and np.abs(r["roads"][0]).max() <= 50.0 and np.abs(r["roads"][0] @ n + 1.75).max() < 0.3, [x[[0, -1]] for x in r["roads"]]
    return "straight up to the window's side"


def _leaving():
    return _graph({"in": _line((0, -50), (0, 20)), "turn": np.concatenate([_arc((10, 20), 10.0, np.pi, np.pi / 2)[:-1], _line((10, 30), (50, 30))])},
                  {"in": ["turn"]}, connectors=("turn",), areas=[(-10, 60, 20.5, 45)])


def open_way():
    """a way into a crossing that leaves the window is not lost"""
    g = _leaving()
    r = R.build(g)
    _sound(r)
    ends = [x[-1] for x in r["roads"]]
    assert len(r["roads"]) == 2 and len(r["conn"]) == 1 and any(e[0] > 49 for e in ends), (len(r["roads"]), ends)
    a, b = r["conn"][0].tolist()
    assert r["roads"][a][0, 1] < -45 and r["roads"][b][-1, 0] > 49, "the way leads from the road into the crossing out of the window"
    assert R.build(dict(g, pieces=[]))["roads"] == [], "an empty graph is an empty road level"
    return "ways out of the window are roads of their own"


def _leg():
    """a road from the north goes straight on into a leg that is all intersection; a road from the east turns into the same leg"""
    turn = np.concatenate([_arc((12, 8), 12.0, np.pi / 2, np.pi)[:-1], _line((0, 8), (0, -50))])
    return _graph({"north": _line((0, 50), (0, 10)), "down": _line((0, 10), (0, -50)), "east": _line((50, 20), (12, 20)), "turn": turn},
                  {"north": ["down"], "east": ["turn"]}, connectors=("down", "turn"), areas=[(-8, 13, -50.5, 9.5)])


def _doubled(r):
    """metres of road that lie, at least 15 m of them, within 0.75 m of another road of the same direction"""
    xs = [R._resample(x.astype(float), max(int(R._length(x)), 1) + 1) for x in r["roads"]]
    total = 0
    for a, x in enumerate(xs):
        for b, y in enumerate(xs):
            if a < b:
                d = np.linalg.norm(x[:, None] - y[None], axis=2)
                same = (d.min(1) <= 0.75) & ((R._heading(x) * R._heading(y)[d.argmin(1)]).sum(1) > 0.97)
                total += int(same.sum()) if same.sum() >= 15 else 0
    return total


def _reaches(r, start, goal):
    """a directed way over roads and connections from the road `start` to the road `goal`"""
    seen, todo = set(), [start]
    while todo:
        a = todo.pop()
        if a not in seen:
            seen.add(a)
            todo += [b for x, b in r["conn"].tolist() if x == a]
    return goal in seen


def one_leg():
    """a leg without a road lane is drawn once, and both roads that lead into it reach its end"""
    r = R.build(_leg())
    _sound(r)
    assert _doubled(r) == 0, ("a road lies on a road", [x[[0, -1]].tolist() for x in r["roads"]])
    north = next(k for k, x in enumerate(r["roads"]) if x[0, 1] > 49)
    east = next(k for k, x in enumerate(r["roads"]) if x[0, 0] > 49)
    ends = [k for k, x in enumerate(r["roads"]) if x[-1, 1] < -49]
    assert len(ends) == 1 and _reaches(r, north, ends[0]) and _reaches(r, east, ends[0]), (ends, r["conn"].tolist())
    return "a leg that is all intersection: one road, both ways into it"


def repeated():
    """a connection that runs beside a way over another road goes only when that way is about the same: not when it makes a loop"""
    window = (-50.0, 50.0, -50.0, 50.0)
    a, c, direct = _line((0, -50), (0, -8), 1.0), _line((0, 8), (0, 50), 1.0), _line((0, -8), (0, 8), 1.0)
    for name, b, stays in (("a bypass", _line((1, -6), (1, 6), 1.0), False),
                           ("a loop", np.concatenate([_line((1, -6), (1, 6), 1.0), _line((2, 6), (30, 6), 1.0), _line((30, 7), (1, 7), 1.0)]), True)):
        conn = {(0, 2): direct, (0, 1): np.stack([a[-1], b[0]]), (1, 2): np.stack([b[-1], c[0]])}
        _, pairs, _ = R._tidy([a, b, c], conn, window)
        assert ([0, 2] in pairs.tolist()) == stays, (name, pairs.tolist())
    return "a repeated way goes, the way beside a loop stays"


def shortcuts():
    """a link that others make is dropped; a way that comes back through its own start makes no link (two links between a pair once cut a road)"""
    pos = np.array([(0, 0), (0, 1), (0, 2)], float)
    assert (0, 2) in R._without_shortcuts(pos, {(0, 1), (1, 0), (0, 2)}), "0 -> 1 -> 0 -> 2 is no way to 2"
    assert R._without_shortcuts(pos, {(0, 1), (1, 2), (0, 2)}) == {(0, 1), (1, 2)}, "0 -> 2 is made by 0 -> 1 -> 2"
    return "no way back through the start"


def dissolved():
    """a very short road goes into the connections around it, and they join only what a lane path leads through"""
    window = (-50.0, 50.0, -50.0, 50.0)
    roads = [_line((0, -50), (0, -5), 1.0), _line((50, 0), (5, 0), 1.0), _line((0, -0.4), (0, 0.45), 0.4), _line((0, 5), (0, 50), 1.0),
             _line((-5, 2), (-50, 2), 1.0)]
    south, east, short, north, west = range(5)
    conn = {(a, b): np.stack([roads[a][-1], roads[b][0]]) for a, b in ((south, short), (east, short), (short, north), (short, west))}
    lanes = {(south, north), (east, north), (east, west)}                    # no lane leads from the south to the west
    _, pairs, _ = R._tidy(roads, conn, window, lambda a, b, within: (a, b) in lanes)
    assert {tuple(k) for k in pairs.tolist()} == {(0, 2), (1, 2), (1, 3)}, pairs.tolist()
    return "a dissolved sliver invents no way"


def parted_where_ways_part():
    """a connection that runs on along a road it could take forks from that road where the two part, and the same for a merge"""
    window = (-50.0, 50.0, -50.0, 50.0)
    way = np.concatenate([_line((0, -30), (0, 0), 1.0), np.array([(1, 3), (3, 5.5), (7, 8), (12, 9.4), (20, 10), (30, 10)], float)])
    first, on, to = _line((0, -50), (0, -30), 1.0), _line((0, -30), (0, 20), 1.0), _line((30, 10), (50, 10), 1.0)
    for turn in (False, True):
        flip = (lambda x: x[::-1].copy()) if turn else (lambda x: x.copy())
        key = (lambda a, b: (b, a)) if turn else (lambda a, b: (a, b))
        roads = [flip(first), flip(on), flip(to)]
        conn = {key(0, 1): np.stack([on[0], on[0]])[:: -1 if turn else 1], key(0, 2): flip(way)}
        out, pairs, _ = R._tidy(roads, conn, window)
        got = {key(*k) for k in pairs.tolist()}                              # turned back: as for the fork
        assert len(out) == 4 and got == {(0, 1), (1, 2), (1, 3)}, (turn, pairs.tolist())
        parting = out[1][0] if turn else out[1][-1]
        assert abs(parting[0]) < 0.8 and -1.0 < parting[1] < 5.0, ("where the two are 0.75 m apart", turn, parting)
    return "forks and merges where the ways part"


PINS = {"2": "ebda03ed4a"}


def pinned():
    """the made-up cases give the road level pinned to ROAD_VERSION: other output is another version"""
    h = hashlib.sha1()
    for g in (_street(), _crossing(), _crossing(extra=True), _graph(_slanted()[0], {}), _leaving(), _leg()):
        r = R.build(g)
        for x in r["roads"] + r["curves"]:
            h.update(np.round(np.asarray(x, float) * 10).astype(np.int32).tobytes())
        h.update(r["conn"].tobytes())
    got = h.hexdigest()[:10]
    assert PINS.get(R.ROAD_VERSION) == got, (f"road level r{R.ROAD_VERSION}: the made-up cases give {got}, pinned {PINS.get(R.ROAD_VERSION)}: "
                                             "bump ROAD_VERSION and pin it")
    return f"r{R.ROAD_VERSION} = {got}"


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
        made = R.store_dir(data=root)
        assert sorted(os.listdir(made)) == sorted([t + ".pkl.gz" for t in tokens] + ["index.json"]), "no tmp files left"
        with open(os.path.join(folder, "index.json"), "w") as f:            # a lane store that is still being made
            json.dump(dict(complete=False), f)
        assert not R.generate(data=root, verbose=False)["complete"], "not complete while the lane store is not"
        with open(os.path.join(made, "index.json")) as f:
            index = json.load(f)
        assert index["code"] == R.code_hash() and index["road_version"] == R.ROAD_VERSION and not index["complete"]
        with open(os.path.join(made, "index.json"), "w") as f:               # keyframes of other code
            json.dump(dict(index, code="other"), f)
        for kwargs in (dict(), dict(force=True, tokens=tokens[:1])):
            try:
                R.generate(data=root, verbose=False, **kwargs)
            except ValueError as e:
                assert "other code" in str(e), e
            else:
                raise AssertionError(("other code's keyframes would stay among new ones", kwargs))
        one, done = R._one, []

        def breaks(job):
            if done:
                raise RuntimeError("interrupted")
            done.append(job)
            return one(job)
        R._one = breaks
        try:
            R.generate(data=root, force=True, verbose=False)
        except RuntimeError:
            pass
        finally:
            R._one = one
        try:
            R.generate(data=root, verbose=False)
        except ValueError as e:
            assert "other code" in str(e), e
        else:
            raise AssertionError("an interrupted remake leaves keyframes of the other code: no plain resume")
        assert R.generate(data=root, force=True, verbose=False)["made"] == 2, "all again is fine"
        try:
            R.generate(data=root, tokens=["c" * 32], verbose=False)
        except ValueError as e:
            assert "no stored lane GT" in str(e)
        else:
            raise AssertionError("a keyframe without lane GT")
    return "resumable; made only from stored lane GT, never mixed from two codes"


def toy():
    return "; ".join(f() for f in (street, crossing, two_turns, edge, open_way, one_leg, repeated, shortcuts, dissolved, parted_where_ways_part,
                                   deterministic, pinned, store))


def mini(root):
    """real lane graphs: every lane has a road beside it, the ways hold, no road leads nowhere inside the window"""
    from . import lane_gt
    from .suite import scene_tokens
    tokens = scene_tokens("scene-0061", "v1.0-mini", dataroot=root)[::4]
    maker = lane_gt.LaneGT(root, "v1.0-mini", scenes=["scene-0061"])
    total, bare, frames, moves, lost, doubled = 0, 0, 0, 0, 0, 0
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
        doubled += _doubled(r)
        n, k = _lost_ways(R._lane_points(g), r)
        moves, lost = moves + n, lost + k
    assert total > 1000 and bare / total < 0.01, (bare, total)
    assert moves > 50 and lost <= 0.002 * moves, (lost, moves)
    assert doubled == 0, doubled
    return (f"{frames} keyframes: {100 * (1 - bare / total):.2f} % of the lane points have a road within 8 m the same way, "
            f"{moves - lost} of {moves} ways through crossings are there, no road on a road")


def _lost_ways(lp, r):
    """-> (the lane ways from a road lane through a crossing to a road lane that can be looked up, those without a directed way on the road level)"""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    if lp is None or not r["roads"]:
        return 0, 0
    pts, links, ends, n = [], [], [], 0
    for x in r["roads"]:
        y = R._resample(x.astype(float), max(int(R._length(x) * 2), 1) + 1)
        pts.append(y)
        links += [(n + i, n + i + 1) for i in range(len(y) - 1)]
        ends.append((n, n + len(y) - 1))
        n += len(y)
    for (a, b), c in zip(r["conn"].tolist(), r["curves"]):
        y = R._resample(c.astype(float), max(int(R._length(c) * 2), 2) + 1)[1:-1]
        pts.append(y)
        links += [(ends[a][1], n)] + [(n + i, n + i + 1) for i in range(len(y) - 1)] + [(n + len(y) - 1, ends[b][0])]
        n += len(y)
    X, E = np.concatenate(pts), np.array(links, int)
    H = np.zeros_like(X)
    for u, v in links:
        d = (X[v] - X[u]) / max(np.linalg.norm(X[v] - X[u]), 1e-9)
        H[u] += d
        H[v] += d
    H /= np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-9)
    graph = csr_matrix((np.maximum(np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1), 1e-3), (E[:, 0], E[:, 1])), shape=(len(X), len(X)))
    p, h = lp["p"], lp["h"]

    def beside(i):
        rel = X - p[i]
        return np.nonzero((np.linalg.norm(rel, axis=1) < 8.0) & (H @ h[i] > 0.7) & (np.abs(rel @ h[i]) < 2.0))[0]
    total, lost = 0, 0
    for i, path, k in R._movements(lp):
        before, after = R._along(lp, i, True, 10.0), R._along(lp, k, False, 10.0)
        u, v = before[0] if before else i, after[-1] if after else k
        if max(np.abs(p[u]).max(), np.abs(p[v]).max()) > 48:
            continue
        a, b = beside(u), beside(v)
        if not len(a) or not len(b):
            continue
        length = np.linalg.norm(np.diff(p[[i] + path + [k]], axis=0), axis=1).sum() + 20
        total += 1
        lost += not np.isfinite(dijkstra(graph, directed=True, indices=a, limit=1.6 * length + 25, min_only=True)[b]).any()
    return total, int(lost)
