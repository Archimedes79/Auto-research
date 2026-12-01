"""Self-test of lane_parting.py on a hand-made fork: a lane that splits into a straight lane and a connector turning right (radius 15 m), and its mirror image,
a merge. Pinned: where the point lies (0.5 m apart after 3.9 m), no kink there (every branch leaves it in the common direction), the lines back on their lanes
after the blend and never far from them, the events and their lists, the labels of the common part and the tier lengths, two splits in a row in either order
of the pieces, a branch with too little left and one with a second neighbour left alone, the input unchanged, and the store (made from a stored lane graph,
read back, resumed)."""
import copy
import gzip
import json
import os
import pickle
import tempfile

import numpy as np

R = 15.0                                                    # the radius of the turning connector
S_HAND = R * np.arccos(1.0 - 0.5 / R)                       # its arc length where it lies 0.5 m beside the straight branch: 3.89 m


def _piece(pid, pts, kind="lane", succ=(), pred=()):
    n = len(pts)
    inside = kind == "connector"
    return dict(id=pid, piece=pid, kind=kind, pts=np.asarray(pts, np.float32), start_open=False, end_open=False, length=float(n - 1) * 0.5, succ=list(succ),
                pred=list(pred), segments=[dict(token=pid, kind=kind, i0=0, i1=n - 1, in_intersection=inside)], tier=np.full(n, 3, np.uint8),
                tier_src=np.zeros(n, np.uint8), vis=np.ones(n, bool), occ=np.zeros(n, bool))


def _line(y0, y1):
    y = np.arange(y0, y1 + 1e-9, 0.5)
    return np.stack([np.zeros(len(y)), y], 1)


def _turn(length=20.0):
    t = np.arange(0.0, length + 1e-9, 0.5) / R
    return np.stack([R * (1.0 - np.cos(t)), R * np.sin(t)], 1)


def _event(kind, pos, ins, outs, **kw):
    return dict(type=kind, pos=np.asarray(pos, np.float32), dirs_in=np.zeros((len(ins), 2), np.float32), dirs_out=np.zeros((len(outs), 2), np.float32),
                partial=False, **{"in": list(ins), "out": list(outs)}, **kw)


def _graph(merge=False):
    """a split at (0, 0) of lane A into the straight lane S and the connector C, with an entry at the joint; `merge`: the mirror image"""
    if not merge:
        pieces = [_piece("A", _line(-40.0, 0.0), succ=["S", "C"]), _piece("S", _line(0.0, 40.0), pred=["A"]), _piece("C", _turn(), "connector", pred=["A"])]
        events = [_event("split", (0, 0), ["A"], ["S", "C"]), _event("stop", (0, 0), ["A"], ["S", "C"], on="A", s=40.0, n_succ=2)]
    else:
        flip = lambda p: (p * np.array([1.0, -1.0]))[::-1].copy()   # noqa: E731
        pieces = [_piece("A", flip(_line(-40.0, 0.0)), pred=["S", "C"]), _piece("S", flip(_line(0.0, 40.0)), succ=["A"]),
                  _piece("C", flip(_turn()), "connector", succ=["A"])]
        events = [_event("merge", (0, 0), ["S", "C"], ["A"]), _event("exit", (0, 0), ["S", "C"], ["A"], on="A", s=0.0, n_pred=2)]
    return dict(pieces=pieces, events=events, sample="toy", frame="lane", half=50.0, signature="toy")


def _units(p):
    d = np.diff(np.asarray(p, float), axis=0)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def _same(a, b):
    assert [p["id"] for p in a["pieces"]] == [p["id"] for p in b["pieces"]]
    assert all(np.array_equal(x["pts"], y["pts"]) and x["segments"] == y["segments"] for x, y in zip(a["pieces"], b["pieces"]))
    assert all(np.array_equal(x["pos"], y["pos"]) for x, y in zip(a["events"], b["events"]))


def _chain():
    """A splits into S and C at (0, 0); S splits again at its end (0, 20) into T (straight) and U (turning right)"""
    arc = _turn() + [0.0, 20.0]
    pieces = [_piece("A", _line(-40.0, 0.0), succ=["S", "C"]), _piece("S", _line(0.0, 20.0), succ=["T", "U"], pred=["A"]),
              _piece("C", _turn() * [-1.0, 1.0], "connector", pred=["A"]), _piece("T", _line(20.0, 45.0), pred=["S"]), _piece("U", arc, "connector", pred=["S"])]
    events = [_event("split", (0, 0), ["A"], ["S", "C"]), _event("split", (0, 20), ["S"], ["T", "U"])]
    return dict(pieces=pieces, events=events, sample="toy", frame="lane", half=50.0, signature="toy")


def _order_and_refusals(P):
    g = _chain()
    one, st = P.parted(g)
    assert st["split_moved"] == 2 and st["stub"] == st["shared"] == 0, st
    other = dict(g, pieces=g["pieces"][::-1])
    two, st2 = P.parted(other)
    assert st2 == st, (st, st2)
    by = {p["id"]: p for p in two["pieces"]}
    assert all(np.array_equal(p["pts"], by[p["id"]]["pts"]) for p in one["pieces"]), "the order of the pieces changes the result"
    s = by["S"]["pts"]
    assert abs(s[0][1] - S_HAND) < 0.3 and abs(s[-1][1] - (20.0 + S_HAND)) < 0.3, ("S is cut at its start and carries the next common part", s[0], s[-1])
    # a branch with less than MIN_REST beyond the point: left as it is, and nothing of it moves
    g = _graph()
    g["pieces"][2] = _piece("C", _turn(S_HAND + P.MIN_REST - 0.6), "connector", pred=["A"])
    kept, st = P.parted(g)
    assert st["stub"] == 1 and st["split_moved"] == 0, st
    _same(kept, g)
    # a branch that also continues from another piece: left as it is
    g = _graph()
    g["pieces"].append(_piece("X", _line(-30.0, 0.0) + [0.0, 0.0], succ=["S"]))
    kept, st = P.parted(g)
    assert st["shared"] >= 1 and st["split_moved"] == 0, st
    _same(kept, g)
    # the common part takes the labels of its branches (the lowest tier, seen by any), the moved event and the tier lengths follow
    g = _graph()
    g["pieces"][2]["tier"][:] = 1
    g["pieces"][2]["tier_src"][:] = 1
    g["pieces"][1]["vis"][:] = False
    g["events"][0].update(tier=3, vis=False)
    g["tier_info"] = dict(length_m={1: 0.0, 2: 0.0, 3: 0.0}, visible_m={1: 0.0, 2: 0.0, 3: 0.0}, hiding_boxes=7)
    got, _ = P.parted(g)
    a = got["pieces"][0]
    added = len(a["pts"]) - len(g["pieces"][0]["pts"])
    assert added > 5 and (a["tier"][-added:] == 1).all() and (a["tier_src"][-added:] == 1).all() and a["vis"][-added:].all(), "the labels of the common part"
    split = got["events"][0]
    assert (split["tier"], split["vis"]) == (1, True), ("the moved event's labels", split["tier"], split["vis"])
    total = sum(0.5 * len(p["pts"]) for p in got["pieces"])
    assert abs(sum(got["tier_info"]["length_m"].values()) - total) < 1e-6 and got["tier_info"]["hiding_boxes"] == 7, got["tier_info"]
    # the events' lists and directions after the move
    assert split["dirs_out"].shape == (2, 2) and split["dirs_out"][1, 0] > split["dirs_out"][0, 0] + 0.05, ("the directions at the point", split["dirs_out"])
    stop = got["events"][1]
    assert stop["in"] == ["A"] and stop["out"] == ["A"] and stop["dirs_out"].shape == (1, 2), ("the entry names the pieces that reach it", stop)


def toy():
    from . import lane_gt, lane_parting as P
    seen = []
    for merge in (False, True):
        g = _graph(merge)
        before = copy.deepcopy(g)
        g2, st = P.parted(g)
        _same(g, before)
        kind = "merge" if merge else "split"
        assert st[kind] == 1 and st[kind + "_moved"] == 1, st
        A, S, C = g2["pieces"]
        point = g2["events"][0]["pos"]
        end = (lambda p: p[0]) if merge else (lambda p: p[-1])
        start = (lambda p: p[-1]) if merge else (lambda p: p[0])
        assert np.allclose(end(A["pts"]), point) and np.allclose(start(S["pts"]), point) and np.allclose(start(C["pts"]), point), "the trunk ends at the point"
        assert abs(abs(point[1]) - S_HAND) < 0.3 and abs(point[0] - 0.25) < 0.05, point        # midway between the two lanes, 0.5 m apart
        trunk = _units(A["pts"])[0 if merge else -1]
        for old, new in zip(g["pieces"][1:], g2["pieces"][1:]):
            at_point = _units(new["pts"])[-1 if merge else 0]
            bends = [_angle(a, b) for a, b in zip(_units(new["pts"])[:-1], _units(new["pts"])[1:])]
            assert _angle(at_point, trunk) < 6.0, (kind, new["id"], "the branch leaves the point in another direction than the trunk", _angle(at_point, trunk))
            assert max(bends) < 8.0, (kind, new["id"], "a kink", max(bends))
            q = np.asarray(new["pts"], float)
            far = q[:-14] if merge else q[14:]                  # beyond the blend
            gap = np.linalg.norm(far[:, None] - old["pts"][None], axis=2).min(1)
            near = np.linalg.norm(q[:, None] - np.concatenate([x["pts"] for x in g["pieces"]])[None], axis=2).min(1)
            assert gap.max() < 0.05 and near.max() < 0.45, (kind, new["id"], gap.max(), near.max())
            seen.append((_angle(at_point, trunk), max(bends), near.max()))
        ev = g2["events"][1]
        assert np.allclose(ev["pos"], [0, 0]) and ev["on"] == "A", "the entry / exit keeps its place, now inside the incoming / outgoing piece"
        assert abs(ev["s"] - (S_HAND if merge else 40.0)) < 0.3, ev["s"]
        for p in g2["pieces"]:
            assert all(len(p[k]) == len(p["pts"]) for k in P.PER_POINT) and p["segments"][-1]["i1"] == len(p["pts"]) - 1, p["id"]
    _order_and_refusals(P)
    # the store: from a stored lane graph, read back, resumed
    with tempfile.TemporaryDirectory() as d:
        folder = os.path.join(d, "lane", lane_gt.signature(rig="lane_center"))
        os.makedirs(folder)
        for token in ("a", "b"):
            with gzip.open(os.path.join(folder, token + ".pkl.gz"), "wb") as f:
                pickle.dump(_graph(), f, protocol=4)
        one = P.generate(data=d, tokens=["a"], verbose=False)
        assert one["made"] == 1 and not one["complete"] and one["counts"]["split_moved"] == 1 and P.held(data=d) == {"a"}, one
        both = P.generate(data=d, verbose=False)
        assert both["made"] == 1 and both["complete"] and both["keyframes"] == 2 and both["signature"].endswith(f"-p{P.PART_VERSION}"), both
        got = P.load("a", data=d)
        _same(got, P.parted(_graph())[0])
        assert got["signature"] == both["signature"] and got["lane_signature"] == "toy" and got["parting"]["split_moved"] == 1, got["parting"]
        with open(os.path.join(both["out"], "index.json")) as f:
            assert json.load(f)["part_version"] == P.PART_VERSION
        for bad, why in ((lambda: P.load("c", data=d), "generate-parted"), (lambda: P.generate(data=d, tokens=["c"], verbose=False), "no stored lane GT")):
            try:
                bad()
            except (FileNotFoundError, ValueError) as e:
                assert why in str(e), e
            else:
                raise AssertionError(f"not refused: {why}")
    angle, bend, near = np.max(seen, axis=0)
    return f"at the point at most {angle:.1f} deg off the trunk, largest bend per step {bend:.1f} deg, never more than {near:.2f} m off a lane"
