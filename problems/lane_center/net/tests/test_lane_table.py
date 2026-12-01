"""Spec test of `net/prep/lane_table.py` (D195, the refined table of the parted GT) on hand-made lane graphs. Run: python -P -m lane_center.net.tests.test_lane_table"""
import copy

import numpy as np

from lane_center.net.prep import lane_table as LT
from lane_center.net.prep import qtargets as QT


def _line(a, b, step=0.5):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = int(round(np.linalg.norm(b - a) / step))
    return a + (b - a) * np.linspace(0.0, 1.0, n + 1)[:, None]


def _graph(pieces, events):
    return dict(pieces=pieces, events=events, lines=dict(lane_divider=[], road_divider=[], boundary=[]))


def _ev(kind, pos, ins=(), outs=(), **kw):
    return dict(type=kind, pos=np.asarray(pos, float), dirs_in=np.zeros((len(ins), 2)), dirs_out=np.zeros((len(outs), 2)), partial=False,
                **{"in": list(ins), "out": list(outs)}, **kw)


def two_lanes(x2=1.2, x1=0.4):
    """two lanes side by side (x = x1 and x = x2) that both run from y = -20.5 to y = 20.5: their window events share a cell when both lie in [0, 2)"""
    pieces = [QT._piece("A", _line((x1, -20.5), (x1, 20.5)), start_open=True, end_open=True), QT._piece("B", _line((x2, -20.5), (x2, 20.5)), start_open=True, end_open=True)]
    events = [_ev("window", p["pts"][-1], ins=[p["id"]], io="out") for p in pieces] + [_ev("window", p["pts"][0], outs=[p["id"]], io="in") for p in pieces]
    return _graph(pieces, events)


def _lanes_linked(nt):
    """the pieces that a link of the table runs over from their first to their last node"""
    return {int(nt["pid"][p[0]]) for p in nt["path"] if nt["pid"][p[0]] == nt["pid"][p[-1]]}


def _ends(nt, flag):
    return nt["pos"][nt["flags"][:, QT.FI[flag]]]


def test_two_lanes_keep_their_nodes():
    g = two_lanes()
    before = copy.deepcopy(g)
    old = QT.node_table(g)
    assert len(_ends(old, "win_out")) == 1 and len(_ends(old, "win_in")) == 1, "today: one node for the two lanes' window events"
    g2, info = LT.events_apart(g, 2.0)
    assert all(np.array_equal(a["pos"], b["pos"]) for a, b in zip(before["events"], g["events"])), "the input is changed"
    assert len(info["moved"]) == 2 and info["left"] == 0 and max(info["moved"]) <= LT.MOVE_MAX < LT.WINDOW_MAX, info
    nt = QT.node_table(g2)
    assert len(_ends(nt, "win_out")) == 2 and len(_ends(nt, "win_in")) == 2, nt["pos"]
    cells = {tuple(c) for c in nt["cell"]}
    assert len(cells) == len(nt["cell"]), "one node per cell"
    assert _lanes_linked(nt) == {0, 1}, "both lanes have their links"
    ins = _ends(nt, "win_in")
    assert np.allclose(sorted(ins[:, 1])[0], -20.5) and -20.5 < sorted(ins[:, 1])[1] <= -17.5, ("one stays, the other moved forward along its lane", ins)
    outs = _ends(nt, "win_out")
    assert np.allclose(sorted(outs[:, 1])[1], 20.5) and 17.5 <= sorted(outs[:, 1])[0] < 20.5, ("an end event moves back", outs)


def test_apart_cells_and_one_lane_are_left_alone():
    far, info = LT.events_apart(two_lanes(x2=3.0), 2.0)
    assert not info["moved"] and info["left"] == 0, info
    one = two_lanes()
    one["pieces"] = one["pieces"][:1]
    one["events"] = [e for e in one["events"] if "A" in e["in"] + e["out"]] + [_ev("stop", (0.4, 20.5), ins=["A"], on="A", s=41.0, n_succ=0)]
    g2, info = LT.events_apart(one, 2.0)
    assert not info["moved"] and info["left"] == 0, ("two events of one lane at one place stay one node", info)
    nt = QT.node_table(g2)
    j = int(np.argmax(nt["pos"][:, 1]))
    assert nt["flags"][j, QT.FI["stop"]] and nt["flags"][j, QT.FI["win_out"]], nt["flags"][j]


def test_close_events_in_two_cells_are_parted_too():
    g = two_lanes(x1=1.9, x2=2.1)                                  # 0.2 m apart on the two sides of a cell border: `_groups` would join them
    assert len(_ends(QT.node_table(g), "win_out")) == 1
    g2, info = LT.events_apart(g, 2.0)
    assert len(info["moved"]) == 2 and len(_ends(QT.node_table(g2), "win_out")) == 2, info


def test_one_lanes_events_may_share_a_cell_and_a_merge_without_a_piece_stays():
    g = two_lanes(x2=5.0)
    g["events"] += [_ev("stop", (0.4, 18.5), ins=["A"], on="A", s=39.0, n_succ=0), _ev("end", (0.4, 19.5), ins=["A"])]
    _, info = LT.events_apart(g, 2.0)
    assert not info["moved"] and info["left"] == 0, ("two places of one lane in one cell: one node, as before", info)
    g = two_lanes(x2=5.0)
    g["events"] += [_ev("merge", (0.4, 10.5), ins=["A"]), _ev("stop", (0.4, 10.5), ins=[], on="B", s=31.0, n_succ=0)]      # as at a window border
    g2, info = LT.events_apart(g, 2.0)
    assert not info["moved"], ("a merge that names no piece to carry a node keeps the other event", info)
    assert QT.node_table(g2)["flags"][:, QT.FI["merge"]].sum() == 1, "its node stays"


def test_splits_keep_their_place_and_no_room_is_counted():
    g = two_lanes()
    g["events"].append(_ev("split", (1.2, 20.5), ins=["B"], outs=[]))                # a split at B's end: it keeps its place, A's event moves
    g2, info = LT.events_apart(g, 2.0)
    split = [e for e in g2["events"] if e["type"] == "split"][0]
    assert np.allclose(split["pos"], [1.2, 20.5]) and g2["events"][0] is not None and g2["events"][0]["type"] == "split", ("splits first", g2["events"][0])
    ends = [e for e in g2["events"] if e["type"] == "window" and e["io"] == "out"]
    a = [e for e in ends if e["in"] == ["A"]][0]
    assert a["pos"][1] < 20.4, ("A's end moved", a["pos"])
    short = two_lanes()
    for p, x in zip(short["pieces"], (0.4, 1.2)):                                   # two lanes of 1 m inside one cell: no free place within reach
        p.update(QT._piece(p["id"], _line((x, 0.2), (x, 1.2))))
    short["events"] = [_ev("end", p["pts"][-1], ins=[p["id"]]) for p in short["pieces"]]
    _, info = LT.events_apart(short, 2.0)
    assert info["left"] == 1 and not info["moved"], info


def test_fit_scales_as_the_reference():
    t = np.linspace(0, np.pi / 2, 40)
    arc = np.stack([14 * np.cos(t), 14 * np.sin(t)], 1)
    bend = np.stack([np.linspace(0, 20, 50), 3 * np.sin(np.linspace(0, np.pi, 50))], 1)
    pts = np.concatenate([arc, bend])
    unit = lambda v: v / np.linalg.norm(v)                                           # noqa: E731
    nt = dict(pts=pts, pos=np.array([arc[0], arc[-1], bend[0], bend[-1]]),
              dirv=np.array([unit(arc[1] - arc[0]), unit(arc[-1] - arc[-2]), unit(bend[1] - bend[0]), unit(bend[-1] - bend[-2])]),
              src=np.array([0, 2, 0]), dst=np.array([1, 3, 1]), long=np.array([True, True, False]),
              path=[np.arange(40), np.arange(40, 90), np.arange(40)])
    grid = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)
    want, got = QT.fit_long_scales(nt, grid), LT.fit_scales(nt, grid)
    assert np.array_equal(want, got, equal_nan=True) and np.isnan(got[2]).all(), (want, got)
    rng = np.random.default_rng(0)                                            # rough paths: the two parts of the measure pick different pairs
    rough = np.concatenate([bend + rng.normal(0.0, 0.8, bend.shape) for _ in range(8)])
    many = dict(pts=rough, pos=nt["pos"], dirv=nt["dirv"], src=np.full(8, 2), dst=np.full(8, 3), long=np.ones(8, bool), path=[np.arange(50 * k, 50 * k + 50) for k in range(8)])
    assert np.array_equal(QT.fit_long_scales(many, grid), LT.fit_scales(many, grid)), "the same measure on rough paths"
    fine = LT.fit_scales(nt)
    assert len(LT.FINE) == 13 and np.allclose([LT.FINE[0], LT.FINE[-1]], [0.05, 1.25]) and all(v in LT.FINE for v in fine[:2].ravel()), fine
    curve = QT.hermite(nt["pos"][0], nt["dirv"][0], nt["pos"][1], nt["dirv"][1], *fine[0])
    assert np.abs(np.linalg.norm(curve, axis=1) - 14).max() < 0.35, ("the quarter circle is drawn", fine[0])


def main():
    for f in (test_two_lanes_keep_their_nodes, test_apart_cells_and_one_lane_are_left_alone, test_close_events_in_two_cells_are_parted_too,
              test_one_lanes_events_may_share_a_cell_and_a_merge_without_a_piece_stays, test_splits_keep_their_place_and_no_room_is_counted, test_fit_scales_as_the_reference):
        f()
    print("test_lane_table ok")


if __name__ == "__main__":
    main()
