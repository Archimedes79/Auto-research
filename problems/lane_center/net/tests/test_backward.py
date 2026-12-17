"""The items turned back to front with every lane driven the other way, and by quarter turns (E487, `lane_live_data.backward`, `quartered`; `road_targets.backward_graph`,
`quarter_graph`): the turned targets are the targets of the turned lane graph, turning twice gives the item back, and a share of 0 draws no random number and changes nothing.

    python -P -m lane_center.net.tests.test_backward [number of TRAIN frames, default 12]"""
import json
import os
import sys

import numpy as np
import torch
from scipy.spatial import cKDTree

import GtGenerator
from lane_center.net.prep import lane_gt_data as LD
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import lane_tok_data as LT
from lane_center.net.prep import qraster as QR
from lane_center.net.prep import qtargets as QT
from lane_center.net.prep import road_targets as RT
from lane_center.training import bflc_paths as BP

TURN = np.array([1.0, -1.0])


def turned_graph(g):
    """the lane GT graph turned by hand: y -> -y, every piece driven from its end to its start, every event what it is for that traffic"""
    xy = lambda v: np.asarray(v, float).reshape(-1, 2) * TURN  # noqa: E731
    pieces = []
    for p in g["pieces"]:
        n = len(p["pts"])
        q = dict(p, pts=xy(p["pts"])[::-1], succ=list(p["pred"]), pred=list(p["succ"]), start_open=p["end_open"], end_open=p["start_open"],
                 segments=[dict(s, i0=n - 1 - s["i1"], i1=n - 1 - s["i0"]) for s in p["segments"][::-1]])
        q.update({k: np.asarray(p[k])[::-1] for k in ("tier", "tier_src", "vis", "occ") if k in p})
        pieces.append(q)
    events = []
    for e in g["events"]:
        new = dict(e, pos=xy(e["pos"])[0], **{"in": list(e["out"]), "out": list(e["in"])}, dirs_in=-xy(e["dirs_out"]), dirs_out=-xy(e["dirs_in"]))
        new["type"] = LLD.SWAPPED.get(e["type"], e["type"])
        if "io" in e:
            new["io"] = dict({"in": "out", "out": "in"})[e["io"]]
        if e.get("s") is not None and e.get("on") is not None:
            new["s"] = next(p["length"] for p in g["pieces"] if p["id"] == e["on"]) - e["s"]
        events.append(new)
    lines = {k: [dict(li, pts=xy(li["pts"])) for li in v] for k, v in g["lines"].items()}
    areas = {k: [dict(a, exterior=xy(a["exterior"]), holes=[xy(h) for h in a["holes"]]) for a in v] for k, v in g.get("areas", {}).items()}
    return dict(g, pieces=pieces, events=events, lines=lines, areas=areas)


def quarter_turned(g, k):
    """the lane GT graph turned left by k quarter turns by hand"""
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
    xy = lambda v: np.stack([c * np.asarray(v, float).reshape(-1, 2)[:, 0] - s * np.asarray(v, float).reshape(-1, 2)[:, 1],  # noqa: E731
                             s * np.asarray(v, float).reshape(-1, 2)[:, 0] + c * np.asarray(v, float).reshape(-1, 2)[:, 1]], 1)
    return dict(g, pieces=[dict(p, pts=xy(p["pts"])) for p in g["pieces"]],
                events=[dict(e, pos=xy(e["pos"])[0], dirs_in=xy(e["dirs_in"]), dirs_out=xy(e["dirs_out"])) for e in g["events"]],
                lines={n: [dict(li, pts=xy(li["pts"])) for li in v] for n, v in g["lines"].items()},
                areas={n: [dict(a, exterior=xy(a["exterior"]), holes=[xy(h) for h in a["holes"]]) for a in v] for n, v in g.get("areas", {}).items()})


def table_rows(t):
    """the nodes and the links of a table as two sorted lists that do not depend on an order"""
    key = [tuple(c) for c in np.asarray(t["cell"], int).tolist()]
    nodes = {k: (np.round(t["pos"][i], 3).tolist(), np.round(t["dirv"][i], 2).tolist(), np.asarray(t["flags"][i], bool).tolist(), bool(t["sstart"][i])) for i, k in enumerate(key)}
    links = {(key[a], key[b]): (bool(lg), bool(c), None if np.isnan(s).any() else np.round(s, 3).tolist()) for a, b, lg, c, s in zip(t["src"], t["dst"], t["long"], t["conn"], t["scale"])}
    return nodes, links


def compare(a, b):
    """-> (share of equal nodes, share of equal links) of two dicts of `table_rows`"""
    return tuple(sum(x.get(k) == v for k, v in y.items()) / max(len(x), len(y), 1) for x, y in zip(a, b))


def same_points(p, t, q, u):
    """of the points p with tangents t: the share with a point of q within 2 cm, and the share with one that also has the tangent (within 3 degrees)"""
    if not len(p):
        return 1.0, 1.0
    near = cKDTree(q).query_ball_point(p, 0.02)
    return np.mean([len(j) > 0 for j in near]), np.mean([bool(len(j)) and (u[j] @ t[i]).max() > np.cos(np.radians(3)) for i, j in enumerate(near)])


def small_graph():
    """a lane that splits into two, one branch merges with a lane from the side"""
    line = lambda a, b, n: np.linspace(a, b, n)  # noqa: E731
    P = QT._piece
    pieces = [P("A", line((1, -40.2), (1, -0.4), 81), succ=["B", "C"], start_open=True), P("B", line((1, -0.4), (1, 39.8), 81), pred=["A"], end_open=True),
              P("C", line((1, -0.4), (20.6, 19.4), 57), pred=["A"], succ=["E"]), P("D", line((20.6, -30.2), (20.6, 19.4), 100), succ=["E"], start_open=True),
              P("E", line((20.6, 19.4), (20.6, 44.2), 50), pred=["C", "D"], end_open=True)]
    up, side = [0.0, 1.0], [0.7036, 0.7106]
    ev = lambda kind, pos, i, o, di, do, **k: dict(type=kind, pos=pos, **{"in": i, "out": o}, dirs_in=di, dirs_out=do, partial=False, **k)  # noqa: E731
    events = [ev("window", [1, -40.2], [], ["A"], [], [up], io="in"), ev("split", [1, -0.4], ["A"], ["B", "C"], [up], [up, side]), ev("window", [1, 39.8], ["B"], [], [up], [], io="out"),
              ev("window", [20.6, -30.2], [], ["D"], [], [up], io="in"), ev("merge", [20.6, 19.4], ["C", "D"], ["E"], [side, up], [up]), ev("window", [20.6, 44.2], ["E"], [], [up], [], io="out")]
    return dict(pieces=pieces, events=events, lines=dict(lane_divider=[dict(pts=line((3.1, -40.3), (3.1, 10.2), 9))], road_divider=[], boundary=[]), areas=dict(road=[], intersection=[]))


def check_graph(g, name, strict=True, k=0, back=True):
    """the turned table, pixel targets and centre points of the graph g (k quarter turns, then back to front) against those of the graph turned by hand -> the shares
    of `compare`"""
    h = quarter_turned(g, k)
    h = turned_graph(h) if back else h
    turn = lambda o: LLD.backward(LLD.quartered(o, k)) if back else LLD.quartered(o, k)  # noqa: E731
    a, b = turn(dict(x=torch.zeros(39, 200, 200), table=LT.frame_table(g, 2.0)))["table"], LT.frame_table(h, 2.0)
    share = compare(table_rows(a), table_rows(b))
    assert not strict or share == (1.0, 1.0), (name, share, table_rows(a), table_rows(b))
    ga, ta = QR.centre_points(g, box=50.0)
    item = turn(dict(x=torch.zeros(39, 200, 200), pix=LD.pixel_item(g), g05=ga, t05=ta))
    want, (gb, tb) = LD.pixel_item(h), QR.centre_points(h, box=50.0)
    order = lambda p, t: np.round(np.concatenate([p, t], 1)[np.lexsort((np.round(t[:, 1], 1), np.round(t[:, 0], 1), np.round(p[:, 1], 2), np.round(p[:, 0], 2)))], 2)  # noqa: E731
    assert len(gb) == len(item["g05"]) and (not strict or np.allclose(order(item["g05"], item["t05"]), order(gb, tb), atol=0.02)), name
    for (p, t), (q, u) in (((item["g05"], item["t05"]), (gb, tb)), ((item["pix"]["g05"], item["pix"]["t05"]), (want["g05"], want["t05"]))):
        near, at = same_points(np.asarray(p), np.asarray(t), np.asarray(q), np.asarray(u))
        assert len(p) == len(q) and near > 0.999 and at > 0.995, (name, "centre points and their tangents", len(p), len(q), near, at)
    for k in ("lines_mask", "lines_dist", "events1", "road2"):
        off = float((item["pix"][k].float() - want[k].float()).abs().gt(0.06).float().mean())
        assert off < (1e-6 if strict else 2e-3), (name, k, off)                # (a line exactly on a cell border falls into one cell or the other)
    return share


def check_paths(g):
    """the turned graph of the tracer: the same lines the other way, forks for merges; turned twice it is itself; its paths run along it"""
    graph = RT.road_graph(RT.lane_graph(g))
    turned = RT.backward_graph(*graph)
    by_hand = RT.road_graph(RT.lane_graph(turned_graph(g)))
    assert all(np.allclose(a, b, atol=1e-4) for a, b in zip(turned[0], by_hand[0])) and {a: sorted(v) for a, v in turned[1].items()} == {a: sorted(v) for a, v in by_hand[1].items()}
    assert set(turned[2]) == set(by_hand[2]) and all(np.allclose(turned[2][k], by_hand[2][k], atol=0.31) for k in by_hand[2])
    assert np.allclose(RT.targets(turned[0], turned[2]), RT.targets(by_hand[0], by_hand[2]), atol=0.2), "the pixel maps of the turned graph"
    again = RT.backward_graph(*turned)
    assert all(np.allclose(a, b) for a, b in zip(again[0], graph[0])) and set(again[2]) == set(graph[2]) and {a: sorted(v) for a, v in again[1].items()} == {a: sorted(v) for a, v in graph[1].items()}
    for k in (1, 3):                                                        # both turns, in the order of the item (`LiveData`)
        q, hand = RT.backward_graph(*RT.quarter_graph(*graph, k)), RT.road_graph(RT.lane_graph(turned_graph(quarter_turned(g, k))))
        assert all(np.allclose(a, b, atol=1e-3) for a, b in zip(q[0], hand[0])) and set(q[2]) == set(hand[2])
        assert np.allclose(RT.targets(q[0], q[2]), RT.targets(hand[0], hand[2]), atol=0.2)
    for k in (1, 2, 3):
        q, by_hand = RT.quarter_graph(*graph, k), RT.road_graph(RT.lane_graph(quarter_turned(g, k)))
        assert all(np.allclose(a, b, atol=1e-3) for a, b in zip(q[0], by_hand[0])) and q[1] == by_hand[1] and all(np.allclose(q[2][c], by_hand[2][c], atol=1e-3) for c in q[2])
        one = torch.zeros(1, 200, 200)
        one[0, 130, 17] = 1.0                                               # the cell centre (15.25, -41.25)
        i, j = np.argwhere(LLD.quarter_map(one, k)[0].numpy())[0]
        assert np.allclose((-49.75 + 0.5 * i, -49.75 + 0.5 * j), LLD.quarter(np.array([15.25, -41.25]), k)), "the maps turn as the points do"
    p = RT.sample_paths(*turned, 24, np.random.default_rng(0), ego=0.2)
    assert p["ok"].all() and np.isfinite(p["pts"]).all()


class Frames:
    """two frames in the form of `lane_tok_data.TokData`"""
    rows, tokens = [0, 1], ["a", "b"]

    def __getitem__(self, i):
        x = torch.arange(39 * 200 * 200, dtype=torch.float32).view(39, 200, 200)
        return dict(LT.frame_table(small_graph(), 2.0), x=x, token=self.tokens[i], row=i)


def check_loader():
    """share 0: the item of before, no number drawn; share 1: always turned; twice turned: the item again"""
    def of(back):
        torch.manual_seed(3)
        d = LLD.LiveData("train", td=Frames(), back=back)
        return d[0], torch.rand(1).item()
    (plain, r0), (turned, r1) = of(0.0), of(1.0)
    torch.manual_seed(3)
    assert r0 == torch.rand(1).item() and r0 != r1, "a share of 0 draws no number"
    assert torch.equal(turned["x"], plain["x"].flip(2)) and not torch.equal(turned["x"], plain["x"])
    twice = LLD.backward(turned)
    assert torch.equal(twice["x"], plain["x"]) and compare(table_rows(twice["table"]), table_rows(plain["table"])) == (1.0, 1.0)
    torch.manual_seed(5)
    seen = {LLD.LiveData("train", td=Frames(), quarter=1.0)[0]["x"][0, 0, 0].item() for _ in range(30)}
    corners = {plain["x"][0, i, j].item() for i, j in ((0, 0), (0, 199), (199, 0), (199, 199))}
    assert len(seen) == 3 and seen == corners - {plain["x"][0, 0, 0].item()}, "a share of 1: one, two or three quarter turns, never none"
    some = [LLD.LiveData("train", td=Frames(), back=0.5)[0]["x"][0, 0, 0].item() > 0 for _ in range(60)]
    assert 12 < sum(some) < 48, sum(some)
    # the events swapped by a flip of the traffic: fork and merge, the start and the end of a lane; written out here, not read from the code under test
    names = list(QT.FLAGS)
    flip = dict(split="merge", stop="exit", start="end", win_in="win_out")
    flip.update({b: a for a, b in list(flip.items())})
    for i, n in enumerate(names):
        assert LLD.FLAG_ORDER[i] == names.index(flip[n]), (n, LLD.FLAG_ORDER)
    for k in ("maps", "rcells"):
        try:
            LLD.LiveData("train", td=Frames(), back=0.5, **{k: "train" if k == "maps" else True})
        except AssertionError:
            continue
        raise SystemExit(f"turned items with {k} were not refused")


def main(argv):
    for k, back in ((0, True), (1, False), (2, False), (3, False), (1, True), (3, True)):
        check_graph(small_graph(), f"small graph {k} {back}", k=k, back=back)
    check_paths(small_graph())
    check_loader()
    with open(os.path.join(BP.B123, "feats", "train_tokens.json")) as f:
        tokens = json.load(f)
    n = int(argv[0]) if argv else 12
    have = set(GtGenerator.lane_tokens())
    picked = [t for t in (tokens[i] for i in np.linspace(0, len(tokens) - 1, 3 * n).astype(int)) if t in have][:n]
    shares = []
    for t in picked:
        g = GtGenerator.load_lane(t)
        shares += [check_graph(g, t, strict=False, k=k, back=back) for k, back in ((0, True), (1, False), (2, True), (3, True))]
        check_paths(g)
    nodes, links = np.mean(shares, 0)
    print(f"{len(picked)} TRAIN frames: {nodes:.4f} of the nodes and {links:.4f} of the links of the turned table are those of the turned graph's own table")
    assert nodes > 0.97 and links > 0.97, shares
    print("test_backward ok")


if __name__ == "__main__":
    main(sys.argv[1:])
