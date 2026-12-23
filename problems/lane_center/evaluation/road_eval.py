"""The measures of the road-level output (D199) against the GT tool's road level, VAL by default. Diagnostics beside the lane evaluation: nothing here is on
the scored path of the lanes (`adapter.EVALUATOR_FILES`), and the lanes are not touched. A head trained on the lane graph (`road_train --graph lane`, the lane
tracer) is measured the same way against the lane pieces; these measures are not the problem's score.

    python -P -m lane_center.evaluation.road_eval --model <model.pt with a road head> [--split val] [--every 1] [--out <folder>] [--decode marks]
    -> <out>/road_<split>.json (measures, car, time), road_<split>.pkl (the delivered road graphs by token)

CAR: the recall side alone (points_covered, path_found, turns_found, turns) on the part of the true graph the car can drive from where it is (`car_part`).
MEASURES (a graph: a node every 0.5 m, directed edges):
  points_right / points_covered / f1   nodes within 2 m of the other graph's, driving within 30 deg
  wrong_way                            of the predicted nodes near a true one, the share whose near true nodes all drive against them
  lateral_median_m                     distance across the true line of the matched nodes
  path_right / path_found / path_f     every pair of places 15 - 60 m apart along a graph, looked up in the other: 1 - |relative length error| (0 if no way)
  turns_found                          true turning movements (60 deg or more, 20 - 45 m, through a fork or a merge) with a directed way in the prediction
  kinks_above_8deg                     share of 3 m steps whose change of heading change is above 8 deg (the predicted traces' control points)
Self-test: python -P -m lane_center.net.tests.test_road
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from lane_center.net.model import lane_net as LN
from lane_center.net.model import lane_replay as LRP
from lane_center.net.model import road_readout as RR
from lane_center.net.prep import road_targets as RT
from lane_center.training import bflc_paths as BP

C30, C40 = np.cos(np.radians(30)), np.cos(np.radians(40))
TIMED = 100                                                    # frames timed one by one


def graph_of(roads, curves):
    """the true road graph of a frame -> dict(pts, edges): nodes every 0.5 m, a connection from the end of its first road to the start of its second"""
    pts, edges, ends, n = [], [], [], 0
    for r in roads:
        x = RT.resample(np.asarray(r, float), RR.NODE)
        pts.append(x)
        edges += [(n + k, n + k + 1) for k in range(len(x) - 1)]
        ends.append((n, n + len(x) - 1))
        n += len(x)
    for (a, b), c in curves.items():
        y = RT.resample(np.asarray(c, float), RR.NODE)[1:-1] if len(c) > 2 else np.zeros((0, 2))
        if len(y):
            pts.append(y)
            edges += [(ends[a][1], n)] + [(n + k, n + k + 1) for k in range(len(y) - 1)] + [(n + len(y) - 1, ends[b][0])]
            n += len(y)
        else:
            edges.append((ends[a][1], ends[b][0]))
    return dict(pts=np.concatenate(pts) if pts else np.zeros((0, 2)), edges=np.array(edges, int).reshape(-1, 2))


def matrix(g):
    n = len(g["pts"])
    if not len(g["edges"]):
        return csr_matrix((n, n))
    e = np.unique(g["edges"], axis=0)
    e = e[e[:, 0] != e[:, 1]]
    w = np.maximum(np.linalg.norm(g["pts"][e[:, 0]] - g["pts"][e[:, 1]], axis=1), 1e-3)
    return csr_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n))


def car_part(g, near=2.0):
    """the part of a true graph the car can drive from where it is: the nodes with a directed way from a node within `near` m of the car that drives within 45 deg
    of forward (those included), and the edges between them -> dict(pts, edges)"""
    n = len(g["pts"])
    empty = dict(pts=np.zeros((0, 2)), edges=np.zeros((0, 2), int))
    if n < 2 or not len(g["edges"]):
        return empty
    ahead = RR.directions(g["pts"], g["edges"])[:, 1] > np.cos(np.radians(45))
    start = np.nonzero((np.linalg.norm(g["pts"], axis=1) < near) & ahead)[0]
    if not len(start):
        return empty
    keep = np.isfinite(dijkstra(matrix(g), directed=True, indices=start)).any(0)
    new = np.cumsum(keep) - 1
    e = g["edges"][keep[g["edges"][:, 0]] & keep[g["edges"][:, 1]]]
    return dict(pts=g["pts"][keep], edges=new[e])


def turn_pairs(g, angle=60.0):
    """the turning movements of a true graph: places 20 - 45 m apart along it whose headings differ by `angle` or more, with a fork or a merge between
    them; one per (first such node, last such node, direction of arrival) -> [(node, node, length)]"""
    n = len(g["pts"])
    if n < 2 or not len(g["edges"]):
        return []
    d, e = RR.directions(g["pts"], g["edges"]), g["edges"]
    special = (np.bincount(e[:, 0], minlength=n) >= 2) | (np.bincount(e[:, 1], minlength=n) >= 2)
    control = np.arange(0, n, 8)                                            # nodes every 0.5 m: about every 4 m
    A, before = dijkstra(matrix(g), directed=True, indices=control, limit=45.0, return_predecessors=True)
    seen, out = set(), []
    for a, i in enumerate(control):
        along = A[a, control]                                              # inf where there is no way: such a pair is no turning movement
        ok = control[np.isfinite(along) & (along >= 20.0) & (d[control] @ d[i] < np.cos(np.radians(angle)))]
        for j in ok[np.argsort(A[a, ok])]:
            k, on = j, []
            while k >= 0 and k != i:
                if special[k]:
                    on.append(int(k))
                k = before[a, k]
            if not on:
                continue
            key = (on[-1], on[0], int(np.round(np.arctan2(d[j, 1], d[j, 0]) / (np.pi / 4))) % 8)
            if key not in seen:
                seen.add(key)
                out.append((int(i), int(j), float(A[a, j])))
    return out


def candidates(g, d, tree, p, h, k=4):
    """the nearest nodes of g within 3 m that drive like h, at most k"""
    j = [q for q in tree.query_ball_point(p, 3.0) if d[q] @ h > C40]
    return sorted(j, key=lambda q: np.linalg.norm(g["pts"][q] - p))[:k]


def path_score(a, b):
    """-> (sum, pairs): every pair of places of graph a joined by 15 - 60 m of directed way, looked up in graph b"""
    if len(a["pts"]) < 2:
        return 0.0, 0
    da, db = RR.directions(a["pts"], a["edges"]), RR.directions(b["pts"], b["edges"])
    control, taken, ta = [], np.zeros(len(a["pts"]), bool), cKDTree(a["pts"])
    for i in range(len(a["pts"])):
        if not taken[i]:
            control.append(i)
            for q in ta.query_ball_point(a["pts"][i], 8.0):
                if da[q] @ da[i] > C40:
                    taken[q] = True
    control = np.array(control)
    A = dijkstra(matrix(a), directed=True, indices=control, limit=60.0)[:, control]
    ii, jj = np.nonzero((A >= 15.0) & (A <= 60.0))
    if not len(ii) or len(b["pts"]) < 2:
        return 0.0, len(ii)
    tb = cKDTree(b["pts"])
    near = [candidates(b, db, tb, a["pts"][c], da[c]) for c in control]
    starts = sorted({q for i in set(ii.tolist()) for q in near[i]})
    if not starts:
        return 0.0, len(ii)
    B = dijkstra(matrix(b), directed=True, indices=starts, limit=110.0)
    row = {q: k for k, q in enumerate(starts)}
    total = 0.0
    for i, j in zip(ii, jj):
        if near[i] and near[j]:
            got = B[np.ix_([row[q] for q in near[i]], near[j])]
            total += max(0.0, 1.0 - float((np.abs(got - A[i, j]) / A[i, j]).min()))
    return total, len(ii)


def turn_changes(lines):
    """the change of the heading change between neighbouring 3 m steps of each line of at least 12 m, degrees (0 on straights and circles)"""
    out = []
    for x in lines:
        if len(x) >= 3 and RT.arclength(x)[-1] >= 12:
            h = np.diff(RT.resample(np.asarray(x, float), 3.0), axis=0)
            d = np.angle(np.exp(1j * np.diff(np.arctan2(h[:, 1], h[:, 0]))))
            out.append(np.degrees(np.abs(np.diff(d))))
    return np.concatenate(out) if out else np.zeros(0)


class Measures:
    def __init__(self):
        self.c = dict(p_ok=0, p=0, r_ok=0, r=0, wrong=0, near=0, ps=0.0, pn=0, rs=0.0, rn=0, turn_ok=0, turns=0)
        self.lat, self.kinks = [], []

    def add(self, pred, true, recall_only=False):
        """one frame; recall_only: what of `true` the prediction holds, nothing about what of the prediction is right (for a part of the truth, `car_part`)"""
        c = self.c
        self.kinks.append(turn_changes(pred.get("lines", [])))
        dp, dt = RR.directions(pred["pts"], pred["edges"]), RR.directions(true["pts"], true["edges"])
        sides = ((pred, dp, true, dt, "p_ok", "p"), (true, dt, pred, dp, "r_ok", "r"))
        for x, dx, y, dy, ok, n in sides[1:] if recall_only else sides:
            c[n] += len(x["pts"])
            if not len(x["pts"]) or not len(y["pts"]):
                continue
            tree = cKDTree(y["pts"])
            for i, js in enumerate(tree.query_ball_point(x["pts"], 2.0)):
                if not js:
                    continue
                cos = dy[js] @ dx[i]
                good = cos > C30
                c[ok] += bool(good.any())
                if n == "p":
                    c["near"] += 1
                    c["wrong"] += bool(cos.max() < -0.5)
                    if good.any():
                        js = np.asarray(js)[good]
                        q = js[np.linalg.norm(y["pts"][js] - x["pts"][i], axis=1).argmin()]
                        v = x["pts"][i] - y["pts"][q]
                        self.lat.append(float(abs(dy[q, 0] * v[1] - dy[q, 1] * v[0])))
        s, n = path_score(true, pred)
        c["rs"] += s
        c["rn"] += n
        if not recall_only:
            s, n = path_score(pred, true)
            c["ps"] += s
            c["pn"] += n
        turns = turn_pairs(true)
        c["turns"] += len(turns)
        if turns and len(pred["pts"]) > 1:
            tree, M = cKDTree(pred["pts"]), matrix(pred)
            for u, v, length in turns:
                a = candidates(pred, dp, tree, true["pts"][u], dt[u])
                b = candidates(pred, dp, tree, true["pts"][v], dt[v])
                if a and b:
                    c["turn_ok"] += bool(np.isfinite(dijkstra(M, directed=True, indices=a, limit=1.3 * length + 6.0)[:, b]).any())

    def result(self):
        c = self.c
        r = lambda a, b: a / max(b, 1)  # noqa: E731
        p, q = r(c["p_ok"], c["p"]), r(c["r_ok"], c["r"])
        ps, rs = r(c["ps"], c["pn"]), r(c["rs"], c["rn"])
        kinks = np.concatenate(self.kinks) if self.kinks else np.zeros(0)
        return dict(points_right=p, points_covered=q, f1=r(2 * p * q, p + q), wrong_way=r(c["wrong"], c["near"]),
                    lateral_median_m=float(np.median(self.lat)) if self.lat else None, path_right=ps, path_found=rs, path_f=r(2 * ps * rs, ps + rs),
                    turns_found=r(c["turn_ok"], c["turns"]), turns=c["turns"],
                    kinks_above_8deg=float((kinks > 8).mean()) if len(kinks) else None)


def evaluate(net, split="val", every=1, bs=8, workers=4, decode=None, graph="road", replay=False):
    """-> (the result dict, {token: delivered graph}) of every `every`-th frame of the split, against the truth `graph` (`road_targets.truth_graph`); decode:
    None the graph's own (`road_readout.DECODE` / `LANE_DECODE`); replay: the graphs come from `lane_replay.Roads` (the network part as a CUDA graph)"""
    decode = decode or (RR.DECODE if graph == "road" else RR.LANE_DECODE)
    dev = next(net.parameters()).device
    data = RT.RoadData(split, truth=False, carried=getattr(getattr(net, "b", None), "carried", False))      # E499: the state this network reads
    pick = list(range(0, len(data), every))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, pick), bs, num_workers=workers)
    measures, car, graphs, fast = Measures(), Measures(), {}, {}
    for batch in loader:
        with torch.no_grad():
            x = batch["x"].float()
            if replay:
                if tuple(x.shape) not in fast:                                  # one captured graph per batch shape (the last batch is smaller)
                    fast[tuple(x.shape)] = LRP.Roads(net, x.shape, decode["seed"])
                    off = LRP.roads_check(net, fast[tuple(x.shape)], x.to(dev), decode)     # its first batch against the eager path, before anything is kept
                    assert not off, f"the replayed read-out differs from the eager one in the frames {off} of the first batch of shape {tuple(x.shape)}"
                out = fast[tuple(x.shape)](x.to(dev), decode)
            else:
                out = net.roads(x, decode)
        for i, g in zip(batch["i"].tolist(), out):
            token = data.tokens[i]
            graphs[token] = g
            roads, _, curves = RT.truth_graph(token, graph)
            true = graph_of(roads, curves)
            measures.add(g, true)
            car.add(g, car_part(true), recall_only=True)
    c = car.result()
    result = dict(split=split, graph=graph, frames=len(pick), measures=measures.result(),
                  car={k: c[k] for k in ("points_covered", "path_found", "turns_found", "turns")},
                  road_signature=RT.signature(graph), decode=decode, road=net.road.args, params_road_M=sum(p.numel() for p in net.road.parameters()) / 1e6)
    if dev.type == "cuda":
        result["time"] = timing(net, data, pick[:TIMED], decode)
    return result, graphs


def timing(net, data, idx, decode):
    """one frame per forward, the features on the GPU before the clock: ms of the lanes alone (`LaneNet.graph`) and of both outputs (`LaneNet.outputs`); not
    the quiet protocol of the record (`lane_predict.measure_cost`): a look at what the second output costs. roads: the tracer's graph alone (no token head),
    roads_replay: the same graphs with the network part replayed (`lane_replay.Roads`). The frames are the first `TIMED` of the split; with a decode that
    has marks, `both` runs the node stage twice (once for the lanes, once for the marks)"""
    xs = [data[i]["x"][None].float().cuda() for i in idx]
    out = {}
    calls = [("lanes_ms_median", net.graph), ("both_ms_median", lambda x: net.outputs(x, road_decode=decode)), ("roads_ms_median", lambda x: net.roads(x, decode))]
    try:                                                                 # a capture that fails must not cost the finished evaluation: its error is written instead
        fast = LRP.Roads(net, xs[0].shape, decode["seed"])
        calls.append(("roads_replay_ms_median", lambda x: fast(x, decode)))
    except RuntimeError as e:
        out["roads_replay_error"] = repr(e)[:300]
    for name, call in calls:
        for x in xs[:5]:
            call(x)
        ms = []
        for x in xs:
            torch.cuda.synchronize()
            t = time.perf_counter()
            call(x)
            torch.cuda.synchronize()
            ms.append(1e3 * (time.perf_counter() - t))
        out[name] = float(np.median(ms))
    return out


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--split", default="val", choices=("train", "val"))
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--out", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--decode", default=None, choices=("marks", "own"), help="marks: `road_readout.LANE_MARKS` (a lane tracer's forks and merges on the lane head's split and merge nodes); "
                   "own: `LANE_OWN` (on the points the tracer itself reports: a head that reads the tokens)")
    p.add_argument("--replay", action="store_true", help="the graphs from `lane_replay.Roads` (the network part replayed as a CUDA graph; the same graphs)")
    p.add_argument("--bs", type=int, default=8)
    a = p.parse_args(argv)
    path = BP.resolve(a.model)
    net = LN.LaneNet.from_checkpoint(path, "cuda" if torch.cuda.is_available() else "cpu")[0]
    assert net.road is not None, f"{path} holds no road head"
    graph = (LN.load_checkpoint(path).get("road_train") or {}).get("graph") or "road"       # what its head was trained on
    assert a.decode is None or graph == "lane", "--decode marks is the read-out of a lane tracer"
    result, graphs = evaluate(net, a.split, a.every, bs=a.bs, workers=a.workers, graph=graph, decode=dict(marks=RR.LANE_MARKS, own=RR.LANE_OWN).get(a.decode), replay=a.replay)
    result["replay"], result["bs"] = bool(a.replay), a.bs
    result["model"] = dict(path=a.model, sha256=BP.file_sha256(path))
    out = BP.resolve(a.out) if a.out else os.path.dirname(path)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"road_{a.split}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(out, f"road_{a.split}.pkl"), "wb") as f:
        pickle.dump(graphs, f)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
