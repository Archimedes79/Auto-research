"""E494, "find the lost turns", second part: for every turning movement the delivered graph misses, did the steps walk it? VAL, the network run again.

    python -m research py lane_center experiments/E494_top_down_lines/probe/walked.py --model runs/E492.tok2_s0/model.pt --out <x.json>

Read-outs: `tracer` (LANE_MARKS), `lines` (`line_readout.LINES`), `fwd` (lines without the backward walk). Per turn the first of:
  found       in the delivered graph
  one_walk    not delivered, but one trace with its children holds the whole way: the join lost it
  in_pieces   only when traces that run within GLUE m of each other heading alike are tied: walked in parts, the join did not connect them
  never       not even then: the steps did not walk it (the step, or no seed)
"""
import argparse
import collections
import json

import numpy as np
import torch
from scipy.spatial import cKDTree

from lane_center.evaluation import road_eval as RE
from lane_center.net.model import lane_net as LN
from lane_center.net.model import line_readout as LNR
from lane_center.net.model import road_readout as RR
from lane_center.net.prep import road_targets as RT
from lane_center.training import bflc_paths as BP

SHARED, GLUE = 0.15, 1.5
WHY = ("found", "one_walk", "in_pieces", "never")


def walked_graph(traces, radius):
    """the traces of a frame as a graph without the join: a node every 0.5 m along each trace's spline, a child tied to its parent at the fork, and nodes of two
    traces within `radius` m heading alike tied both ways (radius SHARED: only the control points two traces share)"""
    pts, edges, owner, start, n = [], [], [], {}, 0
    for i, t in enumerate(traces):
        if len(t["pts"]) < 2:
            continue
        x = RT.resample(RR.spline(t["pts"]), RR.NODE)
        start[i] = (n, len(x))
        pts.append(x)
        owner += [i] * len(x)
        edges += [(n + k, n + k + 1) for k in range(len(x) - 1)]
        n += len(x)
    if not pts:
        return dict(pts=np.zeros((0, 2)), edges=np.zeros((0, 2), int))
    P, owner = np.concatenate(pts), np.array(owner)
    for i, t in enumerate(traces):
        if t["parent"] is not None and i in start and t["parent"] in start:
            a, m = start[t["parent"]]
            at = np.asarray(traces[t["parent"]]["pts"][min(t["fork"], len(traces[t["parent"]]["pts"]) - 1)], float)
            edges.append((a + int(np.linalg.norm(P[a : a + m] - at, axis=1).argmin()), start[i][0]))
    H = RR.directions(P, np.array(edges))
    pair = cKDTree(P).query_pairs(radius, output_type="ndarray")
    if len(pair):
        keep = (owner[pair[:, 0]] != owner[pair[:, 1]]) & ((H[pair[:, 0]] * H[pair[:, 1]]).sum(1) > RR.SAME)
        pair = pair[keep]
        edges = np.concatenate([np.array(edges), pair, pair[:, ::-1]])
    return dict(pts=P, edges=np.array(edges, int).reshape(-1, 2))


def has(g, true, dt, u, v, length):
    if len(g["pts"]) < 2:
        return False
    d = RR.directions(g["pts"], g["edges"])
    tree = cKDTree(g["pts"])
    a, b = RE.candidates(g, d, tree, true["pts"][u], dt[u]), RE.candidates(g, d, tree, true["pts"][v], dt[v])
    if not a or not b:
        return False
    return bool(np.isfinite(RE.dijkstra(RE.matrix(g), directed=True, indices=a, limit=1.3 * length + 6.0)[:, b]).any())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=int, default=1)
    a = p.parse_args()
    net = LN.LaneNet.from_checkpoint(BP.resolve(a.model), "cuda")[0]
    data = RT.RoadData("val", truth=False)
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, list(range(0, len(data), a.every))), 8, num_workers=2)
    held, real_join = {}, RR.join

    def spy(traces, *args, **kw):                                   # the tracer's read-out does not give its traces out: keep the list each frame's join is given
        keep = args[-1] if len(args) >= 8 else kw.get("keep")
        if keep is not None and id(keep) not in held:
            held[id(keep)] = traces
        return real_join(traces, *args, **kw)

    names = ("tracer", "lines", "fwd")
    tally = {n: {d: collections.Counter() for d in ("near", "far")} for n in names}
    total = collections.Counter()
    for batch in loader:
        x = batch["x"].float().cuda()
        out = {}
        held.clear()
        RR.join = spy
        try:
            graphs = net.roads(x, RR.LANE_MARKS)
        finally:
            RR.join = real_join
        walks = list(held.values())
        assert len(walks) == len(graphs), "one trace list a frame"
        out["tracer"] = (graphs, walks)
        for n, d in (("lines", LNR.LINES), ("fwd", dict(LNR.LINES, back=False))):
            g, info = LNR.of_net(net, x, d)
            out[n] = (g, [t["traces"] for t in info])
        for f, i in enumerate(batch["i"].tolist()):
            roads, _, curves = RT.truth_graph(data.tokens[i], "lane")
            true = RE.graph_of(roads, curves)
            turns = RE.turn_pairs(true)
            if not turns:
                continue
            dt = RR.directions(true["pts"], true["edges"])
            far = [np.linalg.norm(true["pts"][u]) > 20.0 for u, _, _ in turns]
            for k in far:
                total["far" if k else "near"] += 1
            for n in names:
                got, traces = out[n][0][f], out[n][1][f]
                family = glued = None
                for (u, v, length), is_far in zip(turns, far):
                    if has(got, true, dt, u, v, length):
                        w = "found"
                    else:
                        family = family if family is not None else walked_graph(traces, SHARED)
                        if has(family, true, dt, u, v, length):
                            w = "one_walk"
                        else:
                            glued = glued if glued is not None else walked_graph(traces, GLUE)
                            w = "in_pieces" if has(glued, true, dt, u, v, length) else "never"
                    tally[n]["far" if is_far else "near"][w] += 1
    print(f"turns: near {total['near']}, far {total['far']}")
    print(f"{'read-out':10s} {'':5s} " + " ".join(f"{w:>10s}" for w in WHY))
    for n in names:
        for d in ("near", "far"):
            print(f"{n:10s} {d:5s} " + " ".join(f"{tally[n][d][w] / max(total[d], 1):10.3f}" for w in WHY))
    json.dump(dict(model=a.model, every=a.every, turns=dict(total), tally={n: {d: dict(tally[n][d]) for d in tally[n]} for n in names}), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
