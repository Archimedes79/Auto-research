"""E494: settings of the line read-out compared on TRAIN (a threshold or a choice is made there, VAL is read once per chosen one), beside the tracer's graph.
Per read-out: the turns found near and far from the car (`road_eval.turn_pairs`) and the road measures (`road_eval.Measures`). The problem's graph scorer
(`road_score`) reads VAL only, so it is not part of this. The network of a run has trained on these TRAIN frames: the read-outs are compared with each other, not
with a number of VAL.

    python -m research py lane_center experiments/E494_top_down_lines/probe/choose.py --model runs/E492.tok2_s0/model.pt --every 20 \
        --sets '{"base": {}, "rewalk": {"rewalk": true}}' --out <x.json>
"""
import argparse
import collections
import json

import numpy as np
import torch
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from lane_center.evaluation import road_eval as RE
from lane_center.evaluation import road_score as RS
from lane_center.evaluation.sparse_lanes import topo_metrics as TM
from lane_center.net.model import lane_net as LN
from lane_center.net.model import line_readout as LNR
from lane_center.net.model import road_readout as RR
from lane_center.net.prep import road_targets as RT
from lane_center.training import bflc_paths as BP


def found(pred, true, dt, turns):
    if len(pred["pts"]) < 2:
        return [False] * len(turns)
    dp, tree, M = RR.directions(pred["pts"], pred["edges"]), cKDTree(pred["pts"]), RE.matrix(pred)
    out = []
    for u, v, length in turns:
        a, b = RE.candidates(pred, dp, tree, true["pts"][u], dt[u]), RE.candidates(pred, dp, tree, true["pts"][v], dt[v])
        out.append(bool(a and b and np.isfinite(dijkstra(M, directed=True, indices=a, limit=1.3 * length + 6.0)[:, b]).any()))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--split", default="train", choices=("train", "val"))
    p.add_argument("--every", type=int, default=20)
    p.add_argument("--sets", required=True, help="JSON: name -> settings over line_readout.LINES")
    p.add_argument("--out", required=True)
    p.add_argument("--keep", default=None, help="a folder for the graphs of every read-out (one pickle each)")
    p.add_argument("--workers", type=int, default=0)
    a = p.parse_args()
    sets = {n: dict(LNR.LINES, **d) for n, d in json.loads(a.sets).items()}
    path = BP.resolve(a.model)
    net = LN.LaneNet.from_checkpoint(path, "cuda")[0]
    data = RT.RoadData(a.split, truth=False)
    pick = list(range(0, len(data), a.every))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, pick), 8, num_workers=a.workers)
    names = ["tracer"] + list(sets)
    graphs = {n: {} for n in names}
    measures = {n: RE.Measures() for n in names}
    dup = {n: np.zeros(2) for n in names}                                  # the scorer's dup_frac (`topo_metrics.dup_counts`): duplicate points, points
    turns_of = {n: collections.Counter() for n in names}
    total = collections.Counter()
    for batch in loader:
        x = batch["x"].float().cuda()
        out = {"tracer": net.roads(x, RR.LANE_MARKS)}
        for n, d in sets.items():
            out[n] = LNR.of_net(net, x, d)[0]
        for f, i in enumerate(batch["i"].tolist()):
            token = data.tokens[i]
            roads, _, curves = RT.truth_graph(token, "lane")
            true = RE.graph_of(roads, curves)
            turns = RE.turn_pairs(true)
            dt = RR.directions(true["pts"], true["edges"]) if turns else None
            far = ["far" if np.linalg.norm(true["pts"][u]) > 20.0 else "near" for u, _, _ in turns]
            total.update(far)
            for n in names:
                g = out[n][f]
                graphs[n][token] = g
                measures[n].add(g, true)
                dup[n] += TM.dup_counts(RS.chains(g))
                if turns:
                    turns_of[n].update(k for k, ok in zip(far, found(g, true, dt, turns)) if ok)
    result = dict(model=a.model, split=a.split, every=a.every, frames=len(pick), turns=dict(total), sets={})
    for n in names:                                  # the problem's graph scorer (road_score) reads VAL only (its parted score GT): here the road measures
        m = measures[n].result()
        result["sets"][n] = dict(settings=sets.get(n), near=turns_of[n]["near"] / max(total["near"], 1), far=turns_of[n]["far"] / max(total["far"], 1),
                                 points_right=m["points_right"], points_covered=m["points_covered"], f1=m["f1"], path_f=m["path_f"], turns_found=m["turns_found"],
                                 dup_frac=float(dup[n][0] / max(dup[n][1], 1)))
    keys = ("near", "far", "points_right", "points_covered", "f1", "path_f", "turns_found", "dup_frac")
    print(f"{a.split} every {a.every}: {len(pick)} frames, turns near {total['near']} far {total['far']}")
    print(f"{'read-out':14s} " + " ".join(f"{k:>11s}" for k in keys))
    for n, r in result["sets"].items():
        print(f"{n:14s} " + " ".join(f"{r[k]:11.4f}" for k in keys))
    json.dump(result, open(a.out, "w"), indent=1, default=float)
    if a.keep:
        import os
        import pickle

        os.makedirs(a.keep, exist_ok=True)
        for n in names:
            pickle.dump(graphs[n], open(os.path.join(a.keep, f"{n}.pkl"), "wb"))


if __name__ == "__main__":
    main()
