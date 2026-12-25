"""E494, "fix the duplicates", part 2: which traces make the duplicate points. The line read-out is run again (CPU) on the VAL frames with the most duplicate
points in a stored graph pickle (`--from`), every trace is tagged by where it came from, and each duplicate point of the delivered graph (`dups.frame`'s rule)
and its partner are given the trace whose spline they lie on (within 0.15 m; `none` if no trace does: a point a join moved):

  seed       the seed's own line (backward half reversed + forward half)     child    a fork's or merge's child of a seed line
  rewalk     a walk forward again from where a backward walk ended (and its children)     second    the tracer's second pass

    python -m research py lane_center experiments/E494_top_down_lines/probe/dups_kind.py --model runs/E492.tok2_s0/model.pt --from <road_val_lines.pkl> \
        --settings '{"rewalk": true, "second_from": "forward"}' --frames 24 --out <x.json>
"""
import argparse
import collections
import json
import pickle
import sys

import numpy as np
import torch
from scipy.spatial import cKDTree

from lane_center.evaluation import road_score as RS
from lane_center.evaluation.sparse_lanes import graph_eval as GE
from lane_center.evaluation.sparse_lanes import topo_metrics as TM
from lane_center.net.model import lane_net as LN
from lane_center.net.model import line_readout as LNR
from lane_center.net.model import road_readout as RR
from lane_center.net.prep import road_targets as RT
from lane_center.training import bflc_paths as BP

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import dups as DU  # noqa: E402


def kind(t):
    if t["rank"] >= 100000:
        return "second"
    if abs(t["rank"] % 1.0 - 0.5) < 1e-6:
        return "rewalk"
    return "seed" if t["parent"] is None else "child"


def owner(points, traces, tol=0.15):
    """per point the kind of the trace whose spline it lies on (the nearest within tol), else "none" """
    best, who = np.full(len(points), np.inf), np.array(["none"] * len(points), dtype=object)
    for t in traces:
        if len(t["pts"]) < 2:
            continue
        d = cKDTree(RT.resample(RR.spline(t["pts"]), 0.1)).query(points)[0]
        better = d < best
        best[better], who[better] = d[better], kind(t)
    who[best > tol] = "none"
    return who


def pairs(pred):
    """the duplicate points of a frame as (point, partner point), `dups.frame`'s rule"""
    P, D, I = GE.dense_points(pred)
    margin = TM._arc_margin(pred)
    near = set()
    for i, j in pred["edges"]:
        near |= {(i, j), (j, i)}
    succ, back = {}, {}
    for i, j in pred["edges"]:
        succ.setdefault(i, set()).add(j)
        back.setdefault(j, set()).add(i)
    for grp in list(succ.values()) + list(back.values()):
        near |= {(a, b) for a in grp for b in grp if a != b}
    out = []
    for k, nb in enumerate(cKDTree(P).query_ball_point(P, 0.75)):
        if margin[k] < 4.0:
            continue
        for j in nb:
            if I[j] != I[k] and (int(I[k]), int(I[j])) not in near and abs(float(D[k] @ D[j])) > 0.9:
                out.append((P[k], P[j]))
                break
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--from", dest="src", required=True)
    p.add_argument("--settings", default="{}")
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d = dict(LNR.LINES, **json.loads(a.settings))
    graphs = pickle.load(open(a.src, "rb"))
    count = sorted(((len(DU.frame(RS.chains(g))[0]), t) for t, g in graphs.items()), reverse=True)[: a.frames]
    net = LN.LaneNet.from_checkpoint(BP.resolve(a.model), a.device)[0]
    data = RT.RoadData("val", truth=False)
    where = {t: i for i, t in enumerate(data.tokens)}
    total, kinds, solo = 0, collections.Counter(), collections.Counter()
    done = 0
    tokens = [t for _, t in count]
    for s in range(0, len(tokens), 4):
        chunk = tokens[s : s + 4]
        x = torch.stack([torch.as_tensor(data[where[t]]["x"]).float() for t in chunk]).to(a.device)
        with torch.no_grad():
            out, info = LNR.of_net(net, x, d)
        for f, token in enumerate(chunk):
            pred = RS.chains(out[f])
            pr = pairs(pred)
            done += 1
            total += len(pr)
            if not pr:
                continue
            A, B = np.array([q[0] for q in pr]), np.array([q[1] for q in pr])
            ka, kb = owner(A, info[f]["traces"]), owner(B, info[f]["traces"])
            for u, v in zip(ka, kb):
                kinds[" + ".join(sorted((u, v)))] += 1
                solo[u] += 1
            print(f"{token[:8]}: {len(pr)} duplicate points (the stored graph: {DU.frame(RS.chains(graphs[token]))[0].__len__()})", flush=True)
    res = dict(frames=done, dup_points=total, by_pair={k: v / max(total, 1) for k, v in kinds.most_common()}, by_point={k: v / max(total, 1) for k, v in solo.most_common()})
    print(f"{done} frames, {total} duplicate points")
    for k, v in res["by_pair"].items():
        print(f"  {k:22s} {v:.3f}")
    print("  the point's own trace: " + "  ".join(f"{k} {v:.3f}" for k, v in res["by_point"].items()))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
