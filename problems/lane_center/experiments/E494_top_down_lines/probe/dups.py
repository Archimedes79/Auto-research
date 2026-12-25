"""E494, "fix the duplicates", part 1: what the duplicate points of a stored lane graph are. The scorer's `dup_frac` (`topo_metrics.dup_counts`: dense points every
0.5 m that have a point of another piece within 0.75 m, running parallel (|cos| > 0.9), the piece neither neighbour nor sibling, not within 4 m of a piece end)
replayed on the graphs `road_eval` wrote (VAL, `chains` as the scorer reads them), with what the scorer does not say about each duplicate point:

  gap      the distance to its partner (m)             same     the partner runs the same way (cos > 0) or against it
  range    the distance of the point from the car      margin   the distance along its piece to the nearer end
  hops     the pieces between the two in the graph (edges undirected): 2 = a neighbour's neighbour, 99 = not connected at all

    python -m research py lane_center experiments/E494_top_down_lines/probe/dups.py --graphs name=<road_val.pkl> ... --out <x.json>
"""
import argparse
import collections
import json
import pickle

import numpy as np
from scipy.spatial import cKDTree

from lane_center.evaluation import road_score as RS
from lane_center.evaluation.sparse_lanes import graph_eval as GE
from lane_center.evaluation.sparse_lanes import topo_metrics as TM

GAP, RANGE, MARGIN = (0.0, 0.2, 0.4, 0.6, 0.75), (0.0, 20.0, 40.0, 1e9), (4.0, 8.0, 16.0, 1e9)


def hops(edges, n, a, b, limit=6):
    """pieces between a and b in the piece graph (undirected), `limit` + 1 where none within `limit`"""
    nb = collections.defaultdict(set)
    for i, j in edges:
        nb[int(i)].add(int(j))
        nb[int(j)].add(int(i))
    seen, front = {a}, {a}
    for h in range(1, limit + 1):
        front = {y for x in front for y in nb[x]} - seen
        if b in front:
            return h
        seen |= front
        if not front:
            break
    return limit + 1


def frame(pred, r=0.75, cos_min=0.9, end_zone=4.0):
    """the duplicate points of one frame as rows (gap, cos, range, margin, hops, piece, partner piece); the points counted"""
    P, D, I = GE.dense_points(pred)
    if len(P) < 2:
        return [], len(P)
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
    tree, rows = cKDTree(P), []
    for k, nb in enumerate(tree.query_ball_point(P, r)):
        if margin[k] < end_zone:
            continue
        for j in nb:
            c = float(D[k] @ D[j])
            if I[j] != I[k] and (int(I[k]), int(I[j])) not in near and abs(c) > cos_min:
                rows.append((float(np.linalg.norm(P[k] - P[j])), c, float(np.linalg.norm(P[k])), float(margin[k]), hops(pred["edges"], len(pred["pts"]), int(I[k]), int(I[j])), int(I[k]), int(I[j])))
                break
    return rows, len(P)


def share(values, edges):
    v = np.asarray(values, float)
    return [float(((v >= lo) & (v < hi)).mean()) if len(v) else 0.0 for lo, hi in zip(edges[:-1], edges[1:])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graphs", nargs="+", required=True, help="name=path of a graph pickle of road_eval")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = {}
    for spec in a.graphs:
        name, path = spec.split("=", 1)
        graphs = pickle.load(open(path, "rb"))
        rows, total, frames_with = [], 0, 0
        for token in sorted(graphs):
            r, n = frame(RS.chains(graphs[token]))
            rows += r
            total += n
            frames_with += bool(r)
        R = np.array([x[:5] for x in rows], float).reshape(-1, 5)
        out[name] = dict(dup_frac=len(rows) / max(total, 1), points=total, dup_points=len(rows), frames=len(graphs), frames_with_dups=frames_with,
                         gap=share(R[:, 0], GAP), same_way=float((R[:, 1] > 0).mean()) if len(R) else 0.0, range=share(R[:, 2], RANGE), margin=share(R[:, 3], MARGIN),
                         hops={str(h): float((R[:, 4] == h).mean()) for h in (2, 3, 4, 5, 6, 7)} if len(R) else {})
        o = out[name]
        print(f"{name}: dup_frac {o['dup_frac']:.4f} ({o['dup_points']} of {o['points']} points, {frames_with} of {len(graphs)} frames)")
        print(f"   gap {GAP}: " + " ".join(f"{x:.2f}" for x in o["gap"]) + f" | same way {o['same_way']:.2f}")
        print(f"   range {RANGE[:-1]} m, then beyond: " + " ".join(f"{x:.2f}" for x in o["range"]) + "  | margin from the piece end 4-8, 8-16, 16+: " + " ".join(f"{x:.2f}" for x in o["margin"][:3]))
        print("   hops between the pieces: " + " ".join(f"{h}:{x:.2f}" for h, x in o["hops"].items()) + "  (7 = none within 6)")
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
