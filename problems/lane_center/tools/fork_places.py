"""Where a run's delivered fork points lie (E484's reading, E476's definitions), VAL, from the stored dumps: CPU, nothing is run or scored again. Read beside
the verdict, no part of the evaluator.

    python3 -m research py lane_center -m lane_center.tools.fork_places <run> [<run> ...] [--json FILE]

<run> is a run folder's name under the runs root. Per frame of VAL (873):
    fork point      a delivered point with two or more successors on the 1 m graph (`split_eval.adjacency`), inside the score box
    false / true    no / a score-GT fork within 3 m (not a one-to-one match)
    inside          inside the union of the map's valid intersection polygons
    near            within 3 m of an outline-only event node: an event node (stop, exit, split, merge, start, end) of the `outline_mapnodes` node table with no
                    event node of the `map` table within 1 m. Places from the ground truth alone, the same for every run
The first version of this reading was a scratch script that was lost with the repository on 2026-12-08; this one was written again from the definitions on E484's
card and has to give the card's reference values for E479.a and E483.d (seed 1)."""
import argparse
import json
import os
import sys

import numpy as np

import GtGenerator
from lane_center.evaluation import adapter as AD
from lane_center.evaluation import qgraph_eval as QE
from lane_center.evaluation import split_eval as SE
from lane_center.net.prep import lane_tok_data as LTD
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

NEAR_GT, NEAR_NODE, SAME_NODE = 3.0, 3.0, 1.0       # m
EVENTS = 6                                          # the first six node flags are events; the last two mark the window's edge
KEYS = ("inside_false", "inside_false_near", "inside_true", "outside_false", "outside_true")


def fork_points(raw):
    """(n, 2): the points with two or more successors on the 1 m graph"""
    xy, succ, _ = SE.adjacency(raw)
    return np.array([xy[j] for j, nb in succ.items() if len(nb) > 1]).reshape(-1, 2)


def table_graph(token, form):
    """the graph a node table of the reading is made from, as E484's `lane_tok_data.table_graph` / `lane_graph` made it for the two forms used here (that module's
    forms "outline_mapnodes" and "outline_mapnodes_noinside" went with the archived branch lane/e484 and are not in `lane_tok_data` now): "map" = the stored lane
    graph; "outline_mapnodes" (E476) = the outline form with the stored graph's pieces, so the nodes are placed by the map's intersections while stop / exit and the
    areas stay the outlines'"""
    if form == "map":
        return GtGenerator.load_lane(token)
    assert form == "outline_mapnodes", form
    return dict(GtGenerator.load_outline_lane(token), pieces=GtGenerator.load_lane(token)["pieces"])


def event_nodes(token, form):
    g = table_graph(token, form)
    with QT.lattice(AD.LATTICE):
        nt = QT.node_table(g)
    return np.asarray(nt["pos"])[np.asarray(nt["flags"])[:, :EVENTS].any(1)].reshape(-1, 2)


def nearest(a, b):
    """(len(a),) distance of every point of a to the nearest of b, inf where b is empty"""
    if not len(b):
        return np.full(len(a), np.inf)
    return np.linalg.norm(a[:, None] - b[None], axis=2).min(1)


def truth(frame):
    """what a frame's reading needs of the ground truth: its score-GT forks, the map's intersection union, the outline-only event nodes"""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    polys = [Polygon(a["exterior"]) for a in GtGenerator.load_lane(frame.token)["areas"]["intersection"]]
    area = unary_union([p for p in polys if p.is_valid and not p.is_empty])
    outline, stored = event_nodes(frame.token, "outline_mapnodes"), event_nodes(frame.token, "map")
    only = outline[nearest(outline, stored) > SAME_NODE]
    return fork_points({"pts": frame.gt["pts"], "edges": frame.gt.get("edges")}), area, only


def count(raw, t):
    """-> the counts of `KEYS` for one delivered raw graph against a frame's `truth`"""
    from shapely.geometry import Point
    gt_forks, area, only = t
    p = SE.inbox(fork_points(raw), QE.CFG.box)
    out = dict.fromkeys(KEYS, 0)
    if not len(p):
        return out
    false = nearest(p, gt_forks) > NEAR_GT
    inside = np.array([not area.is_empty and area.contains(Point(float(x), float(y))) for x, y in p], bool)
    near = nearest(p, only) <= NEAR_NODE
    for k, m in zip(KEYS, (inside & false, inside & false & near, inside & ~false, ~inside & false, ~inside & ~false)):
        out[k] = int(m.sum())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="run folder names under the runs root")
    ap.add_argument("--json", help="write the numbers to this file")
    args = ap.parse_args(argv)
    frames = AD.frames_of("val", "joint")
    truths = [truth(f) for f in frames]
    res = {}
    for run in args.runs:
        sub = AD.LaneSubject(os.path.join(BP.RUNS, run), "val")
        total = dict.fromkeys(KEYS, 0)
        for f, t in zip(frames, truths):
            with QT.lattice(AD.LATTICE):
                raw = QE.to_raw(QE.readout(sub.preds[f.token], 0.5, 0.5)[0])
            for k, v in count(raw, t).items():
                total[k] += v
        res[run] = {k: v / len(frames) for k, v in total.items()}
        print(f"{run:<26}" + " ".join(f"{k} {res[run][k]:.3f}" for k in KEYS), flush=True)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(dict(split="val", frames=len(frames), per_frame=res), fh, indent=1)
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
