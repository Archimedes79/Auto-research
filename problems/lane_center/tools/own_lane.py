"""The own-lane reading of D202, for one run or a pair: what the delivered graph says on the lane the car is on.

The owner's word: on the own lane all navigation options must be there, and precision counts as much as recall. Per frame the GT lane under the car and everything
reachable from it along the travel direction within 15 m and 30 m (the holes of the delivered graph) is held against what the delivered graph reaches from its point
at the ego position (the marbles). Rule, fixed before any score was looked at: the ego start is the GT point (1 m spacing) nearest to the origin whose tangent has
cosine >= 0.7 with the ego heading and which lies within 2.5 m; the heading is the one of the two axes (+y or +x) that gives more frames with a start. Pooled over the
frames with a start:
    start_found       the delivered graph has a point within 2 m of the start with direction cosine >= 0.5 (the scorer's snap)
    recall_<m>        matched holes / holes (1:1 within 1 m), m = 15 and 30
    precision_<m>     matched / marbles
    forks             GT fork points reachable within 30 m (a piece end with >= 2 links out); forks_complete = the share of them with every branch matched
                      (a marble within 1 m of the GT point 3 m into the branch); branches_found = the share of their branches
    false_forks_per_frame   delivered fork points reachable within 30 m with no GT fork within 3 m, per frame

    python3 -m research py lane_center -m lane_center.tools.own_lane CONTROL VARIANT [--split val] [--json FILE]

CONTROL and VARIANT are run folders (the runs root of `research machine`), or several of them joined by commas (the seeds of an arm: the readings are averaged, run
by run as in the tables of E475 / E476). The graph of a run is what the scorer reads: the run's stored dump at the run's own decode (`adapter.LaneSubject`). The
tool prints both sides and the difference, and raises a flag where the variant is worse on the own lane by more than a level (guesses of the take-over budget, parameters):
precision at 30 m more than 0.02 below the control, false forks a frame more than 0.05 above it. A flag is a question for the owner, never a verdict. CPU, reads the
runs, writes nothing but `--json`. The first version was the scratch script of 2026-12-01 (`temp/steps_explain_2026-12-01/ego_diag.py`), the same numbers."""
import argparse
import json
import os
import sys

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from lane_center.evaluation.sparse_lanes import graph_eval as GE
from lane_center.evaluation.sparse_lanes import topo_metrics as TM

REACH = (15.0, 30.0)                 # m, the horizons of the holes and the marbles
FORK_REACH = 30.0                    # m, the forks ahead
START_RADIUS = 2.5                   # m, the ego start lies within this distance of the origin
START_COS = 0.7                      # and its tangent has at least this cosine with the ego heading
BRANCH_DEPTH = 3                     # points (1 m spacing) into a branch: the place where a branch must have a marble
BRANCH_TOL = 1.0                     # m
FALSE_FORK_TOL = 3.0                 # m: a delivered fork this near a GT fork is not false
HEADINGS = (("y", (0.0, 1.0)), ("x", (1.0, 0.0)))
LEVELS = dict(precision_drop=0.02, false_forks_rise=0.05)        # the flags of the take-over budget's README (guesses; parameters)
KEYS = ("start_found", "recall_15", "precision_15", "recall_30", "precision_30", "forks_complete", "branches_found", "false_forks_per_frame")
LABELS = {"start_found": "start found", "recall_15": "recall 15 m", "precision_15": "precision 15 m", "recall_30": "recall 30 m", "precision_30": "precision 30 m",
          "forks_complete": "forks with every branch", "branches_found": "branches found", "false_forks_per_frame": "false forks a frame"}


def forks_of(A, alias):
    """the points with two or more links out (aliases of a piece start left out)"""
    out = np.asarray((A > 0).sum(1)).ravel()
    return np.nonzero((out >= 2) & ~alias)[0]


def gt_points(raw_graphs):
    """the point graph (`topo_metrics._pgraph`: positions, tangents, adjacency, alias mask) of each raw graph dict(pts, edges)"""
    return [TM._pgraph(g) for g in raw_graphs]


def ego_starts(gts):
    """-> (heading axis, [index of the ego start point of each GT graph or -1]) by the rule of the module docstring"""
    starts = {}
    for name, head in HEADINGS:
        head = np.array(head)
        st = []
        for xg, tg, Ag, alg in gts:
            k = -1
            if len(xg):
                dist = np.linalg.norm(xg, axis=1)
                ok = np.nonzero((dist <= START_RADIUS) & (tg @ head >= START_COS) & ~alg)[0]
                if len(ok):
                    k = int(ok[np.argmin(dist[ok])])
            st.append(k)
        starts[name] = st
    head = "y" if sum(k >= 0 for k in starts["y"]) >= sum(k >= 0 for k in starts["x"]) else "x"
    return head, starts[head]


def snap(pred, gt_xy, gt_t):
    """the delivered point that the scorer's snap gives the GT start: within TM.SNAP, direction cosine >= TM.COS_SNAP, not an alias; -1 if there is none"""
    xp, tp, Ap, alp = pred
    if not len(xp):
        return -1
    dd, ii = cKDTree(xp).query(gt_xy, k=min(6, len(xp)), distance_upper_bound=TM.SNAP)
    for a, b in zip(np.atleast_1d(dd), np.atleast_1d(ii)):
        if np.isfinite(a) and not alp[b] and float(tp[b] @ gt_t) >= TM.COS_SNAP:
            return int(b)
    return -1


def reading(gts, start, preds):
    """-> the own-lane numbers of one run: `gts` = point graphs of the GT of every frame, `start` = `ego_starts`, `preds(i)` = the raw delivered graph of frame i
    (called only for the frames with a start)"""
    acc = {r: dict(m=0, mar=0, hol=0) for r in REACH}
    found = fk = fk_ok = br = br_ok = falsef = nfr = 0
    for fi, ((xg, tg, Ag, alg), k) in enumerate(zip(gts, start)):
        if k < 0:
            continue
        nfr += 1
        xp, tp, Ap, alp = pred = TM._pgraph(preds(fi))
        j = snap(pred, xg[k], tg[k])
        found += j >= 0
        for reach in REACH:
            Dg = dijkstra(Ag, directed=True, indices=[k], limit=reach)[0]
            holes = np.nonzero(np.isfinite(Dg) & ~alg & (np.abs(xg) < TM.CLIP).all(1))[0]
            acc[reach]["hol"] += len(holes)
            if j >= 0 and len(holes):
                Dp = dijkstra(Ap, directed=True, indices=[j], limit=reach)[0]
                mar = np.nonzero(np.isfinite(Dp) & ~alp & (np.abs(xp) < TM.CLIP).all(1))[0]
                acc[reach]["mar"] += len(mar)
                if len(mar):
                    acc[reach]["m"] += GE.match_1to1(xp[mar], xg[holes], cKDTree(xg[holes]), TM.TOL)
        # the forks on the GT set that the ego reaches within FORK_REACH
        reach_g = np.isfinite(dijkstra(Ag, directed=True, indices=[k], limit=FORK_REACH)[0])
        Dp = dijkstra(Ap, directed=True, indices=[j], limit=FORK_REACH)[0] if j >= 0 and len(xp) else None
        mar_all = np.nonzero(np.isfinite(Dp) & ~alp)[0] if Dp is not None else np.zeros(0, int)
        mtree = cKDTree(xp[mar_all]) if len(mar_all) else None
        gt_forks = [f for f in forks_of(Ag, alg) if reach_g[f]]
        for fnode in gt_forks:
            fk += 1
            ok = True
            for s in Ag[fnode].nonzero()[1]:
                br += 1
                p = int(s)
                for _ in range(BRANCH_DEPTH):
                    nxt = Ag[p].nonzero()[1]
                    if not len(nxt):
                        break
                    p = int(nxt[0])
                hit = mtree is not None and mtree.query(xg[p])[0] <= BRANCH_TOL
                br_ok += bool(hit)
                ok &= bool(hit)
            fk_ok += ok
        if len(mar_all):
            gtree = cKDTree(xg[gt_forks]) if gt_forks else None
            reached = set(mar_all.tolist())
            falsef += sum(1 for pf in forks_of(Ap, alp) if pf in reached and (gtree is None or gtree.query(xp[pf])[0] > FALSE_FORK_TOL))
    r = dict(frames=nfr, start_found=found / max(nfr, 1), forks=fk, forks_complete=fk_ok / max(fk, 1), branches=br, branches_found=br_ok / max(br, 1),
             false_forks_per_frame=falsef / max(nfr, 1))
    for reach in REACH:
        a = acc[reach]
        r[f"recall_{int(reach)}"] = a["m"] / max(a["hol"], 1)
        r[f"precision_{int(reach)}"] = a["m"] / max(a["mar"], 1)
    return r


def mean_of(readings):
    """the readings of several runs (seeds) averaged key by key, run by run"""
    return {k: float(np.mean([r[k] for r in readings])) for k in readings[0]}


def compare(control, variant, levels=None):
    """-> dict(diff = variant - control per key, flags = [text]): the flag levels are `LEVELS` (precision at 30 m more than 0.02 below, false forks a frame more than 0.05 above)"""
    lv = dict(LEVELS, **(levels or {}))
    diff = {k: variant[k] - control[k] for k in KEYS}
    flags = []
    if diff["precision_30"] < -lv["precision_drop"] - 1e-9:
        flags.append(f"own-lane precision at 30 m is {-diff['precision_30']:.3f} below the control (level {lv['precision_drop']})")
    if diff["false_forks_per_frame"] > lv["false_forks_rise"] + 1e-9:
        flags.append(f"false forks a frame are {diff['false_forks_per_frame']:.3f} above the control (level {lv['false_forks_rise']})")
    return dict(diff=diff, flags=flags)


def render(control, variant, result, heading, frames, runs):
    lines = [f"own lane (D202): {frames} frames with a start, ego heading axis {heading}; control {runs['control']}, variant {runs['variant']}",
             f"{'reading':<26}{'control':>9}{'variant':>9}{'diff':>9}"]
    for k in KEYS:
        lines.append(f"{LABELS[k]:<26}{control[k]:>9.3f}{variant[k]:>9.3f}{result['diff'][k]:>+9.3f}")
    lines += [f"{label:<26}{control[k]:>9.0f}{variant[k]:>9.0f}" for k, label in (("forks", "forks ahead (count)"), ("branches", "branches (count)"))]
    lines += [f"FLAG: {f}" for f in result["flags"]] or ["no flag"]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------------------------------ the runs
def delivered_raw(stage_graph):
    """the graph of a run's dump in the form the scorer reads it (the output step at the scorer's lattice) -> raw dict(pts, edges)"""
    from lane_center.evaluation import qgraph_eval as QE
    from lane_center.net.prep import qtargets as QT
    with QT.lattice(2.0):
        graph, _ = QE.readout(stage_graph, 0.5, 0.5)
    return QE.to_raw(graph)


def run_reading(run, split, gts, start, frames):
    """the own-lane numbers of one run folder: its delivered graphs (the stored dump at its decode) against the GT graphs of the split"""
    from lane_center.evaluation import adapter as AD
    sub = AD.LaneSubject(run, split)
    return reading(gts, start, lambda i: delivered_raw(sub.preds[frames[i].token]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("control", help="run folder(s) of the control, joined by commas")
    ap.add_argument("variant", help="run folder(s) of the variant, joined by commas")
    ap.add_argument("--split", default="val")
    for k, v in LEVELS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=v, help=f"flag level, default {v}")
    ap.add_argument("--json", help="write the numbers to this file")
    args = ap.parse_args(argv)
    from lane_center.evaluation import adapter as AD
    frames = AD.frames_of(args.split)
    gts = gt_points([f.gt for f in frames])
    heading, start = ego_starts(gts)
    sides, per_run = {}, {}
    for side in ("control", "variant"):
        runs = [r for r in getattr(args, side).split(",") if r]
        rd = []
        for r in runs:
            per_run[r] = run_reading(r, args.split, gts, start, frames)
            rd.append(per_run[r])
            print(f"{side} {os.path.basename(os.path.normpath(r))}: " + " ".join(f"{k} {per_run[r][k]:.3f}" for k in KEYS), flush=True)
        sides[side] = mean_of(rd), [os.path.basename(os.path.normpath(r)) for r in runs]
    result = compare(sides["control"][0], sides["variant"][0], {k: getattr(args, k) for k in LEVELS})
    nfr = sum(k >= 0 for k in start)
    print(render(sides["control"][0], sides["variant"][0], result, heading, nfr, {k: ",".join(v[1]) for k, v in sides.items()}))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(dict(split=args.split, heading=heading, frames_with_start=nfr, runs=per_run, control=sides["control"][0], variant=sides["variant"][0], **result), fh, indent=1)
    return dict(control=sides["control"][0], variant=sides["variant"][0], **result)


if __name__ == "__main__":
    main(sys.argv[1:])
