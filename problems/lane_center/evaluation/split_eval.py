"""Splits and merges of a run's delivered graph against a score GT (D188), VAL, from the run's stored dump (CPU, nothing is run, nothing scored twice: these
numbers are read beside the verdict, they are no part of the evaluator).

    python -P -m lane_center.evaluation.split_eval <joint | parting> <run> [<run> ...]      -> <run>/split_eval_<score gt>.json

Per split and merge of the score GT, one to one within 3 m and within 1 m (recall, precision):
  node    the delivered junction nodes (two or more successors / predecessors): where the output graph says it forks
  curve   where the delivered branches are 0.5 m apart (the parting of the curves that leave a delivered junction node): where the drawing forks. On a graph
          that forks at the lane-connector joint (as the joint GT does) this is the parted GT's split point
forks_all_branches: the share of GT forks for which one delivered point within 3 m of the GT lane 8 m before the fork reaches, along the delivered links, every
GT branch point 10 m after it within 2 m. forks: the delivered fork nodes per frame, the share of them whose branches meet again within 25 m (`rejoin`: a jump
link or a bubble) and the share whose branches never part (`same`).
A run "gt:<score gt>" reads that score GT as the delivered graph: what a measure can say at most. Test: net/tests/test_lane_parting.py"""
import json
import os
import sys

import numpy as np

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import qgraph_eval as QE
from lane_center.evaluation.lane_task import measures as MS
from lane_center.evaluation.lane_task.geometry import LaneGraph
from lane_center.net.prep import lane_parting as LP
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

DS, ON, UP, REACH, REJOIN, NEAR, FAR = 0.25, 10.0, 8.0, 2.0, 25.0, 3.0, 1.0
KINDS, HOWS, TOLS = ("split", "merge"), ("node", "curve"), (NEAR, FAR)


def adjacency(g):
    """a raw graph resampled every metre -> points (N, 2), successors and predecessors per point"""
    xy, ed = LaneGraph.of(g).point_graph(1.0)
    succ, pred = {}, {}
    for a, b in ed:
        succ.setdefault(int(a), set()).add(int(b))
        pred.setdefault(int(b), set()).add(int(a))
    return xy, succ, pred


def walk(xy, adj, j, length=LP.HORIZON, cap=16):
    """the paths (point ids) that leave j along adj, each to `length` metres or to its end, at most `cap`"""
    out, stack = [], [([j], 0.0)]
    while stack and len(out) < cap:
        ids, s = stack.pop()
        nxt = [k for k in sorted(adj.get(ids[-1], ())) if k not in ids]
        if s >= length or not nxt:
            out.append(ids)
            continue
        for k in nxt:
            stack.append((ids + [k], s + float(np.linalg.norm(xy[k] - xy[ids[-1]]))))
    return out


def dense(p):
    """a path resampled every DS metres up to the horizon, None if it is shorter than that"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if s[-1] < DS:
        return None
    t = np.arange(0, min(s[-1], LP.HORIZON) + 1e-9, DS)
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


def parting(paths):
    """the first point, by arc length along paths that start together, at which one of them is more than 0.5 m from another one -> (2,), None if never"""
    qs = [q for q in (dense(p) for p in paths) if q is not None]
    for k in range(1, max((len(q) for q in qs), default=0)):
        pts = [q[k] for q in qs if len(q) > k]
        for p in pts:
            if any(len(q) > k and np.linalg.norm(q - p, axis=1).min() > LP.D for q in qs):
                return np.mean([x for x in pts if np.linalg.norm(x - p) <= 2 * LP.D + 1.0], axis=0)
    return None


def points(xy, succ, pred):
    """-> {(kind, how): (n, 2)}: the junction nodes of a graph and the parting points of the paths that leave them (backwards for a merge)"""
    out = {}
    for kind, adj in zip(KINDS, (succ, pred)):
        nodes = [j for j, nb in adj.items() if len(nb) > 1]
        for how in HOWS:
            found = []
            for j in nodes:
                p = xy[j] if how == "node" else parting([xy[ids] for ids in walk(xy, adj, j)])
                if p is not None and all(np.linalg.norm(p - q) > 0.3 for q in found):
                    found.append(p)
            out[(kind, how)] = np.array(found).reshape(-1, 2)
    return out


def reach(xy, succ, a, length):
    """point -> shortest length from a along the successors, up to `length`"""
    best, stack = {a: 0.0}, [a]
    while stack:
        i = stack.pop()
        for k in succ.get(i, ()):
            s = best[i] + float(np.linalg.norm(xy[k] - xy[i]))
            if s <= length and s < best.get(k, np.inf):
                best[k] = s
                stack.append(k)
    return best


def fork_kind(xy, succ, j):
    """`rejoin`: two branches of fork j meet again within REJOIN m; `same`: they never part; `real`: they part"""
    r = [set(reach(xy, succ, b, REJOIN)) for b in sorted(succ[j])]
    if any(r[i] & r[k] for i in range(len(r)) for k in range(i + 1, len(r))):
        return "rejoin"
    return "real" if parting([xy[ids] for ids in walk(xy, succ, j)]) is not None else "same"


def branches_delivered(gx, gs, gp, j, px, ps):
    """one delivered point within 3 m of the GT lane UP m before fork j from which the delivered links reach every GT branch ON m after it"""
    want = [gx[walk(gx, gs, b, length=ON, cap=1)[0][-1]] for b in sorted(gs[j])]
    for before in sorted({path[-1] for path in walk(gx, gp, j, length=UP, cap=4)}):
        for a in np.flatnonzero(np.linalg.norm(px - gx[before], axis=1) <= NEAR):
            paths = [px[ids] for ids in walk(px, ps, int(a), length=UP + ON + 6.0, cap=64)]
            if all(any(np.linalg.norm(p - q, axis=1).min() <= REACH for p in paths) for q in want):
                return True
    return False


def inbox(a, box):
    u0, u1, v0, v1 = box
    return a[(a[:, 0] >= u0) & (a[:, 0] <= u1) & (a[:, 1] >= v0) & (a[:, 1] <= v1)] if len(a) else a


def measure(pairs, box):
    """pairs: (delivered raw graph, GT raw graph) per frame -> the numbers of the module docstring"""
    count = {(k, how, t): np.zeros(3) for k in KINDS for how in HOWS for t in TOLS}
    forks, kinds, frames = np.zeros(2), {"rejoin": 0, "same": 0, "real": 0}, 0
    for raw, gt in pairs:
        frames += 1
        gx, gs, gp = adjacency(gt)
        px, ps, pp = adjacency(raw)
        G, P = points(gx, gs, gp), points(px, ps, pp)
        for k in KINDS:
            g = inbox(G[(k, "node")], box)
            for how in HOWS:
                p = inbox(P[(k, how)], box)
                for t in TOLS:
                    count[(k, how, t)] += (len(p), len(g), len(MS.match_1to1(p, g, t)))
        for j, nb in gs.items():
            if len(nb) > 1 and len(inbox(gx[j:j + 1], box)):
                forks += (bool(len(px)) and branches_delivered(gx, gs, gp, j, px, ps), 1)
        for j, nb in ps.items():
            if len(nb) > 1 and len(inbox(px[j:j + 1], box)):
                kinds[fork_kind(px, ps, j)] += 1
    res = {f"{k}.{how}.{t:g}m": dict(recall=float(c[2] / max(c[1], 1)), precision=float(c[2] / max(c[0], 1)), delivered=int(c[0]), gt=int(c[1]))
           for (k, how, t), c in count.items()}
    n = sum(kinds.values())
    res["forks_all_branches"] = dict(share=float(forks[0] / max(forks[1], 1)), gt=int(forks[1]))
    res["forks"] = dict(per_frame=n / max(frames, 1), rejoin=kinds["rejoin"] / max(n, 1), same=kinds["same"] / max(n, 1))
    res["frames"] = frames
    return res


def delivered(run, runs):
    """token -> the delivered raw graph of a run's dump, or of the score GT named by "gt:<score gt>" """
    if run.startswith("gt:"):
        gts = {f.token: {"pts": f.gt["pts"], "edges": f.gt.get("edges")} for f in AD.frames_of("val", run[3:])}
        return gts.__getitem__
    sub = AD.LaneSubject(os.path.join(runs, run), "val")

    def raw(token):
        with QT.lattice(AD.LATTICE):
            return QE.to_raw(QE.readout(sub.preds[token], 0.5, 0.5)[0])
    return raw


def evaluate(run, splits, runs=BP.RUNS):
    graph_of = delivered(run, runs)
    pairs = ((graph_of(f.token), {"pts": f.gt["pts"], "edges": f.gt.get("edges")}) for f in AD.frames_of("val", splits))
    return measure(pairs, QE.CFG.box)


def main(argv):
    if len(argv) < 2 or argv[0] not in AD.GT_FILES:
        raise SystemExit(f"split_eval <score gt: {' | '.join(AD.GT_FILES)}> <run> [<run> ...]")
    splits = argv[0]
    for run in argv[1:]:
        res = dict(evaluate(run, splits), run=run, score_gt=splits)
        print(json.dumps(res))
        if not run.startswith("gt:"):
            path = os.path.join(BP.RUNS, run, f"split_eval_{splits}.json")
            with open(path + ".tmp", "w", encoding="utf-8") as fh:
                json.dump(res, fh, indent=1)
            os.replace(path + ".tmp", path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
