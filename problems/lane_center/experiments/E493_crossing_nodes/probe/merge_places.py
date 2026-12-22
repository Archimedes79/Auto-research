"""E493, the places of the false MERGES (2026-12-22): `tools/fork_places.py`'s reading with predecessors in place of successors, VAL 873 frames, from the stored dumps, CPU only,
no record. fork_places counts the delivered fork points (two or more successors on the 1 m graph); `nodestep`'s false junctions are mostly merges, so this counts the
delivered merge points (two or more predecessors) the same way: inside the score box, false = no score-GT merge point within 3 m (not one-to-one), inside = in the union of the
map's valid intersection polygons, near = within 3 m of an outline-only event node. The truth (the polygons, the outline-only nodes), the inside test, the box and the 3 m are
fork_places' own functions and constants (imported), so the matching is the same for forks and merges.

    research py lane_center [--write <folder>] <this file> <run> [<run> ...] [--json FILE]

Per run it prints three rows, each a mean over the frames of the counts of `KEYS`:
  fork            fork_places' reading, rewritten here (the successor test): must equal fork_places' stored numbers (`--check <fork_places json>` asserts it to 1e-9)
  merge           the merge reading (the predecessor test) on the delivered graph against the score GT's merge points
  mirror          the merge reading on the delivered graph and the score GT with every link reversed (each polyline turned, each edge swapped): a merge of the reversed graph is a
                  fork of the original, so this row must equal `fork` where the point graph is symmetric; any difference is printed with its size
"""
import argparse
import json
import os
import sys

import numpy as np

from lane_center.tools import fork_places as FP

SE, QE, AD, QT, BP = FP.SE, FP.QE, FP.AD, FP.QT, FP.BP


def points(raw, mode):
    """(n, 2): the points of the 1 m graph with two or more successors (fork) or predecessors (merge)"""
    xy, succ, pred = SE.adjacency(raw)
    adj = succ if mode == "fork" else pred
    return np.array([xy[j] for j, nb in adj.items() if len(nb) > 1]).reshape(-1, 2)


def reverse(raw):
    """the graph with every link reversed: each polyline turned round, each edge's ends swapped"""
    edges = raw.get("edges")
    return dict(pts=[np.asarray(p, float)[::-1] for p in raw["pts"]],
                edges=None if edges is None else [(e[1], e[0]) + tuple(e[2:]) for e in edges])


def count(raw, gt_pts, area, only, mode):
    """fork_places.count with the two tests of `mode`: -> the counts of `FP.KEYS` for one delivered raw graph"""
    from shapely.geometry import Point
    p = SE.inbox(points(raw, mode), QE.CFG.box)
    out = dict.fromkeys(FP.KEYS, 0)
    if not len(p):
        return out
    false = FP.nearest(p, gt_pts) > FP.NEAR_GT
    inside = np.array([not area.is_empty and area.contains(Point(float(x), float(y))) for x, y in p], bool)
    near = FP.nearest(p, only) <= FP.NEAR_NODE
    for k, m in zip(FP.KEYS, (inside & false, inside & false & near, inside & ~false, ~inside & false, ~inside & ~false)):
        out[k] = int(m.sum())
    return out


def add(total, c):
    for k, v in c.items():
        total[k] += v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json")
    ap.add_argument("--check", help="fork_places' json: the `fork` row of every run in it must equal it")
    ap.add_argument("--frames", type=int, default=0, help="only the first N frames (a smoke test)")
    a = ap.parse_args(argv)
    frames = AD.frames_of("val", "joint")
    if a.frames:
        frames = frames[:a.frames]
    truths = []
    for f in frames:
        gt_forks, area, only = FP.truth(f)
        gt = {"pts": f.gt["pts"], "edges": f.gt.get("edges")}
        truths.append((gt_forks, points(gt, "merge"), points(reverse(gt), "merge"), area, only))
    res = {}
    for run in a.runs:
        sub = AD.LaneSubject(os.path.join(BP.RUNS, run), "val")
        tot = {m: dict.fromkeys(FP.KEYS, 0) for m in ("fork", "merge", "mirror")}
        for f, (gt_forks, gt_merges, gt_rev_merges, area, only) in zip(frames, truths):
            with QT.lattice(AD.LATTICE):
                raw = QE.to_raw(QE.readout(sub.preds[f.token], 0.5, 0.5)[0])
            add(tot["fork"], count(raw, gt_forks, area, only, "fork"))
            add(tot["merge"], count(raw, gt_merges, area, only, "merge"))
            add(tot["mirror"], count(reverse(raw), gt_rev_merges, area, only, "merge"))
        res[run] = {m: {k: v / len(frames) for k, v in d.items()} for m, d in tot.items()}
        for m in ("fork", "merge", "mirror"):
            print(f"{run:18s}{m:7s}" + " ".join(f"{k} {res[run][m][k]:.3f}" for k in FP.KEYS), flush=True)
        diff = max(abs(res[run]["mirror"][k] - res[run]["fork"][k]) for k in FP.KEYS)
        print(f"{run:18s}mirror against fork: largest difference {diff:.4f} a frame", flush=True)
    if a.check:
        ref = json.load(open(a.check))["per_frame"]
        for run in a.runs:
            if run in ref:
                d = max(abs(res[run]["fork"][k] - ref[run][k]) for k in FP.KEYS)
                print(f"{run:18s}fork row against fork_places' stored numbers: largest difference {d:.2e}", flush=True)
                if not a.frames:
                    assert d < 1e-9, (run, d)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(dict(split="val", frames=len(frames), per_frame=res), fh, indent=1)
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
