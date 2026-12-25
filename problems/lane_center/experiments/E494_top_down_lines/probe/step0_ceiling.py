"""E494 step 0 (PLAN_top_down.md, "Build order" 0 a / b): the ceiling of the top-down output form on the ground truth, no network.

The VAL lane ground truth (`road_targets.truth_graph(token, "lane")`) is turned into LINES (pieces chained where a piece's straightest successor has it as
its straightest predecessor) with pointers (a child line starts on its parent's point, a merging line ends on another's), each line drawn as a Catmull-Rom
spline through control points at a fixed distance, and converted to the graph form of `road_readout.join` (a node every 0.5 m). Variants:
  form:  exact (the pieces' own points), cr3 (control points every 3 m), cr6 (every 6 m)
  reach: all pieces; the pieces tied to a seed within R = 20 m of the car with branches both ways (undirected component); forward and backward
         (ancestors and descendants of the seeded pieces); forward only (the seeded pieces from their point nearest to the car on, and descendants)
Every variant is scored by `evaluation/road_score.py` against a lane run (the problem's scorer, the score GT, VAL). A diagnostic: no record.

    research py lane_center experiments/E494_top_down_lines/probe/step0_ceiling.py --out <scratch folder> [--against runs/E489.tracer_s0]
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

from lane_center.evaluation import adapter as A
from lane_center.evaluation import road_score as RS
from lane_center.net.model import road_readout as RR
from lane_center.net.prep import road_targets as RT
from lane_center.training import bflc_paths as BP

R = 20.0


def straightest(a, options, roads, curves, ahead):
    """of the ways `options` from piece a, the one that turns least (ahead: True successors of a, False predecessors)"""
    if not options:
        return None
    if ahead:
        h = RT.heading(roads[a][-3:])[-1]
        way = lambda b: np.concatenate([curves[(a, b)], roads[b][1:]])  # noqa: E731
    else:
        h = -RT.heading(roads[a][:3])[0]
        way = lambda b: np.concatenate([curves[(b, a)][::-1], roads[b][::-1][1:]])  # noqa: E731
    best, ang = None, None
    for b in options:
        x = way(b)
        s = RT.arclength(x)
        v = x[min(int(np.searchsorted(s, 10.0)), len(x) - 1)] - x[0]
        t = abs(np.arctan2(h[0] * v[1] - h[1] * v[0], h @ v))
        if ang is None or t < ang:
            best, ang = b, t
    return best


def lines_of(roads, succ, curves, keep):
    """the pieces `keep` (a set) chained into lines -> [list of pieces]"""
    pred = {a: [] for a in range(len(roads))}
    for a in succ:
        for b in succ[a]:
            pred[b].append(a)
    nxt, prv = {}, {}
    for a in keep:
        b = straightest(a, [b for b in succ[a] if b in keep], roads, curves, True)
        if b is not None and straightest(b, [c for c in pred[b] if c in keep], roads, curves, False) == a:
            nxt[a], prv[b] = b, a
    out, used = [], set()
    for a in sorted(keep):
        if a in prv or a in used:
            continue
        line = [a]
        used.add(a)
        while line[-1] in nxt and nxt[line[-1]] not in used:
            line.append(nxt[line[-1]])
            used.add(line[-1])
        out.append(line)
    for a in sorted(keep):                                                 # closed circles: no head
        if a not in used:
            line = [a]
            used.add(a)
            while line[-1] in nxt and nxt[line[-1]] not in used:
                line.append(nxt[line[-1]])
                used.add(line[-1])
            out.append(line)
    return out


def drawn(x, form):
    """a line's polyline -> its nodes every NODE m, as the output form draws it"""
    if form == "exact" or RT.arclength(x)[-1] < 1.0:
        return RT.resample(x, RR.NODE)
    step = 3.0 if form == "cr3" else 6.0
    c = RT.resample(x, step)
    return RT.resample(RR.spline(c), RR.NODE)


def graph(roads, succ, curves, keep, cut, form):
    """the pieces `keep`, piece a starting at arclength cut.get(a, 0), as lines with pointers -> dict(pts, edges, lines)"""
    pieces = {a: (roads[a][int(np.searchsorted(RT.arclength(roads[a]), cut[a])):] if a in cut else roads[a]) for a in keep}
    pieces = {a: p for a, p in pieces.items() if len(p) >= 2}
    keep = set(pieces)
    pts, edges, lines, n = [], [], [], 0
    start_of, end_of = {}, {}                                              # piece -> (its first node, its last node)
    chain = lines_of([pieces.get(a, roads[a]) for a in range(len(roads))], succ, curves, keep)
    for line in chain:
        x = pieces[line[0]]
        for prev, a in zip(line[:-1], line[1:]):                           # as `sample_paths` chains a way: the connection, then the piece
            x = np.concatenate([x, curves[(prev, a)][1:], pieces[a][1:]])
        x = x[np.r_[True, np.linalg.norm(np.diff(x, axis=0), axis=1) > 1e-6]]
        if len(x) < 2:
            continue
        y = drawn(x, form)
        for a in line:
            start_of[a] = n + int(np.argmin(np.linalg.norm(y - pieces[a][0], axis=1)))
            end_of[a] = n + int(np.argmin(np.linalg.norm(y - pieces[a][-1], axis=1)))
        pts.append(y)
        edges += [(n + k, n + k + 1) for k in range(len(y) - 1)]
        lines.append(RT.resample(x, 3.0).astype(np.float32))
        n += len(y)
    chained = {(line[k], line[k + 1]) for line in chain for k in range(len(line) - 1)}
    for a in keep:
        for b in succ[a]:
            if b in keep and (a, b) not in chained and a in end_of and b in start_of:
                edges.append((end_of[a], start_of[b]))                     # a pointer: onto the start of b (a fork's child, or b's line if a merges)
    P = np.concatenate(pts) if pts else np.zeros((0, 2))
    return dict(pts=P.astype(np.float32), edges=np.array(edges, np.int32).reshape(-1, 2), lines=lines)


def reach(roads, succ, how):
    """-> (the pieces kept, {piece: arclength it starts at}) for a seed radius R"""
    if how == "all":
        return set(range(len(roads))), {}
    near = {a: float(np.linalg.norm(r, axis=1).min()) for a, r in enumerate(roads)}
    seeded = {a for a, d in near.items() if d <= R}
    pred = {a: [] for a in range(len(roads))}
    for a in succ:
        for b in succ[a]:
            pred[b].append(a)

    def closure(start, nb):
        seen, todo = set(start), list(start)
        while todo:
            a = todo.pop()
            for b in nb(a):
                if b not in seen:
                    seen.add(b)
                    todo.append(b)
        return seen
    if how == "both_branches":
        return closure(seeded, lambda a: succ[a] + pred[a]), {}
    down = closure(seeded, lambda a: succ[a])
    if how == "fwd_bwd":
        return down | closure(seeded, lambda a: pred[a]), {}
    cut = {}
    for a in seeded:                                                       # forward only: a seeded piece from its point nearest to the car on
        anc = closure({a}, lambda q: pred[q]) - {a}
        if not (anc & seeded) or a not in closure(seeded - {a}, lambda q: succ[q]):
            s = RT.arclength(roads[a])
            cut[a] = float(s[int(np.argmin(np.linalg.norm(roads[a], axis=1)))])
    return down, cut


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--against", default="runs/E489.tracer_s0")
    p.add_argument("--forms", default="exact,cr3,cr6")
    p.add_argument("--reaches", default="all,both_branches,fwd_bwd,fwd")
    a = p.parse_args(argv)
    net = BP.resolve(a.against)
    frames = A.frames_of("val", A.gt_splits(net))
    os.makedirs(a.out, exist_ok=True)
    gts = {f.token: RT.truth_graph(f.token, "lane") for f in frames}
    paths, share = [], {}
    for how in a.reaches.split(","):
        for form in a.forms.split(","):
            if how != "all" and form != "cr3":
                continue                                                   # the reach limits in the form the head draws
            out, got, total = {}, 0.0, 0.0
            for t, (roads, succ, curves) in gts.items():
                keep, cut = reach(roads, succ, how)
                g = graph(roads, succ, curves, keep, cut, form)
                out[t] = g
                total += sum(RT.arclength(r)[-1] for r in roads)
                got += sum(RT.arclength(roads[k])[-1] - cut.get(k, 0.0) for k in keep)
            path = os.path.join(a.out, f"gt_{how}_{form}.pkl")
            with open(path, "wb") as f:
                pickle.dump(out, f)
            paths.append(path)
            share[f"{how}_{form}"] = got / max(total, 1e-9)
            print(how, form, "lane length kept", round(share[f"{how}_{form}"], 4), flush=True)
    RS.main(["--against", a.against, "--graphs", *paths, "--out", os.path.join(a.out, "score.json")])
    with open(os.path.join(a.out, "share.json"), "w") as f:
        json.dump(dict(R=R, frames=len(frames), lane_length_kept=share), f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
