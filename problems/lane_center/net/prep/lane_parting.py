"""D188: a split or a merge of the lane GT lies where two of its branches are first `d` metres apart, not at the joint of the map's lane and its connectors.

    pieces2, ops, stats = part_pieces(polys, succ)     # polylines (n, 2) in travel order and per piece the pieces it continues in
    g2, stats = parted(g)                              # a lane GT graph of `GtGenerator.load_lane` -> the same graph with the split / merge points moved
    python -P -m lane_center.net.prep.lane_parting val   # the parted copy of the score GT, `graph_gt_val_parting.pkl` beside the stored one

For a split (a piece with two or more successors that start at its end) the branches are walked from the joint; s* is the first arc length at which a point
of one branch lies more than d from another branch. The trunk (the point-wise mean of the branches on [0, s*]) is appended to the incoming piece, every
branch now starts at P (the mean of the branch points at s*, back on its lane within BLEND m), and the split event moves to P. A merge is the mirror image:
the trunk is prepended to the outgoing piece. With three or more branches the first parting counts. Left as they are, and counted in `stats`: branches that
do not part within `horizon` m, a branch whose first piece ends before s*, a piece that two moves would cut away, a joint one continuation of which does
not meet it (a gap of the map). A trunk point takes the segment of a branch
that places nodes there, else (all suppressed) of the first branch. Stop and exit events keep their place; they then lie inside a piece (the GT format
allows it) and name the pieces that still reach them. The GT lines stay the lanes: only where one piece ends and the next begins changes, by at most d / 2
sideways. A `cross` event is not moved (none in the TRAIN and VAL frames).
"""
import argparse
import json
import os
import pickle

import numpy as np

from lane_center.net.prep.errors import LaneError

D, HORIZON, STEP, SAMPLE = 0.5, 30.0, 0.5, 0.25          # the parting distance (m), the search length, the spacing of the trunk's points, of the search
VERSION = "p2"                                           # of the moved GT: in the table cache's folder; bump when `parted` changes what a table holds
# (p1 of 2026-12-01 wired an entry or exit to a branch that no longer reached it: never used by a stored table or run)
BLEND = 3.0                                              # m of a branch beyond the cut over which it returns from P onto its lane
JOIN = 1.0                                               # a successor belongs to the joint when it starts within JOIN m of the end


def _arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def _at(p, s, t):
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], -1)


def parting(branches, d=D, horizon=HORIZON):
    """branches: two or more polylines that start together, in the direction away from the joint -> (s*, reason): the first arc length at which a point of one
    lies more than d from another, or (None, 'never' | 'short')"""
    arcs = [_arc(b) for b in branches]
    shortest = min(a[-1] for a in arcs)
    longest = sorted(a[-1] for a in arcs)[-2]
    dense = [_at(b, a, np.arange(0.0, min(a[-1], horizon + 5.0) + 1e-9, SAMPLE)) for b, a in zip(branches, arcs)]
    for k in range(1, int(round(min(longest, horizon) / SAMPLE)) + 1):
        pts = [(i, q[k]) for i, q in enumerate(dense) if len(q) > k]
        for i, p in pts:
            for j, q in enumerate(dense):
                if j != i and len(q) > k and np.linalg.norm(q - p, axis=1).min() > d:
                    s = k * SAMPLE
                    return (s, None) if s < shortest - STEP else (None, "short")
    return None, "never" if shortest >= horizon else "short"


def _trunk(branches, s):
    """the point-wise mean of the branches at the arc lengths 0, STEP, .. , s -> (m, 2), the last one P"""
    t = np.r_[np.arange(0.0, s - 0.25 * STEP, STEP), s]
    return np.mean([_at(b, _arc(b), t) for b in branches], axis=0), t


def part_pieces(polys, succ, d=D, horizon=HORIZON):
    """polys: list of (n, 2) in travel order; succ: per piece the list of the pieces it continues in -> (new polys, ops, stats). ops[i] holds what happened to
    piece i: cut0 / cut1 (arc length removed at its start / end), pre / post (trunk points added before / after), with `pre_from` / `post_from` (the branches
    the trunk is the mean of, as (piece, arc lengths along it, from its joint)); moves: list of (kind, incoming or outgoing piece, branch pieces, s*, P)"""
    polys = [np.asarray(p, float)[:, :2] for p in polys]
    n = len(polys)
    pred = [[] for _ in range(n)]
    for i, vs in enumerate(succ):
        for j in vs:
            pred[j].append(i)
    ops = [dict(cut0=0.0, cut1=0.0, pre=None, post=None) for _ in range(n)]
    stats = dict(split=0, merge=0, split_moved=0, merge_moved=0, never=0, short=0, conflict=0, gap=0)
    moves = []
    length = [_arc(p)[-1] if len(p) > 1 else 0.0 for p in polys]
    for kind in ("split", "merge"):
        for i in range(n):
            if len(polys[i]) < 2:
                continue
            if kind == "split":
                bs = [j for j in succ[i] if len(polys[j]) > 1 and np.linalg.norm(polys[j][0] - polys[i][-1]) < JOIN]
                lines = [polys[j] for j in bs]
            else:
                bs = [j for j in pred[i] if len(polys[j]) > 1 and np.linalg.norm(polys[j][-1] - polys[i][0]) < JOIN]
                lines = [polys[j][::-1] for j in bs]
            if len(bs) < 2:
                continue
            stats[kind] += 1
            if set(bs) != set(succ[i] if kind == "split" else pred[i]) - {i}:      # a continuation that does not meet at the joint (a gap of the map):
                stats["gap"] += 1                                                  # moving the others would run its link backwards
                continue
            s, why = parting(lines, d, horizon)
            if s is None:
                stats[why] += 1
                continue
            cut, add, other = ("cut0", "post", "cut1") if kind == "split" else ("cut1", "pre", "cut0")
            near = "cut1" if kind == "split" else "cut0"       # the end of piece i the trunk is added to must be whole
            if any(s + ops[j][other] > length[j] - STEP or ops[j][cut] > 0 or ops[j][add] is not None for j in bs) or ops[i][add] is not None or ops[i][near] > 0:
                stats["conflict"] += 1
                continue
            trunk, t = _trunk(lines, s)
            for j in bs:
                ops[j][cut] = s
            ops[i][add] = trunk if kind == "split" else trunk[::-1]
            ops[i][add + "_from"] = (kind, bs, t if kind == "split" else t[::-1])
            stats[kind + "_moved"] += 1
            moves.append((kind, i, bs, float(s), trunk[-1].copy()))
    out = []
    for i, p in enumerate(polys):
        o = ops[i]
        if len(p) < 2 or (o["cut0"] == 0 and o["cut1"] == 0 and o["pre"] is None and o["post"] is None):
            out.append(p)
            continue
        a = _arc(p)
        lo, hi = o["cut0"], a[-1] - o["cut1"]
        keep = (a > lo + 0.5 * STEP if o["cut0"] > 0 else a >= 0) & (a < hi - 0.5 * STEP if o["cut1"] > 0 else a <= a[-1])
        o["keep"] = keep
        mid = p[keep].copy()
        # a branch starts / ends exactly at P, the shared point of the trunk; it comes back onto its lane within BLEND m (no kink)
        ends = {}
        for kind, _, bs, _, P in moves:
            if i in bs:
                ends[kind] = P
        for kind, at_cut, sign in (("split", lo, 1.0), ("merge", hi, -1.0)):
            if kind in ends:
                off = ends[kind] - _at(p, a, np.array([at_cut]))[0]
                w = np.clip(1.0 - sign * (a[keep] - at_cut) / BLEND, 0.0, 1.0)
                mid += off * w[:, None]
        q = [mid]
        if o["cut0"] > 0:
            q.insert(0, ends["split"][None])
        if o["cut1"] > 0:
            q.append(ends["merge"][None])
        if o["pre"] is not None:
            q.insert(0, o["pre"][:-1])                      # the trunk ends in the joint, which the piece holds already
        if o["post"] is not None:
            q.append(o["post"][1:])
        out.append(np.vstack(q))
    return out, ops, dict(stats, moves=moves)


def _dir(p, at_end):
    """the unit direction of a polyline at its end (at_end) or its start, over about 1 m"""
    a = _arc(p)
    v = p[-1] - _at(p, a, np.array([max(a[-1] - 1.0, 0.0)]))[0] if at_end else _at(p, a, np.array([min(1.0, a[-1])]))[0] - p[0]
    return v / max(np.linalg.norm(v), 1e-9)


def parted_polylines(gt, d=D, horizon=HORIZON):
    """a graph of polylines with edges (piece i continues in piece j), the layout of the score GT `graph_gt_<part>.pkl` -> (the same graph with the splits
    and merges moved, the counts); every other key is kept"""
    succ = [[] for _ in gt["pts"]]
    for i, j in gt.get("edges") or []:
        succ[int(i)].append(int(j))
    new, _, stats = part_pieces(gt["pts"], succ, d, horizon)
    stats.pop("moves")
    return dict(gt, pts=[np.asarray(q, np.asarray(p).dtype) for p, q in zip(gt["pts"], new)]), stats


PER_POINT = ("tier", "tier_src", "vis", "occ")


HELD = 0.75                                                # m: a piece that comes this near a stop / exit still reaches it


def _renamed(e, lines):
    """a stop / exit after a move (changed in place): the list on its own side (`in` of a stop, `out` of an exit) names the carrying piece `on`, a piece of the
    other list that no longer comes within HELD of the event is replaced by `on`; the directions follow (the carrying piece's direction at `s`).
    lines: id -> new polyline of every piece the event names"""
    on = e["on"]
    own, other = ("in", "out") if e["type"] == "stop" else ("out", "in")
    p = lines[on]
    a = _arc(p)
    s = min(max(float(e["s"]), 0.0), float(a[-1]))
    v = _at(p, a, np.array([min(s + 0.5, a[-1])]))[0] - _at(p, a, np.array([max(s - 0.5, 0.0)]))[0]
    here = v / max(np.linalg.norm(v), 1e-9)
    pos = np.asarray(e["pos"], float)[:2]
    for key in (own, other):
        old = dict(zip(e[key], np.asarray(e.get("dirs_" + key, np.zeros((len(e[key]), 2))), float).reshape(-1, 2)))
        ids = [on] if key == own else [k if k == on or (k in lines and np.linalg.norm(lines[k] - pos, axis=1).min() <= HELD) else on for k in e[key]]
        ids = list(dict.fromkeys(ids))
        e[key] = ids
        e["dirs_" + key] = np.array([here if k == on else old.get(k, here) for k in ids], np.float32).reshape(-1, 2)


def _point_segments(piece):
    """per point the index of its segment (the segments cover the points in order)"""
    k = np.zeros(len(piece["pts"]), int)
    for n, s in enumerate(piece["segments"]):
        k[s["i0"]: s["i1"] + 1] = n
    return k


def parted(g, d=D, horizon=HORIZON):
    """a lane GT graph (dict of `GtGenerator.load_lane`) -> (the graph with every split / merge at its parting point, the counts); the input is not changed.
    Pieces keep their ids, successors and kinds; the trunk's points take the segment of the first branch at the same arc length (so a suppressed connector
    stays one) and, of the per-point labels, the lowest tier, `vis` of any branch and `occ` of all"""
    pieces = g["pieces"]
    idx = {p["id"]: i for i, p in enumerate(pieces)}
    succ = [[idx[s] for s in p["succ"] if s in idx] for p in pieces]
    polys = [np.asarray(p["pts"], float) for p in pieces]
    new, ops, stats = part_pieces(polys, succ, d, horizon)
    out_pieces = [dict(p) for p in pieces]
    seg_of = [_point_segments(p) for p in pieces]
    for i, p in enumerate(pieces):
        o = ops[i]
        if "keep" not in o and o["pre"] is None and o["post"] is None:
            continue
        a = _arc(polys[i])
        keep = o.get("keep", np.ones(len(polys[i]), bool))

        def at(piece, s, from_end):
            """the point index of a branch at the arc length s from its joint"""
            arc = _arc(polys[piece])
            u = arc[-1] - s if from_end else s
            return int(np.argmin(np.abs(arc - u)))

        def block(side):
            """the labels of the points added at a side: (segment dicts per point, per-point arrays); the labels of the branch with the lowest tier (the
            ego lane is 1), `vis` of any branch, `occ` of all"""
            kind, bs, t = o[side + "_from"]
            t = t[:-1] if side == "pre" else t[1:]
            ids = [[at(b, s, kind == "merge") for b in bs] for s in t]
            segs = []
            for row in ids:                                   # the segment of a branch that places nodes there, else (all suppressed) of the first branch
                own = [pieces[b]["segments"][seg_of[b][j]] for b, j in zip(bs, row)]
                free = [s_ for s_ in own if not (s_["kind"] == "connector" and s_["in_intersection"])]
                segs.append(dict((free or own)[0]))
            arrs = {}
            for key in PER_POINT:
                if key not in p:
                    continue
                v = [[np.asarray(pieces[b][key])[j] for b, j in zip(bs, row)] for row in ids]
                if key in ("vis", "occ"):
                    u = [(max if key == "vis" else min)(r) for r in v]
                else:
                    best = [int(np.argmin([np.asarray(pieces[b]["tier"])[j] for b, j in zip(bs, row)])) if "tier" in pieces[bs[0]] else 0 for row in ids]
                    u = [r[k] for r, k in zip(v, best)]
                arrs[key] = np.array(u, np.asarray(p[key]).dtype)
            return segs, arrs

        segs = [dict(p["segments"][seg_of[i][j]]) for j in np.flatnonzero(keep)]
        arrs = {key: np.asarray(p[key])[keep] for key in PER_POINT if key in p}
        if o["cut0"] > 0:                                     # the new first point P takes the labels of the first kept point
            j = int(np.flatnonzero(keep)[0]) if keep.any() else len(polys[i]) - 1
            segs.insert(0, dict(p["segments"][seg_of[i][j]]))
            arrs = {k: np.r_[np.asarray(p[k])[j:j + 1], v] for k, v in arrs.items()}
        if o["cut1"] > 0:
            j = int(np.flatnonzero(keep)[-1]) if keep.any() else 0
            segs.append(dict(p["segments"][seg_of[i][j]]))
            arrs = {k: np.r_[v, np.asarray(p[k])[j:j + 1]] for k, v in arrs.items()}
        for side in ("pre", "post"):
            if o[side] is None:
                continue
            s2, a2 = block(side)
            segs = s2 + segs if side == "pre" else segs + s2
            arrs = {k: (np.r_[a2[k], v] if side == "pre" else np.r_[v, a2[k]]) for k, v in arrs.items()}
        q = out_pieces[i]
        q["pts"] = new[i].astype(np.asarray(p["pts"]).dtype)
        assert len(segs) == len(q["pts"]) and all(len(v) == len(q["pts"]) for v in arrs.values()), (p["id"], len(segs), len(q["pts"]))
        for k, v in arrs.items():
            q[k] = v.astype(np.asarray(p[k]).dtype)
        runs = []
        for j, s in enumerate(segs):
            key = (s["token"], s["kind"], s["in_intersection"])
            if runs and runs[-1][0] == key:
                runs[-1][2] = j
            else:
                runs.append([key, j, j])
        q["segments"] = [dict(token=k[0], kind=k[1], in_intersection=k[2], i0=i0, i1=i1) for k, i0, i1 in runs]
        q["length"] = float(_arc(new[i])[-1])
    # the events: split / merge at P with the directions there; `s` of a stop / exit follows its piece's new start, and its lists name the pieces that
    # still reach it (else the piece that carries it: the format's rule for an event inside a piece, which `node_table` reads)
    events = []
    move = {(kind, i): (bs, s, P) for kind, i, bs, s, P in stats["moves"]}
    pre_len = {i: float(_arc(o["pre"])[-1]) for i, o in enumerate(ops) if o["pre"] is not None}
    touched = {pieces[j]["id"] for (_, i), (bs, _, _) in move.items() for j in (i, *bs)}
    for e in g["events"]:
        e = dict(e)
        if e["type"] in ("split", "merge"):
            own = e["in"] if e["type"] == "split" else e["out"]
            i = idx.get(own[0]) if len(own) == 1 else None
            if i is not None and (e["type"], i) in move:
                P = move[(e["type"], i)][2]
                e["pos"] = P.astype(np.asarray(e["pos"]).dtype)
                e["dirs_in"] = np.array([_dir(new[idx[k]], True) for k in e["in"] if k in idx], np.float32).reshape(-1, 2)
                e["dirs_out"] = np.array([_dir(new[idx[k]], False) for k in e["out"] if k in idx], np.float32).reshape(-1, 2)
        elif e["type"] in ("stop", "exit") and e.get("on") in idx and "s" in e:
            g_on = e["on"]
            i = idx[g_on]
            old = _arc(polys[i])[-1]
            s0 = float(e["s"])
            if s0 < ops[i]["cut0"] - 1e-6:                     # the event lies in the part that became a split's trunk: it is on the incoming piece now
                k = next(k for (kind, k), (bs, _, _) in move.items() if kind == "split" and i in bs)
                e["on"], e["s"] = pieces[k]["id"], float(_arc(polys[k])[-1] - ops[k]["cut0"] + pre_len.get(k, 0.0) + s0)
            elif ops[i]["cut1"] > 0 and s0 > old - ops[i]["cut1"] + 1e-6:    # in a merge's trunk: on the outgoing piece
                k = next(k for (kind, k), (bs, _, _) in move.items() if kind == "merge" and i in bs)
                e["on"], e["s"] = pieces[k]["id"], float(pre_len[k] - (old - s0))
            else:
                e["s"] = float(s0 - ops[i]["cut0"] + pre_len.get(i, 0.0))
            if touched.intersection([*e["in"], *e["out"], g_on]):
                _renamed(e, {k: new[idx[k]] for k in {*e["in"], *e["out"], e["on"]} if k in idx})
        events.append(e)
    stats = {k: v for k, v in stats.items() if k != "moves"}
    return dict(g, pieces=out_pieces, events=events), stats


SPLITS = ("joint", "parting")                              # where a split / merge of the GT lies: the map's joint (as stored) or the parting point


def score_gt_path(folder, part, splits="joint"):
    """the file of the score GT of a part ("train" | "val"): `graph_gt_<part>.pkl` of the feature set, or its parted copy"""
    if splits not in SPLITS:
        raise LaneError(f"gt splits {splits!r}: one of {SPLITS}")
    return os.path.join(folder, f"graph_gt_{part}.pkl" if splits == "joint" else f"graph_gt_{part}_parting.pkl")


def write_score_gt(folder, part, rows=None, d=D, horizon=HORIZON):
    """the parted copy of the score GT of a part beside it (atomically) -> the counts, summed over the frames; the original is only read. rows: the rows to
    move, every other row of the copy is None (the part "val" holds the TEST rows too: it is refused without the rows of VAL, and no TEST row is touched);
    None: every row (TRAIN)"""
    if part != "train" and rows is None:
        raise LaneError(f"the part {part} holds holdout rows: name the rows to move")
    with open(score_gt_path(folder, part), "rb") as fh:
        gts = pickle.load(fh)
    want = range(len(gts)) if rows is None else sorted(int(r) for r in rows)
    out, total = [None] * len(gts), {}
    for r in want:
        out[r], st = parted_polylines(gts[r], d, horizon)
        for k, v in st.items():
            total[k] = total.get(k, 0) + v
    path = score_gt_path(folder, part, "parting")
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    os.replace(path + ".tmp", path)
    return dict(total, frames=len(want), d=d, horizon=horizon, file=path)


def main(argv=None):
    from lane_center.training import bflc_paths as BP
    ap = argparse.ArgumentParser(description="write the parted copy of the score GT (D188) beside the stored one: every TRAIN row, or the VAL rows of data/splits.json")
    ap.add_argument("part", choices=("train", "val"))
    part = ap.parse_args(argv).part
    rows = None
    if part == "val":
        with open(os.path.join(BP.ROOT, "data", "splits.json"), encoding="utf-8") as fh:
            rows = json.load(fh)["val"]
    print(json.dumps(write_score_gt(BP.B123, part, rows)))


if __name__ == "__main__":
    main()
