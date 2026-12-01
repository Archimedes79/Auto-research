"""The parted lane GT: a split or a merge lies where two of its branches are first D = 0.5 m apart, not at the joint of the map's lane and its connectors.
Derived from a stored lane graph (`lane_gt.py`), whose lines it keeps but for a short blend beside the moved point.

    from GtGenerator import lane_parting
    g2, stats = lane_parting.parted(g)                    # a lane graph (`lane_gt.load`) -> the same graph with the split / merge points moved
    graph2, stats = lane_parting.parted_polylines(graph)  # the layout of the score graph: "pts" polylines, "edges" [(i, j)]
    lane_parting.generate(rig="lane_center")              # stored lane graphs -> <store root>/lane_parted/<signature>/<token>.pkl.gz
    g2 = lane_parting.load(token)                         # the stored one

HOW. For a split (a piece with two or more successors that start at its end) the branches are walked from the joint; s* is the first arc length at which a point
of one branch lies more than D from another branch. The trunk (the point-wise mean of the branches on [0, s*]) is appended to the incoming piece, every branch
now starts at its end P, and the split event moves to P. NO KINK: a branch leaves P in the trunk's direction and returns to its own lane within BLEND = 6 m (a
cubic blend of its offset and of the direction, zero with zero slope where it is back); a piece shorter than that returns by its other end. A merge is the
mirror image: the trunk is prepended to the outgoing piece. With three or more branches the first parting counts. Left as they are, and counted in `stats`:
branches that do not part within HORIZON m ("never"), a branch whose first piece ends before s* ("short") or has less than MIN_REST = 3 m left beyond it
("stub": no room to come back without a kink), a joint one continuation of which does not meet it ("gap", a gap of the map), a branch that also continues
from another piece (a merge: into another) ("shared"). The result does not depend on the order of the pieces: all splits are judged before all merges, and
a split and a merge, or two splits one after the other, move on the same piece when it has the room. A trunk point takes the segment of a branch that places
nodes there, else (all suppressed) of the first branch, and the labels of the branches (the lowest tier, `vis` of any, `occ` of all); the moved events get
`tier` / `vis` and the graph its `tier_info` lengths as the lane GT computes them. Stop and exit events keep their place; they then lie inside a piece (the
lane format allows it) and name the pieces that still reach them. A `cross` event is not moved.

NOT CHANGED: pieces keep their ids, successors and kinds; frame, window, areas, painted lines and the roads are those of the lane graph.

The product is derived and not hashed: PART_VERSION names it, beside the signature of the lane GT it was made from. Bump it when `parted` gives other output
(the selftest pins the cases: lane_parting_selftest.py).
"""
import gzip
import json
import multiprocessing as mp
import os
import pickle
import time

import numpy as np

PART_VERSION = "4"                      # "1", "2": the Spurmitte problem's first form of 2026-12-01 (a kink at P), never a store of this folder; "3": judged
                                        # splits by the order of the pieces and bent short branches (code review of 2026-12-01)
D, HORIZON, STEP, SAMPLE = 0.5, 30.0, 0.5, 0.25          # the parting distance (m), the search length, the spacing of the trunk's points, of the search
BLEND = 6.0                                              # m of a branch beyond the cut over which it returns from P (and from the trunk's direction) onto its lane
JOIN = 1.0                                               # a successor belongs to the joint when it starts within JOIN m of the end
MIN_REST = 3.0                                           # m a branch's piece must keep beyond the point (its blend back onto the lane)
HELD = 0.75                                              # m: a piece that comes this near a stop / exit still reaches it
PER_POINT = ("tier", "tier_src", "vis", "occ")


def _arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def _at(p, s, t):
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], -1)


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


# ------------------------------------------------------------------------------------------------------------------------------ where branches part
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


def _blend(s, line, arc, at_cut, sign, length, P, toward):
    """what is added to the points of a branch at the arc lengths `s` so that it leaves P in the trunk's direction: offset and direction at the cut fade to
    nothing, with zero slope, over `length` m of the lane (sign +1: the cut is the branch's start, -1: its end; `toward` = the trunk's unit direction at P, away
    from the joint; `line`, `arc` = the lane as it is)"""
    here, ahead, back = _at(line, arc, np.array([at_cut, at_cut + sign * SAMPLE, at_cut - sign * SAMPLE]))
    off, turn = P - here, toward - _unit(ahead - back)
    u = np.clip(sign * (s - at_cut) / length, 0.0, 1.0)[:, None]
    return off * ((1.0 - u) ** 2 * (1.0 + 2.0 * u)) + turn * (length * u * (1.0 - u) ** 2)


def part_pieces(polys, succ, d=D, horizon=HORIZON):
    """polys: list of (n, 2) in travel order; succ: per piece the list of the pieces it continues in -> (new polys, ops, stats). ops[i] holds what happened to
    piece i: cut0 / cut1 (arc length removed at its start / end), pre / post (trunk points added before / after), with `pre_from` / `post_from` (the branches
    the trunk is the mean of, as (piece, arc lengths along it, from its joint)); stats["moves"]: list of (kind, incoming or outgoing piece, branch pieces, s*, P)"""
    polys = [np.asarray(p, float)[:, :2] for p in polys]
    n = len(polys)
    pred = [[] for _ in range(n)]
    for i, vs in enumerate(succ):
        for j in vs:
            pred[j].append(i)
    ops = [dict(cut0=0.0, cut1=0.0, pre=None, post=None) for _ in range(n)]
    stats = dict(split=0, merge=0, split_moved=0, merge_moved=0, never=0, short=0, stub=0, gap=0, shared=0)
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
            if any(set(pred[j] if kind == "split" else succ[j]) != {i} for j in bs):   # moving it would pull the branch off its other neighbour
                stats["shared"] += 1
                continue
            s, why = parting(lines, d, horizon)
            if s is None:
                stats[why] += 1
                continue
            cut, add, other = ("cut0", "post", "cut1") if kind == "split" else ("cut1", "pre", "cut0")
            if any(s + ops[j][other] > length[j] - MIN_REST for j in bs):              # (`other` is set only for a merge, after every split)
                stats["stub"] += 1
                continue
            trunk, t = _trunk(lines, s)
            for j in bs:
                ops[j][cut] = s
            ops[i][add] = trunk if kind == "split" else trunk[::-1]
            ops[i][add + "_from"] = (kind, bs, t if kind == "split" else t[::-1])
            stats[kind + "_moved"] += 1
            moves.append((kind, i, bs, float(s), trunk[-1].copy(), _unit(trunk[-1] - trunk[-2])))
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
        # a branch starts / ends exactly at P, the shared point of the trunk, in the trunk's direction; it is back on its lane within BLEND m (or by its other end)
        ends = {}
        for kind, _, bs, _, P, toward in moves:
            if i in bs:
                ends[kind] = (P, toward)
        for kind, at_cut, sign in (("split", lo, 1.0), ("merge", hi, -1.0)):
            if kind in ends:
                mid += _blend(a[keep], p, a, at_cut, sign, min(BLEND, hi - lo), *ends[kind])
        q = [mid]
        if o["cut0"] > 0:
            q.insert(0, ends["split"][0][None])
        if o["cut1"] > 0:
            q.append(ends["merge"][0][None])
        if o["pre"] is not None:
            q.insert(0, o["pre"][:-1])                      # the trunk ends in the joint, which the piece holds already
        if o["post"] is not None:
            q.append(o["post"][1:])
        out.append(np.vstack(q))
    return out, ops, dict(stats, moves=[m[:5] for m in moves])


def parted_polylines(graph, d=D, horizon=HORIZON):
    """a graph of polylines with edges (piece i continues in piece j), the layout of the score graph -> (the same graph with the splits and merges moved, the
    counts); every other key is kept"""
    succ = [[] for _ in graph["pts"]]
    for i, j in graph.get("edges") or []:
        succ[int(i)].append(int(j))
    new, _, stats = part_pieces(graph["pts"], succ, d, horizon)
    stats.pop("moves")
    return dict(graph, pts=[np.asarray(q, np.asarray(p).dtype) for p, q in zip(graph["pts"], new)]), stats


# ------------------------------------------------------------------------------------------------------------------------------ a lane graph
def _dir(p, at_end):
    """the unit direction of a polyline at its end (at_end) or its start, over about 1 m"""
    a = _arc(p)
    return _unit(p[-1] - _at(p, a, np.array([max(a[-1] - 1.0, 0.0)]))[0] if at_end else _at(p, a, np.array([min(1.0, a[-1])]))[0] - p[0])


def _renamed(e, lines):
    """a stop / exit after a move (changed in place): the list on its own side (`in` of a stop, `out` of an exit) names the carrying piece `on`, a piece of the
    other list that no longer comes within HELD of the event is replaced by `on`; the directions follow (the carrying piece's direction at `s`).
    lines: id -> new polyline of every piece the event names"""
    on = e["on"]
    own, other = ("in", "out") if e["type"] == "stop" else ("out", "in")
    p = lines[on]
    a = _arc(p)
    s = min(max(float(e["s"]), 0.0), float(a[-1]))
    here = _unit(_at(p, a, np.array([min(s + 0.5, a[-1])]))[0] - _at(p, a, np.array([max(s - 0.5, 0.0)]))[0])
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
    """a lane graph (`lane_gt.load`) -> (the graph with every split / merge at its parting point, the counts); the input is not changed. Pieces keep their ids,
    successors and kinds; the trunk's points take the segment of the first branch at the same arc length (so a suppressed connector stays one) and, of the
    per-point labels, the lowest tier, `vis` of any branch and `occ` of all"""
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
    # still reach it (else the piece that carries it: the format's rule for an event inside a piece)
    events, moved_events = [], []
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
                moved_events.append(e)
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
    return _relabelled(dict(g, pieces=out_pieces, events=events), {id(e) for e in moved_events}), stats


def _relabelled(g, moved):
    """`tier` / `vis` of the moved events and the lengths of `tier_info`, as `lane_tiers` computes them from the pieces (changed in place) -> g"""
    by_id = {p["id"]: p for p in g["pieces"]}
    for e in g["events"]:
        if id(e) not in moved or "tier" not in e:
            continue
        best = (3, False)
        for k in [*e["in"], *e["out"]]:
            q = by_id.get(k)
            if q is None or "tier" not in q or not len(q["pts"]):
                continue
            gap = np.linalg.norm(np.asarray(q["pts"], float) - np.asarray(e["pos"], float)[:2], axis=1)
            j = int(gap.argmin())
            if gap[j] <= 3.0 and (int(q["tier"][j]), not bool(q["vis"][j])) < (best[0], not best[1]):
                best = (int(q["tier"][j]), bool(q["vis"][j]))
        e["tier"], e["vis"] = best
    if "tier_info" in g and all("tier" in p for p in g["pieces"]):
        count = lambda t, seen: float(sum(STEP * ((p["tier"] == t) & (p["vis"] if seen else True)).sum() for p in g["pieces"]))   # noqa: E731
        g["tier_info"] = dict(g["tier_info"], length_m={t: count(t, False) for t in (1, 2, 3)}, visible_m={t: count(t, True) for t in (1, 2, 3)})
    return g


# ------------------------------------------------------------------------------------------------------------------------------ the store
def signature(rig="lane_center"):
    """"<lane signature>-p<PART_VERSION>": the name of the store and what a record carries"""
    from . import lane_gt
    return f"{lane_gt.signature(rig=rig)}-p{PART_VERSION}"


def store_dir(rig="lane_center", data=None):
    """<store root>/lane_parted/<signature>"""
    from . import where
    return os.path.join(os.path.expanduser(data) if data else where.root(), "lane_parted", signature(rig))


def _made(g, rig):
    out, stats = parted(g)
    out.update(lane_signature=g.get("signature"), signature=signature(rig), parting=dict(stats, d=D, horizon=HORIZON, blend=BLEND))
    return out


def load(token, rig="lane_center", data=None):
    """the stored parted lane graph of a keyframe -> the dict of a lane graph, with `signature` (this store), `lane_signature` and `parting` (the counts and
    the distances). FileNotFoundError names the command that makes it"""
    path = os.path.join(store_dir(rig, data), token + ".pkl.gz")
    try:
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"no parted lane GT {path}: make it with `python -m GtGenerator generate-parted --rig {rig}` (from the stored lane GT)") from None


def held(rig="lane_center", data=None):
    """the tokens with a stored parted lane graph: a set, by file name"""
    from . import store
    return store.names(store_dir(rig, data), ".pkl.gz")


def _one(job):
    token, lane_root, rig, folder = job
    from . import lane_gt
    out = _made(lane_gt.load(token, data=lane_root, rig=rig), rig)
    tmp = os.path.join(folder, f"{token}.pkl.gz.{os.getpid()}.tmp")
    with gzip.open(tmp, "wb", compresslevel=3) as f:
        pickle.dump(out, f, protocol=4)
    os.replace(tmp, os.path.join(folder, token + ".pkl.gz"))
    return out["parting"]


def generate(rig="lane_center", data=None, tokens=None, workers=1, force=False, verbose=True):
    """the parted form of every stored lane graph of `rig` (or of `tokens`) below <data>/lane_parted; keyframes already there are kept unless `force`
    -> dict(out, signature, keyframes, made, complete: every stored lane graph has its parted form, counts: the sums over the keyframes made now)"""
    from . import lane_gt, store, where
    root = os.path.expanduser(data) if data else where.root()
    lane_root = os.path.join(root, "lane")
    stored = lane_gt.held(os.path.join(lane_root, lane_gt.signature(rig=rig)))
    if not stored:
        raise ValueError(f"no stored lane GT of the rig {rig} below {lane_root}: make it first with `generate-lane --rig {rig}`")
    want = set(stored) if tokens is None else set(tokens)
    if want - set(stored):
        raise ValueError(f"{len(want - set(stored))} of the asked keyframes have no stored lane GT, e.g. {sorted(want - set(stored))[:3]}")
    folder = store_dir(rig, root)
    os.makedirs(folder, exist_ok=True)
    todo = sorted(want if force else want - store.names(folder, ".pkl.gz", nonempty=True))
    jobs = [(t, lane_root, rig, folder) for t in todo]
    t0, counts = time.time(), {}
    pool = mp.get_context("spawn").Pool(workers) if workers > 1 and len(jobs) > 1 else None
    try:
        for k, st in enumerate(pool.imap_unordered(_one, jobs, chunksize=8) if pool else map(_one, jobs)):
            for name in ("split", "merge", "split_moved", "merge_moved", "never", "short", "stub", "gap", "shared"):
                counts[name] = counts.get(name, 0) + st[name]
            if verbose and (k + 1) % 2000 == 0:
                print(f"  parted lane GT: {k + 1} of {len(jobs)} keyframes, {time.time() - t0:.0f} s", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    have = store.names(folder, ".pkl.gz", nonempty=True)
    index = dict(rig=rig, part_version=PART_VERSION, lane_signature=lane_gt.signature(rig=rig), d=D, horizon=HORIZON, blend=BLEND, keyframes=len(have),
                 complete=set(stored) <= have)
    with open(os.path.join(folder, "index.json.tmp"), "w") as f:
        json.dump(index, f, indent=1)
    os.replace(os.path.join(folder, "index.json.tmp"), os.path.join(folder, "index.json"))
    return dict(out=folder, signature=signature(rig), keyframes=len(have), made=len(jobs), complete=index["complete"], counts=counts)
