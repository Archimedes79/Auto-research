"""E491, a diagnostic (no record): why the score's true junctions are missed, where they lie (inside a crossing, at its edge, on the open road), whether the
cameras see the ground there, whether painted lines run along their arms, and what the network had near them; the hits beside them as the reference. VAL,
a stored run's live dump, CPU only. Nothing is tuned and VAL is read: no number here is a result.

    research py lane_center <this file> <out dir> <run> [--frames N]

The junction points are the scorer's (`lane_task.measures`: the points of the 1 m point graph of the score graph with three or more neighbours, inside the
box, matched one to one within 3 m), as in E490's diagnostic (`E490_open_end_layer/diagnostic/junction_causes4.py`, whose functions are copied here); the
script stops when a frame's counts differ from `qgraph_eval.graph_counts`. Per true junction:
  cause    (a missed one) displaced: a delivered junction 3 - 10 m away, paired one to one | shared: a delivered junction within 3 m is matched to another
           true one | else by how many of its arms (10 m each way along the score graph) the delivered graph covers within 1 m on 70 % of their points:
           arms_covered | one_arm_missing | more_arms_missing
  kind     split | merge | cross, by the score graph's degrees
  place    inside: the point lies in an intersection polygon of the lane GT (`areas["intersection"]`, the map's) | edge: within 3 m of one | road
  event    the lane GT's events within 3 m: entry_exit (a stop or an exit: the way into or out of a crossing) | split_merge | none
  arms     its arms and how many of them are connector pieces of the score graph (ways through a crossing); the node table the network learns from has no
           node on a connector inside a crossing (`GtGenerator/sparse_gt.py`, "suppression"), so such an arm is a long link in training
  seen     the lane GT's `vis` (DEMANDED: a camera sees the ground point, or it lies within 8 m of the car, and no annotated box hides it), `occ` (in
           view, hidden by a box) and neither (outside every view): at the junction (the lane GT's points within 3 m) and along the arms (each arm
           point's nearest lane GT point within 1 m)
  painted  the map's painted dividers (`lines` lane_divider and road_divider, taken every 0.5 m): the share of the arm points with a divider within 2.5 m
           (a lane centre lies about 1.75 m from its divider), the arms painted along at least half their points, the painted AND seen share; the
           drivable area's boundary within 3 m beside it (`curb`)
  network  the nearest kept node and the nearest valid token (distance), the node head's flag of the junction's side (split / merge; the largest over the
           kept nodes and over the valid tokens within 3 m); at the kept node nearest the junction (within 3 m): its delivered links on the junction's
           side (a split: leaving it, a merge: reaching it), its best candidate there that is not delivered (the dump keeps candidates of p >= 0.05), the
           candidate's class (long: chord > 8 m) and whether its far node lies on an arm the delivered graph does not cover
  paint    split by arm: the connector arms (through a crossing) and the lane arms
  label    the node table the network learns from (`qtargets.node_table`, the champion's form): its node nearest the junction (within 3 m), how many of its
           links are on the junction's side and how many of those are long, its split / merge flag, its DEMANDED bit
  ego      the distance from the car (the lane frame's origin)
  disp     (a displaced one) where its delivered junction lies: along the flow (+ = downstream; the incoming arm's direction at a split, the outgoing
           arm's at a merge) and across it, in m
Out: <out dir>/<run>[_n<N>].json (counts, shares per group, recall per place / event / seen / painted / distance) and _rows.pkl (one row per junction)."""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import shapely
from scipy.spatial import cKDTree

import GtGenerator
from lane_center.evaluation import adapter as AD
from lane_center.evaluation import lane_dump as DU
from lane_center.evaluation import qgraph_eval as QE
from lane_center.evaluation.lane_task import measures as MS
from lane_center.evaluation.lane_task.geometry import LaneGraph
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

J_TOL, FAR, ARM, NEAR, ARM_ON = 3.0, 10.0, 10.0, 1.0, 40.0
PAINT, CURB, EDGE, SEEN_AT = 2.5, 3.0, 3.0, 3.0
EVENTS = {"stop": "entry_exit", "exit": "entry_exit", "split": "split_merge", "merge": "split_merge"}


# ------------------------------------------------------------------------------------------------------------------ graphs (as junction_causes4.py)
def adj_of(n, ed):
    succ, pred = [[] for _ in range(n)], [[] for _ in range(n)]
    for a, b in (np.unique(ed, axis=0) if len(ed) else ()):
        succ[int(a)].append(int(b))
        pred[int(b)].append(int(a))
    return succ, pred


def junction_ids(xy, ed, box=None):
    """the scorer's junction points (`measures._junctions`, then its box) as point ids, in its order"""
    if not len(ed):
        return np.zeros(0, int)
    e = np.unique(np.vstack([ed, ed[:, ::-1]]), axis=0)
    ids = np.flatnonzero(np.bincount(e[:, 0], minlength=len(xy)) >= 3)
    if box is None or not len(ids):
        return ids
    u0, u1, v0, v1 = box
    p = xy[ids]
    return ids[(p[:, 0] >= u0) & (p[:, 0] <= u1) & (p[:, 1] >= v0) & (p[:, 1] <= v1)]


def kind_of(succ, pred, j):
    o, i = len(succ[j]), len(pred[j])
    return "cross" if o >= 2 and i >= 2 else "split" if o >= 2 else "merge" if i >= 2 else "other"


def reach(xy, adj, a, length):
    """point -> shortest length from a along adj, up to `length`"""
    best, stack = {a: 0.0}, [a]
    while stack:
        i = stack.pop()
        for k in adj[i]:
            s = best[i] + float(np.linalg.norm(xy[k] - xy[i]))
            if s <= length and s < best.get(k, np.inf):
                best[k] = s
                stack.append(k)
    return best


def counts(pred, frame):
    with QT.lattice(AD.LATTICE):
        graph, _ = QE.readout(pred, 0.5, 0.5)
        return graph, QE.graph_counts(graph, frame, lean=True)


def dense_line(pts, step=0.5):
    """a polyline taken every `step` m"""
    p = np.asarray(pts, float).reshape(-1, 2)
    if len(p) < 2:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    t = np.arange(0.0, s[-1] + 1e-9, step)
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


def tree_of(lines):
    pts = [dense_line(l["pts"]) for l in lines if len(l["pts"]) >= 1]
    pts = np.concatenate(pts) if pts else np.zeros((0, 2))
    return cKDTree(pts) if len(pts) else None


def near(tree, xy, r):
    """bool per point: a point of the tree within r m"""
    if tree is None or not len(xy):
        return np.zeros(len(xy), bool)
    return tree.query(xy)[0] <= r


# ------------------------------------------------------------------------------------------------------------------ one frame
def analyse(tok, f, v, frame, D, box):
    dv = RO.decode_variant(f, v, D.link_thr, D.keep_thr, D.none_gate, D.link_thr_long)
    pred = RO.frame_prediction(tok, dv, "rec", D.keep_thr)
    graph, base = counts(pred, frame)
    px, pe = graph.point_graph(1.0)
    gtg = LaneGraph.of({"pts": frame.gt["pts"], "edges": frame.gt.get("edges")})
    gx, ge = gtg.point_graph(1.0)
    jp, jg = junction_ids(px, pe, box), junction_ids(gx, ge, box)
    pairs = MS.match_1to1(px[jp], gx[jg], J_TOL)
    if not np.array_equal(base["lane"]["junc"], [len(jp), len(jg), len(pairs)]):
        raise SystemExit(f"frame {frame.token}: junction counts {len(jp), len(jg), len(pairs)} are not the scorer's {base['lane']['junc']}")
    gsucc, gpred = adj_of(len(gx), ge)
    pd = graph.dense(0.25).xy
    gdense = gtg.dense(0.25)
    gline = np.asarray(gdense.line, int)
    gltree = cKDTree(gdense.xy) if len(gdense.xy) else None
    kinds = list(frame.gt["kind"])
    ptree = cKDTree(pd) if len(pd) else None
    tp_g = set(pairs[:, 1].tolist())
    tp_p = set(pairs[:, 0].tolist())
    fp = [n for n in range(len(jp)) if n not in tp_p]
    fn = [m for m in range(len(jg)) if m not in tp_g]
    far = MS.match_1to1(px[jp[fp]], gx[jg[fn]], FAR) if fp and fn else np.zeros((0, 2), int)
    dis_g = {fn[b]: fp[a] for a, b in far}
    dtree = cKDTree(px[jp]) if len(jp) else None

    # the lane GT of the frame: its points with vis / occ, its crossings, events and painted lines
    g = GtGenerator.load_lane(frame.token)
    lpts = np.concatenate([np.asarray(p["pts"], float) for p in g["pieces"]]) if g["pieces"] else np.zeros((0, 2))
    lvis = np.concatenate([np.asarray(p["vis"], bool) for p in g["pieces"]]) if g["pieces"] else np.zeros(0, bool)
    locc = np.concatenate([np.asarray(p["occ"], bool) for p in g["pieces"]]) if g["pieces"] else np.zeros(0, bool)
    ltree = cKDTree(lpts) if len(lpts) else None
    areas = [shapely.Polygon(a["exterior"], a.get("holes") or None) for a in g["areas"].get("intersection", []) if len(a["exterior"]) >= 3]
    ev = [(np.asarray(e["pos"], float), e["type"]) for e in g["events"] if e["type"] in EVENTS]
    paint = tree_of(g["lines"].get("lane_divider", []) + g["lines"].get("road_divider", []))
    curb = tree_of(g["lines"].get("boundary", []))
    nt = QT.node_table(g)                                                     # the labels the network learns from (the champion's form: map intersections, marker_dist 0)
    npos = np.asarray(nt["pos"], float).reshape(-1, 2)
    ntree = cKDTree(npos) if len(npos) else None
    n_out, n_in = np.bincount(nt["src"], minlength=len(npos)), np.bincount(nt["dst"], minlength=len(npos))
    nlong = np.asarray(nt["long"], bool)

    # the network near a junction: kept nodes (the prediction), valid tokens, the candidates of the dump
    nd = pred["nodes"]
    pos, flags = np.asarray(nd["pos"], float).reshape(-1, 2), np.asarray(nd["flags"], float)
    ktree = cKDTree(pos) if len(pos) else None
    valid = np.asarray(tok["valid"], bool)
    tpos, tflag = np.asarray(tok["pos"], float)[valid], np.asarray(tok["flags_p"], float)[valid]
    ttree = cKDTree(tpos) if len(tpos) else None
    idx = np.flatnonzero(dv["keep"])                                          # kept node -> token index of the dump
    new = np.full(len(dv["keep"]), -1)
    new[idx] = np.arange(len(idx))
    lk = pred["links"]
    src, dst = np.asarray(lk["src"]).astype(int), np.asarray(lk["dst"]).astype(int)
    delivered = set(zip(src.tolist(), dst.tolist()))
    cs, cd, cp, cl = (np.asarray(f["cand"][k]) for k in ("src", "dst", "p", "long"))
    cs, cd = new[cs.astype(int)], new[cd.astype(int)]
    ok = (cs >= 0) & (cd >= 0)
    cs, cd, cp, cl = cs[ok], cd[ok], cp[ok].astype(float), cl[ok].astype(bool)

    rows = []
    for m, gi in enumerate(jg):
        gi = int(gi)
        xy = gx[gi]
        kind = kind_of(gsucc, gpred, gi)
        row = dict(k=frame.k, xy=xy.tolist(), kind=kind, hit=m in tp_g, ego=float(np.linalg.norm(xy)))
        # cause
        arms_cov, arm_rows, open_arms = [], [], []
        for side, adj in (("out", gsucc), ("in", gpred)):
            for a in adj[gi]:
                ids = np.fromiter(reach(gx, adj, a, ARM).keys(), int)
                if len(ids) < 3:
                    continue
                apts = gx[ids]
                cov = ptree is not None and float((ptree.query(apts)[0] <= NEAR).mean()) >= 0.7
                line = gline[gltree.query(apts)[1]] if gltree is not None else np.zeros(len(apts), int)
                if not cov:                                                 # the arm and its way on, up to 40 m: where a long link across a crossing ends
                    on_ids = np.fromiter(reach(gx, adj, a, ARM_ON).keys(), int)
                    open_arms.append((side, gx[on_ids], set(line.tolist())))
                conn = float(np.mean([kinds[int(l)] == "connector" for l in line]))
                if ltree is not None:
                    d, j = ltree.query(apts)
                    on = d <= NEAR
                    sv, so = float((lvis[j] & on).mean()), float((locc[j] & on).mean())
                else:
                    on, sv, so = np.zeros(len(apts), bool), 0.0, 0.0
                pn = near(paint, apts, PAINT)
                arm_rows.append(dict(side=side, covered=cov, connector=conn >= 0.5, seen=sv, hidden=so, painted=float(pn.mean()),
                                     painted_seen=float((pn & on & (lvis[j] if ltree is not None else False)).mean()) if ltree is not None else 0.0,
                                     curb=float(near(curb, apts, CURB).mean())))
                arms_cov.append(cov)
        row["arms"] = arm_rows
        row["n_arms"], row["connector_arms"] = len(arm_rows), sum(a["connector"] for a in arm_rows)
        row["painted_arms"] = sum(a["painted"] >= 0.5 for a in arm_rows)
        for key in ("seen", "hidden", "painted", "painted_seen", "curb"):
            row["arms_" + key] = float(np.mean([a[key] for a in arm_rows])) if arm_rows else float("nan")
        for name, test in (("conn", True), ("lane", False)):
            x = [a["painted"] for a in arm_rows if a["connector"] == test]
            row[name + "_arms_painted"] = float(np.mean(x)) if x else float("nan")
        row["open_arms"] = len(open_arms)
        row["open_connector_arms"] = sum(any(kinds[int(l)] == "connector" for l in ls) for _, _, ls in open_arms)
        if not row["hit"]:
            miss = arms_cov.count(False)
            close = dtree is not None and float(dtree.query(xy)[0]) <= J_TOL
            row["cause"] = "displaced" if m in dis_g else "shared" if close else ("arms_covered", "one_arm_missing", "more_arms_missing")[min(miss, 2)]
            if m in dis_g:
                # where the delivered junction lies: along the flow at the junction (+ = downstream, the direction of travel; the flow is the
                # incoming arm's direction at a split, the outgoing one's at a merge) and across it
                dxy = px[jp[dis_g[m]]] - xy
                nb = None
                if kind == "split" and gpred[gi]:
                    nb = gx[gi] - gx[gpred[gi][0]]
                elif kind == "merge" and gsucc[gi]:
                    nb = gx[gsucc[gi][0]] - gx[gi]
                if nb is not None and np.linalg.norm(nb) > 1e-6:
                    u = nb / np.linalg.norm(nb)
                    row["disp_along"], row["disp_across"] = float(dxy @ u), float(abs(dxy @ np.array([-u[1], u[0]])))
        # place and event
        P = shapely.Point(float(xy[0]), float(xy[1]))
        dist_area = min((a.distance(P) for a in areas), default=np.inf)
        row["place"] = "inside" if dist_area == 0.0 else "edge" if dist_area <= EDGE else "road"
        row["area_d"] = float(dist_area)
        evd = sorted((float(np.linalg.norm(p - xy)), t) for p, t in ev)
        types = {EVENTS[t] for d, t in evd if d <= J_TOL}
        row["event"] = "entry_exit" if "entry_exit" in types else "split_merge" if "split_merge" in types else "none"
        row["event_type"], row["event_d"] = (evd[0][1], evd[0][0]) if evd else ("none", float("inf"))
        # seen at the junction
        if ltree is not None:
            at = ltree.query_ball_point(xy, SEEN_AT)
            row["seen_at"] = float(lvis[at].mean()) if at else float("nan")
            row["hidden_at"] = float(locc[at].mean()) if at else float("nan")
            row["outside_at"] = float((~lvis[at] & ~locc[at]).mean()) if at else float("nan")
        row["paint_at"] = float(paint.query(xy)[0]) if paint is not None else float("inf")
        # the label: the node of the node table nearest the junction (within 3 m), its links on the junction's side, how many of them are long
        if ntree is not None and kind in ("split", "merge") and ntree.query(xy)[0] <= J_TOL:
            d, t = ntree.query(xy)
            l = np.flatnonzero((np.asarray(nt["src"]) == t) if kind == "split" else (np.asarray(nt["dst"]) == t))
            row["label_d"], row["label_side"], row["label_side_long"] = float(d), int(len(l)), int(nlong[l].sum())
            row["label_flag"] = bool(np.asarray(nt["flags"])[t, QT.FI[kind]])
            row["label_vis"] = bool(np.asarray(nt["vis"])[t])
        else:
            row["label_d"], row["label_side"], row["label_side_long"], row["label_flag"], row["label_vis"] = float("inf"), 0, 0, False, False
        # the network
        cols = [QT.FI["split"]] * (kind != "merge") + [QT.FI["merge"]] * (kind != "split")
        row["node_d"] = float(ktree.query(xy)[0]) if ktree is not None else float("inf")
        row["tok_d"] = float(ttree.query(xy)[0]) if ttree is not None else float("inf")
        kn = ktree.query_ball_point(xy, J_TOL) if ktree is not None else []
        tn = ttree.query_ball_point(xy, J_TOL) if ttree is not None else []
        row["flag_node"] = float(flags[kn][:, cols].max()) if kn else 0.0
        row["flag_tok"] = float(tflag[tn][:, cols].max()) if tn else 0.0
        if kn and kind in ("split", "merge"):
            # at the kept node nearest the junction (within 3 m): its delivered links on the junction's side (a split: those that leave it, a merge: those
            # that reach it) and its candidates there that are not delivered: the best one, its class, and whether its far node lies on an arm the
            # delivered graph does not cover (within 1.5 m of the arm's points, or on the score graph piece the arm runs on)
            t = int(min(kn, key=lambda n: float(np.linalg.norm(pos[n] - xy))))
            sel = np.flatnonzero((cs == t) if kind == "split" else (cd == t))
            far_of = cd if kind == "split" else cs
            dl = [((int(cs[i]), int(cd[i])) in delivered) for i in sel]
            row["side_delivered"] = int(sum(dl))
            und = [i for i, d in zip(sel, dl) if not d]
            row["side_undelivered"] = len(und)
            if und:
                b = max(und, key=lambda i: cp[i])
                row["best_undel_p"], row["best_undel_long"] = float(cp[b]), bool(cl[b])
                fp_xy = pos[int(far_of[b])]
                on = False
                for _, apts, _ in open_arms:
                    on |= float(np.linalg.norm(apts - fp_xy, axis=1).min()) <= 1.5
                row["best_undel_on_open_arm"] = bool(on) if open_arms else None
            else:
                row["best_undel_p"], row["best_undel_long"], row["best_undel_on_open_arm"] = 0.0, None, None
        rows.append(row)
    return dict(base=base, rows=rows)


# ------------------------------------------------------------------------------------------------------------------ the tables
def share(rows, test):
    return float(np.mean([bool(test(r)) for r in rows])) if rows else float("nan")


def mean(rows, key):
    x = [r[key] for r in rows if key in r and np.isfinite(r[key])]
    return float(np.mean(x)) if x else float("nan")


def profile(rows):
    """the shares of a group of junctions"""
    return dict(
        n=len(rows),
        kind={k: share(rows, lambda r: r["kind"] == k) for k in ("split", "merge", "cross")},
        place={k: share(rows, lambda r: r["place"] == k) for k in ("inside", "edge", "road")},
        event={k: share(rows, lambda r: r["event"] == k) for k in ("entry_exit", "split_merge", "none")},
        nearest_event_within_3m={k: share(rows, lambda r: r["event_type"] == k and r["event_d"] <= J_TOL) for k in EVENTS},
        area_d_median=float(np.median([min(r["area_d"], 99.0) for r in rows])) if rows else float("nan"),
        any_connector_arm=share(rows, lambda r: r["connector_arms"] >= 1),
        conn_arms_painted=mean(rows, "conn_arms_painted"), lane_arms_painted=mean(rows, "lane_arms_painted"),
        open_arms_mean=mean(rows, "open_arms"), open_connector_arm=share(rows, lambda r: r["open_connector_arms"] >= 1),
        side=side_table([r for r in rows if "side_delivered" in r]),
        seen_at=mean(rows, "seen_at"), hidden_at=mean(rows, "hidden_at"), outside_at=mean(rows, "outside_at"),
        arms_seen=mean(rows, "arms_seen"), arms_hidden=mean(rows, "arms_hidden"),
        arms_painted=mean(rows, "arms_painted"), arms_painted_seen=mean(rows, "arms_painted_seen"), arms_curb=mean(rows, "arms_curb"),
        all_arms_painted=share(rows, lambda r: r["n_arms"] and r["painted_arms"] == r["n_arms"]),
        no_arm_painted=share(rows, lambda r: r["painted_arms"] == 0),
        paint_within_3m=share(rows, lambda r: r["paint_at"] <= 3.0),
        ego={k: share(rows, lambda r, lo=lo, hi=hi: lo <= r["ego"] < hi) for k, lo, hi in (("0_15m", 0, 15), ("15_30m", 15, 30), ("30m_plus", 30, 99))},
        node_within_3m=share(rows, lambda r: r["node_d"] <= J_TOL), token_within_3m=share(rows, lambda r: r["tok_d"] <= J_TOL),
        flag_node_05=share(rows, lambda r: r["flag_node"] >= 0.5), flag_tok_05=share(rows, lambda r: r["flag_tok"] >= 0.5),
        label=dict(node_within_3m=share(rows, lambda r: r["label_d"] <= J_TOL), side_2plus=share(rows, lambda r: r["label_side"] >= 2),
                   side_long_1plus=share(rows, lambda r: r["label_side_long"] >= 1), side_all_long=share(rows, lambda r: r["label_side"] >= 1 and r["label_side_long"] == r["label_side"]),
                   flag=share(rows, lambda r: r["label_flag"]), demanded=share(rows, lambda r: r["label_vis"])))


def side_table(rows):
    """at the kept node nearest a junction: how many links it delivers on the junction's side, and its best candidate there that is not delivered"""
    return dict(
        n=len(rows),
        delivered={k: share(rows, lambda r, k=k: min(r["side_delivered"], 2) == k) for k in (0, 1, 2)},
        best_undelivered={k: share(rows, lambda r, lo=lo, hi=hi: lo <= r["best_undel_p"] < hi)
                          for k, lo, hi in (("none", -1.0, 0.05), ("0.05_to_0.1", 0.05, 0.1), ("0.1_to_0.2", 0.1, 0.2), ("0.2_plus", 0.2, 1.01))},
        best_undelivered_long=share([r for r in rows if r["best_undel_long"] is not None], lambda r: r["best_undel_long"]),
        best_undelivered_on_open_arm=share([r for r in rows if r["best_undel_on_open_arm"] is not None], lambda r: r["best_undel_on_open_arm"]),
        n_with_open_arm_and_candidate=sum(r["best_undel_on_open_arm"] is not None for r in rows))


def recall_by(rows, name, groups):
    out = {}
    for label, test in groups:
        g = [r for r in rows if test(r)]
        out[label] = dict(n=len(g), recall=share(g, lambda r: r["hit"]))
    return {name: out}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("run")
    ap.add_argument("--frames", type=int, default=0, help="only N frames spread over VAL: a smoke test")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    net = os.path.join(BP.RUNS, a.run)
    cfg = json.load(open(os.path.join(net, "config.json"), encoding="utf-8"))
    r = DU.read_dump(argparse.Namespace(run=a.run, seed=cfg["seed"], split="val", live=True, every=1), BP.RUNS, 0)
    RO.check_record(r["fr"], r["valid"])
    D = RO.Decode(**cfg["decode"])
    frames = {f.token: f for f in AD.frames_of("val", AD.gt_splits(net))}
    box = QE.CFG.box
    pick = range(len(r["fr"])) if not a.frames else np.linspace(0, len(r["fr"]) - 1, a.frames).round().astype(int)
    res, t0 = [], time.time()
    for n, i in enumerate(pick):
        f = r["fr"][i]
        res.append(analyse(r["toks"][i], f, r["valid"][i], frames[f["token"]], D, box))
        if (n + 1) % 100 == 0:
            print(f"{a.run}: {n + 1} frames, {time.time() - t0:.0f} s", flush=True)
    rows = [y for x in res for y in x["rows"]]
    hits, miss = [y for y in rows if y["hit"]], [y for y in rows if not y["hit"]]
    nfr = len(res)
    causes = sorted({y["cause"] for y in miss})
    junc = np.sum([x["base"]["lane"]["junc"] for x in res], axis=0).tolist()
    out = dict(run=a.run, frames=nfr, junction_counts=dict(delivered=junc[0], true=junc[1], matched=junc[2], recall=junc[2] / max(junc[1], 1)),
               true_per_frame=len(rows) / nfr, missed_per_frame=len(miss) / nfr,
               cause={c: sum(y["cause"] == c for y in miss) / max(len(miss), 1) for c in causes},
               hit=profile(hits), missed=profile(miss), missed_by_cause={c: profile([y for y in miss if y["cause"] == c]) for c in causes})
    out["recall"] = {}
    for name, groups in (("place", [(k, lambda y, k=k: y["place"] == k) for k in ("inside", "edge", "road")]),
                         ("event", [(k, lambda y, k=k: y["event"] == k) for k in ("entry_exit", "split_merge", "none")]),
                         ("nearest_event", [(k, lambda y, k=k: y["event_type"] == k and y["event_d"] <= J_TOL) for k in EVENTS]
                          + [("none_within_3m", lambda y: y["event_d"] > J_TOL)]),
                         ("seen_at", [("under_0.5", lambda y: y.get("seen_at", 0) < 0.5), ("0.5_plus", lambda y: y.get("seen_at", 0) >= 0.5)]),
                         ("connector_arms", [("none", lambda y: y["connector_arms"] == 0), ("one_or_more", lambda y: y["connector_arms"] >= 1)]),
                         ("arms_seen", [("under_0.5", lambda y: y["arms_seen"] < 0.5), ("0.5_to_0.9", lambda y: 0.5 <= y["arms_seen"] < 0.9), ("0.9_plus", lambda y: y["arms_seen"] >= 0.9)]),
                         ("painted_arms", [("none", lambda y: y["painted_arms"] == 0), ("some", lambda y: 0 < y["painted_arms"] < y["n_arms"]), ("all", lambda y: y["n_arms"] and y["painted_arms"] == y["n_arms"])]),
                         ("ego", [(k, lambda y, lo=lo, hi=hi: lo <= y["ego"] < hi) for k, lo, hi in (("0_15m", 0, 15), ("15_30m", 15, 30), ("30m_plus", 30, 99))]),
                         ("kind", [(k, lambda y, k=k: y["kind"] == k) for k in ("split", "merge", "cross")])):
        out["recall"].update(recall_by(rows, name, groups))
    tag = a.run + (f"_n{a.frames}" if a.frames else "")
    with open(os.path.join(a.out, tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(a.out, tag + "_rows.pkl"), "wb") as fh:
        pickle.dump(rows, fh)
    print(json.dumps({k: out[k] for k in ("run", "frames", "junction_counts", "true_per_frame", "missed_per_frame", "cause")}, indent=1))
    print(json.dumps({k: {g: out[k][g] for g in ("place", "nearest_event", "seen_at", "ego")} for k in ("recall",)}))
    for grp in ("hit", "missed"):
        print(grp, json.dumps({k: out[grp][k] for k in ("n", "kind", "place", "nearest_event_within_3m", "area_d_median", "seen_at", "arms_seen", "arms_hidden",
                                                       "conn_arms_painted", "lane_arms_painted", "arms_painted_seen", "flag_node_05", "side", "label")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
