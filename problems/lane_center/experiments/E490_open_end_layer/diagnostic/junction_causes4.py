"""Diagnostic, no record: why the delivered lane graph of a stored run has false and missed junctions (VAL, the run's stored dump, CPU only).

    python -P junction_causes.py <out dir> <run> [--frames N] [--no-variants] [--boot B]

The junction points are the scorer's own (`lane_task.measures`: the points of the 1 m point graph with three or more neighbours, inside the box, matched one to
one within 3 m), so the first numbers printed must equal the run's record; the script stops if a frame's counts differ from `qgraph_eval.graph_counts`.

A delivered junction without a true one (false):
  relation   double (a true junction within 3 m, taken by a nearer delivered one) | displaced (an unmatched true junction 3 - 10 m away, paired one to one) |
             box_edge (a true junction within 3 m outside the scored box) | none_near
  structure  of its arms (the successors of a split, the predecessors of a merge, walked 25 m along the delivered graph):
             bubble (two arms meet again) | stub_off / stub_on (an arm ends within 12 m inside the picture, off / on a true lane) |
             off_lane (a longer arm mostly more than 1 m from every true lane) | lane_to_lane (all arms long and on true lanes)
A true junction without a delivered one (missed): displaced | shared (a delivered junction within 3 m is matched to another true one) | else by how many of its
arms (10 m each way) the delivered graph covers within 1 m: arms_covered | one_arm_missing | more_arms_missing.

Variants (the same dump, links removed, scored with the problem's graph scorer; the first uses the ground truth and is a ceiling, the others do not):
  oracle_merge / oracle_split / oracle_both   at every false junction only the strongest incoming (outgoing) link stays
  gate_flag    a node with two or more incoming links keeps only the strongest unless the node head's merge flag is >= 0.5; the same for outgoing links and the split flag
  gate_type    the same with the token head's type (merge / fork must be its most probable type)
  gate_flag1   as gate_flag, the flag read at the node or at a node one link away; gate_flag1_merge: its merge half alone
  colnorm      every candidate link's probability times its share of the probability entering its target, then the run's decode
Second pass (this file; written before the first pass's numbers on all frames were read): which link stays.
  ..._on        as the variant of that name, but a link whose far end goes on (a source with a predecessor, a target with a successor) ranks before every
                link whose far end does not: the chain stays, the side piece goes
  stubs_merge   at a node with two or more incoming links and no merge flag at it or one link away, the links from nodes without a predecessor are removed
                where another incoming link comes from a node that has one; stubs_both: the same for outgoing links and the split flag as well;
                stubs_all: the same at every node with two or more links on a side, whatever its flags
Third pass (this file; written after the first pass's numbers of E477.forkall_s0 were read, before any of the second pass on all frames): which ONE link stays
at a node the gate acts on (gate_...: two or more links on a side and no flag of that side at the node or one link away; oracle_...: a false junction).
  ..._dir    the link whose chord agrees best with the mean heading of its two ends
  ..._chain  the link whose far end has the longest chain behind it (ahead of it on the split side), up to 15 nodes along the most probable links
  ..._best   the ground truth chooses: the link that leaves the frame's topo F1 highest (a ceiling of the choice, no rule)
Fourth pass (this file; written after the champion's seed 0 was read in passes 1 and 2 and its open ends were located, before any number of this pass): the
node a chain jumped over. No ground truth enters any of these.
  reroute              at a node with two or more incoming links and no merge flag at it or one link away: where a short link comes from a node without a
                       predecessor that lies between the two ends of another incoming short link, that link is led through the node (i -> i' -> j)
  reroute_stubs        the same, and an open end that does not lie between is cut off (its link removed)
  reroute_stubs_both   the same on the outgoing side as well (split flag); reroute_stubs_all: at every node with two or more links on a side, whatever its flags
  ..._chain            then, at the merges left without a mark, only the incoming link with the longest chain behind it stays
Nothing here is tuned; VAL is read, so no number of a variant is a result."""
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import lane_dump as DU
from lane_center.evaluation import qgraph_eval as QE
from lane_center.evaluation.lane_task import measures as MS
from lane_center.evaluation.lane_task.geometry import LaneGraph
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

J_TOL, FAR, REJOIN, STUB, ARM, NEAR, HALF_EDGE = 3.0, 10.0, 25.0, 12.0, 10.0, 1.0, 46.0
T_FORK, T_MERGE = 2, 3                                                      # jtoken's node types: 0 none, 1 lane point, 2 fork, 3 merge, 4 entry, 5 exit, 6 boundary
KEYS = ("topo_F1", "topo_P", "topo_R", "junction_F1", "junction_P", "junction_R", "F1@1.0", "lanes_found", "dup_frac", "heading_err_deg", "vert100_dp")
VARIANTS = ("reroute", "reroute_stubs", "reroute_stubs_both", "reroute_stubs_all", "reroute_stubs_chain", "reroute_stubs_both_chain")


# ------------------------------------------------------------------------------------------------------------------ graphs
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


def arms_of(xy, adj, j, other_tree, other_line):
    """the arms that leave point j along adj: ids (the points within REJOIN m), length (m), short (it ends within STUB m inside the picture), near (share of its points within NEAR m of the other
    graph), line (the piece of the other graph most of those near points lie on, -1 without one)"""
    out = []
    for a in adj[j]:
        r = reach(xy, adj, a, REJOIN)
        ids = np.fromiter(r.keys(), int, len(r))
        far = max(r, key=r.get)
        length = float(np.linalg.norm(xy[a] - xy[j])) + r[far]
        d, nn = other_tree.query(xy[ids]) if other_tree is not None else (np.full(len(ids), np.inf), np.zeros(len(ids), int))
        on = other_line[nn[d <= NEAR]] if other_tree is not None else np.zeros(0, int)
        line = int(np.bincount(on).argmax()) if len(on) else -1
        out.append(dict(ids=set(r), length=length, short=length < STUB and float(np.abs(xy[far]).max()) < HALF_EDGE, near=float((d <= NEAR).mean()), line=line))
    return out


ORDER = ("bubble", "stub_off", "stub_on", "off_lane", "lane_to_lane")


def structure_of(sides):
    """the structure of a delivered junction from its sides (each a list of two or more arms): the first of ORDER that one side shows -> (label, stub_len: the shortest short arm in m or None,
    same_lane: all arms of that side run on one piece of the true graph, None when an arm is on none)"""
    labs = []
    for arms in sides:
        short = [a for a in arms if a["short"]]
        lines = {a["line"] for a in arms}
        same = None if -1 in lines else len(lines) == 1
        if any(arms[i]["ids"] & arms[k]["ids"] for i in range(len(arms)) for k in range(i + 1, len(arms))):
            labs.append(("bubble", None, same))
        elif short:
            labs.append(("stub_on" if all(a["near"] >= 0.5 for a in short) else "stub_off", min(a["length"] for a in short), same))
        elif any(a["near"] < 0.5 for a in arms):
            labs.append(("off_lane", None, same))
        else:
            labs.append(("lane_to_lane", None, same))
    return min(labs, key=lambda t: ORDER.index(t[0])) if labs else ("other", None, None)


def gt_arms_missing(gx, gsucc, gpred, g, ptree):
    """how many arms of the true junction g (ARM m each way; an arm of less than 3 points is left out) the delivered graph does not cover within NEAR m on 70 % of their points -> (missing, arms)"""
    cov = []
    for adj in (gsucc, gpred):
        for a in adj[g]:
            ids = np.fromiter(reach(gx, adj, a, ARM).keys(), int)
            if len(ids) >= 3:
                cov.append(ptree is not None and float((ptree.query(gx[ids])[0] <= NEAR).mean()) >= 0.7)
    return cov.count(False), len(cov)


# ------------------------------------------------------------------------------------------------------------------ one frame
def strongest_only(src, dst, p, at_merge, at_split, indeg=None, outdeg=None, stubs=False):
    """mask over the links: at every node of `at_merge` only its strongest incoming link stays, at every node of `at_split` only its strongest outgoing one.
    With the degrees: a link whose far end goes on (a source that has a predecessor, a target that has a successor) ranks before every link whose far end does
    not, so the chain stays and the side piece goes. stubs: only links whose far end does not go on are removed, and only where another link's far end does"""
    keep = np.ones(len(src), bool)
    for nodes, end, far, deg in ((at_merge, dst, src, indeg), (at_split, src, dst, outdeg)):
        for t in nodes:
            l = np.flatnonzero(end == t)
            if len(l) > 1:
                on = deg[far[l]] >= 1 if deg is not None else np.zeros(len(l), bool)
                if stubs:
                    if on.any():
                        keep[l[~on]] = False
                    continue
                drop = np.ones(len(l), bool)
                drop[np.argmax(p[l] + on)] = False
                keep[l[drop]] = False
    return keep


def with_links(pred, keep):
    lk, n = pred["links"], len(pred["links"]["src"])
    return dict(pred, links={k: (v[keep] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in lk.items()})


def choose(src, dst, p, at_merge, at_split, rank):
    """mask over the links: at every node of `at_merge` one incoming link stays and at every node of `at_split` one outgoing link, the one of the largest
    rank(link ids, node, side) (an array over the given links; equal ranks: the more probable link)"""
    keep = np.ones(len(src), bool)
    for nodes, end, side in ((at_merge, dst, "merge"), (at_split, src, "split")):
        for t in nodes:
            l = np.flatnonzero((end == t) & keep)
            if len(l) > 1:
                l = l[np.argsort(-p[l], kind="stable")]
                r = np.asarray(rank(l, t, side, keep), float)
                keep[l] = False
                keep[l[int(np.argmax(r))]] = True
    return keep


def reroute(pos, src, dst, lg, at_merge, at_split, stubs):
    """the open ends beside a chain -> (src, dst, keep) of the links. At a node j of `at_merge` with a short link from a node i' without a predecessor and a
    link i -> j from a node that has one: when i' lies between i and j (15 to 85 % along the link, within 1 m of it) and the link is short, the link i -> j
    becomes i -> i' (the chain runs through the node it jumped over: i -> i' -> j); otherwise, with `stubs`, the link i' -> j is removed. The mirror at a node of
    `at_split`: a short link to a node without a successor"""
    src, dst = src.copy(), dst.copy()
    keep = np.ones(len(src), bool)
    n = len(pos)
    for nodes, merge in ((at_merge, True), (at_split, False)):
        end, far = (dst, src) if merge else (src, dst)                        # the node's own end of a link, and the other one
        deg = np.bincount(far if not merge else dst, minlength=n) if merge else np.bincount(src, minlength=n)
        for t in nodes:
            l = np.flatnonzero((end == t) & keep)
            opens = [x for x in l if not lg[x] and deg[far[x]] == 0]
            for o in opens:
                goes = [x for x in np.flatnonzero((end == t) & keep) if deg[far[x]] >= 1]
                if not goes:
                    break
                g = goes[int(np.argmin([np.linalg.norm(pos[far[x]] - pos[far[o]]) for x in goes]))]
                a, b, c = pos[far[g]], pos[t], pos[far[o]]
                d = b - a
                length = float(np.linalg.norm(d))
                if length < 1e-6:
                    continue
                d = d / length
                frac, side = float((c - a) @ d) / length, float(abs((c - a) @ np.array([-d[1], d[0]])))
                if 0.15 < frac < 0.85 and side <= 1.0 and not lg[g]:
                    end[g] = far[o]                                           # the chain's link now ends at (starts from) the open end
                    deg[far[o]] += 1
                elif stubs:
                    keep[o] = False
    return src, dst, keep


def colnorm_frame(f, keep):
    """the dump frame with every candidate's p multiplied by its share of the probability that enters its target from kept nodes"""
    c = f["cand"]
    src, dst, p = c["src"].astype(int), c["dst"].astype(int), c["p"].astype(np.float64)
    ok = keep[src] & keep[dst]
    col = np.bincount(dst[ok], weights=p[ok], minlength=len(keep))
    share = np.where(ok, p / np.maximum(col[dst], 1e-9), 1.0)
    return dict(f, cand=dict(c, p=(p * share).astype(np.float32)))


def counts(pred, frame):
    with QT.lattice(AD.LATTICE):
        graph, _ = QE.readout(pred, 0.5, 0.5)
        return graph, QE.graph_counts(graph, frame, lean=True)


def analyse(tok, f, v, frame, D, box, variants):
    dv = RO.decode_variant(f, v, D.link_thr, D.keep_thr, D.none_gate, D.link_thr_long)
    pred = RO.frame_prediction(tok, dv, "rec", D.keep_thr)
    graph, base = counts(pred, frame)
    px, pe = graph.point_graph(1.0)
    gtg = LaneGraph.of({"pts": frame.gt["pts"], "edges": frame.gt.get("edges")})
    gx, ge = gtg.point_graph(1.0)
    jp, jg, jg_all = junction_ids(px, pe, box), junction_ids(gx, ge, box), junction_ids(gx, ge)
    pairs = MS.match_1to1(px[jp], gx[jg], J_TOL)
    if not np.array_equal(base["lane"]["junc"], [len(jp), len(jg), len(pairs)]):
        raise SystemExit(f"frame {frame.token}: junction counts {len(jp), len(jg), len(pairs)} are not the scorer's {base['lane']['junc']}")
    psucc, ppred = adj_of(len(px), pe)
    gsucc, gpred = adj_of(len(gx), ge)
    pd, gdense = graph.dense(0.25).xy, gtg.dense(0.25)
    gd, gline = gdense.xy, np.asarray(gdense.line, int)
    ptree, gtree = (cKDTree(pd) if len(pd) else None), (cKDTree(gd) if len(gd) else None)
    tp_p, tp_g = set(pairs[:, 0].tolist()), set(pairs[:, 1].tolist())
    fp = [n for n in range(len(jp)) if n not in tp_p]
    fn = [m for m in range(len(jg)) if m not in tp_g]
    far = MS.match_1to1(px[jp[fp]], gx[jg[fn]], FAR) if fp and fn else np.zeros((0, 2), int)
    dis_p = {fp[a]: fn[b] for a, b in far}
    dis_g = {fn[b]: fp[a] for a, b in far}
    jtree, jtree_all = (cKDTree(gx[jg]) if len(jg) else None), (cKDTree(gx[jg_all]) if len(jg_all) else None)
    dtree = cKDTree(px[jp]) if len(jp) else None

    # the delivered junctions as tokens: the kept nodes of the prediction, its links with the head's probabilities
    nd, lk = pred["nodes"], pred["links"]
    pos, flags = np.asarray(nd["pos"], float).reshape(-1, 2), np.asarray(nd["flags"], float)
    idx = np.flatnonzero(dv["keep"])
    ptype = np.asarray(f["ptype"], np.float32)[idx]
    src, dst = np.asarray(lk["src"]).astype(int), np.asarray(lk["dst"]).astype(int)
    new = np.cumsum(np.asarray(dv["keep"], bool)) - 1
    real = {(int(new[a]), int(new[b])): float(q) for a, b, q in zip(dv["rec"]["src"], dv["rec"]["dst"], dv["rec"]["p"])}
    p = np.array([real[(int(a), int(b))] for a, b in zip(src, dst)], float)
    indeg, outdeg = np.bincount(dst, minlength=len(pos)), np.bincount(src, minlength=len(pos))
    ttree = cKDTree(pos) if len(pos) else None
    d_tok, j_tok = ttree.query(px[jp]) if len(jp) else (np.zeros(0), np.zeros(0, int))
    unmapped = int((d_tok > 1e-3).sum())

    def hood(t):
        """a node and the nodes one link away"""
        return np.unique(np.r_[t, src[dst == t], dst[src == t]])

    rows_p, rows_g, feats = [], [], []
    for n, j in enumerate(jp):
        j = int(j)
        k = kind_of(psucc, ppred, j)
        hit = n in tp_p
        row = dict(k=frame.k, xy=px[j].tolist(), kind=k, hit=hit, tok=int(j_tok[n]) if d_tok[n] <= 1e-3 else -1)
        if not hit:
            d_in = float(jtree.query(px[j])[0]) if jtree is not None else np.inf
            d_all = float(jtree_all.query(px[j])[0]) if jtree_all is not None else np.inf
            row["relation"] = "double" if d_in <= J_TOL else "displaced" if n in dis_p else "box_edge" if d_all <= J_TOL else "none_near"
            row["d_true"] = min(d_in, d_all)
            sides = [arms_of(px, adj, j, gtree, gline) for adj, deg in ((psucc, len(psucc[j])), (ppred, len(ppred[j]))) if deg >= 2]
            row["structure"], row["stub_len"], row["same_lane"] = structure_of(sides)
        else:
            row["kind_true"] = kind_of(gsucc, gpred, int(jg[pairs[pairs[:, 0] == n][0, 1]]))
        rows_p.append(row)
        t = row["tok"]
        if t >= 0:                                                               # what a rule without the ground truth could read at this node
            for side, deg, end, fi, ti in (("merge", indeg[t], dst, QT.FI["merge"], T_MERGE), ("split", outdeg[t], src, QT.FI["split"], T_FORK)):
                if deg >= 2:
                    q = np.sort(p[end == t])[::-1]
                    feats.append(dict(side=side, hit=hit, flag=float(flags[t, fi]), flag1=float(flags[hood(t), fi].max()), type=float(ptype[t, ti]), type_top=bool(ptype[t].argmax() == ti),
                                      p1=float(q[0]), p2=float(q[1])))
    for m, g in enumerate(jg):
        g = int(g)
        row = dict(k=frame.k, xy=gx[g].tolist(), kind=kind_of(gsucc, gpred, g), hit=m in tp_g)
        if not row["hit"]:
            miss, arms = gt_arms_missing(gx, gsucc, gpred, g, ptree)
            near = dtree is not None and float(dtree.query(gx[g])[0]) <= J_TOL
            row["cause"] = "displaced" if m in dis_g else "shared" if near else ("arms_covered", "one_arm_missing", "more_arms_missing")[min(miss, 2)]
            row["arms"], row["missing"] = arms, miss
        near_t = ttree.query_ball_point(gx[g], J_TOL) if ttree is not None else []
        cols = [QT.FI["split"]] * (row["kind"] != "merge") + [QT.FI["merge"]] * (row["kind"] != "split")
        types = [T_FORK] * (row["kind"] != "merge") + [T_MERGE] * (row["kind"] != "split")
        row["flag_near"] = float(flags[near_t][:, cols].max()) if near_t else 0.0
        row["type_near"] = bool(np.isin(ptype[near_t].argmax(1), types).any()) if near_t else False
        rows_g.append(row)

    out = dict(base=base, rows_p=rows_p, rows_g=rows_g, feats=feats, unmapped=unmapped)
    if variants:
        fp_tok = [r["tok"] for r in rows_p if not r["hit"] and r["tok"] >= 0]
        fm, fs = [t for t in fp_tok if indeg[t] >= 2], [t for t in fp_tok if outdeg[t] >= 2]
        allm, alls = np.flatnonzero(indeg >= 2), np.flatnonzero(outdeg >= 2)
        sets = dict(oracle_merge=(fm, []), oracle_split=([], fs), oracle_both=(fm, fs),
                    gate_flag=([t for t in allm if flags[t, QT.FI["merge"]] < 0.5], [t for t in alls if flags[t, QT.FI["split"]] < 0.5]),
                    gate_type=([t for t in allm if ptype[t].argmax() != T_MERGE], [t for t in alls if ptype[t].argmax() != T_FORK]),
                    gate_flag1=([t for t in allm if flags[hood(t), QT.FI["merge"]].max() < 0.5], [t for t in alls if flags[hood(t), QT.FI["split"]].max() < 0.5]),
                    gate_flag1_merge=([t for t in allm if flags[hood(t), QT.FI["merge"]].max() < 0.5], []))
        um = [t for t in allm if flags[hood(t), QT.FI["merge"]].max() < 0.5]
        us = [t for t in alls if flags[hood(t), QT.FI["split"]].max() < 0.5]
        sets = dict(oracle_merge=(fm, [], {}), oracle_merge_on=(fm, [], dict(indeg=indeg, outdeg=outdeg)), oracle_both_on=(fm, fs, dict(indeg=indeg, outdeg=outdeg)),
                    gate_flag1_merge=(um, [], {}), gate_flag1_merge_on=(um, [], dict(indeg=indeg, outdeg=outdeg)), gate_flag1_on=(um, us, dict(indeg=indeg, outdeg=outdeg)),
                    stubs_merge=(um, [], dict(indeg=indeg, outdeg=outdeg, stubs=True)), stubs_both=(um, us, dict(indeg=indeg, outdeg=outdeg, stubs=True)),
                    stubs_all=(list(allm), list(alls), dict(indeg=indeg, outdeg=outdeg, stubs=True)))
        dirv = np.asarray(nd["dirv"], float).reshape(-1, 2)
        chord = pos[dst] - pos[src]
        mean = dirv[src] + dirv[dst]
        align = (chord * mean).sum(1) / np.maximum(np.linalg.norm(chord, axis=1) * np.linalg.norm(mean, axis=1), 1e-9)   # the chord against the mean heading of its ends

        def chain(t, back, limit=15):
            """the number of nodes of the chain that reaches node t (back) or leaves it (not back) along the most probable link, up to limit"""
            n, seen = 0, {int(t)}
            while n < limit:
                l = np.flatnonzero((dst if back else src) == t)
                if not len(l):
                    break
                t = int((src if back else dst)[l[np.argmax(p[l])]])
                if t in seen:
                    break
                seen.add(t)
                n += 1
            return n

        def by_dir(l, t, side, keep):
            return align[l]

        def by_chain(l, t, side, keep):
            return [chain(int((src if side == "merge" else dst)[i]), side == "merge") for i in l]

        def by_score(l, t, side, keep):
            """the ground truth chooses: the frame's topo F1 (then its lanes found) with only this link of the node's left"""
            out = []
            for i in l:
                k2 = keep.copy()
                k2[l] = False
                k2[i] = True
                nums = QE.graph_numbers([counts(with_links(pred, k2), frame)[1]])
                out.append(float(nums["topo_F1"]) + 1e-3 * float(nums["lanes_found"]))
            return out

        lg = np.asarray(lk["long"]).astype(bool)

        def rerouted(am, as_, stubs, chain_gate=False):
            s2, d2, keep = reroute(pos, src, dst, lg, am, as_, stubs)
            if chain_gate:                                                      # then, at the merges that are left without a mark, the link of the longest chain stays
                ok = keep.copy()
                ind = np.bincount(d2[ok], minlength=len(pos))
                for t in np.flatnonzero(ind >= 2):
                    nb = np.unique(np.r_[t, s2[ok & (d2 == t)], d2[ok & (s2 == t)]])
                    if flags[nb, QT.FI["merge"]].max() >= 0.5:
                        continue
                    l = np.flatnonzero(ok & (d2 == t))
                    l = l[np.argsort(-p[l], kind="stable")]

                    def back(u, limit=15):
                        m, seen = 0, {int(u)}
                        while m < limit:
                            q = np.flatnonzero(keep & (d2 == u))
                            if not len(q):
                                break
                            u = int(s2[q[np.argmax(p[q])]])
                            if u in seen:
                                break
                            seen.add(u)
                            m += 1
                        return m

                    best = l[int(np.argmax([back(int(s2[i])) for i in l]))]
                    keep[l] = False
                    keep[best] = True
            changed = int((s2 != src).sum() + (d2 != dst).sum())
            pred2 = with_links(dict(pred, links=dict(lk, src=s2.astype(lk["src"].dtype), dst=d2.astype(lk["dst"].dtype))), keep)
            return pred2, changed, int((~keep).sum())

        sets = dict(reroute=(um, [], False, False), reroute_stubs=(um, [], True, False), reroute_stubs_both=(um, us, True, False),
                    reroute_stubs_all=(list(allm), list(alls), True, False), reroute_stubs_chain=(um, [], True, True), reroute_stubs_both_chain=(um, us, True, True))
        for name, (am, as_, stubs, cg) in sets.items():
            pred2, changed, dropped = rerouted(am, as_, stubs, cg)
            out[name] = base if not changed and not dropped else counts(pred2, frame)[1]
            out[name + "_dropped"] = dropped
            out[name + "_moved"] = changed
        out["links"] = len(src)
    return out


# ------------------------------------------------------------------------------------------------------------------ the tables
def numbers(recs):
    return {k: float(v) for k, v in QE.graph_numbers(recs).items() if k in KEYS}


def paired(a, b, scenes, B, seed=0):
    """a - b per number with a 95 % interval over resampled scenes (the paired scene bootstrap, by this script: the judge's own is in the research system)"""
    by = {}
    for i, s in enumerate(scenes):
        by.setdefault(s, []).append(i)
    names, rng, draws = sorted(by), np.random.default_rng(seed), []
    na, nb = numbers(a), numbers(b)
    for _ in range(B):
        ids = [i for s in rng.choice(len(names), len(names)) for i in by[names[s]]]
        xa, xb = numbers([a[i] for i in ids]), numbers([b[i] for i in ids])
        draws.append([xa[k] - xb[k] for k in KEYS])
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5], axis=0) if B else (np.full(len(KEYS), np.nan),) * 2
    return {k: dict(a=na[k], b=nb[k], diff=na[k] - nb[k], lo=float(lo[i]), hi=float(hi[i])) for i, k in enumerate(KEYS)}


def auc(score, label):
    """the chance that a hit has the higher score than a false one (ties count half)"""
    s, y = np.asarray(score, float), np.asarray(label, bool)
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(s, kind="stable")
    rank = np.empty(len(s))
    rank[order] = np.arange(1, len(s) + 1)
    for val in np.unique(s):                                                     # mean rank of ties
        m = s == val
        rank[m] = rank[m].mean()
    return float((rank[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def table(rows, a, b):
    out = {}
    for r in rows:
        out.setdefault(r[a], {}).setdefault(r[b], 0)
        out[r[a]][r[b]] += 1
    return out


def record_of(run):
    for path in glob.glob(os.path.join(BP.ROOT, "experiments", "*", "runs", run, "result.json")):
        nums = json.load(open(path, encoding="utf-8")).get("numbers", {})
        return {k: nums.get("graph." + k) for k in KEYS}
    return None


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("run")
    ap.add_argument("--frames", type=int, default=0, help="only every (873 / N)-th frame: a smoke test")
    ap.add_argument("--no-variants", action="store_true")
    ap.add_argument("--boot", type=int, default=300)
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
        res.append(analyse(r["toks"][i], f, r["valid"][i], frames[f["token"]], D, box, not a.no_variants))
        res[-1]["scene"] = frames[f["token"]].scene
        if (n + 1) % 100 == 0:
            print(f"{a.run}: {n + 1} frames, {time.time() - t0:.0f} s", flush=True)
    scenes = [x["scene"] for x in res]
    base = [x["base"] for x in res]
    rp, rg = [y for x in res for y in x["rows_p"]], [y for x in res for y in x["rows_g"]]
    fp, fn = [y for y in rp if not y["hit"]], [y for y in rg if not y["hit"]]
    feats = [y for x in res for y in x["feats"]]
    nfr = len(res)
    out = dict(run=a.run, frames=nfr, decode=cfg["decode"], scorer=numbers(base), record=record_of(a.run), unmapped=sum(x["unmapped"] for x in res),
               delivered=dict(n=len(rp), per_frame=len(rp) / nfr, hit=len(rp) - len(fp), by_kind=table(rp, "kind", "hit")),
               true=dict(n=len(rg), per_frame=len(rg) / nfr, hit=len(rg) - len(fn), by_kind=table(rg, "kind", "hit")),
               hit_kind=table([y for y in rp if y["hit"]], "kind", "kind_true"),
               false=dict(n=len(fp), per_frame=len(fp) / nfr, by_kind=table(fp, "kind", "relation"), by_structure=table(fp, "structure", "kind"),
                          relation_structure=table(fp, "relation", "structure")),
               missed=dict(n=len(fn), per_frame=len(fn) / nfr, by_kind=table(fn, "kind", "cause")))
    sep = {}
    for side in ("merge", "split"):
        s = [y for y in feats if y["side"] == side]
        y = np.array([q["hit"] for q in s], bool)
        d = dict(n=len(s), hit=int(y.sum()))
        for key in ("flag", "flag1", "type", "p2"):
            d["auc_" + key] = auc([q[key] for q in s], y)
        for key, mark in (("flag", np.array([q["flag"] >= 0.5 for q in s], bool)), ("flag1", np.array([q["flag1"] >= 0.5 for q in s], bool)),
                          ("type", np.array([q["type_top"] for q in s], bool))):
            d["marked_" + key] = dict(share_of_hits=float(mark[y].mean()) if y.any() else float("nan"), share_of_false=float(mark[~y].mean()) if (~y).any() else float("nan"))
        d["p2_median"] = dict(hit=float(np.median([q["p2"] for q in s if q["hit"]] or [np.nan])), false=float(np.median([q["p2"] for q in s if not q["hit"]] or [np.nan])))
        sep[side] = d
    out["separability"] = sep
    stubs = [y for y in fp if y["structure"] in ("stub_on", "stub_off")]
    out["false"]["stub_len"] = {name: sum(lo <= y["stub_len"] < hi for y in stubs) for name, lo, hi in (("under_3m", 0, 3), ("3_to_6m", 3, 6), ("6_to_12m", 6, 99))}
    out["false"]["same_lane"] = table([dict(y, same_lane=str(y["same_lane"])) for y in fp], "structure", "same_lane")
    out["missed"]["marked"] = {c: dict(n=len(g), flag_near=sum(y["flag_near"] >= 0.5 for y in g), type_near=sum(y["type_near"] for y in g))
                               for c in sorted({y["cause"] for y in fn}) for g in [[y for y in fn if y["cause"] == c]]}
    hits_g = [y for y in rg if y["hit"]]
    out["true"]["marked_hits"] = dict(n=len(hits_g), flag_near=sum(y["flag_near"] >= 0.5 for y in hits_g), type_near=sum(y["type_near"] for y in hits_g))
    if not a.no_variants:
        out["links_per_frame"] = sum(x["links"] for x in res) / nfr
        out["variants"] = {}
        for name in VARIANTS:
            out["variants"][name] = dict(dropped_per_frame=sum(x[name + "_dropped"] for x in res) / nfr, moved_per_frame=sum(x.get(name + "_moved", 0) for x in res) / nfr,
                                         numbers=paired([x[name] for x in res], base, scenes, a.boot))
            print(name, json.dumps({k: round(v["diff"], 4) for k, v in out["variants"][name]["numbers"].items()}), flush=True)
    tag = a.run + (f"_n{a.frames}" if a.frames else "")
    tag += "_pass4"
    with open(os.path.join(a.out, tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(a.out, tag + "_rows.pkl"), "wb") as fh:
        pickle.dump(dict(delivered=rp, true=rg, feats=feats), fh)
    print(json.dumps({k: out[k] for k in ("run", "frames", "scorer", "record", "unmapped", "delivered", "true", "false", "missed", "separability")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
