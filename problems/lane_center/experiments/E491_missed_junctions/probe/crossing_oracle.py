"""E491, a probe (no record): the ground truth itself, scored by today's scorer, with and without nodes inside crossings. CPU only, VAL, no network.

    research py lane_center <this file> <out dir> [--every N] [--boot B]

The owner (2026-12-20) asked for a training with nodes inside crossings ("reflect a massive position uncertainty in intersections and preferring
connections between nodes with low lat uncertainty"). Before a training: does the representation alone cost or gain in the scorer's eyes?

Sixteen predictions of every VAL frame, each read out and scored by the scorer of record (`qgraph_eval.readout` + `graph_counts`, lean, as the
token read-outs are scored):
  A  `qformat.oracle_prediction` of the frame's lane GT as the champion is trained: the node table of record (`qtargets.node_table`), where points
     of connector segments inside an intersection give no node, so every way through a crossing is one long link; every node in section 0, as the
     network's prediction is read out (`lane_ptok_data.to_pred`: "every node in section 0", so the read-out cuts the pieces at every fork and merge);
  B  the same with `in_intersection` cleared on every segment before the node table (the suppression lifted, as a data loader would do it):
     connectors through a crossing become chains of short links; still one node per 2 m cell;
  Bk B with the token budget of the network (K = 512): in a frame with more nodes the 512 strongest by a stated existence order are kept
     (`range_logit`: the nearer node is the stronger; `cap_keep`), the links contracted over the dropped nodes by the labels' own rule
     (`kept_subset`, `lane_tok_data.sub_table`: the head is trained to wire across a GT node without a token);
  An, Bkn  A and Bk after the delivery's close-token step of base v2 (`deliver_nms` dir14, `qthin.soft_nms`: a token within 1.4 m of a stronger
     token of its direction is removed unless it is a split or merge token), the same existence order, the links contracted the same way; the
     oracle has no duplicate tokens, so the step can only remove true nodes here: An and Bkn measure what the step exposes each label form to,
     not what it does to a trained network (E480: the network's junction F1 needs it). Counted beside: the nodes it removes and the removed arm
     heads (the first node of an arm: a successor of a split node, a predecessor of a merge node);
  And, Bknd  the same with the links of a node the close-token step removed dropped, not contracted (`dropped_subset`): base v2 is trained
     without the step and only delivers with it, so its labels never contract over a token the step removes; with the contracted budget before
     it in Bknd. An / Bkn and And / Bknd bound what the step does to a head that does / does not wire across such a token; the split and merge
     protection uses the GT's flags (exactly 0 or 1), the network's are probabilities (optimistic in both);
  Anh, Bknh  a head trained without the step, base v2's way (`heads_dropped`; Anh = base v2's ceiling): after the step, the links of a removed ARM HEAD dropped, the other removed tokens
     contracted over (a head trained without the step never learns to wire across a removed arm head; along a lane it mostly does, as base v2 shows);
  Anl, Bknl  the step in the training with today's label code, E489 `step`'s way (`label_read`): `lane_tokcache.label_frame` itself on the tokens after the budget and the step (one token
     at every kept GT node), its label pairs read as links by a perfect head; a removed node stays COVERED by the token that removed it, so the
     labels do not contract over it: its outgoing links have no source token (n_nosrc) and its incoming links target its remover;
  Anc, Bknc  the same with a proposed label rule (not in the code): a GT node whose own token the step removed counts as not covered, so the
     labels contract over it and teach the wiring across it (the upper bound An / Bkn, read through the labels): E493's `steprule` (Anc) and
     `nodestep` (Bknc); E493's rule (covered = a token is assigned) also contracts over a budget-dropped node near a kept token, which this
     emulation keeps covered (34 links without a source in the new tables: Bknc is that little pessimistic);
     counted beside: the splits and merges that lose an arm in these labels, the splits whose successor groups share a target before the step
     (`collapsed_splits`, the loss fork='all' acts as 'any' there), and who removed each node (`removers`: along a lane, a sibling, other);
  the table checks: per frame, whether the event nodes and their flags of today's table and the lifted one are the same, and how many of today's
     plain nodes are no node of the lifted table (their cell went to a connector point, one node a cell);
  Ap, Bp  A and B with the sections of `oracle_prediction` (one per GT piece): a link between two pieces is a piece of its own, so the two
     connectors that leave one lane are no siblings in the delivered graph and their parallel start counts as duplicate (a read-out effect only);
  G  the lane GT's own pieces as polylines (their points, edges from `succ`), no node table: what the lines themselves score.
B - A, Bk - A, Bk - B, An - A, Bkn - An, Bkn - Bk, And - A, Bknd - And, Bknd - Bk, Bknh - Anh, Bknl - Anl, Bknl - Bknh, Anl - Anh, Bknh - A,
Bknl - A, Bknc - Anc, Bknc - Bknh, Bknc - A, Anc - Anl, Anc - Anh, Bknc - Anh and Bp - Ap are paired by frame with the scene bootstrap. The duplicates (`topo_metrics.dup_counts`: parallel within 0.75 m of a piece that
is neither a neighbour nor a sibling, the first and last 4 m of a piece not counted) are split by place: a duplicate point counts as INSIDE a crossing
when the lane GT point nearest to it is a suppressed point of A's table (a connector point inside an intersection).
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import qgraph_eval as QE
from lane_center.evaluation.sparse_lanes import topo_metrics as TM
from lane_center.net.model import qformat as QF
from lane_center.net.prep import qtargets as QT

KEYS = ("topo_F1", "topo_P", "topo_R", "junction_F1", "junction_P", "junction_R", "F1@1.0", "lanes_found", "dup_frac", "vert100_dp", "heading_err_deg")
K_TOKENS = 512
VARIANTS = ("A", "B", "Bk", "An", "Bkn", "And", "Bknd", "Anh", "Bknh", "Anl", "Bknl", "Anc", "Bknc", "Ap", "Bp", "G")


def lifted(g):
    """the lane graph with `in_intersection` cleared on every segment (nothing else changed)"""
    h = copy.deepcopy(g)
    for p in h["pieces"]:
        for s in p.get("segments", []):
            s["in_intersection"] = False
    return h


def range_logit(pos):
    """the stated existence order of the oracle's tokens: a logit that falls with the range (4 at the ego, 0 at 60 m), so the nearer of two tokens
    is the stronger (the network's existence falls with range; the oracle has no existence of its own)"""
    return 4.0 - np.linalg.norm(np.asarray(pos, float).reshape(-1, 2), axis=1) / 15.0


def cap_keep(pred, k=K_TOKENS):
    """the token budget: the k strongest nodes by `range_logit` (all of them when there are k or fewer)"""
    M = len(pred["nodes"]["pos"])
    keep = np.zeros(M, bool)
    keep[np.argsort(-range_logit(pred["nodes"]["pos"]), kind="stable")[:k]] = True
    return keep


def nms_keep(pred, keep):
    """the delivery's close-token step of base v2 (`qthin.soft_nms`, preset `deliver_nms` dir14: a token within 1.4 m of a stronger token of its
    direction loses its existence, split and merge tokens protected by their flags) on the kept nodes, existence by `range_logit` -> the new keep"""
    import torch
    from lane_center.net.model import qthin as QN
    idx = np.flatnonzero(keep)
    if len(idx) < 2:
        return keep.copy()
    nd = pred["nodes"]
    f = lambda a: torch.as_tensor(np.asarray(a, np.float32)[idx][None])  # noqa: E731
    tk = dict(e=f(range_logit(nd["pos"])), pos=f(nd["pos"]), dirv=f(nd["dirv"]), valid=torch.ones(1, len(idx), dtype=torch.bool),
              flags_p=f(nd["flags"]))
    out = keep.copy()
    out[idx] = QN.soft_nms(tk, QN.PRESETS["dir14"])["valid"][0].numpy()
    return out


def table_of(pred):
    """the prediction as a GT table of `lane_tok_data` (the fields `sub_table` and `lane_tokcache.label_frame` read)"""
    nodes, links = pred["nodes"], pred["links"]
    M, L = len(nodes["pos"]), len(links["src"])
    return dict(pos=np.asarray(nodes["pos"], float), dirv=np.asarray(nodes["dirv"], float), cell=np.asarray(nodes["cell"]), flags=np.asarray(nodes["flags"]),
                piece=np.asarray(nodes["section"]), sstart=np.zeros(M, bool), src=np.asarray(links["src"], int), dst=np.asarray(links["dst"], int),
                long=np.asarray(links["long"], bool), scale=np.full((L, 2), np.nan), conn=np.zeros(L, bool))


def kept_subset(pred, keep):
    """the prediction of the kept nodes with the links contracted over the dropped ones by the labels' own rule (`lane_tok_data.sub_table`: a chain
    of links through dropped nodes becomes one link between its kept ends): the head is trained on such labels, so a perfect head wires across a
    dropped token. A link kept as it was keeps its curve; a contracted link is the Hermite curve of its two nodes with handles 1/3"""
    from lane_center.net.prep.lane_tok_data import sub_table
    nodes, links = pred["nodes"], pred["links"]
    M, L = len(nodes["pos"]), len(links["src"])
    if keep.all():
        return pred
    t = table_of(pred)
    sub = sub_table(t, keep)
    orig = np.flatnonzero(keep)
    direct = {(int(a), int(b)): l for l, (a, b) in enumerate(zip(t["src"], t["dst"]))}
    curves, A, B = [], [], []
    for a, b in zip(orig[sub["src"]], orig[sub["dst"]]):
        l = direct.get((int(a), int(b)))
        if l is not None:
            curves.append(links["curves"][l]); A.append(float(links["a"][l])); B.append(float(links["b"][l]))
        else:
            curves.append(QT.hermite(t["pos"][a], t["dirv"][a], t["pos"][b], t["dirv"][b], 1 / 3, 1 / 3, QE.STEP)); A.append(1 / 3); B.append(1 / 3)
    n = len(sub["src"])
    out_nodes = {key: np.asarray(v)[keep] for key, v in nodes.items()}
    out_links = dict(src=np.asarray(sub["src"], int), dst=np.asarray(sub["dst"], int), p=np.ones(n), long=np.asarray(sub["long"], bool),
                     a=np.asarray(A), b=np.asarray(B), curves=curves)
    return dict(pred, nodes=out_nodes, links=out_links)


def dropped_subset(pred, keep):
    """the prediction of the kept nodes with the links of a removed node dropped (no contraction): a head that does not wire across a token the
    close-token step removed (base v2 is trained without the step and only delivers with it, so its labels never contract over such a token)"""
    nodes, links = pred["nodes"], pred["links"]
    if keep.all():
        return pred
    M = len(nodes["pos"])
    new = -np.ones(M, int)
    new[keep] = np.arange(int(keep.sum()))
    lk = keep[links["src"]] & keep[links["dst"]]
    out_nodes = {key: np.asarray(v)[keep] for key, v in nodes.items()}
    out_links = {key: (np.asarray(v)[lk] if key != "curves" else [c for c, f in zip(v, lk) if f]) for key, v in links.items()}
    out_links["src"], out_links["dst"] = new[np.asarray(links["src"])[lk]], new[np.asarray(links["dst"])[lk]]
    return dict(pred, nodes=out_nodes, links=out_links)


def heads_dropped(capped_pred, kn_c):
    """a head trained without the step, as base v2 (M2 of E493's third card review): a head trained without the step on the tokens before it, delivered after it. At an
    arm head the step removes, the labels taught no link across it (they never contract over a token the step removes, and the successor groups of
    a split collapse when its arm heads are within 1.5 m), so the links of a removed ARM HEAD are dropped; across any other removed token the head
    wires as base v2 does along a lane (contracted). kn_c: the step's keep on the capped prediction"""
    heads = np.zeros(len(kn_c), bool)
    heads[arm_heads(capped_pred)] = True
    rah = heads & ~kn_c
    return kept_subset(dropped_subset(capped_pred, ~rah), kn_c[~rah])


def label_read(pred, kn, stats, uncover=None):
    """the step in the training with today's label code, as E489 `step` (M1 of E493's third card review): the labels of `lane_tokcache.label_frame` made on the tokens after the budget and
    the step (the oracle's tokens: one at every GT node kept, in the existence order of `range_logit`; the table the full GT table, as the training
    has it), read as links by a perfect head: per contracted GT link a -> b with a token i on a, the token on b when it has one, else the nearest
    token near b (r 1.5 m, cosine 0.5: the labels' targets; asserted to be a label pair); a link whose start node is covered but has no token
    (n_nosrc) or that has no target is lost. stats += [contracted links, nosrc, no target, split nodes with a token, of them with fewer distinct
    targets than GT successors, merge nodes with a token, of them with fewer distinct sources than GT predecessors].
    uncover (M,) bool: a proposed label rule, not in the code: these GT nodes count as not covered, so the labels contract over them (the nodes
    whose own token the step removed); then the label pairs are not `label_frame`'s and are not asserted"""
    from lane_center.net.prep import lane_tokcache as LC
    from lane_center.net.prep.lane_tok_data import sub_table
    t = table_of(pred)
    M = len(t["pos"])
    idx = np.flatnonzero(kn)
    order = idx[np.argsort(-range_logit(t["pos"][idx]), kind="stable")]
    T = len(order)
    tk = dict(pos=t["pos"][order], dirv=t["dirv"][order], valid=np.ones(T, bool), e_p=np.ones(T))
    lab = LC.label_frame(tk, t, K=T)
    pairs = set(map(tuple, lab["ypair"][lab["ypair"][:, 0] >= 0].astype(int).tolist()))
    near, d = LC.near_matrix(tk["pos"], tk["dirv"], tk["valid"], t["pos"], t["dirv"])
    gt = lab["gt_id"].astype(int)
    tok_of = -np.ones(M, int)
    tok_of[gt[gt >= 0]] = np.flatnonzero(gt >= 0)
    covered = near.any(0)
    if uncover is not None:
        covered &= ~uncover
        tok_of[~covered] = -1
    sub = sub_table(t, covered)
    kept = np.flatnonzero(covered)
    chosen, nosrc, notgt = {}, 0, 0
    outs, ins = {}, {}
    for l in range(len(sub["src"])):
        a, b = int(kept[sub["src"][l]]), int(kept[sub["dst"][l]])
        outs.setdefault(a, set()).add(b)
        ins.setdefault(b, set()).add(a)
        i = int(tok_of[a])
        if i < 0:
            nosrc += 1
            continue
        js = np.flatnonzero(near[:, b])
        js = js[js != i]
        if not len(js):
            notgt += 1
            continue
        j = int(tok_of[b]) if tok_of[b] >= 0 and tok_of[b] != i and near[tok_of[b], b] else int(js[np.argmin(d[js, b])])
        assert uncover is not None or (i, j) in pairs, "the read link is no label pair"
        chosen.setdefault((i, j), (a, b))
    assert uncover is not None or nosrc == int(lab["n_nosrc"])
    fl = np.asarray(t["flags"]) > 0.5
    out_of, in_of = {}, {}
    for (i, j) in chosen:
        out_of.setdefault(i, set()).add(j)
        in_of.setdefault(j, set()).add(i)
    sp = [g for g in range(M) if fl[g, 2] and tok_of[g] >= 0 and len(outs.get(g, ())) >= 2]
    mg = [g for g in range(M) if fl[g, 3] and tok_of[g] >= 0 and len(ins.get(g, ())) >= 2]
    stats += [len(sub["src"]), nosrc, notgt, len(sp), sum(len(out_of.get(int(tok_of[g]), ())) < len(outs[g]) for g in sp),
              len(mg), sum(len(in_of.get(int(tok_of[g]), ())) < len(ins[g]) for g in mg)]
    direct = {(int(a), int(b)): l for l, (a, b) in enumerate(zip(t["src"], t["dst"]))}
    links = pred["links"]
    src, dst, curves, A, B = [], [], [], [], []
    for (i, j) in chosen:
        a, b = int(order[i]), int(order[j])
        l = direct.get((a, b))
        src.append(i); dst.append(j)
        if l is not None:
            curves.append(links["curves"][l]); A.append(float(links["a"][l])); B.append(float(links["b"][l]))
        else:
            curves.append(QT.hermite(t["pos"][a], t["dirv"][a], t["pos"][b], t["dirv"][b], 1 / 3, 1 / 3, QE.STEP)); A.append(1 / 3); B.append(1 / 3)
    n = len(src)
    out_nodes = {key: np.asarray(v)[order] for key, v in pred["nodes"].items()}
    out_links = dict(src=np.asarray(src, int), dst=np.asarray(dst, int), p=np.ones(n),
                     long=np.linalg.norm(t["pos"][order[src]] - t["pos"][order[dst]], axis=1) > QT.SHORT if n else np.zeros(0, bool),
                     a=np.asarray(A), b=np.asarray(B), curves=curves)
    return dict(pred, nodes=out_nodes, links=out_links)


def collapsed_splits(pred, keep, stats):
    """M2 (i) of the third card review: on the tokens before the step (budget only), the split nodes with a token and two or more contracted
    successors whose successor groups (`lane_live_data.successor_groups`, the loss `fork='all'`) share a target token, so `all` acts as `any`
    there. stats += [such split nodes, of them with a shared target]"""
    from lane_center.net.prep import lane_tokcache as LC
    from lane_center.net.prep import lane_live_data as LD
    t = table_of(pred)
    idx = np.flatnonzero(keep)
    order = idx[np.argsort(-range_logit(t["pos"][idx]), kind="stable")]
    T = len(order)
    tk = dict(pos=t["pos"][order], dirv=t["dirv"][order], valid=np.ones(T, bool), e_p=np.ones(T))
    gt = LC.label_frame(tk, t, K=T)["gt_id"].astype(int)
    bits = LD.successor_groups(tk, t, gt, T)
    fl = np.asarray(t["flags"]) > 0.5
    n = shared = 0
    for i in np.flatnonzero(gt >= 0):
        if not fl[gt[i], 2]:
            continue
        row = bits[i]
        groups = {g for v in row[row > 0] for g in range(8) if v >> g & 1}
        if len(groups) < 2:
            continue
        n += 1
        shared += int(any(bin(int(v)).count("1") >= 2 for v in row))
    stats += [n, shared]


def removers(pred, keep, kn, stats):
    """who removed a node in the close-token step (T3 of the third card review): its strongest-ranked hitter (`qthin.soft_nms`: stronger, the
    cosine above SAME, inside the 1.4 m ellipse; the nearest of them) is ALONG (a GT link joins the two), a SIBLING (they share a GT predecessor or
    successor) or OTHER. stats += [along, sibling, other] for all removed nodes, then the same for the removed arm heads"""
    from lane_center.net.model import qthin as QN
    pos, dirv = np.asarray(pred["nodes"]["pos"], float), np.asarray(pred["nodes"]["dirv"], float)
    e = range_logit(pos)
    src, dst = np.asarray(pred["links"]["src"], int), np.asarray(pred["links"]["dst"], int)
    linked = set(zip(src.tolist(), dst.tolist())) | set(zip(dst.tolist(), src.tolist()))
    succ, prd = {}, {}
    for a, b in zip(src.tolist(), dst.tolist()):
        succ.setdefault(a, set()).add(b)
        prd.setdefault(b, set()).add(a)
    heads = set(arm_heads(pred).tolist())
    idx = np.flatnonzero(keep)
    rank = {int(g): r for r, g in enumerate(idx)}
    cfg = QN.PRESETS["dir14"]
    res = np.zeros(6, int)
    for i in np.flatnonzero(keep & ~kn):
        best, br = None, np.inf
        for j in idx:
            if j == i or not (e[j] > e[i] or (e[j] == e[i] and rank[int(j)] < rank[int(i)])) or float(dirv[i] @ dirv[j]) <= QN.SAME:
                continue
            rel = pos[i] - pos[j]
            a_ = float(rel @ dirv[j])
            s_ = float(dirv[j][0] * rel[1] - dirv[j][1] * rel[0])
            r = np.hypot(a_ / cfg["along"], s_ / cfg["side"])
            if r < br:
                best, br = int(j), r
        if best is None:
            continue
        i = int(i)
        k = 0 if (i, best) in linked else 1 if (prd.get(i, set()) & prd.get(best, set()) or succ.get(i, set()) & succ.get(best, set())) else 2
        res[k] += 1
        if i in heads:
            res[3 + k] += 1
    stats += res


def table_checks(ta, tb):
    """today's table ta against the lifted one tb of a frame -> (event nodes and their flags the same: 0 / 1, plain nodes of ta, plain nodes of ta
    whose point is no node of tb: their cell went to a connector point)"""
    fa, fb = np.asarray(ta["flags"], bool), np.asarray(tb["flags"], bool)
    ev = lambda t, f: sorted((int(g), tuple(int(x) for x in r)) for g, r in zip(t["gid"], f) if r.any())  # noqa: E731
    plain = ~fa.any(1)
    gb = set(int(g) for g in tb["gid"])
    lost = sum(int(g) not in gb for g in np.asarray(ta["gid"])[plain])
    return int(ev(ta, fa) == ev(tb, fb)), int(plain.sum()), int(lost)


def arm_heads(pred):
    """the first node of every arm: the successors of a split node and the predecessors of a merge node (by the flags) -> (indices, the node they leave)"""
    fl = np.asarray(pred["nodes"]["flags"])
    src, dst = np.asarray(pred["links"]["src"], int), np.asarray(pred["links"]["dst"], int)
    sp, mg = fl[:, 2] > 0.5, fl[:, 3] > 0.5
    return np.unique(np.concatenate([dst[sp[src]], src[mg[dst]]])).astype(int)


def gt_raw(g):
    """the lane GT's pieces as a raw graph (pts, edges by `succ`)"""
    ids = {p["piece"]: i for i, p in enumerate(g["pieces"])}
    pts = [np.asarray(p["pts"], float) for p in g["pieces"]]
    edges = [(i, ids[q]) for i, p in enumerate(g["pieces"]) for q in p.get("succ", []) if q in ids]
    return dict(pts=pts, edges=edges)


def dup_points(raw, r=0.75, cos_min=0.9, end_zone=4.0):
    """the positions of the duplicate points of `topo_metrics.dup_counts` (the same rule, written again to keep the positions); asserted equal in count"""
    P, D, I = TM.GE.dense_points(raw)
    if len(P) < 2:
        return np.zeros((0, 2))
    margin = TM._arc_margin(raw)
    near = set()
    for i, j in raw["edges"]:
        near.add((i, j))
        near.add((j, i))
    succ, pred_of = {}, {}
    for i, j in raw["edges"]:
        succ.setdefault(i, set()).add(j)
        pred_of.setdefault(j, set()).add(i)
    for grp in list(succ.values()) + list(pred_of.values()):
        for a in grp:
            for b in grp:
                if a != b:
                    near.add((a, b))
    out = []
    for k, nb in enumerate(cKDTree(P).query_ball_point(P, r)):
        if margin[k] < end_zone:
            continue
        for j in nb:
            if I[j] != I[k] and (int(I[k]), int(I[j])) not in near and abs(float(D[k] @ D[j])) > cos_min:
                out.append(P[k])
                break
    out = np.asarray(out).reshape(-1, 2)
    assert len(out) == TM.dup_counts(raw)[0], "the duplicate rule written here is not the scorer's"
    return out


def numbers(recs):
    out = QE.graph_numbers(recs)
    return {k: float(out[k]) for k in KEYS if k in out}


def paired(a, b, scenes, boot, seed=0):
    """b - a pooled over frames, with the 2.5 / 97.5 % interval of the scene bootstrap (B draws of the scenes with replacement)"""
    na, nb = numbers(a), numbers(b)
    by = {}
    for i, s in enumerate(scenes):
        by.setdefault(s, []).append(i)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in na}
    for _ in range(boot):
        idx = [i for s in rng.choice(len(keys), len(keys)) for i in by[keys[s]]]
        xa, xb = numbers([a[i] for i in idx]), numbers([b[i] for i in idx])
        for k in draws:
            draws[k].append(xb[k] - xa[k])
    return {k: dict(a=na[k], b=nb[k], diff=nb[k] - na[k], lo=float(np.percentile(draws[k], 2.5)), hi=float(np.percentile(draws[k], 97.5))) for k in na}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=1, help="every N-th VAL frame (1: all 873)")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--only", default=None, help="a comma list of the variants to score (the others and the counts beside are skipped); its own output file")
    a = ap.parse_args(argv)
    only = None if a.only is None else set(a.only.split(","))
    assert only is None or only <= set(VARIANTS), only
    need = lambda v: only is None or v in only  # noqa: E731
    os.makedirs(a.out, exist_ok=True)
    frames = QE.val_frames()[::a.every]
    t0 = time.time()
    rec = {v: [] for v in VARIANTS}
    stats = {v: [] for v in "AB"}
    removed = {v: np.zeros(4, int) for v in "AB"}
    checks = np.zeros(3, int)                                            # frames with the same event nodes, plain nodes of today's table, of them lost
    lab_stats = {v: np.zeros(7, int) for v in "AB"}                      # `label_read`
    lab_c = {v: np.zeros(7, int) for v in "AB"}                          # `label_read` with the proposed rule
    coll = {v: np.zeros(2, int) for v in "AB"}                           # `collapsed_splits`
    who = {v: np.zeros(6, int) for v in "AB"}                            # `removers`
    dup_in = {v: [0, 0] for v in VARIANTS}                               # duplicate points inside a crossing, all duplicate points
    scenes = []

    def count(v, graph_or_raw, nt, supp_tree, f):
        rec[v].append(QE.graph_counts(graph_or_raw, f, lean=True))
        dp = dup_points(QE.to_raw(graph_or_raw))
        if len(dp) and supp_tree is not None:
            dup_in[v][0] += int(nt["supp"][supp_tree.query(dp)[1]].sum())
        dup_in[v][1] += len(dp)

    with QT.lattice(AD.LATTICE):
        for n, f in enumerate(frames):
            g = f.lane()
            nt = QT.node_table(g)
            supp_tree = cKDTree(nt["pts"]) if len(nt["pts"]) else None
            for v, gg in (("A", g), ("B", lifted(g))):
                pred = QF.oracle_prediction(gg, with_assign=False)
                nodes, links = pred["nodes"], pred["links"]
                stats[v].append((len(nodes["pos"]), len(links["src"]), int(np.sum(links["long"]))))
                if need(v + "p"):
                    count(v + "p", QE.readout(pred)[0], nt, supp_tree, f)                     # sections = GT pieces (qformat's oracle as it is)
                nodes["section"] = np.zeros_like(nodes["section"])
                if need(v):
                    count(v, QE.readout(pred)[0], nt, supp_tree, f)                       # every node in section 0: as the network is read out
                keep = cap_keep(pred)
                if v == "B" and need("Bk"):
                    count("Bk", QE.readout(kept_subset(pred, keep))[0], nt, supp_tree, f)    # the token budget of the network (K = 512)
                kn = nms_keep(pred, keep)                                                  # then the delivery's close-token step (dir14)
                if need(v + ("kn" if v == "B" else "n")):
                    count(v + ("kn" if v == "B" else "n"), QE.readout(kept_subset(pred, kn))[0], nt, supp_tree, f)
                capped_pred = kept_subset(pred, keep)                                       # the budget contracted (the labels' rule), the step's
                if need(v + ("knd" if v == "B" else "nd")):
                    count(v + ("knd" if v == "B" else "nd"), QE.readout(dropped_subset(capped_pred, kn[keep]))[0], nt, supp_tree, f)   # links dropped
                if v == "B" and only is None:
                    checks += np.array(table_checks(nt, pred["table"]))
                tag = v + ("k" if v == "B" else "")
                if need(tag + "nh"):
                    count(tag + "nh", QE.readout(heads_dropped(capped_pred, kn[keep]))[0], nt, supp_tree, f)     # trained without the step: removed arm heads dropped
                if need(tag + "nl"):
                    count(tag + "nl", QE.readout(label_read(pred, kn, lab_stats[v]))[0], nt, supp_tree, f)       # the step in the training, today's label code
                if need(tag + "nc"):
                    count(tag + "nc", QE.readout(label_read(pred, kn, lab_c[v], uncover=keep & ~kn))[0], nt, supp_tree, f)   # the same, the proposed
                if only is None:
                    collapsed_splits(pred, keep, coll[v])
                    removers(pred, keep, kn, who[v])
                heads = arm_heads(pred)
                removed[v] += [int(keep.sum() - kn.sum()), int(keep.sum()), int((keep[heads] & ~kn[heads]).sum()), int(keep[heads].sum())]
            if need("G"):
                count("G", gt_raw(g), nt, supp_tree, f)
            scenes.append(f.scene)
            f._lane = f._ref = None
            if (n + 1) % 100 == 0:
                print(f"{n + 1} frames, {time.time() - t0:.0f} s", flush=True)
    def pp(x, y):
        return paired(rec[x], rec[y], scenes, a.boot) if rec[x] and rec[y] else None

    out = dict(frames=len(frames), scenes=len(set(scenes)), every=a.every, boot=a.boot, only=sorted(only) if only else None,
               numbers={v: numbers(rec[v]) for v in VARIANTS if rec[v]},
               anc_minus_anh=pp("Anh", "Anc"), bknc_minus_anh=pp("Anh", "Bknc"), 
               b_minus_a=pp("A", "B"), bk_minus_a=pp("A", "Bk"),
               bk_minus_b=pp("B", "Bk"), bkn_minus_an=pp("An", "Bkn"),
               an_minus_a=pp("A", "An"), bkn_minus_bk=pp("Bk", "Bkn"),
               bknd_minus_and=pp("And", "Bknd"), and_minus_a=pp("A", "And"),
               bknd_minus_bk=pp("Bk", "Bknd"),
               bknh_minus_anh=pp("Anh", "Bknh"), bknl_minus_anl=pp("Anl", "Bknl"),
               bknl_minus_bknh=pp("Bknh", "Bknl"), anl_minus_anh=pp("Anh", "Anl"),
               bknh_minus_a=pp("A", "Bknh"), bknl_minus_a=pp("A", "Bknl"),
               bknc_minus_anc=pp("Anc", "Bknc"), bknc_minus_bknh=pp("Bknh", "Bknc"),
               bknc_minus_a=pp("A", "Bknc"), anc_minus_anl=pp("Anl", "Anc"),
               labels_after_step_contracted={v: dict(zip(("links_contracted", "nosrc", "no_target", "splits", "splits_losing_an_arm", "merges", "merges_losing_an_arm"),
                                                         map(int, lab_c[v]))) for v in "AB"},
               labels_after_step={v: dict(zip(("links_contracted", "nosrc", "no_target", "splits", "splits_losing_an_arm", "merges", "merges_losing_an_arm"),
                                              map(int, lab_stats[v]))) for v in "AB"},
               split_groups_before_step={v: dict(splits_two_groups=int(coll[v][0]), with_a_shared_target=int(coll[v][1])) for v in "AB"},
               removed_by={v: dict(zip(("along", "sibling", "other", "heads_along", "heads_sibling", "heads_other"), map(int, who[v]))) for v in "AB"},
               table_checks=dict(frames_same_events=int(checks[0]), plain_nodes_today=int(checks[1]), plain_nodes_lost=int(checks[2])),
               close_token_step={v: dict(removed=int(removed[v][0]), nodes=int(removed[v][1]), arm_heads_removed=int(removed[v][2]),
                                         arm_heads=int(removed[v][3])) for v in "AB"}, bp_minus_ap=pp("Ap", "Bp"),
               table={v: dict(nodes_mean=float(np.mean([s[0] for s in stats[v]])), nodes_max=int(max(s[0] for s in stats[v])),
                              frames_above_512=float(np.mean([s[0] > K_TOKENS for s in stats[v]])), links_mean=float(np.mean([s[1] for s in stats[v]])),
                              long_links_mean=float(np.mean([s[2] for s in stats[v]]))) for v in "AB"},
               duplicates_inside_crossings={v: dict(inside=dup_in[v][0], all=dup_in[v][1]) for v in VARIANTS})
    tag = "crossing_oracle_val" + (f"_every{a.every}" if a.every > 1 else "") + ("_only" if only else "")
    path = os.path.join(a.out, tag + ".json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for v in out["numbers"]:
        print(v, json.dumps({k: round(x, 4) for k, x in out["numbers"][v].items()}))
    for name in ("b_minus_a", "bk_minus_a", "bk_minus_b", "bkn_minus_an", "an_minus_a", "bkn_minus_bk", "bknd_minus_and", "and_minus_a",
                 "bknd_minus_bk", "bknh_minus_anh", "bknl_minus_anl", "bknl_minus_bknh", "anl_minus_anh", "bknh_minus_a", "bknl_minus_a", "bknc_minus_anc", "bknc_minus_bknh", "bknc_minus_a",
                 "anc_minus_anl", "anc_minus_anh", "bknc_minus_anh", "bp_minus_ap"):
        if out[name] is not None:
            print(name, json.dumps({k: [round(d["diff"], 4), round(d["lo"], 4), round(d["hi"], 4)] for k, d in out[name].items()}))
    if only:
        return 0
    print("table", json.dumps(out["table"]))
    print("close-token step", json.dumps(out["close_token_step"]))
    print("table checks", json.dumps(out["table_checks"]))
    for k in ("labels_after_step", "labels_after_step_contracted", "split_groups_before_step", "removed_by"):
        print(k, json.dumps(out[k]))
    print("duplicates inside crossings", json.dumps(out["duplicates_inside_crossings"]))
    print(f"written {path}: {len(frames)} frames, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
