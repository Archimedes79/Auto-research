"""E491, a probe (no record): the ground truth itself, scored by today's scorer, with and without nodes inside crossings. CPU only, VAL, no network.

    research py lane_center <this file> <out dir> [--every N] [--boot B]

The owner (2026-12-20) asked for a training with nodes inside crossings ("reflect a massive position uncertainty in intersections and preferring
connections between nodes with low lat uncertainty"). Before a training: does the representation alone cost or gain in the scorer's eyes?

Ten predictions of every VAL frame, each read out and scored by the scorer of record (`qgraph_eval.readout` + `graph_counts`, lean, as the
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
  the table checks: per frame, whether the event nodes and their flags of today's table and the lifted one are the same, and how many of today's
     plain nodes are no node of the lifted table (their cell went to a connector point, one node a cell);
  Ap, Bp  A and B with the sections of `oracle_prediction` (one per GT piece): a link between two pieces is a piece of its own, so the two
     connectors that leave one lane are no siblings in the delivered graph and their parallel start counts as duplicate (a read-out effect only);
  G  the lane GT's own pieces as polylines (their points, edges from `succ`), no node table: what the lines themselves score.
B - A, Bk - A, Bk - B, An - A, Bkn - An, Bkn - Bk, And - A, Bknd - And, Bknd - Bk and Bp - Ap are paired by frame with the scene bootstrap. The duplicates (`topo_metrics.dup_counts`: parallel within 0.75 m of a piece that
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
VARIANTS = ("A", "B", "Bk", "An", "Bkn", "And", "Bknd", "Ap", "Bp", "G")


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


def kept_subset(pred, keep):
    """the prediction of the kept nodes with the links contracted over the dropped ones by the labels' own rule (`lane_tok_data.sub_table`: a chain
    of links through dropped nodes becomes one link between its kept ends): the head is trained on such labels, so a perfect head wires across a
    dropped token. A link kept as it was keeps its curve; a contracted link is the Hermite curve of its two nodes with handles 1/3"""
    from lane_center.net.prep.lane_tok_data import sub_table
    nodes, links = pred["nodes"], pred["links"]
    M, L = len(nodes["pos"]), len(links["src"])
    if keep.all():
        return pred
    t = dict(pos=np.asarray(nodes["pos"], float), dirv=np.asarray(nodes["dirv"], float), cell=np.asarray(nodes["cell"]), flags=np.asarray(nodes["flags"]),
             piece=np.asarray(nodes["section"]), sstart=np.zeros(M, bool), src=np.asarray(links["src"], int), dst=np.asarray(links["dst"], int),
             long=np.asarray(links["long"], bool), scale=np.full((L, 2), np.nan), conn=np.zeros(L, bool))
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
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    frames = QE.val_frames()[::a.every]
    t0 = time.time()
    rec = {v: [] for v in VARIANTS}
    stats = {v: [] for v in "AB"}
    removed = {v: np.zeros(4, int) for v in "AB"}
    checks = np.zeros(3, int)                                            # frames with the same event nodes, plain nodes of today's table, of them lost                       # by the close-token step: nodes removed, nodes kept before it; arm heads removed, arm heads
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
                count(v + "p", QE.readout(pred)[0], nt, supp_tree, f)                     # sections = GT pieces (qformat's oracle as it is)
                nodes["section"] = np.zeros_like(nodes["section"])
                count(v, QE.readout(pred)[0], nt, supp_tree, f)                           # every node in section 0: as the network is read out
                keep = cap_keep(pred)
                if v == "B":
                    count("Bk", QE.readout(kept_subset(pred, keep))[0], nt, supp_tree, f)    # the token budget of the network (K = 512)
                kn = nms_keep(pred, keep)                                                  # then the delivery's close-token step (dir14)
                count(v + ("kn" if v == "B" else "n"), QE.readout(kept_subset(pred, kn))[0], nt, supp_tree, f)
                capped_pred = kept_subset(pred, keep)                                       # the budget contracted (the labels' rule), the step's
                count(v + ("knd" if v == "B" else "nd"), QE.readout(dropped_subset(capped_pred, kn[keep]))[0], nt, supp_tree, f)   # links dropped
                if v == "B":
                    checks += np.array(table_checks(nt, pred["table"]))
                heads = arm_heads(pred)
                removed[v] += [int(keep.sum() - kn.sum()), int(keep.sum()), int((keep[heads] & ~kn[heads]).sum()), int(keep[heads].sum())]
            count("G", gt_raw(g), nt, supp_tree, f)
            scenes.append(f.scene)
            f._lane = f._ref = None
            if (n + 1) % 100 == 0:
                print(f"{n + 1} frames, {time.time() - t0:.0f} s", flush=True)
    out = dict(frames=len(frames), scenes=len(set(scenes)), every=a.every, boot=a.boot,
               numbers={v: numbers(rec[v]) for v in VARIANTS},
               b_minus_a=paired(rec["A"], rec["B"], scenes, a.boot), bk_minus_a=paired(rec["A"], rec["Bk"], scenes, a.boot),
               bk_minus_b=paired(rec["B"], rec["Bk"], scenes, a.boot), bkn_minus_an=paired(rec["An"], rec["Bkn"], scenes, a.boot),
               an_minus_a=paired(rec["A"], rec["An"], scenes, a.boot), bkn_minus_bk=paired(rec["Bk"], rec["Bkn"], scenes, a.boot),
               bknd_minus_and=paired(rec["And"], rec["Bknd"], scenes, a.boot), and_minus_a=paired(rec["A"], rec["And"], scenes, a.boot),
               bknd_minus_bk=paired(rec["Bk"], rec["Bknd"], scenes, a.boot),
               table_checks=dict(frames_same_events=int(checks[0]), plain_nodes_today=int(checks[1]), plain_nodes_lost=int(checks[2])),
               close_token_step={v: dict(removed=int(removed[v][0]), nodes=int(removed[v][1]), arm_heads_removed=int(removed[v][2]),
                                         arm_heads=int(removed[v][3])) for v in "AB"}, bp_minus_ap=paired(rec["Ap"], rec["Bp"], scenes, a.boot),
               table={v: dict(nodes_mean=float(np.mean([s[0] for s in stats[v]])), nodes_max=int(max(s[0] for s in stats[v])),
                              frames_above_512=float(np.mean([s[0] > K_TOKENS for s in stats[v]])), links_mean=float(np.mean([s[1] for s in stats[v]])),
                              long_links_mean=float(np.mean([s[2] for s in stats[v]]))) for v in "AB"},
               duplicates_inside_crossings={v: dict(inside=dup_in[v][0], all=dup_in[v][1]) for v in VARIANTS})
    tag = "crossing_oracle_val" + (f"_every{a.every}" if a.every > 1 else "")
    path = os.path.join(a.out, tag + ".json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for v in VARIANTS:
        print(v, json.dumps({k: round(x, 4) for k, x in out["numbers"][v].items()}))
    for name in ("b_minus_a", "bk_minus_a", "bk_minus_b", "bkn_minus_an", "an_minus_a", "bkn_minus_bk", "bknd_minus_and", "and_minus_a",
                 "bknd_minus_bk", "bp_minus_ap"):
        print(name, json.dumps({k: [round(d["diff"], 4), round(d["lo"], 4), round(d["hi"], 4)] for k, d in out[name].items()}))
    print("table", json.dumps(out["table"]))
    print("close-token step", json.dumps(out["close_token_step"]))
    print("table checks", json.dumps(out["table_checks"]))
    print("duplicates inside crossings", json.dumps(out["duplicates_inside_crossings"]))
    print(f"written {path}: {len(frames)} frames, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
