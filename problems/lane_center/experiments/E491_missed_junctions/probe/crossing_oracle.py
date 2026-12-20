"""E491, a probe (no record): the ground truth itself, scored by today's scorer, with and without nodes inside crossings. CPU only, VAL, no network.

    research py lane_center <this file> <out dir> [--every N] [--boot B]

The owner (2026-12-20) asked for a training with nodes inside crossings ("reflect a massive position uncertainty in intersections and preferring
connections between nodes with low lat uncertainty"). Before a training: does the representation alone cost or gain in the scorer's eyes?

Six predictions of every VAL frame, each read out and scored by the scorer of record (`qgraph_eval.readout` + `graph_counts`, lean, as the
token read-outs are scored):
  A  `qformat.oracle_prediction` of the frame's lane GT as the champion is trained: the node table of record (`qtargets.node_table`), where points
     of connector segments inside an intersection give no node, so every way through a crossing is one long link; every node in section 0, as the
     network's prediction is read out (`lane_ptok_data.to_pred`: "every node in section 0", so the read-out cuts the pieces at every fork and merge);
  B  the same with `in_intersection` cleared on every segment before the node table (the suppression lifted, as a data loader would do it):
     connectors through a crossing become chains of short links; still one node per 2 m cell;
  Bk B with the token budget of the network (K = 512): in a frame with more nodes, the 512 nearest to the ego are kept (`capped`), the links
     with a dropped end are dropped;
  Ap, Bp  A and B with the sections of `oracle_prediction` (one per GT piece): a link between two pieces is a piece of its own, so the two
     connectors that leave one lane are no siblings in the delivered graph and their parallel start counts as duplicate (a read-out effect only);
  G  the lane GT's own pieces as polylines (their points, edges from `succ`), no node table: what the lines themselves score.
B - A, Bk - A, Bk - B and Bp - Ap are paired by frame with the scene bootstrap. The duplicates (`topo_metrics.dup_counts`: parallel within 0.75 m of a piece that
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
VARIANTS = ("A", "B", "Bk", "Ap", "Bp", "G")


def lifted(g):
    """the lane graph with `in_intersection` cleared on every segment (nothing else changed)"""
    h = copy.deepcopy(g)
    for p in h["pieces"]:
        for s in p.get("segments", []):
            s["in_intersection"] = False
    return h


def capped(pred, k=K_TOKENS):
    """the prediction with at most k nodes: the k nearest to the ego kept (a stand-in for the network's top-K by existence, which falls with range),
    the links with a dropped end dropped; a prediction of k nodes or fewer is returned as it is"""
    nodes, links = pred["nodes"], pred["links"]
    M = len(nodes["pos"])
    if M <= k:
        return pred
    keep = np.zeros(M, bool)
    keep[np.argsort(np.linalg.norm(nodes["pos"], axis=1), kind="stable")[:k]] = True
    new = -np.ones(M, int)
    new[keep] = np.arange(k)
    lk = keep[links["src"]] & keep[links["dst"]]
    out_nodes = {key: np.asarray(v)[keep] for key, v in nodes.items()}
    out_links = {key: (np.asarray(v)[lk] if key != "curves" else [c for c, f in zip(v, lk) if f]) for key, v in links.items()}
    out_links["src"], out_links["dst"] = new[links["src"][lk]], new[links["dst"][lk]]
    return dict(pred, nodes=out_nodes, links=out_links)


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
                if v == "B":
                    count("Bk", QE.readout(capped(pred))[0], nt, supp_tree, f)               # the token budget of the network (K = 512)
            count("G", gt_raw(g), nt, supp_tree, f)
            scenes.append(f.scene)
            f._lane = f._ref = None
            if (n + 1) % 100 == 0:
                print(f"{n + 1} frames, {time.time() - t0:.0f} s", flush=True)
    out = dict(frames=len(frames), scenes=len(set(scenes)), every=a.every, boot=a.boot,
               numbers={v: numbers(rec[v]) for v in VARIANTS},
               b_minus_a=paired(rec["A"], rec["B"], scenes, a.boot), bk_minus_a=paired(rec["A"], rec["Bk"], scenes, a.boot),
               bk_minus_b=paired(rec["B"], rec["Bk"], scenes, a.boot), bp_minus_ap=paired(rec["Ap"], rec["Bp"], scenes, a.boot),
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
    for name in ("b_minus_a", "bk_minus_a", "bk_minus_b", "bp_minus_ap"):
        print(name, json.dumps({k: [round(d["diff"], 4), round(d["lo"], 4), round(d["hi"], 4)] for k, d in out[name].items()}))
    print("table", json.dumps(out["table"]))
    print("duplicates inside crossings", json.dumps(out["duplicates_inside_crossings"]))
    print(f"written {path}: {len(frames)} frames, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
