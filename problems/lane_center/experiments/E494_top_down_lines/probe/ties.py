"""Diagnostic, no record (VAL, stored graphs, CPU only): why a stored road graph has false and missed junctions, and what keeping a tie only where the lane
head flags a fork or a merge would give.

    python3 -m research py lane_center <this file> <run> <graphs pkl>          e.g. runs/E494.lines_s0 runs/E494.lines_s0/lines_tokens/road_val_lines.pkl

The junction points are the scorer's own (the helpers of E490's `junction_causes4.py`). The gate: at a node with two or more incoming (outgoing) edges and no
node of the run's token dump with existence 0.5 or more and merge (split) flag 0.5 or more within 3 m, only the edge that continues the other side's heading
stays; the cut-off piece is trimmed from the cut while it runs within 1 m of another piece. 0.5 is the read-out's own mark threshold, not tuned. VAL was looked
at before the gate was thought of: no number of this file is a result."""
import importlib.util
import os
import pickle
import sys

import numpy as np
from scipy.spatial import cKDTree

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import qgraph_eval as QE
from lane_center.evaluation import road_score as RS
from lane_center.evaluation.lane_task import measures as MS
from lane_center.evaluation.lane_task.geometry import LaneGraph
from lane_center.net.model import qthin as QTH
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("jc", os.path.join(_here, "..", "..", "E490_open_end_layer", "diagnostic", "junction_causes4.py"))
jc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jc)

FLAG, NEAR_MARK, TRIM = 0.5, 3.0, 1.0


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def classify(graphs, frames):
    """counts of the false delivered and the missed true junctions by cause, and the junction F1 if a class alone were removed or found"""
    ds, box = QE.CFG.topo.get("ds", 1.0), QE.CFG.box
    false, missed, dp, dg = {}, {}, [], []
    tp = n_p = n_g = 0

    def add(d, k):
        d[k] = d.get(k, 0) + 1

    with QT.lattice(AD.LATTICE):
        for fr in frames:
            gt = getattr(fr, "gt", fr)
            gx, ge = LaneGraph.of({"pts": gt["pts"], "edges": gt.get("edges")}).point_graph(ds)
            px, pe = LaneGraph.of(QE.to_raw(RS.chains(graphs[fr.token]))).point_graph(ds)
            jp, jg = jc.junction_ids(px, pe, box), jc.junction_ids(gx, ge, box)
            m = MS.match_1to1(px[jp], gx[jg], 3.0)
            tp, n_p, n_g = tp + len(m), n_p + len(jp), n_g + len(jg)
            (gsucc, gpred), (psucc, ppred) = jc.adj_of(len(gx), ge), jc.adj_of(len(px), pe)
            gtree, ptree = cKDTree(gx) if len(gx) else None, cKDTree(px) if len(px) else None
            if gtree is not None and len(px):
                dp.append(gtree.query(px[(np.abs(px) < QE.BOX).all(1)])[0])
            if ptree is not None and len(gx):
                dg.append(ptree.query(gx[(np.abs(gx) < QE.BOX).all(1)])[0])
            mp, mg = set(m[:, 0].tolist()), set(m[:, 1].tolist())
            free_p, free_g = [i for i in range(len(jp)) if i not in mp], [i for i in range(len(jg)) if i not in mg]
            far = MS.match_1to1(px[jp[free_p]], gx[jg[free_g]], 10.0)
            disp_p, disp_g = {free_p[a] for a in far[:, 0]}, {free_g[b] for b in far[:, 1]}
            for i in free_p:
                j = jp[i]
                if len(jg) and (np.linalg.norm(gx[jg] - px[j], axis=1) <= 3.0).any():
                    add(false, "double (a true one within 3 m, taken)")
                elif i in disp_p:
                    add(false, "displaced (true one 3-10 m away)")
                else:
                    sides = [jc.arms_of(px, adj, j, gtree, np.zeros(len(gx), int)) for adj in (psucc, ppred) if len(adj[j]) >= 2]
                    add(false, "none near: " + jc.structure_of(sides)[0])
            for i in free_g:
                g = jg[i]
                if i in disp_g:
                    add(missed, "displaced (delivered one 3-10 m away)")
                elif len(jp) and (np.linalg.norm(px[jp] - gx[g], axis=1) <= 3.0).any():
                    add(missed, "shared (delivered one taken)")
                else:
                    k = jc.gt_arms_missing(gx, gsucc, gpred, g, ptree)[0]
                    add(missed, "arms all there, not tied" if k == 0 else "one arm missing" if k == 1 else "two or more arms missing")

    def f1(t, p, g):
        return 2 * t / max(p + g, 1)

    dp, dg = np.concatenate(dp), np.concatenate(dg)
    print("junctions delivered %d, true %d, matched %d: P %.3f R %.3f F1 %.4f" % (n_p, n_g, tp, tp / n_p, tp / n_g, f1(tp, n_p, n_g)))
    print("delivered points off the true lanes: >0.5 m %.3f, >1 m %.3f, >2 m %.3f | true points not reached: >1 m %.3f, >2 m %.3f"
          % ((dp > 0.5).mean(), (dp > 1).mean(), (dp > 2).mean(), (dg > 1).mean(), (dg > 2).mean()))
    for head, d, make in (("FALSE junctions (share of false; F1 if this class were removed)", false, lambda v: f1(tp, n_p - v, n_g)),
                          ("MISSED junctions (share of missed; F1 if this class were found)", missed, lambda v: f1(tp + v, n_p + v, n_g))):
        print(head)
        for k, v in sorted(d.items(), key=lambda t: -t[1]):
            print("  %-42s %5d %.2f  %.4f" % (k, v, v / sum(d.values()), make(v)))


def gate(g, t, keep_tie=None):
    """the graph with the unflagged ties cut (module docstring); t: the frame's tokens of the run's token dump. keep_tie(j, flag) -> bool: another decision than
    the flag rule for the tie at node j (flag QTH.SPLIT or QTH.MERGE), `probe/tie_head.py`"""
    pts = g["pts"]
    succ, pred = [[] for _ in range(len(pts))], [[] for _ in range(len(pts))]
    for i, j in np.asarray(g["edges"], int):
        succ[i].append(int(j))
        pred[j].append(int(i))
    ok = None if keep_tie else t["valid"] & (t["e_p"] >= 0.5)

    def flagged(j, flag):
        near = ok & (np.linalg.norm(t["pos"] - pts[j], axis=1) <= NEAR_MARK)
        return near.any() and t["flags_p"][near][:, flag].max() >= FLAG

    marked = keep_tie or flagged

    def far(adj, a, k=4):
        for _ in range(k):
            if not adj[a]:
                break
            a = adj[a][0]
        return a

    drop, stubs = set(), []
    for j in range(len(pts)):
        if len(pred[j]) >= 2 and not marked(j, QTH.MERGE):
            d = unit(pts[far(succ, j)] - pts[j]) if succ[j] else 0 * pts[j]
            keep = pred[j][int(np.argmax([float(unit(pts[j] - pts[far(pred, u)]) @ d) for u in pred[j]]))]
            for u in pred[j]:
                if u != keep:
                    drop.add((u, j))
                    stubs.append((u, pred))
        if len(succ[j]) >= 2 and not marked(j, QTH.SPLIT):
            d = unit(pts[j] - pts[far(pred, j)]) if pred[j] else 0 * pts[j]
            keep = succ[j][int(np.argmax([float(unit(pts[far(succ, v)] - pts[j]) @ d) for v in succ[j]]))]
            for v in succ[j]:
                if v != keep:
                    drop.add((j, v))
                    stubs.append((v, succ))
    gone = set()
    if stubs:
        tree = cKDTree(pts)
        for a, adj in stubs:
            chain = [a]
            while len(adj[chain[-1]]) == 1 and len(chain) < 200:
                chain.append(adj[chain[-1]][0])
            own = set(chain)
            for i in chain:                                   # the cut-off piece, from the cut: its points beside another piece go
                if not any(k not in own and k not in gone for k in tree.query_ball_point(pts[i], TRIM)):
                    break
                gone.add(i)
    edges = [x for x in np.asarray(g["edges"], int).tolist() if tuple(x) not in drop and x[0] not in gone and x[1] not in gone]
    return dict(g, edges=np.array(edges, int).reshape(-1, 2))


def main(argv):
    run, path = argv
    net = BP.resolve(run)
    frames = AD.frames_of("val", AD.gt_splits(net))
    with open(BP.resolve(path), "rb") as f:
        graphs = pickle.load(f)
    with open(os.path.join(net, "token_val_live.pkl"), "rb") as f:
        tokens = {x["token"]: x["tokens_np"] for x in pickle.load(f)["frames"]}
    classify(graphs, frames)
    base, base_rec = RS.score({t: RS.chains(g) for t, g in graphs.items()}, frames)
    cut, rec = RS.score({fr.token: RS.chains(gate(graphs[fr.token], tokens[fr.token])) for fr in frames}, frames)
    for name, num in (("as stored", base), ("tie only with a flag", cut)):
        print("%-22s topo F1 %.4f  junction F1 %.4f (P %.3f R %.3f)  F1@1.0 %.4f  lanes %.4f  dup %.4f"
              % (name, num["topo_F1"], num["junction_F1"], num["junction_P"], num["junction_R"], num["F1@1.0"], num["lanes_found"], num["dup_frac"]))
    jd, td = RS.junction_delta(rec, base_rec, frames), QE.paired(rec, base_rec, frames)["topo_F1"]
    print("gate minus stored: junction %+.4f (%+.4f .. %+.4f), topo %+.4f (%+.4f .. %+.4f)" % (jd["diff"], jd["lo"], jd["hi"], td["diff"], td["lo"], td["hi"]))


if __name__ == "__main__":
    main(sys.argv[1:])
