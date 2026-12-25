"""where the heading error of the delivered lanes comes from: the stored results of trained runs, read as the scorer reads them, and read again with one thing put right by the ground truth: the nodes moved
across onto the true lane (`pos`), their directions set to the true lane's (`dir`), both (`pos+dir`). Then the same error by the size of the angle: small angles are sway, large ones are lanes that cross,
turn round or link to the wrong place. A node is put right when a true lane point of its own direction (within 60 deg) lies within 1.5 m; the others stay as they are.
An upper bound of what a loss on places or directions can bring, no verdict. CPU, no network.
    python -P sway.py E499.carried_s0 E499.carried_s1 [--step 3] [--out x.json]"""
import argparse
import json
import os
import time

import numpy as np
from scipy.spatial import cKDTree

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

SHOWN = ("topo_F1", "junction_F1", "F1@0.5", "F1@1.0", "heading_err_deg", "vert100_dp", "dup_frac")
BINS = (0, 3, 6, 12, 25, 60, 181)


def put_right(pred, gt, pos, turn):
    """the prediction with its nodes on the true lane; -> (prediction, across-distances (m) and angles (deg) of the nodes that have a lane)"""
    nd = pred["nodes"]
    p, h = np.asarray(nd["pos"], float), np.asarray(nd["dirv"], float)
    mid, tan, _ = QE._segments(gt["pts"], QE.STEP / 2)
    if not len(p) or not len(mid):
        return pred, np.zeros((0, 2))
    d, j = cKDTree(mid).query(p, k=min(24, len(mid)), distance_upper_bound=1.5)
    d, j = d.reshape(len(p), -1), j.reshape(len(p), -1)
    ok = np.isfinite(d)
    j = np.where(ok, j, 0)
    ok &= (tan[j] * h[:, None]).sum(-1) > 0.5
    has = ok.any(1)
    k = j[np.arange(len(p)), np.where(ok, d, np.inf).argmin(1)]
    g, t = mid[k], tan[k]
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    across = ((p - g) * n).sum(1)
    ang = np.degrees(np.arccos(np.clip((t * h).sum(1), -1, 1)))
    new = dict(nd)
    if pos:
        new["pos"] = np.where(has[:, None], p - across[:, None] * n, p)
    if turn:
        new["dirv"] = np.where(has[:, None], t, h)
    return dict(pred, nodes=new), np.stack([np.abs(across), ang], 1)[has]


def by_angle(pred, gt):
    """heading_counts by the size of the angle: (degree metres, metres) per bin"""
    raw = QE.to_raw(QE.readout(pred)[0])
    m, t, ln = QE._segments(raw["pts"], QE.STEP)
    gm, gt_, _ = QE._segments(gt["pts"], QE.STEP / 2)
    out = np.zeros((2, len(BINS) + 1))
    if len(m) and len(gm):
        # the last two columns: (sway) against the nearest true lane of its OWN direction (within 60 deg, 1.5 m) in place of the nearest of all; (other) the metres more than 60 deg off the nearest lane
        # though a lane of their own direction lies there as well: a crossing or oncoming lane is nearer, the lane itself is right
        dk, jk = cKDTree(gm).query(m, k=min(24, len(gm)), distance_upper_bound=QE.HEAD_NEAR)
        near = np.isfinite(dk)
        cs = np.where(near, (gt_[np.where(near, jk, 0)] * t[:, None]).sum(-1), -2.0)
        own = near & (cs > 0.5)
        has = own.any(1)
        c1 = cs[np.arange(len(m)), np.where(own, dk, np.inf).argmin(1)]
        out[0, -2], out[1, -2] = (np.degrees(np.arccos(np.clip(c1, -1, 1))) * ln)[has].sum(), ln[has].sum()
        far = near[:, 0] & (cs[:, 0] <= 0.5)
        out[0, -1], out[1, -1] = ln[far & has].sum(), ln[far].sum()
        d, j = cKDTree(gm).query(m)
        ok = d <= QE.HEAD_NEAR
        a = np.degrees(np.arccos(np.clip((t[ok] * gt_[j[ok]]).sum(1), -1, 1)))
        b = np.digitize(a, BINS) - 1
        np.add.at(out[0], b, a * ln[ok])
        np.add.at(out[1], b, ln[ok])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    t0, res = time.time(), {}
    for run in a.runs:
        net = os.path.join(BP.RUNS, run)
        F = AD.frames_of("val", AD.gt_splits(net))[::a.step]
        S = AD.LaneSubject(net, "val")
        P = [S.preds[f.token] for f in F]
        del S
        res[run] = {}
        with QT.lattice(AD.LATTICE):
            for name, pos, turn in (("as delivered", 0, 0), ("pos", 1, 0), ("dir", 0, 1), ("pos+dir", 1, 1)):
                Q, off = zip(*(put_right(p, f.gt, pos, turn) for p, f in zip(P, F)))
                g = QE.score_frames(list(Q), F, lean=True)["graph"]
                c = sum(by_angle(q, f.gt) for q, f in zip(Q, F))
                (sway, other), c = (c[0, -2:] / c[1, -2:]), c[:, :-2]
                r = dict({k: round(float(g[k]), 4) for k in SHOWN}, sway_deg=round(float(sway), 3), over60_beside_its_own_lane=round(float(other), 3), share_of_error=[round(float(v), 3) for v in c[0] / c[0].sum()], share_of_length=[round(float(v), 3) for v in c[1] / c[1].sum()])
                if name == "as delivered":
                    off = np.concatenate(off)
                    r["nodes_across_m"], r["nodes_angle_deg"] = ([round(float(v), 3) for v in np.percentile(off[:, i], (50, 80, 95))] for i in (0, 1))
                res[run][name] = r
                print(f"{run} {name:<13}", len(F), r, f"{time.time() - t0:.0f} s", flush=True)
    print("angle bins (deg)", BINS)
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
