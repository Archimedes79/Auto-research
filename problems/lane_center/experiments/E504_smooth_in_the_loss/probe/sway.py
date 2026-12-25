"""where the heading error of the delivered lanes comes from: the stored results of trained runs, read as the scorer reads them, and read again with one thing put right by the ground truth: the nodes moved
across onto the true lane (`pos`), their directions set to the true lane's (`dir`), both (`pos+dir`). Then the same error by the size of the angle: small angles are sway, large ones are lanes that cross,
turn round or link to the wrong place. A node is put right when a true lane point of its own direction (within 60 deg) lies within 1.5 m; the others stay as they are.
An upper bound of what a loss on places or directions can bring, no verdict. CPU, no network.
    python -P sway.py E499.carried_s0 E499.carried_s1 [--step 3] [--forms "as delivered" pos dir pos+dir] [--out x.json]
With --control <run> ..., one a run and in the same order: the sway of each run against its control on the same frames, paired scene bootstrap, and all pairs pooled."""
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


OWN = (3, 12)                                                                # deg: the share of the length within the first, the mean angle below the second


def by_angle(pred, gt):
    """heading_counts of one frame, additive: (degree metres, metres), columns: the bins of the angle against the nearest true lane of all (the scorer's); then, for the length that has a true lane of its OWN
    direction (within 60 deg and 1.5 m; the nearest such one counts): all of it (the sway), the part below OWN[0], below OWN[1] deg; last: the metres more than 60 deg off the nearest lane, of them those that
    have their own lane beside them (row 0) and all (row 1).
    It cannot see a line that runs parallel beside its lane, length farther away or more than 60 deg off, a wrong branch at a fork: topology F1 and junction F1 have to"""
    raw = QE.to_raw(QE.readout(pred)[0])
    m, t, ln = QE._segments(raw["pts"], QE.STEP)
    gm, gt_, _ = QE._segments(gt["pts"], QE.STEP / 2)
    n = len(BINS) - 1
    out = np.zeros((2, n + 4))
    if len(m) and len(gm):
        dk, jk = cKDTree(gm).query(m, k=min(24, len(gm)), distance_upper_bound=QE.HEAD_NEAR)
        dk, jk = dk.reshape(len(m), -1), jk.reshape(len(m), -1)
        near = np.isfinite(dk)
        cs = np.where(near, (gt_[np.where(near, jk, 0)] * t[:, None]).sum(-1), -2.0)
        ok = near[:, 0]
        a = np.degrees(np.arccos(np.clip(cs[:, 0], -1, 1)))
        for r, w in ((0, a * ln), (1, ln)):
            np.add.at(out[r, :n], np.digitize(a[ok], BINS) - 1, w[ok])
        own = near & (cs > 0.5)
        has = own.any(1)
        a = np.degrees(np.arccos(np.clip(cs[np.arange(len(m)), np.where(own, dk, np.inf).argmin(1)], -1, 1)))
        for c, q in ((n, has), (n + 1, has & (a < OWN[0])), (n + 2, has & (a < OWN[1]))):
            out[:, c] = (a * ln)[q].sum(), ln[q].sum()
        far = ok & (cs[:, 0] <= 0.5)
        out[:, n + 3] = ln[far & has].sum(), ln[far].sum()
    return out


def sway(c, frames):
    """the pooled counts of `by_angle` -> the numbers"""
    n = len(BINS) - 1
    r = lambda x, k=3: round(float(x), k)  # noqa: E731
    return dict(sway_deg=r(c[0, n] / c[1, n]), matched_m_a_frame=r(c[1, n] / frames, 1), within_3_deg=r(c[1, n + 1] / c[1, n]), mean_below_12_deg=r(c[0, n + 2] / c[1, n + 2]),
                over60_beside_its_own_lane=r(c[0, n + 3] / c[1, n + 3]))


def paired(A, B, scene, draws=2000):
    """the per-frame counts of the runs A - B on the same frames: the difference of the sway, 95 % of a paired scene bootstrap"""
    n, S = len(BINS) - 1, np.unique(scene)
    per = [np.stack([sum(c[k][:, n] for k in np.flatnonzero(scene == s)) for s in S]) for c in (A, B)]
    d = lambda i: float(np.subtract(*[(p[i, 0].sum() / p[i, 1].sum()) for p in per]))  # noqa: E731
    g = np.random.default_rng(0)
    b = [d(g.integers(0, len(S), len(S))) for _ in range(draws)]
    return dict(diff=round(d(np.arange(len(S))), 3), lo=round(float(np.percentile(b, 2.5)), 3), hi=round(float(np.percentile(b, 97.5)), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--forms", nargs="+", default=["as delivered", "pos", "dir", "pos+dir"])
    ap.add_argument("--control", nargs="+", default=[])
    ap.add_argument("--out")
    a = ap.parse_args()
    assert len(a.control) in (0, len(a.runs)), "one control a run"
    t0, res, per, scene = time.time(), {}, {}, None
    for run in dict.fromkeys(a.runs + a.control):
        net = os.path.join(BP.RUNS, run)
        F = AD.frames_of("val", AD.gt_splits(net))[::a.step]
        S = AD.LaneSubject(net, "val")
        P, scene = [S.preds[f.token] for f in F], np.array([f.scene for f in F])
        del S
        res[run] = {}
        with QT.lattice(AD.LATTICE):
            for name, pos, turn in (("as delivered", 0, 0), ("pos", 1, 0), ("dir", 0, 1), ("pos+dir", 1, 1)):
                if name not in a.forms:
                    continue
                Q, off = zip(*(put_right(p, f.gt, pos, turn) for p, f in zip(P, F)))
                g = QE.score_frames(list(Q), F, lean=True)["graph"]
                one = [by_angle(q, f.gt) for q, f in zip(Q, F)]
                c = sum(one)
                s, c = sway(c, len(F)), c[:, :len(BINS) - 1]
                r = dict({k: round(float(g[k]), 4) for k in SHOWN}, **s, share_of_error=[round(float(v), 3) for v in c[0] / c[0].sum()], share_of_length=[round(float(v), 3) for v in c[1] / c[1].sum()])
                if name == "as delivered":
                    per[run] = one
                    off = np.concatenate(off)
                    r["nodes_across_m"], r["nodes_angle_deg"] = ([round(float(v), 3) for v in np.percentile(off[:, i], (50, 80, 95))] for i in (0, 1))
                res[run][name] = r
                print(f"{run} {name:<13}", len(F), r, f"{time.time() - t0:.0f} s", flush=True)
    for r, k in zip(a.runs, a.control):
        res[f"{r} - {k}"] = paired(per[r], per[k], scene)
    if len(a.control) > 1:                                                   # a scene's frames of every pair are drawn together
        res["pooled"] = paired(sum((per[r] for r in a.runs), []), sum((per[k] for k in a.control), []), np.tile(scene, len(a.runs)))
    print({k: v for k, v in res.items() if "diff" in v}, "angle bins (deg)", BINS)
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
