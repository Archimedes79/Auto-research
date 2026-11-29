"""lateral_eval (D175): how far a run's nodes lie from the lane centre, measured across the line, on VAL: the node head's positions (what the node loss
sees) and the delivered ones after the map snap, split by the angle of the GT line to the grid axes. A diagnostic beside the run's record (the evaluation
step reports the graph numbers; these numbers are not in result.json).

    python -P -m lane_center.evaluation.lateral_eval <run> [<run> ...]       (GPU; with the module path: README.md)

The nodes: the tokens the head keeps (p_none < 0.6, valid) whose nearest point of the GT centre lines (resampled every 0.1 m) lies within 2 m and whose
heading agrees with the line (cosine above 0.8); the matched share of the kept tokens is reported. Per stage (`node head`, `after snap`) and per bin (`all`;
`axis`: the line within 20 deg of a grid axis; `diag`: 20 - 70 deg): n, median, 25th percentile, the share within 0.15 m and the share above 0.5 m of the
distance across the line. `snap_along`: how far the snap moves a node along its line (the shift projected on the GT tangent at the node head's match),
median over the nodes matched at the node head, and over those the head types as an event (fork, merge, entry, exit, boundary). Writes
<runs>/<run>/lateral_eval.json; reads the lane GT (an evaluation, never a step of a run). Test: evaluation/tests/test_jtoken_eval.py (test_lateral)."""
import argparse
import json
import os

import numpy as np
import torch
from scipy.spatial import cKDTree

from lane_center.training import bflc_paths as BP
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.model import lane_net as LN
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import map_store as MST

NEAR, COS, AXIS_DEG, KEEP = 2.0, 0.8, 20.0, 0.6      # the match radius (m), the heading cosine, the half width of an axis bin (deg), the read-out's keep rule
CLOSE, FAR = 0.15, 0.5                               # the shares within CLOSE and above FAR metres across the line


def truth(gt, step=0.1):
    """the GT centre lines of a frame -> (points (m, 2), unit tangents (m, 2)) every `step` m, or None"""
    parts, tans = [], []
    for p in gt["pts"]:
        p = np.asarray(p, float)[:, :2]
        if len(p) < 2:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.r_[np.arange(0, s[-1], step), s[-1]]
        q = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]
        g = np.gradient(q, axis=0)
        parts.append(q)
        tans.append(g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9))
    return (np.vstack(parts), np.vstack(tans)) if parts else None


def across(pos, dirv, G, TG):
    """nodes pos / dirv (n, 2) against the GT points G and their unit tangents TG (m, 2) -> ok (n,) matched (within NEAR, heading cosine above COS), lat (n,)
    the distance across the line at the nearest point, diag (n,) the line 20 - 70 deg to the grid axes, t (n, 2) the tangent there"""
    d, j = cKDTree(G).query(pos)
    t = TG[j]
    ok = (d <= NEAR) & ((np.asarray(dirv, float) * t).sum(1) > COS)
    v = pos - G[j]
    lat = np.abs(t[:, 0] * v[:, 1] - t[:, 1] * v[:, 0])
    ang = np.degrees(np.arctan2(np.abs(t[:, 1]), np.abs(t[:, 0])))
    return ok, lat, np.minimum(ang, 90.0 - ang) >= AXIS_DEG, t


def stats(lat, diag):
    """per bin (all / axis / diag): n, median, p25, within_015, over_05"""
    out = {}
    for name, m in (("all", np.ones(len(lat), bool)), ("axis", ~diag), ("diag", diag)):
        a = lat[m]
        out[name] = (dict(n=int(len(a)), median=float(np.median(a)), p25=float(np.percentile(a, 25)), within_015=float(np.mean(a <= CLOSE)),
                          over_05=float(np.mean(a > FAR))) if len(a) else dict(n=0))
    return out


def evaluate(run, runs=None, dev="cuda"):
    runs = runs or BP.RUNS
    net = LN.LaneNet.from_checkpoint(os.path.join(runs, run, "model.pt"), dev)[0]
    store = MST.load("val") if net.head.amap else None
    frames = QE.val_frames()
    data = LLD.LiveData("val", 0, "e292_a", tables=False)                     # the inputs in the order of the VAL frames (asserted against the stored cache)
    rows = {"node head": [], "after snap": []}
    shift, n_kept = [], 0
    with torch.no_grad():
        for i, fr in enumerate(frames):
            tr = truth(fr.gt)
            if tr is None:
                continue
            G, TG = tr
            maps = MST.batch_maps([store[fr.token]])[0] if store is not None else None
            out, tk = net(data[i]["x"][None].to(dev), maps)
            pt = out["types"].float().softmax(-1)[0]
            keep = (pt[:, 0] < KEEP).cpu().numpy() & tk["valid"][0].cpu().numpy()
            n_kept += int(keep.sum())
            d0 = tk["dirv"][0].cpu().numpy()[keep]
            event = (pt[:, 1:].argmax(-1) >= 1).cpu().numpy()[keep]                 # the most probable type is not a lane point
            p0, p1 = tk["pos"][0].cpu().numpy()[keep], net.delivered(tk, out)["pos"][0].cpu().numpy()[keep]
            for name, p in (("node head", p0), ("after snap", p1)):
                ok, lat, diag, t = across(p, d0, G, TG)
                rows[name].append(np.c_[lat[ok], diag[ok]])
                if name == "node head":
                    shift.append(np.c_[np.abs(((p1 - p0) * t).sum(1))[ok], event[ok]])
    res = dict(run=run, kept=n_kept)
    for name, a in rows.items():
        a = np.vstack(a)
        res[name] = dict(stats(a[:, 0], a[:, 1] > 0.5), matched_share=len(a) / max(n_kept, 1))
    s = np.vstack(shift)
    res["snap_along"] = dict(median=float(np.median(s[:, 0])), events=int(s[:, 1].sum()),
                             median_events=float(np.median(s[s[:, 1] > 0.5, 0])) if (s[:, 1] > 0.5).any() else None)
    path = os.path.join(runs, run, "lateral_eval.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run names below the run root")
    for run in ap.parse_args(argv).runs:
        print(json.dumps(evaluate(run)), flush=True)


if __name__ == "__main__":
    main()
