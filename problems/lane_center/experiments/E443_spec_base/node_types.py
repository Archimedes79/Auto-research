"""E443 beside the verdict (diagnostic, VAL, stored dumps, CPU): how well a run's delivered nodes carry the GT node types (entry = stop line,
exit, fork, merge, boundary). Two sources: the token head's seven-way type softmax (the types asked for) and B''s node flags (what the delivered
graph carries today). GT = the training node tables of the VAL frames. A GT node counts as found by type when a delivered node of that type with
an agreeing direction (cos > 0.5) lies within 2 m (one to one, per frame); `any` = some delivered node of any type lies there.

    research py lane_center <this file> <run> [<run> ...]       one block per run (a seed)"""
import pickle
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from lane_center.net.prep import lane_tok_data as LT
from lane_center.net.prep import lane_tokcache as LC
from lane_center.training import bflc_paths as BP

EV = (2, 3, 4, 5, 6)                                   # LC.TYPES: fork, merge, entry, exit, boundary
R = 2.0
data = LT.TokData("val", res=2.0, feats=False, tables=True)
gt = {}
for i in range(len(data)):
    t = data[i]
    gt[t["token"]] = (np.asarray(t["pos"], float), np.asarray(t["dirv"], float), LC.types_of(t["flags"]))


def match(pp, pd, gp, gd):
    """number of one-to-one pairs within R m with agreeing direction"""
    if len(pp) == 0 or len(gp) == 0:
        return 0
    d = np.linalg.norm(pp[:, None] - gp[None], axis=-1)
    ok = (d <= R) & (pd @ gd.T > 0.5)
    r, c = linear_sum_assignment(np.where(ok, d, 1e6))
    return int(ok[r, c].sum())


for run in sys.argv[1:]:
    frames = pickle.load(open(f"{BP.RUNS}/{run}/token_val_live.pkl", "rb"))["frames"]
    assert len(frames) == len(gt), (run, len(frames), len(gt))
    tot = {}
    for f in frames:
        gp, gd, gtyp = gt[f["token"]]
        tn = f["tokens_np"]
        keep = np.asarray(tn["valid"], bool) & (np.asarray(f["pnone"]) < np.float32(0.6))
        pos = np.asarray(f["pos"] if "pos" in f else tn["pos"], float)[keep]
        dirv = np.asarray(tn["dirv"], float)[keep]
        head = 1 + np.asarray(f["ptype"], float)[keep][:, 1:].argmax(1)
        flags = LC.types_of(np.asarray(tn["flags_p"], float)[keep] > 0.5) if keep.any() else np.zeros(0, int)
        for name, ptyp in (("token head", head), ("B' flags", flags)):
            for c in EV:
                g, p = gtyp == c, ptyp == c
                v = tot.setdefault((name, c), np.zeros(4))
                v += (match(pos[p], dirv[p], gp[g], gd[g]), p.sum(), g.sum(), match(pos, dirv, gp[g], gd[g]))
    print(f"--- {run}, VAL {len(gt)} frames, match radius {R:.0f} m")
    for name in ("token head", "B' flags"):
        print(f"{name:11s} {'type':9s} {'GT':>6s} {'pred':>6s} {'precision':>9s} {'recall':>7s} {'any node there':>15s}")
        for c in EV:
            tp, n_p, n_g, found = tot[(name, c)]
            print(f"{'':11s} {LC.TYPES[c]:9s} {int(n_g):6d} {int(n_p):6d} {tp / max(n_p, 1):9.3f} {tp / max(n_g, 1):7.3f} {found / max(n_g, 1):15.3f}", flush=True)
