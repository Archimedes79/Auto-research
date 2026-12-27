"""The doubles: kept points beside the owner of a lane point. Can the network tell the double from the owner, and where does the double lie? TRAIN and VAL frames, CPU, about 0.4 s a frame, no training.

    python -P doubles.py <split> <step> <run> [<run> ...] [--out f.json]

`without_rules.py` read NOT LEARNED: without the rules the network makes the doubles on known roads too. The labels name ONE token the owner of a ground-truth point: in the order of the node head's existence each token takes the
nearest free point within 1.5 m of its direction. The ground-truth points lie every 2 m along a lane, counted from the lane's start; the network's points have no such count (the node loss has no term along the lane).

A pair = a token that is valid and owns nothing, and the nearest owner within 1.5 m in the same direction. Of the pairs, on the head without the rules:
    told        p_none(double) > p_none(owner): the share in which the head puts the two in the labels' order (0.5 = it cannot tell)
    both kept   both pass the read-out's threshold: the double is delivered
    along       the double lies more along the lane than across it; and the medians of both distances
    phase       the double is NEARER to its ground-truth point than the owner is: the label went by existence against the place
THE READING, written before the numbers (2026-12-27), on TRAIN, the mean of the runs, over the pairs of which the OWNER is kept:
    told >= 0.95   it knows which one is the double: the labels are sound, their force is not (as a target the double is right today, as a point it is none x 0.25): one owner (`one_owner` 1) is the change to train.
    told <  0.80   which one owns is arbitrary to the network: no training on this order of the labels; the choice must come from the network itself (a matching by its own probabilities) or the points must be thinned BEFORE the
                   labels are made (`token_nms`, E481: +0.014).
    between        both hold in part: the thinned points in the forward together with one owner."""
import argparse
import json
import os
import warnings

import numpy as np
import torch

from lane_center.net.model import lane_net as LN
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import lane_tokcache as LC
from lane_center.training import bflc_paths as BP


def pairs(net, d):
    with torch.no_grad():
        tk = net.tokens(d["x"][None], nms=False)[1]
        none = net.head(LN.head_batch(tk, None))["types"].softmax(-1)[0, :, 0].numpy()
    t, T = {k: v[0] for k, v in LLD.host_tokens(tk).items()}, d["table"]
    K = len(t["valid"])
    near, dist = LC.near_matrix(t["pos"], t["dirv"], t["valid"], T["pos"], T["dirv"])
    gid = np.asarray(LC.assign_greedy(near, dist, K)[0])
    own = np.flatnonzero(gid >= 0)
    out = []
    for i in np.flatnonzero(t["valid"] & (gid < 0)):
        v = t["pos"][own] - t["pos"][i]
        r = np.linalg.norm(v, axis=1)
        ok = (r < 1.5) & (t["dirv"][own] @ t["dirv"][i] > 0.5)
        if not ok.any():
            continue
        k = int(np.argmin(np.where(ok, r, 9.0)))
        o, g = own[k], gid[own[k]]
        u = t["dirv"][o] / max(np.linalg.norm(t["dirv"][o]), 1e-6)
        a = abs(float(v[k] @ u))
        out.append((none[i], none[o], a, float(np.sqrt(max(r[k] ** 2 - a * a, 0.0))), np.linalg.norm(t["pos"][i] - T["pos"][g]) < np.linalg.norm(t["pos"][o] - T["pos"][g]), t["e_p"][i] < t["e_p"][o]))
    return out


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=("train", "val"))
    ap.add_argument("step", type=int)
    ap.add_argument("run", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3")))
    res = {}
    for run in a.run:
        net, ck = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, run, "model.pt"), "cpu", 512)
        net.head.skip = net.head.gap = net.head.ends = None
        data = LLD.LiveData(a.split, 0, ck["args"]["ident"], carried=net.b.carried)
        ii = range(0, len(data), a.step)
        p = np.array([q for i in ii for q in pairs(net, data[i])], float)
        thr = RO.D115.keep_thr
        res[run] = {}
        for what, m in (("the owner is kept", p[:, 1] < thr), ("both kept", (p[:, 1] < thr) & (p[:, 0] < thr))):
            q = p[m]
            res[run][what] = dict(pairs_a_frame=round(len(q) / len(ii), 2), told=round(float((q[:, 0] > q[:, 1]).mean()), 3), told_clearly=round(float((q[:, 0] > q[:, 1] + 0.1).mean()), 3),
                                  both_kept=round(float((q[:, 0] < thr).mean()), 3), p_none_double=round(float(np.median(q[:, 0])), 3), p_none_owner=round(float(np.median(q[:, 1])), 3),
                                  along=round(float((q[:, 2] > q[:, 3]).mean()), 3), m_along=round(float(np.median(q[:, 2])), 2), m_across=round(float(np.median(q[:, 3])), 2),
                                  phase=round(float(q[:, 4].mean()), 3), weaker=round(float(q[:, 5].mean()), 3))
        print(a.split, len(ii), "frames", run, json.dumps(res[run]), flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
