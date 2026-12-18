"""the part of the long links (chord > 8 m, the head's second class) in the delivered junctions (scratch): python -P longlinks.py <run> <rows.pkl>
Per delivered junction of the scorer that is a kept node, on each side with two or more links: how many of those links are long, and whether a short one
comes from a node without a predecessor (goes to one without a successor): an open end of a chain beside the link that bridges the gap"""
import argparse
import collections
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import junction_causes as JC  # noqa: E402

AD, BP, DU, RO = JC.AD, JC.BP, JC.DU, JC.RO


def main(argv):
    run, rows = argv[0], pickle.load(open(argv[1], "rb"))
    by = collections.defaultdict(list)
    for r in rows["delivered"]:
        by[r["k"]].append(r)
    net = os.path.join(BP.RUNS, run)
    cfg = json.load(open(os.path.join(net, "config.json"), encoding="utf-8"))
    r = DU.read_dump(argparse.Namespace(run=run, seed=cfg["seed"], split="val", live=True, every=1), BP.RUNS, 0)
    D = RO.Decode(**cfg["decode"])
    frames = {f.token: f for f in AD.frames_of("val", AD.gt_splits(net))}
    t = collections.defaultdict(collections.Counter)
    links = longs = 0
    for i, f in enumerate(r["fr"]):
        frame = frames[f["token"]]
        dv = RO.decode_variant(f, r["valid"][i], D.link_thr, D.keep_thr, D.none_gate, D.link_thr_long)
        pred = RO.frame_prediction(r["toks"][i], dv, "rec", D.keep_thr)
        lk = pred["links"]
        src, dst, lg = np.asarray(lk["src"]).astype(int), np.asarray(lk["dst"]).astype(int), np.asarray(lk["long"]).astype(bool)
        n = len(pred["nodes"]["pos"])
        indeg, outdeg = np.bincount(dst, minlength=n), np.bincount(src, minlength=n)
        links, longs = links + len(src), longs + int(lg.sum())
        for row in by.get(frame.k, []):
            tk = row["tok"]
            if tk < 0:
                continue
            for side, end, far, deg in (("merge", dst, src, indeg), ("split", src, dst, outdeg)):
                l = np.flatnonzero(end == tk)
                if len(l) < 2:
                    continue
                nl = int(lg[l].sum())
                open_end = bool((deg[far[l[~lg[l]]]] == 0).any()) if (~lg[l]).any() else False
                key = f"{min(nl, 2)} long" + (", a short one from an open end" if open_end else "")
                t[(side, "hit" if row["hit"] else "false")][key] += 1
    print(f"{run}: {links} links, {longs} long ({longs / links:.3f})")
    for k in sorted(t):
        tot = sum(t[k].values())
        print(f"  {k[0]:5s} {k[1]:5s} n {tot:5d}  " + "  ".join(f"{name}: {v} ({v / tot:.2f})" for name, v in sorted(t[k].items())))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
