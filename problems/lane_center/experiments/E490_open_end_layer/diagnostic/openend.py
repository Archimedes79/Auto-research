"""where the open end of a false merge lies against the chain it joins (scratch): python -P openend.py <run> <rows.pkl>
For every delivered junction that is a kept node with a short incoming link from a node without a predecessor (i' -> j) and another incoming link from a
node that has one (i -> j): the place of i' in the frame of the link i -> j (along it from i, and sideways)"""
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
    vals = collections.defaultdict(list)
    for i, f in enumerate(r["fr"]):
        frame = frames[f["token"]]
        dv = RO.decode_variant(f, r["valid"][i], D.link_thr, D.keep_thr, D.none_gate, D.link_thr_long)
        pred = RO.frame_prediction(r["toks"][i], dv, "rec", D.keep_thr)
        lk, nd = pred["links"], pred["nodes"]
        pos = np.asarray(nd["pos"], float).reshape(-1, 2)
        src, dst, lg = np.asarray(lk["src"]).astype(int), np.asarray(lk["dst"]).astype(int), np.asarray(lk["long"]).astype(bool)
        indeg = np.bincount(dst, minlength=len(pos))
        for row in by.get(frame.k, []):
            j = row["tok"]
            if j < 0:
                continue
            l = np.flatnonzero(dst == j)
            if len(l) < 2:
                continue
            opens = [x for x in l if not lg[x] and indeg[src[x]] == 0]
            goes = [x for x in l if indeg[src[x]] >= 1]
            if not opens or not goes:
                continue
            key = "hit" if row["hit"] else "false"
            for o in opens:
                g = goes[int(np.argmin([np.linalg.norm(pos[src[x]] - pos[src[o]]) for x in goes]))]   # the continuing link whose source is nearest
                a, b, c = pos[src[g]], pos[j], pos[src[o]]
                d = b - a
                n = np.linalg.norm(d)
                if n < 1e-6:
                    continue
                d = d / n
                along, side = float((c - a) @ d), float(abs((c - a) @ np.array([-d[1], d[0]])))
                frac = along / n
                where = ("between i and j, within 1 m of the link" if 0.15 < frac < 0.85 and side <= 1.0 else
                         "beside i (within 1.5 m of it)" if np.linalg.norm(c - a) <= 1.5 else
                         "beside j (within 1.5 m of it)" if np.linalg.norm(c - b) <= 1.5 else
                         "behind i, within 1 m of the line" if frac <= 0.15 and side <= 1.0 else
                         "off to the side (1 to 2.5 m)" if side <= 2.5 else "farther off")
                t[key][where + (", link i -> j long" if lg[g] else "")] += 1
                vals[key].append((n, np.linalg.norm(c - a), side))
    for key in sorted(t):
        n = sum(t[key].values())
        v = np.array(vals[key])
        print(f"{run} open ends at {key} merges: {n}; median length of i -> j {np.median(v[:, 0]):.2f} m, of i' to i {np.median(v[:, 1]):.2f} m, sideways {np.median(v[:, 2]):.2f} m")
        for name, c in t[key].most_common():
            print(f"    {c:5d} ({c / n:.2f})  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
