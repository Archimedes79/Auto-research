"""the node a chain jumped over, against the labels and the head's probabilities (scratch): python -P between.py <run> <rows.pkl>
The cases of openend.py's "between": j has a short link from i' (no predecessor) and a short link from i (has one), and i' lies between i and j. For each:
what the label step says of i' and of the three pairs, and the head's probability of the missing link i -> i'"""
import argparse
import collections
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import junction_causes as JC  # noqa: E402
from lane_center.net.prep import lane_tok_data as LT  # noqa: E402
from lane_center.net.prep import lane_tokcache as LC  # noqa: E402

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
    td = LT.TokData("val", res=2.0, feats=False, tables=True)
    where = {t: i for i, t in enumerate(td.tokens)}
    t = collections.Counter()
    lab_i = collections.Counter()
    pm, pj, po, pn, ep = [], [], [], [], []
    for i, f in enumerate(r["fr"]):
        frame, tk = frames[f["token"]], r["toks"][i]
        rws = [x for x in by.get(frame.k, []) if x["tok"] >= 0 and not x["hit"]]
        if not rws:
            continue
        dv = RO.decode_variant(f, r["valid"][i], D.link_thr, D.keep_thr, D.none_gate, D.link_thr_long)
        pred = RO.frame_prediction(tk, dv, "rec", D.keep_thr)
        idx = np.flatnonzero(dv["keep"])
        lk, nd = pred["links"], pred["nodes"]
        pos = np.asarray(nd["pos"], float).reshape(-1, 2)
        src, dst, lg = np.asarray(lk["src"]).astype(int), np.asarray(lk["dst"]).astype(int), np.asarray(lk["long"]).astype(bool)
        indeg = np.bincount(dst, minlength=len(pos))
        table = {k: v for k, v in td[where[f["token"]]].items() if k not in ("token", "row")}
        lab = LC.label_frame({k: np.asarray(tk[k]) for k in ("pos", "dirv", "valid", "e_p")}, table, K=len(tk["pos"]))
        gt_id = lab["gt_id"]
        pairs = {(int(x), int(y)) for x, y in lab["ypair"] if x >= 0}
        c = f["cand"]
        cp = {(int(x), int(y)): float(q) for x, y, q in zip(c["src"], c["dst"], c["p"])}
        real = {(int(x), int(y)): float(q) for x, y, q in zip(dv["rec"]["src"], dv["rec"]["dst"], dv["rec"]["p"])}
        pnone = np.asarray(f["pnone"], float)
        for row in rws:
            j = row["tok"]
            l = np.flatnonzero(dst == j)
            opens = [x for x in l if not lg[x] and indeg[src[x]] == 0]
            goes = [x for x in l if indeg[src[x]] >= 1 and not lg[x]]
            if not opens or not goes:
                continue
            for o in opens:
                g = goes[int(np.argmin([np.linalg.norm(pos[src[x]] - pos[src[o]]) for x in goes]))]
                a, b, cc = pos[src[g]], pos[j], pos[src[o]]
                d = b - a
                n = np.linalg.norm(d)
                if n < 1e-6:
                    continue
                d = d / n
                frac, side = float((cc - a) @ d) / n, float(abs((cc - a) @ np.array([-d[1], d[0]])))
                if not (0.15 < frac < 0.85 and side <= 1.0):
                    continue
                ti, to, tj = int(idx[src[g]]), int(idx[src[o]]), int(idx[j])
                t["cases"] += 1
                lab_i["i' " + ("has a true node" if gt_id[to] >= 0 else "has no true node") + "; labels ask for: " +
                      ", ".join(name for name, pr in (("i -> i'", (ti, to)), ("i' -> j", (to, tj)), ("i -> j", (ti, tj))) if pr in pairs) or "none of the three"] += 1
                pm.append(cp.get((ti, to), 0.0))
                pj.append(real.get((ti, tj), cp.get((ti, tj), 0.0)))
                po.append(real.get((to, tj), cp.get((to, tj), 0.0)))
                pn.append(float(pnone[to]))
                ep.append(float(np.asarray(tk["e_p"])[to]))
    n = t["cases"]
    pm, pj, po, pn, ep = map(np.array, (pm, pj, po, pn, ep))
    print(f"{run}: {n} jumped-over nodes at false merges")
    for name, c in lab_i.most_common():
        print(f"   {c:5d} ({c / n:.2f})  {name}")
    q = lambda v: "  ".join(f"{x:.2f}" for x in np.percentile(v, [10, 25, 50, 75, 90]))  # noqa: E731
    print("   percentiles 10 / 25 / 50 / 75 / 90")
    print("   head's probability of the missing link i -> i' (0 = below 0.05, not stored):", q(pm), f"  share below 0.05: {np.mean(pm < 0.05):.2f}, 0.05 to 0.3: {np.mean((pm >= 0.05) & (pm < 0.3)):.2f}")
    print("   of the delivered link i -> j:", q(pj), "   of i' -> j:", q(po))
    print("   p_none of i' (kept below 0.6):", q(pn), "   node head's existence of i':", q(ep))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
