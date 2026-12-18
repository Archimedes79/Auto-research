"""do the training labels ask for the links of the delivered junctions? (scratch): python -P labelcheck.py <run> <rows.pkl> [--frames N]
The label step of the training (`lane_tokcache.label_frame`: the one-to-one assignment of the tokens to the true nodes, the target pairs) is run on the VAL
tokens of the dump and compared with the delivered links at the scorer's junctions. Approximation: the dump holds the tokens after the delivery's close-token
step, the training labelled the tokens before it; VAL labels never trained anything, they only show what the label rule says in such a place"""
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
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("rows")
    ap.add_argument("--frames", type=int, default=0)
    a = ap.parse_args(argv)
    rows = pickle.load(open(a.rows, "rb"))
    by = collections.defaultdict(list)
    for r in rows["delivered"]:
        by[r["k"]].append(r)
    net = os.path.join(BP.RUNS, a.run)
    cfg = json.load(open(os.path.join(net, "config.json"), encoding="utf-8"))
    r = DU.read_dump(argparse.Namespace(run=a.run, seed=cfg["seed"], split="val", live=True, every=1), BP.RUNS, 0)
    D = RO.Decode(**cfg["decode"])
    frames = {f.token: f for f in AD.frames_of("val", AD.gt_splits(net))}
    td = LT.TokData("val", res=2.0, feats=False, tables=True)
    where = {t: i for i, t in enumerate(td.tokens)}
    t = collections.defaultdict(collections.Counter)
    tot = collections.Counter()
    pick = range(len(r["fr"])) if not a.frames else np.linspace(0, len(r["fr"]) - 1, a.frames).round().astype(int)
    for i in pick:
        f = r["fr"][i]
        frame, tk = frames[f["token"]], r["toks"][i]
        table = {k: v for k, v in td[where[f["token"]]].items() if k not in ("token", "row")}
        K = len(tk["pos"])
        lab = LC.label_frame({k: np.asarray(tk[k]) for k in ("pos", "dirv", "valid", "e_p")}, table, K=K)
        gt_id, gt_type = lab["gt_id"], lab["gt_type"]
        pos_pairs = {(int(x), int(y)) for x, y in lab["ypair"] if x >= 0}
        dv = RO.decode_variant(f, r["valid"][i], D.link_thr, D.keep_thr, D.none_gate, D.link_thr_long)
        pred = RO.frame_prediction(tk, dv, "rec", D.keep_thr)
        idx = np.flatnonzero(dv["keep"])                                        # kept node -> token
        lk = pred["links"]
        src, dst, lg = np.asarray(lk["src"]).astype(int), np.asarray(lk["dst"]).astype(int), np.asarray(lk["long"]).astype(bool)
        n = len(idx)
        indeg, outdeg = np.bincount(dst, minlength=n), np.bincount(src, minlength=n)
        good = np.array([(int(idx[x]), int(idx[y])) in pos_pairs for x, y in zip(src, dst)], bool)
        tot["links"] += len(src)
        tot["links the labels ask for"] += int(good.sum())
        tot["kept nodes"] += n
        tot["kept nodes with a true node (assigned)"] += int((gt_id[idx] >= 0).sum())
        tot["links from a node without a true node"] += int((gt_id[idx[src]] < 0).sum())
        for row in by.get(frame.k, []):
            tkn = row["tok"]
            if tkn < 0:
                continue
            for side, end, far, deg in (("merge", dst, src, indeg), ("split", src, dst, outdeg)):
                l = np.flatnonzero(end == tkn)
                if len(l) < 2:
                    continue
                key = (side, "hit" if row["hit"] else "false")
                bad = l[~good[l]]
                if not len(bad):
                    t[key]["every link is a target of the labels"] += 1
                else:
                    fa = far[bad]
                    un = gt_id[idx[fa]] < 0
                    t[key]["a link the labels do not ask for: " + ("its far node has no true node" if un.all() else "its far node has a true node" if not un.any() else "mixed")] += 1
                if side == "merge":                                              # the open-end case: a short link from a node without a predecessor
                    op = l[(~lg[l]) & (indeg[src[l]] == 0)]
                    for o in op:
                        s_tok = int(idx[src[o]])
                        name = ("target of the labels" if good[o] else "no target") + ", source " + ("assigned" if gt_id[s_tok] >= 0 else "without a true node") + \
                               f", type label {LC.TYPES[int(gt_type[s_tok])]}"
                        t[("open end", key[1])][name] += 1
    print(a.run, dict(tot), f"share of the links the labels ask for {tot['links the labels ask for'] / tot['links']:.3f}")
    for k in sorted(t):
        n = sum(t[k].values())
        print(f"  {k[0]:8s} {k[1]:5s} n {n:5d}  " + "  |  ".join(f"{name}: {v} ({v / n:.2f})" for name, v in t[k].most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
