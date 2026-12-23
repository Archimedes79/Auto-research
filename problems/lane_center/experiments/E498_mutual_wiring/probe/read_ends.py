"""E498, question 2 and the readings (a), (c), (e): the control and the trained two-sided wiring, each as delivered and with E490's open-end layer (its settings, nothing tuned), and the two-sided network
decoded by its source side alone. One forward per form, VAL, the champion's decode, the problem's scorer, paired scene bootstrap. A diagnostic, no record.
    python -P read_ends.py [--seed 0] [--step 1] [--dev cuda] [--out x.json]"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import jtoken_eval as JE
from lane_center.evaluation import lane_predict as LPR
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.model import jtoken as JK
from lane_center.net.model import lane_net as LN
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

ENDS = dict(sigma=0.01, flag=0.5, t_short=0.3, t_long=0.2, keep=0.6)             # E490's open-end layer
AGREE = JK.agree
FORMS = (("base", 0, None, True), ("base + ends", 0, ENDS, True), ("mutual", 1, None, True), ("mutual + ends", 1, ENDS, True), ("mutual, source side", 1, None, False))
PAIRS = (("mutual", "base"), ("mutual + ends", "base + ends"), ("mutual", "base + ends"), ("base + ends", "base"), ("mutual + ends", "mutual"), ("mutual", "mutual, source side"))


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(3)
    dirs = [os.path.join(BP.RUNS, f"{r}_s{a.seed}") for r in ("E489.tracer", "E498.mutual")]
    nets = [LN.LaneNet.from_checkpoint(os.path.join(d, "model.pt"), a.dev, 512) for d in dirs]
    assert not nets[0][0].head.mutual and nets[1][0].head.mutual
    V = LPR.live_data("val", 0, nets[0][1]["args"]["ident"])
    fr = {f.token: f for f in AD.frames_of("val", AD.gt_splits(dirs[0]))}
    P, F, seen = {k[0]: [] for k in FORMS}, [], []
    with torch.no_grad():
        for i in range(0, len(V), a.step):
            o = V[i]
            x = o["x"][None].to(a.dev)
            F.append(fr[o["token"]])
            seen.append(i % 6 == 0)                                              # the pre-test read every sixth frame
            made = []
            for net, _ in nets:
                _, tk = net.tokens(x, P=net.pyramid(x))
                made.append((net, tk, LN.head_batch(tk, None)))
            for name, n, ends, both in FORMS:
                net, tk, hb = made[n]
                net.head.ends = ends
                JK.agree = AGREE if both else (lambda lo, li, cand: lo)
                out = net.head(hb)
                t = LLD.tokens_np(LLD.host_tokens(net.delivered(tk, out)), 0)
                P[name].append(RO.graph(t, RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[t]))[0], t["valid"], RO.D115))
            if len(F) % 200 == 0:
                print(len(F), f"frames {time.time() - t0:.0f} s", flush=True)
    seen, res = np.array(seen), {}
    with QT.lattice(AD.LATTICE):
        rec = {}
        for k, p in P.items():
            out, rec[k] = QE.score_frames(p, F, records=True, lean=True)
            g = out["graph"]
            res[k] = {q: round(float(v), 4) for q, v in g.items() if np.isscalar(v) and (q in ("topo_F1", "topo_R", "F1@0.5", "F1@1.0", "heading_err_deg", "lanes_found", "dup_frac", "vert100_dp") or any(w in q for w in ("junction", "split", "merge")))}
            print(f"{k:<20}", len(F), res[k], f"{time.time() - t0:.0f} s", flush=True)
        for u, v in PAIRS:
            d = dict(QE.paired(rec[u], rec[v], F), **JE.paired_junction(rec[u], rec[v], F))
            res[f"{u} - {v}"] = {q: {w: round(float(d[q][w]), 4) for w in ("diff", "lo", "hi")} for q in ("topo_F1", "junction_F1") if q in d}
            print(f"{u} - {v}:", res[f"{u} - {v}"], flush=True)
        if (~seen).any():
            for k in ("base", "mutual"):
                G = [f for f, s in zip(F, seen) if not s]
                g = QE.score_frames([p for p, s in zip(P[k], seen) if not s], G, lean=True)["graph"]
                print(f"{k} on the {len(G)} frames the pre-test did not read:", {q: round(float(g[q]), 4) for q in ("topo_F1", "junction_F1")}, flush=True)
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
