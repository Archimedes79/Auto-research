"""E501, question 3: the lane graphs of several trained networks, each as delivered and with E490's open-end layer (its settings, nothing tuned), on the same VAL frames; every network is fed what it was
trained on (`b_args['carried']`: the features alone, or with the carried state behind them). One forward per form, the champion's decode, the problem's scorer, paired scene bootstrap; several seeds: each
seed's numbers and the pairs of all seeds pooled (a scene's frames of every seed are drawn together, as the judge pools). A diagnostic, no record (E498's `read_ends.py` for any runs).
    python -P read_net.py E499.carried E501.one [--seed 0 [1 ..]] [--step 1] [--dev cuda] [--out x.json]   # runs without their _s<seed>; the first one is the control of the pairs"""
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
from lane_center.net.model import lane_net as LN
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import carried as CR
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

ENDS = dict(sigma=0.01, flag=0.5, t_short=0.3, t_long=0.2, keep=0.6)             # E490's open-end layer
SHOWN = ("topo_F1", "topo_R", "F1@0.5", "F1@1.0", "heading_err_deg", "lanes_found", "dup_frac", "vert100_dp")
T0 = time.time()


def graphs(runs, seed, step, dev):
    """form -> the graph of every frame, the frames"""
    dirs = [os.path.join(BP.RUNS, f"{r}_s{seed}") for r in runs]
    nets = [LN.LaneNet.from_checkpoint(os.path.join(d, "model.pt"), dev, 512) for d in dirs]
    states = {net.b.carried for net, _ in nets if net.b.carried}
    assert len(states) <= 1, f"one kind of state a call: {states}"
    V = LPR.live_data("val", 0, nets[0][1]["args"]["ident"], carried=next(iter(states), False))
    fr = {f.token: f for f in AD.frames_of("val", AD.gt_splits(dirs[0]))}
    forms = [(r + e, n, ends) for n, r in enumerate(runs) for e, ends in (("", None), (" + ends", ENDS))]
    P, F = {k: [] for k, _, _ in forms}, []
    with torch.no_grad():
        for i in range(0, len(V), step):
            o = V[i]
            F.append(fr[o["token"]])
            made = []
            for net, _ in nets:
                x = (o["x"] if net.b.carried else o["x"][:CR.C])[None].to(dev)
                _, tk = net.tokens(x, P=net.pyramid(x))
                made.append((net, tk, LN.head_batch(tk, None)))
            for name, n, ends in forms:
                net, tk, hb = made[n]
                net.head.ends = ends
                out = net.head(hb)
                t = LLD.tokens_np(LLD.host_tokens(net.delivered(tk, out)), 0)
                P[name].append(RO.graph(t, RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[t]))[0], t["valid"], RO.D115))
            if len(F) % 200 == 0:
                print(len(F), f"frames {time.time() - T0:.0f} s", flush=True)
    return P, F


def pairs(rec, F):
    """every form against every one before it"""
    res, names = {}, list(rec)
    for n, u in enumerate(names):
        for v in names[:n]:
            d = dict(QE.paired(rec[u], rec[v], F), **JE.paired_junction(rec[u], rec[v], F))
            res[f"{u} - {v}"] = {q: {w: round(float(d[q][w]), 4) for w in ("diff", "lo", "hi")} for q in ("topo_F1", "junction_F1") if q in d}
            print(f"{u} - {v}:", res[f"{u} - {v}"], flush=True)
    return res


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(3)
    seeds, rec, F = {}, {}, []
    for s in a.seed:
        P, f = graphs(a.runs, s, a.step, a.dev)
        print(f"seed {s}", flush=True)
        res, one = {}, {}
        with QT.lattice(AD.LATTICE):
            for k, p in P.items():
                out, one[k] = QE.score_frames(p, f, records=True, lean=True)
                res[k] = {q: round(float(v), 4) for q, v in out["graph"].items() if np.isscalar(v) and (q in SHOWN or any(w in q for w in ("junction", "split", "merge")))}
                print(f"{k:<24}", len(f), res[k], f"{time.time() - T0:.0f} s", flush=True)
                rec.setdefault(k, dict(graph=[]))["graph"].extend(one[k]["graph"])
            seeds[f"s{s}"] = dict(res, **pairs(one, f))
        F += f
    if len(a.seed) > 1:
        print("pooled", flush=True)
        with QT.lattice(AD.LATTICE):
            seeds["pooled"] = pairs(rec, F)
    if a.out:
        json.dump(seeds if len(a.seed) > 1 else seeds[f"s{a.seed[0]}"], open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"{time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
