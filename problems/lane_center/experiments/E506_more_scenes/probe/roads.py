"""On which roads does a training on more drives help? One run through six groups of frames, and two runs against each other, group by group with a paired scene bootstrap.

    python -P roads.py score <run> <out.pkl>                 GPU, about 0.15 s a frame: the delivered graph of the run on
        val     all 873 VAL frames
        holland every 2nd frame of a quarter that no training of ours has seen (19 scenes); the front network knows it
        rain    every 2nd frame of one recording in rain (14 scenes); held out as well
        train   every 40th TRAIN frame, `more` every 40th frame of the additional training set: how far each is learned
    python -P roads.py read <control.pkl> <arm.pkl> [<control.pkl> <arm.pkl>] [--out f.json]        CPU: the arm minus the control per group (two pairs: the mean over the seeds), with [95 %]; VAL also in two
        parts: `near` = an additional drive passed within 10 m (near.json), `far` = the rest

Numbers: the problem's scorer on each group's frames pooled (topology F1, junction F1, F1@0.5, heading error, duplicates) and the nodes' distance across the lane (median and 80 %, `sway.put_right`)."""
import argparse
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import torch

import GtGenerator
from lane_center.training import bflc_paths as BP

HERE = os.path.dirname(os.path.abspath(__file__))
SHOWN = ("topo_F1", "junction_F1", "F1@0.5", "miss_m", "miss_p80_m", "heading_err_deg", "dup_frac", "vert100_dp")


def score(a):
    from lane_center.evaluation import adapter as AD
    from lane_center.evaluation import lane_predict as LPR
    from lane_center.evaluation import qgraph_eval as QE
    from lane_center.net.model import lane_net as LN
    from lane_center.net.model import lane_readout as RO
    from lane_center.net.prep import lane_live_data as LLD
    from lane_center.net.prep import more_frames as MF
    from lane_center.net.prep import qtargets as QT
    sys.path.insert(0, os.path.join(BP.ROOT, "experiments", "E504_smooth_in_the_loss", "probe"))        # path work: the node misses of E504's probe
    from sway import put_right
    net, ck = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, a.run, "model.pt"), a.dev, 512)
    data = {s: LPR.live_data(s, 0, ck["args"]["ident"], carried=net.b.carried) for s in ("val", "train")}
    more = lambda k: lambda: MF.MoreData(k, data["train"].td)  # noqa: E731
    groups = dict(val=(lambda: data["val"], 1), holland=(more("holland"), 2), rain=(more("rain"), 2), train=(lambda: data["train"], 40), more=(more("train183"), 40))
    of = {x["token"]: x["scene_token"] for x in json.load(open(os.path.join(BP.NUSC, "v1.0-trainval", "sample.json")))}
    keep, t0 = {}, time.time()
    for name, (d, step) in groups.items():
        if a.only and name not in a.only:
            continue
        d = d()
        ii, P = range(0, len(d), step), []
        for i in ii:
            with torch.no_grad():
                tk = net.tokens(d[i]["x"][None].to(a.dev))[1]
                out = net.head(LN.head_batch(tk, None))
                n = LLD.tokens_np(LLD.host_tokens(net.delivered(tk, out)), 0)
            P.append(RO.graph(n, RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[n]))[0], n["valid"], RO.D115))
        T = [d.tokens[i] for i in ii]
        F = [QE.Frame(q, q, t, 0, g) for q, (t, g) in enumerate(zip(T, GtGenerator.score_graphs(BP.NUSC, T)))]
        with QT.lattice(AD.LATTICE):
            miss = [put_right(p, f.gt, 0, 0)[1][:, 0] for p, f in zip(P, F)]
            rec = QE.score_frames(P, F, records=True, lean=True)[1]["graph"]
        keep[name] = dict(token=T, scene=[of[t] for t in T], miss=miss, rec=rec)
        print(f"{name:8s} {len(T):4d} frames", numbers(rec, miss), f"{time.time() - t0:.0f} s", flush=True)
    with open(a.out, "wb") as fh:
        pickle.dump(keep, fh)


def numbers(rec, miss):
    from lane_center.evaluation import qgraph_eval as QE
    g, m = QE.graph_numbers(rec), np.concatenate(miss)
    return {**{k: round(float(g[k]), 4) for k in SHOWN if k in g}, "miss_m": round(float(np.median(m)), 4), "miss_p80_m": round(float(np.percentile(m, 80)), 4)}


def add(cs):
    """the sum of the frames' counts, a dict of the same form: what the scorer pools is a sum over frames (asserted in `read`)"""
    if isinstance(cs[0], dict):
        return {k: add([c[k] for c in cs]) for k in cs[0]}
    if isinstance(cs[0], (list, tuple)) and any(isinstance(v, (dict, list, tuple)) for v in cs[0]):
        return type(cs[0])(add([c[j] for c in cs]) for j in range(len(cs[0])))
    return np.sum([np.asarray(c, float) for c in cs], 0)


def read(a):
    pairs = []
    for c, v in zip(a.pkl[::2], a.pkl[1::2]):
        with open(c, "rb") as fh, open(v, "rb") as gh:
            pairs.append((pickle.load(fh), pickle.load(gh)))
    with open(os.path.join(HERE, "near.json")) as fh:
        near = json.load(fh)
    rng, res = np.random.default_rng(0), {}
    for g in ("val", "near", "far", "holland", "rain", "train", "more"):
        src = "val" if g in ("near", "far") else g
        if not all(src in k for p in pairs for k in p):
            continue
        ref = pairs[0][0][src]
        assert all(k[src]["token"] == ref["token"] for p in pairs for k in p), "other frames"
        ii = [i for i, t in enumerate(ref["token"]) if g == src or (near[t]["more"] < 10.0) == (g == "near")]
        by = {}
        for i in ii:
            by.setdefault(ref["scene"][i], []).append(i)
        S = list(by)
        cell = [[{s: (add([k[src]["rec"][i] for i in by[s]]), np.concatenate([k[src]["miss"][i] for i in by[s]])) for s in S} for k in p] for p in pairs]

        def diff(draw):
            two = [[numbers([c[s][0] for s in draw], [c[s][1] for s in draw]) for c in p] for p in cell]
            return {n: [float(np.mean([p[j][n] for p in two])) for j in (0, 1)] for n in two[0][0]}
        full = numbers([pairs[0][0][src]["rec"][i] for i in ii], [pairs[0][0][src]["miss"][i] for i in ii])
        one = numbers([cell[0][0][s][0] for s in S], [cell[0][0][s][1] for s in S])
        assert all(abs(full[n] - one[n]) < 2e-4 for n in full), ("the counts do not add up", full, one)
        at, boot = diff(S), [diff([S[j] for j in rng.integers(0, len(S), len(S))]) for _ in range(a.draws)]
        res[g] = {n: dict(control=round(c, 4), arm=round(v, 4), diff=round(v - c, 4), lo=round(float(np.nanpercentile([b[n][1] - b[n][0] for b in boot], 2.5)), 4),
                          hi=round(float(np.nanpercentile([b[n][1] - b[n][0] for b in boot], 97.5)), 4)) for n, (c, v) in at.items()}
        print(f"{g:8s}{len(ii):4d} frames, {len(S):3d} scenes | " + " | ".join(f"{n} {r['control']:.4f} -> {r['arm']:.4f} ({r['diff']:+.4f}; {r['lo']:+.4f} .. {r['hi']:+.4f})" for n, r in res[g].items() if n in SHOWN[:5]), flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("score")
    s.add_argument("run")
    s.add_argument("out")
    s.add_argument("--only", nargs="+")
    s.add_argument("--dev", default="cuda")
    r = sub.add_parser("read")
    r.add_argument("pkl", nargs="+")
    r.add_argument("--out")
    r.add_argument("--draws", type=int, default=400)
    a = ap.parse_args()
    torch.set_num_threads(2)
    dict(score=score, read=read)[a.what](a)


if __name__ == "__main__":
    main()
