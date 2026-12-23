"""how well must the car know its own motion: the trained network of E499 on states built with a wrong motion, no training, VAL, a diagnostic (the card's "a drift of the poses, after a HELPS"). Every step from one
keyframe to the next gets an error of its own, drawn once per step with a fixed seed: the distance driven is wrong by `rel` (standard deviation, a share of the way), the sideways shift by half of it, the
turn by `yaw` degrees; the errors add up along the state's memory, as they do in a car. `bias`: the turn is wrong by the same `yaw` in every step. The row `exact` rebuilds the state with the stored motion: it
must read as the stored one. The nuScenes poses themselves come from a localisation on a map: better than odometry.
    python -P pose_error.py <run> [--control E489.tracer_s0] [--step 1] [--dev cuda] [--out x.json]"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.model import lane_net as LN
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import carried as CR
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

LEVELS = (("exact", 0.0, 0.0, 0.0), ("1 %, 0.05 deg", 0.01, 0.05, 0.0), ("3 %, 0.2 deg", 0.03, 0.2, 0.0), ("10 %, 0.5 deg", 0.1, 0.5, 0.0), ("bias 0.2 deg", 0.0, 0.0, 0.2))      # name, rel, yaw, bias
KEYS = ("topo_F1", "topo_R", "junction_F1", "lanes_found", "F1@1.0")


def turn(deg):
    c, s, T = np.cos(np.radians(deg)), np.sin(np.radians(deg)), np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def wrong(P, rel, yaw, bias, seed=0):
    """the poses P = [(pose, scene, time)] as a car would chain them whose every step is wrong by the errors above"""
    rng, Q, last = np.random.default_rng(seed), [None] * len(P), None
    for i in sorted(range(len(P)), key=lambda i: (P[i][1], P[i][2])):
        T, scene, t = P[i]
        e = rng.standard_normal(3)                                           # drawn for every frame: the levels share their draws
        if last is None or last[1] != scene:
            at = T
        else:
            step = np.linalg.inv(last[0]) @ T
            way, err = float(np.linalg.norm(step[:2, 3])), np.eye(4)
            err[:2, 3] = rel * way * e[0], 0.5 * rel * way * e[1]
            at = last[2] @ step @ err @ turn(yaw * e[2] + bias)
        Q[i], last = (at, scene, t), (T, scene, at)
    return Q


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--control", default="E489.tracer_s0")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(3)
    (net, ck), (ctl, _) = (LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, r, "model.pt"), a.dev, 512) for r in (a.run, a.control))
    V = LLD.LiveData("val", 0, ck["args"]["ident"], carried=net.b.carried)
    P = CR._poses(V.tokens, json.load(open(os.path.join(BP.ROOT, "data", "splits.json")))["scenes"]["val"])
    fr = {f.token: f for f in AD.frames_of("val", AD.gt_splits(os.path.join(BP.RUNS, a.control)))}
    held = {}

    def item(i):
        if i not in held:
            held.clear()
            held[i] = V[i]
        return held[i]
    past = {}

    def x1(i):                                                               # the recursions ask for the same frame one after the other
        if i not in past:
            past.clear()
            past[i] = CR.at_1m(item(i)["x"][:CR.C])
        return past[i]
    names = ("control", "stored") + tuple(k[0] for k in LEVELS)
    pred, F, off = {k: [] for k in names}, [], []

    def run(k, m, x):
        x = x[None].to(a.dev)
        _, tk = m.tokens(x, P=m.pyramid(x))
        out = m.head(LN.head_batch(tk, None))
        t = LLD.tokens_np(LLD.host_tokens(m.delivered(tk, out)), 0)
        pred[k].append(RO.graph(t, RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[t]))[0], t["valid"], RO.D115))
    walks = [CR.recursion(wrong(P, *k[1:]), x1) for k in LEVELS]
    with torch.no_grad():
        for reads in zip(*walks):
            i = reads[0][0]
            assert all(r[0] == i for r in reads)
            if i % a.step:
                continue
            x = item(i)["x"]
            own = x[:CR.C]
            F.append(fr[V.tokens[i]])
            run("control", ctl, own)
            run("stored", net, x)
            off.append(float((CR.pack(reads[0][1]).to(x) - x[CR.C:]).abs().max()))
            for k, (_, r) in zip(LEVELS, reads):
                run(k[0], net, torch.cat([own, CR.pack(r).to(x)]))
            if len(F) % 100 == 0:
                print(len(F), f"frames {time.time() - t0:.0f} s", flush=True)
    res, rec = dict(largest_difference_exact_stored=max(off)), {}
    print("the rebuilt state against the stored one, largest difference:", round(max(off), 4))
    with QT.lattice(AD.LATTICE):
        for k in names:
            out, rec[k] = QE.score_frames(pred[k], F, records=True, lean=True)
            res[k] = {q: round(float(out["graph"][q]), 4) for q in KEYS if q in out["graph"]}
            print(f"{k:<16}", len(F), res[k], flush=True)
        for k in names[3:]:
            for v in ("exact", "control"):
                d = QE.paired(rec[k], rec[v], F)["topo_F1"]
                res[f"{k} - {v}"] = {w: round(float(d[w]), 4) for w in ("diff", "lo", "hi")}
                print(f"{k} - {v}: topo_F1", res[f"{k} - {v}"], flush=True)
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
