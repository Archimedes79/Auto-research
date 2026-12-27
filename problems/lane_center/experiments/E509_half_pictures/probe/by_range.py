"""Do half pictures lose the fine and the far things first? The ground maps and the lanes of a front network on half pictures against those on full ones, by the distance from the car (not `near` / `far` of `roads.py`: those are places).

    python -P by_range.py maps <name in carried.FRONTS>                                  CPU, seconds: of the dividers and road edges in the published network's map, how many lie within one cell (0.5 m) in the other's (kept), and back (right)
    python -P by_range.py lanes <control run> <arm run> [--every 8] [--out f.json]       GPU, about a minute: the nodes of the two delivered graphs against the lane GT: median distance across the lane, share within 0.5 m, their number

`maps` compares two networks, not a network with the truth; `kept` says that a marking is still there, not how exactly it lies. VAL rows only (`data/splits.json`), every 8th; [95 %] from a paired scene bootstrap."""
import argparse
import json
import os
import sys

import numpy as np

from lane_center.training import bflc_paths as BP

RINGS = ((0, 10), (10, 20), (20, 30), (30, 40), (40, 51))


def maps(a):
    from scipy.ndimage import maximum_filter

    from lane_center.net.prep import frames as FR
    with open(os.path.join(BP.ROOT, "data", "splits.json")) as fh:
        rows = sorted(json.load(fh)["val"])[::a.every]
    f = os.path.join(FR.D, "feats")
    full, half = (np.load(os.path.join(f, *n, "val_logit7.npy"), mmap_mode="r") for n in ((), (a.names[0],)))
    y, x = np.mgrid[:200, :200]
    d = np.hypot(y - 99.5, x - 99.5) * 0.5
    edge = lambda m: m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))  # noqa: E731
    kinds = {"lane_divider": lambda z: z[3] > 0, "road_divider": lambda z: z[2] > 0, "road edge": lambda z: edge(z[1] > 0)}
    c = {k: np.zeros((len(RINGS), 4)) for k in kinds}
    for r in rows:
        p, q = (np.asarray(z[r], np.float32) for z in (full, half))
        for k, of in kinds.items():
            u, v = of(p), of(q)
            nu, nv = maximum_filter(u, 3), maximum_filter(v, 3)
            for i, (lo, hi) in enumerate(RINGS):
                m = (d >= lo) & (d < hi)
                c[k][i] += [(u & nv & m).sum(), (u & m).sum(), (v & nu & m).sum(), (v & m).sum()]
    print(f"{len(rows)} VAL frames; metres from the car", *(f"{lo}-{hi}" for lo, hi in RINGS))
    for k, n in c.items():
        print(f"{k:13s} kept", *(n[:, 0] / n[:, 1]).round(3), "| right", *(n[:, 2] / n[:, 3]).round(3))


def nodes(run, every, dev):
    """per frame and ring: the across-distances of the nodes that have a lane, and the number of all nodes"""
    import torch

    import GtGenerator
    from lane_center.evaluation import lane_predict as LPR
    from lane_center.net.model import lane_net as LN
    from lane_center.net.model import lane_readout as RO
    from lane_center.net.prep import lane_live_data as LLD
    sys.path.insert(0, os.path.join(BP.ROOT, "experiments", "E504_smooth_in_the_loss", "probe"))        # path work: the node misses of E504's probe
    from sway import put_right
    net, ck = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, run, "model.pt"), dev, 512)
    data = LPR.live_data("val", 0, ck["args"]["ident"], carried=net.b.carried)
    ii, out = range(0, len(data), every), []
    T = [data.tokens[i] for i in ii]
    for i, (t, g) in zip(ii, zip(T, GtGenerator.score_graphs(BP.NUSC, T))):
        with torch.no_grad():
            tk = net.tokens(data[i]["x"][None].to(dev))[1]
            h = net.head(LN.head_batch(tk, None))
            n = LLD.tokens_np(LLD.host_tokens(net.delivered(tk, h)), 0)
        nd = RO.graph(n, RO.batch_dump(h, dict(token=[None], row=[-1], tokens_np=[n]))[0], n["valid"], RO.D115)["nodes"]
        p, v = np.asarray(nd["pos"], float), np.asarray(nd["dirv"], float)
        r = np.hypot(p[:, 0], p[:, 1])
        sel = [(r >= lo) & (r < hi) for lo, hi in RINGS]
        out.append([(put_right(dict(nodes=dict(pos=p[m], dirv=v[m])), g, 0, 0)[1][:, 0], int(m.sum())) for m in sel])
    return T, out


def lanes(a):
    (t0, c), (t1, h) = (nodes(r, a.every, a.dev) for r in a.names)
    assert t0 == t1
    with open(os.path.join(BP.NUSC, "v1.0-trainval", "sample.json")) as fh:
        of = {x["token"]: x["scene_token"] for x in json.load(fh)}
    scenes = sorted({of[t] for t in t0})
    by = [[i for i, t in enumerate(t0) if of[t] == s] for s in scenes]
    rng, res = np.random.default_rng(0), {}

    def read(z, k, ii):
        d = np.concatenate([z[i][k][0] for i in ii])
        n = sum(z[i][k][1] for i in ii)
        return np.array([np.median(d), (d <= 0.5).sum() / n, n])
    draws = [[i for s in rng.integers(len(by), size=len(by)) for i in by[s]] for _ in range(400)]
    print(f"{a.names[0]} -> {a.names[1]}, {len(t0)} VAL frames, {len(scenes)} scenes")
    for k, (lo, hi) in enumerate(RINGS):
        p, q = (read(z, k, range(len(t0))) for z in (c, h))
        b = np.percentile([read(h, k, ii)[:2] - read(c, k, ii)[:2] for ii in draws], (2.5, 97.5), 0)
        res[f"{lo}-{hi}"] = dict(control=p.tolist(), arm=q.tolist(), low=b[0].tolist(), high=b[1].tolist())
        print(f"{lo:2d}-{hi} m | miss_m {p[0]:.3f} -> {q[0]:.3f} ({q[0] - p[0]:+.3f}; {b[0, 0]:+.3f} .. {b[1, 0]:+.3f}) | within 0.5 m {p[1]:.3f} -> {q[1]:.3f} "
              f"({q[1] - p[1]:+.3f}; {b[0, 1]:+.3f} .. {b[1, 1]:+.3f}) | nodes {int(p[2])} -> {int(q[2])}")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("maps", "lanes"))
    ap.add_argument("names", nargs="+")
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--out")
    ap.add_argument("--dev", default="cuda")
    a = ap.parse_args()
    dict(maps=maps, lanes=lanes)[a.what](a)
