"""should the memory trust near looks more than far ones? `gap_state.py`'s probe (the same four layers, frames, labels and score) with states whose every frame is weighed by the distance from the car at which a
place was seen: S(t) = move(0.9 S(t-1) + u x(t-1)), W(t) = move(0.9 W(t-1) + u), u = 1 / (1 + (r / R)^2), r = the place's distance from the car in frame t-1. A far look is blurred; a plain mean lets it stand
beside the sharp one. `mean` = E499's state (u = 1); near 20 / near 10 = R in metres; long near 20 = 0.97 for 0.9 (about 15 s). The second input is the weight, W x (1 - g). CPU, a diagnostic, no verdict.
    python -P gap_near.py <TRAIN scenes to fit> <TRAIN scenes to read> <steps> <seeds>        as gap_state.py: 40 12 400"""
import json
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lane_center.net.prep import carried as CR
from lane_center.net.prep import lane_live_data as LLD

warnings.filterwarnings("ignore")
torch.set_num_threads(3)
WAYS = (("mean", 0.9, None), ("near 20", 0.9, 20.0), ("near 10", 0.9, 10.0), ("long near 20", 0.97, 20.0))
nA, nB, steps, seeds = map(int, sys.argv[1:5])
T0 = time.time()
SPLITS = json.load(open("/mnt/c/Linux/auto-research/problems/lane_center/data/splits.json"))["scenes"]
c = (torch.arange(CR.N) + 0.5) - CR.HALF
R2 = c[:, None] ** 2 + c[None] ** 2                                             # the squared distance of every cell from the car, m
G = torch.tensor([w[1] for w in WAYS])[:, None, None, None]
U = torch.stack([torch.ones_like(R2) if w[2] is None else 1 / (1 + R2 / w[2] ** 2) for w in WAYS])[:, None]


def load(split, count, among):
    """the frames 2, 6, 10 .. of `count` scenes of the split (among = the range of scenes they are spread over): the present features at 1 m, the reads of every way's state, the 2 m cells with a node"""
    d, bare = LLD.LiveData(split, 0, "e292_a"), LLD.LiveData(split, 0, "e292_a", tables=False)
    P = CR._poses(bare.tokens, SPLITS[split])
    order = list(dict.fromkeys(p[1] for p in P))
    pick = {order[i] for i in np.linspace(among[0], (among[1] or len(order)) - 1, count).astype(int)}
    X, H, Y, last = [], [], [], None
    for i in sorted((i for i in range(len(P)) if P[i][1] in pick), key=lambda i: (P[i][1], P[i][2])):
        T, scene, _ = P[i]
        if last is None or last[1] != scene:
            st, k = torch.zeros(len(WAYS), CR.C + 1, CR.N, CR.N), 0
        else:
            new = torch.cat([last[2], torch.ones(1, CR.N, CR.N)])[None] * U
            st = F.grid_sample(G * st + new, CR.grid_of(np.linalg.inv(last[0]) @ T).expand(len(WAYS), -1, -1, -1), align_corners=False)
        o = d[i] if k % 4 == 2 else bare[i]
        x = CR.at_1m(o["x"])
        if k % 4 == 2:
            y, cell = torch.zeros(50, 50, dtype=torch.uint8), torch.as_tensor(np.array(o["table"]["cell"])).long()
            if len(cell):
                y[cell[:, 0], cell[:, 1]] = 1
            w = st[:, CR.C:]
            X.append(x.half()), Y.append(y), H.append(torch.cat([st[:, :CR.C] / w.clamp_min(0.005) * (w > 0.005), w * (1 - G)], 1).half())
        last, k = (T, scene, x), k + 1
    return torch.stack(X), torch.stack(H), torch.stack(Y)


D = [load("train", nA, (0, 148)), load("train", nB, (150, None)), load("val", 22, (0, None))]
print([len(z[0]) for z in D], "frames, loaded %.0f s" % (time.time() - T0), flush=True)
m, s = D[0][0].float().mean((0, 2, 3), keepdim=True), D[0][0].float().std((0, 2, 3), keepdim=True) + 1e-4


def inp(X, H, way):
    h = H[:, way].float()
    return torch.cat([(X.float() - m) / s, (h[:, :CR.C] - m) / s * (h[:, CR.C:] > 0), h[:, CR.C:]], 1)


def ap(net, X, H, Y, way):
    with torch.no_grad():
        p = torch.cat([net(inp(X[i:i + 16], H[i:i + 16], way))[:, 0] for i in range(0, len(X), 16)]).flatten()
    y = Y.flatten().float()[p.argsort(descending=True)]
    pr = y.cumsum(0) / torch.arange(1, len(y) + 1)
    return float((pr * y).sum() / y.sum())


got = {}
for sd in range(seeds):
    for way, (name, *_) in enumerate(WAYS):
        torch.manual_seed(sd)
        g = np.random.default_rng(sd)
        net = nn.Sequential(nn.Conv2d(79, 48, 3, 2, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 2, 2), nn.GELU(), nn.Conv2d(48, 1, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        X, H, Y = D[0]
        for k in range(steps):
            i = g.integers(0, len(X), 12)
            x, y = inp(X[i], H[i], way), Y[i].float()
            if k % 2:
                x, y = x.flip(-1), y.flip(-1)
            loss = F.binary_cross_entropy_with_logits(net(x)[:, 0], y, pos_weight=torch.tensor(4.0))
            opt.zero_grad()
            loss.backward()
            opt.step()
            for q in opt.param_groups:
                q["lr"] = 3e-3 * (1 - k / steps) + 3e-5
        got.setdefault(name, []).append((ap(net, *D[1], way), ap(net, *D[2], way)))
        print("seed %d %-13s AP other TRAIN scenes %.4f | VAL %.4f" % (sd, name, *got[name][-1]), "%.0f s" % (time.time() - T0), flush=True)
for name, v in got.items():
    v, b = np.array(v), np.array(got["mean"])
    print("%-13s mean of %d seeds: other TRAIN %.4f | VAL %.4f; against `mean`, seed by seed: TRAIN %s | VAL %s" % (name, seeds, *v.mean(0), np.round(v - b, 4)[:, 0].tolist(), np.round(v - b, 4)[:, 1].tolist()))
