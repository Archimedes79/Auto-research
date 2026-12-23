"""can a direction loss repair the broken directions of E501.one_s0? A few hundred steps of B' alone (pyramid + node head, the node loss, nothing else), from the stored weights, once per form of the
direction term, the same batches; before and after, the share of GT cells on VAL whose direction is more than 90 deg off.
    cos     1 - cos(raw, t), the loss of the recipe: its gradient is sin(angle) / |raw|: none at 180 deg, small for a long raw vector
    vector  |raw - t|^2 / 2, the same number where |raw| = 1: its gradient raw - t is largest at 180 deg; the length becomes the certainty (the mean of t where the network cannot decide)
Before both, the direction rows of the two output layers are divided by the median length of the raw vector, so that both start at |raw| ~ 1: the directions are the same, only the scale is not.
A mechanism test on a trained network, no statement about a whole training.
    cos_long    `cos` with the raw vectors as long as the training left them (what the training itself could do)
    python -P recover.py E501.one_s0 [--steps 300] [--bs 4] [--lr 1e-4] [--every 8] [--out x.json]"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch

from lane_center.net.loss import loss_qgraph as LQG
from lane_center.net.model import lane_net as LN
from lane_center.net.model import qnodes as QN
from lane_center.net.prep import carried as CR
from lane_center.net.prep import lane_live_data as LLD
from lane_center.training import bflc_paths as BP


def read(net, V, every, dev):
    """-> the shares of GT cells with a direction more than 90 deg off (all, with the car, oncoming, across), the loss 1 - cos and the median length"""
    net.eval()
    c, n, f = [], [], []
    with torch.no_grad():
        for i in range(0, len(V), every):
            o = V[i]
            t = LLD.node_targets(o["table"])
            m = t["exists"] > 0.5
            x = (o["x"] if net.b.carried else o["x"][:CR.C])[None].to(dev)
            raw = net.b.node_stage(net.pyramid(x))["dir_raw"][0].float().cpu().numpy()[:, m]
            ln = np.hypot(*raw)
            c.append((raw * t["dirv"][:, m]).sum(0) / np.maximum(ln, 1e-6))
            n.append(ln)
            f.append(t["dirv"][1, m])
    c, n, f = (np.concatenate(v) for v in (c, n, f))
    g = lambda q: round(float((c[q] < 0).mean()), 4)  # noqa: E731
    return dict(wrong=g(c < 2), with_the_car=g(f > 0.7), oncoming=g(f < -0.7), across=g(np.abs(f) <= 0.7), loss=round(float((1 - c).mean()), 4), angle_median=round(float(np.degrees(np.arccos(np.clip(np.median(c), -1, 1)))), 2),
                angle_mean_right=round(float(np.degrees(np.arccos(np.clip(c[c > 0], -1, 1))).mean()), 3), length=round(float(np.median(n)), 2))


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--forms", default="cos,vector")
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(3)
    path = os.path.join(BP.RUNS, a.run, "model.pt")
    res = {}
    V = None
    for form in a.forms.split(","):
        torch.manual_seed(0)
        np.random.seed(0)
        net, ck = LN.LaneNet.from_checkpoint(path, a.dev, 512)
        if V is None:
            kw = dict(seed=0, ident=ck["args"]["ident"], carried=net.b.carried or False)
            V, T = LLD.LiveData("val", **kw), LLD.LiveData("train", **kw)
            order = torch.randperm(len(T), generator=torch.Generator().manual_seed(1))[:a.steps * a.bs].tolist()
        first = read(net, V, a.every, a.dev)
        with torch.no_grad():
            for h in () if form == "cos_long" else (net.b.nodes.head1, net.b.nodes.head2):
                h.weight[QN.CH["dir"]] /= first["length"]
                h.bias[QN.CH["dir"]] /= first["length"]
        res[form] = dict(before=first)
        print(form, "before", first, flush=True)
        ps = [p for q in (net.b.pyr, net.b.nodes) for p in q.parameters()]
        for p in ps:
            p.requires_grad_(True)
        net.train_pyr = True
        opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=0.01)
        for k in range(a.steps):
            b = LLD.collate([T[i] for i in order[k * a.bs:(k + 1) * a.bs]])
            net.train()
            no = net.b.node_stage(net.pyramid(b["x"] if net.b.carried else b["x"][:, :CR.C]))
            loss, info = LQG.node_loss(no, b["targets"], pos="none")
            if form == "vector":                                                         # the direction term exchanged, the weight 0.5 of `node_loss` kept
                m, t = b["targets"]["exists"].to(a.dev) > 0.5, b["targets"]["dirv"].to(a.dev).float()
                n = m.sum().clamp_min(1)
                cos = ((1 - (QN.unit(no["dir_raw"].float()) * t).sum(1)) * m).sum() / n
                loss = loss + 0.5 * ((0.5 * (no["dir_raw"].float() - t).square().sum(1) * m).sum() / n - cos)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, 3.0)
            opt.step()
            if (k + 1) % 100 == 0:
                res[form][f"step{k + 1}"] = read(net, V, a.every, a.dev)
                print(form, k + 1, f"train dir {info['dir']:.4f}", res[form][f"step{k + 1}"], f"{time.time() - t0:.0f} s", flush=True)
        del net, opt, ps
        torch.cuda.empty_cache()
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
