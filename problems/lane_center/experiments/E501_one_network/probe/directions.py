"""the node head's direction on the cells that hold a GT node, for several trained networks on the same frames: the share of cells whose direction is more than 45 / 90 / 135 deg off, the
length of the raw direction vector (the loss 1 - cos moves it with a gradient of 1 / length, and with none at 180 deg), and where the wrong ones lie (along the car's own direction or
against it, at an event node or not, near or far). A diagnostic of E501's training log: `b_dir` rose from 0.005 to 0.1 after step 16900. No training, nothing is scored.
    python -P directions.py E499.carried_s0 E501.one_s0 [--split val] [--step 4] [--dev cuda] [--out x.json]"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch

from lane_center.net.model import lane_net as LN
from lane_center.net.prep import carried as CR
from lane_center.net.prep import lane_live_data as LLD
from lane_center.training import bflc_paths as BP


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split", default="val")
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--meta", default="/mnt/c/Linux/auto-research-data/data/nuscenes/v1.0-trainval", help="the dataset's tables: the city of a frame (Boston drives on the right, Singapore on the left)")
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(3)
    nets = [LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, r, "model.pt"), a.dev, 512) for r in a.runs]
    states = {n.b.carried for n, _ in nets if n.b.carried}
    V = LLD.LiveData(a.split, seed=0, ident=nets[0][1]["args"]["ident"], carried=next(iter(states), False))
    got = {r: [] for r in a.runs}
    table = lambda n: {x["token"]: x for x in json.load(open(os.path.join(a.meta, n + ".json"), encoding="utf-8"))}  # noqa: E731
    want, scene, log = set(V.tokens), table("scene"), table("log")
    left = {t: log[scene[x["scene_token"]]["log_token"]]["location"].startswith("singapore") for t, x in table("sample").items() if t in want}
    with torch.no_grad():
        for i in range(0, len(V), a.step):
            o = V[i]
            t = LLD.node_targets(o["table"])
            m = t["exists"] > 0.5
            if not m.any():
                continue
            g, ev = t["dirv"][:, m], t["flags"][:, m].max(0) > 0.5
            ij = np.argwhere(m)
            dist = np.hypot(*((ij + 0.5) * 2.0 - 50.0).T)
            for r, (net, _) in zip(a.runs, nets):
                x = (o["x"] if net.b.carried else o["x"][:CR.C])[None].to(a.dev)
                no, _ = net.tokens(x, P=net.pyramid(x))
                raw = no["dir_raw"][0].float().cpu().numpy()[:, m]
                n = np.hypot(*raw)
                got[r].append(np.stack([(raw * g).sum(0) / np.maximum(n, 1e-6), n, g[1], ev, dist, no["e"][0].float().sigmoid().cpu().numpy()[m], np.full(len(n), i), np.full(len(n), left[o["token"]])], 1))
    res = {}
    for r in a.runs:
        c, n, fwd, ev, dist, e, fr, lh = np.concatenate(got[r]).T
        bad = c < 0
        per = np.array([bad[fr == f].mean() for f in np.unique(fr)])
        share = lambda q: round(float(bad[q].mean()), 4) if q.any() else None  # noqa: E731
        res[r] = dict(cells=len(c), loss=round(float((1 - c).mean()), 4), off45=round(float((c < 0.7071).mean()), 4), off90=round(float(bad.mean()), 4), off135=round(float((c < -0.7071).mean()), 4),
                      length_all=[round(float(q), 2) for q in np.quantile(n, (0.05, 0.5, 0.95))], length_wrong=[round(float(q), 2) for q in np.quantile(n[bad], (0.05, 0.5, 0.95))] if bad.any() else None,
                      wrong_with_the_car=share(fwd > 0.7), wrong_across=share(np.abs(fwd) <= 0.7), wrong_oncoming=share(fwd < -0.7), wrong_event=share(ev > 0.5), wrong_plain=share(ev < 0.5),
                      wrong_near=share(dist < 20), wrong_far=share(dist > 35), exist_right=round(float(e[~bad].mean()), 3), exist_wrong=round(float(e[bad].mean()), 3) if bad.any() else None,
                      by_side={k: dict(cells=int((lh == v).sum()), wrong=share(lh == v), with_the_car=share((lh == v) & (fwd > 0.7)), oncoming=share((lh == v) & (fwd < -0.7)), across=share((lh == v) & (np.abs(fwd) <= 0.7)))
                               for k, v in (("right_hand", 0), ("left_hand", 1))},
                      frames=len(per), frames_with_10_percent=round(float((per > 0.1).mean()), 4), worst_tenth_holds=round(float(np.sort(per)[-max(1, len(per) // 10):].sum() / max(per.sum(), 1e-9)), 3))
        print(r, res[r], flush=True)
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
