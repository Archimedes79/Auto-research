"""E494: how good the seed head is, on VAL, apart from the line read-out. Per frame the seeds the head names (`line_readout.candidates` with `seeds` head: the
node tokens within `radius` m, existence 0.5 or more, probability `thr` or more, the strongest within 3 m) against the lanes of the frame
(`road_targets.seed_targets`: the lines of the lanes within 20 m as points, with the lane's number; D236: no point along a line is a target, the seed head is
taught by lane, any token on the lane may be its seed). A seed is ON a lane if it lies within `--tol` m of one of the lane's points and heads the same way
(cos > 0.7); a lane is NAMED if some seed is on it. Reported at the fixed threshold of the card (0.3) and, as a calibration look, at 0.1 / 0.2 / 0.5; beside
them every valid token as a seed (the read-out of step 1, which needs no seed head):

    lane recall   the share of the lanes that a seed is on         precision   the share of the seeds that are on a lane
    seeds / lane  the seeds on a named lane, per named lane (1 = one seed a lane; the read-out's cover and clash rules thin more)
    per frame     mean seeds and mean lanes

    python -m research py lane_center experiments/E494_top_down_lines/probe/seed_eval.py --model runs/E494.lines_s0/model.pt --every 1 --out <x.json>
"""
import argparse
import json

import numpy as np
import torch

from lane_center.net.model import lane_net as LN
from lane_center.net.model import line_readout as LNR
from lane_center.net.prep import road_targets as RT
from lane_center.training import bflc_paths as BP

THRESHOLDS = (0.1, 0.2, 0.3, 0.5)


def match(seeds, points, tol, cos=0.7):
    """seeds (n, 4) x, y, hx, hy and the target points (m, 5) x, y, hx, hy, lane -> (n,) the seed is on some lane, and the numbers of the lanes a seed is on"""
    if not len(seeds) or not len(points):
        return np.zeros(len(seeds), bool), np.zeros(0, int)
    near = np.linalg.norm(seeds[:, None, :2] - points[None, :, :2], axis=2) <= tol
    both = near & ((seeds[:, None, 2:4] * points[None, :, 2:4]).sum(2) > cos)
    return both.any(1), np.unique(points[:, 4][both.any(0)]).astype(int)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--tol", type=float, default=1.5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    net = LN.LaneNet.from_checkpoint(BP.resolve(a.model), a.device)[0]
    assert net.road is not None and getattr(net.road, "seed", None) is not None, "a network whose road head has a seed head (--tracer-read lines)"
    data = RT.RoadData("val", truth=False)
    pick = list(range(0, len(data), a.every))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, pick), 4, num_workers=0)
    names = [f"thr{t}" for t in THRESHOLDS] + ["tokens"]
    count = {n: np.zeros(4) for n in names}                   # seeds, seeds on a lane, lanes, lanes named
    frames = 0
    reads = net.road.read is not None
    for batch in loader:
        x = batch["x"].float().to(a.device)
        with torch.no_grad():
            P = net.pyramid(x)
            raw = net.tokens(x, P=P, nms=not reads)[1]
            score = net.road.seed_logits(raw).sigmoid().cpu().numpy()
        pos, dirv = raw["pos"].float().cpu().numpy(), raw["dirv"].float().cpu().numpy()
        e_p, valid = raw["e"].float().sigmoid().cpu().numpy(), raw["valid"].cpu().numpy()
        for f, i in enumerate(batch["i"].tolist()):
            roads, _, _ = RT.truth_graph(data.tokens[i], "lane")
            t = RT.seed_targets(roads)
            t = t[t[:, 4] > 0][:, [0, 1, 2, 3, 5]]
            lanes = len(np.unique(t[:, 4]))
            frames += 1
            for n, thr in zip(names, list(THRESHOLDS) + [None]):
                d = dict(LNR.LINES, seed_thr=thr if thr is not None else 0.0)
                idx = LNR.candidates(pos[f], dirv[f], e_p[f], valid[f], None if thr is None else score[f], d)
                s = np.concatenate([pos[f][idx], dirv[f][idx]], axis=1) if len(idx) else np.zeros((0, 4))
                on, named = match(s, t, a.tol)
                count[n] += (len(s), on.sum(), lanes, len(named))
    out = {}
    print(f"{frames} VAL frames (every {a.every}), tolerance {a.tol} m, same heading (cos > 0.7)")
    print(f"{'seeds from':10s} {'seeds/frame':>12s} {'lanes/frame':>12s} {'lane recall':>12s} {'precision':>10s} {'seeds/lane':>11s}")
    for n in names:
        s, on, lanes, named = count[n]
        out[n] = dict(seeds_per_frame=s / frames, lanes_per_frame=lanes / frames, lane_recall=named / max(lanes, 1), precision=on / max(s, 1), seeds_per_named_lane=on / max(named, 1))
        print(f"{n:10s} {out[n]['seeds_per_frame']:12.2f} {out[n]['lanes_per_frame']:12.2f} {out[n]['lane_recall']:12.3f} {out[n]['precision']:10.3f} {out[n]['seeds_per_named_lane']:11.2f}")
    json.dump(dict(model=a.model, frames=frames, tol=a.tol, by=out), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
