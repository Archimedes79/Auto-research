"""End-to-end gate of the whole chain on real data (the last gate before training runs).

The committed system (training/configs/base.json through net/chain.py at the CPU size of tests/support/base_system.py: widths shrunk, every kind kept) on one
nuScenes mini keyframe (front camera features now + 2 past frames of both feature caches, the key-frame image of the lane branch, 5 radars, GT of k-1 / k /
k+1), overfitted for N steps with chain.forward_loss (Adam, lr 5e-4, clipping; the train-only radar side loss included). The chain can learn if: the total
loss falls by at least half, the drivable-area IoU (evaluation/metrics.py, camera cells, 0 m tolerance) reaches 0.8 at dt 0 and 0.7 at dt +0.5 s, and the
motion and object terms fall. A failure names the block.
Run from the problem folder: ~/miniconda3/envs/gcar/bin/python -P -m bev_fusion.tests.test_end_to_end [--steps 300] [--cpu]
GPU when one is free (>= 4 GB, at most 2-3 jobs; CLAUDE.md), else CPU (slow).
"""
import argparse
import sys
import time

import torch

from bev_fusion.evaluation.metrics import SegMeter
from bev_fusion.net import chain
from bev_fusion.net.loss.losses import sample_targets
from bev_fusion.net.prep.feature_cache import collate_cached
from bev_fusion.tests.support.base_system import SHRINK, base_system, mini_items


def drivable_iou(model, batch, gts, dts, dev, cfg):
    model.eval()
    with torch.no_grad():
        res, _ = chain.forward(model, batch, dts, dev, cfg)
    model.train()
    out = {}
    for dt in dts:
        m = SegMeter(model.grid, tolerances=(0.0,))
        g = gts[dt][0]
        k = model.spec.index(("drivable_area", "area", "drivable_area"))
        p = torch.sigmoid(res["out"][dt]["sem"][0, k]).cpu()
        m.add({"drivable_area": p}, {"drivable_area": g["drivable_area"]},
              mask=(g["camera"] > 0) & (g["undefined"] == 0), dt=dt)
        out[dt] = m.result()[round(float(dt), 3)]["drivable_area"]["all"]["all"]["iou@0"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)          # the base system at the CPU size: 0.69 at dt +0.5 after 150 steps, 0.83 after 300
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)                                  # a busy CPU: few threads are faster
    dev = "cpu"
    if not a.cpu and torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 4 * 2 ** 30:
        dev = "cuda"
    cfg, model, loss = base_system()
    batch = collate_cached(mini_items(cfg, model.cfg, 1))
    gts = sample_targets(batch["gt"])
    dts = tuple(sorted(gts))
    model, loss = model.to(dev), loss.to(dev)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad] + list(loss.parameters())
    opt = torch.optim.Adam(params, lr=5e-4)
    iou0 = drivable_iou(model, batch, gts, dts, dev, cfg)
    hist, t0 = [], time.time()
    for it in range(a.steps):
        L, _, _ = chain.forward_loss(model, loss, batch, 1.0, dev, cfg)
        opt.zero_grad(set_to_none=True)
        L["total"].backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        hist.append({k: float(v.detach()) for k, v in L.items() if torch.is_tensor(v) and v.numel() == 1 and (k.startswith("group.") or k == "total")})
        if it % 25 == 0 or it == a.steps - 1:
            print(f"step {it:4d}  total {hist[-1]['total']:8.3f}  " +
                  "  ".join(f"{k[6:]} {v:.3f}" for k, v in hist[-1].items() if k.startswith("group.")), flush=True)
    ms = (time.time() - t0) / a.steps * 1000
    iou1 = drivable_iou(model, batch, gts, dts, dev, cfg)
    first, last = hist[0], sum((h["total"] for h in hist[-10:])) / 10
    checks = {
        "total loss falls by half": last <= 0.5 * first["total"] if first["total"] > 0 else last < first["total"],
        "drivable IoU dt 0 >= 0.8": iou1[0.0] >= 0.8,
        "drivable IoU dt +0.5 >= 0.7": iou1.get(0.5, 1.0) >= 0.7,
        "objects term falls": hist[-1]["group.objects"] < first["group.objects"],
        "motion term falls": hist[-1]["group.motion"] < first["group.motion"],
    }
    print(f"the base config at the CPU size {SHRINK}; device {dev}, {a.steps} steps, {ms:.0f} ms per training step; drivable IoU before "
          + ", ".join(f"{dt:+.1f}: {iou0[dt]:.3f}" for dt in dts) + "; after " + ", ".join(f"{dt:+.1f}: {iou1[dt]:.3f}" for dt in dts))
    for k, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + k)
    if not all(checks.values()):
        sys.exit(1)
    print("end-to-end gate ok")


if __name__ == "__main__":
    main()
