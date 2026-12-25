"""The front network (GaussianCaR) taken apart, on a few hundred frames: what each part costs, and the bird's-eye maps between its parts, kept for `levels.py`.

    python -P parts.py <out folder> [--n 420 150 220] [--bs 1]        GPU, about 0.4 s a frame alone; GCAR_REPO, GCAR_WEIGHTS as in net/prep/foundation/README.md

Frames, those of E499's gap probe: `fit` (evenly over the first 70 % of the TRAIN rows), `other` (evenly over the last TRAIN rows, 60 rows apart: other scenes, which the front network was
trained on) and `val` (which nobody was trained on). TRAIN and VAL rows only.
Kept per frame at 1 m (2 x 2 mean of the 0.5 m cells) in the lane layout, float16: `cam` (128) and `rad` (128), the pictures' and the radar's features as the renderer lays them on the ground, before
anything has mixed them; `fused` (128), the fuser's finest level; `dec` (256), the decoder's output, from which the lane network's 39 channels are made today.
Times: the parts of one frame between two synchronisations of the GPU, median and p90 over the frames after the first 20; a line of the GPU's load before the start says whether they are quiet."""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep.foundation import gcar_features as GF
from lane_center.training import bflc_paths as BP

KEEP = {"cam": 128, "rad": 128, "fused": 128, "dec": 256}


def pick(n_fit, n_other, n_val):
    """{set: (the split's items, their tokens)}"""
    tr, va = (LLD.LiveData(s, 0, "e292_a", tables=False) for s in ("train", "val"))
    cut = int(len(tr) * 0.7)
    at = dict(fit=np.linspace(0, cut - 1, n_fit), other=np.linspace(cut + 60, len(tr) - 1, n_other), val=np.linspace(0, len(va) - 1, n_val))
    out = {}
    for k, ii in at.items():
        d = va if k == "val" else tr
        ii = [int(i) for i in ii.astype(int)]
        out[k] = (ii, [d.tokens[i] for i in ii])
    return out


class Clock:
    """the parts of a frame in ms"""

    def __init__(self):
        self.t, self.rows = None, []

    def start(self):
        torch.cuda.synchronize()
        self.t, self.row = time.perf_counter(), {}

    def lap(self, name):
        torch.cuda.synchronize()
        now = time.perf_counter()
        self.row[name], self.t = (now - self.t) * 1e3, now

    def table(self, skip=20):
        rows = self.rows[skip:] or self.rows
        names = list(rows[0])
        res = {n: [r[n] for r in rows] for n in names}
        res["all"] = [sum(r.values()) for r in rows]
        return {n: dict(median=round(float(np.median(v)), 2), p90=round(float(np.percentile(v, 90)), 2)) for n, v in res.items()}


@torch.no_grad()
def parts(m, batch, clock):
    clock.start()
    cam = m.forward_features_camera(batch)
    clock.lap("camera_encoder")
    rad = m.forward_features_radar(batch)
    clock.lap("radar_encoder")
    c, _ = m.gs_render_image(cam["features"], cam["centers"], cam["covariances"], cam["opacities"])
    clock.lap("render_camera")
    r, _ = m.gs_render_radar(rad["features"], rad["centers"], rad["covariances"], rad["opacities"])
    clock.lap("render_radar")
    f = m.fuser(c, r)
    clock.lap("fuser")
    d = m.decoder(f)
    clock.lap("decoder")
    m.head(d)
    clock.lap("map_head")
    clock.rows.append(clock.row)
    return dict(cam=c, rad=r, fused=f[0], dec=d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, nargs=3, default=(420, 150, 220))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    from omegaconf import OmegaConf

    import GtGenerator
    os.makedirs(a.out, exist_ok=True)
    print("GPU before the start:", subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(), "| load", os.getloadavg(), flush=True)
    sets = pick(*a.n)
    module, cfg = GF.load(os.environ.get("GCAR_REPO"), os.environ.get("GCAR_WEIGHTS"))
    toks = [t for _, ts in sets.values() for t in ts]
    root = GF.need_raw(BP.NUSC)
    nusc = GtGenerator.light_nuscenes(root, GF.VERSION, scenes=GF.scene_names(toks, root), cameras=GF.CAMERAS)
    conf = [OmegaConf.to_container(x, resolve=True) for x in (cfg.data.img_params, cfg.data.data_config.bev_aug_conf)]
    clock, t0, peak = Clock(), time.time(), 0
    for name, (ii, ts) in sets.items():
        maps = {k: np.lib.format.open_memmap(os.path.join(a.out, f"{name}_{k}.npy"), mode="w+", dtype=np.float16, shape=(len(ts), c, 100, 100)) for k, c in KEEP.items()}
        data = torch.utils.data.DataLoader(GF.GcarData(nusc, ts, *conf), batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=GF.collate)
        for j, b in enumerate(data):
            got = parts(module.model, dict(image=b["image"].cuda(), lidar2img=b["lidar2img"].cuda(), radar_points=[r.cuda() for r in b["radar_points"]]), clock)
            for k, v in got.items():
                maps[k][j] = GF.to_lane_layout(F.avg_pool2d(v.float(), 2)[0]).half().cpu().numpy()
            if (j + 1) % 50 == 0 or j + 1 == len(ts):
                print(f"{name} {j + 1}/{len(ts)}, {time.time() - t0:.0f} s", flush=True)
        for v in maps.values():
            v.flush()
        json.dump(dict(items=ii, tokens=ts), open(os.path.join(a.out, f"{name}.json"), "w"))
    peak = torch.cuda.max_memory_allocated() / 2 ** 20
    n_par = {k: round(sum(p.numel() for p in getattr(module.model, k).parameters()) / 1e6, 2) for k in ("image_encoder", "radar_encoder", "fuser", "decoder", "head")}
    res = dict(ms=clock.table(), params_M=n_par, peak_mb=round(peak))
    json.dump(res, open(os.path.join(a.out, "parts.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
