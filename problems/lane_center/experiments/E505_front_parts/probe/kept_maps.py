"""In what form can the two ground maps be stored, so that a training runs the front network's last parts (`fuser`, `decoder`, `head`) live from the disk? The maps as they are (256 channels of 0.5 m cells,
float16) take 20 MB a frame, 170 GB for our TRAIN; cut to their strongest directions and rounded to one byte they take an eighth or less. This runs every form through the frozen last parts and
a trained lane network, on VAL frames: what does the form cost?

    python -P kept_maps.py <folder of parts.py> <out.json> <run> [<run> ...] [--step 8]        GPU, about 1.3 GB; GCAR_REPO, GCAR_WEIGHTS as in net/prep/foundation/README.md

`stored`: the features on disk; `again`: made anew without a cut (their distance is the noise of the rasteriser); then the forms: `N+M` = the N strongest directions of the pictures' map and the M of the radar's,
fitted on the `fit` frames of parts.py (TRAIN), one byte a number. The memory channels are the stored ones in every row. Nothing is trained, VAL rows only."""
import argparse
import json
import os
import subprocess
import time
import warnings

import numpy as np
import torch
from omegaconf import OmegaConf
from whose_gap import numbers  # path work: the neighbour probe, as `python -P` with this folder on PYTHONPATH finds it

import GtGenerator
from lane_center.evaluation import adapter as AD
from lane_center.evaluation import lane_predict as LPR
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.model import lane_net as LN
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import frames as FR
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import qtargets as QT
from lane_center.net.prep.foundation import gcar_features as GF
from lane_center.training import bflc_paths as BP

FORMS = ((64, 32), (48, 16), (32, 16))
SHOW = ("topo_F1", "junction_F1", "F1@0.5", "miss_m", "miss_p80_m", "heading_err_deg")


class Form:
    """a map [1, 128, H, W] -> the bytes on disk -> the map again"""

    def __init__(self, sample, n, dev):
        v = torch.from_numpy(sample[::3, :, ::4, ::4].astype(np.float32)).transpose(0, 1).flatten(1)
        self.mean = v.mean(1)
        lam, U = torch.linalg.eigh(((v - self.mean[:, None]) @ (v - self.mean[:, None]).T).double() / v.shape[1])
        self.U, self.held = U[:, -n:].float(), float(lam[-n:].sum() / lam.sum())
        self.unit = (self.U.T @ (v - self.mean[:, None])).abs().quantile(0.9999, 1) / 100 if v.shape[1] < 16e6 / 128 else self._unit(v)
        self.mean, self.U, self.unit = self.mean.to(dev), self.U.to(dev), self.unit.to(dev)
        self.cut = []

    def _unit(self, v):                                                                     # `quantile` takes at most 16 M numbers
        w = (self.U.T @ (v - self.mean[:, None])).abs()
        return torch.stack([torch.quantile(r[:: max(1, len(r) // 1_000_000)], 0.9999) for r in w]) / 100

    def __call__(self, x):
        k = torch.einsum("bchw,cn->bnhw", x.float() - self.mean[None, :, None, None], self.U) / self.unit[None, :, None, None]
        self.cut.append(float((k.abs() > 127).float().mean()))
        k = k.round().clamp(-127, 127).to(torch.int8)
        return torch.einsum("bnhw,cn->bchw", k.float() * self.unit[None, :, None, None], self.U) + self.mean[None, :, None, None]


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("out")
    ap.add_argument("run", nargs="+")
    ap.add_argument("--step", type=int, default=8)
    a = ap.parse_args()
    dev, t0 = "cuda", time.time()
    torch.set_num_threads(2)
    print("GPU before the start:", subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(), flush=True)
    maps = {k: np.load(os.path.join(a.folder, f"fit_{k}.npy"), mmap_mode="r") for k in ("cam", "rad")}
    forms = {f"{c}+{r}": (Form(maps["cam"], c, dev), Form(maps["rad"], r, dev)) for c, r in FORMS}
    nets = {r: LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, r, "model.pt"), dev, 512) for r in a.run}
    ident, = {ck["args"]["ident"] for _, ck in nets.values()}
    V = LPR.live_data("val", 0, ident, carried=next(iter(nets.values()))[0].b.carried)
    rows = list(range(0, len(V.tokens), a.step))
    toks = [V.tokens[i] for i in rows]
    module, cfg = GF.load(os.environ.get("GCAR_REPO"), os.environ.get("GCAR_WEIGHTS"))
    m, root = module.model, GF.need_raw(BP.NUSC)
    nusc = GtGenerator.light_nuscenes(root, GF.VERSION, scenes=GF.scene_names(toks, root), cameras=GF.CAMERAS)
    data = GF.GcarData(nusc, toks, *(OmegaConf.to_container(x, resolve=True) for x in (cfg.data.img_params, cfg.data.data_config.bev_aug_conf)))
    base = [torch.from_numpy(v).to(dev) for v in GF.basis()]
    mean, std = (torch.as_tensor(np.asarray(v[:39, None, None], np.float32)).to(dev) for v in FR.norm_stats())
    names = ["stored", "again"] + list(forms)
    P = {(r, n): [] for r in nets for n in names}
    off = {n: [] for n in names[1:]}
    with torch.no_grad():
        for j, b in enumerate(torch.utils.data.DataLoader(data, batch_size=1, shuffle=False, num_workers=2, collate_fn=GF.collate)):
            batch = dict(image=b["image"].to(dev), lidar2img=b["lidar2img"].to(dev), radar_points=[r.to(dev) for r in b["radar_points"]])
            cam, rad = m.forward_features_camera(batch), m.forward_features_radar(batch)
            cam = m.gs_render_image(cam["features"], cam["centers"], cam["covariances"], cam["opacities"])[0]
            rad = m.gs_render_radar(rad["features"], rad["centers"], rad["covariances"], rad["opacities"])[0]

            def last(c, r):
                dec = m.decoder(m.fuser(c, r))
                out = m.head(dec)
                f = torch.cat([GF.project(dec[0].float(), *base), torch.cat([out[k] for k in GF.LAYERS], 1)[0].float()])
                return ((GF.to_lane_layout(f) - mean) / std).half()
            old = V[rows[j]]["x"].to(dev)
            got = dict(stored=old[:39].half(), again=last(cam, rad), **{n: last(c(cam), r(rad)) for n, (c, r) in forms.items()})
            for n in off:                                                                   # the distance to `again` (for `again`: to the stored ones), in units of a channel's spread
                off[n].append(float((got[n].float() - got["stored" if n == "again" else "again"].float()).pow(2).mean().sqrt()))
            for r, (net, _) in nets.items():
                for n, x in got.items():
                    tk = net.tokens(torch.cat([x.to(old.dtype), old[39:]])[None])[1]
                    out = net.head(LN.head_batch(tk, None))
                    q = LLD.tokens_np(LLD.host_tokens(net.delivered(tk, out)), 0)
                    P[r, n].append(RO.graph(q, RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[q]))[0], q["valid"], RO.D115))
            if (j + 1) % 20 == 0 or j + 1 == len(toks):
                print(f"{j + 1}/{len(toks)} frames, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB", flush=True)
    from sway import put_right  # path work: the node misses of E504's probe
    F = [QE.Frame(q, q, t, 0, g) for q, (t, g) in enumerate(zip(toks, GtGenerator.score_graphs(BP.NUSC, toks)))]
    res = dict(frames=len(toks), runs=a.run, held={n: [round(x.held, 4) for x in v] for n, v in forms.items()}, cut={n: [round(float(np.mean(x.cut)), 6) for x in v] for n, v in forms.items()},
               off={n: round(float(np.mean(v)), 4) for n, v in off.items()}, rows={})
    with QT.lattice(AD.LATTICE):
        for (r, n), p in P.items():
            k = dict(rec=QE.score_frames(p, F, records=True, lean=True)[1]["graph"], miss=[put_right(x, f.gt, 0, 0)[1][:, 0] for x, f in zip(p, F)])
            res["rows"][f"{r} {n}"] = numbers(k, range(len(F)))
    for n in names:
        v = [res["rows"][f"{r} {n}"] for r in nets]
        mb = "" if n not in forms else f" | {sum(map(int, n.split('+'))) * 200 * 200 / 1e6:.2f} MB a frame, holds {res['held'][n]}"
        print(f"{n:7s}", "  ".join(f"{s} " + " / ".join(f"{q[s]:.4f}" for q in v) for s in SHOW), f"| features off by {res['off'].get(n, 0):.3f}{mb}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
