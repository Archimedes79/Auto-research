"""How much faster can the front network (GaussianCaR) run as it is, and what do the lanes say to it? Nothing is trained: the same weights in half precision, compiled, and fed with smaller pictures.

    python -P front_speed.py <out.json> <run> [<run> ...] [--step 8] [--forms half half+compile ...] [--student encoder.pt]        GPU, about 3 GB; GCAR_REPO, GCAR_WEIGHTS as in net/prep/foundation/README.md
    (this folder and E504's probe folder on PYTHONPATH)

`stored`: the features on disk; `as is`: made anew, fp32 and eager, as published (their distance is the noise of the rasteriser); `half`: the camera encoder, the decoder and the map head in fp16,
the fuser in bf16 (its fp16 runs over), channels last; `half+compile`: the same through torch.compile; `half 0.75`, `half 0.5`: `half`, the pictures shrunk to that share of their sides before the encoder (the network never saw such pictures: a look
at how much hangs on the resolution, no offer). The radar's encoder and the rasteriser stay in fp32. The memory channels are the stored ones in every row. VAL rows only.
Times: the parts of one frame between two synchronisations of the GPU, as in parts.py; a first line says whether the GPU was free."""
import argparse
import copy
import json
import os
import subprocess
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from half_pictures import enlarged  # path work: the neighbour probe
from omegaconf import OmegaConf
from parts import Clock  # path work: the neighbour probe
from torch.utils._pytree import tree_map
from whose_gap import numbers  # path work: the neighbour probe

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

PARTS = dict(image_encoder=torch.float16, fuser=torch.bfloat16, decoder=torch.float16, head=torch.float16)       # tried on one VAL frame: only the fuser runs over in fp16; bf16 is ten times coarser
FORMS = {"as is": None, "half": (1.0, False), "half+compile": (1.0, True), "half 0.75": (0.75, False), "half 0.5": (0.5, False)}
SHOW = ("topo_F1", "junction_F1", "F1@0.5", "miss_m", "heading_err_deg")
WARM = 10                                                                                   # frames left out of the times


class Half(torch.nn.Module):
    """a part in half precision and channels last, floats in and out; `share` < 1: the pictures are shrunk first (the geometry comes from the size of the full picture, which the model reads from its batch)"""

    def __init__(self, part, dtype, share, compiled, splats=0):
        super().__init__()
        self.part, self.dtype, self.share = copy.deepcopy(part).to(dtype).to(memory_format=torch.channels_last), dtype, share
        self.splats = splats                                                                # as many Gaussians as the full pictures give (`half_pictures.enlarged`)
        self.run = torch.compile(self.part) if compiled else self.part

    def forward(self, *xs):
        grid = [s // 8 for s in xs[0].shape[-2:]]
        if self.share < 1:                                                                  # the encoder's stride is 32
            xs = [F.interpolate(x, size=[int(round(s * self.share / 32)) * 32 for s in x.shape[-2:]], mode="bilinear", antialias=True) for x in xs]
        down = lambda t: t.to(self.dtype).contiguous(memory_format=torch.channels_last)  # noqa: E731
        y = tree_map(lambda t: t.float().contiguous(), self.run(*tree_map(down, list(xs))))
        return enlarged(y, grid) if self.splats else y


def one(m, p, batch, clock):
    """a frame through the front network with the parts `p` -> (dec, logits); the steps of `gcar_features.forward`"""
    m.image_encoder = p["image_encoder"]
    clock.start()
    cam = m.forward_features_camera(batch)
    clock.lap("camera_encoder")
    rad = m.forward_features_radar(batch)
    clock.lap("radar_encoder")
    c = m.gs_render_image(cam["features"], cam["centers"], cam["covariances"], cam["opacities"])[0]
    r = m.gs_render_radar(rad["features"], rad["centers"], rad["covariances"], rad["opacities"])[0]
    clock.lap("render")
    f = p["fuser"](c, r)
    clock.lap("fuser")
    dec = p["decoder"](f)
    clock.lap("decoder")
    out = p["head"](dec)
    clock.lap("map_head")
    clock.rows.append(clock.row)
    return dec, torch.cat([out[k] for k in GF.LAYERS], 1)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("run", nargs="+")
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--forms", nargs="+", default=list(FORMS), choices=list(FORMS))
    ap.add_argument("--student", help="an encoder trained on small pictures (half_pictures.py): the forms `student` and `student+compile` beside the others")
    a = ap.parse_args()
    dev, t0 = "cuda", time.time()
    torch.set_num_threads(2)
    free = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    print("GPU before the start:", free, "| load", os.getloadavg(), flush=True)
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
    own = {k: getattr(m, k) for k in PARTS}
    parts = {n: own if f is None else {k: Half(own[k], t, f[0] if k == "image_encoder" else 1.0, f[1]) for k, t in PARTS.items()} for n, f in FORMS.items() if n in a.forms}
    if a.student:
        ck = torch.load(a.student, map_location="cpu", weights_only=True)
        enc = copy.deepcopy(own["image_encoder"])
        enc.load_state_dict(ck["encoder"])
        for n, compiled in (("student", False), ("student+compile", True)):
            parts[n] = {k: Half(enc if k == "image_encoder" else own[k], t, ck["share"] if k == "image_encoder" else 1.0, compiled, ck.get("splats", 0) if k == "image_encoder" else 0) for k, t in PARTS.items()}
    names = ["stored"] + list(parts)
    P, clocks, off = {(r, n): [] for r in nets for n in names}, {n: Clock() for n in parts}, {n: [] for n in parts}
    with torch.no_grad():
        for j, b in enumerate(torch.utils.data.DataLoader(data, batch_size=1, shuffle=False, num_workers=2, collate_fn=GF.collate)):
            batch = dict(image=b["image"].to(dev), lidar2img=b["lidar2img"].to(dev), radar_points=[r.to(dev) for r in b["radar_points"]])
            old = V[rows[j]]["x"].to(dev)
            got = dict(stored=old[:39].half())
            for n, p in parts.items():
                dec, logits = one(m, p, batch, clocks[n])
                got[n] = ((GF.to_lane_layout(torch.cat([GF.project(dec[0].float(), *base), logits[0].float()])) - mean) / std).half()
                assert torch.isfinite(got[n]).all(), f"{n}: a number that is not finite in frame {j}"
                off[n].append(float((got[n].float() - got["stored" if n == "as is" or "as is" not in got else "as is"].float()).pow(2).mean().sqrt()))
            for r, (net, _) in nets.items():
                for n, x in got.items():
                    tk = net.tokens(torch.cat([x.to(old.dtype), old[39:]])[None])[1]
                    out = net.head(LN.head_batch(tk, None))
                    q = LLD.tokens_np(LLD.host_tokens(net.delivered(tk, out)), 0)
                    P[r, n].append(RO.graph(q, RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[q]))[0], q["valid"], RO.D115))
            if (j + 1) % 20 == 0 or j + 1 == len(toks):
                print(f"{j + 1}/{len(toks)} frames, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB", flush=True)
    from sway import put_right  # path work: the node misses of E504's probe
    S = [QE.Frame(q, q, t, 0, g) for q, (t, g) in enumerate(zip(toks, GtGenerator.score_graphs(BP.NUSC, toks)))]
    res = dict(gpu_before=free, frames=len(toks), runs=a.run, ms={n: c.table(WARM) for n, c in clocks.items()}, off={n: round(float(np.mean(v)), 4) for n, v in off.items()}, rows={})
    with QT.lattice(AD.LATTICE):
        for (r, n), p in P.items():
            k = dict(rec=QE.score_frames(p, S, records=True, lean=True)[1]["graph"], miss=[put_right(x, f.gt, 0, 0)[1][:, 0] for x, f in zip(p, S)])
            res["rows"][f"{r} {n}"] = numbers(k, range(len(S)))
    for n in names:
        v = [res["rows"][f"{r} {n}"] for r in nets]
        ms = "" if n not in parts else " | ms " + " ".join(f"{k} {t['median']:.1f}" for k, t in res["ms"][n].items())
        print(f"{n:13s}", "  ".join(f"{s} " + " / ".join(f"{q[s]:.4f}" for q in v) for s in SHOW), f"| features off by {res['off'].get(n, 0):.3f}{ms}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
