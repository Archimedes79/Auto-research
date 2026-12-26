"""Can the camera encoder read pictures of half the size and still give the ground map that it gives on full ones? The same encoder, trained on; everything behind it stays as it is.

    python -P half_pictures.py <out folder> [--steps 20000] [--bs 2] [--share 0.5] [--lr 1e-4] [--stop 200]        GPU, about 6 GB; GCAR_REPO, GCAR_WEIGHTS as in net/prep/foundation/README.md
    python -P front_speed.py x.json <run ...> --student <out folder>/encoder.pt                                    what the lanes and the clock say to it

Teacher: the stored ground maps (the 39 channels that the lane network reads, made by the network on full pictures); no lane GT is read. Loss: smooth L1 between the maps of the student and the stored ones,
in units of a channel's spread. Frames: TRAIN and the 183 additional training scenes (`more_scenes.json`); the scenes held out there and VAL are not trained on; every 1,000 steps the distance on 40 VAL frames.
Steps: the encoder's batch-norm statistics are taken anew on half pictures (200 batches, nothing trained; its own line in the log), then fixed; AdamW on the encoder alone, the gradient comes through the rasteriser,
the fuser, the decoder and the map head, which are frozen. Goes on from <out folder>/last.pt after a stop."""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

import GtGenerator
from lane_center.net.prep import frames as FR
from lane_center.net.prep import more_frames as MF
from lane_center.net.prep.foundation import gcar_features as GF
from lane_center.training import bflc_paths as BP

FEATS = os.path.join(FR.D, "feats")
NEW = 200                                                                                   # batches for the statistics


class Taught(torch.utils.data.Dataset):
    """a frame's pictures, matrices and radar as the front network reads them, and its stored ground map (39, 200, 200) float16"""

    def __init__(self, nusc, rows, cfg):
        self.rows = rows                                                                    # (token, folder, part, row)
        self.data = GF.GcarData(nusc, [r[0] for r in rows], *(OmegaConf.to_container(x, resolve=True) for x in (cfg.data.img_params, cfg.data.data_config.bev_aug_conf)))
        self.mm = {}

    def __len__(self):
        return len(self.rows)

    def item(self, i):
        _, folder, part, row = self.rows[i]
        if (folder, part) not in self.mm:                                                   # opened by the loader's worker
            self.mm[folder, part] = [np.load(os.path.join(folder, f"{part}_{g}.npy"), mmap_mode="r") for g in GF.GROUPS]
        return dict(self.data[i], map=torch.from_numpy(np.concatenate([np.asarray(m[row]) for m in self.mm[folder, part]])))

    def __getitem__(self, i):
        for k in range(6):                                                                  # a read of /mnt/c fails now and then for want of memory (ENOMEM) and works a moment later
            try:
                return self.item(i)
            except OSError as e:
                last, self.mm = e, {}
                time.sleep(2 * (k + 1))
        raise last


def collate(b):
    return dict(GF.collate(b), map=torch.stack([x["map"] for x in b]))


def order(n, count, seed):
    """`count` indices: whole shuffled passes one after the other"""
    g = torch.Generator().manual_seed(seed)
    return torch.cat([torch.randperm(n, generator=g) for _ in range(count // n + 1)])[:count].tolist()


def small(x, share):
    """as `front_speed.Half` shrinks them (the encoder's stride is 32)"""
    return F.interpolate(x, size=[int(round(s * share / 32)) * 32 for s in x.shape[-2:]], mode="bilinear", antialias=True)


class Shrunk(torch.nn.Module):
    """the encoder behind the shrinking, in bf16, floats out; the geometry comes from the size of the full picture, which the model reads from its batch"""

    def __init__(self, part, share):
        super().__init__()
        self.part, self.share = part, share

    def forward(self, x):
        with torch.autocast("cuda", torch.bfloat16):
            y = self.part(small(x, self.share).contiguous(memory_format=torch.channels_last))
        return {k: v.float() for k, v in y.items()}


class Front:
    """the front network from a batch to its map in units of the channels' spread"""

    def __init__(self, m, dev="cuda"):
        self.m, self.dev = m, dev
        self.base = [torch.from_numpy(v).to(dev) for v in GF.basis()]
        self.mean, self.std = (torch.as_tensor(np.asarray(v[:39, None, None], np.float32)).to(dev) for v in FR.norm_stats())

    def __call__(self, b):
        m, dev = self.m, self.dev
        batch = dict(image=b["image"].to(dev, non_blocking=True), lidar2img=b["lidar2img"].to(dev), radar_points=[r.to(dev) for r in b["radar_points"]])
        with torch.no_grad():
            rad = m.forward_features_radar(batch)
            r = m.gs_render_radar(rad["features"], rad["centers"], rad["covariances"], rad["opacities"])[0]
        cam = m.forward_features_camera(batch)
        c = m.gs_render_image(cam["features"], cam["centers"], cam["covariances"], cam["opacities"])[0]
        with torch.autocast(dev, torch.bfloat16):
            dec = m.decoder(m.fuser(c, r))
            out = m.head(dec)
        x = torch.cat([torch.stack([GF.project(d.float(), *self.base) for d in dec]), *(out[k].float() for k in GF.LAYERS)], 1)
        return (GF.to_lane_layout(x) - self.mean) / self.std

    def target(self, b):
        return (b["map"].to(self.dev).float() - self.mean) / self.std


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop", type=int, help="end after this many steps (a trial); the plan stays that of --steps")
    a = ap.parse_args()
    torch.manual_seed(a.seed), torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.txt"), "a", encoding="utf-8")

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True), log.write(time.strftime("%H:%M:%S ") + s + "\n"), log.flush()
    module, cfg = GF.load(os.environ.get("GCAR_REPO"), os.environ.get("GCAR_WEIGHTS"))
    m, enc = module.model, module.model.image_encoder
    m.image_encoder = Shrunk(enc.to(memory_format=torch.channels_last), a.share)
    front, toks = Front(m), GF.sample_tokens()
    of, pool = MF.scenes("train183")[0], os.path.join(FEATS, f"more_{MF.scenes('train183')[0]}")
    with open(os.path.join(pool, "train_tokens.json")) as fh:
        extra = json.load(fh)
    rows = [(t, FEATS, "train", i) for i, t in enumerate(toks["train"])] + [(extra[i], pool, "train", i) for i in MF.places("train183")[0]]
    held = [(t, FEATS, "val", i) for i, t in enumerate(toks["val"])][::22]
    root = GF.need_raw(BP.NUSC)
    nusc = GtGenerator.light_nuscenes(root, GF.VERSION, scenes=GF.scene_names([r[0] for r in rows + held], root), cameras=GF.CAMERAS)
    data, val = Taught(nusc, rows, cfg), Taught(nusc, held, cfg)
    args = {k: v for k, v in vars(a).items() if k not in ("out", "stop", "workers")}
    say(f"{len(rows)} frames ({len(toks['train'])} of TRAIN, the rest of {of}), {len(held)} of VAL to look at; {args}; {sum(p.numel() for p in enc.parameters()) / 1e6:.1f} M numbers trained")
    load = lambda d, idx, **k: torch.utils.data.DataLoader(torch.utils.data.Subset(d, idx), collate_fn=collate, pin_memory=True, **k)  # noqa: E731

    def look():
        with torch.no_grad():
            e = torch.stack([(front(b) - front.target(b)).pow(2).mean((0, 2, 3)) for b in load(val, range(len(val)), batch_size=1, num_workers=2)]).mean(0)
        return f"VAL off by {float(e.mean().sqrt()):.3f} (dec32 {float(e[:32].mean().sqrt()):.3f}, logit7 {float(e[32:].mean().sqrt()):.3f})"
    last = os.path.join(a.out, "last.pt")
    ck = torch.load(last, map_location="cpu", weights_only=True) if os.path.exists(last) else None
    if ck:
        assert ck["args"] == args, f"{last} is of another training: {ck['args']}"
        enc.load_state_dict(ck["encoder"])
    else:
        say("the encoder as it is, on small pictures:", look())
        norms = [x for x in enc.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]
        for x in norms:
            x.reset_running_stats()
            x.momentum = None                                                               # the plain mean over the batches
            x.train()
        with torch.no_grad():
            for b in load(data, order(len(data), NEW * a.bs, a.seed + 1), batch_size=a.bs, num_workers=a.workers):
                m.image_encoder(b["image"].to("cuda").flatten(0, 1))
        enc.eval()
        say(f"the statistics of {len(norms)} batch norms taken anew on {NEW * a.bs} frames, nothing trained:", look())
    for p in enc.parameters():
        p.requires_grad_(True)
    decay = [p for p in enc.parameters() if p.ndim > 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.01), dict(params=[p for p in enc.parameters() if p.ndim <= 1], weight_decay=0.0)], lr=a.lr)
    warm = 500
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 0.5 * (1 + np.cos(np.pi * min(s / a.steps, 1.0)))))
    step = 0
    if ck:
        opt.load_state_dict(ck["opt"]), plan.load_state_dict(ck["plan"])
        step = ck["step"]
        say(f"goes on from step {step}")

    def keep():
        torch.save(dict(encoder=enc.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), step=step, args=args), last + ".part")
        os.replace(last + ".part", last)
    t0, first, sums = time.time(), step, []
    for b in load(data, order(len(data), a.steps * a.bs, a.seed)[step * a.bs:], batch_size=a.bs, num_workers=a.workers, prefetch_factor=2):
        loss = F.smooth_l1_loss(front(b), front.target(b))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        if torch.isfinite(norm):
            opt.step()
        else:
            say(f"step {step}: the gradient is not finite, no update")
        plan.step()
        step += 1
        sums.append(loss.detach())
        if step % 50 == 0:
            v = float(torch.stack(sums).mean())
            assert np.isfinite(v), f"the loss is not finite at step {step}"
            say(f"step {step}/{a.steps} loss {v:.4f} grad {float(norm):.3f} lr {plan.get_last_lr()[0]:.2e} {(time.time() - t0) / (step - first):.3f} s/step, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
            sums = []
        if step % 1000 == 0 or step == a.steps or step == a.stop:
            keep()
            say(f"step {step}:", look())
        if step == a.stop:
            break
    if step == a.steps:
        torch.save(dict(encoder=enc.state_dict(), share=a.share, args=args), os.path.join(a.out, "encoder.pt"))
        say("done", os.path.join(a.out, "encoder.pt"))


if __name__ == "__main__":
    main()
