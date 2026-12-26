"""The lane network's input from the front network on half pictures (E505's taught encoder, `carried.FRONTS["half1"]`): the features of TRAIN and VAL and their carried states, below `<data>/lane_center/b123/feats/half1/`.

    python -P make_half.py feats <encoder.pt> <inputs.pkl>      GPU, about 3 GB, 0.2 s a frame; goes on from its marks (E505's probe folder on PYTHONPATH; GCAR_REPO, GCAR_WEIGHTS as in net/prep/foundation/README.md)
    python -P make_half.py states                               CPU: the carried states, by `carried.build`
    python -P make_half.py check                                CPU: every row there; how far the maps are from the published network's, on TRAIN and on VAL

The form is the one E505 timed: the camera encoder on 224 x 384, half precision, compiled (`front_speed.Half`). TRAIN's matrices and radar points come from E505's pack, VAL's from the front network's own loader.
The part `val` keeps the row numbers of the stored one, where the TEST rows lie too: only the rows of data/splits.json['val'] are made, the others stay zero, and the index of the states does not know them."""
import argparse
import json
import os
import pickle
import shutil
import sys
import time
import warnings

import numpy as np
import torch
from omegaconf import OmegaConf

import GtGenerator
from lane_center.net.prep import carried as CR
from lane_center.net.prep import frames as FR
from lane_center.net.prep import road_targets as RT
from lane_center.net.prep.foundation import gcar_features as GF
from lane_center.training import bflc_paths as BP

FRONT = "half1"
FOLDER = CR.folder(FRONT)


def rows_of(part):
    """the rows of a part that are made: every row of TRAIN, VAL's own of the part `val`"""
    if part == "train":
        return list(range(len(GF.sample_tokens()["train"])))
    with open(os.path.join(BP.ROOT, "data", "splits.json")) as fh:
        return sorted(int(r) for r in json.load(fh)["val"])


class Inputs(torch.utils.data.Dataset):
    """what the front network reads of a frame; a read that fails for want of memory is made again"""

    def __init__(self, load, n):
        self.load, self.n = load, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return RT.stored(self.load, i)


def opened(part, n):
    """the part's two files, made when they are not there: {group: (file, offset, bytes of a row)}. Plain writes, no memory map (its flush ended a run of E506 with ENOMEM)"""
    out = {}
    for g, c in GF.GROUPS.items():
        p = os.path.join(FOLDER, f"{part}_{g}.npy")
        if not os.path.exists(p):
            np.lib.format.open_memmap(p, mode="w+", dtype=np.float16, shape=(n, c, 200, 200))
        head = np.load(p, mmap_mode="r")
        assert head.shape == (n, c, 200, 200) and head.dtype == np.float16, f"{p}: another array"
        out[g] = open(p, "r+b", buffering=0), head.offset, c * 200 * 200 * 2
    return out


def mark(part, n=None):
    """how many of the part's rows are safely on the disk; n: say so"""
    p = os.path.join(FOLDER, f"{part}.made")
    if n is not None:
        with open(p + ".tmp", "w") as fh:
            fh.write(str(n))
        os.replace(p + ".tmp", p)
    return int(open(p).read()) if os.path.exists(p) else 0


def feats(a):
    from front_speed import PARTS, Half, one  # path work: E505's probe folder on PYTHONPATH
    from half_pictures import Taught  # path work: the same
    from parts import Clock  # path work: the same
    os.makedirs(FOLDER, exist_ok=True)
    kept = os.path.join(FOLDER, "encoder.pt")
    if not os.path.exists(kept):
        shutil.copyfile(a.encoder, kept + ".tmp")
        os.replace(kept + ".tmp", kept)
    assert BP.file_sha256(kept).startswith(CR.FRONTS[FRONT]), f"{kept} is not the encoder that `carried.FRONTS` names"
    module, cfg = GF.load(os.environ.get("GCAR_REPO"), os.environ.get("GCAR_WEIGHTS"))
    m, root, ck = module.model, GF.need_raw(BP.NUSC), torch.load(kept, map_location="cpu", weights_only=True)
    m.image_encoder.load_state_dict(ck["encoder"])
    net = {k: Half(getattr(m, k), t, ck["share"] if k == "image_encoder" else 1.0, True, ck.get("splats", 0) if k == "image_encoder" else 0) for k, t in PARTS.items()}
    mean, base = (torch.from_numpy(v).cuda() for v in GF.basis())
    toks, clock = GF.sample_tokens(), Clock()
    for part in ("val", "train"):
        rows, done = rows_of(part), mark(part)
        if done == len(rows):
            print(part, "is complete", flush=True)
            continue
        if part == "val":
            mine = [toks[part][r] for r in rows]
            nusc = GtGenerator.light_nuscenes(root, GF.VERSION, scenes=GF.scene_names(mine, root), cameras=GF.CAMERAS)
            load = GF.GcarData(nusc, mine, *(OmegaConf.to_container(x, resolve=True) for x in (cfg.data.img_params, cfg.data.data_config.bev_aug_conf))).__getitem__
        else:
            with open(a.inputs, "rb") as fh:
                load = Taught(pickle.load(fh), [(toks[part][r], None, None, None) for r in rows], cfg, root).sample
        files, t0 = opened(part, len(toks[part])), time.time()
        end = min(len(rows), done + a.stop) if a.stop else len(rows)
        todo = torch.utils.data.Subset(Inputs(load, len(rows)), range(done, end))
        with torch.no_grad():
            for n, b in enumerate(torch.utils.data.DataLoader(todo, batch_size=1, num_workers=a.workers, collate_fn=GF.collate), done + 1):
                dec, logits = one(m, net, dict(image=b["image"].cuda(), lidar2img=b["lidar2img"].cuda(), radar_points=[r.cuda() for r in b["radar_points"]]), clock)
                for g, v in dict(dec32=GF.project(dec[0].float(), mean, base), logit7=logits[0].float()).items():
                    v = GF.to_lane_layout(v).half().cpu().numpy()
                    assert np.isfinite(v).all(), f"{part} {rows[n - 1]}: a number that is not finite"
                    fh, at, size = files[g]
                    fh.seek(at + rows[n - 1] * size)
                    assert fh.write(v.tobytes()) == size
                if n % 200 == 0 or n == end:
                    [os.fsync(fh.fileno()) for fh, _, _ in files.values()]
                    mark(part, n)
                    print(f"{part} {n}/{len(rows)}, {(time.time() - t0) / (n - done):.3f} s a frame, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB", flush=True)


def complete():
    for part in ("val", "train"):
        assert mark(part) == len(rows_of(part)), f"{part}: {mark(part)} of {len(rows_of(part))} rows are made: `feats` again"


def states(_):
    complete()
    for part in ("val", "train"):
        CR.build(part, front=FRONT)


def check(_):
    """every row holds numbers; the distance to the stored maps in units of a channel's spread, on every 8th VAL frame (E505's `front_speed` read 0.452 on the same 110) and every 40th of TRAIN"""
    complete()
    std = FR.norm_stats()[1][:CR.C, None, None]
    for part, step in (("val", 8), ("train", 40)):
        with open(os.path.join(BP.ROOT, "data", "splits.json")) as fh:
            order = [int(r) for r in json.load(fh)[part]]
        new, old = ([np.load(os.path.join(f, f"{part}_{g}.npy"), mmap_mode="r") for g in GF.GROUPS] for f in (FOLDER, CR.folder()))
        empty = [r for r in rows_of(part) if not np.asarray(new[1][r, :, ::20, ::20]).any()]
        at = lambda mm, r: np.concatenate([np.asarray(m[r], np.float32) for m in mm]) / std  # noqa: E731
        off = [float(np.sqrt(np.mean((at(new, r) - at(old, r)) ** 2))) for r in order[::step]]
        print(f"{part}: {len(rows_of(part))} rows, {len(empty)} empty | off by {np.mean(off):.3f} of a channel's spread (worst frame {max(off):.3f}) on {len(off)} frames", flush=True)
        assert not empty
    for part in ("val", "train"):
        s = CR.Carried(part, CR.OPTION[2])
        print(f"{part}: {len(s.at)} states of {s.want}")


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("feats", "states", "check"))
    ap.add_argument("encoder", nargs="?")
    ap.add_argument("inputs", nargs="?")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stop", type=int, help="a try: end a part after so many frames; the next call goes on from there")
    a = ap.parse_args()
    torch.set_num_threads(2)
    dict(feats=feats, states=states, check=check)[a.what](a)


if __name__ == "__main__":
    sys.exit(main())
