"""The committed system at a CPU size: the base config (training/configs/base.json) through net/chain.py, with SIZES only shrunk, and its batches of nuScenes
mini keyframes from the site's caches.

    cfg, model, loss = base_system()          # every kind of every slot is the base config's; SHRINK below changes widths only
    items = mini_items(cfg, model.cfg, 2)     # the first mini keyframes (mid-scene) whose features, BEVFusion features and key-frame image the caches hold

SHRINK, what is changed against the base config and why (CPU, 2 threads, seconds per step): trunk_width 1.0 -> 0.25, c_fuse 80 -> 24, trunk_detail 32 -> 8,
head_channels 96 -> 32, c_cam 64 -> 16, oversample 4 -> 1 (the lift's samples per cell); trunk_pretrained off (the DualBEV trunk weights fit only width 1.0
with c_fuse 80: the same trunk, randomly initialised). c_rad stays 64 (delta_slots needs >= 61). Kept: the camera features 'dual' (DualBEV + BEVFusion
caches), the lane branch res4 with its pretrained ResNet-50 stage, the delta-slot radar encoder with its side loss, the window memory, the motion block with
its three levels and the box velocity from its field, the object direction and moving heads, the 1 m centre-line head, the loss of the base config.
The data: nuScenes mini (its keyframes are trainval's: the site's caches hold those of the large split), the exact GT and radar caches off (nothing is written
into the shared caches; the values are the same)."""
import dataclasses
import os

from bev_fusion.net import chain, netpath
from bev_fusion.net.prep.batches import make_datasets
from bev_fusion.net.prep.image_cache import image_path

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BASE = os.path.join(ROOT, "training", "configs", "base.json")
SHRINK = dict(trunk_width=0.25, c_fuse=24, trunk_detail=8, head_channels=32, c_cam=16, oversample=1, trunk_pretrained="")


def base_config():
    """the base config's network on nuScenes mini at the CPU size (SHRINK)"""
    cfg = chain.read_config(BASE)
    return dataclasses.replace(cfg, model=dict(cfg.model, **SHRINK), data_root=netpath.nuscenes_root(mini=True), version="v1.0-mini", train_scenes=(),
                               val_scenes=(), gt_cache="", radar_cache="")


def base_system():
    """(cfg, model, loss) of the base config at the CPU size, built by the chain"""
    cfg = base_config()
    model, loss, cached = chain.build(cfg)
    assert cached and model.cfg.camera_features == "dual" and model.lane is not None and model.motion_block is not None and model.head_1m is not None
    return cfg, model, loss


def mini_items(cfg, mcfg, n):
    """the first n dataset items of the mini train keyframes whose every input the site's caches hold (a keyframe of a scene outside the large split has
    none), in the dataset's order"""
    ds = make_datasets(cfg, mcfg)[0]
    out = []
    for i, tok in enumerate(ds.samples):
        cam = ds.nusc.get("sample", tok)["data"]["CAM_FRONT"]                 # the key frame (the older frames are sweeps of the same cached scenes)
        if not all(st.has(cam) for st in ds.stores) or not os.path.exists(image_path(ds.lane_images, cam)):
            continue
        out.append(ds[i])
        if len(out) == n:
            return out
    raise FileNotFoundError(f"only {len(out)} of {n} mini keyframes are in the caches of {netpath.site()} (README: what the tests need beside the code)")
