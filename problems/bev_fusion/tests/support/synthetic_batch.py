"""A synthetic cached batch for the tiny model (CachedBEVFusionModel on a small grid): front-camera features of the kind the config names, five radars as on
the car, ego motion.
    from bev_fusion.tests.support.synthetic_batch import batch_for
    batch = batch_for(model.cfg)                   # B 2, 3 frames, seed 0"""
import math

import torch

from bev_fusion.net.model.lift_pd import Grid
from bev_fusion.tests.support import synthetic_world as sw

from bev_fusion.net.model.bevfusion_camera import DEPTHS, bevfusion_ida
from bev_fusion.net.model.camera_encoder import nuscenes_front_ida
from bev_fusion.net.prep.feature_cache import FEAT_HW, N_CTX, N_PROB
from bev_fusion.net.model.interface import RADAR_FIELDS
from bev_fusion.net.prep.nuscenes_dataset import DST_HW


def front_camera(dtype=torch.float64, x0=0.0):
    """A synthetic front camera: 1.5 m high, looking along +x, f = 633 px on an 800 x 448 image (half resolution) -> (K, T_cam_car, (h, w))."""
    K = torch.tensor([[633.0, 0, 399.5], [0, 633.0, 223.5], [0, 0, 1]], dtype=dtype)
    R = torch.tensor([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=dtype)                # car -> cam axes
    t = -R @ torch.tensor([x0, 0.0, 1.5], dtype=dtype)
    T = torch.eye(4, dtype=dtype)
    T[:3, :3], T[:3, 3] = R, t
    return K, T, (448, 800)


def batch_for(cfg, B=2, Fn=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    K, T, _ = front_camera(torch.float32)
    K = K.clone()
    K[:2] *= 2                                                   # the synthetic camera at the original 1600 x 900 resolution
    bevf = cfg.camera_features == "bevfusion"                    # the cached BEVFusion features: own depth bins, stride 8, own crop
    n_d, hw_f = (len(DEPTHS), (32, 88)) if bevf else (N_PROB, FEAT_HW)
    prob = torch.rand(B, Fn, n_d, *hw_f, generator=g)
    rig = torch.eye(4).repeat(5, 1, 1)                           # five radars as on the car: front, two front corners, two rear
    for i, (x, y, yaw) in enumerate([(3.4, 0.0, 0.0), (2.4, 0.8, 1.04), (2.4, -0.8, -1.04), (-1.0, 0.9, 2.1), (-1.0, -0.9, -2.1)]):
        rig[i, :2, :2] = torch.tensor([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        rig[i, :2, 3] = torch.tensor([x, y])
    b = {"K": K.expand(B, Fn, 3, 3).clone(), "T_cam_car": T.expand(B, Fn, 4, 4).clone(), "radar_poses": rig.expand(B, 5, 4, 4).clone(),
         "ida": bevfusion_ida() if bevf else nuscenes_front_ida(dst_hw=DST_HW),
         "hw": DST_HW, "prob": prob / prob.sum(2, keepdim=True), "ctx": torch.randn(B, Fn, N_CTX, *hw_f, generator=g),
         "v": torch.full((B,), 8.0), "omega": torch.full((B,), 0.05),
         "steps": [[]] + [[(torch.full((B,), 1 / 12), torch.full((B,), 8.0), torch.full((B,), 0.05))] * k for k in range(1, Fn)],
         "radar": dict({f: torch.randn(40, generator=g) for f in RADAR_FIELDS},          # the contract's detection fields
                       x=torch.rand(40, generator=g) * 15, y=torch.rand(40, generator=g) * 14 - 7, r=torch.rand(40, generator=g) * 15,
                       dt=torch.rand(40, generator=g) * 0.5, b=torch.arange(40) % B)}
    if cfg.camera_features == "dual":
        p2 = torch.rand(B, Fn, len(DEPTHS), 32, 88, generator=g)
        b.update(prob2=p2 / p2.sum(2, keepdim=True), ctx2=torch.randn(B, Fn, N_CTX, 32, 88, generator=g), ida2=bevfusion_ida())
    if cfg.camera_student:                                       # the student reads the current key-frame image
        b["lane_img"] = torch.randint(0, 256, (B, 3, *DST_HW), dtype=torch.uint8, generator=g)
    return b


def keyframe(cfg, i):
    """keyframe i of one synthetic scene as an item of the cached dataset: camera features (both sources of 'dual'), the key-frame image of a camera student
    and the radar of `batch_for`, the ego steps, and the GT of the synthetic world at the keyframe before, now and after (0.5 s apart)"""
    b = batch_for(cfg, B=1, seed=i)
    scene, grid = sw.demo_scene().step(0.5 * i), Grid()
    sources = ("", "2") if "prob2" in b else ("",)
    frames = [{"img": torch.zeros(1), "cam_vec": torch.zeros(1), "K": b["K"][0, f], "T_cam_car": b["T_cam_car"][0, f],
               **{k + s: b[k + s][0, f] for s in sources for k in ("prob", "ctx")}, "steps": [tuple(float(x) for x in s) for s in b["steps"][f]]}
              for f in range(3)]
    item = {"token": f"k{i}", "frames": frames, "radar": {k: v for k, v in b["radar"].items() if k != "b"}, "radar_poses": b["radar_poses"][0], "ida": b["ida"],
            "gap_steps": {key: [(sign / 12, 8.0, 0.05)] * 6 for key, sign in (("prev", -1), ("next", 1))}, "ego": {"v": 8.0, "omega": 0.05},
            "gt": {key: sw.synthetic_gt(scene.step(dt), grid) for key, dt in (("prev", -0.5), ("cur", 0.0), ("next", 0.5))}}
    item.update({k: b[k] for k in ("ida2",) if k in b})
    if "lane_img" in b:
        item["lane_img"] = b["lane_img"][0]
    return item
