"""nuScenes samples for the whole chain: front camera history + all radars + ego motion + GT.

One sample = keyframe k (it needs a previous and a next keyframe, for the GT at about -0.5 / 0 / +0.5 s):
- camera: the CAM_FRONT image at k and n_cam - 1 older 12 Hz frames (every `cam_stride`-th sweep), each resized and
  cropped like DualBEV's test pipeline (1600 x 900 -> 704 x 256, `camera_encoder.nuscenes_front_ida`) and normalised;
  per frame its intrinsics K, T_cam_car, the image transform ida, the 27-value camera vector of the depth head and the
  ego steps (dt, v, omega) from that frame to the current one (for `splat.splat_window` / `chain_positions`)
- radar: every sweep of the five radars within `radar_window` seconds before the current camera time (and up to it);
  each detection moved into the ego frame of the current camera time by the EXACT poses (static content exact) plus,
  optionally, its measured radial motion vr * u * age (the only object motion a radar measures); per detection:
  b (sample index after collation), x, y (m), r (range from its sensor), psi (ray direction in the current frame), vr
  (ego-compensated radial velocity, m/s), rcs, dt (age, s), sensor (0..4) - the format of net/model/radar_bev.py
  radar_per_frame (t25, default off): item["radar_seq"] = the same set for EVERY camera frame of the window (index 0 = the current
  frame = item["radar"]), each made at THAT frame's camera time and moved into that frame's ego frame; with radar_window 0.09 the
  newest sweep of each radar (about 54 detections in the grid per keyframe against 300 for 0.5 s): the radar input of a network that
  gets one frame and one sweep per step
- GT: the generator object `GtGenerator.GtGenerator`, `training_sample` (cur / prev / next with their ego steps), optionally cached as compressed
  float16 npz in a cache folder of this project (derived data, not in git; written atomically, a broken file is rebuilt)
- meta: tokens, timestamps, the ego speed and yaw rate of the last camera frame
Raw data is read through the views of the data root (net/netpath.nuscenes_root; datasets/nuscenes/README.md).
Splits: official nuScenes train / val scene names restricted to the scenes on disk (`available_scenes`).
Tests: tests/test_nuscenes_dataset.py
"""
import os

import numpy as np
import torch
from PIL import Image

import GtGenerator
from GtGenerator import pose_matrix

from bev_fusion.net.prep.images import IMG_MEAN, IMG_STD, camera_vector, nuscenes_front_ida
from bev_fusion.net.prep.geometry import Grid

RADARS = ("RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT")
DST_HW = (256, 704)
_PCD_KINDS = {"F": "f", "I": "i", "U": "u"}
_POOL = {}                                            # pid -> thread pool of the file reads (a forked loader worker makes its own)


def parse_radar_pcd(raw, invalid_states=(0,), dynprop_states=range(7), ambig_states=(3,)):
    """(18, n) float64 points of the bytes of a nuScenes radar .pcd (binary), the same numbers as nuscenes.utils.data_classes.RadarPointCloud.
    from_file with its default filters (valid cluster, dynamic property 0 - 6, unambiguous Doppler) - without its Python loop over the
    points and the fields (about 25 x faster); an empty cloud (a NaN in the first point) gives (18, 0). The self-test compares both."""
    cut = raw.find(b"DATA binary\n")
    assert cut >= 0, "not a binary .pcd"
    head = {l.split(" ")[0]: l.split(" ")[1:] for l in raw[:cut].decode("utf-8").split("\n") if l and not l.startswith("#")}
    assert all(c == "1" for c in head["COUNT"]) and int(head["HEIGHT"][0]) == 1, "only COUNT 1 and HEIGHT 1 are supported"
    dt = np.dtype([(n, f"<{_PCD_KINDS[t]}{s}") for n, t, s in zip(head["FIELDS"], head["TYPE"], head["SIZE"])])
    arr = np.frombuffer(raw, dtype=dt, count=int(head["WIDTH"][0]), offset=cut + len(b"DATA binary\n"))
    pts = np.stack([arr[n].astype(np.float64) for n in dt.names])
    if np.isnan(pts[:, 0]).any():
        return np.zeros((pts.shape[0], 0))
    pts = pts[:, np.isin(pts[-4], list(invalid_states))]                # invalid_state
    pts = pts[:, np.isin(pts[3], list(dynprop_states))]                 # dyn_prop
    return pts[:, np.isin(pts[11], list(ambig_states))]                 # ambig_state


def read_files(paths, workers=8):
    """the bytes of the files, read together by a thread pool (the open / read latency of the network file system overlaps; the order is kept)"""
    def one(p):
        with open(p, "rb") as f:
            return f.read()
    if len(paths) < 2:
        return [one(p) for p in paths]
    from concurrent.futures import ThreadPoolExecutor
    pool = _POOL.setdefault(os.getpid(), ThreadPoolExecutor(workers))
    return list(pool.map(one, paths))


def available_scenes(nusc, split):
    """official split ('train' / 'val' / 'mini_train' / 'mini_val') restricted to scenes whose CAM_FRONT keyframes exist."""
    from nuscenes.utils.splits import create_splits_scenes
    names = set(create_splits_scenes()[split])
    out = []
    for sc in nusc.scene:
        if sc["name"] not in names:
            continue
        s = nusc.get("sample", sc["first_sample_token"])
        sd = nusc.get("sample_data", s["data"]["CAM_FRONT"])
        if os.path.exists(os.path.join(nusc.dataroot, sd["filename"])):
            out.append(sc["token"])
    return out


class FrontRadarDataset(torch.utils.data.Dataset):
    def __init__(self, dataroot, version, scenes=None, grid=None, n_cam=3, cam_stride=2, radar_window=0.5,
                 radar_doppler_shift=True, with_gt=True, gt_ss=4, cache_dir=None, nusc=None, radar_per_frame=False):
        self.gt = GtGenerator.GtGenerator(dataroot, version, nusc=nusc)
        self.nusc, self.root = self.gt.nusc, dataroot
        self.grid = grid or Grid()
        self.n_cam, self.cam_stride, self.radar_window, self.radar_per_frame = n_cam, cam_stride, radar_window, radar_per_frame
        self.doppler_shift, self.with_gt, self.gt_ss, self.cache_dir = radar_doppler_shift, with_gt, gt_ss, cache_dir
        scenes = set(scenes) if scenes is not None else {s["token"] for s in self.nusc.scene}
        self.samples = [s["token"] for s in self.nusc.sample if s["scene_token"] in scenes and s["prev"] and s["next"]]
        self.ida = nuscenes_front_ida(dst_hw=DST_HW)

    def __len__(self):
        return len(self.samples)

    # ---- camera
    def _image_uint8(self, sd):
        """(H, W, 3) uint8 RGB after the resize + crop of self.ida (also what the lane-branch image cache stores)."""
        img = Image.open(os.path.join(self.root, sd["filename"])).convert("RGB")
        s = self.ida[0, 0].item()
        w, h = int(round(img.width * s)), int(round(img.height * s))
        top = h - DST_HW[0]
        img = img.resize((w, h), Image.BILINEAR).crop((0, top, DST_HW[1], h))
        return np.asarray(img)

    def _image(self, sd):
        x = (torch.tensor(self._image_uint8(sd), dtype=torch.float32) - torch.tensor(IMG_MEAN)) / torch.tensor(IMG_STD)
        return x.permute(2, 0, 1)

    def _cam_frames(self, token):
        track = self.gt.camera_track(token)
        cur = self.gt.cam(token)
        i0 = [t["token"] for t in track].index(cur["token"])
        idx = [max(0, i0 - k * self.cam_stride) for k in range(self.n_cam)]
        frames = []
        for i in idx:
            sd = track[i]
            cs = self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            K = torch.tensor(cs["camera_intrinsic"], dtype=torch.float32)
            T_c2e = torch.tensor(pose_matrix(cs), dtype=torch.float32)
            steps = self.gt.ego_steps(sd["timestamp"], cur["timestamp"], track) if i != i0 else []
            cv = camera_vector(K[None], self.ida[None, :2, :2], self.ida[None, :2, 2], T_c2e[None])[0]
            frames.append({"img": self._image(sd), "K": K, "T_cam_car": torch.linalg.inv(T_c2e), "cam_vec": cv,
                           "steps": steps, "timestamp": sd["timestamp"], "token": sd["token"]})
        return frames, track, cur

    # ---- radar
    def _radar(self, sample, cur_sd):
        T_cur = pose_matrix(self.nusc.get("ego_pose", cur_sd["ego_pose_token"]))
        T_cur_inv = np.linalg.inv(T_cur)
        t_cur = cur_sd["timestamp"]
        cols = {k: [] for k in ("x", "y", "r", "psi", "vr", "rcs", "dt", "sensor")}
        sweeps = []                                                         # (radar index, sample_data) of every sweep used, in the order of the loop
        for si, ch in enumerate(RADARS):
            sd = self.nusc.get("sample_data", sample["data"][ch])
            while sd["next"] and self.nusc.get("sample_data", sd["next"])["timestamp"] <= t_cur:
                sd = self.nusc.get("sample_data", sd["next"])          # newest sweep not after the camera time
            while sd is not None and (t_cur - sd["timestamp"]) * 1e-6 <= self.radar_window:
                if sd["timestamp"] <= t_cur:
                    sweeps.append((si, sd))
                sd = self.nusc.get("sample_data", sd["prev"]) if sd["prev"] else None
        raws = read_files([os.path.join(self.root, sd["filename"]) for _, sd in sweeps])      # the files together: the open / read latency overlaps
        for (si, sd), raw in zip(sweeps, raws):
            P = parse_radar_pcd(raw)
            cs = self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            T_s2e = pose_matrix(cs)
            T_e2g = pose_matrix(self.nusc.get("ego_pose", sd["ego_pose_token"]))
            T = T_cur_inv @ T_e2g @ T_s2e                           # sensor -> current ego frame (exact)
            xs, ys = P[0], P[1]
            phi = np.arctan2(ys, xs)                                # ray in the sensor frame
            vr = P[8] * np.cos(phi) + P[9] * np.sin(phi)            # vx_comp, vy_comp: the radial vector
            age = (t_cur - sd["timestamp"]) * 1e-6
            if self.doppler_shift:
                rng = np.hypot(xs, ys)
                scale = (rng + vr * age) / np.maximum(rng, 1e-6)    # radial motion along the ray
                xs, ys = xs * scale, ys * scale
            pts = np.stack([xs, ys, np.zeros_like(xs), np.ones_like(xs)])
            q = T @ pts
            sensor_now = T @ np.array([0.0, 0.0, 0.0, 1.0])
            cols["x"].append(q[0])
            cols["y"].append(q[1])
            cols["r"].append(np.hypot(q[0] - sensor_now[0], q[1] - sensor_now[1]))
            cols["psi"].append(np.arctan2(q[1] - sensor_now[1], q[0] - sensor_now[0]))
            cols["vr"].append(vr)
            cols["rcs"].append(P[5])
            cols["dt"].append(np.full(len(xs), age))
            cols["sensor"].append(np.full(len(xs), si))
        out = {k: torch.tensor(np.concatenate(v) if v else np.zeros(0), dtype=torch.float32) for k, v in cols.items()}
        out["sensor"] = out["sensor"].long()
        return out

    def _radar_poses(self, sample):
        """(5, 4, 4) sensor -> vehicle matrices of the radars (RADARS order): the rig calibration the radar fan is made from"""
        poses = []
        for ch in RADARS:
            cs = self.nusc.get("calibrated_sensor", self.nusc.get("sample_data", sample["data"][ch])["calibrated_sensor_token"])
            poses.append(torch.tensor(pose_matrix(cs), dtype=torch.float32))
        return torch.stack(poses)

    # ---- GT (optionally cached)
    def gt_signature(self):
        """identity of the GT this dataset reads: '<res>_<ss>_<the generator's store key>', the suffix of its GT cache files; recorded by train.py
        (runs/<name>/gt.json) and by the evaluation (metrics.json, the suite's manifest). The store key names the GT, not the code (store_signature: an edit
        of the generator that changes no GT keeps it, so the cache files and the records stay valid).
        A grid with other extents than the default front grid (x 0..60 m, y -26..26 m) is another GT of the same resolution: its
        extents follow the resolution ('0.5_x0_40_y-20_20_4_<signature>'). The default keeps the names of every existing cache file."""
        g, d = self.grid, Grid()
        ext = "" if (g.x_min, g.x_max, g.y_min, g.y_max) == (d.x_min, d.x_max, d.y_min, d.y_max) \
            else "_x%g_%g_y%g_%g" % (g.x_min, g.x_max, g.y_min, g.y_max)
        return f"{g.res}{ext}_{self.gt_ss}_{self.gt.store_signature()}"

    def ground_truth(self, token):
        """the GT dict of the keyframe `token` (GtGenerator's training sample: the layers before, at and after it), from the GT cache when it holds it (else
        made and written there); the generator's store key is part of the cache name, so GT cached for another GT version is never reused"""
        path = os.path.join(self.cache_dir, f"{token}_{self.gt_signature()}.npz") if self.cache_dir else None
        if path and os.path.exists(path):
            try:
                with np.load(path, allow_pickle=True) as z:
                    return z["gt"].item()
            except Exception as e:                    # noqa: BLE001  an empty / truncated file of a killed writer: built again
                if not getattr(self, "_told_rebuild", False):     # said once per process: a cache that never reads (permissions) shows
                    print(f"GT cache: {os.path.basename(path)} unreadable ({type(e).__name__}), built again", flush=True)
                    self._told_rebuild = True
        g = self.gt.training_sample(token, self.grid, self.gt_ss)
        if path:
            os.makedirs(self.cache_dir, exist_ok=True)
            small = {k: {n: (a.astype(np.float16) if isinstance(a, np.ndarray) and a.dtype == np.float32 else a)
                         for n, a in v.items()} for k, v in g.items()}
            tmp = f"{path}.tmp.{os.getpid()}"         # a file object: savez would append .npz to a name without it
            try:
                with open(tmp, "wb") as f:
                    np.savez_compressed(f, gt=np.array(small, dtype=object))
                os.replace(tmp, path)                 # atomic: a reader (or a killed writer) never leaves a partial file
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
        return g

    def __getitem__(self, i):
        token = self.samples[i]
        sample = self.nusc.get("sample", token)
        frames, track, cur = self._cam_frames(token)
        radar = self._radar(sample, cur)
        last = self.gt.ego_steps(track[max(0, [t["token"] for t in track].index(cur["token"]) - 1)]["timestamp"],
                                 cur["timestamp"], track) or [(1 / 12, 0.0, 0.0)]
        gap = {key: ([tuple(float(x) for x in s) for s in self.gt.ego_steps(cur["timestamp"], self.gt.cam(sample[key])["timestamp"], track)]
                      if sample[key] else []) for key in ("prev", "next")}   # the ego steps from now to the neighbouring keyframes, from the poses
        item = {"token": token, "frames": frames, "radar": radar, "radar_poses": self._radar_poses(sample), "ida": self.ida,
                "gap_steps": gap, "ego": {"v": last[-1][1], "omega": last[-1][2]}, "timestamp": cur["timestamp"]}
        if self.radar_per_frame:                       # the same radar set at every frame's own camera time (frame 0 = the set above)
            item["radar_seq"] = [radar] + [self._radar(sample, self.nusc.get("sample_data", f["token"])) for f in frames[1:]]
        if self.with_gt:
            item["gt"] = self.ground_truth(token)
        return item


def stack_radar(rads):
    """the radar sets of the samples of a batch (dicts of (N,) tensors) as one dict, with the sample index b"""
    rad = {k: torch.cat([r[k] for r in rads]) for k in rads[0]}
    rad["b"] = torch.cat([torch.full((len(r["x"]),), b, dtype=torch.long) for b, r in enumerate(rads)])
    return rad


def collate(items):
    """Batch: images (B, F, 3, H, W) and per-frame rig tensors (B, F, ...); per frame the ego steps as tensors (B,) per
    step (the same number of steps for every sample of a frame index: frames with fewer steps - the scene start -
    are padded with zero steps); radar detections concatenated with a sample index b (radar_per_frame: also one such set per
    camera frame, "radar_seq"); GT kept as a list."""
    B, Fn = len(items), len(items[0]["frames"])
    out = {"img": torch.stack([torch.stack([f["img"] for f in it["frames"]]) for it in items]),
           "K": torch.stack([torch.stack([f["K"] for f in it["frames"]]) for it in items]),
           "T_cam_car": torch.stack([torch.stack([f["T_cam_car"] for f in it["frames"]]) for it in items]),
           "cam_vec": torch.stack([torch.stack([f["cam_vec"] for f in it["frames"]]) for it in items]),
           "radar_poses": torch.stack([it["radar_poses"] for it in items]),
           "ida": items[0]["ida"], "tokens": [it["token"] for it in items],
           "v": torch.tensor([it["ego"]["v"] for it in items]), "omega": torch.tensor([it["ego"]["omega"] for it in items])}
    steps = []
    for k in range(Fn):
        n = max(len(it["frames"][k]["steps"]) for it in items)
        per = []
        for j in range(n):
            col = [it["frames"][k]["steps"][j] if j < len(it["frames"][k]["steps"]) else (0.0, 0.0, 0.0) for it in items]
            per.append(tuple(torch.tensor([c[m] for c in col], dtype=torch.float32) for m in range(3)))
        steps.append(per)
    out["steps"] = steps
    out["steps_raw"] = [[f["steps"] for f in it["frames"]] for it in items]      # per sample, python floats
    out["gap_steps"] = [it["gap_steps"] for it in items]                         # per sample {"prev": steps, "next": steps}, python floats
    out["radar"] = stack_radar([it["radar"] for it in items])
    if "radar_seq" in items[0]:                                                  # radar_per_frame: one stacked set per camera frame, 0 = now
        out["radar_seq"] = [stack_radar([it["radar_seq"][k] for it in items]) for k in range(Fn)]
    if "gt" in items[0]:
        out["gt"] = [it["gt"] for it in items]
    return out
