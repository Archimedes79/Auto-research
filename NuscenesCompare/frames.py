"""The key frames of nuScenes as the suite needs them (where the car and the lidar were, in which map, in which scene) and the change of frame of a graph's
points. Read from the nuScenes tables alone: no sensor file, no devkit object, nothing of a frame that was not asked for.

    poses(tokens, dataroot, version)             {sample token: dict(scene, location, ego={channel: 4 x 4 vehicle -> map}, lidar=4 x 4 lidar -> map)}
    samples_of(scenes, dataroot, version)        the sample tokens of scenes given by name (for the closed list)
    parse(frame)                                 "protocol" | "global" | "ego:<CHANNEL>" -> (kind, channel)
    to_protocol(xy, kind, axes, T_ego, patch)    points (n, 2) of such a frame -> the protocol's frame

The frames a graph can be given in:
  protocol       the protocol's own: the lidar at the LIDAR_TOP key frame, x to the right, y ahead, the origin at the centre of the patch
  ego:<CHANNEL>  the vehicle (the middle of the rear axle) at the key frame of that sensor: ego:CAM_FRONT for a network that is timed by the front camera.
                 The two are not one place: the lidar sits 0.94 m ahead of the rear axle, and the sensors of a sample fire some tens of milliseconds apart,
                 in which the car moves on. Read without the change of frame a graph lies a metre or more off along the car: the lane ahead still
                 matches at a tolerance of 0.5 m, a crossing lane, a fork or a lane's end does not
  global         the map
`axes` says how the two numbers of a point are read in the first two: "right-forward" (x to the right, y ahead: the protocol's, and a bird's-eye view's) or
"forward-left" (x ahead, y to the left: nuScenes' vehicle frame). A point of the vehicle frame is placed in the map by the rule the lane ground truth of this
repository is made with, read backwards: a map point p is at (p - t) @ R[:2, :2] in the vehicle frame, with t and R of the ego pose (the road is taken as
flat; with a tilted car this differs from the full rotation by centimetres at 30 m)."""
import json
import os
import re

import numpy as np

TABLES = ("sample", "scene", "log", "calibrated_sensor", "sample_data", "ego_pose")
MAPS = ("boston-seaport", "singapore-hollandvillage", "singapore-onenorth", "singapore-queenstown")
AXES = ("right-forward", "forward-left")
CHANNELS = ("CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "LIDAR_TOP", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT",
            "RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT")                                      # the twelve sensors of nuScenes' car
_RECORD = re.compile(r"\{[^{}]*\}")                      # a record of the two big tables is a flat dict: no braces inside


def _records(path, block=1 << 26):
    """the records of a nuScenes table, one at a time as text, read in blocks of 64 MB (sample_data and ego_pose are too big to load whole)"""
    rest = ""
    with open(path, encoding="utf-8") as f:
        for chunk in iter(lambda: f.read(block), ""):
            text, end = rest + chunk, 0
            for m in _RECORD.finditer(text):
                yield m.group()
                end = m.end()
            rest = text[end:]                            # the start of a record that goes on in the next block


def _value(text, key):
    """the string value of `"key": "..."` in a record, or None ("token" does not match inside "sample_token")"""
    start = f'"{key}": "'
    i = text.find(start)
    return None if i < 0 else text[i + len(start):text.index('"', i + len(start))]


def matrix(record):
    """a table record with `translation` and `rotation` (w, x, y, z) -> 4 x 4"""
    from pyquaternion import Quaternion
    T = np.eye(4)
    T[:3, :3] = Quaternion(record["rotation"]).rotation_matrix
    T[:3, 3] = record["translation"]
    return T


def lacking(dataroot, version="v1.0-trainval"):
    """the files of nuScenes the suite reads that are not there: the six tables and the four maps ([] = all there)"""
    root = os.path.expanduser(dataroot)
    need = [os.path.join(version, name + ".json") for name in TABLES] + [os.path.join("maps", "expansion", name + ".json") for name in MAPS]
    return [rel for rel in need if not os.path.isfile(os.path.join(root, rel))]


def samples_of(scenes, dataroot, version="v1.0-trainval"):
    """every key frame (sample token) of scenes given by name ("scene-0103"), from the two small tables alone: which sample is of which scene"""
    root = os.path.join(os.path.expanduser(dataroot), version)
    names = set(scenes)
    with open(os.path.join(root, "scene.json"), encoding="utf-8") as f:
        of = {s["token"]: s["name"] for s in json.load(f) if s["name"] in names}
    lack = sorted(names - set(of.values()))
    if lack:
        raise ValueError(f"{len(lack)} of {len(names)} scenes are not in {root}/scene.json; the first: {lack[0]}")
    with open(os.path.join(root, "sample.json"), encoding="utf-8") as f:
        return [s["token"] for s in json.load(f) if s["scene_token"] in of]


def poses(tokens, dataroot, version="v1.0-trainval"):
    """the poses of key frames (the two big tables are scanned once: half a minute, whatever the number of frames) -> {sample token: dict(scene: its name,
    location: its map, ego: {channel: vehicle -> map at the key frame of that sensor}, lidar: lidar -> map at the LIDAR_TOP key frame)}"""
    root = os.path.join(os.path.expanduser(dataroot), version)

    def table(name):
        with open(os.path.join(root, name + ".json"), encoding="utf-8") as f:
            return json.load(f)
    tokens = list(tokens)
    want = set(tokens)
    scene_of = {s["token"]: s["scene_token"] for s in table("sample") if s["token"] in want}
    if len(scene_of) != len(want):
        raise ValueError(f"{len(want) - len(scene_of)} of {len(want)} sample tokens are not in {root}/sample.json")
    scenes = {s["token"]: s for s in table("scene")}
    place = {g["token"]: g["location"] for g in table("log")}
    calib = {c["token"]: c for c in table("calibrated_sensor")}
    data = {t: {} for t in want}                         # sample -> channel -> (ego pose token, calibrated sensor token) of the key frame's record
    for text in _records(os.path.join(root, "sample_data.json")):
        if '"is_key_frame": true' not in text:
            continue
        sample = _value(text, "sample_token")
        if sample in want:
            channel = (_value(text, "filename") or "").split("/")[1:2]          # samples/<CHANNEL>/<file>
            if channel:
                data[sample][channel[0]] = (_value(text, "ego_pose_token"), _value(text, "calibrated_sensor_token"))
    lack = [t for t in tokens if "LIDAR_TOP" not in data[t]]
    if lack:
        raise ValueError(f"{len(lack)} of {len(tokens)} samples have no LIDAR_TOP key-frame record in sample_data.json (the protocol's patch is cut there)")
    need = {e for of in data.values() for e, _ in of.values()}
    ego = {}
    for text in _records(os.path.join(root, "ego_pose.json")):
        t = _value(text, "token")
        if t in need:
            ego[t] = matrix(json.loads(text))
    out = {}
    for t in tokens:
        scene = scenes[scene_of[t]]
        e, c = data[t]["LIDAR_TOP"]
        out[t] = dict(scene=scene["name"], location=place[scene["log_token"]], ego={ch: ego[e2] for ch, (e2, _) in sorted(data[t].items())},
                      lidar=ego[e] @ matrix(calib[c]))
    return out


def parse(frame):
    """"protocol" | "global" | "ego:<CHANNEL>" -> (kind, channel or None)"""
    if frame in ("protocol", "global"):
        return frame, None
    kind, _, channel = str(frame).partition(":")
    if kind != "ego" or channel not in CHANNELS:
        raise ValueError(f"frame {frame!r}: protocol, global or ego:<CHANNEL> with one of nuScenes' sensors ({', '.join(CHANNELS)})")
    return kind, channel


def to_protocol(xy, kind, axes="right-forward", T_ego=None, patch=None):
    """points (n, 2) -> the protocol's frame. `T_ego`: vehicle -> map (kind "ego"); `patch`: (x, y, angle in degrees) of the protocol's patch in the map,
    which is where its lidar is and how it is turned (kinds "ego" and "global")"""
    if axes not in AXES:
        raise ValueError(f"axes {axes!r}: one of {', '.join(AXES)}")
    xy = np.asarray(xy, float).reshape(-1, 2)
    if kind != "global" and axes == "forward-left":
        xy = np.c_[-xy[:, 1], xy[:, 0]]                                          # -> x right, y forward
    if kind == "protocol":
        return xy
    if kind == "global":
        world = xy
    else:
        ego = np.c_[xy[:, 1], -xy[:, 0]]                                         # x right, y forward -> the vehicle's x forward, y left
        world = ego @ np.linalg.inv(T_ego[:2, :2]) + T_ego[:2, 3]
    x, y, deg = patch
    a = np.deg2rad(deg)
    d = world - (x, y)
    return np.c_[np.cos(a) * d[:, 0] + np.sin(a) * d[:, 1], -np.sin(a) * d[:, 0] + np.cos(a) * d[:, 1]]
