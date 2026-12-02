"""The graph ground truth of a keyframe as the lane score reads it (the grey lines of the lane problem's pictures): one polyline per map lane or lane
connector (not joined as the pieces of the lane GT are), cut to the square |x|, |y| <= half around the ego (frame "lane": x right, y forward, rear axle at
the CAM_FRONT time), and the links the map has between them.

    from GtGenerator import score_graph
    gts = score_graph.graphs("~/data/nuscenes_full", tokens)     # [dict(tokens, kind, pts, start_open, end_open, edges)], in the order of `tokens`
    score_graph.signature()                                      # 10 hex: this code and the map-graph code, for a record that names its ground truth

It is the lane problem's `graph_gt_val.pkl` / `graph_gt_train.pkl` (first made by `make_graph_gt.py` of the tag v1), rebuilt from the map graph of the lane
GT (`lane_graph.build_map_graph`: the same 0.5 m discretisation and the same links). Nothing is stored and nothing is hashed into the lane GT's signature.

One graph: `tokens` (n) the map token of every piece and `kind` (n) "lane" / "connector"; `pts` (n) arrays (m, 2) float32 every 0.5 m in travel order;
`start_open` / `end_open` (n) the piece is cut there by the window; `edges` [(i, j)]: piece j continues piece i (both ends inside the window). A piece
needs MIN_POINTS points (2 m) inside; a map piece that leaves the window and comes back is several pieces, of which only those with their own end inside
carry a link.
"""
import hashlib
import json
import os

import numpy as np

from . import lane_graph as LG

HALF, MARGIN, MIN_POINTS, STEP = 50.0, 75.0, 4, 0.5
SOURCES = ("score_graph.py", "lane_graph.py")


def signature(half=HALF):
    """10 hex chars of the code that makes these graphs (SOURCES) and the window"""
    h = hashlib.sha1(repr(float(half)).encode())
    here = os.path.dirname(os.path.abspath(__file__))
    for name in SOURCES:
        with open(os.path.join(here, name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:10]


def map_index(mg, nmap=None):
    """what a keyframe needs of a map graph (`lane_graph.build_map_graph`): the polylines of the map pieces in map order, their bounding boxes, kind, links.
    With `nmap` (the NuScenesMap, or anything with `connectivity`) the links are the map's own `outgoing` lists in their order, which is the order of the
    edges of the old file; without it the map graph's (the same set, the order of its construction)"""
    tokens = list(mg["polys"])
    succ = mg["succ"] if nmap is None else {t: [v for v in nmap.connectivity.get(t, {}).get("outgoing", []) if v in mg["polys"]] for t in tokens}
    boxes = np.array([np.r_[mg["polys"][t].min(0), mg["polys"][t].max(0)] for t in tokens]).reshape(-1, 4)
    return dict(tokens=tokens, polys=mg["polys"], boxes=boxes, kind=mg["kind"], succ=succ)


def window_graph(index, T_e2g, half=HALF):
    """the graph of one keyframe: the map pieces of `index` (`map_index`) around the pose T_e2g (4 x 4, ego -> global), cut to |x|, |y| <= half"""
    t = np.asarray(T_e2g)[:2, 3]
    R = np.asarray(T_e2g)[:2, :2] @ np.array([[0.0, 1.0], [-1.0, 0.0]])
    b, margin = index["boxes"], half + (MARGIN - HALF)
    near = (b[:, 2] > t[0] - margin) & (b[:, 0] < t[0] + margin) & (b[:, 3] > t[1] - margin) & (b[:, 1] < t[1] + margin)
    out = dict(tokens=[], kind=[], pts=[], start_open=[], end_open=[], edges=[])
    first, last = {}, {}
    for k in np.flatnonzero(near):
        token = index["tokens"][k]
        p = (index["polys"][token] - t) @ R
        inside = np.flatnonzero((np.abs(p[:, 0]) <= half) & (np.abs(p[:, 1]) <= half))
        if not len(inside):
            continue
        for run in np.split(inside, np.flatnonzero(np.diff(inside) > 1) + 1):
            if len(run) < MIN_POINTS:
                continue
            n = len(out["pts"])
            out["tokens"].append(token)
            out["kind"].append(index["kind"][token])
            out["pts"].append(p[run[0]: run[-1] + 1].astype(np.float32))
            out["start_open"].append(bool(run[0] > 0))
            out["end_open"].append(bool(run[-1] < len(p) - 1))
            if not out["start_open"][n]:
                first[token] = n
            if not out["end_open"][n]:
                last[token] = n
    out["edges"] = [(i, first[s]) for token, i in last.items() for s in index["succ"][token] if s in first and first[s] != i]
    return out


def graphs(dataroot, tokens, version="v1.0-trainval", half=HALF, nusc=None):
    """the graphs of the keyframes `tokens` (sample tokens), in their order. `nusc`: an open devkit object (anything with `get`), otherwise the
    memory-light devkit of the sequences the tokens belong to (CAM_FRONT only)"""
    from nuscenes.map_expansion.map_api import NuScenesMap

    from .lane_gt import pose_matrix
    dataroot = os.path.expanduser(dataroot)
    tokens = list(tokens)
    if nusc is None:
        from .light_nusc import light_nuscenes
        root = os.path.join(dataroot, version)
        with open(os.path.join(root, "sample.json"), encoding="utf-8") as f:
            wanted = set(tokens)
            scene_of = {s["token"]: s["scene_token"] for s in json.load(f) if s["token"] in wanted}
        missing = [t for t in tokens if t not in scene_of]
        if missing:
            raise KeyError(f"{len(missing)} token(s) are no sample of {version} in {dataroot}, the first: {missing[0]}")
        with open(os.path.join(root, "scene.json"), encoding="utf-8") as f:
            need = set(scene_of.values())
            names = [s["name"] for s in json.load(f) if s["token"] in need]
        nusc = light_nuscenes(dataroot, version, names, radars=False)
    maps, out = {}, []
    for token in tokens:
        sample = nusc.get("sample", token)
        location = nusc.get("log", nusc.get("scene", sample["scene_token"])["log_token"])["location"]
        if location not in maps:
            nmap = NuScenesMap(dataroot=dataroot, map_name=location)
            maps[location] = map_index(LG.build_map_graph(nmap, step=STEP), nmap)
        record = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
        out.append(window_graph(maps[location], pose_matrix(nusc.get("ego_pose", record["ego_pose_token"])), half))
    return out
