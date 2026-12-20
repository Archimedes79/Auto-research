"""CGNet's centreline protocol on nuScenes, run from CGNet's own code (Han et al., "Continuity Preserving Online Centerline Graph Learning", ECCV 2024;
github.com/XiaoMi/CGNet, Apache-2.0). The suite reaches it through `Benchmark` (api.py); README.md has the setup and what a number says.

The code is a clone OUTSIDE this repository (`CGNET_KIT`, default ~/work/cgnet) at the commit `COMMIT`; none of it is copied here. Before anything of it runs,
the files this module executes are compared with `FILES` (sha256). What it hands out:

    evaluator()              their `GraphEvaluator` with the arguments their dataset class gives it (`EVAL_ARGS`)
    score(gt, pred)          one frame through it -> their ten numbers and `apls_error` (the error their code turns into APLS 0, or None)
    gt_builder(dataroot)     their `VectorizedLocalMap`, built as their dataset class builds it. Its two classes are compiled from their dataset file: the file
                             itself imports mmdetection3d and cannot be imported in this environment
    gt_graph(b, loc, T)      their ground-truth graph of one frame (networkx.DiGraph, `pos` in metres in their patch frame); None where the patch has no lane
    patch_pose(T)            the centre and the angle their patch is cut at, from the pose of the lidar at the LIDAR_TOP key frame (the ego pose of that
                             sample_data @ its calibrated sensor: `frames.poses`)

The protocol as the pinned code has it (read 2026-12-20):
  frame    the lidar frame of the key frame: x right, y forward. The patch is 30 m x 60 m (|x| <= 15, |y| <= 30; `point_cloud_range` of cgnet_ep110.py).
  truth    every `lane` and `lane_connector` of the map whose polygon meets the patch: its centreline every 0.5 m (`discretize_lanes`), cut at the patch.
           Consecutive points of a lane are linked; two lanes are joined only where they share a point exactly (`torch.unique`).
  score    per frame, then the mean over the frames without the frames where a number is undefined (`np.nanmean`). The nodes are keyed in whole decimetres
           (`int(x * 10)`, cut towards zero), every edge is filled to a spacing of 0.25 .. 0.5 m, and nodes are matched one to one within 0.5 m, nearest
           first: GEO precision / recall = matched / all nodes, so it also counts how densely a graph is written. TOPO: from every tenth matched pair the
           nodes within 8 m along the direction are matched the same way. JTOPO: the same from the matched pairs whose TRUE node has two links out. APLS:
           path lengths of the undirected graphs. SDA: nodes with two links in or out, matched within 1 m. `HEADLINE` are the five numbers the papers print.

Two imports of their files are not in the environment `gcar`: `rtree` (the spatial index of the matching) and `utm` (imported by their APLS file, never called
on this path). They are installed beside the clone (`CGNET_DEPS`, default ~/work/cgnet_deps: `pip install --target ~/work/cgnet_deps rtree utm`; put on the
module path last). With `stand_in=True` the kit matches without rtree: `rtree_stand_in.py` answers the same queries in the order of the node numbers, and
where utm is missing an empty module stands for it. The pairs found are the same; where one node is exactly as far from two others the order can differ from
rtree's, so numbers made this way are marked (`index()`, the file name) and are not the protocol's.

One call of their code needs their Python: for a ground truth of 2000 nodes or more their APLS file samples the nodes of a graph with `random.sample`, which
took a set up to Python 3.10 and refuses it since 3.11; their code would turn that error into APLS 0 for the frame. Their file gets the old behaviour
(`_Random38`: the set as a tuple first, as Python 3.8 did), so such a frame has the APLS their own environment computes. Their files stay unchanged."""
import ast
import collections.abc
import hashlib
import importlib
import math
import os
import random
import sys
import types
import warnings

import numpy as np

NAME = "cgnet"
TITLE = "CGNet (XiaoMi/CGNet): centreline graph, 30 m x 60 m, their evaluator and their ground truth"
COMMIT = "445038dd409b1ba06a4bba3afb6691ec04828881"
CLONE = "git clone https://github.com/XiaoMi/CGNet ~/work/cgnet && git -C ~/work/cgnet checkout " + COMMIT            # 19 MB; the owner's go-ahead first
PIP = "python -m pip install --target ~/work/cgnet_deps --no-deps rtree utm"                                           # 2 MB, beside the clone
EVAL_DIR = "projects/mmdet3d_plugin/datasets/topo_eval"
DATASET = "projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py"
FILES = {                                                                                                  # what runs, and where the constants below were read
    EVAL_DIR + "/apls.py": "78b83b0e3e432d867813b8ad25572c2a62ca6fb2d71892f3424d7f561cb2fc86",
    EVAL_DIR + "/apls_utils.py": "fe7b77616167677768edaddc19fcd26a5861df7ce262412a7718f477dbfe253a",
    EVAL_DIR + "/geotopo.py": "d86e8fca1a74518c0db0d408e1398b99836b205c2093558facea4965fb1527c0",
    EVAL_DIR + "/topo_evaluator.py": "3151c7e0d3abd5d111761d51e0b3adf403d7beddf8a9b5f9edb80460268db9ba",
    EVAL_DIR + "/topo_metrics.py": "6e24bc629062ca875550a4ea7d47474799fbbc1bbee44cbba4acf7691e9e73de",
    DATASET: "a6319dac24cb49f8d4b8b56d30b18162d44ad9d6219be65d8e370ce041a5f5f9",
    "projects/configs/cgnet/cgnet_ep110.py": "1538b497e78b76ee781fdd1ac8e46a3d09f96c61ec1fdfec5cfd7b066a83dd29",
    "tools/data_converter/nuscenes_converter.py": "60b63341dff94e0651467bebc86562ad65e635ceda786165faf70a04149f5159"}
EVAL_ARGS = dict(radius=5, interp_dist=2.5, prop_dist=80, gmode="direct")       # `_evaluate_single` of their dataset class; lengths in decimetres
PATCH = (60.0, 30.0)                                                            # (along the car, across): pc_range[4] - pc_range[1], pc_range[3] - pc_range[0]
BOX = (15.0, 30.0)                                                              # the same as half sizes (x, y) of their frame
GT_ARGS = dict(map_classes=["centerline"], fixed_ptsnum_per_line=20, padding_value=-10000, only_centerline=True, nums_control_pts=4)      # cgnet_ep110.py, data.val
NUMBERS = ("GEO F1", "TOPO F1", "JTOPO F1", "APLS", "SDA", "GEO Precision", "GEO Recall", "TOPO Precision", "TOPO Recall", "Graph IoU")
HEADLINE = NUMBERS[:5]
_PKG = "cgnet_topo_eval"
_STATE = {}


class KitMissing(Exception):
    """the clone is not on this machine, or the two packages its files import are not (and no stand-in was asked for)"""


def kit():
    return os.path.expanduser(os.environ.get("CGNET_KIT", "~/work/cgnet"))


def deps():
    return os.path.expanduser(os.environ.get("CGNET_DEPS", "~/work/cgnet_deps"))


def check():
    """the clone is there and the files that run are the pinned ones -> its folder; KitMissing when there is no clone, ValueError when a file differs"""
    if "root" not in _STATE:
        root = kit()
        if not os.path.isfile(os.path.join(root, DATASET)):
            raise KitMissing(f"no CGNet clone at {root} (another place: CGNET_KIT). It is fetched once, with the owner's go-ahead: {CLONE}")
        for rel, want in FILES.items():
            with open(os.path.join(root, rel), "rb") as f:
                have = hashlib.sha256(f.read()).hexdigest()
            if have != want:
                raise ValueError(f"{root}/{rel} is not the file of commit {COMMIT[:12]} (sha256 {have[:12]}, pinned {want[:12]})")
        _STATE["root"] = root
    return _STATE["root"]


def _module(name):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def installed():
    """are the two packages their files import (rtree, utm) on this machine, in the environment or beside the clone (`deps()`)? Asked once a process, before
    a stand-in can take their names"""
    if "installed" not in _STATE:
        if os.path.isdir(deps()) and deps() not in sys.path:  # path work: the two packages their files import lie beside the foreign clone, not in this environment
            sys.path.append(deps())  # path work: the same; put last, so nothing of this environment is shadowed
        _STATE["installed"] = _module("rtree") is not None and _module("utm") is not None
    return _STATE["installed"]


def _devkit():
    try:
        from importlib.metadata import version
        return version("nuscenes-devkit")
    except Exception:                                                            # noqa: BLE001  (not installed under that name: the version is unknown)
        return "?"


def environment():
    """the versions of the packages their code runs on here (theirs: Python 3.8, networkx 2.2, numpy 1.23.4, scipy 1.8.0, Shapely 1.8.1, Rtree 1.0.1,
    devkit 1.1.9), and what was done for the difference"""
    import networkx
    import scipy
    import shapely
    return dict(python=sys.version.split()[0], numpy=np.__version__, networkx=networkx.__version__, scipy=scipy.__version__, shapely=shapely.__version__,
                devkit=_devkit(), compat="random.sample of a set as in Python 3.8, for their APLS file")


def truth_key():
    """what the ground truth of a key frame depends on besides the map: the commit, the patch, the builder's arguments, and the two packages that read and
    cut the lanes. A record of the store made under another key is built again"""
    import shapely
    text = repr((COMMIT, PATCH, sorted(GT_ARGS.items()), shapely.__version__, _devkit()))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


class _Random38:
    """the module `random` as their Python 3.8 has it, for their APLS file (module docstring): `sample` takes a set by making it a tuple first"""

    def __getattr__(self, name):
        return getattr(random, name)

    @staticmethod
    def sample(population, k, **kw):
        if isinstance(population, collections.abc.Set):
            population = tuple(population)
        return random.sample(population, k, **kw)


def _load(stand_in):
    """their evaluator package under the name `cgnet_topo_eval` (their folder has no __init__.py; their APLS file puts the folder on the module path itself, which
    is what makes `from geotopo import ...` of their metrics file work) -> the module topo_evaluator"""
    if "eval" in _STATE:
        if _STATE["stand_in"] and not stand_in:
            raise KitMissing("this process loaded the kit with the stand-in index: the protocol's numbers need a process of their own")
        return _STATE["eval"]
    root = os.path.join(check(), EVAL_DIR)
    if not installed() and not stand_in:
        raise KitMissing(f"the packages rtree and utm are not both installed (their files import them): `{PIP}`, or the stand-in index for numbers that "
                         "are marked as not the protocol's")
    if stand_in:
        from NuscenesCompare import rtree_stand_in
        sys.modules["rtree"] = rtree_stand_in                                    # also where rtree is installed: the stand-in can be held against it
        if _module("utm") is None:
            sys.modules["utm"] = types.ModuleType("utm")                         # imported by their APLS file, no function of it is called on this path
    used = bool(stand_in)
    pkg = types.ModuleType(_PKG)
    pkg.__path__ = [root]  # path work: their evaluator is a folder of a foreign clone with no install and no __init__.py
    sys.modules[_PKG] = pkg
    _STATE["eval"], _STATE["stand_in"] = importlib.import_module(_PKG + ".topo_evaluator"), used
    sys.modules[_PKG + ".apls"].random = _Random38()                             # their APLS file's name `random`; the generator behind it is the same
    return _STATE["eval"]


def index():
    """which spatial index the loaded kit matches with: "rtree <version>" or "stand-in" (then the numbers are not the protocol's)"""
    if _STATE.get("stand_in"):
        return "stand-in"
    return "rtree " + str(getattr(sys.modules["rtree"], "__version__", "?"))


def evaluator(stand_in=False):
    return _load(stand_in).GraphEvaluator(**EVAL_ARGS)


def score(gt, pred, ev=None, stand_in=False):
    """one frame through their evaluator -> their dict of ten numbers (a number is nan where their code leaves it undefined) and `apls_error`: their code turns
    any error of the APLS step into APLS 0 with a warning; that 0 stays the frame's number, as it is in theirs, and the warning's text is kept so that
    such frames are counted and named beside the mean (`apls_errors`).
    Their modules seed `random` and numpy at import; the same seeds are set before every frame so that a frame's numbers do not depend on the frames before it,
    and the caller's generators are put back as they were. Both graphs get the edge attribute `length` (their code writes it)."""
    ev = ev or evaluator(stand_in)
    state, np_state = random.getstate(), np.random.get_state()
    random.seed(0)
    np.random.seed(0)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with np.errstate(all="ignore"):
                out = ev.evaluate_graph(gt, pred)
    finally:
        random.setstate(state)
        np.random.set_state(np_state)
    out = {k: float(v) for k, v in out.items()}
    errors = [str(w.message) for w in caught if "Error calculating APLS" in str(w.message)]
    out["apls_error"] = errors[0] if errors else None
    return out


# ------------------------------------------------------------------------------------------------------------------------- their ground truth
def _to_tensor(data):
    """what mmdet's `to_tensor` does with the two kinds of input their builder gives it"""
    import torch
    return torch.from_numpy(data) if isinstance(data, np.ndarray) else torch.tensor(data)


def _gt_classes():
    """`LiDARInstanceLines` and `VectorizedLocalMap` compiled from their dataset file, with the names the two classes use"""
    if "gt" not in _STATE:
        import cv2
        import networkx as nx
        import torch
        from nuscenes.eval.common.utils import Quaternion, quaternion_yaw
        from nuscenes.map_expansion.map_api import NuScenesMap, NuScenesMapExplorer
        from shapely import affinity, ops
        from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, box
        path = os.path.join(check(), DATASET)
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        wanted = ("LiDARInstanceLines", "VectorizedLocalMap")
        body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in wanted]
        assert [n.name for n in body] == list(wanted), [n.name for n in body]
        ns = dict(np=np, torch=torch, nx=nx, cv2=cv2, affinity=affinity, ops=ops, LineString=LineString, MultiLineString=MultiLineString, MultiPolygon=MultiPolygon,
                  Polygon=Polygon, box=box, Quaternion=Quaternion, quaternion_yaw=quaternion_yaw, NuScenesMap=NuScenesMap, NuScenesMapExplorer=NuScenesMapExplorer,
                  to_tensor=_to_tensor, factorial=math.factorial)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)                       # `is` with a literal in methods of theirs that are not called here
            exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
        _STATE["gt"] = ns
    return _STATE["gt"]


def gt_builder(dataroot):
    """their `VectorizedLocalMap` for the patch of the protocol (it loads the four maps: a minute and about 2 GB). The polygon of a map record is kept after its
    first use: their builder asks for every polygon of the map on every frame, and the polygon does not change"""
    b = _gt_classes()["VectorizedLocalMap"](os.path.expanduser(dataroot), patch_size=PATCH, **GT_ARGS)
    for ex in b.map_explorer.values():
        api, held = ex.map_api, {}
        raw = api.extract_polygon

        def extract(token, raw=raw, held=held):
            if token not in held:
                held[token] = raw(token)
            return held[token]
        api.extract_polygon = extract
    return b


def patch_pose(T_lidar):
    """-> (x, y, angle in degrees, translation, rotation): the centre and the angle of their patch, and the two lists their builder is called with"""
    from nuscenes.eval.common.utils import Quaternion, quaternion_yaw
    translation = list(T_lidar[:3, 3])
    rotation = list(Quaternion(matrix=T_lidar).q)
    return translation[0], translation[1], quaternion_yaw(Quaternion(rotation)) / np.pi * 180, translation, rotation


def gt_graph(builder, location, T_lidar):
    """their ground-truth graph of the frame; None where no lane meets the patch (their graph builder asserts that there is one). The positions are handed
    on as arrays of their own: their builder leaves torch tensors, at times views of one tensor of all points, which a pickle writes whole for every node"""
    _, _, _, translation, rotation = patch_pose(T_lidar)
    lines = builder.gen_vectorized_samples(location, translation, rotation)["gt_vecs_pts_loc"]
    if not len(lines.instance_list):
        return None
    graph = lines.get_graph_gt
    for _, data in graph.nodes(data=True):
        data["pos"] = np.array(data["pos"])                                      # the same numbers, the same dtype
    return graph
