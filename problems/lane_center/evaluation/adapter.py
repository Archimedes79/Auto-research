"""The adapter of the lane problem for autoresearch/Evaluation (the evaluation step of a run, the anchor test, the pictures of a report).

The network itself ran in the step `predict` (evaluation/lane_predict.py: the live dump of the lane network, at the batch sizes of its GPU
parity, and the measurement of its compute time and memory). The Subject here only reads that dump (lane_dump.read_dump) and decodes it at the
run's decode (config "decode": the link thresholds, the keep threshold, the none gate; net/model/lane_readout.py `graph`): what the system
delivers. Two metrics: `graph` = the quality of the delivered graph by the project's scorer (qgraph_eval.score_frames, lean, inside the 2 m
lattice): its record of a frame is kept whole as the frame's counts, and the numbers of any set of frames are qgraph_eval.graph_numbers of
their records (the numbers reported: REPORTED); `cost` = ms per frame, peak GPU memory and parameters of the network as the predict step
measured them (lane_cost.py). A scene is the scene number of poses_val.npz; VAL = 873 frames in 22 scenes.
The score GT is `graph_gt_val.pkl`; a run whose config holds `score_gt: parting`, or no `score_gt` and `gt_splits: parting`, is scored against its copy
with the splits and merges at the point where two branches are 0.5 m apart (`graph_gt_val_parting.pkl`, written by `net/prep/lane_parting.py`; D188). The
result records which (gt_version, gt_signature).
Nothing of training/ and no network is imported here: only the dump's reader, the read-out and the scorer, and every one of those files is in
the evaluator hash (EVALUATOR_FILES below)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle

import numpy as np

from lane_center.training import bflc_paths as BP
from Evaluation import FrameRef, Metric, Page, Panel, Prediction, Sample, Shape, Source, Subject, Task, View
from Evaluation.defaults import file_hash
from lane_center.evaluation.lane_cost import LaneCost

ROOT = BP.ROOT

METRICS = ("graph", "cost")
# the quality numbers: connectivity (topo F1, the score) and junctions, position (F1 at 0.5 / 1 m, lanes found, length off every lane), shape (heading error:
# zig-zag), economy (parallel duplicates, vertices per 100 m); the older composite and section numbers of the scorer (Q, S, J, split / merge, ...) are not reported
HEADLINE = ("topo_F1", "junction_F1", "F1@0.5", "F1@1.0", "lanes_found", "heading_err_deg", "dup_frac", "vert100_dp")
REPORTED = HEADLINE + ("topo_P", "topo_R", "junction_P", "junction_R", "P@0.5", "R@0.5", "P@1.0", "R@1.0", "false_len_frac", "R@1_far")
LOWER = ("heading_err_deg", "dup_frac", "vert100_dp", "false_len_frac")
LATTICE = 2.0
_FRAMES = {}


def _qe():
    from lane_center.evaluation import qgraph_eval as QE
    return QE


# the score GT of a run by where its splits and merges lie (D188)
GT_FILES = {"joint": "graph_gt_val.pkl", "parting": "graph_gt_val_parting.pkl"}


def gt_splits(net):
    """the score GT a run's config asks for: its `score_gt`, else its `gt_splits` (the GT it learned), default joint (the stored score GT)"""
    cfg = json.load(open(os.path.join(net, "config.json"), encoding="utf-8"))
    s = cfg.get("score_gt") or cfg.get("gt_splits") or "joint"
    if s not in GT_FILES:
        raise ValueError(f"{net}: score_gt / gt_splits {s!r}, one of {list(GT_FILES)}")
    return s


def frames_of(split, splits="joint"):
    """the scorer's frames of a split (qgraph_eval.Frame: k, row, token, scene, gt) in the order of data/splits.json, with the score GT `splits`"""
    if (split, splits) not in _FRAMES:
        QE = _qe()
        rows = np.asarray(json.load(open(os.path.join(ROOT, "data", "splits.json")))[split], int)
        tokens = json.load(open(os.path.join(BP.B123, "feats", "val_tokens.json")))
        scene = np.load(os.path.join(BP.B123, "poses_val.npz"))["scene"]
        gt = pickle.load(open(os.path.join(BP.B123, GT_FILES[splits]), "rb"))
        if any(gt[r] is None for r in rows):
            raise ValueError(f"{GT_FILES[splits]} holds no frame of the split {split}: the parted score GT is written for VAL only (D188)")
        _FRAMES[(split, splits)] = [QE.Frame(k, int(r), tokens[r], int(scene[r]), gt[r]) for k, r in enumerate(rows)]
    return _FRAMES[(split, splits)]


def sets():
    return {s: len({f.scene for f in frames_of(s)}) for s in ("val", "test")}


def checkpoint(net):
    path = os.path.join(net, "model.pt")
    if not os.path.isfile(path):
        raise OSError(f"{net}: no model.pt")
    return path


# ------------------------------------------------------------------------------------------------ the three boxes
class LaneSource(Source):
    def __init__(self, split, splits="joint"):
        self.split, self.splits = split, splits
        self.fr = frames_of(split, splits)
        self.by_scene = {}
        for f in self.fr:
            self.by_scene.setdefault(str(f.scene), []).append(f)
        self.refs = {}

    def scenes(self):
        return sorted(self.by_scene, key=int)

    def frames(self, scene):
        out = []
        for i, f in enumerate(self.by_scene[scene]):
            ref = FrameRef(scene, i, key=f.token)
            self.refs[(scene, i)] = f
            out.append(ref)
        return out

    def load(self, ref):
        if (ref.scene, ref.index) not in self.refs:
            self.frames(ref.scene)
        f = self.refs[(ref.scene, ref.index)]
        return Sample(ref, inputs=f.token, reference=f)

    def describe(self):
        gt = os.path.join(BP.B123, GT_FILES[self.splits])
        return {"class": "LaneSource", "split": self.split, "frames": len(self.fr), "scenes": len(self.by_scene), "gt_signature": file_hash(gt)[:12],
                "gt_version": GT_FILES[self.splits], "data_hash": file_hash(os.path.join(ROOT, "data", "splits.json"))[:12], "evaluator_hash": evaluator_now()}


class LaneSubject(Subject):
    """the delivered graph of every frame, from the run's dump at the run's decode"""

    def __init__(self, net, split):
        from lane_center.evaluation import lane_dump as DU
        from lane_center.net.model import lane_readout as RO
        cfg = json.load(open(os.path.join(net, "config.json"), encoding="utf-8"))
        a = argparse.Namespace(run=os.path.basename(os.path.normpath(net)), seed=cfg["seed"], split=split, live=True, every=1)
        r = DU.read_dump(a, os.path.dirname(os.path.normpath(net)), 0)
        RO.check_record(r["fr"], r["valid"])
        d = cfg["decode"]
        self.decode, self.preds, self.cost = d, {}, {}
        run = {k: v for k, v in (r["meta"].get("cost") or {}).items() if k != "host"}          # the run's memory, parameters and quiet flag
        for t, f, v in zip(r["toks"], r["fr"], r["valid"]):
            self.preds[f["token"]] = RO.graph(t, f, v, RO.Decode(**d))
            self.cost[f["token"]] = dict(run, ms=f.get("ms"))
        self.meta = {k: r["meta"].get(k) for k in ("bs_b", "bs_head", "device", "env", "tokens_exact", "cost")}

    def predict(self, sample, taps=()):
        return Prediction(outputs=self.preds[sample.inputs], info={"device": "dump", "cost": self.cost[sample.inputs]})

    def taps(self):
        return []

    def describe(self):
        return {"class": "LaneSubject", "decode": self.decode, "dump": self.meta}


class LaneGraph(Metric):
    name, headline = "graph", HEADLINE
    better = {k: ("low" if k in LOWER else "high") for k in HEADLINE}

    def frame(self, sample, pred):
        from lane_center.net.prep import qtargets as QT
        QE = _qe()
        with QT.lattice(LATTICE):
            _, r = QE.score_frames([pred.outputs], [sample.reference], records=True, lean=True)
        return {"rec": np.frombuffer(pickle.dumps(r["graph"][0], protocol=4), np.uint8)}

    def reduce(self, counts, keys=None):
        QE = _qe()
        recs = [pickle.loads(np.asarray(c["rec"], np.uint8).tobytes()) for c in counts]
        if not recs:
            return {k: float("nan") for k in REPORTED}
        out = {k: float(v) for k, v in QE.graph_numbers(recs).items() if k in REPORTED}
        return {k: out[k] for k in (keys or out) if k in out}

    def support(self, counts):
        return {"topo_F1": 1.0}


class Overview(View):
    """the delivered graph (red) over the ground truth graph (green), lane frame (x right, y forward), the 100 m square"""

    def render(self, sample, pred, ctx):
        QE = _qe()
        graph, _ = QE.readout(pred.outputs, 0.5, 0.5)
        raw, gt = QE.to_raw(graph), sample.reference.gt
        shapes = [Shape("line", np.asarray(p, float)[:, :2], color="tab:green", lw=2.0) for p in gt["pts"] if len(p) > 1]
        shapes += [Shape("line", np.asarray(p, float)[:, :2], color="tab:red", lw=1.2) for p in raw["pts"] if len(p) > 1]
        blank = np.ones((2, 2, 3))
        title = " ".join(f"{k} {v:.3f}" for k, v in ctx.scores.items() if k.split(".")[-1] in ("topo_F1", "F1@1.0"))
        return Page(f"lane {sample.ref.label}  {title}", [Panel("rgb", "ground truth (green), delivered graph (red)", blank, extent=(-50, 50, -50, 50),
                                                                shapes=shapes)], ncols=1, panel_size=(6.0, 6.0))


class LaneTask(Task):
    name = "lane_center"

    def metrics(self):
        return [LaneGraph(), LaneCost()]

    def views(self):
        return {"overview": Overview()}

    def guide(self):
        return "the delivered lane-centre graph (red) over the ground-truth graph (green), 100 m around the car"


def source(net, of, workers=0, control=""):
    if control:
        raise ValueError("the lane problem has no control inputs")
    return LaneSource(of.split(".")[-1], gt_splits(net))


def subject(net, src, device="cpu"):
    return LaneSubject(net, src.split)


def task(net, metrics=METRICS):
    unknown = set(metrics) - set(METRICS)
    if unknown:
        raise ValueError(f"unknown metrics {sorted(unknown)}: the lane problem has {list(METRICS)}")
    return LaneTask()


# The scored path, stored dump -> prediction -> numbers: every module of this problem that this file imports, directly or through another one
# (evaluation/tests/test_evaluator_hash.py walks the imports and names the few modules where no scored number passes: its NOT_SCORED), and the
# __init__.py of every package those imports run (empty today: a line added to one changes the hash). The last entry is the GT tool's file that makes the node and link
# table the scorer builds (`qtargets.node_table` calls `GtGenerator.sparse_map`: D206); the test names the tool files a scored-path module uses.
EVALUATOR_FILES = [os.path.join(ROOT, *f.split("/")) for f in (
    "__init__.py", "evaluation/__init__.py", "evaluation/lane_task/__init__.py", "evaluation/sparse_lanes/__init__.py", "net/__init__.py", "net/model/__init__.py",
    "net/prep/__init__.py",
    "evaluation/adapter.py", "evaluation/lane_cost.py", "evaluation/lane_dump.py", "evaluation/qgraph_eval.py", "evaluation/lane_suite.py",
    "evaluation/sparse_lanes/bootstrap.py", "evaluation/sparse_lanes/graph_eval.py", "evaluation/sparse_lanes/sparse_metrics.py", "evaluation/sparse_lanes/topo_metrics.py",
    "evaluation/lane_task/geometry.py", "evaluation/lane_task/raster.py", "evaluation/lane_task/measures.py",
    "net/model/lane_readout.py", "net/model/qformat.py", "net/prep/errors.py", "net/prep/lane_ptok_data.py", "net/prep/lane_tokcache.py", "net/prep/polylines.py",
    "net/prep/qtargets.py", "../../GtGenerator/sparse_gt.py")]


def evaluator_now():
    return hashlib.sha256(b"".join(open(p, "rb").read() for p in EVALUATOR_FILES)).hexdigest()[:12]
