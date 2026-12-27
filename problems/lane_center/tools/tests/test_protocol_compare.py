"""Test of this problem's part of the comparison under a published nuScenes protocol (`tools/protocol/compare.py`). The suite it calls has its own tests:
`python -m NuscenesCompare selftest` from the repository root (the change of frame, the cut at the patch, hand-counted cases through the protocol's
evaluator). CPU, seconds; no frame of nuScenes is scored.

  graphs   a delivered graph of this problem (pts with a third column, edges as an array) goes through the suite as it is handed over and scores 1.0
           against the same lane written as the protocol's ground truth holds it (with the protocol's evaluator; skipped where its clone is not there)
  splits   TEST is refused as a split; the closed list is exactly the rows of the VAL part's token file that are not VAL rows, shares no token with VAL or
           TRAIN, and the suite refuses a token of it before anything is read (the places it is given do not exist). As the tool closes the holdout
           (`holdout`, into a store made for the test) the list also holds every key frame of the TEST scenes, still shares no token with VAL or
           TRAIN, and a later use on that store refuses them with nothing given (the machine's own list, which holds them too, is out of the way);
           no sample token in the suite's README.md is one of them. Skipped where the token files are not on the machine

That this problem's lane frame is the suite's `ego:CAM_FRONT` is a rule in the suite's test (a point by `(xy - t) @ R[:2, :2]`, x right / y forward) and a
measurement on real frames: `compare ceiling`, our score ground truth on the protocol's (PLAN_nuscenes_protocol.md).

    python3 -m research py lane_center -m lane_center.tools.tests.test_protocol_compare      (not listed in problem.json: it is protected, the owner adds the line)"""
import argparse
import math
import os
import re
import tempfile
import types
from unittest import mock

import networkx as nx
import numpy as np
import NuscenesCompare
from NuscenesCompare import Benchmark, Closed

from lane_center.tools.protocol import compare as C
from lane_center.training import bflc_paths as BP

NOWHERE = dict(dataroot="/nowhere/nuscenes", store="/nowhere/store")


def taken():
    """-> what was checked, in words"""
    assert C.as_graph(dict(pts=[], edges=[])) == dict(lines=[], links=[]) and C.FRAME == "ego:CAM_FRONT"
    raw = dict(pts=[np.c_[np.zeros(5), np.arange(5.0), np.ones(5)], np.c_[np.zeros(3), 4.0 + np.arange(3.0), np.ones(3)]], edges=np.array([[0, 1]]))
    have = {what: ok for what, ok, _ in Benchmark(**NOWHERE).check()}
    if not have["protocol code"]:
        return "the protocol's code is not on this machine: a delivered graph was not scored"
    same = nx.DiGraph()                                                           # the lane as the protocol's ground truth holds it: seven points, the shared end once
    for k in range(7):
        same.add_node(k, pos=np.array([0.0, k], np.float32))
    same.add_edges_from((k, k + 1) for k in range(6))
    bench = Benchmark(stand_in=not have["rtree, utm"], **NOWHERE)
    res = bench.score_against({"frame": dict(scene="made up", graph=same)}, {"frame": C.as_graph(raw)}, "made up", "protocol", workers=1, say=lambda text: None)
    assert res["frames"] == 1 and res["numbers"]["GEO F1"] == 1.0 and res["numbers"]["TOPO F1"] == 1.0 and res["empty_graphs"] == 0, res["numbers"]
    calls = []                                                                    # what this problem hands to the suite: the lane frame, the frames in order
    fake = types.SimpleNamespace(score=lambda graphs, name, frame, **more: calls.append((graphs, name, frame, more)))
    C.score_set(fake, "net", {"t1": raw, "t2": raw, "t3": raw}, [("t2", 1), ("t1", 0)], argparse.Namespace(split="val", every=2, spacing=None, workers=3, out="o"), "note")
    graphs, name, frame, more = calls[0]
    assert (name, frame, more["tokens"], sorted(graphs)) == ("net_val_every2", "ego:CAM_FRONT", ["t2", "t1"], ["t1", "t2"]) and graphs["t1"]["links"] is raw["edges"], calls
    return f"a delivered graph scores 1.0 on itself (index {res['index']})"


def splits():
    """-> what was checked, in words"""
    try:
        C.frames("test")
    except SystemExit as e:
        assert "TEST" in str(e)
    else:
        raise AssertionError("the TEST split was not refused")
    if not os.path.isfile(os.path.join(BP.B123, "feats", C.SPLITS["val"][0])):
        return "the token files are not on this machine: the closed list was not checked"
    held, val, train = C.closed(), [t for t, _ in C.frames("val")], [t for t, _ in C.frames("train")]
    n = {k: len(v) for k, v in C._json(os.path.join(BP.ROOT, "data", "splits.json")).items() if isinstance(v, list)}
    assert len(held) == n["test"] > 0 and len(val) == n["val"] and len(train) == n["train"], (len(held), len(val), len(train), n)
    assert not set(held) & set(val) and not set(held) & set(train) and len(set(held)) == len(held)
    assert len(C.frames("val", 40)) == math.ceil(n["val"] / 40)
    bench = Benchmark(closed=held, **NOWHERE)
    for tokens in ([held[0]], [val[0], held[-1]]):
        try:
            bench.score({t: dict(lines=[]) for t in tokens}, "x", "protocol")
        except Closed:
            continue
        raise AssertionError("a token of the holdout was not refused")
    with tempfile.TemporaryDirectory() as tmp, mock.patch("NuscenesCompare.where.store", lambda: os.path.join(tmp, "the machine's own store")):
        try:                                                                      # as the tool closes it: the rows and the whole TEST scenes, kept in the store
            kept = C.holdout(store=tmp).closed
        except OSError:
            return f"the closed list is the {len(held)} rows of the holdout (nuScenes' tables are not on this machine: its scenes were not checked)"
        assert set(held) <= kept and not kept & set(val) and not kept & set(train), (len(kept), len(kept & set(val)), len(kept & set(train)))
        assert Benchmark(store=tmp, dataroot="/nowhere/nuscenes").closed == kept     # a later use on that store refuses them with nothing given
    with open(os.path.join(os.path.dirname(NuscenesCompare.__file__), "README.md"), encoding="utf-8") as f:
        named = set(re.findall(r"\b[0-9a-f]{32}\b", f.read()))
    assert named and not named & kept, named & kept
    return f"the closed list is the {len(held)} rows of the holdout and all {len(kept)} key frames of its scenes"


if __name__ == "__main__":
    print("test_protocol_compare ok;", taken() + ";", splits())
