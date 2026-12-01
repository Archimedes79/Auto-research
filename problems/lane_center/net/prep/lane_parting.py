"""D188: a split or a merge of the lane GT lies where two of its branches are first 0.5 m apart, not at the joint of the map's lane and its connectors. The
moving itself is the GT tool's (D195: `GtGenerator.part_lane` / `part_score_graph`, stored lane graphs `GtGenerator.load_parted_lane`); here are the problem's
names of the two ground truths and the parted copy of the score GT.

    g2, stats = parted(g)                              # a lane GT graph of `GtGenerator.load_lane` -> the same graph with the split / merge points moved
    python -P -m lane_center.net.prep.lane_parting store [--workers N]   # the parted lane graphs of the TRAIN and VAL keyframes (never a TEST keyframe)
    python -P -m lane_center.net.prep.lane_parting val   # the parted copy of the score GT, `graph_gt_val_parting.pkl` beside the stored one

The score GT's copy holds the name `adapter.GT_FILES` reads. It is evaluation data: a copy of another version replaces it only on the owner's word (D195),
other versions are kept beside it by hand (`..._p2.pkl`, ...).
Test: net/tests/test_lane_parting.py
"""
import argparse
import json
import os
import pickle

import GtGenerator  # the ground truth: its public interface only
from lane_center.net.prep.errors import LaneError

VERSION = "p" + GtGenerator.parted_lane_signature().rsplit("-p", 1)[1]   # of the moved GT: in the table cache's folder
parted = GtGenerator.part_lane
parted_polylines = GtGenerator.part_score_graph

SPLITS = ("joint", "parting")                              # where a split / merge of the GT lies: the map's joint (as stored) or the parting point
D, HORIZON = 0.5, 30.0                                     # m: the GT tool's parting distance and search length (D188), as `evaluation/split_eval.py` measures delivered splits


def score_gt_path(folder, part, splits="joint"):
    """the file of the score GT of a part ("train" | "val"): `graph_gt_<part>.pkl` of the feature set, or its parted copy"""
    if splits not in SPLITS:
        raise LaneError(f"gt splits {splits!r}: one of {SPLITS}")
    return os.path.join(folder, f"graph_gt_{part}.pkl" if splits == "joint" else f"graph_gt_{part}_parting.pkl")


def write_score_gt(folder, part, rows=None):
    """the parted copy of the score GT of a part beside it (atomically) -> the counts, summed over the frames; the original is only read. rows: the rows to
    move, every other row of the copy is None (the part "val" holds the TEST rows too: it is refused without the rows of VAL, and no TEST row is touched);
    None: every row (TRAIN)"""
    if part != "train" and rows is None:
        raise LaneError(f"the part {part} holds holdout rows: name the rows to move")
    with open(score_gt_path(folder, part), "rb") as fh:
        gts = pickle.load(fh)
    want = range(len(gts)) if rows is None else sorted(int(r) for r in rows)
    out, total = [None] * len(gts), {}
    for r in want:
        out[r], st = parted_polylines(gts[r])
        for k, v in st.items():
            total[k] = total.get(k, 0) + v
    path = score_gt_path(folder, part, "parting")
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    os.replace(path + ".tmp", path)
    return dict(total, frames=len(want), version=VERSION, file=path)


def make_store(workers=1):
    """the GT tool's parted lane graphs of every keyframe this problem trains or scores on: TRAIN and VAL, never TEST -> the tool's answer"""
    from lane_center.net.prep import lane_tok_data as TD
    tokens = [t for split in ("train", "val") for t in TD.TokData(split, res=2.0, feats=False, tables=False).tokens]
    return GtGenerator.generate_parted_lane(rig="lane_center", tokens=tokens, workers=workers)


def main(argv=None):
    from lane_center.training import bflc_paths as BP
    ap = argparse.ArgumentParser(description="the parted GT (D188): the store of the parted lane graphs of TRAIN and VAL, or the parted copy of the score GT beside the stored one (every TRAIN row, or the VAL rows of data/splits.json)")
    ap.add_argument("part", choices=("store", "train", "val"))
    ap.add_argument("--workers", type=int, default=1, help="of `store`")
    a = ap.parse_args(argv)
    part = a.part
    if part == "store":
        print(make_store(a.workers)["text"])
        return
    rows = None
    if part == "val":
        with open(os.path.join(BP.ROOT, "data", "splits.json"), encoding="utf-8") as fh:
            rows = json.load(fh)["val"]
    print(json.dumps(write_score_gt(BP.B123, part, rows)))


if __name__ == "__main__":
    main()
