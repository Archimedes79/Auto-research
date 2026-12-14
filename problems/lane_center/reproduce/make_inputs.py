"""The small inputs of the lane champion that no other step writes, made from nuScenes, the features and the repository.

    python3 -m research py lane_center -m lane_center.reproduce.make_inputs [--check]

    <data>/b123/graph_gt_{train,val}.pkl    the score GT of every row (GtGenerator.score_graphs)
    <data>/b123/poses_{train,val}.npz       the scene number of every row (the only key the training and the score read)
    <data>/b123/p8/val_clean.pkl            the rows of the VAL split
    <runs>/refiner_stats_dec32_logit7.npz   mean and std of the features per channel (needs <data>/b123/feats)
    <runs>/e292_a_s{0,1}/model.pt           an UNTRAINED lane head B'. The champion trains its own B' inside the run; the file only gives the
                                            token cache its frames and the prediction step the architecture, whose weights it then replaces
                                            with the run's.

An existing file is never overwritten. It is compared with what this script would write, and a difference is reported. --check writes nothing.
The stub B' is not compared: a trained B' under the same name is the better file.
"""
import argparse
import json
import os
import pickle

import numpy as np

from lane_center.net.prep.foundation import gcar_features as GF
from lane_center.training import bflc_paths as BP

VERSION = "v1.0-trainval"
B_ARGS = dict(width=48, soft_nms=["mnms", 1.75, 0.1])                     # the architecture of the stored B' runs e292_a
STATS_ROWS = 300                                                          # rows the feature statistics are read from (the even ones of them)


def same(a, b):
    """True if two nested values are equal; float arrays may differ by rounding"""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        b = np.asarray(b)
        if a.shape != b.shape:
            return False
        return bool(np.allclose(a, b, rtol=0, atol=1e-4)) if a.dtype.kind == "f" else bool(np.array_equal(a, b))
    return a == b


class Writer:
    """writes what is missing, compares what is there"""

    def __init__(self, check):
        self.check, self.different = check, []

    def put(self, path, value, load, save):
        if os.path.exists(path):
            old = load(path)
            if same(value, old):
                print(f"same       {path}")
            else:
                rows = ""
                if isinstance(value, list) and isinstance(old, list) and len(value) == len(old):
                    rows = f" ({sum(not same(a, b) for a, b in zip(value, old))} of {len(value)} rows)"
                print(f"DIFFERENT  {path}{rows}")
                self.different.append(path)
        elif self.check:
            print(f"missing    {path}")
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".part"
            with open(tmp, "wb") as fh:
                save(fh, value)
            os.replace(tmp, path)
            print(f"written    {path}")


def load_pickle(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def save_pickle(fh, value):
    pickle.dump(value, fh, protocol=4)


def scene_numbers(tokens, version):
    """the scene of every token as a running number in the order the scenes first appear"""
    with open(os.path.join(BP.NUSC, version, "sample.json"), encoding="utf-8") as fh:
        scene_of = {s["token"]: s["scene_token"] for s in json.load(fh)}
    number = {}
    return np.asarray([number.setdefault(scene_of[t], len(number)) for t in tokens], np.int64)


def feature_stats(feats):
    """mean and std per channel of dec32 + logit7 over a spread of train rows"""
    arrays = [np.load(os.path.join(feats, f"train_{g}.npy"), mmap_mode="r") for g in ("dec32", "logit7")]
    rows = np.linspace(0, arrays[0].shape[0] - 1, STATS_ROWS).astype(int)
    rows = rows[rows % 2 == 0]
    xs = np.stack([np.concatenate([np.asarray(a[i], np.float32) for a in arrays], 0) for i in rows])
    return dict(mean=xs.mean((0, 2, 3)), std=np.maximum(xs.std((0, 2, 3)), 1e-4))


def stub_head(writer, run, seed):
    """an untrained B' under <runs>/<run>/model.pt, only where none is"""
    path = os.path.join(BP.RUNS, run, "model.pt")
    if os.path.exists(path):
        print(f"kept       {path}")
        return
    if writer.check:
        print(f"missing    {path}")
        return
    import torch

    from lane_center.net.model import qgraph as QG
    torch.manual_seed(seed)
    value = dict(state=QG.from_args(B_ARGS).state_dict(), args=dict(B_ARGS))
    writer.put(path, value, load=None, save=lambda fh, v: torch.save(v, fh))


def make(tokens, val_rows, version=VERSION, check=False):
    """every input; `tokens` = {"train": [...], "val": [...]} (the sample token of every row of a part), `val_rows` = the rows of the VAL split
    in the val part. Returns the paths that differ from what is stored."""
    import GtGenerator

    writer = Writer(check)
    for part in ("val", "train"):
        writer.put(os.path.join(BP.B123, f"graph_gt_{part}.pkl"), GtGenerator.score_graphs(BP.NUSC, tokens[part], version=version),
                   load_pickle, save_pickle)
        writer.put(os.path.join(BP.B123, f"poses_{part}.npz"), dict(scene=scene_numbers(tokens[part], version)),
                   lambda p: dict(scene=np.load(p)["scene"]), lambda fh, v: np.savez(fh, **v))
    writer.put(os.path.join(BP.B123, "p8", "val_clean.pkl"), dict(part="val", ids=[int(r) for r in val_rows]),
               lambda p: (lambda d: dict(part=d["part"], ids=[int(r) for r in d["ids"]]))(load_pickle(p)), save_pickle)
    writer.put(os.path.join(BP.RUNS, "refiner_stats_dec32_logit7.npz"), feature_stats(os.path.join(BP.B123, "feats")),
               lambda p: dict(np.load(p)), lambda fh, v: np.savez(fh, **v))
    for seed in (0, 1):
        stub_head(writer, f"e292_a_s{seed}", seed)
    return writer.different


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the stored files, write nothing")
    a = ap.parse_args()
    with open(os.path.join(BP.ROOT, "data", "splits.json"), encoding="utf-8") as fh:
        val_rows = json.load(fh)["val"]
    different = make(GF.sample_tokens(), val_rows, check=a.check)
    if different:
        raise SystemExit(f"{len(different)} file(s) differ from what this script makes")


if __name__ == "__main__":
    main()
