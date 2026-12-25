"""More TRAIN frames beside the split (D244, E506): scenes of the official nuScenes training set that none of our splits holds, as a dataset that gives the items of `lane_tok_data.TokData`.

    td = MoreData("off216", like)                    like = the TokData of TRAIN: the same labels, lattice, stored tables (keyed by the sample token) and carried state
    lane_live_data.loader("train", ..., more="off216")            TRAIN and these frames, shuffled together

Which scenes: `more_scenes.json` next to this file, {name: rule, frames, scenes}; a scene of TRAIN, VAL or TEST in it is refused at every use. The official VALIDATION scenes are never taken (the nuScenes
comparison needs them; the self-test asks the devkit's list). What a set needs, in `<data>/lane_center/b123/feats/more_<name>/`: train_{dec32,logit7}.npy and train_tokens.json as
`foundation/gcar_features.write_part` writes them, and the carried states `<carried.SIGNATURE>.{npy,json}` by the frame's place in the set (E506 `probe/make_more.py` made off216).
The row of a frame is ROW0 + its place: no row of the stored splits. Self-test (no stored features): python -P -m lane_center.net.prep.more_frames"""
import hashlib
import json
import os
import tempfile

import numpy as np
import torch

from lane_center.net.prep import carried as CR
from lane_center.net.prep import frames as FR
from lane_center.net.prep import lane_tok_data as TD
from lane_center.net.prep.errors import LaneError
from lane_center.training import bflc_paths as BP

LIST = os.path.join(BP.ROOT, "net", "prep", "more_scenes.json")
SETS = ("off216",)                                                          # the trainer's --more
ROW0 = 1_000_000


def scenes(name, path=LIST):
    """-> (the scene names of the set, its number of frames); a scene of our splits is refused"""
    with open(path, encoding="utf-8") as fh:
        have = json.load(fh)
    if name not in have:
        raise LaneError(f"no set {name!r} in {path}: {sorted(have)}")
    with open(os.path.join(BP.ROOT, "data", "splits.json"), encoding="utf-8") as fh:
        ours = json.load(fh)["scenes"]
    for split, names in ours.items():
        if set(names) & set(have[name]["scenes"]):
            raise LaneError(f"the set {name!r} holds {len(set(names) & set(have[name]['scenes']))} scenes of our {split} split")
    return have[name]["scenes"], have[name]["frames"]


def signature(name):
    """the set as a run's args name it: another list of scenes is another recipe"""
    s, n = scenes(name)
    return f"{name}_{n}_{hashlib.sha256(json.dumps(sorted(s)).encode()).hexdigest()[:8]}"


class MoreData(torch.utils.data.Dataset):
    """the frames of a set (module docstring), an item as `TokData` gives it"""

    table = TD.TokData.table                                                 # the GT table by the token, stored where TRAIN's lie

    def __init__(self, name, like, folder=None):
        n = scenes(name)[1]
        self.folder = folder or os.path.join(FR.D, "feats", f"more_{name}")
        at, mark = os.path.join(self.folder, "train_tokens.json"), os.path.join(self.folder, "train.extracting")
        if not os.path.exists(at) or os.path.exists(mark):
            raise LaneError(f"the features of the set {name!r} are not complete in {self.folder}")
        with open(at) as fh:
            self.tokens = json.load(fh)
        if len(self.tokens) != n or set(self.tokens) & set(like.tokens):
            raise LaneError(f"{at}: {len(self.tokens)} frames, {len(set(self.tokens) & set(like.tokens))} of them TRAIN's; the set {name!r} has {n} of its own")
        for k in ("res", "splits", "refined", "intersections", "tables", "feats", "dir"):
            setattr(self, k, getattr(like, k))
        self.rows, self.split, self.mm = [ROW0 + i for i in range(n)], "train", None
        self.mean, self.std = (v[:CR.C, None, None] for v in FR.norm_stats())
        self.carried = None if like.carried is None else CR.Carried("train", like.carried.want, at=tuple(os.path.join(self.folder, f"{CR.SIGNATURE}.{e}") for e in ("npy", "json")))
        if self.carried is not None and sorted(self.carried.at) != list(range(n)):
            raise LaneError(f"the carried states in {self.folder} are not those of the {n} frames")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        out = dict(self.table(i) if self.tables else {}, token=self.tokens[i], row=self.rows[i])
        if self.feats:
            if self.mm is None:                                              # opened by the loader's worker
                self.mm = [np.load(os.path.join(self.folder, f"train_{g}.npy"), mmap_mode="r") for g in ("dec32", "logit7")]
            x = ((np.concatenate([np.asarray(m[i], np.float32) for m in self.mm], 0) - self.mean) / self.std).astype(np.float16)
            out["x"] = torch.from_numpy(x if self.carried is None else self.carried.behind(x, i))
        return out


def _selftest():
    """the list: no scene of ours, none of the official validation; a set of three frames in a folder of its own: its items, its rows, its states; what is refused"""
    global scenes
    from types import SimpleNamespace

    from nuscenes.utils.splits import create_splits_scenes
    official = create_splits_scenes()
    for name in SETS:
        s, n = scenes(name)
        assert len(s) == len(set(s)) and n > 0 and set(s) <= set(official["train"]) and not set(s) & (set(official["val"]) | set(official["test"])), name
        assert signature(name).startswith(f"{name}_{n}_")

    def refused(f, what):
        try:
            f()
        except LaneError as e:
            assert what in str(e), e
            return
        raise SystemExit(f"accepted although it must be refused: {what}")
    real, rng = scenes, np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(BP.ROOT, "data", "splits.json"), encoding="utf-8") as fh:
            ours = json.load(fh)["scenes"]
        for split in ("train", "val", "test"):                                # one scene of ours in the list, of any split
            with open(os.path.join(d, "list.json"), "w") as fh:
                json.dump({"bad": dict(frames=3, scenes=["scene-x", ours[split][-1]])}, fh)
            refused(lambda: real("bad", os.path.join(d, "list.json")), f"1 scenes of our {split} split")
        refused(lambda: real("bad2", os.path.join(d, "list.json")), "no set")
        raw = {g: rng.normal(size=(3, c, 200, 200)).astype(np.float16) for g, c in (("dec32", 32), ("logit7", 7))}
        past = rng.normal(size=(3, CR.PACKED, 200, 200)).astype(np.float16)
        for g, v in raw.items():
            np.save(os.path.join(d, f"train_{g}.npy"), v)
        np.save(os.path.join(d, f"{CR.SIGNATURE}.npy"), past)
        with open(os.path.join(d, f"{CR.SIGNATURE}.json"), "w") as fh:
            json.dump(dict(CR.MADE_BY, rows=[0, 1, 2]), fh)
        like = SimpleNamespace(tokens=["t"], res=2.0, splits="joint", refined=False, intersections="map", tables=False, feats=True, dir=None, carried=SimpleNamespace(want=CR.SIGNATURE))
        scenes = lambda name, path=LIST: (["scene-x"], 3)  # noqa: E731
        try:
            refused(lambda: MoreData("toy", like, d), "not complete")
            with open(os.path.join(d, "train_tokens.json"), "w") as fh:
                json.dump(["a", "b", "c"], fh)
            m = MoreData("toy", like, d)
            mean, std = (v[:39, None, None] for v in FR.norm_stats())
            o = m[2]
            assert len(m) == 3 and (o["token"], o["row"]) == ("c", ROW0 + 2) and o["x"].shape == (49, 200, 200) and o["x"].dtype == torch.float16
            assert np.array_equal(o["x"][:39].numpy(), ((np.concatenate([raw["dec32"][2], raw["logit7"][2]]).astype(np.float32) - mean) / std).astype(np.float16)), "the normalised features of the frame"
            assert np.array_equal(o["x"][39:].numpy(), past[2]), "the carried state of the frame"
            assert MoreData("toy", SimpleNamespace(**dict(vars(like), carried=None)), d)[0]["x"].shape == (39, 200, 200), "without the state the features alone"
            refused(lambda: MoreData("toy", SimpleNamespace(**dict(vars(like), tokens=["b"])), d), "1 of them TRAIN's")
            open(os.path.join(d, "train.extracting"), "w").close()
            refused(lambda: MoreData("toy", like, d), "not complete")
            os.remove(os.path.join(d, "train.extracting"))
            with open(os.path.join(d, f"{CR.SIGNATURE}.json"), "w") as fh:
                json.dump(dict(CR.MADE_BY, rows=[0, 1]), fh)
            refused(lambda: MoreData("toy", like, d), "not those of the 3 frames")
        finally:
            scenes = real
    print("more_frames selftest ok: the list against our splits and the official validation, the items, the rows, the states, the refusals")


if __name__ == "__main__":
    _selftest()
