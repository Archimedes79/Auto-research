"""More TRAIN frames beside the split (D244, E506): scenes of the official nuScenes training set that none of our splits holds, as a dataset that gives the items of `lane_tok_data.TokData`.

    td = MoreData("train183", like)                  like = the TokData of TRAIN: the same labels, lattice, stored tables (keyed by the sample token) and carried state
    lane_live_data.loader("train", ..., more="train183")          TRAIN and these frames, shuffled together

Which scenes: `more_scenes.json` next to this file. A pool {rule, tokens: the `mark` of its frames' list, scenes: {scene: its frames}, empty: the sample tokens without a lane (gaps of the map; TRAIN has none, so they are left out)} is what was made
in one piece; a set {of: its pool, rule, scenes} is a part of it: `train183` for the training, `holland` (a quarter no split of ours has) and `rain` (one recording day's drive, whole) held out of it to be
read. A scene or a frame of TRAIN, VAL or TEST in a set is refused at every use, and so are other frames than the marked ones. The official VALIDATION scenes are never taken (the nuScenes comparison needs them; the self-test asks the devkit's list).
A pool's files, in `<data>/lane_center/b123/feats/more_<pool>/`: train_{dec32,logit7}.npy and train_tokens.json as `foundation/gcar_features.write_part` writes them, and the carried states
`<carried.SIGNATURE>.{npy,json}` by the frame's place in the pool (E506 `probe/make_more.py` made off216). The row of a frame is ROW0 + its place in the pool: no row of the stored splits. Self-test (no stored features): python -P -m lane_center.net.prep.more_frames"""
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
SETS = ("train183",)                                                         # the trainer's --more
ROW0 = 1_000_000


def scenes(name, path=LIST):
    """-> (its pool's name, the pool {scene: frames} in the order of the files, the set's scenes, the tokens left out); a scene of our splits is refused"""
    with open(path, encoding="utf-8") as fh:
        have = json.load(fh)
    if name not in have:
        raise LaneError(f"no set {name!r} in {path}: {sorted(have)}")
    with open(os.path.join(BP.ROOT, "data", "splits.json"), encoding="utf-8") as fh:
        ours = json.load(fh)["scenes"]
    for split, names in ours.items():
        if set(names) & set(have[name]["scenes"]):
            raise LaneError(f"the set {name!r} holds {len(set(names) & set(have[name]['scenes']))} scenes of our {split} split")
    of = have[name].get("of", name)
    pool = have[of]["scenes"]
    if not set(have[name]["scenes"]) <= set(pool):
        raise LaneError(f"the set {name!r} holds a scene that its pool {of!r} has not")
    return of, pool, sorted(have[name]["scenes"]), have[of]["empty"]


def mark(tokens):
    """the first 16 digits of the sha256 of a list of sample tokens"""
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:16]


def marked(of, path=LIST):
    """the `mark` of the pool's frames that the list of scenes names"""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)[of]["tokens"]


def held_out():
    """the sample tokens of VAL and TEST (one feature file holds both)"""
    with open(os.path.join(FR.D, "feats", "val_tokens.json"), encoding="utf-8") as fh:
        return set(json.load(fh))


def places(name):
    """the places of the set's frames in the files of its pool, the frames without a lane still among them, and the scene of each"""
    _, pool, mine, _ = scenes(name)
    of = [s for s, n in pool.items() for _ in range(n)]
    at = [i for i, s in enumerate(of) if s in set(mine)]
    return at, [of[i] for i in at]


def signature(name):
    """the set as a run's args name it: another list of scenes is another recipe"""
    of, pool, mine, empty = scenes(name)
    return f"{name}_{hashlib.sha256(json.dumps([of, list(pool.items()), mine, sorted(empty)]).encode()).hexdigest()[:8]}"


class MoreData(torch.utils.data.Dataset):
    """the frames of a set (module docstring), an item as `TokData` gives it"""

    table = TD.TokData.table                                                 # the GT table by the token, stored where TRAIN's lie

    def __init__(self, name, like, folder=None):
        of, pool, _, empty = scenes(name)
        n = sum(pool.values())
        self.folder = folder or os.path.join(FR.D, "feats", f"more_{of}")
        at = os.path.join(self.folder, "train_tokens.json")
        if not os.path.exists(at) or os.path.exists(os.path.join(self.folder, "train.extracting")):
            raise LaneError(f"the features of {of!r} are not complete in {self.folder}")
        with open(at) as fh:
            tokens = json.load(fh)
        if len(tokens) != n or set(tokens) & set(like.tokens) or not set(empty) <= set(tokens):
            raise LaneError(f"{at}: {len(tokens)} frames, {len(set(tokens) & set(like.tokens))} of them TRAIN's; the pool {of!r} has {n} of its own")
        if set(tokens) & held_out() or mark(tokens) != marked(of):
            raise LaneError(f"{at}: {len(set(tokens) & held_out())} frames of our VAL or TEST, mark {mark(tokens)}; the list of scenes names the pool {of!r} with {marked(of)}")
        kept = [(i, s) for i, s in zip(*places(name)) if tokens[i] not in set(empty)]
        self.at, self.scene = [i for i, _ in kept], [s for _, s in kept]
        self.tokens = [tokens[i] for i in self.at]
        for k in ("res", "splits", "refined", "intersections", "tables", "feats", "dir"):
            setattr(self, k, getattr(like, k))
        self.rows, self.split, self.mm = [ROW0 + i for i in self.at], "train", None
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
            k = self.at[i]
            x = ((np.concatenate([np.asarray(m[k], np.float32) for m in self.mm], 0) - self.mean) / self.std).astype(np.float16)
            out["x"] = torch.from_numpy(x if self.carried is None else self.carried.behind(x, k))
        return out


def _selftest():
    """the list: no scene of ours, none of the official validation, the sets for the training and the sets held out share no scene; a pool of four frames in a folder of its own: a set's items, its rows, its states, the frame
    without a lane left out; what is refused"""
    global scenes, marked, held_out
    from types import SimpleNamespace

    from nuscenes.utils.splits import create_splits_scenes
    official = create_splits_scenes()
    with open(LIST, encoding="utf-8") as fh:
        names = sorted(json.load(fh))
    for name in names:
        of, pool, s, empty = scenes(name)
        assert len(s) == len(set(s)) > 0 and set(s) <= set(official["train"]) and not set(s) & (set(official["val"]) | set(official["test"])), name
        assert len(places(name)[0]) == sum(pool[x] for x in s) and set(places(name)[1]) == set(s) and signature(name).startswith(f"{name}_"), name
    parts = [set(scenes(name)[2]) for name in ("train183", "holland", "rain")]
    assert sum(map(len, parts)) == len(set.union(*parts)) == len(scenes("off216")[2]) and len({signature(name) for name in names}) == len(names), "the three sets part the pool"

    def refused(f, what):
        try:
            f()
        except LaneError as e:
            assert what in str(e), e
            return
        raise AssertionError(f"accepted although it must be refused: {what}")
    assert SETS == ("train183",) and not {"holland", "rain"} & set(SETS), "the trainer is offered no set with a held-out scene"
    real, reals, rng = scenes, (scenes, marked, held_out), np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(BP.ROOT, "data", "splits.json"), encoding="utf-8") as fh:
            ours = json.load(fh)["scenes"]
        for split in ("train", "val", "test"):                                # one scene of ours in the list, of any split
            with open(os.path.join(d, "list.json"), "w") as fh:
                json.dump({"bad": dict(scenes={"scene-x": 3, ours[split][-1]: 1}, empty=[])}, fh)
            refused(lambda: real("bad", os.path.join(d, "list.json")), f"1 scenes of our {split} split")
        refused(lambda: real("bad2", os.path.join(d, "list.json")), "no set")
        with open(os.path.join(d, "list.json"), "w") as fh:
            json.dump({"p": dict(scenes={"scene-x": 3}, empty=[]), "part": dict(of="p", scenes=["scene-y"])}, fh)
        refused(lambda: real("part", os.path.join(d, "list.json")), "that its pool 'p' has not")
        raw = {g: rng.normal(size=(4, c, 200, 200)).astype(np.float16) for g, c in (("dec32", 32), ("logit7", 7))}
        past = rng.normal(size=(4, CR.PACKED, 200, 200)).astype(np.float16)
        for g, v in raw.items():
            np.save(os.path.join(d, f"train_{g}.npy"), v)
        np.save(os.path.join(d, f"{CR.SIGNATURE}.npy"), past)
        with open(os.path.join(d, f"{CR.SIGNATURE}.json"), "w") as fh:
            json.dump(dict(CR.MADE_BY, rows=[0, 1, 2, 3]), fh)
        like = SimpleNamespace(tokens=["t"], res=2.0, splits="joint", refined=False, intersections="map", tables=False, feats=True, dir=None, carried=SimpleNamespace(want=CR.SIGNATURE))
        scenes = lambda name, path=LIST: ("p", {"scene-w": 1, "scene-x": 3}, ["scene-x"], ["b"])  # noqa: E731
        marked, held_out = lambda of: mark(["w", "a", "b", "c"]), lambda: {"v"}  # noqa: E731
        try:
            refused(lambda: MoreData("toy", like, d), "not complete")
            with open(os.path.join(d, "train_tokens.json"), "w") as fh:
                json.dump(["w", "a", "b", "c"], fh)
            m = MoreData("toy", like, d)
            mean, std = (v[:39, None, None] for v in FR.norm_stats())
            o = m[1]
            assert m.tokens == ["a", "c"] and m.scene == ["scene-x"] * 2 and len(m) == 2 and (o["token"], o["row"]) == ("c", ROW0 + 3) and o["x"].shape == (49, 200, 200) and o["x"].dtype == torch.float16
            assert np.array_equal(o["x"][:39].numpy(), ((np.concatenate([raw["dec32"][3], raw["logit7"][3]]).astype(np.float32) - mean) / std).astype(np.float16)), "the normalised features of the frame"
            assert np.array_equal(o["x"][39:].numpy(), past[3]), "the carried state of the frame"
            assert MoreData("toy", SimpleNamespace(**dict(vars(like), carried=None)), d)[0]["x"].shape == (39, 200, 200), "without the state the features alone"
            refused(lambda: MoreData("toy", SimpleNamespace(**dict(vars(like), tokens=["b"])), d), "1 of them TRAIN's")
            for frames, what in ((["w", "a", "b", "v"], "1 frames of our VAL or TEST"), (["a", "w", "b", "c"], "0 frames of our VAL or TEST, mark")):      # a frame held out; the same frames in another order
                with open(os.path.join(d, "train_tokens.json"), "w") as fh:
                    json.dump(frames, fh)
                refused(lambda: MoreData("toy", like, d), what)
            marked = lambda of: mark(["w", "a", "b", "v"])  # noqa: E731
            with open(os.path.join(d, "train_tokens.json"), "w") as fh:
                json.dump(["w", "a", "b", "v"], fh)
            refused(lambda: MoreData("toy", like, d), "1 frames of our VAL or TEST")      # also when the list marks it
            marked = lambda of: mark(["w", "a", "b", "c"])  # noqa: E731
            with open(os.path.join(d, "train_tokens.json"), "w") as fh:
                json.dump(["w", "a", "b", "c"], fh)
            open(os.path.join(d, "train.extracting"), "w").close()
            refused(lambda: MoreData("toy", like, d), "not complete")
            os.remove(os.path.join(d, "train.extracting"))
            with open(os.path.join(d, f"{CR.SIGNATURE}.json"), "w") as fh:
                json.dump(dict(CR.MADE_BY, rows=[0, 1]), fh)
            refused(lambda: MoreData("toy", like, d), "not those of the 4 frames")
        finally:
            scenes, marked, held_out = reals
    print("more_frames selftest ok: the list against our splits and the official validation, the items, the rows, the states, the refusals")


if __name__ == "__main__":
    _selftest()
