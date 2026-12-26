"""The features and inputs of a nuScenes v1.0-mini run, into the data root of a machine file made for it (mini.sh does that).

    RESEARCH_MACHINE=<work>/machine.json GCAR_REPO=... GCAR_WEIGHTS=... python3 -m research py lane_center -m lane_center.reproduce.mini_inputs

The repository's code expects the rows of data/splits.json: the VAL part has 1706 rows, of which the split names 873. So the train part is every
keyframe of mini_train and the val part is the keyframes of mini_val repeated until it has 1706 rows. The score of such a run means nothing
(2 sequences, each frame about twenty times, and so in the carried state too): it shows that every step runs.
"""
import json
import os

import numpy as np

from lane_center.net.prep import carried as CR
from lane_center.net.prep.foundation import gcar_features as GF
from lane_center.reproduce import make_inputs as MI
from lane_center.training import bflc_paths as BP

VERSION = "v1.0-mini"


def keyframes(root, scenes):
    """the sample tokens of the named scenes, scene by scene in time order"""
    def table(name):
        with open(os.path.join(root, VERSION, name + ".json"), encoding="utf-8") as fh:
            return json.load(fh)
    samples = {s["token"]: s for s in table("sample")}
    by_name = {s["name"]: s for s in table("scene")}
    tokens = []
    for name in scenes:
        token = by_name[name]["first_sample_token"]
        while token:
            tokens.append(token)
            token = samples[token]["next"]
    return tokens


def replayed(module, cfg):
    """a feature source for write_part that computes every distinct token once, however often a part names it"""
    def source(tokens):
        unique = list(dict.fromkeys(tokens))
        stored = {t: {g: np.array(f[g]) for g in GF.GROUPS} for t, f in zip(unique, GF.frames(module, cfg, unique))}
        return (stored[t] for t in tokens)
    return source


def main():
    from nuscenes.utils import splits

    if not os.path.isdir(os.path.join(BP.NUSC, VERSION)) or os.path.isdir(os.path.join(BP.NUSC, "v1.0-trainval")):
        raise SystemExit(f"{BP.NUSC} is not a data root of its own with {VERSION} only: set RESEARCH_MACHINE to the mini run's machine file")
    GF.VERSION = VERSION                                                  # the extractor reads the tables of this version
    rows = len(GF.sample_tokens()["val"])
    val = keyframes(BP.NUSC, splits.mini_val)
    tokens = {"train": keyframes(BP.NUSC, splits.mini_train), "val": [val[i % len(val)] for i in range(rows)]}
    print(f"mini: {len(tokens['train'])} train keyframes, {len(val)} val keyframes repeated to {rows} rows")

    GF.need_raw(BP.NUSC)
    module, cfg = GF.load(os.environ["GCAR_REPO"], os.environ["GCAR_WEIGHTS"])
    out = os.path.join(BP.B123, "feats")
    for part in ("val", "train"):
        if os.path.exists(os.path.join(out, f"{part}_tokens.json")):
            print(f"kept       the {part} features in {out}")
            continue
        GF.write_part(out, part, tokens[part], replayed(module, cfg))

    with open(os.path.join(BP.ROOT, "data", "splits.json"), encoding="utf-8") as fh:
        val_rows = json.load(fh)["val"]
    MI.make(tokens, val_rows, version=VERSION)
    for split, names in (("train", splits.mini_train), ("val", splits.mini_val)):          # the champion's memory
        CR.build(split, names, VERSION)


if __name__ == "__main__":
    main()
