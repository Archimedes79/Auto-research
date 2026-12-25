"""How near do the drives of a training set pass by the VAL frames? Per VAL frame the distance of its car position (the front camera's time) to the nearest car position of TRAIN and of the additional
scenes (D244), with the heading apart by less than 45 degrees and at any heading. Positions only: no label, no feature, no TEST scene.      python -P near.py <out.json>"""
import json
import os
import sys

import numpy as np

from lane_center.net.prep import more_frames as MF
from lane_center.training import bflc_paths as BP


def tab(n):
    with open(os.path.join(BP.NUSC, "v1.0-trainval", n + ".json")) as fh:
        return json.load(fh)


def main():
    with open(os.path.join(BP.ROOT, "data", "splits.json")) as fh:
        ours = json.load(fh)["scenes"]
    want = dict(train=set(ours["train"]), more=set(MF.scenes("train183")[2]), val=set(ours["val"]))
    log = {x["token"]: x["location"] for x in tab("log")}
    sc = {s["token"]: (next(k for k, v in want.items() if s["name"] in v), log[s["log_token"]], s["name"]) for s in tab("scene") if any(s["name"] in v for v in want.values())}
    of = {x["token"]: sc[x["scene_token"]] for x in tab("sample") if x["scene_token"] in sc}
    pose_of = {}
    for d in tab("sample_data"):
        if d["is_key_frame"] and d["sample_token"] in of and "/CAM_FRONT/" in d["filename"]:
            pose_of[d["ego_pose_token"]] = d["sample_token"]
    P = {}
    for e in tab("ego_pose"):
        if e["token"] in pose_of:
            w, x, y, z = e["rotation"]
            P[pose_of[e["token"]]] = (*e["translation"][:2], np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    assert len(P) == len(of)
    A = {(k, c): np.array([P[t] for t, v in of.items() if v[:2] == (k, c)]) for k in want for c in set(log.values())}
    out = {}
    for t, (k, c, n) in of.items():
        if k == "val":
            row = dict(scene=n, city=c)
            for s in ("train", "more"):
                q = A[s, c]
                d = np.hypot(q[:, 0] - P[t][0], q[:, 1] - P[t][1]) if len(q) else np.array([np.inf])
                same = np.cos(q[:, 2] - P[t][2]) > np.cos(np.pi / 4) if len(q) else np.array([True])
                row[s], row[s + "_same"] = float(d.min()), float(d[same].min()) if same.any() else 1e9
            out[t] = row
    json.dump(out, open(sys.argv[1], "w"))
    v = list(out.values())
    print(len(v), "VAL frames; cities", {c: sum(r["city"] == c for r in v) for c in {r["city"] for r in v}})
    for r_ in (5, 10, 20, 50):
        a, b = (np.array([r[s] < r_ for r in v]) for s in ("train", "more"))
        print(f"within {r_:2d} m of TRAIN {a.sum():4d}, of the additional drives {b.sum():4d}, of these alone {(b & ~a).sum():4d}, of TRAIN alone {(a & ~b).sum():4d}, of neither {(~a & ~b).sum():4d}")
    far = {n for n in {r["scene"] for r in v} if np.mean([r["more"] < 10 for r in v if r["scene"] == n]) < 0.2}
    print("VAL scenes with less than a fifth of their frames within 10 m of an additional drive:", len(far), "of", len({r["scene"] for r in v}), sorted(far))


if __name__ == "__main__":
    main()
