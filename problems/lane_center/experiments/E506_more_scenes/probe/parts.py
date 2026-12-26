"""AFTER the reading, no bar: whose roads are the frames on that gain and lose? `more` against its control on VAL, `holland` and `rain`, split by which training drives pass within 10 m of the car (any heading):
both sets, the additional drives alone, TRAIN alone (seen half as often by `more`), neither.

    PYTHONPATH=<this folder>:... python -P parts.py <control.pkl> <arm.pkl> [<control.pkl> <arm.pkl>] [--out f.json]      CPU; the files of `roads.py score`; two pairs: the mean over the seeds

Paired scene bootstrap as `roads.py read`. Positions and scores only: no label is looked at, no TEST scene."""
import argparse
import json
import os
import pickle

import numpy as np
from near import tab
from roads import SHOWN, add, numbers  # path work: this folder

from lane_center.net.prep import more_frames as MF
from lane_center.training import bflc_paths as BP

NEAR = 10.0


def places():
    """-> {sample token: its distance to the nearest TRAIN frame and to the nearest additional training frame} for VAL and the two held-out groups"""
    with open(os.path.join(BP.ROOT, "data", "splits.json")) as fh:
        ours = json.load(fh)["scenes"]
    sets = dict(train=set(ours["train"]), more=set(MF.scenes("train183")[2]), val=set(ours["val"]), holland=set(MF.scenes("holland")[2]), rain=set(MF.scenes("rain")[2]))
    city = {x["token"]: x["location"] for x in tab("log")}
    sc = {s["token"]: (k, city[s["log_token"]]) for s in tab("scene") for k, v in sets.items() if s["name"] in v}
    of = {x["token"]: sc[x["scene_token"]] for x in tab("sample") if x["scene_token"] in sc}
    pose = {d["ego_pose_token"]: d["sample_token"] for d in tab("sample_data") if d["is_key_frame"] and d["sample_token"] in of and "/CAM_FRONT/" in d["filename"]}
    P = {pose[e["token"]]: np.array(e["translation"][:2]) for e in tab("ego_pose") if e["token"] in pose}
    assert len(P) == len(of)
    A = {(k, c): np.array([P[t] for t, v in of.items() if v == (k, c)]).reshape(-1, 2) for k in ("train", "more") for c in set(city.values())}
    return {t: {s: float(np.hypot(*(A[s, c] - P[t]).T).min()) if len(A[s, c]) else np.inf for s in ("train", "more")} for t, (k, c) in of.items() if k not in ("train", "more")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkl", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--draws", type=int, default=400)
    a = ap.parse_args()
    runs = []
    for p in a.pkl:
        with open(p, "rb") as fh:
            runs.append(pickle.load(fh))
    at, res = places(), {}
    part = lambda t: ("both", "TRAIN alone", "more alone", "neither")[2 * (at[t]["train"] >= NEAR) + (at[t]["more"] >= NEAR)]  # noqa: E731
    for g in ("val", "holland", "rain"):
        ref = runs[0][g]
        assert all(r[g]["token"] == ref["token"] for r in runs), "other frames"
        for w in ("both", "TRAIN alone", "more alone", "neither"):
            by = {}
            for i, t in enumerate(ref["token"]):
                if part(t) == w:
                    by.setdefault(ref["scene"][i], []).append(i)
            S = list(by)
            if not S:
                continue
            cell = [{s: (add([r[g]["rec"][i] for i in by[s]]), np.concatenate([r[g]["miss"][i] for i in by[s]])) for s in S} for r in runs]

            def both(draw):
                n = [numbers([c[s][0] for s in draw], [c[s][1] for s in draw]) for c in cell]
                return {k: (np.mean([x[k] for x in n[::2]]), np.mean([x[k] for x in n[1::2]])) for k in n[0]}
            rng, whole = np.random.default_rng(0), both(S)
            boot = [both([S[j] for j in rng.integers(0, len(S), len(S))]) for _ in range(a.draws)]
            row = {k: [float(c), float(v), float(v - c), *(float(np.nanpercentile([b[k][1] - b[k][0] for b in boot], q)) for q in (2.5, 97.5))] for k, (c, v) in whole.items()}
            res[f"{g}/{w}"] = dict(frames=sum(map(len, by.values())), scenes=len(S), **row)
            print(f"{g:8s}{w:12s}{res[f'{g}/{w}']['frames']:4d} frames, {len(S):2d} scenes | " + " | ".join(f"{k} {row[k][0]:.4f} -> {row[k][1]:.4f} ({row[k][2]:+.4f}; {row[k][3]:+.4f} .. {row[k][4]:+.4f})" for k in SHOWN[:4]), flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
