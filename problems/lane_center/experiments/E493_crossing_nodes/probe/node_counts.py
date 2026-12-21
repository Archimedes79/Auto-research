"""E493 task 5 (CPU): the GT node tables of the TRAIN frames in the form "nodes" (`lane_tok_data.crossing_nodes`) against the form "map": how many nodes a frame has, the share of frames
with more than 285 nodes (where the budget binds at 1.8 tokens per GT node) and with more than 512 (the token cap), and their long links (chord > 8 m) a frame. The card's stop: more
than 10 % of the frames beyond 512 goes to the owner before any training.
    research py lane_center <this file> --out <json> [--forms map,nodes] [--budget 600] [--limit N]
It reads a table through `TokData.table(i)`, which computes and caches a table that is missing (`<runs>/e357_cache/..._nodes1/train/<token>.npz`, a file written whole and renamed): so this
check also builds the `_nodes1` tables that D189's timing and the training need warm. It is resumable: `--out` keeps every frame done so far (nodes, links, long links), a run stops
after `--budget` seconds (a light job beside a training is at most 15 minutes) or `--limit` new frames, and the next run goes on from there; the summary is printed when every frame is done.
`--out` is below the runs root (the fence), e.g. `<runs>/lane_center/_scratch/E493/node_counts.json`."""
import argparse
import json
import os
import resource
import time

import numpy as np

from lane_center.net.prep import lane_tok_data as TD

CAP, BIND, STOP_SHARE = 512, 285, 0.10

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--forms", default="map,nodes")
ap.add_argument("--budget", type=float, default=600.0, help="seconds of table building a run does at most")
ap.add_argument("--limit", type=int, default=0, help="at most this many new frames a form and run (0 = no limit)")
A = ap.parse_args()


def summary(form, rec):
    rows = np.array([rec["rows"][str(i)] for i in range(rec["frames"])], np.int64).reshape(-1, 3)
    n, links, long_ = rows[:, 0], rows[:, 1], rows[:, 2]
    over = n > CAP
    print(f"{form:<6} {rec['frames']} TRAIN frames: nodes a frame mean {n.mean():.1f}, median {np.median(n):.0f}, 99th percentile {np.percentile(n, 99):.0f}, max {n.max()}; "
          f"more than {BIND}: {100 * (n > BIND).mean():.2f} %, more than {CAP}: {100 * over.mean():.2f} %; links a frame {links.mean():.1f}, long links a frame {long_.mean():.2f} "
          f"(frames beyond {CAP}: {long_[over].mean() if over.any() else 0:.2f}; frames up to {BIND}: {long_[n <= BIND].mean():.2f})", flush=True)
    return dict(over_cap=float(over.mean()), over_bind=float((n > BIND).mean()))


out = json.load(open(A.out, encoding="utf-8")) if os.path.exists(A.out) else {}
done = {}
t_run = time.time()                                                                            # the budget is for the whole run, all forms


def flush():
    tmp = A.out + ".tmp"
    json.dump(out, open(tmp, "w", encoding="utf-8"))
    os.replace(tmp, A.out)


for form in A.forms.split(","):
    td = TD.TokData("train", res=2.0, feats=False, tables=True, intersections=form)
    ident = os.path.basename(os.path.dirname(td.dir))                                           # the cache folder: the lattice, the lane GT signature, TABLE_VERSION and the form's version
    rec = out.setdefault(form, dict(frames=len(td), cache=ident, rows={}))
    rec.setdefault("cache", ident)                                                              # a file made before the identity was recorded: taken as of this cache
    assert rec["frames"] == len(td), (form, rec["frames"], len(td))
    assert rec["cache"] == ident, f"{form}: the rows in {A.out} come from the cache {rec['cache']}, the tables are now {ident}: start a new --out"
    t0, built = time.time(), 0
    for i in range(len(td)):
        if str(i) in rec["rows"]:
            continue
        if (A.limit and built >= A.limit) or time.time() - t_run > A.budget:
            break
        t = td.table(i)
        rec["rows"][str(i)] = [int(len(t["pos"])), int(len(t["src"])), int(np.sum(t["long"]))]
        built += 1
        if built % 500 == 0:
            flush()                                                                              # a kill loses at most 500 frames
    flush()
    left = rec["frames"] - len(rec["rows"])
    print(f"{form}: {len(rec['rows'])} of {rec['frames']} frames done ({built} new in {time.time() - t0:.0f} s, {(time.time() - t0) / max(built, 1):.3f} s a frame), {left} left; "
          f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB", flush=True)
    if not left:
        done[form] = summary(form, rec)
if "nodes" in done:
    print(f"the card's stop (more than {100 * STOP_SHARE:.0f} % of the TRAIN frames beyond {CAP} nodes): "
          f"{'STOP, to the owner' if done['nodes']['over_cap'] > STOP_SHARE else 'not reached'} ({100 * done['nodes']['over_cap']:.2f} %)")
