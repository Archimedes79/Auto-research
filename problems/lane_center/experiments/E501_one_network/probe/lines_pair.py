"""the traced lines of one network against another's, system against system (E501, question 2): the stored graph files (`road_eval`) under the problem's scorer, the first network minus the second, the
paired scene bootstrap of `road_score`; several files a side are its seeds, in the same order, and `minus` is of all of them pooled. A diagnostic, CPU.
    python -P lines_pair.py <run (its GT splits)> --first <road_val.pkl of each seed> --second <the same> [--out x.json]"""
import argparse
import json
import pickle

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import qgraph_eval as QE
from lane_center.evaluation import road_score as RS
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--first", nargs="+", required=True)
ap.add_argument("--second", nargs="+", required=True)
ap.add_argument("--out")
a = ap.parse_args()
assert len(a.first) == len(a.second), "the same seeds on both sides"
frames = AD.frames_of("val", AD.gt_splits(BP.resolve(a.run)))
got = [[RS.score({t: RS.chains(g) for t, g in pickle.load(open(BP.resolve(p), "rb")).items()}, frames) for p in side] for side in (a.first, a.second)]
rec = [dict(graph=[c for _, r in side for c in r["graph"]]) for side in got]
F = list(frames) * len(a.first)
with QT.lattice(AD.LATTICE):
    d = dict(QE.paired(*rec, F), junction_F1=RS.junction_delta(*rec, F))
res = dict(first=a.first, second=a.second, numbers=[[n for n, _ in side] for side in got],
           minus={k: {q: round(float(d[k][q]), 4) for q in ("diff", "lo", "hi")} for k in ("topo_F1", "junction_F1")})
print(json.dumps(res, indent=1))
if a.out:
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
