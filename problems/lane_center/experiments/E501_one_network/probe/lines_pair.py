"""the traced lines of one network against another's, system against system (E501, question 2): both stored graph files (`road_eval`) under the problem's scorer, the first minus the second, the paired
scene bootstrap of `road_score`. A diagnostic, CPU.
    python -P lines_pair.py <run (its GT splits)> <first road_val.pkl> <second road_val.pkl> [--out x.json]"""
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
ap.add_argument("graphs", nargs=2)
ap.add_argument("--out")
a = ap.parse_args()
frames = AD.frames_of("val", AD.gt_splits(BP.resolve(a.run)))
got = [RS.score({t: RS.chains(g) for t, g in pickle.load(open(BP.resolve(p), "rb")).items()}, frames) for p in a.graphs]
with QT.lattice(AD.LATTICE):
    d = dict(QE.paired(got[0][1], got[1][1], frames), junction_F1=RS.junction_delta(got[0][1], got[1][1], frames))
res = dict(first=a.graphs[0], second=a.graphs[1], numbers=[g[0] for g in got], minus={k: {q: round(float(d[k][q]), 4) for q in ("diff", "lo", "hi")} for k in ("topo_F1", "junction_F1")})
print(json.dumps(res, indent=1))
if a.out:
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
