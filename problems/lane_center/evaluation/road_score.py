"""The lane tracer's graphs under the problem's own scorer (`qgraph_eval.score_frames`, the score GT, the 2 m lattice), beside a lane run's delivered graphs
scored the same way, with the paired scene bootstrap. A diagnostic: the tracer's graph is not the run's prediction, and no number of this file is a record.

    python -P -m lane_center.evaluation.road_score --against runs/E477.forkall_s0 --graphs runs/lane_tracer_s0/stub12/road_val.pkl [more.pkl] [--out x.json]

--graphs: what `road_eval` writes (road_val.pkl: the delivered road graphs by token, every frame of VAL). --against: a finished lane run with its dump. TEST is
not read."""
import argparse
import json
import pickle
import sys

import numpy as np

from lane_center.evaluation import adapter as A
from lane_center.evaluation import qgraph_eval as QE
from lane_center.evaluation.lane_task import measures as MS
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

SHOWN = ("topo_F1", "topo_P", "topo_R", "junction_F1", "junction_P", "junction_R", "F1@0.5", "F1@1.0", "lanes_found", "heading_err_deg", "dup_frac", "vert100_dp")


def chains(g):
    """a road graph (pts (N, 2) nodes, edges node pairs) as the scorer's contract dict(pts=[polylines], edges=[polyline pairs]): the chains cut at forks and
    merges; the node of a fork or merge ends the chain that comes in and begins the chains that go out"""
    n = len(g["pts"])
    out, into = [[] for _ in range(n)], [0] * n
    for i, j in g["edges"]:
        out[int(i)].append(int(j))
        into[int(j)] += 1
    through = [len(out[i]) == 1 and into[i] == 1 for i in range(n)]
    lines, ends, used = [], [], set()

    def walk(a, b):
        line = [a, b]
        used.add((a, b))
        while through[b] and (b, out[b][0]) not in used:
            used.add((b, out[b][0]))
            b = out[b][0]
            line.append(b)
        lines.append(line)

    for i in range(n):
        if not through[i]:
            for j in out[i]:
                walk(i, j)
    for i in range(n):                                       # what is left are closed circles
        for j in out[i]:
            if (i, j) not in used:
                walk(i, j)
    begins = {}
    for k, line in enumerate(lines):
        begins.setdefault(line[0], []).append(k)
    for k, line in enumerate(lines):
        ends += [(k, m) for m in begins.get(line[-1], []) if m != k]
    return dict(pts=[g["pts"][line].astype(float) for line in lines], edges=ends)


def score(preds, frames):
    """preds by token -> (the graph numbers, the per-frame records for `paired`)"""
    missing = [f.token for f in frames if f.token not in preds]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(frames)} frames of VAL have no graph (road_eval with --every > 1?)")
    with QT.lattice(A.LATTICE):
        out, rec = QE.score_frames([preds[f.token] for f in frames], frames, records=True, lean=True)
    return {k: float(out["graph"][k]) for k in SHOWN if k in out["graph"]}, rec


def junction_delta(rec, base, frames, draws=1000, seed=0):
    """the junction F1 of `rec` minus that of `base` (records of `score` on the same frames), its 95 % interval over scenes resampled with replacement; the counts
    are the ones `graph_numbers` pools"""
    scene = np.array([f.scene for f in frames])
    per = lambda r: np.stack([sum(c["lane"]["junc"] for c, s in zip(r["graph"], scene) if s == i) for i in np.unique(scene)])
    a, b = per(rec), per(base)
    f1 = lambda j: MS.topo_numbers(dict(marb=np.ones(4), junc=j))["junction_F1"]
    pick = np.random.default_rng(seed).integers(0, len(a), (draws, len(a)))
    d = [f1(a[k].sum(0)) - f1(b[k].sum(0)) for k in pick]
    return dict(diff=f1(a.sum(0)) - f1(b.sum(0)), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--against", required=True, help="a lane run folder with its dump (runs/... is below the run root)")
    p.add_argument("--graphs", nargs="+", required=True, help="road_val.pkl of road_eval")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    net = BP.resolve(a.against)
    frames = A.frames_of("val", A.gt_splits(net))
    base, base_rec = score(A.LaneSubject(net, "val").preds, frames)
    result = dict(split="val", frames=len(frames), against=dict(run=a.against, numbers=base), graphs=[])
    with QT.lattice(A.LATTICE):
        for path in a.graphs:
            with open(BP.resolve(path), "rb") as f:
                numbers, rec = score({t: chains(g) for t, g in pickle.load(f).items()}, frames)
            delta = dict(QE.paired(rec, base_rec, frames), junction_F1=junction_delta(rec, base_rec, frames))
            result["graphs"].append(dict(path=path, numbers=numbers, minus_against=delta))
    for k in SHOWN:
        if k in base:
            print(f"{k:16s} {base[k]:8.4f} " + " ".join(f"{g['numbers'][k]:8.4f}" for g in result["graphs"]))
    for g in result["graphs"]:
        for k in ("topo_F1", "junction_F1"):
            d = g["minus_against"][k]
            print(f"{g['path']}  {k} minus the run's: {d['diff']:+.4f}  95 % {d['lo']:+.4f} .. {d['hi']:+.4f}")
    if a.out:
        with open(BP.resolve(a.out), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
