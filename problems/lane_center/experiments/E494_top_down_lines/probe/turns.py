"""E494, "find the lost turns": why each turning movement of the ground truth (`road_eval.turn_pairs`) is missed by a stored lane graph. A diagnostic on
VAL (no network, CPU), of the graphs `road_eval` wrote.

    python -m research py lane_center experiments/E494_top_down_lines/probe/turns.py --graphs tracer=<road_val.pkl> lines=<road_val_lines.pkl> --out <x.json>

Per turn and graph set one of: found; no_start (no node of the graph within 3 m of the turn's first place that drives like it), no_end (the same at its last
place), no_path (both there, no directed way), too_long (a way, but longer than 1.3 x the true one + 6 m). `near` / `far`: the turn's first place within 20 m
of the car or beyond. `against` = the first graph set: how many of its found turns the others miss, and why.
"""
import argparse
import collections
import json
import pickle

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from lane_center.evaluation import road_eval as RE
from lane_center.net.model import road_readout as RR
from lane_center.net.prep import road_targets as RT

WHY = ("found", "no_start", "no_end", "no_path", "too_long")


def why(pred, dp, tree, M, true, dt, u, v, length):
    a = RE.candidates(pred, dp, tree, true["pts"][u], dt[u])
    if not a:
        return "no_start"
    b = RE.candidates(pred, dp, tree, true["pts"][v], dt[v])
    if not b:
        return "no_end"
    if np.isfinite(dijkstra(M, directed=True, indices=a, limit=1.3 * length + 6.0)[:, b]).any():
        return "found"
    return "too_long" if np.isfinite(dijkstra(M, directed=True, indices=a)[:, b]).any() else "no_path"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graphs", nargs="+", required=True, help="name=path of a graph pickle of road_eval")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    names = [g.split("=", 1)[0] for g in a.graphs]
    sets = [pickle.load(open(g.split("=", 1)[1], "rb")) for g in a.graphs]
    tally = {n: {d: collections.Counter() for d in ("near", "far")} for n in names}
    lost = {n: collections.Counter() for n in names[1:]}           # turns the first set finds and this one does not, by cause
    total = collections.Counter()
    for token in sorted(sets[0]):
        roads, _, curves = RT.truth_graph(token, "lane")
        true = RE.graph_of(roads, curves)
        turns = RE.turn_pairs(true)
        if not turns:
            continue
        dt = RR.directions(true["pts"], true["edges"])
        got = {}
        for n, graphs in zip(names, sets):
            pred = graphs[token]
            if len(pred["pts"]) > 1:
                dp, tree, M = RR.directions(pred["pts"], pred["edges"]), cKDTree(pred["pts"]), RE.matrix(pred)
                got[n] = [why(pred, dp, tree, M, true, dt, u, v, length) for u, v, length in turns]
            else:
                got[n] = ["no_start"] * len(turns)
        for k, (u, _, _) in enumerate(turns):
            d = "near" if np.linalg.norm(true["pts"][u]) <= 20.0 else "far"
            total[d] += 1
            for n in names:
                tally[n][d][got[n][k]] += 1
            for n in names[1:]:
                if got[names[0]][k] == "found" and got[n][k] != "found":
                    lost[n][got[n][k]] += 1
    out = dict(turns=dict(total), sets={n: {d: {w: tally[n][d][w] for w in WHY} for d in ("near", "far")} for n in names},
               lost_against=dict(first=names[0], **{n: dict(lost[n]) for n in names[1:]}))
    print(f"turns: near {total['near']}, far {total['far']}")
    print(f"{'set':14s} {'':5s} " + " ".join(f"{w:>9s}" for w in WHY))
    for n in names:
        for d in ("near", "far"):
            print(f"{n:14s} {d:5s} " + " ".join(f"{tally[n][d][w] / max(total[d], 1):9.3f}" for w in WHY))
    for n in names[1:]:
        print(f"{n}: of the turns {names[0]} finds, misses {sum(lost[n].values())}: {dict(lost[n])}")
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
