"""A diagnostic of a run with road nodes (E473): its road graph on VAL against the road-level GT, with the road measures of `evaluation/road_eval.py`.

    python -P -m lane_center.tools.diagnose.road_nodes_eval --run <run folder below the run root> [--train-n 100] [--every 1] [--block 1 2] [--out <folder>]
    -> <out>/road_nodes_val[_block<..>].json (<out>: runs/_scratch/road_nodes_eval/<run>); a by-hand diagnostic, never a record

THE ROAD GRAPH: the road nodes with an existence probability of at least `te`; between two of them a link when their pair is a candidate (within 12 m) and its
probability of "next" is at least `tl` ("next+two": of "next" or of "two further"), drawn as a straight line with a node every 0.5 m. `te`, `tl` (THRESHOLDS)
and the choice between the two are taken on --train-n evenly spaced TRAIN frames (the largest f1 + turns_found + path_f); VAL only judges. A choice on the
edge of the grid is named (`on_edge`): the best setting may lie beyond it.
The road measures follow lines, not nodes, so doubled lines cost them nothing: `nodes` gives beside them, on VAL at the chosen `te`, the delivered against
the true nodes per frame, the median distance of a delivered node from the road and the share further than 1 m.
--block 1 2: the pairs across the two sets are masked in those joint layers (1 = the first) of the trained network: is each exchange used? Compare with the
run without --block. Tested by net/tests/test_road_nodes.py (`road_graph`)."""
import argparse
import json
import os

import numpy as np
import torch
from scipy.spatial import cKDTree

import GtGenerator
from lane_center.evaluation import road_eval as RE
from lane_center.net.model import lane_net as LN
from lane_center.net.model import road_readout as RR
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import road_nodes as RNP
from lane_center.net.prep import road_targets as RT
from lane_center.training import bflc_paths as BP

THRESHOLDS = tuple((te, tl) for te in (0.2, 0.3, 0.4, 0.5) for tl in (0.2, 0.3, 0.5))      # (te, tl); 0.2 = the loss's lowest deliverable node
LINKS = {False: "next", True: "next+two"}
BS = 4                                                                          # frames per forward (B''s batch of a live dump)


def road_graph(pos, exist, cand, link, te, tl, two):
    """one frame: pos (R, 2), exist (R,) probabilities, cand (R, R) bool, link (R, R, 2) probabilities of "next" and "two further" -> dict(pts, edges): the road
    graph of the module docstring"""
    on = exist >= te
    said = link[..., 0] >= tl
    if two:
        said = said | (link[..., 1] >= tl)
    a, b = np.nonzero(said & cand & on[:, None] & on[None])
    new = np.cumsum(on) - 1
    pos = pos[on]
    pts, edges, n = [pos], [], len(pos)
    for i, j in zip(new[a], new[b]):
        v = pos[j] - pos[i]
        m = max(int(round(float(np.linalg.norm(v)) / RR.NODE)), 1)
        pts.append(pos[i] + (np.arange(1, m) / m)[:, None] * v)
        chain = [i] + list(range(n, n + m - 1)) + [j]
        edges += list(zip(chain, chain[1:]))
        n += m - 1
    return dict(pts=np.concatenate(pts), edges=np.array(edges, int).reshape(-1, 2))


@torch.no_grad()
def frames(net, data, idx):
    """(token, (pos, exist, cand, link)) of every frame of `data` at the indices idx"""
    for a in range(0, len(idx), BS):
        items = [data[int(i)] for i in idx[a:a + BS]]
        out, tk = net(torch.stack([o["x"] for o in items]))
        rows = [t.cpu().numpy() for t in (tk["rn_pos"], tk["rn_e"].sigmoid(), out["rn_cand"], out["rn_link"].sigmoid())]
        for f, o in enumerate(items):
            yield o["token"], tuple(r[f] for r in rows)


def truth(token):
    roads, _, curves = RT.road_graph(GtGenerator.load_road(token))
    return RE.graph_of(roads, curves)


def rank(result):
    return result["f1"] + result["turns_found"] + result["path_f"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a run folder below the run root whose network has road nodes")
    ap.add_argument("--train-n", type=int, default=100, dest="train_n", help="TRAIN frames that choose the thresholds")
    ap.add_argument("--every", type=int, default=1, help="every N-th VAL frame")
    ap.add_argument("--block", type=int, nargs="*", default=[], help="the joint layers (1, 2) whose pairs across the two sets are masked")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    path = os.path.join(BP.RUNS, a.run, "model.pt")
    net, ck = LN.LaneNet.from_checkpoint(path, "cuda" if torch.cuda.is_available() else "cpu")
    assert net.head.rnodes is not None, f"{path}: this network has no road nodes"
    for j in a.block:
        assert 1 <= j <= len(net.head.rnodes.joints), f"--block {j}: this network has {len(net.head.rnodes.joints)} joint layer(s)"
        net.head.rnodes.joints[j - 1].cross_open = False
    seed, ident = ck["args"]["seed"], ck["args"].get("ident") or "e292_a"
    train, val = (LLD.LiveData(s, seed, ident, tables=False) for s in ("train", "val"))
    look = list(frames(net, train, np.linspace(0, len(train) - 1, min(a.train_n, len(train))).round().astype(int)))
    looked = [truth(token) for token, _ in look]
    tried = {}
    for two in LINKS:
        for thr in THRESHOLDS:
            m = RE.Measures()
            for (_, frame), t in zip(look, looked):
                m.add(road_graph(*frame, *thr, two), t)
            tried[two, thr] = m.result()
    best = {two: max(THRESHOLDS, key=lambda thr: rank(tried[two, thr])) for two in LINKS}
    chosen = max(LINKS, key=lambda two: rank(tried[two, best[two]]))
    pick = range(0, len(val), a.every)
    judged = {two: RE.Measures() for two in LINKS}
    counts, dist = [0, 0], []                                                          # delivered and true nodes; every delivered node's distance from the road
    for token, frame in frames(net, val, pick):
        t = truth(token)
        for two, m in judged.items():
            m.add(road_graph(*frame, *best[two], two), t)
        slots = RNP.targets_of_token(token)
        on = frame[0][frame[1] >= best[chosen][0]]
        counts[0] += len(on)
        counts[1] += int(slots["exist"].sum())
        if len(on) and len(slots["samples"]):
            dist.append(cKDTree(slots["samples"][:, :2].numpy()).query(on)[0])
    dist = np.concatenate(dist) if dist else np.zeros(0)
    nodes = dict(delivered_per_frame=counts[0] / max(len(pick), 1), true_per_frame=counts[1] / max(len(pick), 1),
                 off_road_median_m=float(np.median(dist)) if len(dist) else None, beyond_1m=float(np.mean(dist > 1)) if len(dist) else None)
    te, tl = best[chosen]
    on_edge = [n for n, v, k in (("te", te, 0), ("tl", tl, 1)) if v in (min(x[k] for x in THRESHOLDS), max(x[k] for x in THRESHOLDS))]
    result = dict(run=a.run, model_sha256=BP.file_sha256(path), blocked=a.block, frames=len(pick), train_frames=len(look),
                  road_signature=GtGenerator.road_signature(), run_road_signature=ck["args"].get("road_signature"),
                  chosen=dict(links=LINKS[chosen], te_tl=best[chosen]), te_tl={LINKS[t]: best[t] for t in LINKS}, on_edge=on_edge, nodes=nodes,
                  train={f"{LINKS[t]} {te}/{tl}": r for (t, (te, tl)), r in tried.items()}, val={LINKS[t]: m.result() for t, m in judged.items()})
    out = BP.resolve(a.out) if a.out else os.path.join(BP.SCRATCH, "road_nodes_eval", os.path.basename(os.path.normpath(a.run)))
    os.makedirs(out, exist_ok=True)
    part = (f"_every{a.every}" if a.every > 1 else "") + (f"_train{a.train_n}" if a.train_n != 100 else "")      # a quick look never overwrites a full one
    name = os.path.join(out, "road_nodes_val" + part + ("_block" + "".join(str(j) for j in a.block) if a.block else "") + ".json")
    with open(name, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({k: result[k] for k in ("run", "blocked", "frames", "chosen", "on_edge", "nodes", "val")}, indent=1))
    if on_edge:
        print(f"note: the chosen {' and '.join(on_edge)} lie on the edge of the threshold grid")
    if result["road_signature"] != result["run_road_signature"]:
        print(f"WARNING: judged against road GT {result['road_signature']}, the run was trained on {result['run_road_signature']}")
    print(f"written {name}")
    return 0


if __name__ == "__main__":
    main()
