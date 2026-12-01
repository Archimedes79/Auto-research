"""The map side of the token path (D172): the simulated lane map of a frame (`map_sim.make_map`), its batch tensors for the head, the store of the fixed maps
that the predict step reads, and the assignment labels of the live tokens.

    mp = make(token)                                   # the fixed map of a frame ('error' mode, seeded by the token): what the predict step and the evaluation see
    python -P -m lane_center.net.prep.map_store build --split val          # the store <runs>/map_store/<lane GT signature>_<VERSION>/<split>.pkl, once
    maps = load("val")                                 # token -> map (the predict step: it reads the store like the features, never the ground truth)
    tensors = batch_maps([maps[t] for t in tokens])    # map_pos, map_tan, map_frac, map_pidx, map_pfeat, map_adj, kmask, tmask, map_road (`jtoken.AMAP_INPUTS`)
    item = map_item(g, mp)                             # training: the map and what the labels need (piece_map, lane_pts, lane_piece)
    tgt, dust, w = assign_targets(pos, valid, items, K)    # the labels of the live tokens: the map pieces of the GT lane a token lies on

The map is what a lane-level navigation map delivers (`map_sim`: the pieces of the lane GT with their ids, relations and simulated errors); the correct
map piece of a GT piece is known by construction (`map_sim.piece_targets`). Labels follow the scorer (`qgraph_eval.assign_counts`): a token within
LANE_NEAR m of a GT lane point belongs to the map pieces of the GT pieces whose points lie within TIE m of that distance (none in the map: the dustbin); a
token farther than DUST_FAR m from every GT lane belongs to the dustbin (weight DUST_W); in between it carries no label. Tests: net/tests/test_lane_net.py"""
import argparse
import os
import pickle

import numpy as np
import torch

from lane_center.training import bflc_paths as BP
from lane_center.net.prep import map_sim as MS

VERSION = "m1"                                                              # bump by hand when the map or its writer changes
LANE_NEAR, DUST_FAR, TIE = 1.0, 2.0, 0.3                                    # m, as `qgraph_eval` (LANE_NEAR, DUST_FAR, its tie of shared points)
DUST_W = 0.3                                                                # the weight of a dustbin label (as the stage-0 assignment loss)
KEYS = ("map_pos", "map_tan", "map_frac", "map_pidx", "map_pfeat", "map_adj", "kmask", "tmask", "map_road")


def store_path(split):
    import GtGenerator
    return os.path.join(BP.RUNS, "map_store", f"{GtGenerator.lane_signature()}_{VERSION}", f"{split}.pkl")


def make(token):
    """the fixed map of a frame: `map_sim.make_map` in 'error' mode, seeded by the sample token (the evaluation's map)"""
    import GtGenerator
    return MS.make_map(GtGenerator.load_lane(token), "error", token=token)


def build(split):
    """the store of every frame of the split (the frames of the token data, VAL exactly data/splits.json['val']) -> its path; an existing store is kept"""
    from lane_center.net.prep import lane_tok_data as LT
    path = store_path(split)
    if os.path.exists(path):
        print(f"{path} exists: kept")
        return path
    td = LT.TokData(split, res=2.0, feats=False, tables=False)
    maps = {t: make(t) for t in td.tokens}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(dict(tokens=list(td.tokens), maps=maps, version=VERSION), f)
    os.replace(path + ".tmp", path)
    print(f"{path}: {len(maps)} maps")
    return path


def load(split):
    path = store_path(split)
    assert os.path.exists(path), f"no map store {path}: python -P -m lane_center.net.prep.map_store build --split {split}"
    with open(path, "rb") as f:
        return pickle.load(f)["maps"]


def batch_maps(mps):
    """the maps of a batch, padded to its largest piece and token counts -> dict of tensors (KEYS) and map_ids (the piece ids of every frame)"""
    B = len(mps)
    K = max(1, max(m["K"] for m in mps))
    T = max(1, max(len(m["pos"]) for m in mps))
    out = dict(map_pos=torch.zeros(B, T, 2), map_tan=torch.zeros(B, T, 2), map_frac=torch.zeros(B, T), map_pidx=-torch.ones(B, T, dtype=torch.long),
               map_pfeat=torch.zeros(B, K, 12), map_adj=torch.zeros(B, 5, K, K, dtype=torch.bool), kmask=torch.zeros(B, K, dtype=torch.bool),
               map_road=-torch.ones(B, K, dtype=torch.long))
    for i, m in enumerate(mps):
        t, k = len(m["pos"]), m["K"]
        out["map_pos"][i, :t], out["map_tan"][i, :t] = torch.from_numpy(m["pos"]), torch.from_numpy(m["tan"])
        out["map_frac"][i, :t], out["map_pidx"][i, :t] = torch.from_numpy(m["frac"]), torch.from_numpy(m["pidx"])
        out["map_pfeat"][i, :k], out["map_adj"][i, :, :k, :k], out["kmask"][i, :k] = torch.from_numpy(m["pfeat"]), torch.from_numpy(m["adj"]), True
        out["map_road"][i, :k] = torch.from_numpy(m["road"])
    out["tmask"] = out["map_pidx"] >= 0
    return out, [list(m["ids"]) for m in mps]


def map_item(g, mp):
    """training: the map of a frame with what its labels need: piece_map (the map pieces of every GT piece), lane_pts (P, 2) the GT lane points, lane_piece
    (P,) their GT piece"""
    pts = [np.asarray(p["pts"], float)[:, :2] for p in g["pieces"]]
    return dict(mp=mp, piece_map=MS.piece_targets(g, mp), lane_pts=np.concatenate(pts) if pts else np.zeros((0, 2)),
                lane_piece=np.concatenate([np.full(len(q), i) for i, q in enumerate(pts)]) if pts else np.zeros(0, int))


def assign_targets(pos, valid, items, K):
    """the labels of the tokens of a batch: pos (B, N, 2), valid (B, N) host arrays, items the `map_item`s, K the batch's padded piece count -> tgt (B, N, K)
    bool (the map pieces a token belongs to), dust (B, N) bool (its label is the dustbin), w (B, N) float32 (1, DUST_W, or 0 = no label)"""
    B, N = valid.shape
    tgt, dust, w = np.zeros((B, N, K), bool), np.zeros((B, N), bool), np.zeros((B, N), np.float32)
    for b, it in enumerate(items):
        v = np.flatnonzero(valid[b])
        if not len(v):
            continue
        if not len(it["lane_pts"]):
            dust[b, v], w[b, v] = True, DUST_W
            continue
        p, q = pos[b][v], it["lane_pts"]                                    # on whole arrays: a loop over the tokens took 0.2 s per training step
        dx, dy = p[:, None, 0] - q[None, :, 0], p[:, None, 1] - q[None, :, 1]
        d2 = dx * dx + dy * dy                                              # (n, P)
        dmin = np.sqrt(d2.min(1))
        far = v[dmin > DUST_FAR]
        dust[b, far], w[b, far] = True, DUST_W
        near = dmin <= LANE_NEAR
        n = v[near]
        t, j = np.nonzero(np.sqrt(d2[near]) <= dmin[near, None] + TIE)      # (near token, GT lane point at its nearest distance)
        hit = np.zeros((len(n), len(it["piece_map"])), bool)                # (near token, GT piece)
        hit[t, it["lane_piece"][j]] = True
        pmap = np.zeros((len(it["piece_map"]), K), bool)                    # (GT piece, map piece)
        for g, ks in enumerate(it["piece_map"]):
            pmap[g, ks] = True
        found = hit @ pmap
        tgt[b, n], w[b, n] = found, 1.0
        dust[b, n] = ~found.any(1)                                          # the GT piece is not in the map
    return tgt, dust, w


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("--split", choices=("train", "val"), required=True)
    a = ap.parse_args(argv)
    build(a.split)


if __name__ == "__main__":
    main()
