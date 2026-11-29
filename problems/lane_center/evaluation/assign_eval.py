"""assign_eval (D172): how well a run assigns its delivered nodes to the pieces of the map, on VAL, from its stored live dump. A diagnostic beside the run's
record (the evaluation step reports the graph numbers; these numbers are not in result.json).

    python -P -m lane_center.evaluation.assign_eval <run> [--geometric]      (with the module path: README.md)

The nodes are written as the evaluation writes them (the run's decode, `lane_readout`); a node's map distribution is the one its token got in the dump
(`assign`, written by the predict step of a head with `amap`). --geometric scores instead the geometric assigner alone (`qassign.Assigner` as it starts:
distance and heading to the map's shape points after the soft registration, no learned term) on the delivered nodes, for any run: the baseline. The map of a
frame is the map store's (`net/prep/map_store.py`, 'error' mode: 1 - 2 m shift, ~1 deg yaw, thinned shape, 5 % of the pieces dropped). The numbers are
`qgraph_eval.assign_numbers` against the lane GT: lane_acc (e-weighted share of the nodes within 1 m of a GT lane whose most probable map piece is a piece of
that lane), dust_P / dust_R (nodes farther than 2 m from every lane or on a piece the map lacks), purity. Writes <runs>/<run>/assign_eval[_geometric].json;
reads the lane GT (an evaluation, never a step of a run)."""
import argparse
import json
import os
import pickle

import numpy as np
import torch

from lane_center.training import bflc_paths as BP
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.model import lane_readout as RO
from lane_center.net.model import qassign as QA
from lane_center.net.prep import map_store as MST


def geometric(mp, pos, dirv):
    """the starting assigner (no learned term: zero node features) on one frame's nodes -> P (n, K + 1)"""
    maps, _ = MST.batch_maps([mp])
    torch.manual_seed(0)
    enc_m, asg = QA.MapEncoder(), QA.Assigner()
    with torch.no_grad():
        enc = enc_m(*(maps[k] for k in ("map_pos", "map_tan", "map_frac", "map_pidx", "map_pfeat", "map_adj", "kmask", "tmask")))
        p, d = torch.as_tensor(pos, dtype=torch.float32)[None], torch.as_tensor(dirv, dtype=torch.float32)[None]
        A = asg(torch.zeros(1, len(pos), asg.d), p, d, torch.ones(1, len(pos)), torch.ones(1, len(pos), dtype=torch.bool), maps, enc)
    return A["P_piece"][0].numpy()


def evaluate(run, geo=False, runs=BP.RUNS):
    cfg = json.load(open(os.path.join(runs, run, "config.json"), encoding="utf-8"))
    D = RO.Decode(**cfg["decode"])
    frames_d = pickle.load(open(os.path.join(runs, run, "token_val_live.pkl"), "rb"))["frames"]
    frames = QE.val_frames()
    assert [f["token"] for f in frames_d] == [f.token for f in frames], "the dump's frames are not the VAL frames, in order"
    assert geo or "assign" in frames_d[0], f"{run}: its dump holds no assignment (a head without amap): use --geometric"
    store = MST.load("val")
    recs = []
    for f, fr in zip(frames_d, frames):
        t = f["tokens_np"]
        dec = RO.decode_variant(f, np.asarray(t["valid"], bool), D.link_thr, D.keep_thr, D.none_gate, D.link_thr_long)
        pred = RO.frame_prediction(t, dec, "rec", D.keep_thr)
        keep = np.flatnonzero(np.asarray(dec["keep"], bool))
        mp = store[f["token"]]
        if geo:
            P = geometric(mp, np.asarray(t["pos"])[keep], np.asarray(t["dirv"])[keep])
        else:
            assert list(f["assign"]["map_ids"]) == list(mp["ids"]), f"frame {f['token']}: the dump's map is not the store's"
            P = np.asarray(f["assign"]["P"], float)[keep]
        pred["assign"] = dict(P=P, map_ids=list(mp["ids"]), road=None, road_ids=[])
        c = QE.assign_counts(pred, fr.lane())
        if c is not None:
            recs.append(c)
    out = dict(run=run, geometric=geo, frames=len(recs), **QE.assign_numbers(QE.pool_counts(recs)))
    with open(os.path.join(runs, run, f"assign_eval{'_geometric' if geo else ''}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--geometric", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(evaluate(a.run, a.geometric), indent=1))


if __name__ == "__main__":
    main()
