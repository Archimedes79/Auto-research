"""which of the fixed clean-up steps at the output does a trained network still need? Its lanes on VAL as they would be delivered (with E490's open-end cut) and with one of the steps left out, or all:
  close   the close-token step before the head (`qthin.soft_nms`, dir14)
  snap    the move of the nodes onto the network's own pixel map and the direction from the links (`qsnap`, output_snap map)
  skip    the skip-link layer, gap the gap-closing layer (`skipgap`)         ends    the open-end cut
Numbers of the problem's scorer, and the sway of `sway.py`. CPU; a diagnostic, no verdict (the network was trained with or without a step as its recipe says; one that is left out here was never missed in
the training, so a loss says that the step works, and no loss that it can go).
    python without.py E499.carried_s0 [--step 6] [--out x.json]
--split train (the frames the network was trained on, unturned; only the sway and the misses of the nodes): is the sway there as well, that is, can a loss reach it?"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch

from sway import SHOWN, by_angle, put_right, sway

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import jtoken_eval as JE
from lane_center.evaluation import lane_predict as LPR
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.model import jtoken as JK
from lane_center.net.model import lane_net as LN
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import carried as CR
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

STEPS = ("close", "snap", "skip", "gap", "ends")
FORMS = dict({"all": ()}, **{f"without {s}": (s,) for s in STEPS}, none=STEPS)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--split", choices=("val", "train"), default="val")
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--forms", nargs="+", default=list(FORMS))
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    path = os.path.join(BP.RUNS, a.run)
    net, ck = LN.LaneNet.from_checkpoint(os.path.join(path, "model.pt"), a.dev, 512)
    ends = JK.DELIVER_LAYERS["skipgapends"]["open_ends"]
    skip, gap, snap = net.head.skip, net.head.gap, net.out_snap
    assert skip and gap and snap, "the network delivers with the steps that are left out here"
    V = LPR.live_data(a.split, 0, ck["args"]["ident"], carried=net.b.carried)
    fr = {f.token: f for f in (AD.frames_of("val", AD.gt_splits(path)) if a.split == "val" else JE.frames_of("train", V))}
    P, F = {k: [] for k in a.forms}, []
    with torch.no_grad():
        for i in range(0, len(V), a.step):
            o = V[i]
            F.append(fr[o["token"]])
            x = (o["x"] if net.b.carried else o["x"][:CR.C])[None].to(a.dev)
            net.out_snap = snap                                              # `tokens` makes the move, `delivered` uses it
            pyr = net.pyramid(x)
            tks = {n: net.tokens(x, P=pyr, nms=n)[1] for n in (True, False)}
            for k in a.forms:
                off = FORMS[k]
                tk = tks["close" not in off]
                net.head.skip, net.head.gap, net.head.ends, net.out_snap = (None if s in off else v for s, v in (("skip", skip), ("gap", gap), ("ends", ends), ("snap", snap)))
                out = net.head(LN.head_batch(tk, None))
                t = LLD.tokens_np(LLD.host_tokens(net.delivered(tk, out)), 0)
                P[k].append(RO.graph(t, RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[t]))[0], t["valid"], RO.D115))
    print(f"{a.run}: {len(F)} frames, networks done {time.time() - t0:.0f} s", flush=True)
    res = {}
    with QT.lattice(AD.LATTICE):
        for k, p in P.items():
            c = sum(by_angle(q, f.gt) for q, f in zip(p, F))
            off = np.concatenate([put_right(q, f.gt, 1, 0)[1] for q, f in zip(p, F)])
            misses = {w: [round(float(v), 3) for v in np.percentile(off[:, n], (50, 80, 95))] for n, w in enumerate(("nodes_across_m", "nodes_angle_deg"))}
            if a.split == "train":
                res[k] = dict(sway(c, len(F)), **misses)
                print(f"{k:<14}", res[k], f"{time.time() - t0:.0f} s", flush=True)
                continue
            g = QE.score_frames(p, F, lean=True)["graph"]
            res[k] = dict({q: round(float(g[q]), 4) for q in SHOWN + ("topo_P", "topo_R", "junction_P", "junction_R")}, **sway(c, len(F)))
            print(f"{k:<14}", {q: res[k][q] for q in ("topo_F1", "junction_F1", "junction_P", "junction_R", "F1@0.5", "dup_frac", "vert100_dp", "heading_err_deg", "sway_deg", "matched_m_a_frame")}, f"{time.time() - t0:.0f} s", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
