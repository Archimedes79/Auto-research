"""what the broken directions cost: a network's lane graph on VAL as it is, and with the direction of a reference network in every 2 m cell where the two point more than 90 deg apart (all the rest is
its own: positions, scores, features, wiring). A run whose directions are whole must read the same with it. No training; the head was trained beside the broken directions, so this is an estimate, not
what a training without the break would give.
    python -P repaired.py E501.one_s0:E499.carried_s0 E498.mutual_s0:E489.tracer_s0 [--step 1] [--dev cuda] [--out x.json]"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import jtoken_eval as JE
from lane_center.evaluation import lane_predict as LPR
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.model import lane_net as LN
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import carried as CR
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

ENDS = dict(sigma=0.01, flag=0.5, t_short=0.3, t_long=0.2, keep=0.6)             # E490's open-end layer
SHOWN = ("topo_F1", "topo_R", "topo_P", "junction_F1", "junction_P", "junction_R", "lanes_found", "F1@0.5", "F1@1.0", "heading_err_deg")


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="<run>:<reference run>")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(3)
    pairs = [p.split(":") for p in a.pairs]
    nets = {r: LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, r, "model.pt"), a.dev, 512) for r in sorted({r for p in pairs for r in p})}
    states = {n.b.carried for n, _ in nets.values() if n.b.carried}
    V = LPR.live_data("val", 0, next(iter(nets.values()))[1]["args"]["ident"], carried=next(iter(states), False))
    fr = {f.token: f for f in AD.frames_of("val", AD.gt_splits(os.path.join(BP.RUNS, pairs[0][0])))}
    forms = [(r, fix, ends) for r, _ in pairs for fix in (False, True) for ends in (None, ENDS)]
    name = lambda r, fix, ends: r + (" repaired" if fix else "") + (" + ends" if ends else "")  # noqa: E731
    P, F, moved = {name(*f): [] for f in forms}, [], {r: [] for r, _ in pairs}
    with torch.no_grad():
        for i in range(0, len(V), a.step):
            o = V[i]
            F.append(fr[o["token"]])
            x = {r: (o["x"] if net.b.carried else o["x"][:CR.C])[None].to(a.dev) for r, (net, _) in nets.items()}
            pyr = {r: net.pyramid(x[r]) for r, (net, _) in nets.items()}
            own = {r: net.tokens(x[r], P=pyr[r])[0]["dir_raw"] for r, (net, _) in nets.items()}
            for r, ref in pairs:
                net = nets[r][0]
                wrong = (own[r] * own[ref]).sum(1, keepdim=True) < 0
                moved[r].append(float((wrong[:, 0] & (net.tokens(x[r], P=pyr[r])[0]["e"].sigmoid() > 0.3)).float().sum()))
                for fix in (False, True):
                    stage = net.b.node_stage
                    if fix:
                        net.b.node_stage = lambda p: dict(stage(p), dir_raw=torch.where(wrong, own[ref], own[r]))   # noqa: B023
                    _, tk = net.tokens(x[r], P=pyr[r])
                    if fix:
                        del net.b.node_stage                                             # the class's method again
                    hb = LN.head_batch(tk, None)
                    for ends in (None, ENDS):
                        net.head.ends = ends
                        out = net.head(hb)
                        t = LLD.tokens_np(LLD.host_tokens(net.delivered(tk, out)), 0)
                        P[name(r, fix, ends)].append(RO.graph(t, RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[t]))[0], t["valid"], RO.D115))
            if len(F) % 200 == 0:
                print(len(F), f"frames {time.time() - t0:.0f} s", flush=True)
    res, rec = {r: dict(cells_changed_a_frame=round(float(np.mean(v)), 2)) for r, v in moved.items()}, {}
    print(res, flush=True)
    with QT.lattice(AD.LATTICE):
        for k, p in P.items():
            out, rec[k] = QE.score_frames(p, F, records=True, lean=True)
            res[k] = {q: round(float(out["graph"][q]), 4) for q in SHOWN if q in out["graph"]}
            print(f"{k:<36}", len(F), res[k], f"{time.time() - t0:.0f} s", flush=True)
        for r, _ in pairs:
            for ends in (None, ENDS):
                u, v = name(r, True, ends), name(r, False, ends)
                d = dict(QE.paired(rec[u], rec[v], F), **JE.paired_junction(rec[u], rec[v], F))
                res[f"{u} - {v}"] = {q: {w: round(float(d[q][w]), 4) for w in ("diff", "lo", "hi")} for q in ("topo_F1", "junction_F1") if q in d}
                print(f"{u} - {v}:", res[f"{u} - {v}"], flush=True)
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
