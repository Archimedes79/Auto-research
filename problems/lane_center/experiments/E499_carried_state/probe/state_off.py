"""whose gain is it: E499's reads on trained networks, no training, VAL, a diagnostic. The same frames through the control and through a run with the carried state: as it is (`state`), built without the
car's motion (`still`), of a frame of another scene (`other`), none (`empty`: what a restart costs). Decoded by the champion's rule, scored by the problem's scorer, the differences with the paired scene
bootstrap, over all frames and by the state's age (keyframes since the scene's start); besides the share of GT nodes with a valid token near (the label step's rule).
    python -P state_off.py <run> [--control E489.tracer_s0] [--step 1] [--dev cuda] [--out x.json] [--same]        --same: a stand-in with an untrained entrance: every row must be the control's
    ... --rows control,empty,look,filled,state --pairs look-control,look-empty,filled-state        other reads, other pairs (the control reads its own state where it has one):
        look      a start: no past, the present frame stands in the state as ONE look (weight 0.1), as the second frame of a parked car has it
        parked    the same with the weight 1, as after a long stop
        filled    the state as it is; the places without a past (W <= W_MIN: the strip that came into the window) read as `look`; with an empty state it is `look`
        control empty        the control with an empty state"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.model import lane_net as LN
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import carried as CR
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import lane_tokcache as LC
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

NAMES = ("control", "state", "still", "other", "empty")
PAIRS = "state-control,state-still,state-other,state-empty"
READS = NAMES + ("look", "parked", "filled", "control empty")
KEYS = ("topo_F1", "topo_P", "topo_R", "junction_F1", "lanes_found", "F1@1.0")


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--control", default="E489.tracer_s0")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--out")
    ap.add_argument("--same", action="store_true")
    ap.add_argument("--rows", default=",".join(NAMES))
    ap.add_argument("--pairs", default=PAIRS)
    a = ap.parse_args()
    names, pairs = a.rows.split(","), [p.split("-") for p in a.pairs.split(",")]
    assert set(names) <= set(READS) and {k for p in pairs for k in p} <= set(names), (names, pairs)
    t0 = time.time()
    torch.set_num_threads(3)
    (net, ck), (ctl, _) = (LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, r, "model.pt"), a.dev, 512) for r in (a.run, a.control))
    V = LLD.LiveData("val", 0, ck["args"]["ident"], carried=net.b.carried)
    n = len(V)
    P = CR._poses(V.tokens, json.load(open(os.path.join(BP.ROOT, "data", "splits.json")))["scenes"]["val"])
    age = [sum(q[1] == p[1] and q[2] < p[2] for q in P) for p in P]
    far = [next(j % n for j in range(i + n // 2, i + 2 * n) if P[j % n][1] != P[i][1] and age[j % n] >= 6) for i in range(n)]
    fr = {f.token: f for f in AD.frames_of("val", AD.gt_splits(os.path.join(BP.RUNS, a.control)))}
    pred, cov, F, A = {k: [] for k in names}, {k: [0, 0] for k in names}, [], []
    assert ctl.b.carried in (False, None, net.b.carried), "the control reads another state"

    def run(k, m, x, table):
        x = x[None].to(a.dev)
        _, tk = m.tokens(x, P=m.pyramid(x))
        out = m.head(LN.head_batch(tk, None))
        t = LLD.tokens_np(LLD.host_tokens(m.delivered(tk, out)), 0)
        pred[k].append(RO.graph(t, RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[t]))[0], t["valid"], RO.D115))
        near = LC.near_matrix(t["pos"], t["dirv"], t["valid"], table["pos"], table["dirv"])[0]
        cov[k][0] += int(near.any(0).sum())
        cov[k][1] += near.shape[1]

    def one_look(own, times=1):
        """the read of a state that has seen the present frame `times` times and nothing else, unmoved"""
        return CR.read(torch.cat([CR.at_1m(own), torch.ones(1, CR.N, CR.N)]) * times)

    def filled(own, packed):
        s = CR.unpack(packed.float())
        return torch.where(s[CR.C:] <= CR.W_MIN * (1.0 - CR.KEEP), one_look(own), s)

    def inputs(i, x, r):
        """the row's input behind the present frame's features, made when it is asked for"""
        own, none = x[:CR.C], torch.zeros_like(x[CR.C:])
        with_ = lambda p: torch.cat([own, p.to(x)])  # noqa: E731
        ctl_x = lambda p: with_(p) if ctl.b.carried else own  # noqa: E731
        return {"control": lambda: ctl_x(x[CR.C:]), "control empty": lambda: ctl_x(none), "state": lambda: x, "still": lambda: with_(CR.pack(r)), "other": lambda: with_(V[far[i]]["x"][CR.C:]),
                "empty": lambda: with_(none), "look": lambda: with_(CR.pack(one_look(own))), "parked": lambda: with_(CR.pack(one_look(own, round(1.0 / (1.0 - CR.KEEP))))),
                "filled": lambda: with_(CR.pack(filled(own, x[CR.C:])))}

    with torch.no_grad():                                                    # the recursion with a car that never moves: its reads are `still`
        for i, r in CR.recursion([(np.eye(4), p[1], p[2]) for p in P], lambda i: CR.at_1m(V[i]["x"][:CR.C])):
            if i % a.step:
                continue
            o = V[i]
            x, table = o["x"], o["table"]
            F.append(fr[V.tokens[i]])
            A.append(age[i])
            make = inputs(i, x, r)
            for k in names:
                run(k, ctl if k.startswith("control") else net, make[k](), table)
            if len(F) % 100 == 0:
                print(len(F), f"frames {time.time() - t0:.0f} s", flush=True)
    A, res = np.array(A), {}
    with QT.lattice(AD.LATTICE):
        for name, m in (("all", A >= 0), ("age 0-1", A < 2), ("age 2-5", (A >= 2) & (A < 6)), ("age 6+", A >= 6)):
            if not m.any():
                continue
            G, rec = [f for f, u in zip(F, m) if u], {}
            for k in names:
                out, rec[k] = QE.score_frames([p for p, u in zip(pred[k], m) if u], G, records=True, lean=True)
                res[f"{name}/{k}"] = {q: round(float(out["graph"][q]), 4) for q in KEYS if q in out["graph"]}
                print(f"{name:<8} {k:<8}", len(G), res[f"{name}/{k}"], flush=True)
            if len({f.scene for f in G}) < 3:
                continue
            for u, v in pairs:
                d = QE.paired(rec[u], rec[v], G)
                res[f"{name}/{u}-{v}"] = {q: d[q] for q in ("topo_F1", "junction_F1") if q in d}
                print(f"{name:<8} {u} - {v}", res[f"{name}/{u}-{v}"], flush=True)
    res["nodes with a token"] = {k: round(c[0] / max(c[1], 1), 4) for k, c in cov.items()}
    print("GT nodes with a valid token near:", res["nodes with a token"])
    if a.same:
        assert all(res["all/control"] == res[f"all/{k}"] for k in names) and len(set(res["nodes with a token"].values())) == 1
        print("the stand-in reads as the control in every row")
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, default=lambda v: [float(w) for w in np.ravel(v)])
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
