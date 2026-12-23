"""E499's mechanism reads on trained networks, no training, VAL, a diagnostic (the card's (a) and (b)): the same frames through a run with the carried state as it is (`state`), with an empty one (`empty`: what a
restart of the system costs) and with the state of a frame of another scene (`other`), and through the control; decoded by the champion's rule, scored by the problem's scorer; besides by the age of the state
(keyframes since the scene's start: 0-1, 2-5, 6 and more), where the control is read on the same frames.
    python -P state_off.py <run> [--control E489.tracer_s0] [--step 1] [--dev cuda] [--out x.json]        `--selftest`: the control itself with an untrained entrance: all rows must be the same"""
import argparse, json, os, time, warnings
import numpy as np, torch
warnings.filterwarnings("ignore")
from lane_center.evaluation import adapter as AD, lane_predict as LPR, qgraph_eval as QE
from lane_center.net.model import lane_net as LN, lane_readout as RO, pyramid as PY
from lane_center.net.prep import carried as CR, lane_live_data as LLD, qtargets as QT
from lane_center.training import bflc_paths as BP
ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--control", default="E489.tracer_s0"); ap.add_argument("--step", type=int, default=1); ap.add_argument("--dev", default="cpu")
ap.add_argument("--out"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args(); T0 = time.time(); torch.set_num_threads(3)
load = lambda r: LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, r, "model.pt"), a.dev, 512)  # noqa: E731
(net, ck), (ctl, _) = load(a.run), load(a.control)
if a.selftest:
    net.b.pyr.past = torch.nn.Conv2d(PY.PAST, net.b.pyr.w, 3, 1, 1).to(a.dev); [torch.nn.init.zeros_(p) for p in net.b.pyr.past.parameters()]
assert net.b.pyr.past is not None, f"{a.run} reads no carried state"
V = LPR.live_data("val", 0, ck["args"]["ident"], carried=True if a.selftest else ck["b_args"]["carried"])
scenes = json.load(open(os.path.join(BP.ROOT, "data", "splits.json")))["scenes"]["val"]; P = CR._poses(V.tokens, scenes); sc = [p[1] for p in P]; when = [p[2] for p in P]; N = len(V)
age = [sum(s == sc[i] and t < when[i] for s, t in zip(sc, when)) for i in range(N)]
far = [next(j % N for j in range(i + N // 2, i + 2 * N) if sc[j % N] != sc[i] and age[j % N] >= 6) for i in range(N)]
fr = {f.token: f for f in AD.frames_of("val", AD.gt_splits(os.path.join(BP.RUNS, a.control)))}; pred, F, A = {k: [] for k in ("control", "state", "empty", "other")}, [], []
def run(n, x):
    x = x[None].to(a.dev); _, tk = n.tokens(x, P=n.pyramid(x)); out = n.head(LN.head_batch(tk, None)); t = LLD.tokens_np(LLD.host_tokens(n.delivered(tk, out)), 0)
    return RO.graph(t, RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[t]))[0], t["valid"], RO.D115)
with torch.no_grad():
    for i in range(0, N, a.step):
        x = V[i]["x"]; c = x.shape[0] - CR.PACKED; F.append(fr[V.tokens[i]]); A.append(age[i])
        pred["control"].append(run(ctl, x[:c])); pred["state"].append(run(net, x)); pred["empty"].append(run(net, torch.cat([x[:c], torch.zeros_like(x[c:])]))); pred["other"].append(run(net, torch.cat([x[:c], V[far[i]]["x"][c:]])))
        if len(F) % 100 == 0: print(len(F), "frames %.0f s" % (time.time() - T0), flush=True)
A, res = np.array(A), {}
with QT.lattice(AD.LATTICE):
    for name, m in (("all", A >= 0), ("age 0-1", A < 2), ("age 2-5", (A >= 2) & (A < 6)), ("age 6+", A >= 6)):
        for k in pred:
            if (name != "all" and k in ("empty", "other")) or not m.any(): continue
            g = QE.score_frames([p for p, u in zip(pred[k], m) if u], [f for f, u in zip(F, m) if u], records=True, lean=True)[0]["graph"]
            res[f"{name}/{k}"] = {n: round(float(g[n]), 4) for n in ("topo_F1", "junction_F1", "lanes_found", "F1@1.0", "dup_frac") if n in g}; print("%-8s %-8s" % (name, k), int(m.sum()), res[f"{name}/{k}"], flush=True)
if a.selftest:
    assert res["all/control"] == res["all/state"] == res["all/empty"] == res["all/other"]; print("selftest ok")
if a.out: json.dump(res, open(a.out, "w"), indent=1)
print("%.0f s" % (time.time() - T0))
