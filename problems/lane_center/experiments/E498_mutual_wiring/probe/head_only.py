"""E498, before the training: the target side alone, fitted on a stored network (E489.tracer_s0, everything else fixed) on TRAIN frames, then the delivered graph on VAL frames, CPU.
Two forms of what the target says about a link i -> j: `plain` p_in(i|j), and `best` p_in(i|j) / the largest of j's slots (none included): 1 for the target's best predecessor and for every
branch of an even merge, small beside a clearly better one. Two fits: `few` = the 324 new numbers of the shared pair score, `own` = besides a copy of the pair score's two projections.
A lower bound for a training (nothing below the wiring layer moves), and a comparison of the forms; a diagnostic, no record.    head_only.py <TRAIN frames> <VAL step> short
`head_only.txt` (both classes) and `head_only_short.txt` were made with the option's first code (commit 8f1c2de8 with `_direct`), whose `agree` took both classes; today's takes the short class,
so this script now makes the short rows only (`head_only_check.txt`), the fit is the same."""
import math, os, sys, time, types, warnings
import numpy as np, torch
warnings.filterwarnings("ignore"); torch.set_num_threads(2)
from lane_center.evaluation import adapter as AD, lane_predict as LPR, qgraph_eval as QE
from lane_center.net.loss import loss_jtoken as LJ
from lane_center.net.model import jtoken as JK, lane_net as LN, lane_readout as RO
from lane_center.net.prep import lane_live_data as LLD, qtargets as QT
from lane_center.training import bflc_paths as BP
nfit, step = int(sys.argv[1]), int(sys.argv[2]); rd = os.path.join(BP.RUNS, "E489.tracer_s0"); T0 = time.time()
net, ck = LN.LaneNet.from_checkpoint(os.path.join(rd, "model.pt"), "cpu", 512); net.eval(); H = net.head; dq = H.dq; seen, use = {}, dict(fit=None, form=None)
def pair_of(xn, wq, wk): q, k = (m(xn).view(*xn.shape[:2], 2, dq) for m in (wq, wk)); return torch.einsum("bicd,bjcd->bcij", q, k).float() / math.sqrt(dq), k
def target(f, xn, wb, logw, cand):
    s, k = pair_of(xn, f["wq"], f["wk"]); zt = (s + wb).transpose(-1, -2) + logw[:, None, None, :] + f["orig"](xn).float().permute(0, 2, 1)[:, :, None, :]
    return JK.wiring_logp(zt, torch.einsum("bjcd,cd->bcj", k, f["none_q"]).float() / math.sqrt(dq) + f["none_qb"][None, :, None], cand.transpose(-1, -2))
base_read = type(H).read_wiring
def read(self, x, wb, logw, cand):
    lo, xn, _ = base_read(self, x, wb, logw, cand); seen.update(xn=xn, wb=wb, logw=logw)
    if use["fit"] is None: return lo, xn, None
    li = target(use["fit"], xn, wb, logw, cand); li = li if "plain" in use["form"] else li - li.amax(-1, keepdim=True)
    return lo, xn, li[:, 0]                                                                                                # today's `agree` takes the short class alone
H.read_wiring = types.MethodType(read, H)
tr = LLD.LiveData("train", 0, ck["args"]["ident"]); rows = []
with torch.no_grad():
    for i in np.linspace(0, len(tr) - 1, nfit).astype(int):
        o = tr[int(i)]
        if "table" not in o: raise SystemExit("no table: " + str(sorted(o)))
        x = o["x"][None]; _, tk = net.tokens(x, P=net.pyramid(x), nms=False); out = H(LN.head_batch(tk, None)); b = net.labelled(tk, [o["table"]], [o["token"]], [o.get("row", 0)])
        b = b[0] if isinstance(b, tuple) else b
        rows.append(dict(xn=seen["xn"], wb=seen["wb"].half(), logw=seen["logw"], cand=out["cand"], G=(b["y"] > 0)[:, None] & out["cand"], valid=out["valid"]))
print("fit frames", len(rows), "%.0f s" % (time.time() - T0), flush=True)
def fit(own, start=None, steps=160):
    f = dict(wq=start["wq"], wk=start["wk"], orig=start["orig"], none_q=start["none_q"], none_qb=start["none_qb"]) if start else None
    if f is None:
        o = torch.nn.Linear(H.wq.in_features, 2); torch.nn.init.zeros_(o.weight); torch.nn.init.zeros_(o.bias)
        f = dict(wq=H.wq, wk=H.wk, orig=o, none_q=torch.nn.Parameter(H.none_k.detach().clone()), none_qb=torch.nn.Parameter(H.none_b.detach().clone()))
    if own:
        for n in ("wq", "wk"): m = torch.nn.Linear(*f[n].weight.shape[::-1], bias=f[n].bias is not None); m.load_state_dict(f[n].state_dict()); f[n] = m
    ps = list(f["orig"].parameters()) + [f["none_q"], f["none_qb"]] + ([p for n in ("wq", "wk") for p in f[n].parameters()] if own else [])
    opt = torch.optim.Adam(ps, lr=3e-3 if own else 2e-2); g = np.random.default_rng(0); log = []
    for s in range(steps):
        L = 0
        for i in g.integers(0, len(rows), 6):
            r = rows[i]; li = target(f, r["xn"], r["wb"].float(), r["logw"], r["cand"]); cols = r["cand"].any(-2) & r["valid"][:, None]
            L = L + sum(LJ._frame_mean(LJ._target_nll(li[:, c], r["G"][:, c], .25), cols[:, c]) for c in range(2)) / 6
        opt.zero_grad(); L.backward(); opt.step(); log.append(float(L))
        for q in opt.param_groups: q["lr"] *= .985
    print("own" if own else "few", "loss %.3f -> %.3f" % (np.mean(log[:8]), np.mean(log[-20:])), "%.0f s" % (time.time() - T0), flush=True); return f
few = fit(False); own = fit(True, few)
ENDS = dict(sigma=0.01, flag=0.5, t_short=0.3, t_long=0.2, keep=0.6)                       # E490's open-end layer, its settings (rows *_ends: question 2)
V = LPR.live_data("val", 0, ck["args"]["ident"]); fr = {f.token: f for f in AD.frames_of("val", AD.gt_splits(rd))}; D = RO.D115
ways = dict(base=(None, None), few_short_plain=(few, "short plain"), few_short_best=(few, "short best"), own_short_best=(own, "short best"), base_ends=(None, None), few_short_plain_ends=(few, "short plain")); P = {k: [] for k in list(ways) + ["base_0.4", "base_0.5"]}; F = []
with torch.no_grad():
    for i in range(0, len(V), step):
        o = V[i]; x = o["x"][None]; _, tk = net.tokens(x, P=net.pyramid(x)); hb = LN.head_batch(tk, None); F.append(fr[o["token"]])
        for k, (f, form) in ways.items():
            use.update(fit=f, form=form); H.ends = ENDS if k.endswith("_ends") else None; out = H(hb); tn = LLD.host_tokens(net.delivered(tk, out)); t = LLD.tokens_np(tn, 0)
            rec = RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[t]))[0]; P[k].append(RO.graph(t, rec, t["valid"], D))
            if k == "base":
                for th in (.4, .5): P["base_%.1f" % th].append(RO.graph(t, rec, t["valid"], D._replace(link_thr=th)))
        if i // step % 40 == 0: print(i, "%.0f s" % (time.time() - T0), flush=True)
with QT.lattice(AD.LATTICE):
    for k, p in P.items():
        g = QE.score_frames(p, F, records=True, lean=True)[0]["graph"]; print("%-20s" % k, len(F), {n: round(float(g[n]), 4) for n in ("topo_F1", "junction_F1", "junction_P", "junction_R", "lanes_found", "vert100_dp") if n in g}, flush=True)
print("%.0f s" % (time.time() - T0))
