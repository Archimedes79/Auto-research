"""E497 M0, the forward-only mechanism test (the card's note says what it measures and the GO criteria, written before this script): no training, VAL, the stored weights of
E479.a_s0 and E479.a_s1 (the criteria) and E495.pull_s0 (a diagnostic: what its own pulled net does), three variants of where the move onto the lane centre sits:
  none   the stored base v2: the move only at delivery (the tokens' own `pos` / `dirv` are the unmoved ones; `snap_pos` / `snap_dirv` are what delivery would use)
  merge  E495's move: every cell's node moved before the merge (`net.pull = net.b.pull = the output snap's settings`, as E495's `deliv.py` did)
  pick   this card's: `tokens` keeps its `pos` / `dirv` as `pos_raw` / `dirv_raw` and makes `snap_pos` / `snap_dirv` the tokens' `pos` / `dirv` (a wrapper of `LaneNet.tokens`)
It runs from the checkout of `lane/pull-train` (it needs `QGraph.pull` and `qsnap.snap_grid`, which `lane/pull-pick` does not hold):
    cd <repo>/.claude/worktrees/pull-train/autoresearch && python3 -m research py lane_center <path of this file> --out <dir> [--max 40] [--no-scores]
Per variant: the close-token step OFF (the training's definition: `tokens(nms=False)`) and ON (the delivery's, `tokens()`): n_valid a frame, nn_min (the trainer's function, the minimum
over a batch of 8, the mean over the full batches), and with the step OFF the coverage of the GT nodes by the tokens as the trainer logs it (`labelled`: sum n_gt_assigned / sum n_gt),
on the variant's own tokens (`gt_cov`, what the trainer would log in that arm) and on the unmoved ones (`gt_cov_raw`), plus the lateral distance of the valid tokens to the GT centre line
(across the line, tokens within 3 m of it; the median and the mean). With scores: the delivered graphs of 873 frames scored as `deliv.py` did (a diagnostic, no criterion).
Self-checks, printed as PROBE ERROR (exit 1, the JSON is still written): `none` delivers what is stored (nodes a frame within 2 % on 8 frames); `merge` and `pick` move the valid tokens by more than 0.1 m on average and `merge` has fewer valid
tokens than `none` (the size of the loss is information, E495's own timing was -11.1 % on TRAIN in training steps); `pick`'s valid / cell / existence are those of `none` from the same call (by construction, asserted)."""
import argparse
import json
import os
import pickle
import time
import types

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--runs", nargs="+", default=["E479.a_s0", "E479.a_s1", "E495.pull_s0"])
ap.add_argument("--max", type=int, default=0, help="the first N VAL frames only (a trial); 0 = all 873")
ap.add_argument("--no-scores", action="store_true")
ap.add_argument("--device", default="cuda", help="cuda (the real run, about 2 GB); cpu only for a trial of the script on a few frames (--max 4 --bs-stat 2 --no-scores)")
ap.add_argument("--bs-stat", type=int, default=8, help="the trainer's batch of 8; smaller only for a trial")
A = ap.parse_args()
assert A.device == "cpu" or torch.cuda.is_available(), "the GPU (about 2 GB): M0 is a GPU job"
torch.set_num_threads(2)

from lane_center.evaluation import jtoken_eval as JE, lane_dump as DU, qgraph_eval as QE  # noqa: E402
from lane_center.net.model import lane_net as LN, lane_readout as RO, qsnap as QS  # noqa: E402
from lane_center.net.prep import lane_live_data as LLD  # noqa: E402
from lane_center.training import bflc_paths as BP  # noqa: E402
from lane_center.training.train import jlive_train as JT  # noqa: E402

BS_STAT, BS_GRAPH = A.bs_stat, 4
T0 = time.time()
import subprocess
HEAD = subprocess.run(["git", "-C", os.path.dirname(LN.__file__), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"code: {LN.__file__} (checkout HEAD {HEAD}); RESEARCH_REPO={os.environ.get('RESEARCH_REPO')!r} (set by `research py` for its child: the checkout it was started from)", flush=True)
os.makedirs(A.out, exist_ok=True)
_snap_grid = QS.snap_grid


def snap_grid_keep(no, centre1, cfg):                                                     # the pre-move positions of every cell: what the merge's tokens would have had unmoved
    out = _snap_grid(no, centre1, cfg)
    out["pos_pre"], out["dir_pre"] = no["pos"], no["dir_raw"]
    return out


QS.snap_grid = snap_grid_keep


def gather(t, cell):                                                                      # (B, C, H, W) maps at the tokens' cells -> (B, K, C)
    return t.flatten(2).gather(2, cell.long()[:, None, :].expand(-1, t.shape[1], -1)).transpose(1, 2)


def pick_of(tk0):
    """the pick variant: the delivery's own move (`snap_pos` / `snap_dirv`, computed from the unmoved tokens inside `tokens`) becomes the tokens' position and direction"""
    return dict(tk0, pos=tk0["snap_pos"], dirv=tk0["snap_dirv"], pos_raw=tk0["pos"], dirv_raw=tk0["dirv"])


def tokens_of(net, variant, x, nms):
    """-> (tk, raw): the variant's tokens and the unmoved (pos, dirv) of the same tokens"""
    if variant == "pick":
        tk0 = net.tokens_orig(x, nms=nms)[1]
        tk = pick_of(tk0)
        for k in ("valid", "cell", "e_p"):                                                 # by construction: the move is the last step; asserted all the same
            assert torch.equal(tk[k], tk0[k]), k
        return tk, (tk0["pos"], tk0["dirv"])
    no, tk = net.tokens_orig(x, nms=nms)
    if net.pull is not None:                                                              # merge / own: the pre-move positions at the surviving tokens' cells
        u = gather(no["dir_pre"], tk["cell"])
        return tk, (gather(no["pos_pre"], tk["cell"]), u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    return tk, (tk["pos"], tk["dirv"])


def lateral(pos, valid, lines, keep_m=3.0):
    """across-the-line distance of the valid tokens to the GT centre lines of their frame (the nearest 0.5 m point's tangent), tokens within `keep_m` of a line only"""
    out = []
    for f in range(pos.shape[0]):
        p = pos[f][valid[f]].double().cpu().numpy()
        g, t = lines[f]
        if len(p) == 0 or len(g) == 0:
            continue
        d2 = ((p[:, None, :] - g[None]) ** 2).sum(-1)
        j = d2.argmin(1)
        near = np.sqrt(d2[np.arange(len(p)), j]) <= keep_m
        r = p - g[j]
        n = np.stack([-t[j, 1], t[j, 0]], -1)
        out.append(np.abs((r * n).sum(-1))[near])
    return np.concatenate(out) if out else np.zeros(0)


def stats(net, variant, data, idx, nms, labels):
    """the numbers of one variant over the frames idx in batches of 8"""
    shift = []
    n_valid, nnm, nnm_raw, lat, lat_raw, cov = [], [], [], [], [], {"own": [0, 0], "raw": [0, 0], "snap": [0, 0]}
    overflow = 0
    for c in range(0, len(idx), BS_STAT):
        ii = idx[c:c + BS_STAT]
        b = LLD.collate([data[int(i)] for i in ii])
        with torch.no_grad():
            tk, (pr, dr) = tokens_of(net, variant, b["x"].to(A.device), nms)
        n_valid += tk["valid"].sum(1).tolist()
        if len(ii) == BS_STAT:                                                              # the trainer's number: the minimum over a full batch
            nnm.append(JT.nn_min(tk["pos"], tk["valid"]))
            nnm_raw.append(JT.nn_min(pr, tk["valid"]))
        shift.append(float(((tk["pos"] - pr).norm(dim=-1) * tk["valid"]).sum() / tk["valid"].sum().clamp_min(1)))
        lat.append(lateral(tk["pos"], tk["valid"], b["lines"]))
        lat_raw.append(lateral(pr, tk["valid"], b["lines"]))
        if labels:
            views = dict(own=(tk["pos"], tk["dirv"]), raw=(pr, dr))
            if variant == "none":
                views["snap"] = (tk["snap_pos"], tk["snap_dirv"])                         # what the delivery's move would give the coverage (a reference)
            for name, (p, d) in views.items():
                try:
                    with torch.no_grad():
                        lb = net.labelled(dict(tk, pos=p, dirv=d), b["table"], b["token"], b["row"], gate=False, groups=False)
                    cov[name][0] += sum(float(x["n_gt_assigned"]) for x in lb["lab"])
                    cov[name][1] += sum(float(x["n_gt"]) for x in lb["lab"])
                except LLD.LabelOverflow:
                    overflow += 1
    lat, lat_raw = np.concatenate(lat), np.concatenate(lat_raw)
    res = dict(shift_mean=float(np.mean(shift)) if shift else float('nan'), frames=len(idx), n_valid=float(np.mean(n_valid)), nn_min=float(np.nanmean(nnm)), nn_min_raw=float(np.nanmean(nnm_raw)), full_batches=len(nnm),
               lateral_med=float(np.median(lat)), lateral_mean=float(lat.mean()), lateral_raw_med=float(np.median(lat_raw)), lateral_raw_mean=float(lat_raw.mean()), n_lat=int(len(lat)))
    if labels:
        res.update(overflow_batches=overflow, **{("gt_cov" if k == "own" else f"gt_cov_{k}"): (v[0] / v[1] if v[1] else float("nan")) for k, v in cov.items() if v[1]})
    return res


def set_variant(net, variant, pull):
    net.pull = net.b.pull = pull if variant == "merge" else (net.pull if variant == "own" else None)


report, errors = {}, []
for run in A.runs:
    path = os.path.join(BP.RUNS, run, "model.pt")
    ck = LN.load_checkpoint(path)
    kw = DU.cache_kw(ck["args"])
    cfg = json.load(open(os.path.join(BP.RUNS, run, "config.json"), encoding="utf-8"))
    ds = DU.open_cache("val", kw["seed"], kw["ident"])
    idx = DU.sample(len(ds), "val", 1)
    idx = idx[: A.max] if A.max else idx
    data = LLD.LiveData("val", kw["seed"], kw["ident"], tables=True, lines=True, splits=cfg.get("gt_splits") or "joint", intersections=cfg.get("gt_intersections") or "map")                  # null = the trainer's own default
    net = LN.LaneNet.from_checkpoint(path, device=A.device, K=ds.K)[0]
    net.tokens_orig = net.tokens
    pull0 = net.pull
    assert net.out_snap is not None and net.chain is None, "base v2's output snap, no chain"
    pull = {k: net.out_snap[k] for k in QS.KEYS}
    variants = ("own",) if pull0 is not None else ("none", "merge", "pick")
    rep = report[run] = dict(frames=len(idx), pull_in_net=pull0, variants={})
    print(f"== {run}: {len(idx)} frames, variants {variants}, K {ds.K}, tables {cfg.get('gt_splits') or 'joint'} / {cfg.get('gt_intersections') or 'map'}  ({time.time() - T0:.0f} s)", flush=True)
    decode = RO.Decode(**cfg["decode"])
    graphs = {}
    for v in variants:
        set_variant(net, v, pull)
        net.__dict__.pop("tokens", None)                                                  # the class's `tokens` again (it is what `graph` calls through `forward`)
        if v == "pick":                                                                   # the wrapper: the moved tokens are the tokens, for `graph` as well
            net.tokens = types.MethodType(lambda self, x, K=None, f2=False, float32=True, P=None, nms=True: (lambda r: (r[0], pick_of(r[1])))(self.tokens_orig(x, K=K, f2=f2, float32=float32, P=P, nms=nms)), net)
        net.eval()
        rv = rep["variants"][v] = dict(nms_off=stats(net, v, data, idx, False, True), nms_on=stats(net, v, data, idx, True, False))
        print(f"  {v:<6} nms off: " + ", ".join(f"{k} {x:.4f}" for k, x in rv["nms_off"].items() if isinstance(x, float)) + f"  ({time.time() - T0:.0f} s)", flush=True)
        print(f"  {v:<6} nms on:  n_valid {rv['nms_on']['n_valid']:.1f}, nn_min {rv['nms_on']['nn_min']:.4f}", flush=True)
        if not A.no_scores:
            g = []
            for c in range(0, len(idx), BS_GRAPH):
                x = torch.stack([data[int(i)]["x"] for i in idx[c:c + BS_GRAPH]]).to(A.device)
                with torch.no_grad():
                    g += net.graph(x, decode)
            graphs[v] = g
    if "none" in graphs and os.path.exists(os.path.join(BP.RUNS, run, "token_val_live.pkl")):    # the self-check of deliv.py: the unchanged network delivers what is stored
        stored = pickle.load(open(os.path.join(BP.RUNS, run, "token_val_live.pkl"), "rb"))
        n8 = min(8, len(idx))
        a = sum(len(g["nodes"]["pos"]) for g in graphs["none"][:n8])
        s = sum(len(RO.graph(f["tokens_np"], f, np.asarray(f["tokens_np"]["valid"], bool), decode)["nodes"]["pos"]) for f in stored["frames"][:n8])
        rep["self_check_stored_nodes"] = (a, s)
        if abs(a - s) > 0.02 * s:
            errors.append(f"{run}: `none` delivers {a} nodes on {n8} frames, stored {s}")
    if pull0 is None:
        nv = {v: rep["variants"][v]["nms_off"]["n_valid"] for v in variants}
        rep["merge_vs_none_valid"] = nv["merge"] / nv["none"] - 1
        sh = {v: rep["variants"][v]["nms_off"]["shift_mean"] for v in ("merge", "pick")}
        rep["shift_mean"] = sh
        if sh["merge"] <= 0.1 or sh["pick"] <= 0.1 or nv["merge"] >= nv["none"]:
            errors.append(f"{run}: the variants do not move or `merge` loses no token (mean shift merge {sh['merge']:.3f} m, pick {sh['pick']:.3f} m; valid merge {nv['merge']:.1f} against none {nv['none']:.1f})")
        print(f"  merge has {100 * rep['merge_vs_none_valid']:+.1f} % valid tokens against none (E495's own timing on TRAIN in training steps: -11.1 %), mean shift merge {sh['merge']:.3f} m, pick {sh['pick']:.3f} m", flush=True)
    del net
    if A.device == "cuda":
        torch.cuda.empty_cache()
    if not A.no_scores:
        frames_all = JE.frames_of("val", ds)
        frames = [frames_all[int(i)] for i in idx]
        quiet = lambda *x, **k: None  # noqa: E731
        for v, g in graphs.items():
            sc = JE.score_preds(g, frames, log=quiet)
            gg = dict(sc["graph"], **JE.junction_numbers(sc["rec"]["graph"]))
            rep["variants"][v]["scores"] = {k: float(gg[k]) for k in ("topo_F1", "junction_F1", "junction_P", "junction_R", "F1@1.0", "lanes_found", "dup_frac", "vert100_dp") if k in gg}
            print(f"  {v:<6} scores " + "  ".join(f"{k} {x:.4f}" for k, x in rep["variants"][v]["scores"].items()) + f"  ({time.time() - T0:.0f} s)", flush=True)
    json.dump(dict(report=report, errors=errors, seconds=time.time() - T0), open(os.path.join(A.out, "m0.json"), "w"), indent=1)

# the card's criteria, on both control seeds (the stats with the close-token step off: the training's definition)
go, lines = True, []
for run in A.runs:
    if report[run]["pull_in_net"] is not None:
        continue
    v = {k: report[run]["variants"][k]["nms_off"] for k in ("none", "merge", "pick")}
    i_ok = v["merge"]["gt_cov"] <= v["none"]["gt_cov"] - 0.010
    ii_ok = v["pick"]["gt_cov"] >= v["none"]["gt_cov"] - 0.005
    go &= i_ok and ii_ok
    rival = ("rival 1 visible: the merge also loses GT nodes on the unmoved positions" if v["merge"]["gt_cov_raw"] <= v["none"]["gt_cov_raw"] - 0.005 else
             "rival 2 (label geometry): the unmoved coverage of the merge's tokens is within 0.005 of none's" if v["merge"]["gt_cov"] <= v["none"]["gt_cov"] - 0.010 else "no coverage loss from the merge")
    lines.append(f"{run}: gt_cov none {v['none']['gt_cov']:.4f}, merge {v['merge']['gt_cov']:.4f} ({v['merge']['gt_cov'] - v['none']['gt_cov']:+.4f}; raw {v['merge']['gt_cov_raw'] - v['none']['gt_cov_raw']:+.4f}), "
                 f"pick {v['pick']['gt_cov']:.4f} ({v['pick']['gt_cov'] - v['none']['gt_cov']:+.4f}); (i) {'ok' if i_ok else 'FAILS'}, (ii) {'ok' if ii_ok else 'FAILS'}; {rival}")
print("\n".join(lines))
print("M0:", "PROBE ERROR: " + "; ".join(errors) if errors else ("GO" if go else "STOP: the card's criteria are not met on both seeds"), f"({time.time() - T0:.0f} s)")
raise SystemExit(1 if errors else 0)
