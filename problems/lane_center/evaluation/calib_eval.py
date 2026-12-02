"""calib_eval (the sigma chain, PLAN_sigma_chain.md 6.6): is the lateral scale `b` of the delivered links an uncertainty? On VAL, from the run's stored live dump
(CPU, nothing is run, nothing scored: these numbers are read beside the verdict, they are no part of the evaluator and not in result.json).

    python -P -m lane_center.evaluation.calib_eval <run> [<run> ...]       (with the module path: README.md)      -> <run>/calib_eval.json

The samples: per link of the decode of record (`rec` of the dump: src, dst, long, a, b) the Hermite curve of the delivered tokens (`tokens_np`: position and
direction after the fusion and the snap) at LCV.S samples (`curves.hermite`, the curve the loss measures). A sample's residual r is the distance across the lane
line at the nearest GT point (`lateral_eval.across`, its evaluation twin of the loss: the samples within 2 m of a line and within its heading; `matched_share` is
their share), its scale b(s) = sqrt((1 - s) b_i^2 + s b_j^2 + b_common^2) with b_i, b_j the dump's `btok` (the fused scale of the two tokens) and b_common = exp
of the head's `sigma_common` in the run's model.pt: the scale of the loss, `curves.curve_loss` with `sigma`. The same numbers with `btok0`, the raw scale of the
head before the fusion, stand beside as `raw`. A dump with `pos_pre` / `dirv_pre` (the fused position and the direction before the output snap: the snap is
after the fusion and erases most of a fused shift, so the delivered curve is no longer the one that the NLL was trained on) gets the same numbers of the fused
scale on the curve before the snap as `pre`, and `snap_shift_median_m`: the median across-line shift that the snap made on the kept tokens near a line.
Per group of samples (all; inside / outside the GT intersection polygons (`areas`, undilated); within 10 m of a GT split event / far from them): `z_abs` the mean
|r| / b (a calibrated Laplace: 1), `z_sq` the mean (r / b)^2 (2), `cov1` P(|r| <= b) (0.632), `cov2` P(|r| <= 2 b) (0.865), `spearman` the rank correlation of b with
|r| (the log of both is monotone: not taken; None when one is constant). Those numbers read the MATCHED samples only, so they are biased down on exactly the large
misses (the loss caps those at r = CAP): beside them `z_abs_capped`, `cov1_capped`, `cov2_capped` count every unmatched sample of a delivered curve with r = CAP and
its scale b(s), and `matched_share` is the group's share of matched samples. `tokens`: the kept tokens' share at a bound of the scale (raw below 1.1 x SIG_LO or above
0.97 x SIG_HI, as the trainer's `bhit`) and `fuse_share` (the fused scale below the raw one: the fusion took a parent), the mean entropy of the head's wiring per
kept source and class in bits from the dump's `cand` and `none_cls` (approximate: the dump holds the candidates from p 0.05 on). `pass`: mean |r| / b in [0.8, 1.25]
and Spearman >= 0.3, both outside the intersections, and only with `matched_share` >= PASS_MATCHED there (with fewer matched samples a pass is reported as `pass`
null and the `reason`): a fail says the scale is not an uncertainty, whatever the topo F1. The residual is across the line only (R14): a
sample beyond a line's end is not a miss. A run whose head reads the pixel scale (the args' `sigma_pix`: B' has `pix_sigma` and `--tok-sigma-pix` is 1) also gets `pixel`: z1, the mean r / b1 of the pixel scale on the first PIX_FRAMES VAL frames,
weighted as the pixel loss weights its offset term (`losses.grid_loss`). The GT is the lane graph of the GT tool (`GtGenerator.load_lane`). Test: net/tests/test_calib.py"""
import argparse
import json
import os
import pickle

import numpy as np
import shapely
import torch
from scipy.stats import spearmanr

import GtGenerator
from lane_center.evaluation import lane_dump as DU
from lane_center.evaluation import lateral_eval as LE
from lane_center.net.loss import curves as LCV
from lane_center.net.loss import losses as LS
from lane_center.net.model import lane_net as LN
from lane_center.net.model import qfuse as QF
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep.errors import LaneError
from lane_center.training import bflc_paths as BP

FORK_M = 10.0                                         # a sample within FORK_M m of a GT split event is in the fork zone
PASS_Z, PASS_RHO, PASS_MATCHED = (0.8, 1.25), 0.3, 0.8      # the pass of the diagnostic: mean |r| / b in PASS_Z and Spearman at least PASS_RHO, outside the intersections, of samples
                                                      # of which PASS_MATCHED are matched
BOUND_LO, BOUND_HI = 1.1 * QF.SIG_LO, 0.97 * QF.SIG_HI                       # a raw scale this close to a bound is at it (the trainer's `bhit`)
PIX_FRAMES = 150                                      # the VAL frames of the pixel scale


# ------------------------------------------------------------------------------------------------------------------------------ the ground truth of a frame
def lane_truth(g):
    """a lane graph of the GT tool (`GtGenerator.load_lane`: pieces, areas, events, in the frame of the nodes) -> dict(line = (points, unit tangents) every 0.1 m
    (`lateral_eval.truth`), polys = the intersection polygons (undilated), forks = (n, 2) the places of the split events), None when the graph has no line"""
    line = LE.truth(dict(pts=[p["pts"] for p in g["pieces"]]))
    if line is None:
        return None
    polys = [shapely.Polygon(np.asarray(a["exterior"], float)[:, :2], [np.asarray(h, float)[:, :2] for h in a.get("holes", [])]) for a in g.get("areas", {}).get("intersection", [])]
    forks = np.array([e["pos"][:2] for e in g.get("events", []) if e["type"] == "split"], float).reshape(-1, 2)
    return dict(line=line, polys=[p if p.is_valid else shapely.make_valid(p) for p in polys], forks=forks)


# ------------------------------------------------------------------------------------------------------------------------------ the samples of the delivered links
def scale_along(bi, bj, common, s):
    """the scale at the place s in [0, 1] of a link from its ends' scales and the common-mode scale: sqrt((1 - s) bi^2 + s bj^2 + common^2), as the loss"""
    return np.sqrt((1.0 - s) * bi ** 2 + s * bj ** 2 + common ** 2)


def frame_rows(f, truth, common, pre=False):
    """the samples of the links of record of a dump frame f against the frame's `lane_truth`, ALL of them -> dict(r, b, b0 (n,) the distance across the line at the
    nearest GT point, the fused and the raw scale, ok (n,) bool: the sample is matched (`lateral_eval.across`: within NEAR of a line and its heading; r is a miss
    only for these), inside, fork (n,) bool: the sample lies in an intersection polygon / within FORK_M of a split event; n_samples the samples of all links).
    pre: the curve before the output snap (the dump's `pos_pre` / `dirv_pre`) in place of the delivered one"""
    tk, rec = f["tokens_np"], f["rec"]
    src, dst = np.asarray(rec["src"], int), np.asarray(rec["dst"], int)
    if len(src) == 0:
        return dict(r=np.zeros(0), b=np.zeros(0), b0=np.zeros(0), ok=np.zeros(0, bool), inside=np.zeros(0, bool), fork=np.zeros(0, bool), n_samples=0)
    pos, dirv = (torch.as_tensor(np.asarray(x, float), dtype=torch.float64) for x in ((f["pos_pre"], f["dirv_pre"]) if pre else (tk["pos"], tk["dirv"])))
    ab = [torch.as_tensor(np.asarray(rec[k], float), dtype=torch.float64) for k in ("a", "b")]
    s = torch.linspace(0.0, 1.0, LCV.S, dtype=torch.float64)
    pts, tan = LCV.hermite(pos[src], dirv[src], pos[dst], dirv[dst], ab[0], ab[1], s)
    pts, tan = pts.reshape(-1, 2).numpy(), tan.reshape(-1, 2).numpy()
    ok, lat, _, _ = LE.across(pts, tan / np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9), *truth["line"])
    along = s.numpy()[None, :]
    bt, b0t = (np.asarray(f[k], float) for k in ("btok", "btok0"))
    b, b0 = (scale_along(t[src][:, None], t[dst][:, None], common, along).reshape(-1) for t in (bt, b0t))
    inside = np.zeros(len(pts), bool)
    for poly in truth["polys"]:
        inside |= shapely.contains_xy(poly, pts[:, 0], pts[:, 1])
    fork = (np.linalg.norm(pts[:, None] - truth["forks"][None], axis=-1).min(1) <= FORK_M) if len(truth["forks"]) else np.zeros(len(pts), bool)
    return dict(r=lat, b=b, b0=b0, ok=ok, inside=inside, fork=fork, n_samples=len(pts))


# ------------------------------------------------------------------------------------------------------------------------------ the numbers
def calibration(r, b):
    """residuals r and scales b (n,) -> dict(n, z_abs, z_sq, cov1, cov2, spearman) of the module docstring; n = 0: dict(n=0)"""
    if len(r) == 0:
        return dict(n=0)
    z = r / b
    rb, rr = np.round(b, 9), np.round(r, 9)                                      # the ranks at a nanometre: a rounding of the float is no order
    rho = float(spearmanr(rb, rr)[0]) if len(r) > 2 and np.ptp(rr) > 0 and np.ptp(rb) > 0 else None
    return dict(n=int(len(r)), z_abs=float(z.mean()), z_sq=float((z ** 2).mean()), cov1=float((r <= b).mean()), cov2=float((r <= 2 * b).mean()), spearman=rho)


def capped(lat, ok, b):
    """the samples of a group, ALL of them (lat (n,) the distance across the line at the nearest GT point, ok (n,) matched, b (n,) the scale) -> dict(z_abs_capped,
    cov1_capped, cov2_capped, matched_share): as the loss measures them (`curves.nll_cost`): an unmatched sample, one farther than NEAR from a line or against its
    heading, is a miss of CAP metres at its scale (`calibration` leaves it out, so that its numbers are biased down on exactly the large misses); None for an empty
    group"""
    if len(lat) == 0:
        return dict(z_abs_capped=None, cov1_capped=None, cov2_capped=None, matched_share=None)
    r = np.where(ok, np.minimum(lat, LCV.CAP), LCV.CAP)
    return dict(z_abs_capped=float((r / b).mean()), cov1_capped=float((r <= b).mean()), cov2_capped=float((r <= 2 * b).mean()), matched_share=float(ok.mean()))


def passes(outside):
    """the pass of the diagnostic from the numbers of the group `outside` -> dict(z_abs, spearman, matched_share, z_ok, rho_ok, pass, reason): the two numbers read the
    matched samples only, so a pass needs PASS_MATCHED of the group's samples matched: with fewer, a pass is reported as `pass` None and the `reason` (a fail stays a
    fail)"""
    z, rho, share = outside.get("z_abs"), outside.get("spearman"), outside.get("matched_share")
    z_ok = z is not None and PASS_Z[0] <= z <= PASS_Z[1]
    rho_ok = rho is not None and rho >= PASS_RHO
    res = {"z_abs": z, "spearman": rho, "matched_share": share, "z_ok": bool(z_ok), "rho_ok": bool(rho_ok), "pass": bool(z_ok and rho_ok)}
    if res["pass"] and (share is None or share < PASS_MATCHED):
        res.update({"pass": None, "reason": "matched_share too low"})
    return res


def wiring_entropy(f):
    """the entropy in bits of the head's wiring per kept source and class (short, long), from the dump's candidates (p of the pair in its class) and the source's
    none probability of that class (`none_cls`): the mean over the sources that have a candidate of the class -> dict(short, long, n_short, n_long). Approximate:
    the candidates below p 0.05 are not in the dump, so a source's probabilities add up to a little less than 1"""
    c, keep = f["cand"], np.asarray(f["keep"], bool)
    src, p, cls = np.asarray(c["src"], int), np.asarray(c["p"], float), np.asarray(c["long"], int)
    out = {}
    for k, name in enumerate(("short", "long")):
        h = []
        for i in np.unique(src[(cls == k) & keep[src]]):
            q = np.r_[p[(cls == k) & (src == i)], float(f["none_cls"][k, i])]
            q = q[q > 0]
            h.append(float(-(q * np.log2(q)).sum()))
        out[name], out["n_" + name] = (float(np.mean(h)) if h else None), len(h)
    return out


def token_stats(frames):
    """the kept tokens of the dump frames -> dict(kept, at_bound, fuse_share, entropy_bits)"""
    b, b0 = (np.concatenate([np.asarray(f[k], np.float32)[np.asarray(f["keep"], bool)] for f in frames]) for k in ("btok", "btok0"))
    ent = [wiring_entropy(f) for f in frames]
    bits = {}
    for name in ("short", "long"):
        n = sum(e["n_" + name] for e in ent)
        bits[name], bits["n_" + name] = (sum(e[name] * e["n_" + name] for e in ent if e["n_" + name]) / n if n else None), n
    return dict(kept=int(len(b)), at_bound=float(((b0 < BOUND_LO) | (b0 > BOUND_HI)).mean()), fuse_share=float((b < b0).mean()), entropy_bits=bits)


def group_numbers(rows, key):
    """the `frame_rows` of the frames, the scale `key` ("b" fused, "b0" raw) -> {group: the numbers of `calibration` of the matched samples + `capped`} for the
    groups all / inside / outside / fork / far"""
    cat = {k: np.concatenate([r[k] for r in rows]) if rows else np.zeros(0) for k in ("r", "b", "b0", "ok", "inside", "fork")}
    ok, inside, fork = (cat[k].astype(bool) for k in ("ok", "inside", "fork"))
    groups = {"all": np.ones(len(inside), bool), "inside": inside, "outside": ~inside, "fork": fork, "far": ~fork}
    return {g: dict(calibration(cat["r"][m & ok], cat[key][m & ok]), **capped(cat["r"][m], ok[m], cat[key][m])) for g, m in groups.items()}


def snap_shift(f, truth):
    """the dump frame f holds `pos_pre`: the shift that the output snap made across the line, |the component across the GT line of (delivered - pre-snap position)|
    in metres (the line's tangent at the nearest GT point of the delivered one), per kept token that matches the line -> (n,)"""
    tk = f["tokens_np"]
    pos, pre = np.asarray(tk["pos"], float), np.asarray(f["pos_pre"], float)
    ok, _, _, t = LE.across(pos, np.asarray(tk["dirv"], float), *truth["line"])
    d = pos - pre
    return np.abs(t[:, 0] * d[:, 1] - t[:, 1] * d[:, 0])[ok & np.asarray(f["keep"], bool)]


def measure(frames, graph_of, common):
    """dump frames (dicts with token, tokens_np, rec, keep, cand, none_cls, btok, btok0 and, from the sigma chain's dump on, pos_pre, dirv_pre), `graph_of(token)` ->
    the frame's `lane_truth` (None: no line, the frame is left out), the common-mode scale -> the numbers of the module docstring. With `pos_pre`: `pre`, the groups of
    the fused scale on the curve before the snap, and `snap_shift_median_m` (`snap_shift`, over `snap_shift_n` tokens)"""
    rows, pre_rows, shifts, n_frames, n_samples = [], [], [], 0, 0
    for f in frames:
        truth = graph_of(f["token"])
        if truth is None:
            continue
        rows.append(frame_rows(f, truth, common))
        if "pos_pre" in f:
            pre_rows.append(frame_rows(f, truth, common, pre=True))
            shifts.append(snap_shift(f, truth))
        n_frames += 1
        n_samples += rows[-1]["n_samples"]
    n_ok = int(sum(r["ok"].sum() for r in rows))
    res = dict(frames=n_frames, samples=n_ok, matched_share=n_ok / max(n_samples, 1), b_common=float(common))
    for name, key in (("fused", "b"), ("raw", "b0")):
        res[name] = group_numbers(rows, key)
    if pre_rows:
        res["pre"] = group_numbers(pre_rows, "b")
        shift = np.concatenate(shifts)
        res["snap_shift_median_m"], res["snap_shift_n"] = (float(np.median(shift)) if len(shift) else None), int(len(shift))
    res["tokens"] = token_stats(frames)
    res["pass"] = passes(res["fused"]["outside"])
    return res


# ------------------------------------------------------------------------------------------------------------------------------ the pixel scale
def pad_lines(lines):
    """per frame (GT centre points (n, 2), unit tangents (n, 2)) -> the padded g05, t05 (B, G, 2) and the mask m05 (B, G) of the pixel loss (padding 1e4)"""
    n = max(len(g) for g, _ in lines)
    g05, t05, m05 = torch.full((len(lines), n, 2), 1e4), torch.zeros(len(lines), n, 2), torch.zeros(len(lines), n)
    for i, (g, t) in enumerate(lines):
        g05[i, :len(g)], t05[i, :len(g)], m05[i, :len(g)] = torch.as_tensor(g, dtype=torch.float32), torch.as_tensor(t, dtype=torch.float32), 1.0
    return g05, t05, m05


def pixel_z1(P, lines):
    """the pixel scale of a B' with `pix_sigma`: the maps P of a batch (`LaneNet.pyramid`) against the GT centre lines of its frames (every 0.5 m, `pad_lines`) ->
    dict(z1, b1_mean): the mean r / b1 (a calibrated Laplace: 1) and the mean scale in metres, with r the lateral residual of the centre map's offset and the weights
    of the pixel loss's offset term (`losses.grid_loss`: the heat of the GT distance, normalised per frame), the frames equal"""
    g05, t05, m05 = (x.to(P["centre1"].device) for x in pad_lines(lines))
    _, info = LS.grid_loss(P["centre1"][:, :6], dict(g05=g05, t05=t05, m05=m05), w=dict(LS.W, nll=0.0), b1=QF.scale(P["logb1"][:, 0].float()))
    return dict(z1=info["z1"], b1_mean=info["b1_mean"])


def pixel_scale(run, ck, runs, n=PIX_FRAMES, bs=10, dev="cpu", load=GtGenerator.load_lane):
    """`pixel_z1` over the first n VAL frames of the run's network (the pyramid on the frames of the token cache; frames without a GT line are left out)"""
    kw = DU.cache_kw(ck["args"])
    net = LN.LaneNet.from_checkpoint(os.path.join(runs, run, "model.pt"), dev, b_run=None if "b_state" in ck else BP.resolve(DU.base_b(kw)))[0]
    data = LLD.LiveData("val", kw["seed"], kw["ident"], tables=False)
    z1, b1, frames = 0.0, 0.0, 0
    with torch.no_grad():
        for k in range(0, n, bs):
            lines = {i: LE.truth(dict(pts=[p["pts"] for p in load(data.tokens[i])["pieces"]]), step=0.5) for i in range(k, min(k + bs, n))}
            ids = [i for i, t in lines.items() if t is not None]
            if ids:
                r = pixel_z1(net.pyramid(torch.stack([data[i]["x"] for i in ids]).to(dev)), [lines[i] for i in ids])
                z1, b1, frames = z1 + r["z1"] * len(ids), b1 + r["b1_mean"] * len(ids), frames + len(ids)
    return dict(frames=frames, z1=z1 / max(frames, 1), b1_mean=b1 / max(frames, 1))


# ------------------------------------------------------------------------------------------------------------------------------ a run
def common_of(ck):
    """the common-mode scale of a run's head, exp of its `sigma_common`; a run without a token scale is refused"""
    if "sigma_common" not in ck["state"]:
        raise LaneError("the run has no token scale (stage 2 tok_sigma 0): there is nothing to calibrate")
    return float(np.exp(float(ck["state"]["sigma_common"])))


def check_frames(frames):
    """every frame of the dump holds what the numbers read (a dump of a run without tok_sigma holds no scale)"""
    for f in frames:
        if not all(k in f for k in ("btok", "btok0", "tokens_np", "rec", "keep", "cand", "none_cls")) or "a" not in f["rec"]:
            raise LaneError(f"frame {f.get('token')}: no token scale (btok, btok0) or decode scales in the dump: the dump of a run with tok_sigma 1 is read")


def read_checked(run, ck, runs):
    """the frames of the run's live VAL dump through `lane_dump.read_dump` (the run, the frames and the B' that ran are checked)"""
    a = argparse.Namespace(run=run, seed=ck["args"]["seed"], split="val", every=1, live=True)
    return DU.read_dump(a, runs, 0)["fr"]


def read_plain(run, ck, runs):
    """the frames of the run's live VAL dump as stored, unchecked (for a hand-made dump of a test)"""
    a = argparse.Namespace(run=run, split="val", every=1, live=True)
    with open(DU.dump_path(a, runs, 0), "rb") as fh:
        return pickle.load(fh)["frames"]


def lane_graph_of(token):
    return lane_truth(GtGenerator.load_lane(token))


def evaluate(run, runs=None, read=read_checked, graph_of=lane_graph_of, pixel=pixel_scale):
    """-> the numbers of `measure` for the run (and `pixel_scale` of a run whose head reads the pixel scale: `sigma_pix`), written to <runs>/<run>/calib_eval.json; `read` returns the dump's frames,
    `graph_of(token)` the frame's `lane_truth`: the arguments of a test"""
    runs = runs or BP.RUNS
    ck = LN.load_checkpoint(os.path.join(runs, run, "model.pt"))
    common = common_of(ck)
    frames = read(run, ck, runs)
    check_frames(frames)
    res = dict(run=run, **measure(frames, graph_of, common))
    if ck["args"].get("sigma_pix"):                                         # the head reads the pixel scale (`--tok-sigma-pix 1` on a B' with pix_sigma); a head without it asks nothing of it
        res["pixel"] = pixel(run, ck, runs)
    path = os.path.join(runs, run, "calib_eval.json")
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    os.replace(path + ".tmp", path)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run names below the run root (their live VAL dump of the step predict)")
    for run in ap.parse_args(argv).runs:
        print(json.dumps(evaluate(run)), flush=True)


if __name__ == "__main__":
    main()
