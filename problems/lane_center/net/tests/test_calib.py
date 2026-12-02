"""Spec test of the calibration diagnostic (`evaluation/calib_eval.py`, PLAN_sigma_chain.md 6.6) on a hand-made live dump of two frames, CPU, seconds, no data:
    python -P -m lane_center.net.tests.test_calib

The GT is one lane along y at x = 0 with an intersection polygon (x in -5 .. 5, y in 20 .. 40), a split event at (0, 0) and a stop at (0, -30). The dump holds
six straight links of 4 m beside the lane, each at a fixed offset r with a fixed scale b (the fused `btok` of both ends from b and the common-mode scale, the raw
`btok0` twice it), in the format of `lane_predict.live_dump` / `lane_readout.batch_dump` (+ btok, btok0 as float16):
    link   frame  r      b       zone                                  z = r / b
    a      0      0.125  0.25    far from the split, outside           0.5
    b      0      0.25   0.375   within 10 m of the split, outside     0.667
    c      0      0.5    0.4375  far, outside                          1.143   (b < r <= 2 b)
    d      1      0.75   1.0     inside the polygon                    0.75
    e      1      1.5    0.6875  inside                                2.18    (r > 2 b)
    f      1      3.0    0.5     beyond 2 m of the lane: not matched, no sample
Known answers: cover b 3 / 5 of the links, 2 b 4 / 5; the rank correlation of b with r over the five links 0.9 (ranks r 1 2 3 4 5, b 1 2 3 5 4: 1 - 6 x 2 / 120),
outside 1 (a b c), inside -1 (d e), far 0.8, in the fork zone none (one link: constant); a mean |r| / b outside of 0.77 fails the pass. The capped numbers count
the unmatched link f with r = CAP (2 m) at its scale: cover b 3 / 6, 2 b 4 / 6, and the matched share of a group (all 5 / 6, inside 1, outside 0.75, fork 1, far 0.8);
the pass needs 0.8 of the outside samples matched (`check_pass`: with fewer a pass is `pass` None and a reason, a fail stays a fail). Then: the scale along a link
(`scale_along`: the ends' scales to the sample, the common mode in quadrature, b_i at the source), the raw scale beside the fused one, the tokens (14 kept, 12 with a
fused scale, 1 at a bound), the wiring entropy (1.5 bits short, 1 bit long), the file written by `evaluate`, the refusals; mutants (a textual change of calib_eval.py
each, must fail): the raw scale where the fused one is meant (the dump holds no unfused POSITION: the delivered curve is the only one), the coverage of b for 2 b,
inside and outside swapped, the common mode dropped, the unmatched samples kept, the scale of the two ends swapped. The pixel scale (`pixel_z1` on the pyramid's maps, the
loss of E293): the mean scale of a constant scale is that scale, z1 is inversely proportional to it, the frames are equal; `evaluate` asks for it only of a run whose head reads it (`sigma_pix`), not of a `--tok-sigma-pix 0` run on a B' that has it (one mutant). Its driver on the real pyramid and data is not run here."""
import json
import math
import os
import pickle
import tempfile
import types

import numpy as np
import torch

from lane_center.evaluation import calib_eval as CE
from lane_center.net.loss import curves as LCV
from lane_center.net.model import qfuse as QF
from lane_center.net.prep.errors import LaneError
from lane_center.net.tests.merged_source import must_fail

C = 0.0625                                                            # the common-mode scale of the toy head
LINKS = {"a": (0, 0.125, -40.0, 0.25), "b": (0, 0.25, 2.0, 0.375), "c": (0, 0.5, -30.0, 0.4375),            # name: frame, offset r, y of the source, b of the link
         "d": (1, 0.75, 22.0, 1.0), "e": (1, 1.5, 30.0, 0.6875), "f": (1, 3.0, -20.0, 0.5)}
INSIDE, FORK, UNMATCHED = {"d", "e"}, {"b"}, {"f"}
SHIFT = {"a": 0.0625, "b": 0.125, "c": 0.1875, "d": 0.25, "e": 0.3125, "f": 0.375}      # name: how far (m, across the lane) the token before the output snap lay from the delivered one
K, S = 8, 8


def graph():
    """the lane graph of the GT tool (pieces, areas, events) of the toy"""
    y = np.arange(-50.0, 50.0 + 1e-9, 0.5)
    return dict(pieces=[dict(pts=np.stack([np.zeros(len(y)), y], 1))],
                areas=dict(road=[], intersection=[dict(exterior=[[-5, 20], [5, 20], [5, 40], [-5, 40]], holes=[], area=100.0)]),
                events=[dict(type="split", pos=[0.0, 0.0]), dict(type="stop", pos=[0.0, -30.0])])


def btok_of(b):
    """the dump's fused scale of a link's token: sqrt(b^2 - common^2) in float16, so that the scale along the link (bi = bj) is b up to the float16 rounding"""
    return np.float16(math.sqrt(b ** 2 - C ** 2))


def frames():
    """the two dump frames: tokens_np, rec, keep, cand, none_cls, btok, btok0 (the fields the diagnostic reads; the rest of a record is `batch_dump`'s)"""
    out = []
    for fi, names in enumerate(("abc", "def")):
        pos, dirv, bt, keep = np.zeros((K, 2)), np.tile([0.0, 1.0], (K, 1)), np.full(K, 0.5, np.float16), np.zeros(K, bool)
        pre = np.zeros((K, 2), np.float32)                                 # the fused position before the snap: the delivered one, the link tokens SHIFT farther off the lane
        for n, name in enumerate(names):
            _, x, y0, b = LINKS[name]
            pos[2 * n], pos[2 * n + 1] = (x, y0), (x, y0 + 4.0)
            pre[2 * n], pre[2 * n + 1] = (x + SHIFT[name], y0), (x + SHIFT[name], y0 + 4.0)
            bt[2 * n:2 * n + 2], keep[2 * n:2 * n + 2] = btok_of(b), True
        b0 = bt * np.float16(2.0)                                        # the raw scale: twice the fused one
        if fi == 1:                                                        # two kept tokens without a link: no parent (btok = btok0), one at the upper bound
            keep[6:], b0[6], b0[7], bt[7] = True, 0.5, 4.0, 4.0
        else:
            b0[6:] = bt[6:]
        cand = dict(src=np.array([0, 0, 0] if fi == 0 else [], np.int16), dst=np.array([1, 3, 5] if fi == 0 else [], np.int16),
                    p=np.array([0.5, 0.25, 0.5] if fi == 0 else [], np.float32), long=np.array([False, False, True] if fi == 0 else [], bool))
        none = np.zeros((2, K), np.float32)
        none[:, 0] = 0.25, 0.5
        out.append(dict(token=f"t{fi}", row=fi, cell=np.arange(K, dtype=np.int16), pnone=np.zeros(K, np.float32), keep=keep, none_cls=none, cand=cand,
                        rec=dict(src=np.array([0, 2, 4], np.int16), dst=np.array([1, 3, 5], np.int16), p=np.full(3, 0.9, np.float32), long=np.zeros(3, bool),
                                 a=np.full(3, 1 / 3, np.float32), b=np.full(3, 1 / 3, np.float32)),
                        tokens_np=dict(pos=pos, dirv=dirv, cell=np.arange(K), valid=np.ones(K, bool)), btok=bt, btok0=b0, pos_pre=pre, dirv_pre=dirv.astype(np.float32)))
    return out


def reference(key, pre=False):
    """(pre: the curve before the snap, every link SHIFT farther off the lane) the numbers of the toy by hand: per group the z means and the coverage of the matched links a - e (8 samples each; the scale of a link is b, the raw one
    sqrt((2 btok)^2 + common^2)), and the same with the capped miss: link f is unmatched, its 8 samples count with r = CAP at their scale, and the share of matched samples"""
    rows = {}
    for name, (_, x, _, b) in LINKS.items():
        bt = float(btok_of(b)) * (2.0 if key == "raw" else 1.0)
        rows[name] = (x + SHIFT[name] if pre else x, math.sqrt(bt ** 2 + C ** 2))
    zones = {"all": set(rows), "inside": INSIDE, "outside": set(rows) - INSIDE, "fork": FORK, "far": set(rows) - FORK}
    res = {}
    for g, names in zones.items():
        matched = sorted(names - UNMATCHED)
        z = np.repeat([rows[n][0] / rows[n][1] for n in matched], S)
        r, b = (np.repeat([rows[n][i] for n in matched], S) for i in (0, 1))
        rc = np.repeat([LCV.CAP if n in UNMATCHED else rows[n][0] for n in sorted(names)], S)
        bc = np.repeat([rows[n][1] for n in sorted(names)], S)
        res[g] = dict(n=len(z), z_abs=z.mean(), z_sq=(z ** 2).mean(), cov1=(r <= b).mean(), cov2=(r <= 2 * b).mean(), z_abs_capped=(rc / bc).mean(),
                      cov1_capped=(rc <= bc).mean(), cov2_capped=(rc <= 2 * bc).mean(), matched_share=len(matched) / len(names))
    return res


def close(a, b):
    return a is not None and abs(a - b) <= 1e-9 * max(1.0, abs(b))


def check_toy(mod):
    """`measure` of `mod` (calib_eval or a mutant of it) on the toy against the hand answers"""
    g = graph()
    res = mod.measure(frames(), lambda token: mod.lane_truth(g), C)
    assert res["frames"] == 2 and res["samples"] == 5 * S and close(res["matched_share"], 5 * S / (6 * S)), (res["frames"], res["samples"], res["matched_share"])
    for key, got_key, want_pre in (("fused", "fused", False), ("raw", "raw", False), ("fused", "pre", True)):          # `pre`: the fused scale on the curve before the snap
        want = reference(key, pre=want_pre)
        for grp, w in want.items():
            got = res[got_key][grp]
            assert got["n"] == w["n"] and all(close(got[k], w[k]) for k in ("z_abs", "z_sq", "cov1", "cov2", "z_abs_capped", "cov1_capped", "cov2_capped", "matched_share")), (got_key, grp, got, w)
    assert res["pre"]["all"]["z_abs"] > res["fused"]["all"]["z_abs"], "the shift moved the pre-snap tokens off the lane: a larger miss"
    # the snap's shift across the line: the kept, matched tokens (12: two of each link a - e and the two links-less tokens of frame 1, whose shift is 0; the two tokens of the
    # unmatched link f are out), the median of (0 0 1 1 2 2 3 3 4 4 5 5) / 16 m = 2.5 / 16
    assert close(res["snap_shift_median_m"], 2.5 / 16) and res["snap_shift_n"] == 12, (res["snap_shift_median_m"], res["snap_shift_n"])
    old = mod.measure([{k: v for k, v in f.items() if k not in ("pos_pre", "dirv_pre")} for f in frames()], lambda token: mod.lane_truth(g), C)      # a dump of before: no pre-snap tokens
    assert "pre" not in old and "snap_shift_median_m" not in old and old["fused"] == res["fused"], "a dump without pos_pre"
    assert close(res["fused"]["all"]["cov1"], 3 / 5) and close(res["fused"]["all"]["cov2"], 4 / 5)             # the links that b and 2 b cover
    # the capped numbers: link f (3 m off the lane, b 0.5) is a miss of CAP = 2 m at z = 4: of the six links b covers 3 and 2 b 4 (f covered by neither), and the mean |r| / b
    # over all six is higher than over the five matched ones (a miss that the matched numbers do not see)
    f_ = res["fused"]["all"]
    assert close(f_["cov1_capped"], 3 / 6) and close(f_["cov2_capped"], 4 / 6) and f_["z_abs_capped"] > f_["z_abs"], f_
    assert close(f_["z_abs_capped"], (5 * f_["z_abs"] + LCV.CAP / math.sqrt(float(btok_of(0.5)) ** 2 + C ** 2)) / 6), f_
    assert [res["fused"][g]["matched_share"] for g in ("inside", "outside", "fork", "far")] == [1.0, 0.75, 1.0, 0.8], res["fused"]
    rho = {k: v["spearman"] for k, v in res["fused"].items()}
    assert close(rho["all"], 0.9) and close(rho["outside"], 1.0) and close(rho["inside"], -1.0) and close(rho["far"], 0.8) and rho["fork"] is None, rho
    assert all(res["raw"][k]["spearman"] == rho[k] or close(res["raw"][k]["spearman"], rho[k]) for k in rho), "the raw scale orders the links as the fused one"
    assert res["pass"]["z_ok"] is False and res["pass"]["rho_ok"] is True and res["pass"]["pass"] is False and close(res["pass"]["z_abs"], res["fused"]["outside"]["z_abs"])
    assert close(res["pass"]["matched_share"], 0.75) and "reason" not in res["pass"], "a fail stays a fail whatever the matched share is"
    tk = res["tokens"]
    assert tk["kept"] == 14 and close(tk["at_bound"], 1 / 14) and close(tk["fuse_share"], 12 / 14), tk
    assert tk["entropy_bits"] == dict(short=1.5, long=1.0, n_short=1, n_long=1), tk["entropy_bits"]
    assert close(res["b_common"], C)


def check_samples(mod):
    """the scale along one link: bi = 0.125 at the source, bj = 0.5 at the destination, common 0.25 -> b(0) = sqrt(0.125^2 + 0.25^2), b(1) = sqrt(0.5^2 + 0.25^2), in
    between the formula; the residual is the offset 0.5 at every sample"""
    f = frames()[0]
    f.update(rec=dict(f["rec"], src=np.array([0], np.int16), dst=np.array([1], np.int16), a=np.array([1 / 3], np.float32), b=np.array([1 / 3], np.float32)))
    f["tokens_np"]["pos"][:2] = [[0.5, -40.0], [0.5, -36.0]]
    f["btok"][:2] = [0.125, 0.5]
    row = mod.frame_rows(f, mod.lane_truth(graph()), 0.25)
    s = np.arange(S) / (S - 1)
    want = np.sqrt((1 - s) * 0.125 ** 2 + s * 0.5 ** 2 + 0.25 ** 2)
    assert len(row["r"]) == S and np.allclose(row["r"], 0.5, atol=1e-9) and np.allclose(row["b"], want, atol=1e-9), (row["r"], row["b"], want)
    assert close(row["b"][0], math.sqrt(0.125 ** 2 + 0.25 ** 2)) and close(row["b"][-1], math.sqrt(0.5 ** 2 + 0.25 ** 2)) and not row["inside"].any() and not row["fork"].any()
    assert close(float(mod.scale_along(0.1, 0.5, 0.0, 0.5)), math.sqrt(0.13)) and abs(float(mod.scale_along(0.1, 0.5, 0.0, 0.5)) - 0.3606) < 1e-4    # the known answer of the loss


def check_pass(mod):
    """the pass: mean |r| / b in [0.8, 1.25] and Spearman at least 0.3, both outside, with at least 0.8 of the outside samples matched (the numbers read the matched ones
    only): fewer is `pass` None with the reason, when the numbers would pass; a fail stays a fail"""
    ok = dict(z_abs=1.0, spearman=0.5, matched_share=1.0)
    assert mod.passes(ok)["pass"] is True and "reason" not in mod.passes(ok)
    for z, rho in ((0.79, 0.5), (1.26, 0.5), (1.0, 0.29), (1.0, None), (None, 0.5)):
        assert mod.passes(dict(ok, z_abs=z, spearman=rho))["pass"] is False, (z, rho)
    assert mod.passes(dict(ok, z_abs=0.8, spearman=0.3))["pass"] is True and mod.passes(dict(ok, z_abs=1.25, spearman=0.3))["pass"] is True
    assert mod.passes(dict(ok, matched_share=0.8))["pass"] is True, "0.8 of the samples matched is enough"
    low = mod.passes(dict(ok, matched_share=0.79))
    assert low["pass"] is None and low["reason"] == "matched_share too low" and low["z_ok"] and low["rho_ok"], low
    assert mod.passes(dict(ok, matched_share=None))["pass"] is None and mod.passes(dict(ok, z_abs=1.5, matched_share=0.1))["pass"] is False


def check(mod):
    check_samples(mod)
    check_toy(mod)
    check_pass(mod)
    check_pixel(mod)


def mutant(old, new):
    """calib_eval.py with `old` (found once) replaced by `new`, loaded as a module of its own"""
    with open(CE.__file__, encoding="utf-8") as fh:
        src = fh.read()
    assert src.count(old) == 1, old
    mod = types.ModuleType(CE.__name__ + "_mutant")
    mod.__file__ = CE.__file__
    exec(compile(src.replace(old, new), CE.__file__, "exec"), mod.__dict__)
    return mod


MUTANTS = {
    "the raw scale where the fused one is meant": ('bt, b0t = (np.asarray(f[k], float) for k in ("btok", "btok0"))', 'bt, b0t = (np.asarray(f[k], float) for k in ("btok0", "btok0"))'),
    "coverage of b for 2 b": ("cov2=float((r <= 2 * b).mean())", "cov2=float((r <= b).mean())"),
    "inside and outside swapped": ('"inside": inside, "outside": ~inside', '"inside": ~inside, "outside": inside'),
    "the common mode dropped": ("* bj ** 2 + common ** 2)", "* bj ** 2)"),
    "the unmatched samples kept": ('dict(calibration(cat["r"][m & ok], cat[key][m & ok])', 'dict(calibration(cat["r"][m], cat[key][m])'),
    "an unmatched sample is no miss": ("r = np.where(ok, np.minimum(lat, LCV.CAP), LCV.CAP)", "r = np.where(ok, np.minimum(lat, LCV.CAP), 0.0)"),
    "the capped coverage of b for 2 b": ("cov2_capped=float((r <= 2 * b).mean())", "cov2_capped=float((r <= b).mean())"),
    "the pass ignores the matched share": ('if res["pass"] and (share is None or share < PASS_MATCHED):', "if False:"),
    "the matched share is read as 0.5": ("PASS_Z, PASS_RHO, PASS_MATCHED = (0.8, 1.25), 0.3, 0.8", "PASS_Z, PASS_RHO, PASS_MATCHED = (0.8, 1.25), 0.3, 0.5"),
    "the pre-snap curve is the delivered one": ('for x in ((f["pos_pre"], f["dirv_pre"]) if pre else (tk["pos"], tk["dirv"])))', 'for x in ((f["pos_pre"], f["dirv_pre"]) if False else (tk["pos"], tk["dirv"])))'),
    "the snap's shift along the line": ("np.abs(t[:, 0] * d[:, 1] - t[:, 1] * d[:, 0])[ok & np.asarray(f[\"keep\"], bool)]", "np.abs(t[:, 0] * d[:, 0] + t[:, 1] * d[:, 1])[ok & np.asarray(f[\"keep\"], bool)]"),
    "the snap's shift of the tokens that are not kept": ("[ok & np.asarray(f[\"keep\"], bool)]", "[ok]"),
    "the scales of the two ends swapped": ("scale_along(t[src][:, None], t[dst][:, None]", "scale_along(t[dst][:, None], t[src][:, None]"),
    "the pixel logit used as the scale": ('b1=QF.scale(P["logb1"][:, 0].float())', 'b1=P["logb1"][:, 0].float().exp()'),
}


def check_dump(mod):
    """`lane_predict.add_scales` (the live dump's fields of a net with a scale): btok / btok0 float16, the positions before the snap float32 (a float16 position has 0.03 m
    steps at 50 m: 47.3 would come back as 47.28), per frame its own row; a net without a scale adds nothing"""
    dtk = dict(btok=torch.tensor([[0.25, 0.5], [0.75, 1.0]]), btok0=torch.tensor([[0.5, 1.0], [1.5, 2.0]]), pos_pre=torch.tensor([[[47.3, 0.1], [1.0, 2.0]], [[3.0, 4.0], [5.0, 6.0]]]),
               dirv_pre=torch.tensor([[[0.0, 1.0], [0.6, 0.8]], [[1.0, 0.0], [0.0, 1.0]]]), pos=torch.zeros(2, 2, 2))
    recs = [dict(), dict()]
    mod.add_scales(recs, dtk)
    assert recs[0]["btok"].dtype == recs[0]["btok0"].dtype == np.float16 and recs[0]["pos_pre"].dtype == recs[0]["dirv_pre"].dtype == np.float32
    assert recs[1]["btok"].tolist() == [0.75, 1.0] and recs[1]["btok0"].tolist() == [1.5, 2.0] and recs[1]["pos_pre"].tolist() == [[3.0, 4.0], [5.0, 6.0]]
    assert recs[0]["pos_pre"][0, 0] == np.float32(47.3) and abs(float(recs[0]["pos_pre"][0, 0]) - 47.3) < 1e-5 and np.allclose(recs[0]["dirv_pre"], [[0.0, 1.0], [0.6, 0.8]], atol=1e-7)
    none = [dict()]
    mod.add_scales(none, {k: v for k, v in dtk.items() if k != "btok"})
    assert none == [dict()], "a net without a scale adds nothing"


def test_dump():
    from lane_center.evaluation import lane_predict as PR
    check_dump(PR)
    with open(PR.__file__, encoding="utf-8") as fh:
        src = fh.read()
    for what, old, new in (("pos_pre stored as float16", 'astype(np.float32) for k in ("pos_pre", "dirv_pre")', 'astype(np.float16) for k in ("pos_pre", "dirv_pre")'),
                           ("pos_pre of the wrong frame", 'f["pos_pre"], f["dirv_pre"] = (dtk[k][j]', 'f["pos_pre"], f["dirv_pre"] = (dtk[k][0]')):
        assert src.count(old) == 1, old
        mod = types.ModuleType(PR.__name__ + "_mutant")
        mod.__file__ = PR.__file__
        exec(compile(src.replace(old, new), PR.__file__, "exec"), mod.__dict__)
        must_fail(check_dump, mod)
        print(f"  mutant fails: {what}")


def test_toy():
    check(CE)
    g = CE.lane_truth(graph())
    assert g["forks"].tolist() == [[0.0, 0.0]] and len(g["polys"]) == 1 and CE.lane_truth(dict(pieces=[], areas={}, events=[])) is None, "a split is a fork, a stop is not"
    for what, (old, new) in MUTANTS.items():
        must_fail(check, mutant(old, new))
        print(f"  mutant fails: {what}")


def check_pixel(mod):
    """the pixel scale (`pixel_z1`, on the loss of the pyramid's maps): with a constant scale b1 the mean scale is b1 whatever the maps are (the weights are normalised per
    frame, the logit goes through `qfuse.scale`), and z1 = mean r / b1 is inversely proportional to it (a residual is divided by the scale, r detached from it); the padding of
    the lines does not enter"""
    torch.manual_seed(0)
    y = np.arange(-40.0, 40.0, 0.5)
    lines = [(np.stack([np.full(len(y), 0.2), y], 1), np.tile([0.0, 1.0], (len(y), 1))), (np.stack([np.full(40, -3.3), y[:40]], 1), np.tile([0.0, 1.0], (40, 1)))]   # frame 2 is shorter
    P = dict(centre1=torch.randn(2, 12, 100, 100), logb1=torch.full((2, 1, 100, 100), QF.raw_of(0.3)))
    a = mod.pixel_z1(P, lines)
    assert abs(a["b1_mean"] - 0.3) < 1e-6 and a["z1"] > 0, a
    b = mod.pixel_z1(dict(P, logb1=torch.full((2, 1, 100, 100), QF.raw_of(0.6))), lines)
    assert abs(b["b1_mean"] - 0.6) < 1e-6 and abs(a["z1"] / b["z1"] - 2.0) < 1e-4, (a, b)
    one = mod.pixel_z1(dict(centre1=P["centre1"][:1], logb1=P["logb1"][:1]), lines[:1])
    assert abs(mod.pixel_z1(dict(centre1=P["centre1"][1:], logb1=P["logb1"][1:]), lines[1:])["z1"] + one["z1"] - 2 * a["z1"]) < 1e-4, "the frames are equal, the padding is not a line"
    g05, t05, m05 = mod.pad_lines(lines)
    assert g05.shape == (2, 160, 2) and m05.sum(1).tolist() == [160.0, 40.0] and float(g05[1, 40:].min()) == 1e4


def test_run():
    """a run folder with the dump of the toy and a model.pt: `evaluate` reads it (no check against the cache: the toy has none), writes calib_eval.json, and refuses a
    run without a token scale and a dump without one"""
    with tempfile.TemporaryDirectory() as tmp:
        run = os.path.join(tmp, "toy")
        os.makedirs(run)
        torch.save(dict(args=dict(seed=0), state={"sigma_common": torch.tensor(math.log(C))}, b_args={}), os.path.join(run, "model.pt"))
        with open(os.path.join(run, "token_val_live.pkl"), "wb") as fh:
            pickle.dump(dict(meta=dict(run="toy", live=True), frames=frames()), fh)
        res = CE.evaluate("toy", tmp, read=CE.read_plain, graph_of=lambda token: CE.lane_truth(graph()))
        with open(os.path.join(run, "calib_eval.json"), encoding="utf-8") as fh:
            assert json.load(fh) == json.loads(json.dumps(res)), "the file is not the result"
        assert abs(res["b_common"] - C) < 1e-6 and "pixel" not in res and res["samples"] == 5 * S
        os.makedirs(os.path.join(tmp, "plain"))
        torch.save(dict(args=dict(seed=0), state={}, b_args={}), os.path.join(tmp, "plain", "model.pt"))
        must_fail(CE.evaluate, "plain", tmp, read=CE.read_plain)                                      # a head without sigma_common
        bad = frames()
        del bad[0]["btok"]
        with open(os.path.join(run, "token_val_live.pkl"), "wb") as fh:
            pickle.dump(dict(meta=dict(run="toy", live=True), frames=bad), fh)
        must_fail(CE.evaluate, "toy", tmp, read=CE.read_plain, graph_of=lambda token: CE.lane_truth(graph()))   # a dump without btok
        try:
            CE.check_frames(bad)
        except LaneError as e:
            assert "tok_sigma" in str(e), e
        else:
            raise AssertionError("a dump without btok was accepted")


def check_pix_gate(mod):
    """`evaluate` asks for the pixel scale of a run whose head reads it (`sigma_pix` of its args) and of no other: a run of `--tok-sigma-pix 0` on a B' WITH `pix_sigma` has a head
    without the pixel input, its `calib_eval.json` holds no `pixel`"""
    with tempfile.TemporaryDirectory() as tmp:
        run = os.path.join(tmp, "toy")
        os.makedirs(run)
        with open(os.path.join(run, "token_val_live.pkl"), "wb") as fh:
            pickle.dump(dict(meta=dict(run="toy", live=True), frames=frames()), fh)
        asked = []
        for sigma_pix in (0, 1):
            torch.save(dict(args=dict(seed=0, sigma_pix=sigma_pix), state={"sigma_common": torch.tensor(math.log(C))}, b_args=dict(pix_sigma=1)), os.path.join(run, "model.pt"))
            del asked[:]
            res = mod.evaluate("toy", tmp, read=mod.read_plain, graph_of=lambda token: mod.lane_truth(graph()), pixel=lambda r, ck, runs: asked.append(r) or dict(frames=0, z1=1.0, b1_mean=0.3))
            assert ("pixel" in res) == bool(sigma_pix) and len(asked) == sigma_pix, (sigma_pix, sorted(res), asked)


def test_pix_gate():
    check_pix_gate(CE)
    must_fail(check_pix_gate, mutant('if ck["args"].get("sigma_pix"):', 'if ck.get("b_args", {}).get("pix_sigma"):'))              # the gate read from B' (the old one)
    print("  mutant fails: the pixel scale asked of a head that does not read it")


if __name__ == "__main__":
    test_toy()
    test_dump()
    test_run()
    test_pix_gate()
    print("test_calib ok: the toy dump (six links) gives the hand numbers - z, cover b / 2 b, rank correlation by zone, the raw scale, the tokens, the wiring entropy; "
          f"{len(MUTANTS)} mutants fail; the pass line; the pixel scale, asked only of a head that reads it; the file of a run, the refusals; the pre-snap curve and the snap's shift; the dump's fields")
