"""Tests of the lane network as one module (`net/model/lane_net.py`: `LaneNet`, `live_tokens`, `pair_gate`) and of the data of its live token path (`net/prep/lane_live_data.py`).

    python -P -m lane_center.net.tests.test_lane_net                                                   # the selftest, the real-data commands, then the hand mutants (5 - 7 minutes in all, 2026-11-30; left out when the
                                                                                                       # same sources killed them all before: `mutant.unless_passed`, MUTANTS_FRESH=1 runs them)
    python -P -m lane_center.net.tests.test_lane_net selftests                                         # the selftest and the real-data commands only
    python -P -m lane_center.net.tests.test_lane_net selftest                                          # no cache, no GPU (a toy `QGraph`)
    python -P -m lane_center.net.tests.test_lane_net check   [--split val] [--seed 0] [--n 20]         # the guards, the frame order and the checkpoint of the cache; node_targets against the maps of `lane_gt_data.QData`, bit for bit
    python -P -m lane_center.net.tests.test_lane_net fixture [--split val] [--n 40] [--seeds 0 1] [--gpu] [--bs 4] [--out FILE]      # features -> tokens -> labels against the cache (`PTokData`), field by field; --gpu: must be bit for bit (exit 1 otherwise)
    python -P -m lane_center.net.tests.test_lane_net grad    [--split val] [--seed 0] [--n 2] [--head e373_cb_s0]                    # the gradient check on real frames with the real B' (CPU)

selftest (a toy `QGraph` on the CPU): the node targets by hand, the live selection against `select_tokens`, the graph and its gradient at the chosen cells, the labels and the values of tokens_np by hand, the pair gate, the PMAX
overflow, the loader and its guards, `compare_frame` / `_vs_cache`, the freezing, tokens + labelled = live, the head reads only its inputs, the gradient check (the head's loss reaches every node-head tensor and no frozen
stage), the pyramid group, and features -> graph: `LaneNet.graph` is the read-out of the predict path's records, a checkpoint loads back strictly (`from_checkpoint`); the sigma chain (`_t_chain`: `fused` and `delivered`
on a hand toy, the snap of the FUSED positions, the pixel scale at the token, a chain run's checkpoint).
A mutant = one textual change of lane_net.py (N), lane_live_data.py (D) or of the comparison code of this file (T); the mutated copy stands in for its module (`mutant.py`) while a child runs `selftest`, four at a time. A mutant
counts as KILLED only when the child's own output shows an AssertionError (or `refuses`' "accepted although it must be refused"), or, for a mutant that is killed by a crash on purpose, the error text named in its last field; any
other non-zero exit is reported as CRASHED and fails the test, like a mutant that survives. An unmutated copy of each of the three must pass first.
The real-data commands need the token caches (VAL and TRAIN of B' seeds 0 and 1) and the node-table cache; `fixture --gpu` is run by hand (the GPU): its rule is below.

GPU FIXTURE ACCEPTANCE (a DIAGNOSTIC: it feeds no verdict): PASS = on the first --n frames in batches of --bs 4 (as the cache build; n a multiple of 4), for EVERY seed given, in BOTH parts (`labels` = the label step on the
cached tokens, `live` = the whole path features -> tokens -> labels): the K cells are the same ORDERED list on every frame and every field of `compare_frame` is exactly zero. A difference in the `labels` part is a BUG on every
machine and batch size (no model is involved). A difference in `live` alone: look at the environment first (the json `env`: torch / CUDA / cuDNN / GPU, the checkpoint sha; another GPU model, memory pressure, --bs other than 4:
cuDNN picks its algorithms by shape, at bs 8 tok differs by two float16 ulps and a Matrix-NMS neighbour order may flip). On the CPU the forward of B' differs from the GPU-made cache by more than float noise (pos 2e-3 m);
only the `labels` part decides there."""
import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch

from lane_center.training import bflc_paths as BP
from lane_center.net.model import jtok as JT
from lane_center.net.model import jtoken as JK
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.model import lane_net as LN
from lane_center.net.prep import lane_ptok_data as LP
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import lane_tokcache as LC
from lane_center.net.loss import loss_jtoken as LJK
from lane_center.net.loss import loss_qgraph as LQG
from lane_center.net.model import qfuse as QF
from lane_center.net.model import qgraph as QG
from lane_center.net.model import qlearn as QL
from lane_center.net.model import qsnap as QS
from lane_center.net.model import qthin as QTH
from lane_center.net.prep import qtargets as QT
from lane_center.net.tests import mutant as MU

NP_KEYS = ("pos", "dirv", "e_p", "flags_p", "s_p")                                                     # the float fields of `tokens_np` (what the read-out writer reads; plus cell and valid)
STATS = ("n_gt", "n_gt_assigned", "n_links", "n_links_c", "gt_out", "n_nosrc", "n_reach", "n_pairs", "n_conflict", "n_valid", "n_deliv", "n_deliv_near", "n_gt_deliv_cov", "n_e50_in")      # per-frame counts of a label dict, as the cache stores them


# The token path on the CPU against the GPU-made cache (values that do not come from this code): the same cells but for a few at the budget's edge, the fields of the common cells within
# 4 - 5 times the float gap of the CPU against the GPU's convolution rounding (measured 2026-11-17 and 2026-11-28 on 16 - 40 VAL frames of both seeds: 512 common cells, tok 1.56e-2 = two
# float16 ulps, pos 1.4e-3 m, dirv 1.5e-2, e_raw 2.9e-3, s 2.3e-2, uout / uin 2.0e-2, flags 1.8e-2). A wrong cell is 2 m off, a swapped field differs by about 1. The damped existence `e`
# has no bound: one Matrix-NMS neighbour order may flip (up to 1.2).
CPU_TOL = dict(tok=6.3e-2, pos=1e-2, dirv=0.1, e_raw=2e-2, s=0.1, uout=0.1, uin=0.1, flags=0.1)
CPU_COMMON = 508


def live_close(agg):
    """the `live` summary of a seed (`_summary`) within CPU_TOL of the cache"""
    return agg["common_min"] >= CPU_COMMON and all(agg["floats"][k] <= v for k, v in CPU_TOL.items())


def labelled_batch(tk, tables, token, row, K, gate=True):
    """`lane_live_data.live_batch` with the pair gate of the tokens, as `LaneNet.labelled` calls it"""
    return LLD.live_batch(tk, tables, token, row, K, LN.pair_gate(tk, K) if gate else None)


# ------------------------------------------------------------------------------------------------------------------------------ check: the frames and the node targets
def check(split="val", seed=0, ident="e292_a", n=20, log=print):
    """the guards and the order of the cache (LiveData asserts them), the cache's checkpoint (`check_run_sha`), then `node_targets(table)` against the maps of the `lane_gt_data.QData` item of the same frame (the loader B' was trained with), bit for bit, on n evenly
    spaced frames -> dict"""
    ds = LLD.LiveData(split, seed, ident)
    LLD.check_run_sha(LP.cache_dir(split, seed, ident), f"runs/{ident}_s{seed}")
    idx = np.linspace(0, len(ds) - 1, n).astype(int)
    bad = {k: 0 for k in LLD.NODE_KEYS}
    for i in idx:
        want, got = ds.td.qd[int(i)], LLD.node_targets(ds.td.table(int(i)))
        assert want["token"] == ds.tokens[i] and int(want["row"]) == ds.rows[i], f"frame {i}: QData is on another frame"
        for k in LLD.NODE_KEYS:
            bad[k] += int(not (want[k].numpy().dtype == got[k].dtype and np.array_equal(want[k].numpy(), got[k])))
    res = dict(split=split, seed=seed, frames=len(ds), checked=len(idx), differing_frames=bad, ok=not any(bad.values()))
    log(f"{split}: {len(ds)} frames = the rows / tokens of the cache of B' seed {seed} in its order, the cache was made from runs/{ident}_s{seed}/model.pt" + (", VAL = data/splits.json['val']" if split == "val" else ""))
    log(f"node targets vs QData on {len(idx)} frames: " + ", ".join(f"{k} {'equal' if not v else str(v) + ' DIFFER'}" for k, v in bad.items()))
    return res


# ------------------------------------------------------------------------------------------------------------------------------ fixture: the live batch against the cache
def compare_frame(a, w):
    """two versions of one frame (numpy dicts: the LLD.GRAPH_KEYS (K, ...), valid, ytype (K,), y, ylong, yscale (K, K, ...), gt_out, cell (K,) = the flat cells of the tokens, label = dict gt_id, gd, gt_flags, gt_aux (K, ...), tnp = the `tokens_np` fields NP_KEYS and
    valid (K, ...) that the read-out writer reads) -> dict. The tokens are matched by their CELL (a float-noise swap of two neighbours in the ranking or at the budget's edge must not misalign the fields); same_order = the K cells are the same list; common /
    only_a / only_w = the cells in both lists / in one only; floats = the largest absolute difference per field over the common cells (NaN = NaN counts as equal), ints = the number of differing entries (the pair fields over pairs of common cells)"""
    ia, iw = {int(c): k for k, c in enumerate(a["cell"])}, {int(c): k for k, c in enumerate(w["cell"])}
    com = sorted(set(ia) & set(iw))
    ja, jw = np.array([ia[c] for c in com], int), np.array([iw[c] for c in com], int)
    tok = lambda d, k, j: np.asarray(d[k])[j]  # noqa: E731
    pair = lambda d, k, j: np.asarray(d[k])[np.ix_(j, j)]  # noqa: E731
    gap = lambda x, y: float(np.where(np.isnan(x) & np.isnan(y), 0.0, np.where(np.isnan(x) | np.isnan(y), np.inf, np.abs(x.astype(np.float64) - y.astype(np.float64)))).max(initial=0.0))  # noqa: E731   (one NaN: inf)
    floats = {k: gap(tok(a, k, ja), tok(w, k, jw)) for k in LLD.GRAPH_KEYS}
    floats.update(yscale=gap(pair(a, "yscale", ja), pair(w, "yscale", jw)), gd=gap(tok(a["label"], "gd", ja), tok(w["label"], "gd", jw)))
    floats.update({"np_" + k: gap(tok(a["tnp"], k, ja), tok(w["tnp"], k, jw)) for k in NP_KEYS})
    ints = {k: int((tok(a, k, ja) != tok(w, k, jw)).sum()) for k in ("valid", "ytype")}
    ints.update({k: int((pair(a, k, ja) != pair(w, k, jw)).sum()) for k in ("y", "ylong")})
    ints.update(label=sum(int((tok(a["label"], k, ja) != tok(w["label"], k, jw)).sum()) for k in ("gt_id", "gt_flags", "gt_aux")), gt_out=int(a["gt_out"] != w["gt_out"]), np_valid=int((tok(a["tnp"], "valid", ja) != tok(w["tnp"], "valid", jw)).sum()))
    return dict(same_order=bool(np.array_equal(a["cell"], w["cell"])), common=len(com), only_a=len(ia) - len(com), only_w=len(iw) - len(com), floats=floats, ints=ints)


def _vs_cache(got, pt, idx):
    """compare_frame of every frame j of the batch `got` (token fields, labels, `tokens_np`, `label`, `lab`) with the cache item pt[idx[j]] -> (the results, the number of frames with the same cell list whose label counts (`lab`) differ from the cache's)"""
    cpu = lambda t: t.detach().cpu().numpy()  # noqa: E731
    out, stats = [], 0
    for j, i in enumerate(idx):
        live = {k: cpu(got[k])[j] for k in LLD.GRAPH_KEYS + ("valid", "ytype", "y", "ylong", "yscale")}
        live.update(gt_out=int(got["gt_out"][j]), cell=got["tokens_np"][j]["cell"], label={k: cpu(v)[j] for k, v in got["label"].items()}, tnp={k: got["tokens_np"][j][k] for k in NP_KEYS + ("valid",)})
        o = pt[i]
        out.append(compare_frame(live, dict({k: o[k] for k in live if k not in ("gt_out", "cell", "label", "tnp")}, gt_out=o["gt_out"], cell=o["tokens_np"]["cell"], label=o["label"], tnp=o["tokens_np"])))
        stats += int(out[-1]["same_order"] and any(got["lab"][j][k] != pt.c.f[k][i] for k in STATS))
    return out, stats


def _summary(cmp, stats):
    agg = dict(frames=len(cmp), same_order=sum(c["same_order"] for c in cmp), common_min=min(c["common"] for c in cmp), only_live_max=max(c["only_a"] for c in cmp), only_cache_max=max(c["only_w"] for c in cmp),
               floats={k: float(np.max([c["floats"][k] for c in cmp])) for k in cmp[0]["floats"]}, ints={k: sum(c["ints"][k] for c in cmp) for k in cmp[0]["ints"]}, frames_with_other_label_counts=stats)
    agg["exact"] = agg["same_order"] == len(cmp) and not any(agg["floats"].values()) and not any(agg["ints"].values()) and not stats
    return agg


def fixture(split="val", n=40, seeds=(0, 1), gpu=False, ident="e292_a", bs=4, log=print):
    """the first n frames of the split, B' of every seed in `seeds`, against the cache (`PTokData`) by `compare_frame`, in batches of `bs` (4 = the batches of the cache build), frozen B' in eval mode under no_grad. Two parts per seed: `labels` = the label step on
    the CACHED tokens (no model: must be exactly the cache's labels on every machine and every bs) and `live` = the whole live path (on the GPU at bs 4 it must be exactly the cache; on the CPU the forward of B' differs from the GPU-made cache by more than float
    noise: the numbers say how much). exact = the K cells are the same list on every frame and every difference is zero -> dict (`ok` = both parts exact for every seed; `env` = the versions, the GPU, the cache's checkpoint sha, bs, n; `parity_at_cache_bs` = bs 4)"""
    assert n > 0 and len(seeds) > 0 and bs > 0, f"nothing to compare: n {n}, seeds {list(seeds)}, bs {bs}"
    assert n % bs == 0 or not gpu, f"--gpu: n {n} is not a multiple of bs {bs}: a short last batch is not a batch of the cache build"
    dev = "cuda" if gpu else "cpu"
    assert not gpu or torch.cuda.is_available(), "--gpu: no GPU visible"
    res, shas = {}, {}
    for s in seeds:
        shas[s] = LLD.check_run_sha(LP.cache_dir(split, s, ident), f"runs/{ident}_s{s}")
        src = LN.LaneNet(LN.load_b(BP.resolve(f"runs/{ident}_s{s}")), K=512).to(dev).eval()
        ds, pt = LLD.LiveData(split, s, ident), LP.PTokData(split, s, ident)
        assert n <= len(ds) and pt.rows[:n] == ds.rows[:n] and pt.tokens[:n] == ds.tokens[:n] and pt.K == src.K, "the cache is not the frames / K of the live source"
        cmp = dict(labels=[], live=[])
        stats, secs = dict(labels=0, live=0), []
        for i0 in range(0, n, bs):
            idx = list(range(i0, min(i0 + bs, n)))
            b = LLD.collate([ds[i] for i in idx])
            cached = {k: torch.from_numpy(np.stack([np.array(pt.c.f[k][i]) for i in idx])) for k in ("cell", "valid", "pos", "dirv", "e_p", "flags_p", "s_p")}
            lb, labs, _ = LLD.label_batch(cached, b["table"], b["token"], b["row"], pt.K, LN.pair_gate(cached, pt.K))                     # the label step on the cache's own tokens
            want = LP.collate([pt[i] for i in idx])
            r, st = _vs_cache(dict(want, **lb, lab=labs), pt, idx)
            cmp["labels"] += r
            stats["labels"] += st
            with torch.no_grad():
                got = src.live(b["x"], b["table"], b["token"], b["row"])["batch"]
            secs.append(got["label_s"])
            r, st = _vs_cache(got, pt, idx)
            cmp["live"] += r
            stats["live"] += st
        res[s] = {k: _summary(cmp[k], stats[k]) for k in cmp}
        res[s]["live"]["label_s_per_batch_median"] = float(np.median(secs))
        for k, a in res[s].items():
            log(f"seed {s} ({dev}, bs {bs}), {k}: {n} frames, the K cells are the same list on {a['same_order']}; cells in both lists >= {a['common_min']}, in one only <= {a['only_live_max']} (live) / {a['only_cache_max']} (cache); exact: {a['exact']}")
            log("   largest |diff| over the common cells: " + ", ".join(f"{c} {v:.2e}" for c, v in a["floats"].items()))
            log("   differing entries: " + ", ".join(f"{c} {v}" for c, v in a["ints"].items()) + f"; frames with other label counts {a['frames_with_other_label_counts']}"
                + (f"; label loop {a['label_s_per_batch_median'] * 1000:.0f} ms per batch of {bs}" if k == "live" else ""))
    env = dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0) if gpu else None, run_sha={str(s): v for s, v in shas.items()}, bs=bs, n=n, split=split, device=dev)
    log("environment: " + json.dumps(env) + ("" if bs == 4 else f"; bs {bs} is not the batch size of the cache build (4): a difference here may be the batch-size dependence of cuDNN, parity at bs 4 is the claim of the acceptance rule"))
    return dict(res, ok=all(a["exact"] for r in res.values() for a in r.values()), labels_ok=all(r["labels"]["exact"] for r in res.values()), live_close=all(live_close(r["live"]) for r in res.values()), device=dev, env=env, parity_at_cache_bs=bs == 4)


def gradient_check(src, head, b):
    """the gradient check of the card on one batch `b` of `collate` (x, table, token, row, targets); `src` a `LaneNet` without a head whose node head trains, `head` a `jtoken.JTokenHead` (it needs its `live_inputs` option). (1) With `live_inputs` False (the champion's default: `jtoken._const` cuts the
    inputs at the batch) the head's loss gives the node head no gradient. (2) With `live_inputs` True it reaches EVERY node-head parameter and no frozen one. (3) B''s own loss reaches the node head on its own. (4) An AdamW step on both groups leaves the pyramid (weights
    and buffers) as it was. -> dict(head_loss, b_loss, params, grad_norm_from_head, grad_norm_from_b: the norms of the node head's GRADIENT from each loss; the card's secondary number is the share of the parameter UPDATE norm, which Adam rescales per
    parameter: not the same). The step trains `src` and `head` and leaves `head.live_inputs` True: pass throw-away copies"""
    assert hasattr(head, "live_inputs"), "the head has no `live_inputs` option (jtoken.JTokenHead)"
    args = (b["x"], b["table"], b["token"], b["row"])
    opt = torch.optim.AdamW([dict(params=list(head.parameters()), lr=1e-3), dict(params=src.trainable(), lr=1e-3)])
    states = {n: v.clone() for n, v in src.b.pyr.state_dict().items()}
    norm = lambda: float(torch.sqrt(sum((p.grad.double() ** 2).sum() for p in src.trainable())))  # noqa: E731

    def head_step(live):
        opt.zero_grad(set_to_none=True)
        out = src.live(*args)
        assert int(out["batch"]["y"].sum()) > 0, "the batch gives the head positive pairs"
        head.live_inputs = live
        loss, info = LJK.jtoken_loss(head(out["batch"]), out["batch"])
        loss.backward()
        return loss, info

    head_step(live=False)
    assert all(p.grad is None for p in src.trainable()), "a head that cuts its inputs (`live_inputs` False) gives B' no gradient"
    loss, info = head_step(live=True)
    dead = [n for n, p in src.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]
    assert not dead and info["pos_pairs"] > 0, f"the head's loss does not reach the node head's {dead}"
    assert not [n for n, p in src.named_parameters() if not n.startswith("b.nodes.") and (p.requires_grad or p.grad is not None)], "the frozen stages got a gradient"
    g_head = norm()
    opt.zero_grad(set_to_none=True)
    lb, ib = LQG.node_loss(src.live(*args)["no"], b["targets"])                                                              # B''s own loss reaches the node head on its own
    lb.backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in src.trainable()) and sorted(ib) == ["dir", "e", "flags", "off", "s", "u"]
    g_b = norm()
    opt.step()
    assert all(torch.equal(states[n], v) for n, v in src.b.pyr.state_dict().items()), "the pyramid (weights and statistics) changed in a training step"
    return dict(head_loss=float(loss), b_loss=float(lb), params=len(src.trainable()), grad_norm_from_head=g_head, grad_norm_from_b=g_b)


def grad(split="val", seed=0, n=2, head=None, ident="e292_a", log=print):
    """`gradient_check` on the first n real frames: the real B' of `seed` on the CPU, the head = a fresh `JTokenHead` or the run `runs/<head>` (the champion's stage-1 head `e373_cb_s0`). It reports the head's share of the GRADIENT norm on the node head at step 0 on a few frames: a
    guide to the size of the head's pull, not the card's secondary number (the share of the parameter UPDATE norm: Adam rescales every parameter's step, so the two differ)"""
    ds = LLD.LiveData(split, seed, ident)
    if head:
        hd = LN.load_head(head, "cpu")[0]
    else:
        hd = JK.JTokenHead()
    r = gradient_check(LN.LaneNet(LN.load_b(BP.resolve(f"runs/{ident}_s{seed}")), K=512, train_nodes=True), hd, LLD.collate([ds[i] for i in range(n)]))
    share = r["grad_norm_from_head"] / (r["grad_norm_from_head"] + r["grad_norm_from_b"])
    log(f"{split} {n} frames, B' seed {seed}, head {head or 'fresh'}: head loss {r['head_loss']:.3f}, B's node loss {r['b_loss']:.3f}; all {r['params']} node-head tensors get a gradient from the head's loss, no frozen stage does, the pyramid is unchanged by a step; "
        f"gradient norm on the node head: from the head's loss {r['grad_norm_from_head']:.3f}, from B's loss {r['grad_norm_from_b']:.3f} (the head's share {share:.3f})")
    return dict(r, share=share)



class _Toy:
    """the stand-in of `TokData` for the selftest: frame i has one GT node at (-9, 2 i + 0.5) and x = i everywhere"""

    def __init__(self, rows, tokens):
        self.rows, self.tokens = list(rows), list(tokens)

    def __getitem__(self, i):
        return dict(toy_table([[-9.0, 2.0 * i + 0.5]], [], []), x=torch.full((39, 4, 4), float(i)).half(), token=self.tokens[i], row=self.rows[i])


def refuses(fn, text):
    """fn must fail with an AssertionError whose message holds `text`; another exception is reported as such, a call that is accepted raises a RuntimeError (which no test catches)"""
    try:
        fn()
    except AssertionError as e:
        assert text in str(e), (text, str(e))
        return
    except Exception as e:
        raise AssertionError(f"raised {type(e).__name__} ({e}) instead of refusing ({text})") from e
    raise RuntimeError(f"accepted although it must be refused ({text})")


def toy_table(pos, links, longs, flags=None):
    """a GT table (the E357 keys) of nodes at `pos`, all heading (1, 0); links = [(src, dst)], longs = their class"""
    pos, M = np.asarray(pos, float).reshape(-1, 2), len(pos)
    return dict(pos=pos, dirv=np.tile([1.0, 0.0], (M, 1)), cell=np.clip(np.floor((pos + QT.HALF) / QT.RES), 0, QT.N - 1).astype(np.int16), flags=np.zeros((M, 8), bool) if flags is None else np.asarray(flags, bool),
                piece=np.zeros(M, np.int32), sstart=np.eye(1, M, 0, dtype=bool)[0] if M else np.zeros(0, bool), src=np.array([a for a, _ in links], np.int32), dst=np.array([b for _, b in links], np.int32),
                long=np.array(longs, bool), scale=np.full((len(links), 2), np.nan), conn=np.zeros(len(links), bool))


def toy_no(B=2, seed=0, rank_cells=((20, 27), (21, 27), (22, 27)), grad=True):
    """node-stage outputs of B frames in which the cells `rank_cells` have the largest existence (logits 5, 4, 3 in that order, all others -8), no offset, heading (1, 0): the tokens of a lane along x, the first at (-9, 5) m. KNOWN values (the
    selftest checks them by hand): the section-start logit s is 2, -1, 0 at those cells and 0 elsewhere, the split flag (channel 2) is 1, 0, -1 there and every flag logit is 0 elsewhere; e_raw, uout, uin and tok are random. The leaves carry a gradient when `grad`"""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    e, s, flags = torch.full((B, 50, 50), -8.0), torch.zeros(B, 50, 50), torch.zeros(B, 8, 50, 50)
    for k, (i, j) in enumerate(rank_cells):
        e[:, i, j], s[:, i, j], flags[:, 2, i, j] = 5.0 - k, (2.0, -1.0, 0.0)[k % 3], (1.0, 0.0, -1.0)[k % 3]
    c = -QT.HALF + (torch.arange(50.0) + 0.5) * QT.RES
    dr = torch.zeros(B, 2, 50, 50)
    dr[:, 0] = 1.0 + 0.1 * r(B, 50, 50).abs()
    no = dict(e=e, e_raw=e + 0.5 * r(B, 50, 50), pos=torch.stack([c.view(50, 1).expand(50, 50), c.view(1, 50).expand(50, 50)])[None].repeat(B, 1, 1, 1), off=torch.zeros(B, 2, 50, 50), dir_raw=dr,
              flags=flags, s=s, uout=r(B, 50, 50), uin=r(B, 50, 50), tok=r(B, 6, 50, 50))
    return {k: v.clone().requires_grad_(grad) for k, v in no.items()}


def _t_targets():
    fl = np.zeros((3, 8), bool)
    fl[1, 2] = fl[2, 0] = True                                                                                  # split, stop
    t = toy_table([[-9.3, 4.2], [-7.0, 5.0], [10.0, 5.0]], [(0, 1), (1, 2)], [False, True], fl)                  # node 0 in cell (20, 27), the second link is long (chord 17 m)
    g = LLD.node_targets(t)
    assert sorted(g) == sorted(LLD.NODE_KEYS) and all(g[k].dtype == np.float32 for k in LLD.NODE_KEYS)
    assert g["exists"].shape == (50, 50) and g["flags"].shape == (8, 50, 50) and g["offset"].shape == (2, 50, 50) and g["dirv"].shape == (2, 50, 50)
    assert np.argwhere(g["exists"] > 0).tolist() == [[20, 27], [21, 27], [30, 27]], "the cell of a node is (floor((x + 50) / 2), floor((y + 50) / 2))"
    assert np.allclose(g["offset"][:, 20, 27], [-0.3, -0.8], atol=1e-6) and np.allclose(g["offset"][:, 21, 27], [0.0, 0.0]), "the offset is pos - the cell centre (x first)"
    assert g["flags"][2, 21, 27] == 1 and g["flags"][0, 30, 27] == 1 and g["flags"].sum() == 2, "split is channel 2, stop channel 0 (qtargets.FLAGS)"
    assert g["sstart"][20, 27] == 1 and g["sstart"].sum() == 1 and np.allclose(g["dirv"][:, 20, 27], [1.0, 0.0]) and g["dirv"][0].sum() == 3
    assert g["uout"][21, 27] == 1 and g["uin"][30, 27] == 1 and g["uout"].sum() == 1 and g["uin"].sum() == 1, "a long link marks its source (uout) and its destination (uin)"
    assert all(float(np.abs(v).sum()) == 0 for v in LLD.node_targets(toy_table(np.zeros((0, 2)), [], [])).values()), "a frame without GT nodes has empty maps"
    # B's loss: a perfect prediction costs almost nothing, a wrong one costs more
    tg = {k: torch.from_numpy(v)[None] for k, v in g.items()}
    ex = tg["exists"]
    no = dict(e=ex * 24 - 12, flags=tg["flags"] * 24 - 12, off=tg["offset"], dir_raw=tg["dirv"] + (1 - ex)[:, None] * torch.tensor([0.0, 1.0]).view(1, 2, 1, 1), s=tg["sstart"] * 24 - 12, uout=tg["uout"] * 24 - 12, uin=tg["uin"] * 24 - 12)
    good, info = LQG.node_loss(no, tg)
    assert float(good) < 0.01 and sorted(info) == ["dir", "e", "flags", "off", "s", "u"], (float(good), info)
    assert float(LQG.node_loss(dict(no, e=-no["e"]), tg)[0]) > 1.0 and float(LQG.node_loss(no, {k: v.transpose(-1, -2) for k, v in tg.items()})[0]) > 0.1


def _t_tokens():
    K = 16
    no = toy_no()
    tk = LN.live_tokens(no, K)
    ref = LC.select_tokens({k: v.detach() for k, v in no.items()}, None, K)
    assert sorted(tk) == sorted(ref) and all(torch.equal(tk[k], ref[k]) for k in ref if k != "tok"), "the live selection is `select_tokens`, bit for bit"
    assert torch.equal(tk["tok"], ref["tok"].float()) and tk["tok"].dtype == torch.float32, "tok = the float16 rounding of the cache, as float32"
    assert tk["cell"][0, :3].tolist() == [20 * 50 + 27, 21 * 50 + 27, 22 * 50 + 27] and tk["valid"][0].tolist() == [True] * 3 + [False] * 13
    assert sorted(LLD.GRAPH_KEYS) == ["dirv", "e", "e_raw", "flags", "pos", "s", "tok", "uin", "uout"] and sorted(LLD.head_inputs(tk)) == sorted(LLD.GRAPH_KEYS + ("valid",)), "the head's inputs: tok, pos, dirv, e, e_raw, s, uout, uin, flags + valid"
    batch = labelled_batch(tk, [toy_table([[-9.0, 5.0]], [], [])] * 2, ["a", "b"], [1, 2], K)
    assert sorted(k for k in batch if k not in ("lab", "label_s")) == sorted(LLD.GRAPH_KEYS + ("valid", "ytype", "y", "ylong", "yscale", "gt_out", "token", "row", "tokens_np", "label"))
    for k in LLD.GRAPH_KEYS:
        assert batch[k].requires_grad and torch.equal(batch[k], ref[k].float() if k == "tok" else ref[k]), k
    assert not any(torch.is_tensor(batch[k]) and batch[k].requires_grad for k in ("valid", "ytype", "y", "ylong", "yscale", "gt_out", "row")), "the labels are constants"
    # the graph reaches every map of B, at the K chosen cells only (the choice itself has no gradient); the gradient of tok is not rounded to float16 (1e-9 would underflow there)
    w = {k: 1.0 + torch.rand(batch[k].shape, generator=torch.Generator().manual_seed(1)) for k in LLD.GRAPH_KEYS}
    (sum((batch[k] * w[k]).sum() for k in LLD.GRAPH_KEYS if k != "tok") + (batch["tok"] * 1e-9).sum()).backward()
    for k_n in ("pos", "dir_raw", "e", "e_raw", "s", "uout", "uin", "flags", "tok"):
        gr = no[k_n].grad
        assert gr is not None and float(gr.abs().sum()) > 0, f"the graph does not reach no['{k_n}']"
        per_cell = gr.abs().flatten(2).amax(1) if gr.dim() == 4 else gr.abs().flatten(1)
        assert (per_cell > 0).sum(1).tolist() == [K, K], f"no['{k_n}']: the gradient is not at exactly the K = {K} chosen cells"
    assert abs(float(no["tok"].grad.abs().max()) / 1e-9 - 1) < 1e-6 and no["tok"].grad.dtype == torch.float32, "the gradient of tok must not be rounded to float16"


def _t_labels():
    B, K = 2, 16
    no = toy_no(B)
    tk = LN.live_tokens(no, K)
    fl = np.zeros((3, 8), bool)
    fl[1, 0], fl[2, 2] = True, True                                                                             # node 1 is a stop, node 2 a split
    tabs = [toy_table([[-9.0, 5.3], [-7.0, 5.0], [-5.0, 4.6]], [(0, 1), (1, 2)], [False, False], fl), toy_table(np.zeros((0, 2)), [], [])]      # the GT nodes lie 0.3 / 0 / 0.4 m from the tokens
    out = labelled_batch(tk, tabs, ["f0", "f1"], [7, 8], K)
    assert out["y"].shape == (B, K, K) and out["y"].dtype == torch.uint8 and out["ylong"].shape == (B, K, K) and out["yscale"].shape == (B, K, K, 2) and out["ytype"].dtype == torch.int64 and out["row"].tolist() == [7, 8]
    lb = out["label"]
    assert lb["gt_id"][0].tolist() == [0, 1, 2] + [-1] * 13 and (lb["gt_id"][1] == -1).all(), "the three tokens take the three GT nodes in the order of their existence"
    assert np.allclose(lb["gd"][0][:3].numpy(), [0.3, 0.0, 0.4], atol=1e-6) and torch.isnan(lb["gd"][0][3:]).all() and torch.isnan(lb["gd"][1]).all(), "gd = the distance of a token to its GT node, NaN without one"
    assert lb["gt_flags"][0][1].tolist() == [True] + [False] * 7 and lb["gt_flags"][0][2].tolist() == [False, False, True] + [False] * 5 and not lb["gt_flags"][0][0].any() and not lb["gt_flags"][0][3:].any() and not lb["gt_flags"][1].any(), "the raw flags of the assigned node"
    assert lb["gt_aux"][0][0].tolist() == [True, False, False] and not lb["gt_aux"][0][1:].any() and not lb["gt_aux"][1].any(), "the section start of node 0; no long link"
    assert out["ytype"][0].tolist() == [1, 4, 2] + [0] * 13 and out["ytype"][1].sum() == 0, "lane point, stop = entry (4), split = fork (2); the padding and the empty frame are type 0"
    assert out["y"][0].nonzero().tolist() == [[0, 1], [1, 2]] and int(out["y"][1].sum()) == 0 and not out["ylong"].any() and torch.isnan(out["yscale"]).all()
    assert out["valid"][0].tolist() == [True] * 3 + [False] * 13 and out["gt_out"].tolist() == [0, 0] and out["token"] == ["f0", "f1"]
    assert out["lab"][0]["n_reach"] == 2 and out["lab"][0]["n_pairs"] == 2 and out["lab"][1]["n_gt"] == 0, "both pairs lie inside the gate of pair_geometry on the live tokens (forward along x)"
    tn = out["tokens_np"][0]
    assert tn["pos"].dtype == np.float64 and tn["cell"].dtype == np.int64 and tn["cell"][:3].tolist() == [1027, 1077, 1127] and np.allclose(tn["pos"][:3], [[-9, 5], [-7, 5], [-5, 5]])
    assert sorted(tn) == ["cell", "dirv", "e_p", "flags_p", "pos", "s_p", "valid"], "no GT field in tokens_np"
    # the values of tokens_np by hand (sigmoid of the toy logits: e 5, 4, 3 then -8; s 2, -1, 0 then 0; split flag 1, 0, -1 then 0; every other flag 0), the headings (1, 0), valid for the first three
    fp = np.full((K, 8), 0.5)
    fp[:3, 2] = [0.73105858, 0.5, 0.26894142]
    assert np.allclose(tn["e_p"][:3], [0.99330715, 0.98201379, 0.95257413], atol=1e-6) and np.allclose(tn["e_p"][3:], 3.3535013e-4, atol=1e-7), "e_p = sigmoid(e) of the whole map, gathered"
    assert np.allclose(tn["s_p"][:3], [0.88079708, 0.26894142, 0.5], atol=1e-6) and np.allclose(tn["s_p"][3:], 0.5, atol=1e-6) and np.allclose(tn["flags_p"], fp, atol=1e-6), "s_p and flags_p = their own sigmoids"
    assert np.allclose(tn["dirv"], [[1.0, 0.0]] * K, atol=1e-6) and tn["valid"].tolist() == [True] * 3 + [False] * 13 and tn["valid"].dtype == bool
    # the long chord class follows the TOKEN chord (12 m), not the table's class of the link; a chord of exactly 8 m is short (long = above 8 m)
    o2 = labelled_batch(LN.live_tokens(toy_no(1, rank_cells=((20, 27), (26, 27))), K), [toy_table([[-9.0, 5.0], [3.0, 5.0]], [(0, 1)], [False])], ["g"], [0], K)
    assert o2["y"][0].nonzero().tolist() == [[0, 1]] and bool(o2["ylong"][0, 0, 1]) and int(o2["ylong"].sum()) == 1
    o4 = labelled_batch(LN.live_tokens(toy_no(1, rank_cells=((20, 27), (24, 27))), K), [toy_table([[-9.0, 5.0], [-1.0, 5.0]], [(0, 1)], [False])], ["i"], [0], K)
    assert o4["y"][0].nonzero().tolist() == [[0, 1]] and not o4["ylong"].any(), "a chord of exactly 8 m is short"
    # a GT node that no token covers: the link into it is lost (gt_out counts it before the contraction)
    o3 = labelled_batch(LN.live_tokens(toy_no(1), K), [toy_table([[-9.0, 5.0], [-7.0, 5.0], [-7.0, 40.0]], [(0, 1), (1, 2)], [False, True])], ["h"], [0], K)
    assert o3["gt_out"].tolist() == [1] and o3["lab"][0]["gt_out"] == 1 and o3["lab"][0]["n_links"] == 2 and o3["lab"][0]["n_links_c"] == 1
    # the pair gate only feeds statistics: without it y, ylong, yscale, valid, ytype and gt_out are the same
    og = labelled_batch(tk, tabs, ["f0", "f1"], [7, 8], K, gate=False)
    for k in ("valid", "ytype", "y", "ylong", "yscale", "gt_out"):
        assert np.array_equal(og[k].numpy(), out[k].numpy(), equal_nan=True), f"{k} differs without the gate"
    assert og["lab"][0]["n_reach"] == 0 and og["lab"][0]["n_pairs"] == 2 and not og["lab"][0]["ypair_gate"].any() and out["lab"][0]["ypair_gate"][:2].all(), "gate=False: no pair is counted as reachable, nothing else changes"
    # a frame over PMAX target pairs is named, with its token and its count (the trainer decides)
    pmax, LC.PMAX = LC.PMAX, 1
    try:
        labelled_batch(tk, [tabs[1], tabs[0]], ["fa", "fb"], [8, 7], K)                                              # the second frame has two pairs, the first none
        raise RuntimeError("accepted although it must be refused (more target pairs than PMAX)")
    except (LLD.LabelOverflow, LC.PairOverflow) as e:
        assert isinstance(e, LLD.LabelOverflow) and e.token == "fb" and e.pairs == 2 and isinstance(e, RuntimeError) and "exceed PMAX" in str(e), repr(e)
    finally:
        LC.PMAX = pmax


def _t_data():
    import tempfile
    with open(os.path.join(BP.ROOT, "data", "splits.json")) as fh:
        rows = json.load(fh)["val"]
    toks = [f"t{i}" for i in range(len(rows))]
    ds = LLD.LiveData("val", 0, td=_Toy(rows, toks))
    assert len(ds) == len(rows) and ds[5]["token"] == "t5" and ds[5]["row"] == rows[5] and float(ds[5]["x"].float().mean()) == 5.0 and float(ds[5]["table"]["pos"][0, 1]) == 10.5, "item i is frame i"
    b = LLD.collate([ds[3], ds[4]])
    assert b["x"].shape == (2, 39, 4, 4) and b["row"].tolist() == [rows[3], rows[4]] and b["token"] == ["t3", "t4"] and len(b["table"]) == 2 and sorted(b["targets"]) == sorted(LLD.NODE_KEYS)
    assert [float(t["pos"][0, 1]) for t in b["table"]] == [6.5, 8.5], "table[i] is the table of frame i"
    assert b["targets"]["exists"].shape == (2, 50, 50) and b["targets"]["exists"][0].nonzero().tolist() == [[20, 28]] and b["targets"]["exists"][1].nonzero().tolist() == [[20, 29]], "targets[i] belong to frame i"
    refuses(lambda: LLD.LiveData("val", 0, td=_Toy(rows[::-1], toks)), "VAL cache are not data/splits.json['val']")                   # the TEST guard
    refuses(lambda: LLD.LiveData("val", 0, td=_Toy(rows[:-1], toks[:-1])), "VAL cache are not data/splits.json['val']")
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "frames.json"), "w") as fh:
            json.dump(dict(rows=[1, 2, 3], tokens=["a", "b", "c"]), fh)
        LLD.check_order(d, [1, 2, 3], ["a", "b", "c"])
        refuses(lambda: LLD.check_order(d, [1, 3, 2], ["a", "b", "c"]), "not the frames of this data")                  # the rows alone, the tokens alone
        refuses(lambda: LLD.check_order(d, [1, 2, 3], ["a", "c", "b"]), "not the frames of this data")
        refuses(lambda: LLD.check_order(d, [1, 2], ["a", "b"]), "not the frames of this data")
        with open(os.path.join(d, "frames.json"), "w") as fh:                                                      # LiveData itself runs the order check (here against an injected cache directory)
            json.dump(dict(rows=rows, tokens=toks), fh)
        LLD.LiveData("val", 0, td=_Toy(rows, toks), cache_dir=d)
        refuses(lambda: LLD.LiveData("val", 0, td=_Toy(rows, toks[::-1]), cache_dir=d), "not the frames of this data")
        os.makedirs(os.path.join(d, "run"))                                                                        # the checkpoint of the cache: sha256("abc") starts ba7816bf8f01cfea
        with open(os.path.join(d, "run", "model.pt"), "wb") as fh:
            fh.write(b"abc")
        with open(os.path.join(d, "meta.json"), "w") as fh:
            json.dump(dict(run_sha="ba7816bf8f01cfea"), fh)
        assert LLD.check_run_sha(d, os.path.join(d, "run")) == "ba7816bf8f01cfea"
        with open(os.path.join(d, "meta.json"), "w") as fh:
            json.dump(dict(run_sha="0123456789abcdef"), fh)
        refuses(lambda: LLD.check_run_sha(d, os.path.join(d, "run")), "is not the checkpoint that the cache")


def _t_compare():
    K = 6
    rng = np.random.default_rng(0)
    pair = lambda *s: rng.random(s).astype(np.float32)  # noqa: E731
    a = dict(tok=pair(K, 64), pos=pair(K, 2), dirv=pair(K, 2), e=pair(K), e_raw=pair(K), s=pair(K), uout=pair(K), uin=pair(K), flags=pair(K, 8), valid=np.arange(K) < 4, ytype=np.arange(K) % 3, y=(pair(K, K) > 0.7).astype(np.uint8),
             ylong=pair(K, K) > 0.8, yscale=np.where(pair(K, K, 2) > 0.5, pair(K, K, 2), np.nan).astype(np.float32), gt_out=1, cell=np.arange(K) * 7 + 3,
             label=dict(gt_id=np.arange(K, dtype=np.int32) - 2, gd=np.where(np.arange(K) > 1, pair(K), np.nan).astype(np.float32), gt_flags=pair(K, 8) > 0.5, gt_aux=pair(K, 3) > 0.5),
             tnp=dict(pos=pair(K, 2).astype(np.float64), dirv=pair(K, 2).astype(np.float64), e_p=pair(K).astype(np.float64), flags_p=pair(K, 8).astype(np.float64), s_p=pair(K).astype(np.float64), valid=np.arange(K) < 4))
    cp = lambda d: {k: (cp(v) if isinstance(v, dict) else np.copy(v)) for k, v in d.items()}  # noqa: E731
    c = compare_frame(a, cp(a))
    assert c["same_order"] and c["common"] == K and c["only_a"] == c["only_w"] == 0 and not any(c["floats"].values()) and not any(c["ints"].values()), "a frame equals its copy (NaN = NaN)"
    perm = np.array([3, 0, 5, 1, 4, 2])                                                                          # the same tokens in another order: aligned by cell, nothing differs
    w = dict(cp(a), cell=a["cell"][perm], label={k: v[perm] for k, v in a["label"].items()}, tnp={k: v[perm] for k, v in a["tnp"].items()})
    for k in ("tok", "pos", "dirv", "e", "e_raw", "s", "uout", "uin", "flags", "valid", "ytype"):
        w[k] = a[k][perm]
    for k in ("y", "ylong", "yscale"):
        w[k] = a[k][np.ix_(perm, perm)]
    c = compare_frame(a, w)
    assert not c["same_order"] and c["common"] == K and not any(c["floats"].values()) and not any(c["ints"].values()), "a reordering is not a difference"
    for k, edit, field, kind in (("tok", lambda d: d["tok"].__setitem__((2, 5), d["tok"][2, 5] + 0.5), "tok", "floats"), ("e", lambda d: d["e"].__setitem__(3, d["e"][3] + 1.0), "e", "floats"),
                                 ("y", lambda d: d["y"].__setitem__((1, 3), 1 - d["y"][1, 3]), "y", "ints"), ("ytype", lambda d: d["ytype"].__setitem__(4, 9), "ytype", "ints"),
                                 ("valid", lambda d: d["valid"].__setitem__(0, False), "valid", "ints"), ("ylong", lambda d: d["ylong"].__setitem__((2, 2), ~d["ylong"][2, 2]), "ylong", "ints"),
                                 ("gt_id", lambda d: d["label"]["gt_id"].__setitem__(1, 77), "label", "ints"), ("gt_out", lambda d: d.__setitem__("gt_out", 2), "gt_out", "ints"),
                                 ("yscale", lambda d: d["yscale"].__setitem__((0, 0, 0), np.nan if not np.isnan(d["yscale"][0, 0, 0]) else 0.5), "yscale", "floats"),
                                 ("np_e_p", lambda d: d["tnp"]["e_p"].__setitem__(2, d["tnp"]["e_p"][2] + 0.5), "np_e_p", "floats"), ("np_s_p", lambda d: d["tnp"]["s_p"].__setitem__(3, 0.123), "np_s_p", "floats"),
                                 ("np_flags_p", lambda d: d["tnp"]["flags_p"].__setitem__((1, 4), 0.99), "np_flags_p", "floats"), ("np_dirv", lambda d: d["tnp"]["dirv"].__setitem__((2, 0), 9.0), "np_dirv", "floats"),
                                 ("np_pos", lambda d: d["tnp"]["pos"].__setitem__((4, 1), 9.0), "np_pos", "floats"), ("np_valid", lambda d: d["tnp"]["valid"].__setitem__(1, False), "np_valid", "ints")):
        w = cp(a)
        edit(w)
        c = compare_frame(a, w)
        got = c[kind].get(field)
        assert got is not None and got != 0 and (kind == "floats" or got == 1) and sum(1 for f_ in c["floats"].values() if f_ != 0) + sum(1 for i_ in c["ints"].values() if i_ != 0) == 1, (k, c)
    w = cp(a)
    w["tok"][2, 5] += 0.25
    assert abs(compare_frame(a, w)["floats"]["tok"] - 0.25) < 1e-6
    w = cp(a)                                                                                                    # another token at the edge of the budget: counted, and its own fields are not compared
    w["cell"][5], w["tok"][5], w["ytype"][5] = 999, 9.0, 5
    c = compare_frame(a, w)
    assert c["common"] == K - 1 and c["only_a"] == 1 and c["only_w"] == 1 and not any(c["floats"].values()) and c["ints"]["ytype"] == 0 and not c["same_order"]


def _toy_model(seed=0):
    torch.manual_seed(seed)
    m = QG.QGraph(width=16, f05=16, d=64, soft_nms=["mnms", 1.75, 0.1])                                         # d = 64: the node token of the real B' (the head reads 64 channels)
    with torch.no_grad():
        m.nodes.head1.bias[0] = 3.0                                                                              # existence p = 0.95 at the start: many valid tokens
    return m


def _t_source():
    K, B = 64, 2
    x = torch.randn(B, 39, 200, 200).half()
    m = _toy_model()
    src = LN.LaneNet(m, K=K, train_nodes=True)
    names = [n for n, p in src.named_parameters() if p.requires_grad]
    assert names and all(n.startswith("b.nodes.") for n in names) and len(names) == len(list(m.nodes.parameters())) and len(src.trainable()) == len(names), "only the node head trains"
    assert not any(p.requires_grad for n, p in src.named_parameters() if not n.startswith("b.nodes.")), "the pyramid, links, map encoder and assigner are frozen"
    src.train()
    assert not any(mm.training for mm in m.pyr.modules()) and m.nodes.training, "the pyramid stays in eval mode, the node head follows the module"
    src.eval()
    assert not m.nodes.training
    src.train()
    assert not any(p.requires_grad for p in LN.LaneNet(_toy_model(), K=K).parameters()), "train_nodes=False: nothing trains"
    # a live forward without a graph, and inside the trainer's autocast: B' stays in float32
    tab0 = [toy_table([[-9.0, 5.0]], [], [])] * B
    with torch.no_grad():
        o0 = src.live(x, tab0, ["a", "b"], [0, 1])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            o1 = src.live(x, tab0, ["a", "b"], [0, 1])
        no_, tk_ = src.tokens(x)                                                                                 # forward = tokens + labelled, bit for bit
        b_ = src.labelled(tk_, tab0, ["a", "b"], [0, 1])
    assert int(o0["batch"]["valid"].sum()) >= 8 and not o0["batch"]["tok"].requires_grad, "enough valid tokens for the tests (the toy bias)"
    assert all(torch.equal(o0["batch"][k], o1["batch"][k]) for k in LLD.GRAPH_KEYS), "B' runs in float32 inside an autocast"
    assert sorted(o0["no"]) == sorted(no_) and all(torch.equal(o0["no"][k], no_[k]) for k in no_), "forward = tokens + labelled: the node-stage outputs"
    assert sorted(o0["batch"]) == sorted(b_) and all(np.array_equal(o0["batch"][k].numpy(), b_[k].numpy(), equal_nan=True) for k in LLD.GRAPH_KEYS + ("valid", "ytype", "y", "ylong", "yscale", "gt_out", "row")), "forward = tokens + labelled: the batch"
    head = JK.JTokenHead(d=32, heads=4, layers=2, ffn=64).eval()                                                 # the head reads the INPUT keys only: the tokens alone give the same output as the whole batch
    with torch.no_grad():
        h1, h2 = head(LLD.head_inputs(tk_)), head(b_)
    assert all(torch.equal(h1[k], h2[k]) for k in h1), "the head's forward reads only the head inputs"
    # tables made of the tokens themselves: two GT nodes at the first allowed pair of valid tokens, linked
    bt = o0["batch"]
    allowed = JT.pair_geometry(bt["pos"], bt["dirv"], bt["valid"])[1]
    tabs = []
    for b in range(B):
        i, j = [int(v) for v in allowed[b].nonzero()[0]]
        t = toy_table(bt["pos"][b][[i, j]].double().numpy(), [(0, 1)], [False])
        t["dirv"] = bt["dirv"][b][[i, j]].double().numpy()
        tabs.append(t)
    with torch.no_grad():
        og = src.live(x, tabs, ["a", "b"], [0, 1])["batch"]["lab"]
        on = src.live(x, tabs, ["a", "b"], [0, 1], gate=False)["batch"]["lab"]
    assert sum(lab["n_reach"] for lab in og) > 0 and all(lab["n_reach"] == 0 for lab in on), "gate=False reaches the labels through the source"
    tg = {k: torch.from_numpy(np.stack([LLD.node_targets(t)[k] for t in tabs])) for k in LLD.NODE_KEYS}
    r = gradient_check(src, JK.JTokenHead(d=32, heads=4, layers=2, ffn=64), dict(x=x, table=tabs, token=["a", "b"], row=[0, 1], targets=tg))        # the card's gradient check
    assert r["params"] == len(names) and r["grad_norm_from_head"] > 0 and r["grad_norm_from_b"] > 0
    o = LN.LaneNet(_toy_model(), K=K).live(x, tabs, ["a", "b"], [0, 1])
    assert not o["batch"]["tok"].requires_grad and not o["batch"]["pos"].requires_grad, "train_nodes=False: no graph in the batch"


def _t_vs_cache():
    K = 16
    got = labelled_batch(LN.live_tokens(toy_no(2), K), [toy_table([[-9.0, 5.0], [-7.0, 5.0]], [(0, 1)], [False]), toy_table(np.zeros((0, 2)), [], [])], ["a", "b"], [1, 2], K)
    cpu = lambda t: t.detach().cpu().numpy()  # noqa: E731
    items = []
    for j in range(2):                                                                                           # the cache items (`PTokData`) that equal this batch: float16 tok, the same arrays
        o = {k: cpu(got[k])[j] for k in ("pos", "dirv", "e", "e_raw", "s", "uout", "uin", "flags", "valid", "ytype", "y", "ylong", "yscale")}
        items.append(dict(o, tok=cpu(got["tok"])[j].astype(np.float16), gt_out=int(got["gt_out"][j]), tokens_np=dict(got["tokens_np"][j]), label={k: cpu(v)[j] for k, v in got["label"].items()}))
    counts = {k: np.array([lab[k] for lab in got["lab"]]) for k in STATS}

    class Fake:                                                                                                 # the stand-in of PTokData: the items and the stored label counts
        c = type("Cache", (), {"f": counts})()

        def __getitem__(self, i):
            return items[i]

    out, stats = _vs_cache(got, Fake(), [0, 1])
    assert all(c["same_order"] and not any(c["floats"].values()) and not any(c["ints"].values()) for c in out) and stats == 0, "a batch equals the cache items made of it"
    items[1]["tokens_np"]["s_p"] = items[1]["tokens_np"]["s_p"] + 0.1                                           # one field of tokens_np of frame 1 differs: found, in that frame only
    out, stats = _vs_cache(got, Fake(), [0, 1])
    assert out[1]["floats"]["np_s_p"] > 0.09 and out[0]["floats"]["np_s_p"] == 0 and sum(1 for f_ in out[1]["floats"].values() if f_ != 0) == 1 and stats == 0
    counts["n_pairs"][0] += 1                                                                                    # a label count of frame 0 differs
    assert _vs_cache(got, Fake(), [0, 1])[1] == 1, "the label counts are compared with the cache's"


def _t_pyr():
    """E393 `train_pyr`: the pyramid trains with the node head (nothing else of B'), the tokens are the frozen source's bit for bit, a loss on the live tokens reaches every pyramid tensor the node head reads (`lines05` and the rows 1 - 5 of
    `centre1` get nothing), no graph under an outer no_grad; without `train_pyr` the pyramid holds no gradient; `train_pyr` without `train_nodes` is refused"""
    K = 64
    x = torch.randn(2, 39, 200, 200).half()
    sp, s0 = LN.LaneNet(_toy_model(), K=K, train_nodes=True, train_pyr=True), LN.LaneNet(_toy_model(), K=K, train_nodes=True)
    names = {n for n, p in sp.named_parameters() if p.requires_grad}
    assert names == {"b.pyr." + n for n, _ in sp.b.pyr.named_parameters()} | {"b.nodes." + n for n, _ in sp.b.nodes.named_parameters()}, "train_pyr: the pyramid and the node head train, nothing else"
    assert len(sp.pyr_params()) == len(list(sp.b.pyr.parameters())) and len(sp.node_params()) == len(list(sp.b.nodes.parameters())) and len(sp.trainable()) == len(sp.pyr_params()) + len(sp.node_params())
    assert not s0.pyr_params() and len(s0.node_params()) == len(s0.trainable())
    refuses(lambda: LN.LaneNet(_toy_model(), K=K, train_pyr=True), "train_pyr needs train_nodes")
    sp.train()
    assert not any(mm.training for mm in sp.b.pyr.modules()), "the pyramid stays in eval mode"
    got = {}
    for src in (sp, s0):
        no, tk = src.tokens(x)
        sum(tk[k].float().sum() for k in LLD.GRAPH_KEYS).backward()
        got[src is sp] = tk
    assert all(torch.equal(got[True][k].detach(), got[False][k].detach()) for k in LLD.GRAPH_KEYS + ("valid", "cell")), "train_pyr changes the tokens"
    held = {n for n, p in sp.b.pyr.named_parameters() if p.grad is not None and bool(p.grad.ne(0).any())}
    assert held == {n for n, _ in sp.b.pyr.named_parameters() if not n.startswith("lines05.")}, f"the loss on the tokens does not reach every pyramid tensor the node head reads: {sorted(set(n for n, _ in sp.b.pyr.named_parameters()) - held)}"
    cw, cb = sp.b.pyr.centre1.weight.grad.flatten(1), sp.b.pyr.centre1.bias.grad
    read = [0] + list(range(6, 12))
    assert bool(cw[1:6].eq(0).all()) and bool(cb[1:6].eq(0).all()) and bool(cw[read].ne(0).any(1).all()), "centre1: only the channels 0 and 6 - 11 are read"
    assert all(p.grad is None for p in s0.b.pyr.parameters()), "without train_pyr the pyramid holds no gradient"
    with torch.no_grad():
        assert not sp.tokens(x)[1]["tok"].requires_grad, "train_pyr under an outer no_grad: no graph"


def _t_guards():
    refuses(lambda: fixture(n=0), "nothing to compare")                                                          # no vacuous PASS
    refuses(lambda: fixture(seeds=()), "nothing to compare")
    refuses(lambda: fixture(n=6, gpu=True, bs=4), "not a multiple of bs")
    near = dict(common_min=512, floats=dict({k: 0.5 * v for k, v in CPU_TOL.items()}, e=1.2))                    # the CPU's distance to the cache: inside, a far position, lost cells
    assert live_close(near) and not live_close(dict(near, floats=dict(near["floats"], pos=2.0))) and not live_close(dict(near, common_min=500))                                        # a short last batch is not a batch of the cache build


def _t_graph():
    """features -> graph in one forward: `LaneNet.graph` gives the graphs that the predict path's records give (tokens -> labelled batch -> the head -> `batch_dump` -> `lane_readout.graph`), at the given decode;
    a stage-2 checkpoint loads back strictly and gives the same graphs (`from_checkpoint`: its own `b_state` in the architecture of `b_args`, or on top of the named B' run), a file without a B' needs its B' run"""
    K, B = 64, 2
    torch.manual_seed(3)
    b_args = dict(width=16, soft_nms=["mnms", 1.75, 0.1])
    b = QG.from_args(b_args)
    with torch.no_grad():
        b.nodes.head1.bias[0] = 3.0                                                                              # existence p = 0.95 at the start: many valid tokens
    head = LN.build_head({})
    head.set_step(JK.SWITCH)                                                                                     # the mode of a trained head: the key weight of its own p_none
    net = LN.LaneNet(b, head, K=K).eval()
    assert [n.split(".")[0] for n, _ in net.named_parameters()][0] == "head" and not any(p.requires_grad for p in net.b.parameters()), "the head's tensors come first; B' is frozen"
    x = torch.randn(B, 39, 200, 200).half()
    d = RO.Decode(link_thr=0.05, link_thr_long=0.05, keep_thr=0.9, none_gate=False)
    got, rec = net.graph(x, d), net.graph(x)
    with torch.no_grad():
        no, tk = net.tokens(x)
        lb = net.labelled(tk, [toy_table([[-9.0, 5.0]], [], [])] * B, ["a", "b"], [0, 1])
        o2 = net.head(lb)                                                                                        # the predict path: the head on the labelled batch
        recs = RO.batch_dump(o2, lb)
        out, tk2 = net(x)
    assert all(torch.equal(tk[k], tk2[k]) for k in tk) and sorted(out) == sorted(o2) and all(torch.equal(out[k], o2[k]) for k in out if torch.is_tensor(out[k])), "forward = tokens + the head on the head's inputs"
    want = [RO.graph(t, f, t["valid"], d) for t, f in zip(lb["tokens_np"], recs)]
    same = lambda p, q: all(np.array_equal(p[g][k], q[g][k]) for g in ("nodes", "links") for k in p[g] if p[g][k] is not None)  # noqa: E731
    assert len(got) == B and all(sorted(p) == ["assign", "links", "maps", "nodes"] and same(p, q) for p, q in zip(got, want)), "graph(x) is not the read-out of the predict path's records"
    n_nodes, n_links = sum(len(p["nodes"]["e"]) for p in got), sum(len(p["links"]["src"]) for p in got)
    assert n_nodes > 0 and n_links > 0 and not all(same(p, q) for p, q in zip(got, rec)), f"the toy delivers nothing to compare ({n_nodes} nodes, {n_links} links) or the decode changes nothing"
    refuses(lambda: net.train().graph(x), "in eval mode")
    net.eval()
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "b"))
        torch.save(dict(state=b.state_dict(), args=b_args), os.path.join(tmp, "b", "model.pt"))
        torch.save(dict(state=head.state_dict(), args={}, b_state=b.state_dict(), b_args=b_args), os.path.join(tmp, "s2.pt"))
        torch.save(dict(state=head.state_dict(), args={}), os.path.join(tmp, "s1.pt"))
        for path, b_run in (("s2.pt", None), ("s2.pt", os.path.join(tmp, "b")), ("s1.pt", os.path.join(tmp, "b"))):
            back, ck = LN.LaneNet.from_checkpoint(os.path.join(tmp, path), K=K, b_run=b_run)
            assert not back.training and not back.b.nodes.training and not any(p.requires_grad for p in back.b.parameters()), "a loaded network is frozen and in eval mode"
            assert all(same(p, q) for p, q in zip(back.graph(x, d), got)), f"{path} (b_run {b_run}) loaded back gives another graph"
        refuses(lambda: LN.LaneNet.from_checkpoint(os.path.join(tmp, "s1.pt"), K=K), "holds no B'")
        torch.save(dict(state=head.state_dict(), args=dict(rounds=2), b_state=b.state_dict(), b_args=b_args), os.path.join(tmp, "old.pt"))
        refuses(lambda: LN.LaneNet.from_checkpoint(os.path.join(tmp, "old.pt"), K=K), "options that no longer exist")


def _snap_ref(pos, d, m, cfg):
    """the map snap written pixel by pixel (the reference of `qsnap.snap`): pos, d (K, 2), m (5, N, N) numpy"""
    N, h, p2, d2 = m.shape[-1], cfg["half"], pos.copy(), d.copy()
    for k in range(len(pos)):
        i0, j0 = (int(min(max(math.floor(pos[k, a] + N / 2), h), N - 1 - h)) for a in (0, 1))
        mass, acc, dirs = 0.0, np.zeros(2), np.zeros(2)
        for i in range(i0 - h, i0 + h + 1):
            for j in range(j0 - h, j0 + h + 1):
                t = np.array([i - N / 2 + 0.5, j - N / 2 + 0.5]) + 0.5 * np.tanh(m[3:5, i, j])
                hd = m[1:3, i, j] / np.linalg.norm(m[1:3, i, j])
                w = 1 / (1 + math.exp(-m[0, i, j])) * math.exp(-((t - pos[k]) ** 2).sum() / (2 * cfg["sigma"] ** 2)) * min(max(float(hd @ d[k]), 0.0), 1.0)
                mass, acc, dirs = mass + w, acc + w * t, dirs + w * hd
        if mass > 0:
            c = mass / (mass + cfg["mass0"])
            p2[k] = pos[k] + c * (acc / mass - pos[k])
            mix = cfg["heading"] * c * dirs / np.linalg.norm(dirs) + (1 - cfg["heading"] * c) * d[k]
            d2[k] = mix / np.linalg.norm(mix)
    return p2, d2


def _t_snap():
    """the map snap of the tokens (`qsnap.snap`): by hand on a map with one straight lane, against the pixel-by-pixel reference and its gradient"""
    m = torch.zeros(1, 12, 100, 100)                                     # one lane along x at y = 10.2 (pixel column 60, its centre 10.5), heading (1, 0)
    m[:, 0], m[:, 1] = -12.0, 1.0
    m[:, 0, :, 60] = 8.0
    m[:, 4, :, 60] = math.atanh((10.2 - 10.5) / 0.5)
    a = math.radians(12)
    pos = torch.tensor([[[0.2, 10.9], [0.2, 10.9], [0.2, 14.0]]])
    d = torch.tensor([[[math.cos(a), math.sin(a)], [-1.0, 0.0], [1.0, 0.0]]])
    p2, d2 = QS.snap(pos, d, m, QS.DEFAULT)
    assert abs(float(p2[0, 0, 1]) - 10.2) < 0.1 and abs(float(p2[0, 0, 0]) - 0.2) < 0.3 and float(d2[0, 0, 0]) > 0.999, ("a token of the lane's direction moves onto it", p2, d2)
    assert torch.equal(p2[0, 1], pos[0, 1]) and torch.allclose(d2[0, 1], d[0, 1]), "a token against the lane's direction stays"
    assert float((p2[0, 2] - pos[0, 2]).abs().max()) < 0.01, "a token with no lane in reach stays"
    rng = np.random.default_rng(0)
    mm = rng.normal(0.0, 1.5, (5, 100, 100)).astype(np.float32)
    pp = np.concatenate([rng.uniform(-45, 45, (40, 2)), np.array([[49.9, -49.9], [-49.9, 49.9]])]).astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi, len(pp))
    dd = np.stack([np.cos(ang), np.sin(ang)], 1).astype(np.float32)
    for cfg in (QS.DEFAULT, dict(sigma=1.4, half=2, mass0=0.3, heading=0.6)):
        got = QS.snap(torch.from_numpy(pp)[None], torch.from_numpy(dd)[None], torch.from_numpy(mm)[None], cfg)
        want = _snap_ref(pp.astype(float), dd.astype(float), mm.astype(float), cfg)
        assert max(float(np.abs(g[0].numpy() - w).max()) for g, w in zip(got, want)) < 1e-4, ("the map snap is not its reference", cfg)
        assert float(np.abs(got[0][0].numpy() - pp).max()) > 0.1, "the random case moves nothing"
    leaf = [torch.from_numpy(v)[None].clone().requires_grad_(True) for v in (pp, dd, mm)]
    p2, d2 = QS.snap(*leaf, QS.DEFAULT)
    (p2.sum() + d2[..., 0].sum()).backward()
    assert all(bool(torch.isfinite(v.grad).all()) and float(v.grad.abs().sum()) > 0 for v in leaf), "the gradient reaches the positions, the directions and the map"


def _chord_ref(d, pos, w, chord, mass0):
    """`qsnap.chord_blend` token by token: d, pos (K, 2), w (K, K) the weights of the links i -> j, numpy"""
    out = d.copy()
    for i in range(len(d)):
        acc, mass = np.zeros(2), 0.0
        for j in range(len(d)):
            for a, b in ((i, j), (j, i)):
                u = pos[b] - pos[a]
                acc, mass = acc + w[a, b] * u / max(np.linalg.norm(u), 1e-6), mass + w[a, b]
        if mass > 0:
            k = chord * mass / (mass + mass0)
            mix = (1 - k) * d[i] + k * acc / np.linalg.norm(acc)
            out[i] = mix / np.linalg.norm(mix)
    return out


def _t_out_snap():
    """the output snap: the chord blend against its token-by-token reference and its gradient; in the network the wiring is untouched, only what is
    delivered moves (`delivered`, `graph`), and a run's args switch it on"""
    rng = np.random.default_rng(1)
    K = 7
    pos = torch.from_numpy(rng.uniform(-6, 6, (1, K, 2)).astype(np.float32))
    ang = rng.uniform(0, 2 * np.pi, K)
    d = torch.from_numpy(np.stack([np.cos(ang), np.sin(ang)], 1).astype(np.float32))[None]
    cand = torch.from_numpy(rng.random((1, 2, K, K)) < 0.5) & ~torch.eye(K, dtype=torch.bool)
    logp = torch.log_softmax(torch.from_numpy(rng.normal(0, 2, (1, 2, K, K + 1)).astype(np.float32)), -1).requires_grad_(True)
    types = torch.from_numpy(rng.normal(0, 1, (1, K, 7)).astype(np.float32))
    o = dict(logp=logp, cand=cand, types=types)
    pos.requires_grad_(True)
    got = QS.chord_blend(d, pos, o, 0.7, 0.3)
    keep = (1 - types.softmax(-1)[0, :, 0]).numpy()
    w = (logp[0, 0, :, :K].detach().exp() * cand[0, 0]).numpy() * keep[:, None] * keep[None]
    want = _chord_ref(d[0].numpy().astype(float), pos[0].detach().numpy().astype(float), w.astype(float), 0.7, 0.3)
    assert float(np.abs(got[0].detach().numpy() - want).max()) < 1e-5 and float(np.abs(want - d[0].numpy()).max()) > 0.05, "the chord blend is not its reference"
    got[..., 0].sum().backward()
    assert float(logp.grad.abs().sum()) > 0 and float(pos.grad.abs().sum()) > 0 and bool(torch.isfinite(pos.grad).all()), "the gradient reaches the wiring and the positions"
    x = torch.randn(1, 39, 200, 200).half()
    head = LN.build_head({})
    head.set_step(JK.SWITCH)
    off, on = LN.LaneNet(_toy_model(), head, K=64).eval(), LN.LaneNet(_toy_model(), head, K=64, out_snap=QS.OUT_DEFAULT).eval()
    with torch.no_grad():
        (o0, t0), (o1, t1) = off(x), on(x)
        got = on.delivered(t1, o1)
    assert off.delivered(t0, o0) is t0 and all(torch.equal(o0[k], o1[k]) for k in o0 if torch.is_tensor(o0[k])) and torch.equal(t0["pos"], t1["pos"]), "the output snap leaves the head and its tokens"
    assert torch.equal(got["pos"], t1["snap_pos"]) and not torch.equal(got["pos"], t1["pos"]) and torch.equal(got["dirv"], QS.chord_blend(t1["snap_dirv"], t1["snap_pos"], o1, 0.8, 0.2))
    assert not torch.equal(got["dirv"], t1["snap_dirv"]), "the chords move a direction"
    dec = RO.Decode(link_thr=0.05, link_thr_long=0.05, keep_thr=0.9, none_gate=False)
    g = on.graph(x, dec)[0]
    rec = RO.batch_dump(o1, dict(token=[None], row=[-1], tokens_np=[LLD.tokens_np(LLD.host_tokens(t1), 0)]))[0]
    tn = LLD.tokens_np(LLD.host_tokens(got), 0)
    want = RO.graph(tn, rec, tn["valid"], dec)
    assert len(g["nodes"]["pos"]) > 0 and np.array_equal(g["nodes"]["pos"], want["nodes"]["pos"]) and np.array_equal(g["nodes"]["dirv"], want["nodes"]["dirv"]), "graph() delivers the moved nodes"
    refuses(lambda: LN.LaneNet(_toy_model(), K=32, out_snap=QS.DEFAULT), "sigma")
    with tempfile.TemporaryDirectory() as tmp:
        b_args = dict(width=16, soft_nms=["mnms", 1.75, 0.1])
        for name, args in (("on.pt", dict(output_snap=QS.OUT_DEFAULT, token_nms=dict(along=1.5, side=1.5, width=0.1, gamma=12.0, protect=1.0))), ("off.pt", {})):
            torch.save(dict(state=head.state_dict(), args=args, b_state=QG.from_args(b_args).state_dict(), b_args=b_args), os.path.join(tmp, name))
        a, b = (LN.LaneNet.from_checkpoint(os.path.join(tmp, n), K=64)[0] for n in ("on.pt", "off.pt"))
        assert a.out_snap == QS.OUT_DEFAULT and a.nms is not None and a.nms["along"] == 1.5 and b.out_snap is None and b.nms is None, "a run's args switch the steps on"


def _t_thin():
    """the directional close-token step by hand and its gradient; in the network only e, e_p and valid change"""
    cfg = dict(along=1.5, side=1.0, width=0.1, gamma=12.0, protect=1.0)
    pos = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 2.5], [1.0, 0.05], [3.8, 0.0], [-1.0, 0.0], [0.5, 1.3]]])
    d = torch.tensor([[[1.0, 0], [1.0, 0], [1.0, 0], [-1.0, 0], [1.0, 0], [1.0, 0], [0.642788, 0.766044]]])
    e = torch.tensor([[3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    flags = torch.zeros(1, 7, 8)
    flags[0, 5, 3] = 1.0                                                  # token 5 is a sure merge: protected
    tk = dict(e=e.requires_grad_(True), e_p=e.sigmoid(), pos=pos.requires_grad_(True), dirv=d, flags_p=flags, valid=torch.ones(1, 7, dtype=torch.bool), tok=torch.zeros(1, 7, 4))
    got = QTH.soft_nms(tk, cfg)
    assert got["valid"][0].tolist() == [True, False, True, True, True, True, True], ("only the weaker token ahead goes", got["valid"], got["e_p"])
    assert float((got["e"][0] - e[0])[[0, 2, 3, 4, 5]].abs().max()) < 0.05 and torch.allclose(got["e_p"], got["e"].sigmoid()) and got["tok"] is tk["tok"]
    assert torch.equal(QTH.soft_nms(tk, dict(cfg, protect=0.0))["valid"][0], torch.tensor([True, False, True, True, True, False, True])), "without protection the merge goes too"
    assert torch.equal(QTH.soft_nms(tk, dict(cfg, side=1.5))["valid"][0, 6], torch.tensor(False)), "a wider ellipse takes the token beside"
    got["e"].sum().backward()
    assert bool(torch.isfinite(tk["e"].grad).all()) and bool(torch.isfinite(tk["pos"].grad).all()) and float(tk["pos"].grad.abs().sum()) > 0
    xx = torch.randn(1, 39, 200, 200).half()
    cfg = dict(along=3.0, side=2.0, width=0.1, gamma=12.0, protect=0.0)
    off, on = LN.LaneNet(_toy_model(), K=64).eval(), LN.LaneNet(_toy_model(), K=64, nms=cfg).eval()
    with torch.no_grad():
        t0, t1 = off.tokens(xx)[1], on.tokens(xx)[1]
        want = QTH.soft_nms(t0, cfg)
    assert all(torch.equal(t0[k], t1[k]) for k in t0 if k not in ("e", "e_p", "valid")) and all(torch.equal(t1[k], want[k]) for k in want)
    assert int(t1["valid"].sum()) < int(t0["valid"].sum()), "the toy's tokens thin"


def _nms_tokens(pos, d, e, flags=None, valid=None):
    """live tokens of one frame for the close-token steps by hand: positions (K, 2), headings (K, 2), existence logits (K), the flag probabilities (K, 8; default 0) and the validity (default: the existence above `LC.P_ACTIVE`);
    e / pos / flags_p leaves with a gradient"""
    pos, d, e = (torch.tensor([x], dtype=torch.float32) for x in (pos, d, e))
    K = e.shape[1]
    fl = torch.zeros(1, K, 8) if flags is None else torch.tensor([flags], dtype=torch.float32)
    return dict(e=e.clone().requires_grad_(True), e_p=e.sigmoid(), pos=pos.clone().requires_grad_(True), dirv=d / d.norm(dim=-1, keepdim=True), flags_p=fl.requires_grad_(True),
                valid=e.sigmoid() > LC.P_ACTIVE if valid is None else torch.tensor([valid]), tok=torch.zeros(1, K, 4))


def _nograd(step, tk):
    """a close-token step on the tokens `tk` without a graph (the hand cases read numbers)"""
    with torch.no_grad():
        return step(tk)


def _decayed(e, x):
    """the logit of sigmoid(e) x exp(-x) by hand (float64)"""
    q = math.exp(x * -1.0) / (1.0 + math.exp(-e))
    return math.log(q / (1.0 - q))


def _learned_state(layer, bias=0.0, weight=None, seed=0):
    """the first layer of `layer` random from `seed` (weights 0.5 x normal, biases in (0.1, 1.1): units are active) and the last layer set by hand (its bias, its weight; default 0)"""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        layer.f[0].weight.copy_(0.5 * torch.randn(layer.f[0].weight.shape, generator=g))
        layer.f[0].bias.copy_(torch.rand(layer.f[0].bias.shape, generator=g) + 0.1)
        layer.f[2].bias.fill_(bias)
        layer.f[2].weight.copy_(torch.zeros_like(layer.f[2].weight) if weight is None else weight)


def _t_learned_nms():
    """the learned close-token step (`qlearn.LearnedNms`, D228 1a / 1b): at its start it is `qthin.soft_nms`, values and gradients; the shift of the radius by hand (a token the fixed step spares goes, a token it takes is spared);
    ties; the k nearest VALID tokens (not the farthest, not an invalid one, not the token itself); the features of one pair by hand; the gradient reaches f (the last layer first: the zero start) and moves no position, heading, flag or
    logit but through the radius; the network builds it, runs it in float32, keeps it in model.pt (`nms_state`) and refuses a checkpoint whose args and weights do not match; the refusals"""
    P = QL.PRESETS["dir14"]
    cfg = {k: P[k] for k in QTH.NMS_KEYS}
    assert cfg == QTH.PRESETS["dir14"] and (P["hidden"], P["k"]) == (16, 8) and sorted(P) == sorted(QL.KEYS)
    torch.manual_seed(0)
    layer = QL.LearnedNms(P)
    assert sum(p.numel() for p in layer.parameters()) == 385 and float(layer.f[2].weight.detach().abs().sum()) == 0.0 and float(layer.f[2].bias.detach().abs().sum()) == 0.0, "385 elements, the last layer starts at zero"
    # the start: random dense tokens (40 % cross the lane), the fixed step's values and gradients when every suppressor is among the k nearest (the tokens of the real model lie on a 2 m grid, at most 0.25 per m2; the third
    # frame is 1.9 per m2: 8 neighbours do not reach every suppressor there, only k = 47 is the fixed step)
    g = torch.Generator().manual_seed(5)
    for frame, (spread, k) in enumerate(((12.0, 8), (9.0, 8), (5.0, 47))):
        K = 48
        pos = (torch.rand(K, 2, generator=g) - 0.5) * spread
        ang = torch.rand(K, generator=g) * 6.2832
        d = torch.where(torch.rand(K, 1, generator=g) < 0.6, torch.tensor([1.0, 0.0]) + 0.25 * torch.stack([ang.cos(), ang.sin()], -1), torch.stack([ang.cos(), ang.sin()], -1))
        e = torch.randn(K, generator=g) * 2.0 + 1.0
        fl = (torch.rand(K, 8, generator=g) * 0.4).tolist()
        w = torch.randn(K, generator=g)
        got = {}
        wide = QL.LearnedNms(dict(P, k=k))
        for name, step in (("fixed", lambda t: QTH.soft_nms(t, cfg)), ("learned", wide)):
            tk = _nms_tokens(pos.tolist(), d.tolist(), e.tolist(), fl)
            out = step(tk)
            (out["e"] * w).sum().backward()
            got[name] = (out, [tk[k].grad for k in ("e", "pos", "flags_p")], tk)
        (o0, g0, tk), (o1, g1, _) = got["fixed"], got["learned"]
        assert int(o0["valid"].sum()) < int(tk["valid"].sum()) - 4, "the toy's tokens thin"
        assert all(float((o0[k].detach().float() - o1[k].detach().float()).abs().max()) <= 1e-6 for k in ("e", "e_p", "valid")), f"frame {frame}: the learned step at its start is not the fixed step"
        assert all(g is not None for g in g1), f"frame {frame}: the learned step gives no gradient to e, pos or flags_p at its start"
        assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-5) for a, b in zip(g0, g1)) and all(float(a.abs().sum()) > 0 for a in g1), f"frame {frame}: the gradients of the learned step at its start are not the fixed step's"
        assert all(torch.equal(o1[k], tk[k]) for k in tk if k not in ("e", "e_p", "valid")) and sorted(o1) == sorted(tk), "only e, e_p and valid change"
        if k == 47:
            assert float((layer(_nms_tokens(pos.tolist(), d.tolist(), e.tolist(), fl))["e"] - o0["e"]).detach().abs().max()) > 1e-3, "8 neighbours do not reach every suppressor of the dense frame"
    # the shift by hand: j strong at the origin, i weak behind it along the heading, the last layer's bias b is the whole correction, f = b
    lays = []

    def pair(x, bias, protect=0.0, e=(3.0, 1.0)):
        lay = QL.LearnedNms(P)
        lays.append(lay)
        _learned_state(lay, bias=bias)
        tk = _nms_tokens([[0.0, 0.0], [x, 0.0]], [[1.0, 0.0], [1.0, 0.0]], list(e), [[0.0] * 8, [0.0, 0.0, protect, 0.0, 0.0, 0.0, 0.0, 0.0]])
        return _nograd(lay, tk), tk
    half = math.atanh(0.5)
    for x, bias, shift, near in ((1.5, 0.0, 0.0, 1), (2.1, half, 0.5, 1), (0.7, -half, -0.5, 1), (0.7, -6.0, math.tanh(-6.0), 0), (2.4, 2.0, math.tanh(2.0), 0), (2.66, 3.0, math.tanh(3.0), 1), (2.66, 30.0, 1.0, None)):
        out, tk = pair(x, bias)
        st = lays[-1].stats                                                                  # the instrument: one gated pair per frame (the reverse pair is not stronger), `near` = |z| < 5, the mean shift
        assert float(st["pairs"]) == 1.0 and (near is None or float(st["near"]) == near) and abs(float(st["shift"]) - shift) < 1e-6 and not any(v.requires_grad for v in st.values()), f"x {x} bias {bias}: the pair numbers {st}"
        r = x / 1.4
        xi = 12.0 * 1.0 / (1.0 + math.exp(-(1.0 - r + shift) / 0.02))
        want = _decayed(1.0, xi) if xi > 1e-6 else 1.0
        assert abs(float(out["e"][0, 1]) - want) < 2e-3 * max(1.0, abs(want)) and float(out["e"][0, 0]) == 3.0, f"x {x} bias {bias}: the shift of the radius is not tanh(f) in radius units ({float(out['e'][0, 1])} against {want})"
    live_tk = _nms_tokens([[0.0, 0.0], [1.5, 0.0]], [[1.0, 0.0], [1.0, 0.0]], [3.0, 2.0], [[0.0] * 8, [0.0] * 8])
    live_out = lays[-1](live_tk)                                                        # with the graph on: the output has one, the instrument has none
    assert live_out["e"].requires_grad and float(lays[-1].stats["pairs"]) == 1.0 and not any(v.requires_grad for v in lays[-1].stats.values()), "the pair numbers of a call with the graph on carry no graph"
    assert int(pair(0.7, -6.0)[0]["valid"][0, 1]) == 1 and int(pair(0.7, 0.0)[0]["valid"][0, 1]) == 0 and int(pair(2.4, 2.0)[0]["valid"][0, 1]) == 0 and int(pair(2.4, 0.0)[0]["valid"][0, 1]) == 1, \
        "the correction spares a token the fixed step takes and takes one that the fixed step spares"
    # the pair numbers on two frames and a shift that depends on the pair: per frame, over the gated pairs only (by hand from `pairs`)
    sl = QL.LearnedNms(P)
    _learned_state(sl, bias=0.0, weight=0.03 * torch.randn(1, 16, generator=torch.Generator().manual_seed(9)))
    f1 = _nms_tokens([[0.0, 0.0], [1.2, 0.1], [1.45, -0.2], [-1.6, 0.3], [0.5, 1.0]], [[1.0, 0.0], [1.0, 0.1], [0.9, 0.2], [1.0, 0.0], [0.0, 1.0]], [3.0, 2.0, 1.0, 0.5, 2.5])
    f2 = _nms_tokens([[0.0, 0.0], [0.8, 0.0], [3.0, 3.0], [1.6, 0.2], [-1.35, 0.2]], [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.2], [1.0, 0.0]], [1.0, 2.0, 3.0, 2.5, 0.0])
    both = {k: torch.cat([f1[k].detach(), f2[k].detach()]) for k in f1}
    with torch.no_grad():
        sl(both)
        idx_, r_, gate_, phi_ = sl.pairs(both)
        sh_ = torch.tanh(sl.f(phi_)[..., 0])
        z_ = (1.0 - r_ + QL.SHIFT * sh_) / 0.02
    want = dict(pairs=float(gate_.sum()) / 2, near=float(((z_.abs() < 5.0) & gate_).sum()) / 2, shift=float((sh_ * gate_).sum() / gate_.sum()))
    assert 3 < float(gate_.sum()) < float(gate_.numel()) / 2 and float(want["near"]) > 0 and int((z_.abs() < 5.0).sum()) > 2 * float(want["near"]) and abs(want["shift"] - float(sh_.mean())) > 1e-3, "the toy's pairs: some gated, some of them near, the shift of the gated ones is not the mean of all"
    assert all(abs(float(sl.stats[k]) - v) < 1e-5 for k, v in want.items()), f"the pair numbers of two frames: {sl.stats} against {want}"
    prot_out, prot_tk = pair(0.7, 0.0, protect=1.0)
    assert float(prot_out["e"][0, 1]) == float(prot_tk["e"].detach()[0, 1]) == 1.0 and bool(prot_out["valid"][0, 1]), "a sure split token is protected"
    # ties: equal logits, the lower index is the stronger; the same in the fixed step
    for step in (lambda t: QTH.soft_nms(t, cfg), layer):
        tie = _nograd(step, _nms_tokens([[0.0, 0.0], [0.8, 0.0]], [[1.0, 0.0], [1.0, 0.0]], [2.0, 2.0]))
        assert tie["valid"][0].tolist() == [True, False], "at equal logits the lower index is the stronger"
    # a suppressor that is not valid does not suppress, however strong it is (the existence of a real token that is not valid is below the bar of every valid one: only a toy tells the rule from the order)
    for step in (lambda t: QTH.soft_nms(t, cfg), layer):
        inv = _nograd(step, _nms_tokens([[0.0, 0.0], [-0.5, 0.0]], [[1.0, 0.0], [1.0, 0.0]], [1.0, 6.0], valid=[True, False]))
        assert inv["valid"][0].tolist() == [True, False] and float(inv["e"][0, 0]) == 1.0, "an invalid token suppresses nothing"
    for bad in (dict(along=0.0), dict(side=-1.0), dict(width=0.0), dict(gamma=-1.0), dict(protect=1.5), dict(protect=-0.1)):
        refuses(lambda: QL.LearnedNms(dict(P, **bad)), "")
    # the k nearest VALID tokens: i = token 0 (weak) is covered by A (token 1, 1.0 m behind it, aligned, strong); two opposite tokens (2, 3) at 0.6 m and an invalid one (4) at 0.3 m are nearer
    near = dict(along=1.4, side=1.4, width=0.02, gamma=12.0, protect=1.0)
    hand = lambda: _nms_tokens([[0.0, 0.0], [-1.0, 0.0], [0.0, 0.6], [0.0, -0.65], [0.3, 0.0]], [[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]], [1.0, 4.0, 2.0, 2.0, -6.0])
    for k, covered in ((2, False), (3, True), (5, True)):
        out = _nograd(QL.LearnedNms(dict(near, hidden=4, k=k)), hand())
        assert bool(out["valid"][0, 0]) == (not covered) and (float(out["e"][0, 0]) == 1.0) == (not covered), f"k {k}: the suppressor is the third nearest valid token (the invalid one and the token itself do not count)"
    full, fix = _nograd(QL.LearnedNms(dict(near, hidden=4, k=5)), hand()), _nograd(lambda t: QTH.soft_nms(t, near), hand())
    assert all(float((full[x].float() - fix[x].float()).abs().max()) <= 1e-6 for x in ("e", "e_p", "valid")), "with k >= K - 1 every token is a candidate: the fixed step"
    assert QL.nearest(hand()["pos"], hand()["valid"], 3)[0, 0].tolist() == [2, 3, 1], "the nearest valid tokens in order, by distance"
    # the features of one pair by hand (along 1.5, side 1.0: they differ; i lies behind j, so the offset along is negative and the one across negative too)
    f_cfg = dict(along=1.5, side=1.0, width=0.02, gamma=12.0, protect=1.0, hidden=4, k=8)
    fl_i, fl_j = [0.1 * (c + 1) for c in range(8)], [0.05 * (c + 1) for c in range(8)]
    tk = _nms_tokens([[0.0, 0.0], [-1.5, -0.35]], [[1.0, 0.0], [0.8, 0.6]], [3.0, 1.0], [fl_j, fl_i])
    fl_lay = QL.LearnedNms(f_cfg)
    idx, r, gate, phi = fl_lay.pairs(tk)
    n = int((idx[0, 1] == 0).nonzero()[0, 0])
    r_want = math.hypot(1.5 / 1.5, 0.35 / 1.0)
    assert not phi.requires_grad and bool(gate[0, 1, n]) and not bool(gate[0, 0, int((idx[0, 0] == 1).nonzero()[0, 0])]), "j = 0 is stronger than i = 1, not the other way round; phi has no graph"
    assert abs(float(r.detach()[0, 1, n]) - r_want) < 1e-5 and r.requires_grad, "the elliptical distance r keeps the graph of the positions and headings"
    want = [-1.5 / 1.5, 0.35 / 1.0, r_want, 0.8, 1.0 / 4.0, 3.0 / 4.0] + fl_i + fl_j
    assert phi.shape[-1] == len(want) == QL.NF and torch.allclose(phi[0, 1, n], torch.tensor(want), atol=1e-6), f"the features of a pair: {phi[0, 1, n].tolist()} against {want}"
    far = fl_lay.pairs(_nms_tokens([[0.0, 0.0], [30.0, 0.0]], [[1.0, 0.0], [1.0, 0.0]], [3.0, 1.0]))[3]
    assert float(far[0, 1, 0, 0]) == 4.0 and float(far[0, 1, 0, 2]) == 4.0, "the geometry features are clipped to 4 radii"
    # the gradient: at the edge of the ellipse (r = 1), the last layer gets one and the first does not (it sits behind the zero), after a step on the last layer all four do
    lay = QL.LearnedNms(P)
    _learned_state(lay)
    edge = lambda: _nms_tokens([[0.0, 0.0], [1.4, 0.0]], [[1.0, 0.0], [1.0, 0.0]], [3.0, 1.0], [[0.1] * 8, [0.2] * 8])
    tk = edge()
    lay(tk)["e"][0, 1].backward()
    gr = [p.grad for p in lay.f.parameters()]
    assert float(gr[2].abs().sum()) > 0 and float(gr[3].abs().sum()) > 0 and float(gr[0].abs().sum()) == 0 and float(gr[1].abs().sum()) == 0, "at the start only the last layer holds a gradient"
    with torch.no_grad():
        for p in (lay.f[2].weight, lay.f[2].bias):
            p -= 1e-5 * p.grad                                                                    # small: the sigmoid of width 0.02 leaves its slope after a shift of 0.1
    lay.zero_grad()
    tk = edge()
    lay(tk)["e"][0, 1].backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in lay.f.parameters()), "after a step on the last layer the gradient reaches the first as well"
    assert float(tk["e"].grad[0, 0]) == 0 and float(tk["flags_p"].grad[0, 0].abs().sum()) == 0 and float(tk["flags_p"].grad[0, 1].abs().sum()) > 0 and float(tk["e"].grad[0, 1]) != 0, \
        "the correction reads the situation and moves none of it (the suppressor's logit and flags have no gradient; the token's own protection and logit do)"
    # in the network: built from the settings, last in the parameters, float32 inside an autocast, refused beside the fixed step
    b_args = dict(width=16, soft_nms=["mnms", 1.75, 0.1])
    torch.manual_seed(3)
    b = QG.from_args(b_args)
    with torch.no_grad():
        b.nodes.head1.bias[0] = 3.0
    head = LN.build_head({})
    head.set_step(JK.SWITCH)
    plain = LN.LaneNet(b, head, K=64).eval()
    net = LN.LaneNet(b, head, K=64, nms_learn=P).eval()
    assert net.nms_learn is not None and plain.nms_learn is None and not plain.nms_params() and len(net.nms_params()) == 4 and net.nms_params() == list(net.nms_learn.parameters()), "the network builds the layer"
    names = [n_ for n_, _ in net.named_parameters()]
    assert names[:len(list(plain.named_parameters()))] == [n_ for n_, _ in plain.named_parameters()] and names[-4:] == ["nms_learn.f.0.weight", "nms_learn.f.0.bias", "nms_learn.f.2.weight", "nms_learn.f.2.bias"], "the layer's tensors come last"
    refuses(lambda: LN.LaneNet(b, head, K=64, nms=cfg, nms_learn=P), "give one")
    refuses(lambda: LN.LaneNet(b, head, K=64, nms_learn=dict(P, k=0)), "")
    refuses(lambda: QL.LearnedNms(dict(cfg, hidden=4)), "")
    x = torch.randn(2, 39, 200, 200).half()
    with torch.no_grad():
        t_plain, t_start = plain.tokens(x)[1], net.tokens(x)[1]
    assert all(torch.equal(t_plain[k], t_start[k]) for k in t_plain), "at its start the layer changes nothing of the toy's tokens (they lie about 2 m apart)"
    with torch.no_grad():                                                                                       # a learned shift of +1: the radius reaches the toy's neighbours
        net.nms_learn.f[2].bias.fill_(3.0)
        net.nms_learn.f[2].weight.copy_(0.1 * torch.randn(net.nms_learn.f[2].weight.shape))
        net.nms_learn.f[0].bias.fill_(1.0)
        t1 = net.tokens(x)[1]
    assert int(t1["valid"].sum()) < int(t_plain["valid"].sum()), "the shifted radius takes the toy's tokens"
    seen = []
    hook = net.nms_learn.register_forward_pre_hook(lambda m, a: seen.append(torch.is_autocast_enabled("cpu")))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        net.tokens(x, float32=False)
    hook.remove()
    assert seen == [False], "the layer runs in float32 inside the caller's autocast (also where B' follows it)"
    # model.pt: the settings in the args, the weights in nms_state; the loaded network is this one (tokens and graphs); a file without the key is the network without it
    dec = RO.Decode(link_thr=0.05, link_thr_long=0.05, keep_thr=0.9, none_gate=False)
    with tempfile.TemporaryDirectory() as tmp:
        stage2 = lambda args, **extra: dict(state=head.state_dict(), args=args, b_state=b.state_dict(), b_args=b_args, **extra)
        for name, ck in (("on", stage2(dict(token_nms_learn=P), nms_state=net.nms_learn.state_dict())), ("off", stage2({})), ("none", stage2(dict(token_nms_learn=None))),
                         ("key_only", stage2(dict(token_nms_learn=P))), ("weights_only", stage2({}, nms_state=net.nms_learn.state_dict()))):
            torch.save(ck, os.path.join(tmp, name + ".pt"))
        back = LN.LaneNet.from_checkpoint(os.path.join(tmp, "on.pt"), K=64)[0]
        assert back.nms_learn is not None and back.nms is None and not back.training, "a run's args build the layer"
        assert all(torch.equal(back.nms_learn.state_dict()[k], v) for k, v in net.nms_learn.state_dict().items()), "the weights of nms_state are loaded"
        with torch.no_grad():
            tb = back.tokens(x)[1]
        assert all(torch.equal(tb[k], t1[k]) for k in tb), "the loaded network gives the tokens of the trained one"
        same = lambda p, q: all(np.array_equal(p[g_][k], q[g_][k]) for g_ in ("nodes", "links") for k in p[g_] if p[g_][k] is not None)  # noqa: E731
        assert all(same(p, q) for p, q in zip(back.graph(x, dec), net.graph(x, dec))), "the loaded network delivers the trained one's graphs"
        for name in ("off", "none"):
            off = LN.LaneNet.from_checkpoint(os.path.join(tmp, name + ".pt"), K=64)[0]
            assert off.nms_learn is None and [n_ for n_, _ in off.named_parameters()] == [n_ for n_, _ in plain.named_parameters()], "a checkpoint without the key loads as before"
        refuses(lambda: LN.LaneNet.from_checkpoint(os.path.join(tmp, "key_only.pt"), K=64), "do not match")
        refuses(lambda: LN.LaneNet.from_checkpoint(os.path.join(tmp, "weights_only.pt"), K=64), "do not match")


def _chain_hand():
    """the hand toy of the sigma chain: 4 tokens along y heading +y at (0, 0), (1.2, 2), (0, 4), (0, 6) with the scales 0.3, 0.2, 0.3, 0.3 m and the short links 0 -> 1 -> 2 -> 3 of
    probability 1; a map with one lane along y at x = -0.2 (the pixel row 49, centre -0.5, offset +0.3), heading +y. The fusion (window 3 m, link 0.3, one round): the token 1 is the most
    certain (c = 25) and the parent of 0 and 2 (c = 11.1), nobody pulls 1 or 3 (the neighbour of 3 is as certain as it); the lateral offset of the parent's line is -1.2 m,
    u = 25 x (-1.2) / (11.11 + 25) = -0.830769 m along the left normal (-1, 0): the tokens 0 and 2 go to x = 0.830769, their scale to 36.11^-1/2 = 0.166410 m"""
    K = 4
    pos = torch.tensor([[[0.0, 0.0], [1.2, 2.0], [0.0, 4.0], [0.0, 6.0]]])
    dirv = torch.tensor([0.0, 1.0]).expand(1, K, 2).clone()
    logp, cand = torch.full((1, 2, K, K + 1), -30.0), torch.zeros(1, 2, K, K, dtype=torch.bool)
    for i, j in ((0, 1), (1, 2), (2, 3)):
        logp[0, 0, i, j] = 0.0
        cand[0, 0, i, j] = True
    out = dict(logp=logp, cand=cand, types=torch.zeros(1, K, 7), btok=torch.tensor([[0.3, 0.2, 0.3, 0.3]]))
    m = torch.zeros(1, 12, 100, 100)
    m[:, 0], m[:, 2] = -12.0, 1.0                                                                               # no lane, heading (0, 1) everywhere
    m[:, 0, 49, :], m[:, 3, 49, :] = 8.0, math.atanh(0.6)                                                       # the lane: row 49, x = -0.5 + 0.5 tanh(atanh 0.6) = -0.2
    tk = dict(pos=pos, dirv=dirv, valid=torch.ones(1, K, dtype=torch.bool), centre1=m)
    return tk, out, dict(window=3.0, thr=0.3, rounds=1)


def _t_chain():
    """the sigma chain in the network (PLAN_sigma_chain.md 6.4): `build_head` / `chain_of` read a run's args; the refusals; `fused` and `delivered` on a hand toy (the fused positions and scales
    by hand, the parents; delivered = the snap of the FUSED positions, not the fusion of the snapped ones; the scale of the head and the fused one in the dict; no chain = the scale only;
    no snap = the fused positions); a head with a zero scale head and a chain delivers what a head without them delivers, bit for bit (the start of a chain run); an engaged chain moves the
    nodes that `graph` delivers, to the positions of `fused`; the pixel scale at the token (sigma 2: the ramp of a map sampled at the tokens, read by the head); a checkpoint of a chain run
    rebuilds the head's scale and the chain"""
    K = 4
    # a run's args
    assert LN.build_head({}).sigma == 0 and LN.build_head(dict(tok_sigma=1)).sigma == 1 and LN.build_head(dict(tok_sigma=1, sigma_pix=1)).sigma == 2 and LN.build_head(dict(tok_sigma=0, sigma_pix=1)).sigma == 0
    ca = dict(fuse=1, fuse_window=2.5, fuse_thr=0.4, fuse_rounds=2)
    assert LN.chain_of({}) is None and LN.chain_of(dict(ca, fuse=0)) is None and LN.chain_of(ca) == dict(window=2.5, thr=0.4, rounds=2), "chain_of"
    # the refusals
    sig, chain = LN.build_head(dict(tok_sigma=1)), dict(window=3.0, thr=0.3, rounds=1)
    refuses(lambda: LN.LaneNet(_toy_model(), sig, K=K, chain=dict(chain, extra=1)), "extra")
    refuses(lambda: LN.LaneNet(_toy_model(), LN.build_head({}), K=K, chain=chain), "needs a head with a scale")
    refuses(lambda: LN.LaneNet(_toy_model(), None, K=K, chain=chain), "needs a head with a scale")
    refuses(lambda: LN.LaneNet(_toy_model(), JK.JTokenHead(sigma=1, refine=JK.OUTPUT_LAYERS["soft_output"]["refine_positions"]), K=K, chain=chain), "refine_positions")
    # the hand toy
    tk, out, chain = _chain_hand()
    pos, dirv, valid = tk["pos"], tk["dirv"], tk["valid"]
    cfg = QS.OUT_DEFAULT
    net = LN.LaneNet(_toy_model(), sig, K=K, out_snap=cfg, chain=chain)
    fz = net.fused(tk, out)
    u = 25.0 * -1.2 / (1 / 0.09 + 25.0)
    assert fz["parent"].tolist() == [[1, -1, 1, -1]] and torch.equal(fz["raw"], out["btok"]), fz["parent"]
    assert torch.allclose(fz["pos"][0], torch.tensor([[-u, 0.0], [1.2, 2.0], [-u, 4.0], [0.0, 6.0]]), atol=1e-5) and abs(u + 0.830769) < 1e-6, fz["pos"]
    assert torch.allclose(fz["b"][0], torch.tensor([(1 / 0.09 + 25.0) ** -0.5, 0.2, (1 / 0.09 + 25.0) ** -0.5, 0.3]), atol=1e-6) and abs(float(fz["b"][0, 0]) - 0.166410) < 1e-6
    assert LN.LaneNet(_toy_model(), sig, K=K).fused(tk, dict(out, btok=out["btok"] * 0 + 0.3))["parent"].tolist() == [[-1] * K] and LN.LaneNet(_toy_model(), LN.build_head({}), K=K).fused(tk, {k: v for k, v in out.items() if k != "btok"}) is None
    got = net.delivered(tk, out)
    sp, sd = QS.snap(fz["pos"], dirv, tk["centre1"], {k: cfg[k] for k in QS.KEYS})                                # the snap of the fused positions
    s0, d0 = QS.snap(pos, dirv, tk["centre1"], {k: cfg[k] for k in QS.KEYS})
    wrong = QF.fuse(s0, d0, out["btok"], out["logp"][:, 0, :, :K].exp() * out["cand"][:, 0], tk["valid"], **chain)["pos"]            # the fusion of the snapped positions
    assert torch.equal(got["pos"], sp) and torch.equal(got["dirv"], QS.chord_blend(sd, sp, out, cfg["chord"], cfg["chord_mass0"])), "delivered is not the snap of the fused positions"
    assert float((got["pos"] - wrong).abs().max()) > 0.5, ("the snap and the fusion do not commute on the toy", got["pos"], wrong)
    assert torch.equal(got["btok"], fz["b"]) and torch.equal(got["btok0"], out["btok"]) and not torch.equal(got["btok"], got["btok0"]) and got["valid"] is valid, "delivered carries the fused and the head's scale"
    assert torch.equal(got["pos_pre"], fz["pos"]) and torch.equal(got["dirv_pre"], dirv) and not torch.equal(got["pos_pre"], got["pos"]), "delivered carries the fused position and the direction before the snap (review S1)"
    no_snap = LN.LaneNet(_toy_model(), sig, K=K, chain=chain).delivered(tk, out)                                  # a chain without the snap: the fused positions, the tokens' directions
    assert torch.equal(no_snap["pos"], fz["pos"]) and no_snap["dirv"] is dirv and torch.equal(no_snap["btok"], fz["b"]), "no snap: the fused positions"
    assert torch.equal(no_snap["pos_pre"], fz["pos"]) and torch.equal(no_snap["dirv_pre"], dirv), "no snap: before and after are the same"
    plain = LN.LaneNet(_toy_model(), sig, K=K, out_snap=cfg).delivered(dict(tk, snap_pos=s0, snap_dirv=d0), out)  # no chain: the stored snap, the scale as the head gives it
    assert torch.equal(plain["pos"], s0) and torch.equal(plain["dirv"], QS.chord_blend(d0, s0, out, cfg["chord"], cfg["chord_mass0"])) and torch.equal(plain["btok"], out["btok"]) and torch.equal(plain["btok0"], out["btok"])
    assert torch.equal(plain["pos_pre"], pos) and torch.equal(plain["dirv_pre"], dirv) and not torch.equal(plain["pos_pre"], plain["pos"]), "no chain: the head's own tokens before the snap"
    # the network: a zero scale head with a chain is the network without them; an engaged chain moves what `graph` delivers
    x = torch.randn(1, 39, 200, 200).half()
    base = LN.build_head({})
    base.set_step(JK.SWITCH)
    zero = LN.build_head(dict(tok_sigma=1))
    assert sorted(zero.load_state_dict(base.state_dict(), strict=False).missing_keys) == ["sigma_common", "sigma_head.bias", "sigma_head.weight"]
    off, on = LN.LaneNet(_toy_model(), base, K=64, out_snap=cfg).eval(), LN.LaneNet(_toy_model(), zero, K=64, out_snap=cfg, chain=dict(window=3.0, thr=0.05, rounds=2)).eval()
    with torch.no_grad():
        (o0, t0), (o1, t1) = off(x), on(x)
    assert "snap_pos" in t0 and "snap_pos" not in t1 and "centre1" in t1 and "centre1" not in t0, "with a chain the snap waits for the fused positions"
    with torch.no_grad():
        d0, d1 = off.delivered(t0, o0), on.delivered(t1, o1)
    assert all(torch.equal(o0[k], o1[k]) for k in o0 if torch.is_tensor(o0[k])) and sorted(set(o1) - set(o0)) == ["bcommon", "btok"], "the scale head adds two outputs and changes none"
    assert torch.equal(d0["pos"], d1["pos"]) and torch.equal(d0["dirv"], d1["dirv"]) and "btok" not in d0 and torch.equal(d1["btok"], d1["btok0"]), "the start of a chain run delivers the champion's nodes"
    assert "pos_pre" not in d0 and "dirv_pre" not in d0 and torch.equal(d1["pos_pre"], t1["pos"]) and torch.equal(d1["dirv_pre"], t1["dirv"]), "the champion's delivered tokens are as before; a head with a scale adds the pre-snap fields"
    assert bool(on.fused(t1, o1)["parent"].eq(-1).all()), "equal scales: nobody has a parent"
    sig2 = LN.build_head(dict(tok_sigma=1))
    sig2.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        sig2.sigma_head.weight.copy_(0.3 * torch.randn(1, 64, generator=torch.Generator().manual_seed(2)))
    eng, ref = LN.LaneNet(_toy_model(), sig2, K=64, chain=dict(window=3.0, thr=0.05, rounds=1)).eval(), LN.LaneNet(_toy_model(), sig2, K=64).eval()
    dec = RO.Decode(link_thr=0.05, link_thr_long=0.05, keep_thr=0.9, none_gate=False)
    with torch.no_grad():
        oe, te = eng(x)
        fe = eng.fused(te, oe)
        g, g0 = eng.graph(x, dec)[0], ref.graph(x, dec)[0]
    rec = RO.batch_dump(oe, dict(token=[None], row=[-1], tokens_np=[LLD.tokens_np(LLD.host_tokens(te), 0)]))[0]
    tn = LLD.tokens_np(LLD.host_tokens(dict(te, pos=fe["pos"])), 0)
    want = RO.graph(tn, rec, tn["valid"], dec)
    assert int((fe["parent"] >= 0).sum()) > 0 and float((fe["pos"] - te["pos"]).abs().max()) > 1e-3, "the toy's chain moves nothing"
    assert len(g["nodes"]["pos"]) > 0 and np.array_equal(g["nodes"]["pos"], want["nodes"]["pos"]) and not np.array_equal(g["nodes"]["pos"], g0["nodes"]["pos"]), "graph() delivers the fused positions"
    # the pixel scale at the token: the ramp of a map read at the tokens, an input of a head with sigma 2
    a, c = 0.02, -0.03
    ii = torch.arange(100.0) - 50 + 0.5
    ramp = (a * ii[:, None] + c * ii[None, :])[None, None]
    pix = LN.build_head(dict(tok_sigma=1, sigma_pix=1))
    with torch.no_grad():
        pix.sigma_head.weight[0, -1] = 0.5
    npx = LN.LaneNet(_toy_model(), pix, K=64).eval()
    P = npx.pyramid(x)
    with torch.no_grad():
        tkp = npx.tokens(x, P=dict(P, logb1=ramp))[1]
        ob, oc = npx(x, P=dict(P, logb1=ramp))[0], npx(x, P=dict(P, logb1=ramp + 1.0))[0]
        k_ = LN.LaneNet(_toy_model(), sig, K=64).tokens(x, P=dict(P, logb1=ramp))[1]
        none = npx.tokens(x, P=P)[1]
    inside = tkp["valid"] & (tkp["pos"].abs().amax(-1) < 49)
    assert int(inside.sum()) > 8 and torch.allclose(tkp["logb_pix"][inside], (a * tkp["pos"][..., 0] + c * tkp["pos"][..., 1])[inside], atol=1e-5), "logb_pix is not the map at the token"
    assert "logb_pix" not in k_ and "logb_pix" not in none and torch.equal(LN.head_batch(tkp)["logb_pix"], tkp["logb_pix"]) and "logb_pix" not in LN.head_batch(k_), "logb_pix only for a head with sigma 2 and a map with logb1"
    assert not torch.equal(ob["btok"], oc["btok"]), "the head does not read the pixel scale"
    # the lookup moves no node (review N3, R14): a loss on the token scale reaches the map logb1 and, through the lookup, no parameter of the node head; the same lookup
    # with the position as it was (the grid gradient d map / d position) does reach them on this toy, so the check can see it
    from lane_center.net.model import qnodes as QN
    pix_live = LN.build_head(dict(tok_sigma=1, sigma_pix=1))                                  # the head of stage 2: its inputs keep their graph
    pix_live.load_state_dict(pix.state_dict())
    pix_live.live_inputs = True
    net_t = LN.LaneNet(_toy_model(), pix_live, K=64, train_nodes=True).eval()
    ramp_g = ramp.clone().requires_grad_(True)
    out_g, tk_g = net_t(x, P=dict(net_t.pyramid(x), logb1=ramp_g))
    keep = tk_g["valid"]
    g_map = torch.autograd.grad(out_g["btok"][keep].sum(), ramp_g, retain_graph=True)[0]
    assert float(g_map.abs().sum()) > 0, "a loss on the token scale does not reach the pixel scale's map"
    g_nodes = torch.autograd.grad(tk_g["logb_pix"][keep].sum(), net_t.node_params(), retain_graph=True, allow_unused=True)
    assert all(g is None or float(g.abs().max()) == 0.0 for g in g_nodes), "the pixel scale's lookup moves the node head"
    g_old = torch.autograd.grad(QN.sample(ramp_g.detach(), tk_g["pos"].transpose(1, 2)[..., None])[:, 0, :, 0][keep].sum(), net_t.node_params(), allow_unused=True)
    assert any(g is not None and float(g.abs().max()) > 0 for g in g_old), "the toy cannot tell a lookup that moves the node head"
    # a checkpoint of a chain run
    b_args = dict(width=16, soft_nms=["mnms", 1.75, 0.1])
    b = QG.from_args(b_args)
    with torch.no_grad():
        b.nodes.head1.bias[0] = 3.0
    net_c = LN.LaneNet(b, sig2, K=64, out_snap=cfg, chain=dict(window=2.5, thr=0.05, rounds=2)).eval()
    with tempfile.TemporaryDirectory() as tmp:
        args = dict(tok_sigma=1, fuse=1, fuse_window=2.5, fuse_thr=0.05, fuse_rounds=2, output_snap=cfg)
        torch.save(dict(state=sig2.state_dict(), args=args, b_state=b.state_dict(), b_args=b_args), os.path.join(tmp, "chain.pt"))
        torch.save(dict(state=sig2.state_dict(), args=dict(args, fuse=0), b_state=b.state_dict(), b_args=b_args), os.path.join(tmp, "nofuse.pt"))
        back = LN.LaneNet.from_checkpoint(os.path.join(tmp, "chain.pt"), K=64)[0]
        nf = LN.LaneNet.from_checkpoint(os.path.join(tmp, "nofuse.pt"), K=64)[0]
        assert back.chain == dict(window=2.5, thr=0.05, rounds=2) and back.head.sigma == 1 and back.out_snap == cfg and nf.chain is None and nf.head.sigma == 1, "a chain run's file rebuilds the chain and the scale head"
        with torch.no_grad():
            g1, g2, g3 = (n.graph(x, dec)[0]["nodes"]["pos"] for n in (net_c, back, nf))
        assert np.array_equal(g1, g2) and not np.array_equal(g1, g3), "the chain run's file loaded back delivers the chain's nodes"


def _t_amap():
    """D172, the assignment of the tokens to the map's pieces: the map's batch tensors; the labels by hand (on a lane, its map pieces; a piece the map lacks,
    the dustbin; between 1 and 2 m no label; far, the dustbin at its weight); the loss by hand; a network with an `amap` head gives every token a distribution
    over the frame's pieces and the dustbin, the loss reaches the map encoder, the assigner, the head and the node head; without `amap` nothing changes"""
    from lane_center.net.loss import loss_jtoken as LJ
    from lane_center.net.prep import map_sim as MS
    from lane_center.net.prep import map_store as MST
    ys = lambda x0: np.stack([np.full(41, x0), np.arange(-20.0, 20.5, 1.0)], 1)  # noqa: E731
    g = dict(pieces=[QT._piece("A", ys(0.0), succ=()), QT._piece("B", ys(4.0))], events=[], sample="tok")
    g["pieces"][0]["right"], g["pieces"][1]["left"] = ["B"], ["A"]
    mp = MS.make_map(g, "exact")
    it = MST.map_item(g, mp)
    assert it["piece_map"] == [[0], [1]] and len(it["lane_pts"]) == 82 and set(it["lane_piece"].tolist()) == {0, 1}
    empty = MS.make_map(dict(pieces=[], events=[], sample="e"), "exact")
    maps, ids = MST.batch_maps([mp, empty])
    assert ids == [["A", "B"], []] and maps["kmask"].tolist() == [[True, True], [False, False]] and maps["tmask"][1].sum() == 0 and maps["map_pos"].shape[0] == 2
    pos = np.array([[[0.3, 0.0], [3.6, 5.0], [1.5, 0.0], [10.0, 0.0], [0.0, 1.0]], [[0.0, 0.0]] * 5])
    valid = np.array([[True, True, True, True, False], [True, False, False, False, False]])
    tgt, dust, w = MST.assign_targets(pos, valid, [it, dict(piece_map=[], lane_pts=np.zeros((0, 2)), lane_piece=np.zeros(0, int))], 2)
    assert tgt[0, 0].tolist() == [True, False] and tgt[0, 1].tolist() == [False, True] and w[0, :2].tolist() == [1.0, 1.0], "on a lane: its map piece"
    assert w[0, 2] == 0 and not dust[0, 2] and not tgt[0, 2].any(), "1 - 2 m from a lane: no label"
    assert dust[0, 3] and abs(w[0, 3] - MST.DUST_W) < 1e-6 and w[0, 4] == 0 and dust[1, 0] and abs(w[1, 0] - MST.DUST_W) < 1e-6, "far, or no lane at all: the dustbin"
    it2 = dict(it, piece_map=[[], [1]])                                                        # piece A missing from the map
    t2, d2, w2 = MST.assign_targets(pos[:1], valid[:1], [it2], 2)
    assert d2[0, 0] and w2[0, 0] == 1.0 and not t2[0, 0].any(), "on a lane the map lacks: the dustbin, full weight"
    two = dict(piece_map=[[0], [1]], lane_pts=np.array([[0.0, 0.0], [0.5, 0.0]]), lane_piece=np.array([0, 1]))
    t3, d3, w3 = MST.assign_targets(np.array([[[0.2, 0.0], [-0.5, 0.0]]]), np.ones((1, 2), bool), [two], 2)
    assert t3[0].tolist() == [[True, True], [True, False]] and w3[0].tolist() == [1.0, 1.0] and not d3.any(), "within TIE of the nearest distance: both"
    P = torch.tensor([[[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.3, 0.3, 0.4], [0.2, 0.2, 0.6], [1 / 3] * 3]])
    l, acc = LJ.assign_nll(P, torch.from_numpy(tgt[:1]), torch.from_numpy(dust[:1]), torch.from_numpy(w[:1]))
    want = -(np.log(0.7) + np.log(0.6) + MST.DUST_W * np.log(0.6)) / (2 + MST.DUST_W)
    assert abs(float(l) - want) < 1e-6 and acc == 1.0, (float(l), want, acc)
    # the network: an amap head on the toy B'
    x = torch.randn(1, 39, 200, 200)
    mp1 = MS.make_map(dict(pieces=[QT._piece("A", ys(0.0)), QT._piece("B", ys(4.0))], events=[], sample="t"), "exact")
    maps1 = MST.batch_maps([mp1])[0]
    head = LN.build_head(dict(assign_map=1, live_inputs=1))
    plain = LN.build_head(dict(live_inputs=1))
    assert head.amap and not plain.amap and set(plain.state_dict()) < set(head.state_dict())
    assert {k.split(".")[0] for k in set(head.state_dict()) - set(plain.state_dict())} == {"amap_enc", "amap_asg"}
    net = LN.LaneNet(_toy_model(), head, K=32, train_nodes=True)
    net.train()
    o, tk = net(x, maps1)
    assert o["assign"].shape == (1, 32, 3) and torch.allclose(o["assign"].sum(-1), torch.ones(1, 32), atol=1e-5)
    o["assign"][..., 0].sum().backward()
    for name, mod in (("map encoder", head.amap_enc), ("assigner", head.amap_asg), ("head", head.layers), ("node head", net.b.nodes)):
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in mod.parameters()), f"the assignment gives the {name} no gradient"
    plain.load_state_dict({k: v for k, v in head.state_dict().items() if k in plain.state_dict()})
    net.eval()
    with torch.no_grad():
        oa = net(x, maps1)[0]
        net.head = plain
        op = net(x, maps1)[0]
    assert "assign" not in op and torch.equal(oa["logp"], op["logp"]), "the assignment changes nothing of the wiring"
    # D184, assign_detach: the same assignment, but its loss reaches the map encoder and the assigner and nothing else: not the head, not B'
    cut = LN.build_head(dict(assign_map=1, assign_detach=1, live_inputs=1))
    assert cut.amap_detach and not head.amap_detach
    cut.load_state_dict(head.state_dict())
    net2 = LN.LaneNet(_toy_model(), cut, K=32, train_nodes=True)
    net2.train()
    o2, _ = net2(x, maps1)
    o2["assign"][..., 0].sum().backward()
    got = lambda ps: any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in ps)  # noqa: E731
    assert got(cut.amap_enc.parameters()) and got(cut.amap_asg.parameters()), "the detached assignment no longer trains the map modules"
    assert not got(p for n, p in cut.named_parameters() if not n.startswith(("amap_enc.", "amap_asg."))), "the detached assignment gives the head a gradient"
    assert not got(net2.b.parameters()), "the detached assignment gives B' a gradient"
    from lane_center.evaluation import assign_eval as AE
    Pg = AE.geometric(mp1, np.array([[0.2, 3.0], [3.9, -2.0], [30.0, 30.0]]), np.array([[0.0, 1.0]] * 3))
    assert Pg.shape == (3, 3) and Pg[0].argmax() == 0 and Pg[1].argmax() == 1 and Pg[2].argmax() == 2, Pg
    print("amap (D172): the map batch, labels and loss by hand, the head's distribution over the pieces, the gradient to the map encoder / assigner / head / node "
          "head, the wiring untouched, the geometric baseline: ok")


def _t_context():
    """E469 changes 1 and 2 in the network: the 4 m and 8 m maps at the tokens reach the head (a graph to the pyramid, none under the shield's detached one);
    model.pt of a wider B' loads back, also through the predict step's `live_source`, and gives the same graph"""
    from lane_center.evaluation import lane_predict as LPR
    from lane_center.net.model import pyramid as PY
    K, B = 64, 2
    torch.manual_seed(5)
    b_args = dict(width=16, node_d=32, soft_nms=["mnms", 1.75, 0.1])
    b = QG.from_args(b_args)
    with torch.no_grad():
        b.nodes.head1.bias[0] = 3.0                                                         # tokens exist
    args = dict(node_d=32, head_d=32, head_ffn=48, ctx_append=[4, 8], live_inputs=1)
    head = LN.build_head(args, width=16)
    head.set_step(JK.SWITCH)
    assert b.nodes.d == 32 and head.proj.in_features == 32 and head.cproj.in_features == 7 * 16 and head.layers[0].ffn[0].out_features == 48
    with torch.no_grad():                                                                   # the zero-initialised projection as after some steps
        for p in head.cproj.parameters():
            p.normal_(0.0, 0.3)
    net = LN.LaneNet(b, head, K=K, train_nodes=True, train_pyr=True, out_snap=QS.OUT_DEFAULT)
    x = torch.randn(B, 39, 200, 200).half()
    P = net.pyramid(x)
    no, tk = net.tokens(x, P=P)
    assert tk["ctxa"].shape == (B, K, 7 * 16) and torch.equal(tk["ctxa"], PY.context_at(P, tk["pos"], (4, 8))) and "ctxa" in LN.head_batch(tk)
    e3 = list(net.b.pyr.e3.parameters())
    # the two ways of the lookup's gradient apart (through the node positions a gradient reaches the encoders whatever the lookup does): fresh leaves for the
    # coarse maps, which no position was computed from, and the positions themselves (R14 is open here: the lookup moves a node)
    leaf = {k: P[k].detach().requires_grad_(True) for k in ("feat4", "feat8")}
    maps = torch.autograd.grad(net.tokens(x, P=dict(P, **leaf))[1]["ctxa"].sum(), list(leaf.values()), retain_graph=True)
    assert all(float(g.abs().sum()) > 0 for g in maps), "the lookup keeps no gradient to the 4 m / 8 m maps"
    moved = torch.autograd.grad(tk["ctxa"].sum(), tk["pos"], retain_graph=True)[0]
    assert float(moved.abs().sum()) > 0, "the lookup gives the node positions no gradient"
    cut = net.tokens(x, P={k: v.detach() for k, v in P.items()})[1]
    assert all(g is None for g in torch.autograd.grad(cut["ctxa"].sum() + cut["pos"].sum(), e3, allow_unused=True)), "on the detached pyramid nothing reaches it"
    net.train()
    out = net.head(LN.head_batch(tk))
    got = torch.autograd.grad(out["types"].sum(), [tk["ctxa"], tk["tok"]], retain_graph=True)
    assert all(float(g.abs().sum()) > 0 for g in got), "the head does not read the appended context"
    net.eval()
    dec = RO.Decode(link_thr=0.05, link_thr_long=0.05, keep_thr=2.0, none_gate=False)        # every valid token is a node
    g = net.graph(x, dec)
    assert all(len(g[i]["nodes"]["pos"]) > 0 for i in range(B))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model.pt")
        torch.save(dict(state=head.state_dict(), args=dict(args, output_snap=QS.OUT_DEFAULT, seed=0, train_nodes=1), b_state=b.state_dict(), b_args=b_args), path)
        back, ck = LN.LaneNet.from_checkpoint(path, K=K)
        src, source = LPR.live_source(path, ck, dict(seed=0, ident="e292_a"), K)           # the base B' has another node width: the file's own b_args
        assert back.b.nodes.d == src.b.nodes.d == 32 and source["arch"] == "b_args" and back.head.append_levels == (4, 8)
        for n_ in (back, src):
            h = n_.graph(x, dec)
            assert all(np.array_equal(h[i][k]["pos" if k == "nodes" else "src"], g[i][k]["pos" if k == "nodes" else "src"]) for i in range(B) for k in ("nodes", "links")), \
                "model.pt loaded back gives another graph"
    print("context and widths (E469) in the network: the coarse maps at the tokens, the pyramid's gradient, the wider model.pt back through the predict step: ok")


def selftest():
    torch.manual_seed(0)
    _t_targets()
    _t_tokens()
    _t_labels()
    _t_data()
    _t_compare()
    _t_vs_cache()
    _t_guards()
    _t_source()
    _t_pyr()
    _t_graph()
    _t_snap()
    _t_out_snap()
    _t_thin()
    _t_learned_nms()
    _t_chain()
    _t_amap()                                   # last: the older parts kill the mutants of the head's inputs by an assertion, before this one could crash on them
    _t_context()
    print("test_lane_net selftest ok")


def commands(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("check")
    s.add_argument("--split", default="val", choices=("val", "train"))
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--n", type=int, default=20)
    s = sub.add_parser("fixture")
    s.add_argument("--split", default="val", choices=("val", "train"))
    s.add_argument("--n", type=int, default=40)
    s.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    s.add_argument("--gpu", action="store_true", help="on the GPU: every difference must be exactly zero (exit code 1 otherwise; the acceptance rule is in the module docstring)")
    s.add_argument("--bs", type=int, default=4, help="the batch size of the live batches: 4 = the cache build's (the parity of the acceptance rule); another size repeats the check at the trainer's batch size")
    s.add_argument("--out", default=None)
    s = sub.add_parser("grad")
    s.add_argument("--split", default="val", choices=("val", "train"))
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--n", type=int, default=2)
    s.add_argument("--head", default=None, help="a head run under runs/ (e.g. e373_cb_s0, the champion's stage-1 head of seed 0); default a fresh head")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))                                      # a shared box: 2 threads unless told otherwise
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "check":
        sys.exit(0 if check(a.split, a.seed, n=a.n)["ok"] else 1)
    elif a.cmd == "grad":
        grad(a.split, a.seed, a.n, a.head)
    else:
        r = fixture(a.split, a.n, tuple(a.seeds), a.gpu, bs=a.bs)
        if a.out:
            with open(a.out if os.path.isabs(a.out) else os.path.join(BP.ROOT, a.out), "w") as fh:
                json.dump(r, fh, indent=1)
        ok = r["ok"] if a.gpu else r["labels_ok"] and (r["live_close"] or a.bs != 4)                                                           # the CPU has no say on the model's numerics, only on the label step
        print(f"FIXTURE bs {a.bs} " + ("PASS" if ok else "FAIL") + (" (the whole path is exactly the cache" + ("" if r["parity_at_cache_bs"] else f", at bs {a.bs}, NOT the cache build's bs 4") + ")" if a.gpu else " (CPU: the label step on the cached tokens is exact; the token path within CPU_TOL of the cache at bs 4, exact only on the GPU)"))
        sys.exit(0 if ok else 1)


# ------------------------------------------------------------------------------------------------------------------------------ the mutants (the text below this line is not mutated)
HERE = os.path.abspath(__file__)
ME = "lane_center.net.tests.test_lane_net"                                                              # this test as a module: a child runs it, a T mutant stands in for it
SOURCES = dict(N=os.path.join(BP.ROOT, "net", "model", "lane_net.py"), D=os.path.join(BP.ROOT, "net", "prep", "lane_live_data.py"), S=os.path.join(BP.ROOT, "net", "model", "qsnap.py"), H=os.path.join(BP.ROOT, "net", "model", "qthin.py"), Q=os.path.join(BP.ROOT, "net", "model", "qlearn.py"), T=HERE)
MODULES = dict(N="lane_center.net.model.lane_net", D="lane_center.net.prep.lane_live_data", S="lane_center.net.model.qsnap", H="lane_center.net.model.qthin", Q="lane_center.net.model.qlearn", T=ME)
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")                                        # a shared box: one thread per test process
ASSERTED = re.compile(r"^(AssertionError|RuntimeError: accepted although)", re.M)                       # how a test names its own failure
MARK = "\n# " + "-" * 126 + " the mutants (the text below this line is not mutated)\n"

HEAD_IN = "return {k: tk[k] for k in GRAPH_KEYS + (\"valid\",)}"
LABEL_CALL = "tables[b], K=K, allowed=None if allowed is None else allowed[b])"
TNP = "floats.update({\"np_\" + k: gap(tok(a[\"tnp\"], k, ja), tok(w[\"tnp\"], k, jw)) for k in NP_KEYS})"
CHECK_ORDER = "check_order(cache_dir or LP.cache_dir(split, seed, ident), self.rows, self.tokens)"
ORDER_ASSERT = "assert [int(r) for r in fr[\"rows\"]] == [int(r) for r in rows] and list(fr[\"tokens\"]) == list(tokens)"

MUTANTS = [
    ("D", "the item of frame i is frame i + 1", "o = self.td[i]", "o = self.td[(i + 1) % len(self.rows)]"),
    ("D", "every frame of a batch gets the table of the first", "table=[o[\"table\"] for o in b]", "table=[b[0][\"table\"] for o in b]"),
    ("D", "the TEST guard is removed", "check_rows(split, self.rows)  ", "pass  "),
    ("D", "the TEST guard ignores the order of VAL", "assert [int(r) for r in rows] == sv, \"the rows of the VAL cache", "assert sorted(int(r) for r in rows) == sorted(sv), \"the rows of the VAL cache"),
    ("D", "LiveData skips the order check", CHECK_ORDER, "pass"),
    ("D", "the order check ignores the rows", ORDER_ASSERT, "assert list(fr[\"tokens\"]) == list(tokens)"),
    ("D", "the order check ignores the tokens", ORDER_ASSERT, "assert [int(r) for r in fr[\"rows\"]] == [int(r) for r in rows]"),
    ("D", "the checkpoint of the cache is not checked", "assert got == want, f\"{run}/model.pt", "assert True, f\"{run}/model.pt"),
    ("N", "tok is not rounded to float16", "return x.half().float()", "return x.clone()"),
    ("N", "the gradient of tok is rounded to float16", "    def backward(ctx, g):\n        return g", "    def backward(ctx, g):\n        return g.half().float()"),
    ("N", "tok is gathered from the wrong cells", "tk[\"cell\"].long()[:, None, :].expand(", "tk[\"cell\"].long().flip(1)[:, None, :].expand("),
    ("N", "the graph is cut in the gather of tok", "tok = no[\"tok\"].flatten(2).gather(", "tok = no[\"tok\"].detach().flatten(2).gather("),
    ("D", "the graph is cut in the token inputs", HEAD_IN, "return {k: tk[k].detach() for k in GRAPH_KEYS + (\"valid\",)}"),
    ("D", "e and e_raw are swapped", HEAD_IN, "return {k: tk[\"e_raw\" if k == \"e\" else \"e\" if k == \"e_raw\" else k] for k in GRAPH_KEYS + (\"valid\",)}"),
    ("D", "the head's inputs lack valid", HEAD_IN, "return {k: tk[k] for k in GRAPH_KEYS}"),
    ("D", "the head's input keys lose the flags", "GRAPH_KEYS = tuple(k for k in LP.TOKEN_FIELDS if k != \"valid\")", "GRAPH_KEYS = tuple(k for k in LP.TOKEN_FIELDS if k not in (\"valid\", \"flags\"))"),
    ("D", "the labels are those of another K", LABEL_CALL, "tables[b], K=K // 2, allowed=None if allowed is None else allowed[b])"),
    ("D", "the labels are made of tokens that carry the graph", "return {k: tk[k].detach().cpu().numpy() for k in", "return {k: tk[k].cpu().numpy() for k in", "requires grad"),
    ("D", "the pair gate is read from the wrong direction", "else allowed[b])", "else allowed[b].T)"),
    ("N", "the pair gate is computed although it is off", "pair_gate(tk, self.K) if gate else None", "pair_gate(tk, self.K) if True else None"),
    ("N", "the network does not pass the gate on", "batch=self.labelled(tk, tables, token, row, gate))", "batch=self.labelled(tk, tables, token, row))"),
    ("D", "a frame over PMAX is not named", "raise LabelOverflow(token[b], e.pairs) from e", "raise"),
    ("D", "a PMAX overflow names the wrong frame", "raise LabelOverflow(token[b], e.pairs)", "raise LabelOverflow(token[0], e.pairs)"),
    ("D", "a PMAX overflow names the wrong count", "raise LabelOverflow(token[b], e.pairs)", "raise LabelOverflow(token[b], 0)"),
    ("D", "ylong is classed by twice the chord", "ylong=LP.chord_long(y, tnp[\"pos\"])", "ylong=LP.chord_long(y, 2 * tnp[\"pos\"])"),
    ("D", "ylong marks every positive pair", "ylong=LP.chord_long(y, tnp[\"pos\"])", "ylong=(y > 0)"),
    ("D", "gt_out is lost", "gt_out=int(lab[\"gt_out\"])", "gt_out=0"),
    ("D", "the row of a frame is that of the first", "row=int(row[b])", "row=int(row[0])"),
    ("D", "the token of a frame is that of the first", "token=token[b], row=", "token=token[0], row="),
    ("D", "tokens_np s_p is the existence", "s_p=tn[\"s_p\"][b].astype(np.float64)", "s_p=tn[\"e_p\"][b].astype(np.float64)"),
    ("D", "tokens_np e_p is the section start", "e_p=tn[\"e_p\"][b].astype(np.float64)", "e_p=tn[\"s_p\"][b].astype(np.float64)"),
    ("D", "tokens_np flags_p is the existence", "flags_p=tn[\"flags_p\"][b].astype(np.float64)", "flags_p=tn[\"e_p\"][b][:, None].repeat(8, 1).astype(np.float64)"),
    ("D", "tokens_np dirv is the position", "dirv=tn[\"dirv\"][b].astype(np.float64)", "dirv=tn[\"pos\"][b].astype(np.float64)"),
    ("D", "the label gd is lost", "label=dict(gt_id=lab[\"gt_id\"], gd=lab[\"gd\"],", "label=dict(gt_id=lab[\"gt_id\"], gd=np.zeros_like(lab[\"gd\"]),"),
    ("D", "the label flags are those of the aux", "gt_flags=lab[\"gt_flags\"], gt_aux=lab[\"gt_aux\"]", "gt_flags=np.pad(lab[\"gt_aux\"], ((0, 0), (0, 5))), gt_aux=lab[\"gt_aux\"]"),
    ("D", "the node targets are transposed", "return {k: g[k] for k in NODE_KEYS}", "return {k: np.swapaxes(g[k], -1, -2) for k in NODE_KEYS}"),
    ("N", "the pyramid is left in train mode", "        super().train(mode)\n        self.b.eval()\n", "        super().train(mode)\n"),
    ("N", "the node head is frozen", "self.b.nodes.parameters():\n                p.requires_grad_(True)", "self.b.nodes.parameters():\n                p.requires_grad_(False)"),
    ("N", "train_pyr leaves the pyramid under no_grad", "with contextlib.nullcontext() if self.train_pyr else torch.no_grad():", "with torch.no_grad():"),
    ("N", "train_pyr does not unfreeze the pyramid", "        if self.train_pyr:\n            for p in self.b.pyr.parameters():", "        if False:\n            for p in self.b.pyr.parameters():"),
    ("N", "train_pyr unfreezes the whole of B'", "            for p in self.b.pyr.parameters():\n                p.requires_grad_(True)", "            for p in self.b.parameters():\n                p.requires_grad_(True)"),
    ("N", "train_pyr without train_nodes is accepted", "assert train_nodes or not train_pyr,", "assert True,"),
    ("N", "pyr_params lists the node head", "return [p for p in self.b.pyr.parameters() if p.requires_grad]", "return [p for p in self.b.nodes.parameters() if p.requires_grad]"),
    ("N", "node_params lists every trained tensor", "return [p for p in self.b.nodes.parameters() if p.requires_grad]", "return self.trainable()"),
    ("N", "the pyramid is not frozen", "        for p in self.b.parameters():\n            p.requires_grad_(False)", "        for p in self.b.nodes.parameters():\n            p.requires_grad_(False)"),
    ("N", "train_nodes=False is ignored", "        if train_nodes:\n", "        if True:\n"),
    ("N", "trainable() lists the frozen parameters", "return [p for p in self.b.parameters() if p.requires_grad]", "return [p for p in self.b.parameters()]"),
    ("N", "B' runs inside the trainer's autocast", "with torch.autocast(device_type=dev.type, enabled=False) if float32 else contextlib.nullcontext():", "with contextlib.nullcontext():"),
    ("N", "graph() ignores the decode it is given", "return [RO.graph(t, f, t[\"valid\"], decode) for", "return [RO.graph(t, f, t[\"valid\"]) for"),
    ("N", "graph() writes the nodes of the first frame", "frames = [LLD.tokens_np(tn, b) for b in range(len(x))]", "frames = [LLD.tokens_np(tn, 0) for b in range(len(x))]"),
    ("N", "a checkpoint's trained B' is not loaded", "        if \"b_state\" in ck:\n            b.load_state_dict(ck[\"b_state\"])\n", ""),
    ("N", "a checkpoint of a removed option loads", "        check_removed(ck[\"args\"], path)\n        head = build_head(ck[\"args\"], b.pyr.w)", "        head = JK.JTokenHead(d=ARCH[\"d\"], heads=ARCH[\"heads\"], layers=ARCH[\"layers\"], ffn=ARCH[\"ffn\"])"),
    ("N", "a loaded network stays in train mode", "return net.to(device).eval(), ck", "return net.to(device), ck"),
    ("N", "the output snap of a run is not read", "out_snap=a.get(\"output_snap\")", "out_snap=None"),
    ("N", "the close-token step of a run is not read", "nms=a.get(\"token_nms\")", "nms=None"),
    ("N", "the close-token step is skipped", "if self.nms is not None:", "if False:"),
    ("N", "the learned close-token step of a run is not read", "nms_learn = a.get(\"token_nms_learn\")", "nms_learn = None"),
    ("N", "the learned step's weights are not loaded", "        if nms_learn:\n            net.nms_learn.load_state_dict(ck[\"nms_state\"])\n", ""),
    ("N", "a checkpoint with weights and no settings loads", "assert (\"nms_state\" in ck) == bool(nms_learn),", "assert (\"nms_state\" in ck) >= bool(nms_learn),"),
    ("N", "a checkpoint with the settings and no weights loads", "assert (\"nms_state\" in ck) == bool(nms_learn),", "assert (\"nms_state\" in ck) <= bool(nms_learn),"),
    ("N", "the learned close-token step is skipped", "if self.nms_learn is not None:", "if False:"),
    ("N", "the learned close-token step runs in the caller's autocast", "                with torch.autocast(device_type=dev.type, enabled=False):\n                    tk = self.nms_learn(tk)", "                if True:\n                    tk = self.nms_learn(tk)"),
    ("N", "the learned and the fixed close-token step are accepted together", "assert nms is None or nms_learn is None,", "assert True,"),
    ("N", "the network has no learned step's tensors for a trainer", "return [] if self.nms_learn is None else list(self.nms_learn.parameters())", "return []"),
    ("N", "the learned step is built first: the head's tensors are no longer first", "        self.head, self.b = head, b  ", "        self.nms_learn = None if nms_learn is None else QL.LearnedNms(nms_learn)\n        self.head, self.b = head, b  "),
    ("N", "the appended context is read beside the tokens (E469)", "PY.context_at(P, tk[\"pos\"], levels)", "PY.context_at(P, tk[\"pos\"] + 1.0, levels)"),
    ("N", "delivered drops the chord blend", "dirv = QS.chord_blend(sd, sp, out, self.out_snap[\"chord\"], self.out_snap[\"chord_mass0\"])", "dirv = sd"),
    ("N", "delivered keeps the unmoved positions", "sp, sd = tk[\"snap_pos\"], tk[\"snap_dirv\"]", "sp, sd = tk[\"pos\"], tk[\"dirv\"]"),
    ("N", "the sigma chain: the snap comes before the fusion", "sp, sd = QS.snap(fz[\"pos\"], tk[\"dirv\"], tk[\"centre1\"], {k: self.out_snap[k] for k in QS.KEYS})",
     "sp, sd = QS.snap(tk[\"pos\"], tk[\"dirv\"], tk[\"centre1\"], {k: self.out_snap[k] for k in QS.KEYS})\n            sp = sp + (fz[\"pos\"] - tk[\"pos\"])"),
    ("N", "the sigma chain: the fused positions are not delivered without the snap", "return tk if fz is None else dict(tk, pos=fz[\"pos\"], btok=fz[\"b\"], btok0=fz[\"raw\"], pos_pre=fz[\"pos\"], dirv_pre=tk[\"dirv\"])", "return tk if fz is None else dict(tk, btok=fz[\"b\"], btok0=fz[\"raw\"], pos_pre=fz[\"pos\"], dirv_pre=tk[\"dirv\"])"),
    ("N", "the sigma chain: delivered carries the head's scale as the fused one", "dict(tk, pos=sp, dirv=dirv, btok=fz[\"b\"], btok0=fz[\"raw\"], pos_pre=fz[\"pos\"], dirv_pre=tk[\"dirv\"])", "dict(tk, pos=sp, dirv=dirv, btok=fz[\"raw\"], btok0=fz[\"raw\"], pos_pre=fz[\"pos\"], dirv_pre=tk[\"dirv\"])"),
    ("N", "the sigma chain: chain_of ignores the link threshold", "thr=float(args[\"fuse_thr\"])", "thr=0.3"),
    ("N", "the sigma chain: chain_of ignores the rounds", "rounds=int(args[\"fuse_rounds\"])", "rounds=1"),
    ("N", "the sigma chain: a checkpoint's chain is not read", "nms_learn=nms_learn, chain=chain_of(a))", "nms_learn=nms_learn)"),
    ("N", "the sigma chain: the fusion reads the long links", "out[\"logp\"][:, 0, :, :K].exp() * out[\"cand\"][:, 0]", "out[\"logp\"][:, 1, :, :K].exp() * out[\"cand\"][:, 1]"),
    ("N", "the sigma chain: a chain without a scale head is accepted", "assert chain is None or getattr(head, \"sigma\", 0),", "assert True,"),
    ("N", "the sigma chain: a chain with refine_positions is accepted", "assert chain is None or getattr(head, \"refine\", None) is None,", "assert True,"),
    ("N", "the sigma chain: the snap is taken before the head although the chain fuses first", "                if self.chain is None:\n                    sp, sd = QS.snap(tk[\"pos\"]", "                if True:\n                    sp, sd = QS.snap(tk[\"pos\"]"),
    ("N", "the sigma chain: the pixel scale is read at the swapped coordinates", "QN.sample(P[\"logb1\"], tk[\"pos\"].detach().transpose(1, 2)[..., None])", "QN.sample(P[\"logb1\"], tk[\"pos\"].detach().flip(-1).transpose(1, 2)[..., None])"),
    ("N", "the sigma chain: pos_pre of a snapped head is the snapped position", "dict(tk, pos=sp, dirv=dirv, btok=fz[\"b\"], btok0=fz[\"raw\"], pos_pre=fz[\"pos\"]", "dict(tk, pos=sp, dirv=dirv, btok=fz[\"b\"], btok0=fz[\"raw\"], pos_pre=sp"),
    ("N", "the sigma chain: dirv_pre is the snapped direction", "pos_pre=fz[\"pos\"], dirv_pre=tk[\"dirv\"])\n\n    def labelled", "pos_pre=fz[\"pos\"], dirv_pre=dirv)\n\n    def labelled"),
    ("N", "the sigma chain: the champion's delivered tokens carry pos_pre", "return dict(tk, pos=sp, dirv=dirv) if fz is None else", "return dict(tk, pos=sp, dirv=dirv, pos_pre=tk[\"pos\"]) if fz is None else"),
    ("N", "the sigma chain: the pixel scale lookup moves the node positions", "QN.sample(P[\"logb1\"], tk[\"pos\"].detach().transpose(1, 2)[..., None])", "QN.sample(P[\"logb1\"], tk[\"pos\"].transpose(1, 2)[..., None])"),
    ("N", "the sigma chain: the head's inputs lack the pixel scale", "    if \"logb_pix\" in tk:\n        b[\"logb_pix\"] = tk[\"logb_pix\"]\n", "", "KeyError: 'logb_pix'"),
    ("N", "the sigma chain: sigma_pix does not make a head with the pixel input", "(2 if args.get(\"sigma_pix\") else 1)", "1"),
    ("N", "graph() delivers the unmoved tokens", "tn = LLD.host_tokens(self.delivered(tk, out))", "tn = LLD.host_tokens(tk)"),
    ("S", "the chord blend reads the long links", "out[\"logp\"][:, 0, :, :K].float().exp() * out[\"cand\"][:, 0]", "out[\"logp\"][:, 1, :, :K].float().exp() * out[\"cand\"][:, 1]"),
    ("S", "the chord blend ignores the links that reach a token", "acc = (w[..., None] * u).sum(2) + (w[..., None] * u).sum(1)", "acc = (w[..., None] * u).sum(2)"),
    ("H", "the ellipse lies along the weaker token", "dj = d[:, None]  ", "dj = d[:, :, None]  "),
    ("H", "the close-token step ignores the direction", "> SAME) & valid[:, None, :]", "> -2.0) & valid[:, None, :]"),
    ("H", "the close-token step ignores the protection", "(1.0 - protect * prot)", "1.0"),
    ("H", "every token covers every other", "stronger = (ej > ei) | ", "stronger = (ej > -1e9) | "),
    ("H", "a thinned token stays valid", "valid=valid & (ep > LC.P_ACTIVE))", "valid=valid)"),
    ("H", "at equal logits the higher index is the stronger", "((ej == ei) & (ix_j < ix_i))", "((ej == ei) & (ix_j > ix_i))"),
    ("H", "the close-token step takes no heading from its own ellipse", "a = (rel * dj).sum(-1)", "a = rel.norm(dim=-1)"),
    ("H", "a negative width is accepted", "assert along > 0 and side > 0 and width > 0 and gamma >= 0", "assert along > 0 and side > 0 and gamma >= 0"),
    ("Q", "the suppressors are the farthest valid tokens", "largest=False).indices", "largest=True).indices"),
    ("Q", "an invalid token is a candidate", "~valid[:, None, :] | torch.eye(", "torch.eye("),
    ("Q", "a token is its own candidate", " | torch.eye(K, dtype=torch.bool, device=p.device)[None]", ""),
    ("Q", "the learned step ignores the direction", " & (cos > QTH.SAME)", " & (cos > -2.0)"),
    ("Q", "the learned step ignores the validity of the suppressor", " & valid[bi, idx]", ""),
    ("Q", "every candidate is stronger", "gate = QTH.outranks(e[:, :, None], e[bi, idx], torch.arange(K, device=e.device)[None, :, None], idx)", "gate = torch.ones_like(idx, dtype=torch.bool)"),
    ("Q", "the order of the candidates is the reverse", "QTH.outranks(e[:, :, None], e[bi, idx],", "QTH.outranks(e[bi, idx], e[:, :, None],"),
    ("Q", "the pair numbers count the ungated pairs as near", "self.stats = dict(pairs=n / gate.shape[0], near=((z.abs() < NEAR) & gate).sum() / gate.shape[0],", "self.stats = dict(pairs=n / gate.shape[0], near=(z.abs() < NEAR).sum() / gate.shape[0],"),
    ("Q", "the mean shift is over every pair", "shift=(shift * gate).sum() / n.clamp_min(1))", "shift=shift.mean())"),
    ("Q", "the pair numbers are not per frame", "self.stats = dict(pairs=n / gate.shape[0],", "self.stats = dict(pairs=n,"),
    ("Q", "the near pairs are not per frame", "near=((z.abs() < NEAR) & gate).sum() / gate.shape[0],", "near=((z.abs() < NEAR) & gate).sum(),"),
    ("Q", "a pair is near within 50 widths", "NEAR = 5.0 ", "NEAR = 50.0 "),
    ("Q", "the pair numbers carry a graph", "        with torch.no_grad():                                                   # the instrument", "        if True:                                                                # the instrument"),
    ("Q", "the correction is not added to the radius", "z = (1.0 - r + SHIFT * shift) / width", "z = (1.0 - r + 0.0 * shift) / width"),
    ("Q", "the correction is subtracted from the radius", "z = (1.0 - r + SHIFT * shift)", "z = (1.0 - r - SHIFT * shift)"),
    ("Q", "the correction is not bounded by tanh", "shift = torch.tanh(self.f(phi)[..., 0])", "shift = self.f(phi)[..., 0].clamp(-9.0, 9.0)"),
    ("Q", "the correction is twice the shift", "SHIFT = 1.0 ", "SHIFT = 2.0 "),
    ("Q", "the last layer's weight does not start at zero", "        nn.init.zeros_(self.f[2].weight)\n", "        pass\n"),
    ("Q", "the last layer's bias does not start at zero", "        nn.init.zeros_(self.f[2].bias)\n", "        nn.init.constant_(self.f[2].bias, 0.1)\n"),
    ("Q", "the features carry the graph", "return idx, r, gate, phi.detach()", "return idx, r, gate, phi"),
    ("Q", "the features lack the sign of the offset along", "(a / along).clamp(-CLIP, CLIP)", "(a.abs() / along).clamp(-CLIP, CLIP)"),
    ("Q", "the features hold the offset across with its sign", "(s.abs() / side).clamp(max=CLIP)", "(s / side).clamp(max=CLIP)"),
    ("Q", "the features lack the clip", "r.clamp(max=CLIP)", "r"),
    ("Q", "the features hold the logits unscaled", "E_SCALE, CLIP = 4.0, 4.0", "E_SCALE, CLIP = 1.0, 4.0"),
    ("Q", "the features swap the two logits", "(e[:, :, None] / E_SCALE).expand_as(r)[..., None], (e[bi, idx] / E_SCALE)[..., None]", "(e[bi, idx] / E_SCALE)[..., None], (e[:, :, None] / E_SCALE).expand_as(r)[..., None]"),
    ("Q", "the features swap the two tokens' flags", "flags[:, :, None].expand(-1, -1, idx.shape[-1], -1), flags[bi, idx]]", "flags[bi, idx], flags[:, :, None].expand(-1, -1, idx.shape[-1], -1)]"),
    ("Q", "the features lack the cosine of the headings", "r.clamp(max=CLIP)[..., None], cos[..., None],", "r.clamp(max=CLIP)[..., None], torch.zeros_like(cos)[..., None],"),
    ("Q", "the learned step uses the across scale along the lane", "along, side = self.fixed[:2]", "side, along = self.fixed[:2]"),
    ("Q", "the learned step has its own width", "width = self.fixed[2]", "width = 0.1"),
    ("Q", "the positions of the learned step carry no graph", "tk[\"pos\"].float()", "tk[\"pos\"].detach().float()"),
    ("Q", "the width and the neighbours are swapped", "self.k, self.hidden = int(cfg[\"k\"]), int(cfg[\"hidden\"])", "self.k, self.hidden = int(cfg[\"hidden\"]), int(cfg[\"k\"])"),
    ("Q", "a layer without a correction is accepted", "assert self.k >= 1 and self.hidden >= 1, cfg", "assert True"),
    ("Q", "the learned step has its own gamma", "gamma, protect = self.fixed[3:]", "protect, gamma = self.fixed[3:]"),
    ("S", "the map snap takes lanes of both directions", ".sum(-1).clamp(0, 1)", ".sum(-1).abs().clamp(0, 1)"),
    ("S", "the map snap swaps the offsets", "t = centre + 0.5 * v[..., 3:5].tanh()", "t = centre + 0.5 * v[..., 3:5].flip(-1).tanh()"),
    ("S", "the map snap reads the window transposed", "flat = (ij[..., 0] * N + ij[..., 1])", "flat = (ij[..., 1] * N + ij[..., 0])"),
    ("S", "the map snap moves without its confidence", "p2 = pos + c * (target - pos)", "p2 = target"),
    ("S", "the map snap ignores the heading blend", "mix = heading * c * unit(", "mix = c * unit("),
    ("T", "compare_frame aligns by rank, not by cell", "    ja, jw = np.array([ia[c] for c in com], int), np.array([iw[c] for c in com], int)", "    ja = jw = np.arange(len(a[\"cell\"]))"),
    ("T", "compare_frame ignores the pairs y", "for k in (\"y\", \"ylong\")})", "for k in (\"ylong\",)})"),
    ("T", "compare_frame counts a one-sided NaN as equal", "np.where(np.isnan(x) | np.isnan(y), np.inf,", "np.where(np.isnan(x) | np.isnan(y), 0.0,"),
    ("T", "compare_frame ignores the label counts of gt_id", "for k in (\"gt_id\", \"gt_flags\", \"gt_aux\"))", "for k in (\"gt_flags\", \"gt_aux\"))"),
    ("T", "compare_frame ignores s_p of tokens_np", TNP, TNP.replace("for k in NP_KEYS})", "for k in NP_KEYS if k != \"s_p\"})")),
    ("T", "compare_frame ignores the valid of tokens_np", "np_valid=int((tok(a[\"tnp\"], \"valid\", ja) != tok(w[\"tnp\"], \"valid\", jw)).sum())", "np_valid=0"),
    ("T", "the fixture compares tokens_np with itself", "tnp=o[\"tokens_np\"]", "tnp=live[\"tnp\"]"),
    ("T", "the fixture ignores the label counts", "stats += int(out[-1][\"same_order\"] and any(", "stats += int(False and any("),
    ("T", "the fixture accepts nothing to compare", "assert n > 0 and len(seeds) > 0 and bs > 0, f\"nothing to compare", "assert True, f\"nothing to compare"),
    ("T", "the CPU fixture accepts a far position", "all(agg[\"floats\"][k] <= v for k, v in CPU_TOL.items())", "True"),
    ("T", "the CPU fixture accepts lost cells", "agg[\"common_min\"] >= CPU_COMMON and", ""),
    ("N", "graph() runs in train mode", "        assert not self.training,", "        assert True,"),
    ("T", "the GPU fixture accepts a short last batch", "assert n % bs == 0 or not gpu, f\"--gpu: n", "assert True, f\"--gpu: n"),
]


def run_selftest():
    r = subprocess.run([sys.executable, "-P", "-m", ME, "selftest"], capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, f"selftest failed:\n{r.stdout[-800:]}{r.stderr[-2500:]}"
    print(r.stdout.strip().splitlines()[-1], flush=True)


def run_real():
    """the real-data commands: the node targets against QData and the cache's checkpoint (VAL and TRAIN, 20 frames each), the fixture on 8 frames of both seeds at bs 4 and of one seed at bs 8 (exit code 0 = the label step on the cached tokens is exactly the cache at any
    batch size) and the gradient check on 2 real frames with the champion's stage-1 head e373_cb_s0 (the head's loss reaches every node-head parameter of the real B', none of the frozen stages, the pyramid is unchanged by a step)"""
    for args in (["check", "--split", "val", "--n", "20"], ["check", "--split", "train", "--n", "20"], ["fixture", "--n", "8", "--seeds", "0", "1"], ["fixture", "--n", "8", "--seeds", "1", "--bs", "8"], ["grad", "--n", "2", "--head", "e373_cb_s0"]):
        r = subprocess.run([sys.executable, "-P", "-m", ME] + args, capture_output=True, text=True, env=ENV)
        assert r.returncode == 0, f"{' '.join(args)} failed:\n{r.stdout[-1500:]}{r.stderr[-1500:]}"
        print(f"{' '.join(args)}: {r.stdout.strip().splitlines()[-1]}", flush=True)


def one(args):
    k, (where, name, a, b, *expect), tmp = args
    with open(SOURCES[where], encoding="utf-8") as fh:
        src = fh.read()
    body, rest = src.split(MARK) if where == "T" else (src, None)
    if body.count(a) != 1:
        return name, f"NOT APPLIED ({body.count(a)} matches)"
    d = os.path.join(tmp, str(k))
    os.makedirs(d)
    p = os.path.join(d, os.path.basename(SOURCES[where]))
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(body.replace(a, b) + (MARK + rest if where == "T" else ""))
    run = [] if where == "T" else ["--main", ME]                                                       # a T mutant is the program itself
    r = subprocess.run([sys.executable, "-P", "-m", "lane_center.net.tests.mutant", MODULES[where], p] + run + ["selftest"], capture_output=True, text=True, env=ENV)
    if r.returncode == 0:
        return name, "SURVIVED"
    if (re.compile(expect[0]) if expect else ASSERTED).search(r.stderr + r.stdout):
        return name, "killed"
    return name, "CRASHED: " + (r.stderr.strip().splitlines() or ["no output"])[-1][:140]


def run_mutants(workers=4):
    left = []
    with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(workers) as ex:
        first = {w: open(p, encoding="utf-8").readline() for w, p in SOURCES.items()}                    # an edit of nothing: the copy is the module itself
        for name, res in ex.map(one, [(f"same_{w}", (w, f"unmutated copy {w}", first[w], first[w]), tmp) for w in SOURCES]):
            assert res == "SURVIVED", f"{name}: {res}: the launcher, not a mutant, makes the child fail"
        for name, res in ex.map(one, [(k, m, tmp) for k, m in enumerate(MUTANTS)]):
            print(f"{res:<12} {name}", flush=True)
            if res != "killed":
                left.append(name)
    print(f"{len(MUTANTS) - len(left)} of {len(MUTANTS)} killed", flush=True)
    return left


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] != "selftests":
        commands(sys.argv[1:])
        sys.exit(0)
    run_selftest()
    run_real()
    if len(sys.argv) < 2:
        left = MU.unless_passed("test_lane_net", len(MUTANTS), run_mutants)
        assert not left, f"mutants survived or crashed: {left}"
    print("test_lane_net ok")
