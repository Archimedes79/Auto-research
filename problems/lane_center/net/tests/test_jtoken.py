"""Tests of the token head on predicted nodes (`jtoken.py`, `loss_jtoken.py`, `train/jtoken_train.py`); CPU only (the GPU is hidden), 2 threads, SYNTHETIC
batches that follow the batch dict of the card (2a): no cache needed.

    python -P -m lane_center.net.tests.test_jtoken [name ...]         # all tests, or the named ones (with or without the `test_` prefix)

likelihood (the loss by hand on two frames of 5 tokens, the second with 2 padded tokens, other source counts and no long source: a source with three GT
successors (one of them with `ylong` against the token chord), a source with none, a source whose GT link lies outside the gate, sources without a candidate
masked, the per-frame normalisation; mutants: no none slot, a swapped link direction, no gate, a global mean over the sources, no valid mask; the none slot
trains the empty sources), none_weight (W by hand, mutants), wiring_logp (a gate and padding mask, sums to 1), decode (the thresholds, the none rule, the kept
ends, a padded source and destination; mutants: other thresholds / ends / no valid mask), head (shapes, every parameter gets gradient, the gate and the chord
classes against an independent distance, order and padding invariance with a padding mutant), key_bias (the head's own p_none gets gradient from layer 2 on
after the switch and not before; the step mirror survives load_state_dict; no gradient reaches the cached inputs), writer_free (the forward reads no GT key),
overfit (8 fixed frames, <= 300 steps, loss below 0.5 x its start, the decode of record reproduces the GT links), trainer (the smoke run on synthetic batches,
kill, resume, another recipe refused, no loader import; a non-smoke run through a fake loader that returns (None, batches) with the ident argument),
arch_options (defaults bit for bit; a stored run's removed options (`jtoken_train.REMOVED`: D117 and the closed experiments of the tag v1) at their off value
resume and load, another value is refused with the option's name and its tag), live_inputs (S4: the default = the forward of before bit for bit, outputs and
parameter gradients, no input gradient; live: the same values, a gradient on every float input, the full gradient against float64 central differences; textual
mutants; build_head / load_model read it, absent = False). sigma_head (the sigma chain's scale head: no new key / output with sigma 0, the old state loads with exactly the three new tensors
missing and every old output stays bit for bit, 0.3 m at the start, the scale of a known weight, bounded, the zero weight leaks no gradient; textual mutants). head_seed (--seed 0 --head-seed 2 reads the seed-0 cache, initialises (the trainer's step-0 head =
build_head after seed_all(2)) and orders the data as --seed 2, also through a shuffling DataLoader as the loader; --head-seed = --seed is the default run).
champion (the default path against RECORDED numbers: the forward, the loss and the gradient sums of a seeded head at two head steps and of the stored E373 head;
the 20 smoke steps of the champion recipe; one step on the real TRAIN cache starts as E373 did); the soft output layers, each against a brute-force or hand case
(skip_suppress, close_gaps, fork_gate, refine_positions: off = the head bit for bit, build_head) and layers_train (the loss behind the wiring layers and every
gradient finite, the none slot never emptied); open_ends (E490: hand cases of both sides with textual mutants, a brute-force form, the read-out against the hard
rule it stands for, the flag columns, the head's order); fork_data (P2: the cached batches with the successor groups and stage 1's --fork-loss all). The tests of the
removed switches (E376 pos_loss max, E379 distillation, E381 noise, E392 rounds, E395 position head) are in the tag v1.
"""
import contextlib
import hashlib
import inspect
import json
import math
import os
import sys
import tempfile
import types

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                      # this test never touches the GPU
import torch  # noqa: E402

from lane_center.training import bflc_paths as BP  # noqa: E402
from lane_center.net.model import jtok as JT  # noqa: E402
from lane_center.net.model import jtoken as JK  # noqa: E402
from lane_center.net.model import qfuse as QF  # noqa: E402
from lane_center.net.loss import loss_jtoken as LJK  # noqa: E402
from lane_center.net.tests.merged_source import merged  # noqa: E402
# the checks below take "the model module" as a parameter (jtoken or a textual mutant of it) and call its losses on it: jtoken gets the names of its
# losses (D152 moved them to net/loss; the same objects). A patch of a loss goes to LJK, which the trainer reads.
for _n, _v in vars(LJK).items():
    if _n not in vars(JK):
        setattr(JK, _n, _v)
from lane_center.training.train import jtoken_train as JKT  # noqa: E402
from lane_center.net.model import lane_net as LN  # noqa: E402
from lane_center.net.model import lane_readout as RO  # noqa: E402
from lane_center.net.prep import lane_ptok_data  # noqa: E402  (lane_net reads it; a test that swaps the trainer's loader puts this module back)
from lane_center.net.tests.merged_source import must_fail  # noqa: E402

torch.set_num_threads(2)
SCRATCH = os.path.join(BP.SCRATCH, "e365")
os.makedirs(SCRATCH, exist_ok=True)
lse = lambda *v: math.log(sum(math.exp(x) for x in v))  # noqa: E731


def holds(cond):
    """`must_fail(holds, <mutant's check>)`: the check of a mutant must be False"""
    assert cond


def patched(module, name, repl, fn, *a, **k):
    """fn(*a, **k) with module.name replaced by repl (a mutant), restored afterwards"""
    old = getattr(module, name)
    setattr(module, name, repl)
    try:
        return fn(*a, **k)
    finally:
        setattr(module, name, old)


@contextlib.contextmanager
def loader_as(fake):
    """the cache loader that the trainer imports inside its loop (`from lane_center.net.prep import lane_ptok_data`) replaced by `fake` for the
    block: its entry of sys.modules and its package's attribute (an import reads the attribute first)"""
    prep = sys.modules["lane_center.net.prep"]
    sys.modules[lane_ptok_data.__name__] = prep.lane_ptok_data = fake
    try:
        yield
    finally:
        sys.modules[lane_ptok_data.__name__] = prep.lane_ptok_data = lane_ptok_data


# ------------------------------------------------------------------------------------------------------------------------------ hand frames
def _frame(K, short, long, gt, ylong, ytype, valid, scale=None):
    """one hand frame: the candidates {source: [destinations]} of the two classes (chord 3 m / 12 m), the GT links [(i, j)], the pairs flagged in `ylong`,
    `ytype`, `valid`, `scale` {(i, j): (a, b)} -> a spec dict"""
    return dict(K=K, short=short, long=long, gt=gt, ylong=ylong, ytype=ytype, valid=valid, scale=scale or {})


F1 = _frame(5, {0: [1, 2, 3], 1: [2], 3: [4]}, {0: [4], 1: [4]}, [(0, 1), (0, 2), (0, 3), (0, 4), (3, 0)], [(0, 3), (0, 4)], [1, 0, 1, 3, 0], [True] * 5,
            {(0, 4): (0.3, 0.5)})
F2 = _frame(5, {0: [1], 1: [2]}, {}, [(0, 1)], [], [1, 1, 0, 0, 0], [True] * 3 + [False] * 2)       # other source counts, two padded tokens, no long source


def _tensors(f):
    K = f["K"]
    cand, chord, y, yl = torch.zeros(2, K, K, dtype=torch.bool), torch.full((K, K), 3.0), torch.zeros(K, K), torch.zeros(K, K, dtype=torch.bool)
    ys = torch.full((K, K, 2), float("nan"))
    for c, cs in enumerate((f["short"], f["long"])):
        for i, js in cs.items():
            for j in js:
                cand[c, i, j] = True
                chord[i, j] = 12.0 if c else 3.0
    for i, j in f["gt"]:
        y[i, j] = 1
    for i, j in f["ylong"]:
        yl[i, j] = True
    for (i, j), v in f["scale"].items():
        ys[i, j] = torch.tensor(v)
    return dict(cand=cand, chord=chord, y=y, ylong=yl, yscale=ys, ytype=torch.tensor(f["ytype"]), valid=torch.tensor(f["valid"]))


def _hand(frames=(F1, F2)):
    """-> (out with leaf logits z / zn, batch, frames)"""
    K = frames[0]["K"]
    ts = [_tensors(f) for f in frames]
    st = lambda k: torch.stack([t[k] for t in ts])  # noqa: E731
    g = torch.Generator().manual_seed(1)
    B = len(frames)
    z, zn, ty = torch.randn(B, 2, K, K, generator=g), torch.randn(B, 2, K, generator=g), torch.randn(B, K, 7, generator=g)
    out = dict(z=z.requires_grad_(), zn=zn.requires_grad_(), cand=st("cand"), chord=st("chord"), valid=st("valid"), scale=torch.full((B, K, K, 2), 0.4),
               types=ty, types1=ty.flip(-1))
    return out, dict(y=st("y"), ylong=st("ylong"), yscale=st("yscale"), ytype=st("ytype")), frames


def _with_logp(out, cand=None):
    c = out["cand"] if cand is None else cand
    return dict(out, cand=c, logp=JK.wiring_logp(out["z"], out["zn"], c))


def _hand_loss(f, z, zn, t1, t3, w=1.0):
    """the per-frame numbers by hand: (nll_s, nll_l or None, ce1, ce3); w = the none weight (empty-G sources x w, the none class of the CE x w, normalised by
    the sum of the weights); the likelihood of a source with GT successors is -log sum of p over G(i). G(i) = the GT successors of i among its candidates of the
    class (the class of a pair = its candidate list, i.e. the token chord)"""
    res = []
    for c, cs in enumerate((f["short"], f["long"])):
        rows = []
        for i, js in cs.items():
            G = [j for a, j in f["gt"] if a == i and j in js]
            den = lse(*[z[c][i][j] for j in js], zn[c][i])
            zg = [z[c][i][j] for j in G]
            rows.append(-(lse(*zg) - den) if G else -w * (zn[c][i] - den))
        res.append(sum(rows) / len(rows) if rows else None)
    wt = lambda n: w if f["ytype"][n] == 0 else 1.0  # noqa: E731
    ce = lambda t: sum(wt(n) * -(t[n][f["ytype"][n]] - lse(*t[n])) for n in range(f["K"]) if f["valid"][n]) / sum(wt(n) for n in range(f["K"]) if f["valid"][n])  # noqa: E731
    return res[0], res[1], ce(t1), ce(t3)


def _check_hand(out, batch, frames, w=1.0):
    """asserts the numbers of `jtoken_loss` against the hand values of every frame, averaged per frame (a class that a frame lacks adds nothing)"""
    z, zn, t1, t3 = (x.detach().tolist() for x in (out["z"], out["zn"], out["types1"], out["types"]))
    per = [_hand_loss(f, z[b], zn[b], t1[b], t3[b], w) for b, f in enumerate(frames)]
    mean = lambda k: (lambda v: sum(v) / len(v))([p[k] for p in per if p[k] is not None])  # noqa: E731
    nll_s, nll_l, ce1, ce3 = (mean(k) for k in range(4))
    loss, info = LJK.jtoken_loss(out, batch, none_weight=w)
    assert abs(info["nll_s"] - nll_s) < 1e-5 and abs(info["nll_l"] - nll_l) < 1e-5 and abs(info["ce1"] - ce1) < 1e-5 and abs(info["ce3"] - ce3) < 1e-5 and abs(info["scale_l1"] - 0.1) < 1e-6, (info, nll_s, nll_l, ce1, ce3)
    assert abs(float(loss) - (nll_s + nll_l + 0.5 * (ce1 + ce3) + 0.5 * 0.1)) < 1e-5
    assert (info["gt_links"], info["pos_pairs"], info["gt_outside"], info["gt_class"]) == (6.0, 5.0, 1.0, 1.0), info
    return loss


def test_likelihood():
    out, b, frames = _hand()
    out = _with_logp(out)
    loss = _check_hand(out, b, frames)
    # the second frame has another source count, padding and no long source: nll_l is the value of frame 1 alone (not halved), the CE averages 5 and 3 valid
    # tokens per frame; the GT link 0 -> 3 has `ylong` = True against its token chord (3 m): it stays a positive of the short class (G(0) = {1, 2, 3}, checked
    # by the hand value)
    must_fail(_check_hand, _with_logp(dict(out, zn=torch.full_like(out["zn"], -1e4))), b, frames)                       # no none slot
    must_fail(_check_hand, out, dict(b, y=b["y"].transpose(1, 2), ylong=b["ylong"].transpose(1, 2)), frames)            # a swapped link direction
    must_fail(_check_hand, _with_logp(out, torch.ones_like(out["cand"])), b, frames)                                    # no gate
    # a global mean over the sources / tokens instead of per frame
    must_fail(patched, LJK, "_frame_mean", lambda x, m, w=None: (x * m).sum() / m.sum().clamp_min(1), _check_hand, out, b, frames)
    # no valid mask (the padded tokens of frame 2 in the type CE)
    must_fail(_check_hand, dict(out, valid=torch.ones_like(out["valid"])), b, frames)
    # sources without a candidate are masked: their none logit changes nothing; the empty sources are trained by the none slot (and push their candidates down)
    out2 = dict(out, zn=out["zn"].detach().clone())
    out2["zn"][0, 0, (2, 4)] = out2["zn"][0, 1, (2, 3, 4)] = out2["zn"][1, 0, (2, 3, 4)] = out2["zn"][1, 1] = 9.0
    assert abs(float(LJK.jtoken_loss(_with_logp(out2), b)[0]) - float(loss)) < 1e-6, "a source without a candidate reaches the loss"
    loss.backward()
    zn_g, z_g = out["zn"].grad[0], out["z"].grad[0]
    assert float(zn_g[0, 1].abs()) > 0 and float(zn_g[0, 3].abs()) > 0 and float(zn_g[1, 1].abs()) > 0 and float(zn_g[0, 0]) > 0, "the none slot gets no gradient (source 1, 3 empty G; source 0 has G: the none mass is pushed down)"
    assert float(z_g[0, 1, 2]) > 0 and float(z_g[0, 3, 4]) > 0, "the candidate of an empty source must be pushed down (positive gradient on its logit)"
    assert float(zn_g[0, 2].abs()) == 0.0 and float(z_g[0, 0, 1]) < 0 and float(z_g[0, 0, 3]) < 0, "masked source / the GT candidates of a source with G(i) go up (negative gradient), also 0 -> 3 with ylong against its chord"
    assert float(z_g[~out["cand"][0]].abs().max()) == 0.0, "a logit outside the gate gets gradient"
    print("likelihood: the loss by hand on two frames (three GT successors incl. one with ylong against the token chord, empty G -> none, GT link outside the "
          "gate -> none, masked sources, padding, a frame without a long "
          "source, the per-frame normalisation), mutants (no none slot, swapped direction, no gate, global mean, no valid mask) fail, the none slot trains the "
          "empty sources and pushes their candidates down: ok")


def test_none_weight():
    out, b, frames = _hand()
    out = _with_logp(out)
    l1 = _check_hand(out, b, frames, 1.0)
    # W = 0.5 by hand: the empty-G sources x 0.5 in both classes, the none class of the CE x 0.5, normalised by the weights
    l5 = _check_hand(out, b, frames, 0.5)
    assert abs(float(l1) - float(l5)) > 1e-3 and float(LJK.jtoken_loss(out, b)[0]) == float(LJK.jtoken_loss(out, b, none_weight=1.0)[0]), "W changes the loss, W = 1 is the loss of before"
    assert any(not [j for a, j in f["gt"] if a == i and j in js] for f in frames for i, js in f["short"].items()) and any(f["ytype"][n] == 0 and f["valid"][n] for f in frames for n in range(f["K"])), "the frames have empty-G sources and none tokens"
    orig = LJK._source_nll
    # the weight on the sources WITH a GT successor too
    must_fail(patched, LJK, "_source_nll", lambda lp, G, w: w * orig(lp, G, 1.0), _check_hand, out, b, frames, 0.5)
    # no weight on the none sources
    must_fail(patched, LJK, "_source_nll", lambda lp, G, w: orig(lp, G, 1.0), _check_hand, out, b, frames, 0.5)
    # weights summing below 1: sum(w x) / sum(w) = 0.2 / 0.2 = 1, not 0.2 / 1
    x, mk, wk = torch.full((1, 2), 0.1), torch.ones(1, 2, dtype=torch.bool), torch.full((1, 2), 0.1)
    assert abs(float(LJK._frame_mean(x, mk, wk)) - 1.0) < 1e-6 and abs(float(LJK._frame_mean(x, mk)) - 0.1) < 1e-6 and float(LJK._frame_mean(x, torch.zeros_like(mk), wk)) == 0.0
    orig_fm = LJK._frame_mean
    # weighted terms divided by the token count instead of the sum of the weights
    must_fail(patched, LJK, "_frame_mean", lambda x, m, w=None: orig_fm(x, m), _check_hand, out, b, frames, 0.5)
    # the sources with a GT successor are not touched by W: the gradient of the row of frame 0, source 0 (G non-empty) is identical, the none logit of source 1
    # (G empty) moves
    for w_ in (0.5, 2.0):
        o2 = _with_logp(dict(out, z=out["z"].detach().clone().requires_grad_(), zn=out["zn"].detach().clone().requires_grad_()))
        LJK.jtoken_loss(o2, b, none_weight=w_)[0].backward()
        o1 = _with_logp(dict(out, z=out["z"].detach().clone().requires_grad_(), zn=out["zn"].detach().clone().requires_grad_()))
        LJK.jtoken_loss(o1, b)[0].backward()
        assert torch.equal(o2["z"].grad[0, 0, 0], o1["z"].grad[0, 0, 0]) and not torch.equal(o2["zn"].grad[0, 0, 1], o1["zn"].grad[0, 0, 1]), "frame 1 source 0 has a GT successor (short): untouched; source 1 (long class: empty) moves"
    print("none_weight: the loss by hand with W = 0.5 on the two hand frames (empty-G sources x W in both classes, the none class of the CE x W, normalised by "
          "the sum of the weights), W = 1 = the loss of before, "
          "mutants (the weight on the non-empty sources too, no weight on the none sources, the CE divided by the token count) fail, a source with a GT "
          "successor is untouched: ok")


def _fork_hand(f, groups, z, zn, w):
    """per class the frame mean of the 'all' likelihood by hand: a source with targets of GT successors in the class: the mean over those successors of
    -log of the sum of p over the successor's targets in the class; a source without: the none term x w; None when the class has no source"""
    res = []
    for c, cs in enumerate((f["short"], f["long"])):
        rows = []
        for i, js in cs.items():
            den = lse(*[z[c][i][j] for j in js], zn[c][i])
            sets = [[j for j in g if j in js] for g in groups.get(i, [])]
            terms = [-(lse(*[z[c][i][j] for j in s]) - den) for s in sets if s]
            rows.append(sum(terms) / len(terms) if terms else -w * (zn[c][i] - den))
        res.append(sum(rows) / len(rows) if rows else None)
    return res


# the GT successors of the hand frames as groups of target tokens: frame 1 source 0 has three successors (one stood for by the tokens 1 and 2, one by 3, one
# by 4: a long candidate), source 3 one whose token is no candidate; frame 2 source 0 has one
FORK_GROUPS = ({0: [[1, 2], [3], [4]], 3: [[0]]}, {0: [[1]]})


def _fork_bits(frames, groups):
    bits = torch.zeros(len(frames), frames[0]["K"], frames[0]["K"], dtype=torch.uint8)
    for b, gs in enumerate(groups):
        for i, lst in gs.items():
            for g, js in enumerate(lst):
                for j in js:
                    bits[b, i, j] |= 1 << g
    return bits


def _check_fork_hand(out, batch, frames, groups, w=1.0):
    z, zn = (x.detach().tolist() for x in (out["z"], out["zn"]))
    per = [_fork_hand(f, g, z[b], zn[b], w) for b, (f, g) in enumerate(zip(frames, groups))]
    want = [(lambda v: sum(v) / len(v))([p[k] for p in per if p[k] is not None]) for k in range(2)]
    info = LJK.jtoken_loss(out, batch, none_weight=w, fork="all")[1]
    assert abs(info["nll_s"] - want[0]) < 1e-5 and abs(info["nll_l"] - want[1]) < 1e-5, (info["nll_s"], info["nll_l"], want)


def test_fork_all():
    """fork='all' (E437): a source with several GT successors learns each of them. By hand on the two hand frames; one successor per source = the default loss;
    at a fork whose mass sits on one branch the default gives the other branch next to no pull, 'all' a strong one; the labels' groups
    (`lane_live_data.successor_groups`, through the live label step)"""
    out, b, frames = _hand()
    out = _with_logp(out)
    bg = dict(b, ygroup=_fork_bits(frames, FORK_GROUPS))
    assert torch.equal((bg["ygroup"] > 0), b["y"] > 0), "the hand groups hold exactly the hand targets"
    _check_fork_hand(out, bg, frames, FORK_GROUPS)
    _check_fork_hand(out, bg, frames, FORK_GROUPS, 0.5)
    # the default does not read the groups: the loss of before, bit for bit
    assert float(LJK.jtoken_loss(out, bg)[0]) == float(LJK.jtoken_loss(out, b)[0]) == float(LJK.jtoken_loss(out, bg, fork="any")[0])
    assert float(LJK.jtoken_loss(out, bg, fork="all")[0]) > float(LJK.jtoken_loss(out, bg)[0]) + 1e-3, "three successors: 'all' asks for more than any one"
    # one successor per source (every target in bit 0): the same likelihood as the default
    one = dict(b, ygroup=(b["y"] > 0).to(torch.uint8))
    assert abs(float(LJK.jtoken_loss(out, one, fork="all")[0]) - float(LJK.jtoken_loss(out, b)[0])) < 1e-6
    # mutants: the groups merged (any one again), the sum over the successors instead of their mean
    must_fail(_check_fork_hand, out, one, frames, FORK_GROUPS)

    def summed(lp, G, bits, nll):
        total = torch.zeros_like(nll)
        for g in range(8):
            H = G & ((bits & (1 << g)) > 0)[:, None]
            term = -torch.logsumexp(lp[..., :G.shape[-1]].masked_fill(~H, JK.NEG), -1)
            total = total + torch.where(H.any(-1), term, torch.zeros_like(term))
        return torch.where(G.any(-1), total, nll)

    must_fail(patched, LJK, "_fork_nll", summed, _check_fork_hand, out, bg, frames, FORK_GROUPS)
    # the gradient at a fork whose mass sits on one branch: source 0, short class, successors {1} and {3}
    z = torch.zeros(1, 2, 5, 5)
    z[0, 0, 0, 1] = 8.0
    cand = torch.zeros(1, 2, 5, 5, dtype=torch.bool)
    cand[0, 0, 0, [1, 2, 3]] = True
    y = torch.zeros(1, 5, 5)
    y[0, 0, [1, 3]] = 1
    base = dict(cand=cand, chord=torch.full((1, 5, 5), 3.0), valid=torch.ones(1, 5, dtype=torch.bool), scale=torch.full((1, 5, 5, 2), 0.4),
                types=torch.zeros(1, 5, 7), types1=torch.zeros(1, 5, 7))
    batch = dict(y=y, ylong=torch.zeros(1, 5, 5), ytype=torch.zeros(1, 5, dtype=torch.long),
                 ygroup=_fork_bits([dict(K=5)], ({0: [[1], [3]]},)))
    grads = {}
    for mode in ("any", "all"):
        zz = z.clone().requires_grad_()
        zn = torch.zeros(1, 2, 5)
        LJK.jtoken_loss(dict(base, logp=JK.wiring_logp(zz, zn, cand)), batch, type_w=0.0, scale_w=0.0, fork=mode)[0].backward()
        grads[mode] = zz.grad[0, 0, 0]
    assert abs(float(grads["any"][3])) < 1e-3 and float(grads["all"][3]) < -0.05 and float(grads["all"][1]) > 0, grads
    _check_fork_labels()
    # mutants of the grouping: no contraction over uncovered nodes, a shared token keeps its last successor only, the third successor joins the second
    from lane_center.net.prep import lane_live_data as LLD
    for old, new in (("m[\"sub\"], m[\"kept\"]", "table, np.arange(len(table[\"pos\"]))"), ("bits[i, js] |= ", "bits[i, js] = "),
                     ("min(int(n_succ[i]), 7)", "min(int(n_succ[i]), 1)")):
        src = inspect.getsource(LLD.successor_groups)
        assert src.count(old) == 1, old
        space = dict(vars(LLD))
        exec(src.replace(old, new), space)
        must_fail(patched, LLD, "successor_groups", space["successor_groups"], _check_fork_labels)
    print("fork_all: by hand on two frames (three successors, one held by two tokens, one in the long class; none weight 0.5 too), one successor per source = "
          "the default loss, the default ignores the groups, mutants (groups merged, the sum instead of the mean) fail, the weak branch of a fork gets a pull "
          "only with 'all'; the labels' groups of a live batch of two frames split exactly the target pairs, one bit per GT successor (four successors, one "
          "reached over an uncovered node, a token that serves two), mutants (no contraction, the last successor only, the third merged) fail: ok")


def _fork_table(pos, links):
    n, m = len(pos), len(links)
    return dict(pos=np.array(pos, float), dirv=np.tile([1.0, 0.0], (n, 1)), flags=np.zeros((n, 8), bool), sstart=np.zeros(n, bool), src=np.array([a for a, _ in links]),
                dst=np.array([b for _, b in links]), long=np.zeros(m, bool), conn=np.zeros(m, bool), scale=np.full((m, 2), np.nan), cell=np.zeros(n, np.int16),
                piece=np.zeros(n, np.int32))


def _check_fork_labels():
    """the groups through the live label step (`label_batch(groups=True)`) on two frames: frame A a source with four GT successors (1, 2, 4 direct, 6 over the
    node 5 that no token covers), a token (6) near two of them; frame B a source with two successors"""
    from lane_center.net.prep import lane_live_data as LLD
    a = _fork_table([[0, 0], [4, 2.5], [4, -2.5], [8, 3], [4, 0], [4, 6], [8, 6]], [(0, 1), (0, 2), (0, 4), (0, 5), (5, 6), (1, 3)])
    b = _fork_table([[0, 0], [4, 2.5], [4, -2.5]], [(0, 1), (0, 2)])
    pa = [[0, 0.1], [4, 2.5], [4, -2.4], [4, 0], [8, 6], [8, 3], [4, 1.25], [30, 30]]
    pb = [[0, 0], [30, 30], [4, -2.5], [30, 30], [4, 2.5], [30, 30], [30, 30], [30, 30]]
    pos = torch.tensor([pa, pb], dtype=torch.float32)
    tk = dict(pos=pos, dirv=torch.tensor([1.0, 0.0]).expand(2, 8, 2).clone(), valid=torch.ones(2, 8, dtype=torch.bool), e_p=torch.full((2, 8), 0.9),
              cell=torch.zeros(2, 8, dtype=torch.int16), flags_p=torch.zeros(2, 8, 8), s_p=torch.zeros(2, 8))
    batch = LLD.label_batch(tk, [a, b], ["a", "b"], [0, 1], 8, groups=True)[0]
    assert "ygroup" not in LLD.label_batch(tk, [a, b], ["a", "b"], [0, 1], 8)[0], "groups only when asked for"
    bits, y = batch["ygroup"].numpy(), batch["y"].numpy()
    assert np.array_equal(bits > 0, y > 0), "the groups' union is the target pairs"
    one = [int(bits[0, 0, j]) for j in (1, 2, 3, 4)]
    assert sorted(one) == [1, 2, 4, 8], ("four successors, four bits", one)
    assert int(bits[0, 0, 6]) == one[0] | one[2], ("the shared token serves both successors", int(bits[0, 0, 6]), one)
    assert set(bits[0, 1][bits[0, 1] > 0].tolist()) == {1} and bits[0, 5].max() == 0 == bits[0, 7].max(), "one successor: bit 0; no successor: nothing"
    assert sorted((int(bits[1, 0, 4]), int(bits[1, 0, 2]))) == [1, 2] and int((bits[1] > 0).sum()) == 2, "frame B: its own two groups"


# E493: `lane_tokcache.label_frame` (the stored caches' labels, unchanged) and `lane_live_data.successor_groups` on the frames of `_label_fixture`, as the code of
# 7fc7004c (before E493) gave them: the sha256 (16 hex) of the label dict's cache fields and of the groups (`_label_digest`)
LABEL_DIGEST = dict(frame="6a41a8ca8be6e2ba", groups="c1cfe3370f3c9b9c")


def _label_fixture(n=6, T=64, seed=493):
    """random frames of the label step -> [(tk numpy (T tokens in rank order), table, K, allowed (K, K))]: a GT table of four lanes of 4 - 9 nodes (0.8 - 2.5 m
    apart: a token is often near two of them) and four random links between them (forks, merges, long links with fitted scales), tokens near its nodes (none,
    one or two a node, 5 % with the opposite heading), stray tokens, 10 % invalid, K = T - 4 (tokens beyond K), a random pair gate"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pos, dirv, links = [], [], []
        for _ in range(4):
            a = rng.uniform(0, 2 * np.pi)
            d, start, step = np.array([np.cos(a), np.sin(a)]), rng.uniform(-15, 15, 2), rng.uniform(0.8, 2.5)
            for k in range(int(rng.integers(4, 10))):
                if k:
                    links.append((len(pos) - 1, len(pos)))
                pos.append(start + k * step * d + rng.normal(0, 0.1, 2))
                dirv.append(d)
        M = len(pos)
        links += [(int(a), int(b)) for a, b in rng.integers(0, M, (4, 2)) if a != b]
        pos, dirv, src, dst = np.array(pos), np.array(dirv), np.array([a for a, _ in links]), np.array([b for _, b in links])
        long_ = np.linalg.norm(pos[src] - pos[dst], axis=1) > 8.0
        table = dict(pos=pos, dirv=dirv, cell=np.zeros((M, 2), np.int16), flags=rng.random((M, 8)) < 0.1, piece=np.zeros(M, np.int32), sstart=rng.random(M) < 0.2,
                     src=src.astype(np.int32), dst=dst.astype(np.int32), long=long_, scale=np.where(long_[:, None], rng.uniform(0.2, 0.5, (len(links), 2)), np.nan),
                     conn=rng.random(len(links)) < 0.3)
        tok = [(pos[g] + rng.normal(0, 0.6, 2), dirv[g] * (-1.0 if rng.random() < 0.05 else 1.0)) for g in range(M) for _ in range(int(rng.choice([0, 1, 1, 1, 2])))]
        while len(tok) < T:
            a = rng.uniform(0, 2 * np.pi)
            tok.append((rng.uniform(-20, 20, 2), np.array([np.cos(a), np.sin(a)])))
        tok = [tok[i] for i in rng.permutation(len(tok))[:T]]
        tk = dict(pos=np.array([p for p, _ in tok]), dirv=np.array([d for _, d in tok]), valid=rng.random(T) < 0.9, e_p=np.sort(rng.random(T))[::-1])
        out.append((tk, table, T - 4, rng.random((T - 4, T - 4)) < 0.5))
    return out


def _label_digest(frames):
    """the sha256 (16 hex) of `label_frame`'s cache fields (`lane_tokcache.FIELDS`) and of `successor_groups` on every frame (each called alone) -> dict(frame, groups)"""
    from lane_center.net.prep import lane_live_data as LLD
    from lane_center.net.prep import lane_tokcache as LC
    hf, hg = hashlib.sha256(), hashlib.sha256()
    for tk, table, K, allowed in frames:
        lab = LC.label_frame(tk, table, K=K, allowed=allowed)
        for k in sorted(k for k in lab if k in LC.FIELDS):
            v = np.ascontiguousarray(lab[k])
            hf.update(f"{k} {v.dtype} {v.shape}".encode() + v.tobytes())
        hg.update(np.ascontiguousarray(LLD.successor_groups({k: tk[k] for k in ("pos", "dirv", "valid")}, table, lab["gt_id"], K)).tobytes())
    return dict(frame=hf.hexdigest()[:16], groups=hg.hexdigest()[:16])


def _refused(fn, *a, **k):
    """fn(*a, **k) fails an assertion or refuses its input (`LaneError`): a refusal as a named assert of a check that a mutant must fail (`must_fail` itself
    raises past the mutant loop when the refusal is gone)"""
    from lane_center.net.prep.errors import LaneError
    try:
        fn(*a, **k)
    except (AssertionError, LaneError):
        return True
    return False


def _same(a, b, keys=None):
    """two label dicts equal bit for bit in `keys` (default: every key of a)"""
    return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k]), equal_nan=np.asarray(a[k]).dtype.kind == "f") for k in (sorted(a) if keys is None else keys))


def _pin_live(frames):
    """the live copy (`lane_live_data.label_frame_live`, cover 'near') against the stored caches' `lane_tokcache.label_frame` on frames [(tk, table, K, allowed)]:
    every field of label_frame bit for bit; its one more field n_noown by hand (GT nodes near a valid token among the first K, assigned to none)"""
    from lane_center.net.prep import lane_live_data as LLD
    from lane_center.net.prep import lane_tokcache as LC
    for b, (tk, table, K, allowed) in enumerate(frames):
        want, got = LC.label_frame(tk, table, K=K, allowed=allowed), LLD.label_frame_live(tk, table, K=K, allowed=allowed)
        assert set(got) == set(want) | {"n_noown"} and _same(want, got), f"frame {b}: the live labels under near are not label_frame's"
        near = LC.near_matrix(tk["pos"], tk["dirv"], tk["valid"], table["pos"], table["dirv"])[0][:K].any(0)
        own = np.zeros(len(near), bool)
        own[want["gt_id"][want["gt_id"] >= 0]] = True
        assert int(got["n_noown"]) == int((near & ~own).sum()), (b, int(got["n_noown"]), int((near & ~own).sum()))


_PIN = {}                                                                   # the loaded frames of `_pin_real` (the mutants read them again)
PIN_FRAMES, PIN_BUDGET = 12, 384


def _pin_real():
    """the decisive pin of the live copy (E493, the card's task 1): PIN_FRAMES stored VAL frames of B' seed 0 (the E365 cache, K 512, evenly spaced) on both table
    forms ("map": the stored tables; "nodes": `lane_tok_data.crossing_nodes`, made here, not stored), the tokens before and after the close-token step (`qthin.soft_nms`
    dir14 on the cached tokens, as the network runs it), labelled with K 512 and with the budget PIN_BUDGET (the GT nodes only a token beyond it is near drop out).
    Per variant, through `label_batch(groups=True)` under 'near' (the matching made once and handed on): every field of `lane_tokcache.label_frame` bit for bit,
    n_noown by hand, the groups = `successor_groups` without the handed-on matching -> the counts of the cases per table form (removed: tokens the step made
    invalid that are near a GT node; noown: GT nodes near a valid token without one of their own; budget: GT nodes near a valid token beyond the budget only;
    shared: a source's target that stands for two GT successors; more: frames whose 'nodes' table has more nodes; own_links: the contracted links checked
    under 'own'), or None without the stored cache. Under 'own', on the tokens after the step: no link without a source token, every contracted link (a, b)
    gives the pair (the token of a, the token of b), n_noown as under 'near'"""
    from lane_center.net.model import qthin as QTH
    from lane_center.net.prep import lane_live_data as LLD
    from lane_center.net.prep import lane_tok_data as TD
    from lane_center.net.prep import lane_tokcache as LC
    if "frames" not in _PIN:
        try:
            lane_ptok_data.cache_dir("val", 0, "e292_a")
        except AssertionError:
            return None
        pt = lane_ptok_data.PTokData("val", 0, "e292_a")
        tm, tn = TD.TokData("val", res=2.0, feats=False), TD.TokData("val", res=2.0, cache=None, feats=False, intersections="nodes")
        at = {t: i for i, t in enumerate(tm.tokens)}
        idx = list(range(0, len(pt), len(pt) // PIN_FRAMES))[:PIN_FRAMES]
        tk = {k: torch.from_numpy(np.stack([np.asarray(pt.c[i][k]) for i in idx])) for k in LLD.HOST_KEYS + ("e",)}
        _PIN["frames"] = dict(K=pt.K, names=[pt.tokens[i] for i in idx], before=tk, after=QTH.soft_nms(tk, QTH.PRESETS["dir14"]),
                              tables=dict(map=[tm.table(at[pt.tokens[i]]) for i in idx], nodes=[tn.table(at[pt.tokens[i]]) for i in idx]))
    f = _PIN["frames"]
    n = len(f["names"])
    cases = {form: dict(removed=0, noown=0, budget=0, shared=0, more=0, own_links=0) for form in f["tables"]}
    for form, tables in f["tables"].items():
        cases[form]["more"] = sum(len(t["pos"]) > len(m["pos"]) for t, m in zip(tables, f["tables"]["map"]))
        for step in ("before", "after"):
            tk = f[step]
            for K in (f["K"], PIN_BUDGET):
                batch, labs, _ = LLD.label_batch(tk, tables, f["names"], list(range(n)), K, None, True)
                for b in range(n):
                    tkb = {k: tk[k][b].numpy() for k in ("pos", "dirv", "valid", "e_p")}
                    want = LC.label_frame(tkb, tables[b], K=K)
                    assert set(labs[b]) == set(want) | {"n_noown"} and _same(want, labs[b]), f"{form} {step} K {K} frame {b}: the live labels are not label_frame's"
                    grp = LLD.successor_groups({k: tkb[k] for k in ("pos", "dirv", "valid")}, tables[b], want["gt_id"], K)
                    assert np.array_equal(batch["ygroup"][b].numpy(), grp), f"{form} {step} K {K} frame {b}: the groups with the handed-on matching differ"
                    near = LC.near_matrix(tkb["pos"], tkb["dirv"], tkb["valid"], tables[b]["pos"], tables[b]["dirv"])[0]
                    own = np.zeros(near.shape[1], bool)
                    own[want["gt_id"][want["gt_id"] >= 0]] = True
                    assert int(labs[b]["n_noown"]) == int((near[:K].any(0) & ~own).sum()), (form, step, K, b)
                    c = cases[form]
                    c["noown"] += int(labs[b]["n_noown"])
                    c["budget"] += int((near.any(0) & ~near[:K].any(0)).sum())
                    c["shared"] += int(((grp & (grp - 1)) > 0).sum())
                    if step == "after":
                        gone = f["before"]["valid"][b].numpy() & ~tkb["valid"]
                        before = LC.near_matrix(tkb["pos"], tkb["dirv"], f["before"]["valid"][b].numpy(), tables[b]["pos"], tables[b]["dirv"])[0]
                        c["removed"] += int(before[gone].any(1).sum())
                if step == "after":                                         # 'own' on the real tokens and forks (label_batch: the groups split exactly its pairs)
                    _, labs_o, _ = LLD.label_batch(tk, tables, f["names"], list(range(n)), K, None, True, "own")
                    for b in range(n):
                        m = LLD.contracted({k: tk[k][b].numpy() for k in ("pos", "dirv", "valid")}, tables[b], K, "own")
                        got = {tuple(p) for p in labs_o[b]["ypair"][:int(labs_o[b]["n_pairs"])].tolist()}
                        links = {(int(m["tok_of"][m["kept"][s]]), int(m["tok_of"][m["kept"][d]])) for s, d in zip(m["sub"]["src"], m["sub"]["dst"])}
                        assert labs_o[b]["n_nosrc"] == 0 and links <= got and labs_o[b]["n_noown"] == labs[b]["n_noown"], \
                            f"{form} K {K} frame {b}: 'own' leaves a link without its pair of tokens, or counts other nodes than 'near'"
                        cases[form]["own_links"] += len(links)
    return cases


def _conflict_frame():
    """a target pair of two classes (no stored or random frame has one): token 1 is near both successors of node 0, one by a short link (7 m), one by a long
    link (9 m, beyond `qtargets.SHORT`) -> [(tk, table, K, allowed)]; label_frame keeps the long class and counts one conflict"""
    t = _fork_table([[0, 0], [7, 0], [9, 0]], [(0, 1), (0, 2)])
    t["scale"][1] = (0.3, 0.4)
    tk = dict(pos=np.array([[0, 0], [7.9, 0]], float), dirv=np.tile([1.0, 0.0], (2, 1)), valid=np.ones(2, bool), e_p=np.array([0.9, 0.8]))
    return [(tk, t, 2, None)]


def _pin_check():
    """the pin of the live copy as a mutant's check: the pair of two classes (`_conflict_frame`) and the stored frames (`_pin_real`), else the random frames"""
    _pin_live(_conflict_frame())
    if _pin_real() is None:
        _pin_live(_label_fixture())


def _check_label_live():
    """the live labels: the copy of label_frame under 'near' on the random frames (`_pin_live`), and the rule 'own' (a GT node is covered only by a token of its
    own) on hand toys"""
    from lane_center.net.prep import lane_live_data as LLD
    _pin_live(_label_fixture())
    lf = LLD.label_frame_live
    up = lambda pts: dict(pos=np.array(pts, float), dirv=np.tile([1.0, 0.0], (len(pts), 1)), valid=np.ones(len(pts), bool), e_p=np.linspace(0.9, 0.6, len(pts)))  # noqa: E731
    pairs = lambda lab: lab["ypair"][:int(lab["n_pairs"])].tolist()  # noqa: E731
    # a lane W - X - Y whose X token the close-token step removed, W's token near X: 'near' keeps X (covered by W's token), so W -> X has no target but W's own
    # token and X -> Y no source; 'own' contracts over X: the pair W -> Y
    wxy, tk = _fork_table([[0, 0], [1.2, 0], [3.6, 0]], [(0, 1), (1, 2)]), up([[0.3, 0], [3.6, 0]])
    near, own = lf(tk, wxy, K=2), lf(tk, wxy, K=2, cover="own")
    assert near["gt_id"].tolist() == own["gt_id"].tolist() == [0, 2] and pairs(near) == [] and near["n_nosrc"] == 1 and near["n_noown"] == 1, "near: no pair W -> Y, none from X"
    assert pairs(own) == [[0, 1]] and own["n_links_c"] == 1 and own["n_nosrc"] == 0 and own["n_noown"] == 1, "own: the pair W -> Y over X"
    assert all(int(near[k]) == int(own[k]) for k in ("gt_out", "n_gt_assigned", "n_valid")) and np.array_equal(near["cov_nodes_at"], own["cov_nodes_at"]), "own changes the contraction only"
    # a split S whose arm heads A and B lie 0.9 m apart, B's token removed (A's token is near B): 'near' sends both successors of S to A's token and leaves
    # B -> B2 without a source; 'own' gives S the pair to B's next node B2
    fork, tk = _fork_table([[0, 0], [2, -0.45], [2, 0.45], [4.5, -1.5], [4.5, 1.5]], [(0, 1), (0, 2), (1, 3), (2, 4)]), up([[0, 0], [2, -0.45], [4.5, -1.5], [4.5, 1.5]])
    near, own = lf(tk, fork, K=4), lf(tk, fork, K=4, cover="own")
    assert pairs(near) == [[0, 1], [1, 2]] and near["n_nosrc"] == 1 and pairs(own) == [[0, 1], [0, 3], [1, 2]] and own["n_nosrc"] == 0, (pairs(near), pairs(own))
    m05 = LLD.contracted(tk, fork, 4, r=0.5)                                # a matching of a smaller radius: B is near no token, so 'near' contracts over it
    assert _same(lf(tk, fork, K=4, m=m05), lf(tk, fork, K=4, r=0.5)) and not _same(lf(tk, fork, K=4, m=m05), near), "a given matching is the one used"
    assert _same(lf(tk, fork, K=4, cover="own", m=LLD.contracted(tk, fork, 4, "own")), own), "a given matching of 'own'"
    assert _refused(lf, tk, fork, K=4, m=LLD.contracted(tk, fork, 4, "own")), "a matching made under another cover is refused"
    # 'own' = 'near' in every field where every GT node near a token has a token of its own; a cover of another name is refused
    for t, tk in ((wxy, up([[0.3, 0], [1.3, 0], [3.6, 0]])), (_fork_table([[0, 0], [4, 2.5], [4, -2.5]], [(0, 1), (0, 2)]), up([[0, 0], [30, 30], [4, -2.5], [4, 2.5]]))):
        near = lf(tk, t, K=len(tk["pos"]))
        assert near["n_noown"] == 0 and _same(near, lf(tk, t, K=len(tk["pos"]), cover="own")), "own differs from near where every near node has its own token"
    assert _refused(lf, tk, t, K=4, cover="all"), "a cover of another name is refused"


def _fixture_batch(frames, cover="near"):
    """`label_batch(groups=True)` on the frames of `_label_fixture` (one T and K) as one batch -> (batch, label dicts)"""
    from lane_center.net.prep import lane_live_data as LLD
    T, K = len(frames[0][0]["pos"]), frames[0][2]
    st = lambda k: torch.from_numpy(np.stack([np.asarray(f[0][k]) for f in frames]))  # noqa: E731
    tk = dict(pos=st("pos"), dirv=st("dirv"), valid=st("valid"), e_p=st("e_p"), cell=torch.zeros(len(frames), T, dtype=torch.int16), flags_p=torch.zeros(len(frames), T, 8),
              s_p=torch.zeros(len(frames), T))
    names = [f"f{b}" for b in range(len(frames))]
    return LLD.label_batch(tk, [f[1] for f in frames], names, list(range(len(frames))), K, np.stack([f[3] for f in frames]), True, cover)[:2]


def _fork_own(cover):
    """a split S whose arm heads A and B lie 0.9 m apart, B's token removed by the close-token step (A's token is near B), through `label_batch(groups=True)`
    -> the groups (K, K) of the frame: tokens 0 S, 1 A, 2 A's next node, 3 B's next node"""
    from lane_center.net.prep import lane_live_data as LLD
    t = _fork_table([[0, 0], [2, -0.45], [2, 0.45], [4.5, -1.5], [4.5, 1.5]], [(0, 1), (0, 2), (1, 3), (2, 4)])
    tk = dict(pos=torch.tensor([[[0, 0], [2, -0.45], [4.5, -1.5], [4.5, 1.5]]], dtype=torch.float32), dirv=torch.tensor([1.0, 0.0]).expand(1, 4, 2).clone(),
              valid=torch.ones(1, 4, dtype=torch.bool), e_p=torch.tensor([[0.9, 0.8, 0.7, 0.6]]), cell=torch.zeros(1, 4, dtype=torch.int16), flags_p=torch.zeros(1, 4, 8),
              s_p=torch.zeros(1, 4))
    batch, labs, _ = LLD.label_batch(tk, [t], ["fork"], [0], 4, None, True, cover)
    return batch["ygroup"][0].numpy(), labs[0]


def _check_fork_own():
    near, lab_n = _fork_own("near")
    own, lab_o = _fork_own("own")
    assert int(near[0, 1]) == 3 and near[0, 3] == 0 and lab_n["n_nosrc"] == 1, ("near: both successors of S on A's token, none to B's next node", near[0].tolist())
    assert sorted((int(own[0, 1]), int(own[0, 3]))) == [1, 2] and int(own[1, 2]) == 1 and int((own > 0).sum()) == 3 and lab_o["n_nosrc"] == 0, \
        ("own: S has two distinct groups, A's token and B's next node", own.tolist())


# hand mutants of the live label step (lane_live_data), run in this process: (function, the check that must fail, old text, new text); the mutants of the copy
# of label_frame and of the matching under 'near' must fail the pin alone (`_pin_check`)
LIVE_MUTANTS = (
    ("label_batch", "_check_fork_own", "m = contracted(tb, tables[b], K, cover)", "m = contracted(tb, tables[b], K)"),                   # the matching made without the cover
    ("label_batch", "_check_fork_own", "lab[\"gt_id\"], K, m=m)", "lab[\"gt_id\"], K)"),                                                 # the groups handed no matching
    ("successor_groups", "_check_fork_own", "m = contracted(tn, table, K, gt=gt_id) if m is None else m", "m = contracted(tn, table, K, gt=gt_id)"),     # the groups ignore it
    ("contracted", "_pin_check", "near_k = near[:K].any(0)", "near_k = near.any(0)"),                                                    # covered by a token beyond K
    ("contracted", "_check_label_live", "covered = near_k if cover == \"near\" else tok_of >= 0", "covered = near_k"),                   # own keeps the near nodes
    ("contracted", "_pin_check", "covered = near_k if cover == \"near\" else tok_of >= 0", "covered = tok_of >= 0"),                     # near keeps only nodes with a token
    ("label_frame_live", "_check_label_live", "n_noown=np.int32((m[\"near_k\"] & (tok_of < 0)).sum())", "n_noown=np.int32((tok_of < 0).sum())"),   # n_noown counts unreached nodes
    ("label_frame_live", "_check_label_live", "m = contracted(tk, table, K, cover, r=r, cos=cos) if m is None else m",
     "m = contracted(tk, table, K, cover, r=r, cos=cos)"),                                                                                # a given matching made again
    ("label_frame_live", "_check_label_live", "both(m[\"near_k\"])", "both(m[\"covered\"])"),                                             # gt_out follows the cover
    ("label_frame_live", "_check_label_live", "m[\"cover\"] == cover", "True"),                                                            # a matching of another cover used
    ("label_frame_live", "_pin_check", "a, b = int(kept[sub[\"src\"][l]]), int(kept[sub[\"dst\"][l]])",
     "b, a = int(kept[sub[\"src\"][l]]), int(kept[sub[\"dst\"][l]])"),                                                                     # the copy: the link direction swapped
    ("label_frame_live", "_pin_check", "            nosrc += 1\n            continue\n", "            nosrc += 1\n"),                        # the copy: a link without a source kept
    ("label_frame_live", "_pin_check", "for k, key in enumerate(sorted(plong)):", "for k, key in enumerate(plong):"),                    # the copy: the pairs unsorted
    ("label_frame_live", "_pin_check", "if plong[(i, int(j))] or not lg:", "if not plong[(i, int(j))] or lg:"),                          # the copy: a pair of two classes keeps the short one
)


def test_label_cover():
    """E493, the live label step (`lane_live_data`: `contracted`, `label_frame_live`, `successor_groups`, `label_batch`; `lane_tokcache.label_frame` is in the
    evaluator hash and stays as it is). label_cover 'near': `label_frame` and the groups of before E493 bit for bit (the digest of `_label_fixture`), the live copy
    equal to `label_frame` in every field on the random frames, on a pair of two classes (`_conflict_frame`) and on the stored frames of `_pin_real` (both table
    forms, tokens before and after the close-token step, two budgets; its cases asserted: removed tokens near GT nodes, nodes near a token without their own,
    nodes dropped by the budget, splits whose groups share a target), through the label step of a batch too, which makes the matching and the contraction ONCE
    a frame for the labels and the groups (D237's review for waste; the groups with it = those without it; a matching of another cover is refused); 'own' (a GT
    node covered only by a token of its own): the hand toys, no link without a source token, the groups split exactly the target pairs on every frame (on the
    stored frames' tokens after the step too, every contracted link giving its pair of tokens), and a fork whose removed arm head's token sat by its sibling
    gives the split node two distinct groups (with 'near' one, on the sibling's token); the hand mutants of LIVE_MUTANTS fail"""
    from lane_center.net.prep import lane_live_data as LLD
    from lane_center.net.prep import lane_tokcache as LC
    frames = _label_fixture()
    assert _label_digest(frames) == LABEL_DIGEST, ("label_frame or the groups of 'near' differ from those before E493", _label_digest(frames))
    _check_label_live()
    batch, labs = _fixture_batch(frames)
    for b, (tk, table, K, allowed) in enumerate(frames):
        lab = LLD.label_frame_live(tk, table, K=K, allowed=allowed)
        assert set(lab) == set(labs[b]) and _same(lab, labs[b]), f"frame {b}: the batch's labels"
        grp = LLD.successor_groups({k: tk[k] for k in ("pos", "dirv", "valid")}, table, lab["gt_id"], K)
        assert np.array_equal(batch["ygroup"][b].numpy(), grp), f"frame {b}: the batch's groups are not those of the stored assignment"
    assert sum(int(x["n_nosrc"]) for x in labs) >= len(frames) and sum(int(x["n_noown"]) for x in labs) >= len(frames), "the fixture has links without a source token"
    batch_o, labs_o = _fixture_batch(frames, "own")                         # label_batch asserts that the groups split exactly the target pairs
    assert all(int(x["n_nosrc"]) == 0 for x in labs_o), "own leaves a link without a source token"
    assert [int(x["n_noown"]) for x in labs_o] == [int(x["n_noown"]) for x in labs] and not torch.equal(batch_o["y"], batch["y"]), "own: the same nodes counted, other targets"
    _check_fork_own()
    lab = LC.label_frame(*_conflict_frame()[0][:2], K=2)
    assert int(lab["n_conflict"]) == 1 and int(lab["n_pairs"]) == 1 and lab["ypair_long"][0], "the toy holds a pair of two classes, the long one kept"
    _pin_live(_conflict_frame())
    cases = _pin_real()                                                     # the decisive pin on stored frames: both table forms, before and after the step, two budgets
    if cases is None:
        print("label_cover: no stored VAL cache of e292_a: the live copy is pinned on the random frames only")
    else:
        for form, c in cases.items():
            assert min(c["removed"], c["noown"], c["budget"], c["shared"], c["own_links"]) > 0 and (form == "map" or c["more"] > 0), \
                (f"the pin's {form} frames lack a case: removed tokens near GT nodes, nodes near a token without their own, nodes dropped by the budget, "
                 "splits whose groups share a target", cases)
    for name, check, old, new in LIVE_MUTANTS:
        src = inspect.getsource(getattr(LLD, name))
        assert src.count(old) == 1, old
        space = dict(vars(LLD))
        exec(src.replace(old, new), space)
        must_fail(patched, LLD, name, space[name], globals()[check])
    print(f"label_cover: 'near' = label_frame and the groups before E493 bit for bit on {len(frames)} random frames (digest {LABEL_DIGEST}); the live copy = "
          f"label_frame, and its groups = those without the handed-on matching, on them and on {PIN_FRAMES} stored VAL frames (map and nodes tables, before and "
          f"after the close-token step, K 512 and {PIN_BUDGET}; the cases per form: {cases}); 'own': the hand toys and the stored frames after the step, no link without a source token, the groups split "
          f"the targets, a fork's removed arm head gives its split node a second group; {len(LIVE_MUTANTS)} mutants fail: ok")


def _skip_brute(q, hops):
    """the largest product of q along a walk of 2 .. hops links, by hand (loops over every intermediate node)"""
    K = q.shape[0]
    reach, indirect = q.copy(), np.zeros_like(q)
    for _ in range(hops - 1):
        nxt = np.array([[max(q[i, n] * reach[n, j] for n in range(K)) for j in range(K)] for i in range(K)])
        indirect = np.maximum(indirect, nxt)
        reach = np.maximum(q, nxt)
    return indirect


def test_skip_suppress():
    """E399 the soft skip-link layer: off (the default) = the head bit for bit and no new parameter or state key; on a chain 0 -> 1 -> 2 with the jump 0 -> 2
    only the jump loses its mass, to the none slot; rows stay distributions; against a brute-force walk enumeration on a random graph; the gradient reaches the
    input log-probabilities; the head builds it from its args"""
    cfg = dict(sigma=0.03, hops=5, m=8, t_short=0.3, t_long=0.2, keep=0.6)
    K = 4
    cand = torch.zeros(1, 2, K, K, dtype=torch.bool)
    for c, i, j in ((0, 0, 1), (0, 1, 2), (1, 0, 2), (0, 2, 3)):
        cand[0, c, i, j] = True
    chord = torch.full((1, K, K), 2.0)
    chord[0, 0, 2] = 12.0
    z = torch.full((1, 2, K, K), 2.0)
    zn = torch.zeros(1, 2, K)
    logp = JK.wiring_logp(z, zn, cand).requires_grad_()
    pnone = torch.zeros(1, K)
    out = JK.skip_suppress(logp, cand, pnone, chord, cfg)
    p0, p1 = logp.exp()[0], out.exp()[0]
    assert torch.allclose(p1.sum(-1), torch.ones(2, K), atol=1e-5), "every row stays a distribution"
    for c, i, j in ((0, 0, 1), (0, 1, 2), (0, 2, 3)):
        assert abs(float(p1[c, i, j] - p0[c, i, j])) < 1e-3, ("a link of the chain is not damped", c, i, j)
    assert float(p1[1, 0, 2]) < 0.05 * float(p0[1, 0, 2]), ("the jump 0 -> 2 is damped", float(p0[1, 0, 2]), float(p1[1, 0, 2]))
    assert abs(float(p1[1, 0, K] - (p0[1, 0, K] + p0[1, 0, 2] - p1[1, 0, 2]))) < 1e-5, "the removed mass goes to the none slot"
    near = JK.wiring_logp(torch.zeros(1, 2, K, K), torch.full((1, 2, K), 0.6), cand).requires_grad_()       # every link at p 0.35, near the thresholds
    JK.skip_suppress(near, cand, pnone, chord, cfg).exp()[0, 1, 0, K].backward()
    assert float(near.grad[0, 0, 1, 2].abs()) > 0, "near the thresholds the gradient reaches the chain's links (far from them the layer is saturated)"
    gone = JK.skip_suppress(logp.detach(), cand, torch.tensor([[0.0, 0.99, 0.0, 0.0]]), chord, cfg).exp()[0]
    assert abs(float(gone[1, 0, 2] - p0[1, 0, 2])) < 1e-3, "a path over a node that is not kept covers nothing"
    rng = np.random.RandomState(3)
    K = 7
    cand = torch.zeros(1, 2, K, K, dtype=torch.bool)
    cand[0, 0] = torch.from_numpy((rng.rand(K, K) < 0.45) & ~np.eye(K, dtype=bool))
    chord = torch.full((1, K, K), 2.0)
    logp = JK.wiring_logp(torch.from_numpy(rng.randn(1, 2, K, K).astype(np.float32) * 2), torch.zeros(1, 2, K), cand)
    pn = torch.from_numpy(rng.rand(1, K).astype(np.float32) * 0.5)
    got = JK.skip_suppress(logp, cand, pn, chord, dict(cfg, m=K, sigma=0.2, hops=4)).exp()[0, 0, :, :K].numpy()
    p = (logp.exp()[0, 0, :, :K] * cand[0, 0]).numpy()
    sg = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    k = sg((0.6 - pn[0].numpy()) / 0.2)
    q = sg((p - 0.3) / 0.2) * cand[0].any(0).numpy() * k[:, None] * k[None]
    want = p * (1 - (1 - JK.SKIP_FLOOR) * _skip_brute(q.astype(np.float64), 4))
    assert np.abs(got - want)[cand[0, 0].numpy()].max() < 1e-5, np.abs(got - want).max()
    torch.manual_seed(7)
    plain = JK.JTokenHead().eval()
    torch.manual_seed(7)
    sk = JK.JTokenHead(skip=cfg).eval()
    assert list(plain.state_dict()) == list(sk.state_dict()) and all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), sk.state_dict().values()))
    b = JK.synthetic_batch(2, 64, seed=5)
    with torch.no_grad():
        o0, o1 = plain(b), sk(b)
    assert torch.equal(o0["types"], o1["types"]) and not torch.equal(o0["logp"], o1["logp"])
    assert torch.allclose(o1["logp"],
                          JK.skip_suppress(o0["logp"], o0["cand"], o0["types"].softmax(-1)[..., 0], o0["chord"], cfg)), "the head applies the layer to its final wiring"
    assert LN.build_head(dict(skip_suppress=cfg)).skip == cfg and LN.build_head({}).skip is None
    must_fail(JK.JTokenHead, skip=dict(sigma=0.03))
    print("skip_suppress: chain with a jump (only the jump damped, mass to none, gradient flows, a dropped node covers nothing), brute-force walks on a random "
          "graph, head off = bit for bit, same state keys, build_head: ok")


def _gap_brute(p, cand, pnone, chord, cfg):
    """`close_gaps` on one frame by hand: p (2, K, K) link probabilities per class, loops over every pair -> (2, K, K)"""
    K = cand.shape[-1]
    sg = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    P, any_ = (p * cand).sum(0), cand.any(0)
    k = sg((cfg["keep"] - pnone) / cfg["sigma"])
    ends = [[any_[i, j] * k[i] * k[j] for j in range(K)] for i in range(K)]
    t = lambda i, j: cfg["t_long"] if chord[i, j] > 8 else cfg["t_short"]  # noqa: E731
    lo = lambda i, j: cfg["lo_long"] if chord[i, j] > 8 else cfg["lo"]  # noqa: E731
    q = [[sg((P[i, j] - t(i, j)) / cfg["sigma"]) * ends[i][j] for j in range(K)] for i in range(K)]
    row = lambda i, j: max(q[i][n] for n in range(K) if n != j)  # noqa: E731
    col = lambda i, j: max(q[n][j] for n in range(K) if n != i)  # noqa: E731
    gate = np.array([[(1 - row(i, j)) * (1 - col(i, j)) * sg((P[i, j] - lo(i, j)) / cfg["sigma_lo"]) * ends[i][j] for j in range(K)] for i in range(K)])
    m = P * gate
    lift = np.zeros_like(p)
    for i in range(K):
        for j in range(K):
            rel = (m[i, j] / max(m[i].max(), 1e-12)) ** cfg["gamma"] * (m[i, j] / max(m[:, j].max(), 1e-12)) ** cfg["gamma"]
            lift[:, i, j] = cand[:, i, j] * gate[i, j] * rel * t(i, j) * max(1 - P[i, j], 0.0)
    out = np.zeros_like(p)
    for c in range(2):
        for i in range(K):
            total = lift[c, i].sum()
            used = min(total, 0.5)
            out[c, i] = p[c, i] * cand[c, i] * (1 - used) + lift[c, i] * (used / max(total, 1e-12))
    return out


def test_layers_train():
    """E425 a head that trains with the layers: on a source whose none probability is smaller than its lift the none slot keeps at least half of its mass; the
    token loss behind all three wiring layers is finite and so is every gradient, also with a source that has no true successor"""
    cfg = dict(sigma=0.01, sigma_lo=0.01, gamma=16.0, lo=0.03, lo_long=0.02, t_short=0.3, t_long=0.2, keep=0.6)
    K = 4
    p, cand = torch.zeros(1, 2, K, K), torch.zeros(1, 2, K, K, dtype=torch.bool)
    for j in (1, 2, 3):
        p[0, 0, 0, j], cand[0, 0, 0, j] = 0.29, True                         # three weak links of one source, none 0.13: their lifts exceed it
    logp = torch.cat([p.clamp_min(1e-30).log(), (1 - p.sum(-1, keepdim=True)).clamp_min(1e-30).log()], -1).requires_grad_(True)
    out = JK.close_gaps(logp, cand, torch.zeros(1, K), torch.full((1, K, K), 2.0), cfg)
    none = float(out.exp()[0, 0, 0, K])
    assert 0.065 - 1e-4 <= none <= 0.13 and float(out.exp()[0, 0, 0, 1]) >= 0.3, ("the none slot keeps half of its mass and the links are delivered", none,
                                                                                  out.exp()[0, 0, 0])
    (-out[0, 0, 0, K]).backward()
    assert torch.isfinite(logp.grad).all(), "a finite gradient through the none slot of a lifted source"
    layers = JK.OUTPUT_LAYERS["soft_output"]
    built = LN.build_head(layers)                                            # a run whose args name the layers delivers with them
    assert (built.skip, built.gap, built.fork, built.refine) == tuple(layers[k] for k in ("skip_suppress", "close_gaps", "fork_gate", "refine_positions"))
    for seed in (3, 11):
        torch.manual_seed(seed)
        head = JK.JTokenHead(skip=layers["skip_suppress"], gap=layers["close_gaps"], fork=layers["fork_gate"], refine=layers["refine_positions"]).train()
        head.set_step(JK.SWITCH + 1)
        b = JK.synthetic_batch(4, 64, seed=seed)
        loss, info = LJK.jtoken_loss(head(b), b, none_weight=0.25)
        loss.backward()
        bad = [n for n, q in head.named_parameters() if q.grad is None or not torch.isfinite(q.grad).all()]
        assert torch.isfinite(loss) and float(loss) < 30 and not bad, (seed, float(loss), bad)
    print("layers_train: the none slot keeps half its mass under a lift; the loss behind skip, gap and fork layers is finite, every gradient finite: ok")


def test_close_gaps():
    """E420 the soft gap-closing layer: off (the default) = the head bit for bit and no new state key; a weak link between an open end and an open start is
    delivered (only the best one), none when its probability is below the lower threshold, when an end already has another delivered link or when a node is not
    kept; rows stay distributions; the output never falls when the pair's own probability rises (both classes, below, at and above the thresholds); against a
    brute-force form on a random graph; the head builds it from its args"""
    cfg = dict(sigma=0.03, sigma_lo=0.01, gamma=16.0, lo=0.05, lo_long=0.05, t_short=0.3, t_long=0.2, keep=0.6)
    K = 4
    pairs = ((0, 1), (1, 2), (1, 3), (2, 3))

    def logp_of(vals):
        p, cand = torch.zeros(1, 2, K, K), torch.zeros(1, 2, K, K, dtype=torch.bool)
        for (i, j), v in zip(pairs, vals):
            p[0, 0, i, j], cand[0, 0, i, j] = v, True
        return torch.cat([p.clamp_min(1e-30).log(), (1 - p.sum(-1, keepdim=True)).clamp_min(1e-30).log()], -1), cand

    chord, kept = torch.full((1, K, K), 2.0), torch.zeros(1, K)

    def run(vals, pnone=kept):
        logp, cand = logp_of(vals)
        out = JK.close_gaps(logp, cand, pnone, chord, cfg).exp()[0, 0]
        assert torch.allclose(out.sum(-1), torch.ones(K), atol=1e-5), "every row stays a distribution"
        return out

    out = run((0.8, 0.10, 0.07, 0.8))
    assert float(out[1, 2]) >= 0.3, ("the gap 1 -> 2 is closed", float(out[1, 2]))
    assert float(out[1, 3]) < 0.1, ("the weaker candidate of the same source stays", float(out[1, 3]))
    for i, j in ((0, 1), (2, 3)):
        assert 0.8 <= float(out[i, j]) <= 0.8 + 0.3 * 0.2 + 1e-5, ("a delivered link stays delivered and rises by at most t (1 - p)", i, j, float(out[i, j]))
    assert abs(float(out[1, K]) - (1 - float(out[1, :K].sum()))) < 1e-5 and float(out[1, K]) < 1 - 0.17, "the lifted mass comes from the source's other slots, mostly none"
    assert float(run((0.8, 0.03, 0.02, 0.8))[1, 2]) < 0.1, "below the lower threshold nothing is delivered"
    assert float(run((0.8, 0.10, 0.60, 0.1))[1, 2]) < 0.12, "a source with a delivered successor is not open"
    assert float(run((0.8, 0.10, 0.07, 0.8), torch.tensor([[0.0, 0.99, 0.0, 0.0]]))[1, 2]) < 0.12, "a node that is not kept opens no gap"
    two = run((0.8, 0.22, 0.22, 0.1))                                        # two equal candidates of one source
    assert float(two[1, :K].sum()) <= 1.0 + 1e-5 and float(two[1, 2:4].min()) >= 0.3
    for far in (2.0, 12.0):                                                  # the pair 1 -> 2 in the short (t 0.3) and the long class (t 0.2)
        ch = torch.full((1, K, K), 2.0)
        ch[0, 1, 2] = far
        for others in ((0.8, 0.07, 0.8), (0.05, 0.20, 0.1), (0.4, 0.28, 0.29), (0.8, 0.6, 0.1)):
            last = -1.0
            for x in (0.001, 0.02, 0.04, 0.05, 0.06, 0.07, 0.10, 0.15, 0.18, 0.2, 0.25, 0.28, 0.29, 0.3, 0.31, 0.4, 0.5, 0.65):
                leaf = torch.tensor(x, dtype=torch.float64, requires_grad=True)
                p = torch.zeros(1, 2, K, K, dtype=torch.float64)
                cand = torch.zeros(1, 2, K, K, dtype=torch.bool)
                for (i, j), v in zip(pairs, (others[0], None, others[1], others[2])):
                    c = int(float(ch[0, i, j]) > 8)
                    p[0, c, i, j] = leaf if v is None else v
                    cand[0, c, i, j] = True
                logp = torch.cat([p.clamp_min(1e-30).log(), (1 - p.sum(-1, keepdim=True)).clamp_min(1e-30).log()], -1)
                got = JK.close_gaps(logp, cand, kept, ch, cfg).exp()[0, int(far > 8), 1, 2]
                got.backward()
                assert float(leaf.grad) >= -1e-9 and float(got) >= last - 1e-9, ("the output falls when the pair's own probability rises", far, others, x,
                                                                                 float(got), float(leaf.grad))
                last = float(got)
    rng = np.random.RandomState(5)
    K = 7
    cand = torch.zeros(1, 2, K, K, dtype=torch.bool)
    pick = rng.rand(K, K)
    cand[0, 0] = torch.from_numpy((pick < 0.3) & ~np.eye(K, dtype=bool))
    cand[0, 1] = torch.from_numpy((pick > 0.8) & ~np.eye(K, dtype=bool))
    chord = torch.from_numpy(np.where(pick > 0.8, 12.0, 3.0).astype(np.float32))[None]
    soft = dict(cfg, sigma=0.2, sigma_lo=0.1, gamma=3.0, lo_long=0.03)
    logp = JK.wiring_logp(torch.from_numpy(rng.randn(1, 2, K, K).astype(np.float32) * 2), torch.from_numpy(rng.randn(1, 2, K).astype(np.float32) + 1.0), cand)
    pn = torch.from_numpy(rng.rand(1, K).astype(np.float32) * 0.8)
    got = JK.close_gaps(logp, cand, pn, chord, soft).exp()[0, :, :, :K].numpy()
    p = (logp.exp()[0, :, :, :K] * cand[0]).numpy().astype(np.float64)
    want = _gap_brute(p, cand[0].numpy(), pn[0].numpy().astype(np.float64), chord[0].numpy(), soft)
    assert np.abs(got - want)[cand[0].numpy()].max() < 1e-5, np.abs(got - want).max()
    assert np.abs(want - p).max() > 1e-3, "the random graph exercises the layer"
    torch.manual_seed(13)
    plain = JK.JTokenHead().eval()
    torch.manual_seed(13)
    closed = JK.JTokenHead(gap=cfg).eval()
    torch.manual_seed(13)
    both = JK.JTokenHead(gap=cfg, skip={k: v for k, v in dict(cfg, hops=5, m=8).items() if k in JK.SKIP_KEYS}).eval()
    assert list(plain.state_dict()) == list(closed.state_dict()) and all(torch.equal(a, b) for a,
                                                                         b in zip(plain.state_dict().values(), closed.state_dict().values()))
    b = JK.synthetic_batch(2, 64, seed=5)
    with torch.no_grad():
        o0, o1, o2 = plain(b), closed(b), both(b)
    pnone = o0["types"].softmax(-1)[..., 0]
    assert torch.equal(o0["types"], o1["types"])
    assert torch.allclose(o1["logp"], JK.close_gaps(o0["logp"], o0["cand"], pnone, o0["chord"], cfg)), "the head applies the layer to its final wiring"
    assert torch.allclose(o2["logp"],
                          JK.close_gaps(JK.skip_suppress(o0["logp"], o0["cand"], pnone, o0["chord"], both.skip), o0["cand"], pnone, o0["chord"],
                                        cfg)), "the skip layer first, then the gaps"
    assert LN.build_head(dict(close_gaps=cfg)).gap == cfg and LN.build_head({}).gap is None
    must_fail(JK.JTokenHead, gap=dict(lo=0.05))
    print("close_gaps: a gap between an open end and an open start is closed (best candidate only; not below the lower threshold, not at a source with a "
          "successor, not over a dropped node), rows stay distributions, never falls with the pair's own probability, brute force on a random graph, head off "
          "= bit for bit, skip then gaps, build_head: ok")


def _fork_brute(p, cand, pt, chord, cfg):
    """`fork_gate` on one frame by hand: p (2, K, K) link probabilities per class, pt (K, 7), loops over every pair -> (2, K, K)"""
    K = cand.shape[-1]
    sg = lambda x: 1 / (1 + np.exp(-np.clip(x, -60, 60)))  # noqa: E731
    P, any_ = (p * cand).sum(0), cand.any(0)
    k = sg((cfg["keep"] - pt[:, 0]) / cfg["sigma"])
    s = np.array([[P[i, j] / (cfg["t_long"] if chord[i, j] > 8 else cfg["t_short"]) * any_[i, j] * k[i] * k[j] for j in range(K)] for i in range(K)])
    out = np.zeros_like(p)
    for i in range(K):
        for j in range(K):
            m = max(s[i, n] for n in range(K) if n != j)
            w = sg((m - s[i, j]) / cfg["sigma_rel"]) * sg((m - 1) / cfg["sigma_rel"])
            f = sg((pt[i, JK.FORK] - cfg["tau"]) / cfg["sigma_f"])
            out[:, i, j] = p[:, i, j] * cand[:, i, j] * (1 - (1 - f) * w)
    return out


def test_fork_gate():
    """E423 the soft fork gate: a source that is no fork keeps its strongest successor and loses a further delivered one (its mass to none); a fork keeps both;
    one successor is never touched; rows stay distributions; never falling in a pair's own probability; the type softmax gets the gradient; brute force on a
    random graph; the head applies it after the other layers and builds it from its args"""
    cfg = dict(sigma=0.03, sigma_rel=0.05, tau=0.05, sigma_f=0.01, t_short=0.3, t_long=0.2, keep=0.6)
    K = 4
    p, cand = torch.zeros(1, 2, K, K), torch.zeros(1, 2, K, K, dtype=torch.bool)
    for (i, j), v in {(0, 1): 0.55, (0, 2): 0.40, (1, 3): 0.45}.items():
        p[0, 0, i, j], cand[0, 0, i, j] = v, True
    logp = torch.cat([p.clamp_min(1e-30).log(), (1 - p.sum(-1, keepdim=True)).clamp_min(1e-30).log()], -1)
    chord = torch.full((1, K, K), 2.0)

    def types(fork):
        pt = torch.zeros(1, K, 7)
        pt[..., 1], pt[..., 2] = 1 - fork, fork
        return pt

    lone = JK.fork_gate(logp, cand, types(0.0), chord, cfg).exp()[0, 0]
    assert float(lone[0, 1]) > 0.54 and float(lone[0, 2]) < 0.05 and abs(float(lone[1, 3]) - 0.45) < 1e-3, ("the second successor of a source that is no fork goes, the others stay", lone[0], lone[1])
    assert torch.allclose(lone.sum(-1), torch.ones(K), atol=1e-5) and abs(float(lone[0, K]) - (1 - float(lone[0, :K].sum()))) < 1e-5, "the removed mass goes to none"
    forked = JK.fork_gate(logp, cand, types(0.5), chord, cfg).exp()[0, 0]
    assert abs(float(forked[0, 1]) - 0.55) < 1e-3 and abs(float(forked[0, 2]) - 0.40) < 1e-3, ("a fork keeps both", forked[0])
    pt = types(0.05).requires_grad_(True)
    JK.fork_gate(logp, cand, pt, chord, cfg).exp()[0, 0, 0, 2].backward()
    assert float(pt.grad[0, 0, JK.FORK]) > 0, "the fork probability of the source raises its second successor"
    last = -1.0
    for x in (0.05, 0.2, 0.29, 0.31, 0.4, 0.5, 0.54, 0.56, 0.6):
        q = p.clone()
        q[0, 0, 0, 2], q[0, 0, 0, 1] = x, 0.38
        lq = torch.cat([q.clamp_min(1e-30).log(), (1 - q.sum(-1, keepdim=True)).clamp_min(1e-30).log()], -1)
        got = float(JK.fork_gate(lq, cand, types(0.0), chord, cfg).exp()[0, 0, 0, 2])
        assert got >= last - 1e-6, ("the output falls when the pair's own probability rises", x, got, last)
        last = got
    rng = np.random.RandomState(6)
    K = 7
    cand = torch.zeros(1, 2, K, K, dtype=torch.bool)
    pick = rng.rand(K, K)
    cand[0, 0] = torch.from_numpy((pick < 0.4) & ~np.eye(K, dtype=bool))
    cand[0, 1] = torch.from_numpy((pick > 0.7) & ~np.eye(K, dtype=bool))
    chord = torch.from_numpy(np.where(pick > 0.7, 12.0, 3.0).astype(np.float32))[None]
    soft = dict(cfg, sigma=0.2, sigma_rel=0.5, tau=0.2, sigma_f=0.1)
    logp = JK.wiring_logp(torch.from_numpy(rng.randn(1, 2, K, K).astype(np.float32) * 2), torch.from_numpy(rng.randn(1, 2, K).astype(np.float32)), cand)
    pt = torch.from_numpy(rng.dirichlet(np.ones(7), (1, K)).astype(np.float32))
    got = JK.fork_gate(logp, cand, pt, chord, soft).exp()[0, :, :, :K].numpy()
    p = (logp.exp()[0, :, :, :K] * cand[0]).numpy().astype(np.float64)
    want = _fork_brute(p, cand[0].numpy(), pt[0].numpy().astype(np.float64), chord[0].numpy(), soft)
    assert np.abs(got - want)[cand[0].numpy()].max() < 1e-5 and np.abs(want - p).max() > 1e-3, np.abs(got - want).max()
    torch.manual_seed(13)
    plain = JK.JTokenHead().eval()
    torch.manual_seed(13)
    gated = JK.JTokenHead(fork=cfg).eval()
    assert list(plain.state_dict()) == list(gated.state_dict())
    b = JK.synthetic_batch(2, 64, seed=5)
    with torch.no_grad():
        o0, o1 = plain(b), gated(b)
    assert torch.allclose(o1["logp"], JK.fork_gate(o0["logp"], o0["cand"], o0["types"].softmax(-1), o0["chord"], cfg)) and "pos" not in o1, "the head applies the layer to its final wiring"
    assert LN.build_head(dict(fork_gate=cfg)).fork == cfg and LN.build_head({}).fork is None
    must_fail(JK.JTokenHead, fork=dict(tau=0.05))
    print("fork_gate: a second successor only at a fork (mass to none), one successor untouched, rows stay distributions, never falls with the pair's own "
          "probability, gradient to the fork probability, brute force on a random graph, head, build_head: ok")


# E490: the settings of `open_ends` at the read-out's thresholds (the card's table)
ENDS_CFG = dict(sigma=0.01, flag=0.5, t_short=0.3, t_long=0.2, keep=0.6)
_logit = lambda v: math.log(v / (1.0 - v))  # noqa: E731


def _ends_frame(links, K, long=(), marks=None, pnone=None, turn=lambda e: e, cols=("merge", "split")):
    """one frame for `open_ends` from hand-set links {(i, j): p} (each written as turn((i, j))): long = the pairs of the long class (chord 12 m, else 3 m),
    marks {(node, 0 | 1): flag probability} of the flag cols[0] / cols[1] (every other flag 0.01), pnone {node: p_none} (else 0) -> logp, cand, pnone, chord,
    flag logits"""
    from lane_center.net.prep import qtargets as QT
    p, cand, chord = torch.zeros(1, 2, K, K), torch.zeros(1, 2, K, K, dtype=torch.bool), torch.full((1, K, K), 3.0)
    for e, v in links.items():
        (i, j), c = turn(e), int(e in long)
        p[0, c, i, j], cand[0, c, i, j], chord[0, i, j] = v, True, 12.0 if c else 3.0
    logp = torch.cat([p.clamp_min(1e-30).log(), (1 - p.sum(-1, keepdim=True)).clamp_min(1e-30).log()], -1)
    fl, pn = torch.full((1, K, 8), _logit(0.01)), torch.zeros(1, K)
    for (u, w), v in (marks or {}).items():
        fl[0, u, QT.FI[cols[w]]] = _logit(v)
    for u, v in (pnone or {}).items():
        pn[0, u] = v
    return logp, cand, pn, chord, fl


def _ends_cases(mod):
    """the hand cases of `open_ends` (E490) on `mod` (jtoken or a textual mutant of it) at ENDS_CFG, both sides: the incoming side as written, the outgoing side
    on the same graph with every link reversed and the split flag in place of the merge flag (raises AssertionError where a case fails)"""
    # the chain 0 -> 1 -> 2 -> 4 and the open end 3 -> 2 beside it (reversed: 2 -> 3 beside 4 -> 2 -> 1 -> 0); one row of either holds at most 0.9
    base = {(0, 1): 0.8, (1, 2): 0.5, (3, 2): 0.4, (2, 4): 0.8}
    end = (3, 2)
    for side, cols in (("in", ("merge", "split")), ("out", ("split", "merge"))):
        turn = (lambda e: e) if side == "in" else (lambda e: (e[1], e[0]))  # noqa: E731

        def run(links, K=5, long=(), cfg=ENDS_CFG, **kw):
            logp, cand, pn, chord, fl = _ends_frame(links, K, long, turn=turn, cols=cols, **kw)
            out = mod.open_ends(logp, cand, pn, chord, fl, cfg).exp()[0]
            assert torch.allclose(out.sum(-1), torch.ones(2, K), atol=1e-5), (side, "every row stays a distribution")
            got = {e: float(out[int(e in long)][turn(e)]) for e in links}
            moved = {e: v for e, v in got.items() if abs(v - links[e]) > 1e-4}
            return got, moved, out, logp.exp()[0]

        def cut(why, links=base, long=(), **kw):
            got, moved, out, before = run(links, long=long, **kw)
            assert got[end] < 0.002 * links[end] and set(moved) == {end}, (side, why, "the open end alone is cut", got)
            c, (i, _) = int(end in long), turn(end)
            assert abs(float(out[c, i, -1] - before[c, i, -1]) - (links[end] - got[end])) < 1e-5, (side, why, "its mass goes to its source's none slot")

        def stays(why, links=base, **kw):
            assert not run(links, **kw)[1], (side, why, "nothing moves", run(links, **kw)[0])

        cut("(1) an open end beside a chain")
        for u in (2, 1, 3, 4):                                                # (2) the mark at the node, at a predecessor (also the open end's source), a successor
            stays(f"(2) the mark at node {u}", marks={(u, 0): 0.9})
        cut("(2) the mark two links away", marks={(0, 0): 0.9})
        cut("(2) the mark below the setting", marks={(2, 0): 0.4})
        stays("(2) the mark above the setting (0.6: a flag read as a probability)", marks={(2, 0): 0.6})
        stays("(2) the setting is read", marks={(2, 0): 0.4}, cfg=dict(ENDS_CFG, flag=0.3))
        cut("(2) the other side's flag does not mark", marks={(2, 1): 0.9})
        stays("(3) the open end's source has a predecessor", links={**base, (5, 3): 0.8}, K=6)
        cut("(3) that predecessor not kept", links={**base, (5, 3): 0.8}, K=6, pnone={5: 0.99})
        stays("(4) the open end long", long=(end,))
        cut("(4) the going link long", long=((1, 2),))
        stays("(5) no other link goes on", links={e: v for e, v in base.items() if e != (0, 1)})
        stays("(6) the chain's predecessor not kept", pnone={0: 0.99})
        stays("(6) the chain's node not kept", pnone={1: 0.99})
        # (19) both sides read the same input: the open node 3 also has a short link to 5, which has no successor, beside its going link 3 -> 2; the rule
        # cuts both (one side each); a side computed on the other side's result keeps one of them (reversed: 2 -> 3 and 5 -> 3, the other order)
        got, moved, _, _ = run({**base, (3, 5): 0.4}, K=6)
        assert set(moved) == {end, (3, 5)} and max(got[end], got[(3, 5)]) < 0.002 * 0.4, (side, "(19) both links of the open node are cut", got)


def _ends_brute(p, cand, pn, chord, phi, cfg, sides=("in", "out")):
    """`open_ends` on one frame by hand: p (2, K, K) link probabilities per class, pn (K,) the none probability of the node type, phi (K, 8) the flags'
    probabilities; loops over every node and pair -> (2, K, K + 1) with the none slot; `sides`: the sides that act (a check that each one is exercised)"""
    from lane_center.net.prep import qtargets as QT
    K = cand.shape[-1]
    sg = lambda x: 1 / (1 + np.exp(-np.clip(x, -60, 60)))  # noqa: E731
    s = cfg["sigma"]
    P, any_ = (p * cand).sum(0), cand.any(0)
    k = sg((cfg["keep"] - pn) / s)
    q = np.array([[sg((P[i, j] - (cfg["t_long"] if chord[i, j] > 8 else cfg["t_short"])) / s) * any_[i, j] * k[i] * k[j] for j in range(K)] for i in range(K)])

    def mark(name):
        mu = sg((phi[:, QT.FI[name]] - cfg["flag"]) / s)
        return [max([mu[u]] + [q[n, u] * mu[n] for n in range(K)] + [q[u, n] * mu[n] for n in range(K)]) for u in range(K)]
    M, S = mark("merge"), mark("split")
    has_in, has_out = [max(q[:, u]) for u in range(K)], [max(q[u, :]) for u in range(K)]
    out = np.zeros(p.shape[:2] + (K + 1,))
    for i in range(K):
        for j in range(K):
            short = float(chord[i, j] <= 8)
            x = q[i, j] * short * (1 - has_in[i]) * (1 - M[j]) * max(q[n, j] * has_in[n] for n in range(K) if n != i) * ("in" in sides)
            y = q[i, j] * short * (1 - has_out[j]) * (1 - S[i]) * max(q[i, n] * has_out[n] for n in range(K) if n != j) * ("out" in sides)
            out[:, i, j] = p[:, i, j] * cand[:, i, j] * (1 - (1 - JK.SKIP_FLOOR) * (1 - (1 - x) * (1 - y)))
    out[..., K] = 1 - out[..., :K].sum(-1)
    return out


def _ends_rule(P, kept, chord, phi, flag):
    """the hard rule `open_ends` stands for (E490's probe/open_end_rules.py: `stubs` short only, at the nodes whose flag hood stays below `flag`), written again
    on the read-out graph: P (K, K) the probability of every pair in its class, kept (K,) bool, chord (K, K), phi (K, 8) -> (delivered, cut on the incoming
    side, cut on the outgoing side, near): each (K, K) bool, near = per side the counts of the links one condition short of a cut (`pred`: its far node has a
    predecessor (successor), `mark`: a neighbour's flag marks the node, `long`: the link is long, `nogo`: no other link of the node goes on)"""
    from lane_center.net.prep import qtargets as QT
    K = len(kept)
    link = (P >= np.where(chord > 8, ENDS_CFG["t_long"], ENDS_CFG["t_short"])) & kept[:, None] & kept[None, :]
    src, dst = np.nonzero(link)
    lg = chord[src, dst] > 8
    cuts, near = [], {}
    for name, end, far, deg in (("merge", dst, src, link.sum(0)), ("split", src, dst, link.sum(1))):
        cut, n = np.zeros((K, K), bool), dict(pred=0, mark=0, long=0, nogo=0)
        for u in range(K):
            ln = np.flatnonzero(end == u)
            hood = np.unique(np.r_[u, src[dst == u], dst[src == u]])
            free = phi[hood, QT.FI[name]].max() < flag
            if len(ln) > 1 and free:
                on = deg[far[ln]] >= 1
                if on.any():
                    off = ln[~on & ~lg[ln]]
                    cut[src[off], dst[off]] = True
            if len(ln) > 1:                                                   # the near misses, each with every other condition of a cut met
                on = deg[far[ln]] >= 1
                goes = np.array([on[np.arange(len(ln)) != r].any() for r in range(len(ln))])
                own = phi[u, QT.FI[name]] < flag
                n["pred"] += int((on & ~lg[ln] & goes).sum()) if free else 0
                n["mark"] += int((~on & ~lg[ln] & goes).sum()) if own and not free else 0
                n["long"] += int((~on & lg[ln] & goes).sum()) if free else 0
                n["nogo"] += int((~on & ~lg[ln] & ~goes).sum()) if free else 0
        cuts.append(cut)
        near[name] = n
    return link, cuts[0], cuts[1], near


def _ends_random(n, K, seed):
    """n random frames of K nodes whose every value keeps 0.05 from its threshold (a pair's probability from its class threshold, p_none from keep, the merge
    and split flags from 0.5); at most two delivered links per source and class -> logp, cand, pnone, chord, flag logits, phi (numpy)"""
    from lane_center.net.prep import qtargets as QT
    rng = np.random.RandomState(seed)
    p, cand, chord = np.zeros((n, 2, K, K)), np.zeros((n, 2, K, K), bool), np.full((n, K, K), 3.0, np.float32)
    for f in range(n):
        lg = rng.rand(K, K) < 0.3
        chord[f][lg] = 12.0
        pick = rng.rand(K, K) < 0.4
        pick[:, rng.rand(K) < 0.3] = False                                     # nodes without a predecessor and without a successor: open ends, and
        pick[rng.rand(K) < 0.3, :] = False                                     # nodes none of whose sources (targets) goes on
        for i in range(K):
            for c, t in ((0, ENDS_CFG["t_short"]), (1, ENDS_CFG["t_long"])):
                js = [j for j in rng.permutation(K) if j != i and pick[i, j] and lg[i, j] == bool(c)]
                total = 0.0
                for r, j in enumerate(js):
                    v = rng.uniform(t + 0.05, t + 0.12) if r < 2 and rng.rand() < 0.7 else min(rng.uniform(0.0, t - 0.05), max(0.97 - total, 0.0))
                    p[f, c, i, j], cand[f, c, i, j], total = v, True, total + v
    pn = np.where(rng.rand(n, K) < 0.85, rng.uniform(0.0, 0.55, (n, K)), rng.uniform(0.65, 0.999, (n, K)))
    phi = rng.uniform(0.01, 0.45, (n, K, 8))
    for name in ("merge", "split"):
        hit = rng.rand(n, K) < 0.25
        phi[..., QT.FI[name]][hit] = rng.uniform(0.55, 0.95, int(hit.sum()))
    pt = torch.from_numpy(p.astype(np.float32))
    logp = torch.cat([pt.clamp_min(1e-30).log(), (1 - pt.sum(-1, keepdim=True)).clamp_min(1e-30).log()], -1)
    return logp, torch.from_numpy(cand), torch.from_numpy(pn.astype(np.float32)), torch.from_numpy(chord), torch.from_numpy(np.log(phi / (1 - phi)).astype(np.float32)), phi


def test_open_ends():
    """E490 the soft open-end layer: the hand cases of both sides (an open end beside a chain is cut, its mass to none; a merge / split mark at the node or one
    link away, a source with a predecessor, a long open end, no going chain, a node not kept: nothing moves) and the textual mutants they kill; against a
    brute-force form on random graphs; the read-out of its output = the hard rule it stands for on random graphs that keep 0.05 from every threshold; rows stay
    distributions and no none slot falls; finite gradients with the right signs, also into the flags; the flag columns and their sigmoid; an empty frame and a
    pair of length 0; the head: off = bit for bit, after close_gaps and before fork_gate, build_head, wrong settings refused"""
    from lane_center.net.prep import lane_tokcache as LC
    from lane_center.net.prep import qtargets as QT
    _ends_cases(JK)
    mutants = {"no merge mark": ("* (1.0 - merge)[:, None, :] * goes_in", "* goes_in"),
               "no split mark": ("* (1.0 - split)[:, :, None] * goes_out", "* goes_out"),
               "the mark at the node only": ("return torch.maximum(mu, torch.maximum((q * mu[:, :, None]).amax(1), (q * mu[:, None, :]).amax(2)))", "return mu"),
               "the flags read as probabilities": ("phi = torch.sigmoid(flags.to(P.dtype))", "phi = flags.to(P.dtype)"),
               "the flag columns swapped": ("_marked(phi[..., FLAG_MERGE], q, flag, s), _marked(phi[..., FLAG_SPLIT], q, flag, s)",
                                            "_marked(phi[..., FLAG_SPLIT], q, flag, s), _marked(phi[..., FLAG_MERGE], q, flag, s)"),
               "long links cut too": ("short = cand[:, 0].to(P.dtype)", "short = cand.any(1).to(P.dtype)"),
               "no predecessor test of the open end": ("x_in = q * short * (1.0 - has_in)[:, :, None] *", "x_in = q * short *"),
               "no successor test of the open end": ("x_out = q * short * (1.0 - has_out)[:, None, :] *", "x_out = q * short *"),
               "a going link without a predecessor": ("goes_in = _max_of_others(q * has_in[:, :, None], 1)", "goes_in = _max_of_others(q, 1)"),
               "a going link without a successor": ("goes_out = _max_of_others(q * has_out[:, None, :], 2)", "goes_out = _max_of_others(q, 2)"),
               "no outgoing side": ("c = 1.0 - (1.0 - x_in) * (1.0 - x_out)", "c = x_in"),
               "the outgoing side on the incoming side's result": (
                   "    x_out = q * short * (1.0 - has_out)[:, None, :] * (1.0 - split)[:, :, None] * goes_out",
                   "    q = q * (1.0 - x_in)\n    has_out = q.amax(2)\n    goes_out = _max_of_others(q * has_out[:, None, :], 2)\n"
                   "    x_out = q * short * (1.0 - has_out)[:, None, :] * (1.0 - split)[:, :, None] * goes_out"),
               "the incoming side on the outgoing side's result": (
                   "    x_in = q * short * (1.0 - has_in)[:, :, None] * (1.0 - merge)[:, None, :] * goes_in",
                   "    x_o = q * short * (1.0 - has_out)[:, None, :] * (1.0 - split)[:, :, None] * goes_out\n    q2 = q * (1.0 - x_o)\n    has_in = q2.amax(1)\n"
                   "    goes_in = _max_of_others(q2 * has_in[:, :, None], 1)\n    x_in = q2 * short * (1.0 - has_in)[:, :, None] * (1.0 - merge)[:, None, :] * goes_in"),
               "the cut mass not in none": ("none = torch.logaddexp(logp[..., K], (p - p2).sum(-1).clamp_min(1e-30).log())", "none = logp[..., K]")}
    for name, edit in mutants.items():
        try:
            must_fail(_ends_cases, _mutant(edit))
        except RuntimeError as e:
            raise AssertionError(f"the mutant '{name}' survives the hand cases") from e
    # (12) against the brute-force form on random graphs at wide settings
    rng = np.random.RandomState(9)
    K = 7
    soft = dict(ENDS_CFG, sigma=0.2, flag=0.4)
    for f in range(3):
        cand = torch.zeros(1, 2, K, K, dtype=torch.bool)
        pick = rng.rand(K, K)
        cand[0, 0] = torch.from_numpy((pick < 0.4) & ~np.eye(K, dtype=bool))
        cand[0, 1] = torch.from_numpy((pick > 0.75) & ~np.eye(K, dtype=bool))
        chord = torch.from_numpy(np.where(pick > 0.75, 12.0, 3.0).astype(np.float32))[None]
        logp = JK.wiring_logp(torch.from_numpy(rng.randn(1, 2, K, K).astype(np.float32) * 2), torch.from_numpy(rng.randn(1, 2, K).astype(np.float32)), cand)
        pn, fl = torch.from_numpy(rng.rand(1, K).astype(np.float32) * 0.8), torch.from_numpy(rng.randn(1, K, 8).astype(np.float32) * 2)
        got = JK.open_ends(logp, cand, pn, chord, fl, soft).exp()[0].numpy()
        p = (logp.exp()[0, :, :, :K] * cand[0]).numpy().astype(np.float64)
        args = (p, cand[0].numpy(), pn[0].numpy().astype(np.float64), chord[0].numpy(), torch.sigmoid(fl[0]).numpy().astype(np.float64), soft)
        want = _ends_brute(*args)
        assert np.abs(got[..., :K] - want[..., :K])[cand[0].numpy()].max() < 1e-5 and np.abs(got[..., K] - want[..., K]).max() < 1e-5, (f, np.abs(got - want).max())
        for side in ("in", "out"):                                            # each side alone moves the random graph
            assert np.abs(_ends_brute(*args, sides=(side,))[..., :K] - p).max() > 1e-3, (f, side, "the random graph exercises this side")
    # (13), (14) the read-out of the layer = the hard rule; every row a distribution, no none slot falls
    logp, cand, pn, chord, fl_r, phi = _ends_random(300, 10, seed=8)
    K = 10
    out = JK.open_ends(logp, cand, pn, chord, fl_r, ENDS_CFG).exp()
    assert torch.allclose(out.sum(-1), torch.ones(()), atol=1e-5) and bool((out[..., K] >= logp.exp()[..., K] - 1e-6).all()), "rows stay distributions, no none falls"
    P0, P1 = ((x[..., :K] * cand).sum(1).numpy() for x in (logp.exp(), out))
    kept, ch, t = pn.numpy() < ENDS_CFG["keep"], chord.numpy(), np.where(chord.numpy() > 8, ENDS_CFG["t_long"], ENDS_CFG["t_short"])
    count = {s: dict(cut=0, pred=0, mark=0, long=0, nogo=0) for s in ("merge", "split")}
    for f in range(len(P0)):
        link, cut_in, cut_out, near = _ends_rule(P0[f], kept[f], ch[f], phi[f], ENDS_CFG["flag"])
        after = (P1[f] >= t[f]) & kept[f][:, None] & kept[f][None, :]
        assert np.array_equal(after, link & ~cut_in & ~cut_out), (f, np.argwhere(after != (link & ~cut_in & ~cut_out)))
        for s, cut in (("merge", cut_in), ("split", cut_out)):
            count[s]["cut"] += int(cut.sum())
            for k, v in near[s].items():
                count[s][k] += v
    assert all(v >= 15 for c in count.values() for v in c.values()), ("the random graphs hold every case on both sides (cuts and each near miss)", count)
    n_in, n_out = count["merge"]["cut"], count["split"]["cut"]
    # (15) a finite gradient with its signs: the open end, the going link and its predecessor (logits of the wiring), the merge flag at the node
    soft = dict(ENDS_CFG, sigma=0.1)
    c5 = torch.zeros(1, 2, 5, 5, dtype=torch.bool)
    z = torch.full((1, 2, 5, 5), -3.0)
    for (i, j), v in {(0, 1): 1.4, (1, 2): 0.6, (3, 2): 0.4, (2, 4): 1.4}.items():
        c5[0, 0, i, j], z[0, 0, i, j] = True, v
    z.requires_grad_(True)
    fl = torch.full((1, 5, 8), _logit(0.01))
    fl[0, 2, JK.FLAG_MERGE] = 0.0
    fl.requires_grad_(True)
    o = JK.open_ends(JK.wiring_logp(z, torch.zeros(1, 2, 5), c5), c5, torch.zeros(1, 5), torch.full((1, 5, 5), 3.0), fl, soft)
    o.exp()[0, 0, 3, 2].backward()
    g = z.grad[0, 0]
    assert torch.isfinite(z.grad).all() and torch.isfinite(fl.grad).all() and float(g[3, 2]) != 0.0, "a finite gradient, non-zero at the open end"
    assert float(g[1, 2]) < 0 and float(g[0, 1]) < 0 and float(fl.grad[0, 2, JK.FLAG_MERGE]) > 0, ("a stronger chain cuts more, a merge flag less", g, fl.grad[0, 2])
    lr = logp.clone().requires_grad_(True)
    JK.open_ends(lr, cand, pn, chord, fl_r, ENDS_CFG)[..., :K].exp().mul(cand).sum().backward()
    assert torch.isfinite(lr.grad).all(), "a finite gradient at the table's settings"
    # (16) the flag columns are those of the token fields, whose flags_p is the sigmoid of the head's input `flags`
    assert (JK.FLAG_MERGE, JK.FLAG_SPLIT) == (QT.FI["merge"], QT.FI["split"]) == (LC.FLAGS.index("merge"), LC.FLAGS.index("split"))
    torch.manual_seed(0)
    no = {k: torch.randn(2, *s, 50, 50) for k, s in dict(pos=(2,), off=(2,), dir_raw=(2,), flags=(8,), tok=(4,)).items()}
    no.update({k: torch.randn(2, 50, 50) for k in ("e", "s", "uout", "uin")})
    tk = LC.select_tokens(no, None, 7)
    assert torch.equal(tk["flags_p"], tk["flags"].sigmoid()), "the dumps' flags_p = the sigmoid of the head's flags"
    # (17) a pair of length 0 and a frame without links
    logp0, cand0, pn0, chord0, fl0 = _ends_frame({(0, 1): 0.8, (1, 2): 0.5, (3, 2): 0.4, (2, 4): 0.8}, 5)
    chord0[0, 3, 2] = 0.0
    o0 = JK.open_ends(logp0, cand0, pn0, chord0, fl0, ENDS_CFG)
    assert torch.isfinite(o0[..., :5][cand0]).all() and float(o0.exp()[0, 0, 3, 2]) < 0.001, "a pair of length 0 is short"
    empty = torch.cat([torch.full((1, 2, 5, 5), -1e4), torch.zeros(1, 2, 5, 1)], -1).log_softmax(-1)
    oe = JK.open_ends(empty, torch.zeros(1, 2, 5, 5, dtype=torch.bool), pn0, chord0, fl0, ENDS_CFG)
    assert torch.isfinite(oe).all() and torch.allclose(oe.exp(), empty.exp()), "a frame without links stays as it is"
    # (18) the head: off = bit for bit and no new state key; the layer after close_gaps and before fork_gate; build_head; wrong settings refused
    wide = dict(sigma=0.3, flag=0.5, t_short=0.05, t_long=0.05, keep=0.9)
    gap = JK.OUTPUT_LAYERS["soft_output"]["close_gaps"]
    fork = dict(JK.OUTPUT_LAYERS["soft_output"]["fork_gate"], sigma=0.3, tau=0.3)
    heads = []
    for kw in (dict(), dict(ends=wide), dict(gap=gap, ends=wide, fork=fork)):
        torch.manual_seed(13)
        heads.append(JK.JTokenHead(**kw).eval())
    plain, ended, three = heads
    assert list(plain.state_dict()) == list(ended.state_dict()) == list(three.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), ended.state_dict().values()))
    b = JK.synthetic_batch(2, 64, seed=5)
    with torch.no_grad():
        o0, o1, o3 = plain(b), ended(b), three(b)
    pt = o0["types"].softmax(-1)
    one = JK.open_ends(o0["logp"], o0["cand"], pt[..., 0], o0["chord"], b["flags"], wide)
    assert torch.equal(o0["types"], o1["types"]) and torch.allclose(o1["logp"], one), "the head applies the layer to its wiring"
    assert (one.exp() - o0["logp"].exp()).abs().max() > 1e-3, "the head's case exercises the layer"
    g1 = JK.close_gaps(o0["logp"], o0["cand"], pt[..., 0], o0["chord"], gap)
    want = JK.fork_gate(JK.open_ends(g1, o0["cand"], pt[..., 0], o0["chord"], b["flags"], wide), o0["cand"], pt, o0["chord"], fork)
    assert torch.allclose(o3["logp"], want), "close_gaps, then open_ends, then fork_gate"
    assert LN.build_head(dict(open_ends=ENDS_CFG)).ends == ENDS_CFG and LN.build_head({}).ends is None
    assert all("open_ends" not in v for v in list(JK.OUTPUT_LAYERS.values()) + list(JK.DELIVER_LAYERS.values())), "no stored delivery changes"
    must_fail(JK.JTokenHead, ends=dict(flag=0.5))
    print(f"open_ends: an open end beside a chain is cut on either side (its mass to none), nothing else moves at a mark, a predecessor, a long open end, no "
          f"going chain, a node not kept, both sides at once; {len(mutants)} textual mutants fail; brute force, each side exercised; the read-out = the hard rule "
          f"on 300 random frames ({n_in} / {n_out} cut; near misses per side {[{k: v for k, v in c.items() if k != 'cut'} for c in count.values()]}); rows "
          f"stay distributions, no none falls; gradients; the flag columns; length 0 and an empty frame; the head's order, build_head: ok")


def test_refine_positions():
    """E424 the soft position layer: straight lanes and circular arcs are fixed points; a zig-zag shrinks; only delivered short links move nodes; the offset is
    scaled by `gain` inside the cell; padding stays; gradients reach positions and the wiring; the head writes `pos`, the dump record carries it and the
    delivered graph is written from it"""
    cfg = dict(gain=1.0, lam=1.0, sigma=0.03, t_short=0.3, keep=0.6)
    K = 8

    def chain(pos, dirv, p_link=0.9, long=False):
        p, cand = torch.zeros(1, 2, K, K), torch.zeros(1, 2, K, K, dtype=torch.bool)
        for i in range(K - 2):
            p[0, int(long), i, i + 1], cand[0, int(long), i, i + 1] = p_link, True
        logp = torch.cat([p.clamp_min(1e-30).log(), (1 - p.sum(-1, keepdim=True)).clamp_min(1e-30).log()], -1)
        valid = torch.arange(K)[None] < K - 1
        return JK.refine_positions(pos[None], dirv[None], valid, logp, cand, torch.zeros(1, K), cfg)[0]

    x = torch.arange(K, dtype=torch.float32) * 2.0 - 7.3
    straight, up = torch.stack([torch.full((K,), 0.4), x], -1), torch.tensor([[0.0, 1.0]]).expand(K, 2)
    assert (chain(straight, up) - straight).abs().max() < 1e-5, "a straight lane stays"
    th = torch.arange(K, dtype=torch.float32) * 0.15
    arc, tan = 15.0 * torch.stack([th.cos(), th.sin()], -1), torch.stack([-th.sin(), th.cos()], -1)
    assert (chain(arc, tan) - arc).abs().max() < 1e-4, ("a circular arc stays", (chain(arc, tan) - arc).abs().max())
    zig = straight.clone()
    zig[:, 0] += 0.3 * (-1.0) ** torch.arange(K)
    out = chain(zig, up)
    amp = lambda q: float((q[1:K - 2, 0] - 0.4).abs().mean())  # noqa: E731
    assert amp(out) < 0.4 * amp(zig) and (out[:, 1] - zig[:, 1]).abs().max() < 1e-5 and torch.equal(out[K - 1], zig[K - 1]), ("a zig-zag shrinks sideways; the padding token stays", amp(zig), amp(out))
    assert (chain(zig, up, p_link=0.01) - zig).abs().max() < 1e-4 and (chain(zig, up, long=True) - zig).abs().max() < 1e-6, "an undelivered or a long link moves nothing"
    node = torch.tensor([[1.4, 1.0], [-0.2, 3.9]])                            # offsets (0.4, 0) in the cell [0, 2) x [0, 2) and (-1.2 + 1, ..) in its cell
    none = torch.zeros(1, 2, 2, 2, dtype=torch.bool)
    lp = torch.cat([torch.full((1, 2, 2, 2), -69.0), torch.zeros(1, 2, 2, 1)], -1)
    got = JK.refine_positions(node[None], up[None, :2], torch.ones(1, 2, dtype=torch.bool), lp, none, torch.zeros(1, 2), dict(cfg, gain=3.0))[0]
    centre = torch.tensor([[1.0, 1.0], [-1.0, 3.0]])
    assert torch.allclose(got, centre + (3.0 * (node - centre)).clamp(-1, 1), atol=1e-5) and torch.allclose(got[0], torch.tensor([2.0, 1.0]), atol=1e-5), ("the offset is scaled and stays inside the cell", got)
    pos = (zig[None] + 0.0).requires_grad_(True)
    p, cand = torch.zeros(1, 2, K, K), torch.zeros(1, 2, K, K, dtype=torch.bool)
    for i in range(K - 2):
        p[0, 0, i, i + 1], cand[0, 0, i, i + 1] = 0.31, True
    logp = torch.cat([p.clamp_min(1e-30).log(), (1 - p.sum(-1, keepdim=True)).clamp_min(1e-30).log()], -1).requires_grad_(True)
    JK.refine_positions(pos, up[None], torch.ones(1, K, dtype=torch.bool), logp, cand, torch.zeros(1, K), cfg)[..., 0].square().sum().backward()
    assert float(pos.grad.abs().sum()) > 0 and float(logp.grad.abs().sum()) > 0, "gradients reach positions and wiring"
    torch.manual_seed(13)
    plain = JK.JTokenHead().eval()
    torch.manual_seed(13)
    moved = JK.JTokenHead(refine=dict(cfg, gain=1.2)).eval()
    b = JK.synthetic_batch(2, 64, seed=5)
    with torch.no_grad():
        o0, o1 = plain(b), moved(b)
    assert torch.equal(o0["logp"], o1["logp"]) and "pos" not in o0 and o1["pos"].shape == b["pos"].shape and torch.isfinite(o1["pos"]).all() and (o1["pos"] - b["pos"])[b["valid"]].abs().max() > 1e-3
    assert torch.equal(o1["pos"][~b["valid"]], b["pos"][~b["valid"]])
    cell = lambda q: (((q[:, 0] + 50) // 2) * 50 + (q[:, 1] + 50) // 2).astype(np.int64)  # noqa: E731
    toks = [dict(pos=b["pos"][i].numpy(), dirv=b["dirv"][i].numpy(), e_p=b["e"][i].numpy(), flags_p=b["flags"][i].numpy(), s_p=b["s"][i].numpy(),
                 cell=cell(b["pos"][i].numpy()), valid=b["valid"][i].numpy()) for i in range(2)]
    recs = RO.batch_dump(o1, dict(token=["a", "b"], row=[0, 1], tokens_np=toks))
    graph = RO.graph(toks[0], recs[0], toks[0]["valid"], RO.Decode(link_thr=0.05, keep_thr=0.99, none_gate=False))
    want = np.asarray(recs[0]["pos"], float)[toks[0]["valid"] & (recs[0]["pnone"] < np.float32(0.99))]
    assert len(want) and np.array_equal(graph["nodes"]["pos"], want), "the delivered graph is written from the refined positions"
    assert "pos" not in RO.batch_dump(o0, dict(token=["a", "b"], row=[0, 1], tokens_np=toks))[0], "a head without the layer writes the records of before"
    assert LN.build_head(dict(refine_positions=cfg)).refine == cfg and LN.build_head({}).refine is None
    must_fail(JK.JTokenHead, refine=dict(gain=1.2))
    print("refine_positions: straight lanes and arcs stay, a zig-zag shrinks, only delivered short links move nodes, the offset scaled inside its cell, "
          "gradients, head / dump / graph carry the refined positions: ok")


def test_wiring_logp():
    out, _, _ = _hand()
    lp = JK.wiring_logp(out["z"].detach(), out["zn"].detach(), out["cand"])
    p = lp.exp()
    assert float((p.sum(-1) - 1).abs().max()) < 1e-6, "a source must sum to 1 over the candidates + none"
    assert float(p[..., :5][~out["cand"]].max()) == 0.0, "probability outside the gate"
    assert float(p[0, 0, 2, 5]) == 1.0 and float(p[0, 1, 4, 5]) == 1.0 and float(p[1, 0, 4, 5]) == 1.0, "a source without a candidate (also a padded one) has p(none) = 1"
    assert abs(float(p[0, 0, 1, 2]) - math.exp(float(out["z"][0, 0, 1, 2]) - lse(float(out["z"][0, 0, 1, 2]), float(out["zn"][0, 0, 1])))) < 1e-6
    bad = JK.wiring_logp(out["z"].detach(), out["zn"].detach(), torch.ones_like(out["cand"])).exp()
    must_fail(holds, float(bad[..., :5][~out["cand"]].max()) == 0.0)                                         # the mutant (no gate) puts probability outside it
    print("wiring_logp: sums to 1 over {candidates} + none, exactly 0 outside the gate, p(none) = 1 without a candidate; the ungated mutant leaks: ok")


# ------------------------------------------------------------------------------------------------------------------------------ decode
def _decode_out(p_none4):
    """6 tokens (5 is padding), short candidates 0->1 0->2 1->2 1->3 1->4 2->3 3->4 4->5 5->3, long 0->4: the per-source probabilities of `test_decode`; token 4
    has p_none = p_none4. The padded token 5 is given probability mass as a source and as a destination (and a p_none of 0.1) on purpose: the decode must still
    never link it"""
    K = 6
    cand = torch.zeros(1, 2, K, K, dtype=torch.bool)
    P = torch.zeros(1, 2, K, K + 1)
    P[..., K] = 1.0
    for c, i, row in ((0, 0, {1: .36, 2: .34}), (0, 1, {2: .27, 3: .26, 4: .25}), (0, 2, {3: .31}), (0, 3, {4: .55}), (0, 4, {5: .9}), (0, 5, {3: .9}),
                      (1, 0, {4: .6})):
        for j, v in row.items():
            cand[0, c, i, j], P[0, c, i, j] = True, v
        P[0, c, i, K] = 1.0 - sum(row.values())
    chord = torch.where(cand[0, 1].any(-1)[:, None] & cand[0, 1], 12.0, 3.0)[None]
    pt = torch.zeros(1, K, 7)
    pn = torch.tensor([0.1, 0.1, 0.1, 0.2, p_none4, 0.1])
    pt[0, :, 0], pt[0, :, 1] = pn, 1 - pn
    valid = torch.tensor([[True] * 5 + [False]])
    return dict(logp=P.clamp_min(1e-9).log(), cand=cand, chord=chord, valid=valid, types=pt.clamp_min(1e-9).log(), types1=pt.clamp_min(1e-9).log())


def _pairs(d, key="link"):
    return sorted((int(i), int(j)) for i, j in d[key][0].nonzero().tolist())


def test_decode():
    a, bk = _decode_out(0.49), _decode_out(0.5)
    rec = lambda o, **k: _pairs(JK.decode(o, **k))  # noqa: E731
    # 0 -> 1 (.36) and 0 -> 2 (.34): both kept (a fork source), >= 0.3 and above p_none .30; source 1: .27 / .26 / .25 against p_none .22: all below 0.3; 2 -> 3
    # (.31): >= 0.3 but p_none .69 wins; 3 -> 4 (.55); long 0 -> 4 (.6); 4 -> 5 (.9) ends in the padded token and 5 -> 3 (.9) starts in it: never a link
    exp = [(0, 1), (0, 2), (0, 4), (3, 4)]
    assert rec(a) == exp and _pairs(JK.decode(a), "long") == [(0, 4)]
    assert rec(bk) == [(0, 1), (0, 2)], "a link into a node with p_none >= 0.5 must be dropped (p_none 0.49 keeps it)"
    assert rec(a, thr=0.35) == [(0, 1), (0, 4), (3, 4)] and rec(a, thr=0.2) == sorted(exp + [(1, 2), (1, 3), (1, 4)]), "the threshold (the 0.2 mutant also keeps source 1; 2 -> 3 stays out: p_none wins)"
    open_ = dict(a, valid=torch.ones_like(a["valid"]))                                                         # mutant: no valid mask
    assert rec(open_) == sorted(exp + [(4, 5), (5, 3)])
    for mut in (rec(a, thr=0.2), rec(bk), rec(open_)):
        # each mutant (threshold, kept ends, no valid mask) differs from the record
        must_fail(holds, mut == exp)
    pr = JK.probs(a)
    assert abs(float(pr["p"][0, 0, 2]) - 0.34) < 1e-6 and abs(float(pr["pnone"][0, 0, 2]) - 0.30) < 1e-6 and bool(pr["keep"][0, 4]) and not bool(pr["keep"][0, 5]) and not bool(JK.probs(bk)["keep"][0, 4])
    print("decode: p >= 0.3 and p >= p(none), both ends kept (p_none < 0.5, 0.5 itself dropped), forks keep both branches, a padded source / destination never "
          "forms a link; "
          "mutants (thr 0.2, no end rule, no valid mask) differ: ok")


# ------------------------------------------------------------------------------------------------------------------------------ the head
def _batch(B=3, K=48, seed=0):
    return JK.synthetic_batch(B, K, seed)


def test_head():
    torch.manual_seed(0)
    b = _batch()
    m = JK.JTokenHead()
    m.set_step(JK.SWITCH + 5)                                                # the learned key weights: every parameter is on the path
    out = m(b)
    B, K = b["pos"].shape[:2]
    assert out["logp"].shape == (B, 2, K, K + 1) and out["scale"].shape == (B, K, K, 2) and out["types"].shape == (B, K, 7) and out["types1"].shape == (B, K, 7)
    pr = JK.probs(out)
    assert float((out["logp"].exp().sum(-1) - 1).abs().max()) < 1e-5
    _, al = JT.pair_geometry(b["pos"], b["dirv"], b["valid"], e=b["e"].sigmoid())
    cd = torch.cdist(b["pos"].double(), b["pos"].double()).float()          # an independent chord length (the head reads it from the pair features)
    # tokens 4 apart on a lane are exactly 8 m: the class of such a pair is a float tie (the head reads L / 20 * 20)
    off = (cd - JK.SHORT).abs() > 1e-4
    assert torch.equal(out["cand"][:, 0][off], (al & (cd <= JK.SHORT))[off]) and torch.equal(out["cand"][:, 1][off], (al & (cd > JK.SHORT))[off]), "the chord classes of the candidates are <= 8 m / > 8 m of the token distance"
    assert float((out["chord"][al] - cd[al]).abs().max()) < 1e-3 and bool((out["cand"][:, 1]).any()) and bool((out["cand"][:, 0]).any()), "the chord of the head is the token distance"
    assert float((pr["p"] * ~al).abs().max()) == 0.0, "the candidates are the allowed gate of `jtok.pair_geometry`"
    nv = ~b["valid"]
    assert float(pr["p"][nv[:, :, None].expand_as(al)].abs().max()) == 0.0 and float(pr["p"][nv[:, None, :].expand_as(al)].abs().max()) == 0.0, "padding is a key or a source"
    assert float((out["logp"].exp()[..., -1][nv[:, None, :].expand(-1, 2, -1)] - 1).abs().max()) < 1e-6, "a padding source has p(none) = 1"
    loss, info = LJK.jtoken_loss(out, b)
    loss.backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert not dead, f"no gradient: {dead}"
    # a head is a function of the SET: permuting the tokens permutes the outputs; padding tokens do not reach the valid ones
    m.eval()
    perm = torch.randperm(K)
    with torch.no_grad():
        o1 = m(b)
        o2 = m({k: (v[:, perm] if v.dim() >= 2 and v.shape[1] == K else v) for k, v in b.items() if k in JK.INPUTS})
        assert float((o2["logp"][..., :K] - o1["logp"][..., :K][:, :, perm][:, :, :, perm]).abs().max()) < 1e-4 and float((o2["types"] - o1["types"][:, perm]).abs().max()) < 1e-4, "the token order reaches the outputs"
        junk = {k: (torch.randn_like(v) * 5 if v.is_floating_point() and k != "valid" else v) for k, v in b.items() if k in JK.INPUTS}
        for k, v in junk.items():
            if k != "valid":
                junk[k] = torch.where(b["valid"].view(*b["valid"].shape, *[1] * (v.dim() - 2)), b[k], v)
        o3 = m(junk)
        vv = b["valid"]
        pad_ok = lambda o: float((o["logp"][..., :K][vv[:, None, :, None].expand(-1, 2, -1, K)] - o1["logp"][..., :K][vv[:, None, :, None].expand(-1, 2, -1, K)]).abs().max()) < 1e-4 and \
            float((o["types"][vv] - o1["types"][vv]).abs().max()) < 1e-4  # noqa: E731
        assert pad_ok(o3), "a padding token changes the outputs of the valid tokens"
        o_open = m(dict(junk, valid=torch.ones_like(vv)))
        must_fail(holds, pad_ok(o_open))                                                                    # mutant: the padding mask off
    print(f"head: shapes, probabilities sum to 1, the candidates are the allowed gate split by an independent token distance (padding neither key nor source), gradient reaches every parameter, order and padding "
          f"leave the valid outputs alone (padding mutant fails): ok; parameters {JK.count_params(m)} ({JK.count_params(m) / 1e6:.3f} M)")


def test_key_bias():
    """what it proves: (1) after the switch the head's own p_none read after layer 1 AND after the last layer receives gradient from a loss on the links only
    (type CE off), i.e. through the key bias of layers 2, 3 and the wiring layer; before the switch it receives none (the keys use sigmoid(e)); patching SWITCH
    to 0 (a head that is always in the learned mode) breaks the second half. (2) The Python mirror of the step follows load_state_dict. (3) no gradient reaches
    any cached input (e, e_raw, flags, tok, ...): B' is frozen and the hard top-K is cut"""
    torch.manual_seed(0)
    b = _batch(2)

    def grads(step):
        m = JK.JTokenHead()
        m.set_step(step)
        reads = []

        def tap(mod, inp, o):                                                # keeps the gradient of each reading of the type Linear (layer 1, last layer)
            o.retain_grad()
            reads.append(o)
        m.types.register_forward_hook(tap)
        out = m(b)
        LJK.jtoken_loss(out, b, type_w=0.0, scale_w=0.0)[0].backward()
        return [float(r.grad.abs().sum()) if r.grad is not None else 0.0 for r in reads], m

    def before_switch_is_silent():
        (z1, z3), m0 = grads(0)
        assert z1 == 0.0 and z3 == 0.0 and (m0.types.weight.grad is None or float(m0.types.weight.grad.abs().sum()) == 0.0), "before the switch the links must not reach the type head"

    (g1, g3), m = grads(JK.SWITCH + 1)
    assert g1 > 0 and g3 > 0, (g1, g3)
    assert float(m.types.weight.grad.abs().sum()) > 0
    before_switch_is_silent()
    must_fail(patched, JK, "SWITCH", 0, before_switch_is_silent)                                            # mutant: always in the learned mode
    m_on = JK.JTokenHead().eval()
    m_on.set_step(JK.SWITCH + 1)
    m_load = JK.JTokenHead().eval()
    m_load.load_state_dict(m_on.state_dict())
    m_off = JK.JTokenHead().eval()
    m_off.load_state_dict(m_on.state_dict())
    m_off.set_step(0)
    with torch.no_grad():
        assert m_load._step_py == JK.SWITCH + 1 and torch.equal(m_load(b)["logp"], m_on(b)["logp"]) and not torch.equal(m_off(b)["logp"], m_on(b)["logp"]), "the step mirror does not follow load_state_dict"
    live = {k: (v.clone().requires_grad_(True) if v.is_floating_point() else v) for k, v in b.items()}
    m1 = JK.JTokenHead()
    m1.set_step(JK.SWITCH + 1)
    LJK.jtoken_loss(m1(live), live)[0].backward()
    assert all(live[k].grad is None for k in JK.INPUTS if live[k].is_floating_point()), "a gradient reached a cached input"

    def inputs_cut():                                                        # mutant: the graph is not cut at the inputs
        live2 = {k: (v.clone().requires_grad_(True) if v.is_floating_point() else v) for k, v in b.items()}
        LJK.jtoken_loss(m1(live2), live2)[0].backward()
        return all(live2[k].grad is None for k in JK.INPUTS if live2[k].is_floating_point())
    must_fail(holds, patched(JK, "_const", lambda t: t, inputs_cut))
    print(f"key_bias: after the switch a links-only loss moves the head's own type reading (layer 1 grad {g1:.2e}, last layer {g3:.2e}), before it not (SWITCH = 0 mutant fails); the step mirror follows "
          f"load_state_dict; no gradient into the cached inputs (cut mutant fails): ok")


def test_writer_free():
    b = _batch(2)
    m = JK.JTokenHead().eval()

    class NoGT(dict):
        def __getitem__(self, k):
            if k in JK.GT_KEYS or k.startswith("gt_"):
                raise KeyError(f"the forward read the GT key {k}")
            return super().__getitem__(k)

    clean = {k: v for k, v in b.items() if k in JK.INPUTS}
    with torch.no_grad():
        o_min = m(NoGT(clean))
        poison = dict(b, y=torch.full_like(b["y"], 1), ylong=~b["ylong"], yscale=torch.full_like(b["yscale"], 7.0), ytype=torch.full_like(b["ytype"], 3),
                      gt_out=torch.ones(2))
        assert torch.equal(m(NoGT(poison))["logp"], o_min["logp"]) and torch.equal(m(poison)["types"], o_min["types"]), "the forward depends on a GT key"

        def leaky(bb):                                                       # mutant: a forward that reads a GT key
            return m(bb)["types"] + bb["y"].float().sum()
        try:
            leaky(NoGT(clean))
        except KeyError:
            pass
        else:
            raise RuntimeError("the mutant read a GT key without being caught")
        assert not torch.equal(leaky(poison), m(clean)["types"])
    print("writer_free: the forward runs on a batch without y / ylong / yscale / ytype / gt_* and ignores them when present; a forward that reads one "
          "is caught: ok")


def test_overfit():
    for step0 in (0, JK.SWITCH):                                             # the input key weights, then the head's own
        torch.manual_seed(0)
        b = _batch(8, 48, seed=3)
        m = JK.JTokenHead()
        m.set_step(step0)
        opt = torch.optim.Adam(m.parameters(), lr=2e-3)
        first, n = None, 0
        for n in range(1, 301):
            loss, info = LJK.jtoken_loss(m(b), b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = float(loss) if first is None else first
            if float(loss) < 0.25 * first and n >= 100:
                break
        m.eval()
        with torch.no_grad():
            out = m(b)
            last = LJK.jtoken_loss(out, b)[0]
            dec = JK.decode(out)
        link, y = dec["link"], b["y"] > 0
        has = y.any(-1) & b["valid"]
        recall = float((link & y).any(-1)[has].float().mean())
        prec = float((link & y).sum() / link.sum().clamp_min(1))
        transposed = int((link & y.transpose(1, 2)).sum())
        assert float(last) < 0.5 * first, (step0, first, float(last))
        assert recall > 0.85 and prec > 0.85 and transposed == 0, (recall, prec, transposed)
        print(f"overfit (key weights {'own' if step0 else 'input'}): loss {first:.3f} -> {float(last):.3f} ({float(last) / first:.2f} x) in {n} steps on 8 frames; decode of record: source recall {recall:.3f}, link precision {prec:.3f}, "
              f"hits against the transposed GT {transposed}")


def test_trainer():
    kw = dict(smoke_k=48)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as runs:
        argv = ["--name", "t_s0", "--seed", "0", "--smoke", "--bs", "2"]
        must_fail(JKT.main, argv[:4], runs=runs)                                                              # no GPU, no smoke: refused
        calls = [0]
        real = LJK.jtoken_loss

        def dying(out, batch, **k):                                          # a kill at the 12th step (the checkpoint of step 10 exists)
            calls[0] += 1
            if calls[0] == 12:
                raise KeyboardInterrupt("kill")
            return real(out, batch, **k)
        LJK.jtoken_loss = dying
        try:
            try:
                JKT.train(JKT.parse_args(argv), runs=runs, ckpt_every=5, **kw)
            except KeyboardInterrupt:
                pass
            else:
                raise RuntimeError("the kill did not happen")
        finally:
            LJK.jtoken_loss = real
        rd = os.path.join(runs, "t_s0")
        assert os.path.exists(os.path.join(rd, "ckpt.pt")) and not os.path.exists(os.path.join(rd, ".done"))
        JKT.train(JKT.parse_args(argv), runs=runs, ckpt_every=5, **kw)
        log = open(os.path.join(rd, "train.log"), encoding="utf-8").read()
        assert "resumed from" in log and "at step 10" in log and all(os.path.exists(os.path.join(rd, f)) for f in (".done", "model.pt", "ckpt.pt", "config.json", "log.jsonl", "train.log")), log[-600:]
        m, args = LN.load_head("t_s0", "cpu", runs)
        assert (args["seed"], args["steps"], args["bs"]) == (0, 20, 2) and int(m.step) == 20 and m._step_py == 20, "the step buffer of the head must follow the run through the kill and the resume"
        rows = [json.loads(r) for r in open(os.path.join(rd, "log.jsonl"))]
        assert all(k in rows[-1] for k in ("nll_s", "nll_l", "ce1", "ce3", "gpu_gb")), rows[-1]
        for other in (["--lr", "5e-4"], ["--ident", "e273_p"], ["--none-weight", "0.5"]):
            must_fail(JKT.train, JKT.parse_args(argv + other), runs=runs, ckpt_every=5, **kw)                # another recipe in the same folder
        assert "t_s0" in argv
        # --smoke must not read the loader: a module without one stands in its place
        with loader_as(types.SimpleNamespace()):
            JKT.train(JKT.parse_args(["t_noload" if x == "t_s0" else x for x in argv]), runs=runs, ckpt_every=5, **kw)
        # a non-smoke run through a fake loader that returns (None, batches) like `lane_ptok_data.loader`
        seen = {}

        def fake_loader(split, seed, bs, workers, **k):
            seen.update(split=split, seed=seed, bs=bs, workers=workers, **k)
            return None, [JK.synthetic_batch(bs, 48, seed=s) for s in range(3)]
        with loader_as(types.SimpleNamespace(loader=fake_loader)):
            JKT.train(JKT.parse_args(["--name", "t_real", "--seed", "1", "--steps", "6", "--bs", "2", "--workers", "0", "--ident", "e273_p"]), runs=runs,
                      ckpt_every=3)
        assert seen == dict(split="train", seed=1, bs=2, workers=0, ident="e273_p"), seen
        m2, a2 = LN.load_head("t_real", "cpu", runs)
        assert a2["steps"] == 6 and a2["ident"] == "e273_p" and m2._step_py == 6 and os.path.exists(os.path.join(runs, "t_real", ".done"))
        seen.clear()
        with loader_as(types.SimpleNamespace(loader=fake_loader)):
            JKT.train(JKT.parse_args(["--name", "t_def", "--steps", "2", "--bs", "2", "--workers", "0"]), runs=runs, ckpt_every=3)
        # the default: the one cache of the lane head of the seed
        assert seen == dict(split="train", seed=0, bs=2, workers=0, ident="e292_a"), seen
    print("trainer: smoke on synthetic batches (20 steps, kill at 12, resume from the checkpoint of step 10, the step buffer = 20), run-directory files, loss "
          "parts logged, another recipe (lr / ident / none weight) refused, "
          "no loader import; a non-smoke run through a fake loader (ident passed, (None, batches) unpacked): ok")


def test_arch_options():
    # defaults = the head of the first build, bit for bit
    dflt = JKT.parse_args(["--name", "x", "--none-weight", "1.0"])
    torch.manual_seed(0)
    new = LN.build_head(vars(dflt))
    torch.manual_seed(0)
    old = JK.JTokenHead()
    torch.manual_seed(0)
    expl = JK.JTokenHead(live_inputs=False)                                                                 # the constructor argument at its default
    for h in (new, expl):
        assert list(h.state_dict()) == list(old.state_dict()) and all(torch.equal(v, old.state_dict()[k]) for k, v in h.state_dict().items()), "default options must build the old head"
    assert JK.count_params(new) == 127131 and LN.build_head({}).state_dict().keys() == old.state_dict().keys(), "an old run's args (no options) mean the defaults"
    # 20 synthetic steps with the defaults reproduce what the committed code did (recorded from the committed code before the changes, 2 threads: seed 0, bs 2,
    # K 48). THESE CONSTANTS HOLD IN THIS TEST'S PROCESS ONLY (this file sets 2 threads; a fresh process with another thread count / BLAS order gives 2.8011269
    # for the same run): the portable check is the same-process one below (defaults against the explicit default arguments)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as runs:
        JKT.train(JKT.parse_args(["--name", "r", "--seed", "0", "--smoke", "--bs", "2", "--workers", "0"]), runs, 500, 48)
        row = [json.loads(r) for r in open(os.path.join(runs, "r", "log.jsonl"))][-1]
        sd = torch.load(os.path.join(runs, "r", "model.pt"), map_location="cpu", weights_only=False)["state"]
        tot = sum(float(v.double().abs().sum()) for v in sd.values() if v.dtype.is_floating_point)
        assert abs(row["total"] - 2.8015905141830446) < 1e-12 and abs(row["nll_s"] - 1.288527250289917) < 1e-12 and abs(tot / 8250.530362168049 - 1) < 1e-14, (row["total"], tot)
        JKT.train(JKT.parse_args(["--name", "r2", "--seed", "0", "--smoke", "--bs", "2", "--workers", "0", "--none-weight", "1.0"]), runs, 500, 48)
        rows2 = [json.loads(r) for r in open(os.path.join(runs, "r2", "log.jsonl"))]
        sd2 = torch.load(os.path.join(runs, "r2", "model.pt"), map_location="cpu", weights_only=False)["state"]
        assert [r["total"] for r in rows2] == [json.loads(r)["total"] for r in open(os.path.join(runs, "r", "log.jsonl"))] and list(sd2) == list(sd) and all(torch.equal(v, sd[k]) for k, v in sd2.items()), "explicit default arguments = the defaults, same process, bit for bit"
        assert LN.arch({}) == (64, 4, 3, 128), "the champion's architecture"
        os.makedirs(os.path.join(runs, "old"))
        # a config of before the options
        json.dump(dict(design="jtoken", args=dict(seed=0, cache=None, ident="e292_a", K=None, bs=2, steps=20, lr=1e-3)),
                  open(os.path.join(runs, "old", "config.json"), "w"))
        a_old = vars(JKT.parse_args(["--name", "old", "--bs", "2", "--steps", "20"]))
        JKT.check_start(a_old, os.path.join(runs, "old"))
        must_fail(JKT.check_start, dict(a_old, none_weight=0.5), os.path.join(runs, "old"))
        # `check_removed`: a stored run's removed options at their off value resume and load as before, another value is refused by name
        ck = torch.load(os.path.join(runs, "r", "model.pt"), map_location="cpu", weights_only=False)
        bad = dict(prior="rule", teacher="rule", init="runs/x/model.pt", token_drop=0.1, none_weight_near=0.73, d=96, heads=2, layers=4, ffn=512,
                   pos_loss="max", distill_from="runs/a,runs/b", distill_weight=0.5, distill_sha256=["0"], noise_pos=0.2, noise_e=0.5, cache="runs/k384", K=384,
                   rounds=2, wire_weight=0.5, msg="uniform", pos_head=True, curve_w=0.5, node_w=0.5, min_e=0.2, pix=48, token_snap=dict(sigma=1.0))
        off = {k: v for options in LN.REMOVED.values() for k, v in options.items()}
        tag = {k: t for t, options in LN.REMOVED.items() for k in options}
        assert set(bad) == set(off) and set(tag.values()) == {"v1", "archive/jtoken-before-simplify-2026-11-17", "archive/e399-thinning-2026-11-28", "lane_center/E436"} and tag["rounds"] == "v1", "a refusal test for every removed option"
        for name, extra in [("o_dflt", off)] + [(f"o_{k}", {k: v}) for k, v in bad.items()]:
            os.makedirs(os.path.join(runs, name))
            json.dump(dict(design="jtoken", args=dict(ck["args"], **extra)), open(os.path.join(runs, name, "config.json"), "w"))
            torch.save(dict(ck, args=dict(ck["args"], **extra)), os.path.join(runs, name, "model.pt"))
            if name == "o_dflt":
                JKT.check_start(dict(ck["args"], name=name), os.path.join(runs, name))
                assert all(torch.equal(v, sd[k]) for k, v in LN.load_head(name, "cpu", runs)[0].state_dict().items())
                continue
            for fn in (lambda: JKT.check_start(dict(ck["args"], name=name), os.path.join(runs, name)), lambda: LN.load_head(name, "cpu", runs)):
                try:
                    fn()
                except AssertionError as e:
                    (k,) = extra
                    # the message names the option and the tag that keeps its code
                    assert f"'{k}'" in str(e) and f"the tag {tag[k]} keeps them" in str(e), e
                else:
                    raise RuntimeError(f"a run with the removed option {extra} was accepted")
    print("arch_options: defaults = the old head (127131 parameters, 20 smoke steps reproduce the recorded loss 2.8015905 and the weights, also with "
          "--none-weight 1), the architecture is the constant (64, 4, 3, 128); "
          f"an old config resumes with the defaults and another recipe is refused; a stored run's removed options ({', '.join(off)}) at their off value resume and load, another value is refused with its name and tag: ok")


# ------------------------------------------------------------------------------------------------------------------------------ the head seed, the live inputs
# (S4)
def _cache_batch(n=3):
    """the first n VAL frames of the predicted-node cache of B' seed 0, or None when it is not there"""
    from lane_center.net.prep import lane_ptok_data as LP
    try:
        ds = LP.PTokData("val", 0, "e292_a")
    except (AssertionError, FileNotFoundError) as e:
        if isinstance(e, AssertionError) and "finished caches match" not in str(e):
            raise
        return None
    return LP.collate([ds[i] for i in range(n)])


def _mutant(*edits, double=False, of=JK):
    """jtoken.py (of=JKT: jtoken_train.py) with each (old, new) text replaced (old found exactly once), loaded in this process as its own module: a textual
    mutant; double: then every `.float()` becomes `.double()` (the float64 copy of `_live_fd_ok`)"""
    src = merged(of.__file__)                                                    # jtoken: with its losses (D152)
    for old, new in edits:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    if double:
        src = src.replace(".float()", ".double()")
    mod = types.ModuleType(of.__name__ + "_mutant")
    mod.__file__ = of.__file__
    exec(compile(src, of.__file__, "exec"), mod.__dict__)
    return mod


def _live_ok(mod, before):
    """S4 (E372) `live_inputs` of `mod.JTokenHead` (jtoken itself or a textual mutant): a synthetic batch, the head after the switch (the champion's state), the
    champion's loss (none weight 0.25), the float INPUTS as leaves with requires_grad. `before` = the module with the forward's input line of before (`_const`
    on every input). The default = before bit for bit (every output, every parameter gradient), no gradient into an input; live_inputs=True: the same outputs
    and parameter gradients, a nonzero gradient on every float input -> {input: the sum of |grad|} of the live head"""
    b = _batch(2)

    def run(m_mod, **kw):
        torch.manual_seed(0)
        m = m_mod.JTokenHead(**kw)
        m.set_step(JK.SWITCH + 1)
        x = {k: (v.clone().requires_grad_(True) if v.is_floating_point() else v) for k, v in b.items()}
        out = m(x)
        m_mod.jtoken_loss(out, x, none_weight=0.25)[0].backward()
        return out, {n: p.grad for n, p in m.named_parameters()}, {k: x[k].grad for k in JK.INPUTS if x[k].is_floating_point()}
    ref, dflt, live = run(before), run(mod), run(mod, live_inputs=True)
    same = lambda r: set(r[0]) == set(ref[0]) and all(torch.equal(ref[0][k], r[0][k]) for k in ref[0]) and all(torch.equal(g, r[1][n]) for n, g in ref[1].items())  # noqa: E731
    assert same(dflt) and all(g is None for g in dflt[2].values()), "the default is not the head of before (outputs, parameter gradients), or a gradient reached an input"
    assert same(live) and all(g is not None and float(g.abs().sum()) > 0 for g in live[2].values()), {k: None if g is None else float(g.abs().sum()) for k, g in live[2].items()}
    return {k: float(g.abs().sum()) for k, g in live[2].items()}


# `_live_fd_ok`: the step of the central difference, the tolerance relative to the analytic directional derivative
FD_H, FD_TOL = 1e-6, 1e-4


def _live_fd_ok(mod):
    """the FULL live gradient of `mod` (the float64 copy of jtoken, `_mutant(..., double=True)`, or a mutant of it): a synthetic batch of 2 frames x 64 tokens
    with the valid positions jittered by about 1 cm (the synthetic lanes have pairs at exactly 8.0 m = SHORT, where the class flips with rounding, and
    duplicates exactly beside their token), the live head at step 0 and after the switch, the champion's loss; per float input a central difference with h =
    FD_H along a random direction on the valid tokens against the analytic directional derivative (|fd - an| <= FD_TOL |an|: a zero analytic derivative fails
    too) -> the largest relative error"""
    b = {k: (v.double() if v.is_floating_point() else v) for k, v in JK.synthetic_batch(2, 64, seed=0).items()}
    gen, vm = torch.Generator().manual_seed(7), b["valid"].double()
    b["pos"] = b["pos"] + 0.01 * torch.randn(b["pos"].shape, generator=gen, dtype=torch.float64) * vm[..., None]
    keys, worst = [k for k in JK.INPUTS if b[k].is_floating_point()], 0.0
    for step in (0, JK.SWITCH + 1):
        torch.manual_seed(0)
        m = mod.JTokenHead(live_inputs=True).to(torch.float64).eval()      # eval: the step counter stays where it is set
        m.set_step(step)
        loss = lambda bb: mod.jtoken_loss(m(bb), bb, none_weight=0.25)[0]  # noqa: E731
        x = dict(b, **{k: b[k].clone().requires_grad_(True) for k in keys})
        loss(x).backward()
        for k in keys:
            v = torch.randn(b[k].shape, generator=gen, dtype=torch.float64) * vm.view(*vm.shape, *[1] * (b[k].dim() - 2))
            with torch.no_grad():
                fd = float(loss(dict(b, **{k: b[k] + FD_H * v})) - loss(dict(b, **{k: b[k] - FD_H * v}))) / (2 * FD_H)
            an = float((x[k].grad * v).sum())
            assert abs(fd - an) <= FD_TOL * abs(an), (step, k, fd, an)
            worst = max(worst, abs(fd - an) / abs(an))
    return worst


def test_live_inputs():
    """S4 (E372) `JTokenHead(live_inputs=)`: `_live_ok` on jtoken and three textual mutants (the detach kept under live_inputs, the option ignored, the detach
    dropped under the default); `_live_fd_ok` (the full gradient of every float input, float64 finite differences) on jtoken and two textual mutants (the
    geometry path cut, the key weight of layers 2 - 3 cut before the switch); `build_head` reads it from a run's args (absent = False, also through
    `load_model`); `arch` and the state keys do not hold it"""
    line = "b = {k: batch[k] if self.live_inputs else _const(batch[k]) for k in INPUTS}"
    before = _mutant((line, "b = {k: _const(batch[k]) for k in INPUTS}"))
    g = _live_ok(JK, before)
    mutants = {"the detach kept under live_inputs": [("batch[k] if self.live_inputs", "batch[k].detach() if self.live_inputs")],
               "the option ignored": [("self.live_inputs = live_inputs", "self.live_inputs = False")],
               "the detach dropped under the default": [("else _const(batch[k])", "else batch[k]")]}
    for edits in mutants.values():
        must_fail(_live_ok, _mutant(*edits), before)
    fd = _live_fd_ok(_mutant(double=True))
    fd_mutants = {"the geometry path cut": [("JT.pair_geometry(pos, dirv, valid, e=w_in)",
                                             "JT.pair_geometry(pos.detach(), dirv.detach(), valid, e=w_in.detach())")],
                  "the key weight of layers 2 - 3 cut before the switch": [("x = layer(x, g, lw(w1 if learned else w_in), valid)", "x = layer(x, g, lw(w1 if learned else w_in.detach()), valid)")]}
    for edits in fd_mutants.values():
        must_fail(_live_fd_ok, _mutant(*edits, double=True))
    with tempfile.TemporaryDirectory(dir=SCRATCH) as runs:
        os.makedirs(os.path.join(runs, "live"))
        torch.save(dict(state=JK.JTokenHead().state_dict(), args=dict(live_inputs=True), steps=0), os.path.join(runs, "live", "model.pt"))
        assert LN.load_head("live", "cpu", runs)[0].live_inputs is True
    assert LN.build_head({}).live_inputs is False and LN.build_head(vars(JKT.parse_args(["--name", "x"]))).live_inputs is False and LN.arch(dict(live_inputs=True)) == LN.arch({})
    assert set(JK.JTokenHead(live_inputs=True).state_dict()) == set(JK.JTokenHead().state_dict())
    print(f"live_inputs: the default = the head of before bit for bit (outputs, every parameter gradient; the champion's loss after the switch), no gradient into the inputs; live_inputs=True: the same outputs and parameter "
          f"gradients, a gradient on every float input (sum |grad|: {', '.join(f'{k} {v:.2e}' for k, v in g.items())}); textual mutants ({', '.join(mutants)}) fail; the full live gradient of every float input against "
          f"float64 central differences (h {FD_H:g}, step 0 and after the switch): largest relative error {fd:.1e} <= {FD_TOL:g}, textual mutants ({', '.join(fd_mutants)}) fail; build_head / load_model read it from the args "
          f"(absent = False), not in arch or the state keys: ok")


def _sigma_ok(mod):
    """the scale head of the sigma chain on `mod.JTokenHead` (jtoken itself or a textual mutant of it). `sigma` 0 has no module, key or output; `sigma` 1 / 2 are
    built after every old module (the same seed gives the old weights) and take an old state with exactly their three tensors missing; every old output is
    the old head's, bit for bit; the scale starts at 0.3 m for every token and 0.05 m common; with a known weight it is `scale(w . LN(x) + c)` of the head's own
    normalised feature (read through a hook on `lnw`); it stays inside (0.1, 4) m for any input; the new tensors get a gradient while the trunk gets none from a
    zero weight; `sigma` 2 reads the pixel scale at the token and trains it only under `live_inputs` -> the largest scale seen"""
    b = JK.synthetic_batch(2, 64, seed=5)
    assert b["logb_pix"].shape == (2, 64) and b["logb_pix"].dtype == torch.float32
    torch.manual_seed(0)
    old = mod.JTokenHead().eval()
    old.set_step(mod.SWITCH + 1)
    with torch.no_grad():
        ref = old(b)
    new_keys = ["sigma_common", "sigma_head.bias", "sigma_head.weight"]
    assert not {"btok", "bcommon"} & set(ref) and not [k for k in old.state_dict() if k.startswith("sigma")], "sigma 0: no module, no key, no output"
    widest = 0.0
    for sigma in (1, 2):
        torch.manual_seed(0)
        new = mod.JTokenHead(sigma=sigma).eval()
        assert all(torch.equal(new.state_dict()[k], v) for k, v in old.state_dict().items() if k != "step"), "the old tensors of the same seed are not the old head's"
        missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
        assert sorted(missing) == new_keys and not unexpected, (missing, unexpected)
        assert new.state_dict()["sigma_head.weight"].shape == (1, 64 + (sigma == 2)) and not new.state_dict()["sigma_head.weight"].any(), "zero weights"
        assert abs(new.sigma_head.bias.item() - QF.raw_of(QF.SIG_INIT)) < 1e-6 and new.sigma_head.bias.dtype == torch.float32
        for ctx in (contextlib.nullcontext(), torch.autocast("cpu", dtype=torch.bfloat16)):         # the trunk's precision does not reach the scale
            with torch.no_grad(), ctx:
                got = new(b)
            assert sorted(got) == sorted(set(ref) | {"btok", "bcommon"}) and all(torch.equal(got[k], ref[k]) for k in ref if torch.is_tensor(ref[k]) and not isinstance(ctx, torch.autocast)), \
                "an old output changed, or the head's outputs are not the old ones plus btok and bcommon"
            bt = got["btok"]
            assert bt.shape == (2, 64) and bt.dtype == torch.float32 and got["bcommon"].shape == () and got["bcommon"].dtype == torch.float32
            assert torch.equal(bt, bt.flatten()[0].expand_as(bt)) and abs(float(bt[0, 0]) - 0.3) < 1e-6 and abs(float(got["bcommon"]) - 0.05) < 1e-7, "the start: 0.3 m for every token, 0.05 m common"
        # the gradient: the three new tensors are reached; the trunk gets exactly none from a zero weight
        new.zero_grad()
        out = new(b)
        (out["btok"].sum() + out["bcommon"]).backward()
        assert all(float(p.grad.abs().sum()) > 0 for p in (new.sigma_head.weight, new.sigma_head.bias, new.sigma_common)), "a new tensor gets no gradient"
        assert all(p.grad is None or not p.grad.any() for n, p in new.named_parameters() if not n.startswith("sigma")), "the zero weight leaks a gradient into the trunk"
        # a known weight: the scale of the head's own normalised feature (and the pixel logit as the last input with sigma 2)
        gen = torch.Generator().manual_seed(11)
        w, c = 0.2 * torch.randn(1, 64 + (sigma == 2), generator=gen), 0.4
        with torch.no_grad():
            new.sigma_head.weight.copy_(w)
            new.sigma_head.bias.fill_(c)
        cap = {}
        hook = new.lnw.register_forward_hook(lambda m_, i_, o_: cap.update(xn=o_))
        with torch.no_grad():
            got = new(b)
        hook.remove()
        f = cap["xn"].float() if sigma == 1 else torch.cat([cap["xn"].float(), b["logb_pix"][..., None]], -1)
        want = QF.scale(f @ w[0] + c)
        assert torch.allclose(got["btok"], want, atol=1e-6) and float((got["btok"] - 0.3).abs().max()) > 0.05, "the scale is not scale(w . LN(x) + c) of the last-layer feature"
        if sigma == 2:                                                      # the pixel scale is an input: needed, cut unless live, a gradient reaches it when live
            try:
                new({k: v for k, v in b.items() if k != "logb_pix"})
            except KeyError:
                pass
            else:
                raise AssertionError("sigma 2 ran without the pixel scale")
            shifted = dict(b, logb_pix=b["logb_pix"] + 1.0)
            with torch.no_grad():
                assert not torch.equal(new(shifted)["btok"], got["btok"]), "the pixel scale is not read"
            for live in (False, True):
                head = mod.JTokenHead(sigma=2, live_inputs=live).eval()
                head.load_state_dict(new.state_dict())
                x = dict(b, logb_pix=b["logb_pix"].clone().requires_grad_(True))
                head(x)["btok"].sum().backward()
                assert (x["logb_pix"].grad is not None) == live and (not live or float(x["logb_pix"].grad.abs().sum()) > 0), f"live_inputs {live}: the pixel scale's gradient"
        # any input stays inside the bounds (a huge weight on a large feature saturates the sigmoid)
        with torch.no_grad():
            new.sigma_head.weight.copy_(50.0 * torch.randn(w.shape, generator=gen))
            for bias in (-60.0, 0.0, 60.0):
                new.sigma_head.bias.fill_(bias)
                bt = new(b)["btok"]
                assert bool((bt >= QF.SIG_LO).all()) and bool((bt <= QF.SIG_HI).all()) and bool(torch.isfinite(bt).all()), (bias, float(bt.min()), float(bt.max()))
                widest = max(widest, float(bt.max()))
    return widest


def test_sigma_head():
    """the sigma chain's scale head (`JTokenHead(sigma=)`, PLAN_sigma_chain.md 6.4): `_sigma_ok` on jtoken and three textual mutants (the zero initialisation
    lost, the unnormalised residual stream read in place of LN(x), the bound lost); a state of a scale head does not load into a head without one (strict)
    (`build_head` reading `tok_sigma` / `sigma_pix` is in test_lane_net)"""
    widest = _sigma_ok(JK)
    mutants = {"the zero initialisation lost": [("nn.init.zeros_(self.sigma_head.weight)", "nn.init.normal_(self.sigma_head.weight, std=0.1)")],
               "the unnormalised feature read": [("self.read_sigma(xn, pix)", "self.read_sigma(x, pix)")],
               "no bound": [("QF.scale(self.sigma_head(f)[..., 0])", "QF.SIG_INIT * (self.sigma_head(f)[..., 0] - QF.raw_of(QF.SIG_INIT)).exp()")]}
    for edits in mutants.values():
        must_fail(_sigma_ok, _mutant(*edits))
    with_sigma, plain = JK.JTokenHead(sigma=1), JK.JTokenHead()
    try:
        plain.load_state_dict(with_sigma.state_dict())
    except RuntimeError as e:
        assert "sigma_head" in str(e), e
    else:
        raise AssertionError("the state of a scale head loaded into a head without one")
    assert JK.count_params(with_sigma) - JK.count_params(plain) == 66 and JK.count_params(JK.JTokenHead(sigma=2)) - JK.count_params(plain) == 67
    print(f"sigma_head: sigma 0 = the old head (no key, no output), sigma 1 / 2 take the old state with the three new tensors missing and give every old output bit for bit; the scale starts at 0.3 m "
          f"(0.05 m common), is scale(w . LN(x) + c) of a known weight, stays in [0.1, 4] ({widest:.2f} m at a huge weight), the new tensors get a gradient and the zero weight leaks none into the "
          f"trunk; the pixel logit is read, needed, cut unless live; 66 / 67 parameters; textual mutants ({', '.join(mutants)}) fail: ok")


def test_sigma_with_road_fuse():
    """the two chains' head extensions on ONE head (`road_fuse` of D200, `sigma` of the sigma chain): they meet only in the features (`rfuse` adds to x before layer 1, the scale
    head reads LN(x) of the last layer), so no input width is shared and none has to add. With one seed the road-fused head's tensors are the combined head's (the cross-attention is
    built first, the scale head after it); the combined head gives every output of the road-fused head bit for bit and the scale 0.3 m; with a non-zero scale weight and
    projection the scale reads the road tokens (a gradient into `rfuse.o`, a change with `rtok`); the road tokens are needed as in the road-fused head"""
    b = JK.synthetic_batch(2, 64, seed=5)
    b["rtok"] = torch.randn(2, 625, JK.TOK, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(0)
    road = JK.JTokenHead(road_fuse=True).eval()
    torch.manual_seed(0)
    both = JK.JTokenHead(road_fuse=True, sigma=2).eval()
    assert all(torch.equal(both.state_dict()[k], v) for k, v in road.state_dict().items() if k != "step"), "the road-fused head's tensors of the same seed are not the combined head's"
    with torch.no_grad():
        ref, got = road(b), both(b)
    assert sorted(got) == sorted(set(ref) | {"btok", "bcommon"}) and all(torch.equal(got[k], ref[k]) for k in ref if torch.is_tensor(ref[k])), "the scale head changed an output of the road-fused head"
    assert float((got["btok"] - 0.3).abs().max()) < 1e-6, "the scale starts at 0.3 m"
    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():                                                   # a trained state: the scale weight and the cross-attention's projection off zero
        both.sigma_head.weight.copy_(0.2 * torch.randn(both.sigma_head.weight.shape, generator=gen))
        both.rfuse.o.weight.copy_(0.2 * torch.randn(both.rfuse.o.weight.shape, generator=gen))
        before = both(b)["btok"]
        after = both(dict(b, rtok=b["rtok"] + 1.0))["btok"]
    assert not torch.equal(before, after), "the scale does not read the road tokens"
    both.zero_grad()
    both(b)["btok"].sum().backward()
    assert float(both.rfuse.o.weight.grad.abs().sum()) > 0, "the scale's gradient does not reach the cross-attention"
    try:
        both({k: v for k, v in b.items() if k != "rtok"})
    except KeyError:
        pass
    else:
        raise AssertionError("the combined head ran without the road tokens")
    print("sigma_with_road_fuse: the road-fused head's tensors and outputs are the combined head's bit for bit (the scale 0.3 m); the scale reads the road tokens through the features "
          "(its gradient reaches the cross-attention's projection); the road tokens are needed: ok")


def test_head_seed():
    """--head-seed N: the head's initialisation and the data order use N, --seed keeps choosing the cache (the loader's seed); head_seed in the recipe;
    --head-seed equal to --seed (and none) = the default run bit for bit"""
    with tempfile.TemporaryDirectory(dir=SCRATCH) as runs:
        base = ["--smoke", "--bs", "2", "--workers", "0"]
        step0, real_bh = {}, LN.build_head
        for name, extra in (("s0", ["--seed", "0"]), ("s0h0", ["--seed", "0", "--head-seed", "0"]), ("s0h2", ["--seed", "0", "--head-seed", "2"]),
                            ("s2", ["--seed", "2"])):
            def built(args, name=name):                                                                       # the trainer's step-0 head
                m = real_bh(args)
                step0[name] = {k: v.clone() for k, v in m.state_dict().items()}
                return m
            patched(LN, "build_head", built, JKT.train, JKT.parse_args(["--name", name] + extra + base), runs, 500, 48)
        st = lambda n: torch.load(os.path.join(runs, n, "model.pt"), map_location="cpu", weights_only=False)["state"]  # noqa: E731
        same = lambda x, y: all(torch.equal(v, y[k]) for k, v in x.items())  # noqa: E731
        seeded = lambda hs: (JKT.T.seed_all(hs), LN.build_head({}).state_dict())[1]  # noqa: E731
        tot = lambda n: [json.loads(r)["total"] for r in open(os.path.join(runs, n, "log.jsonl")) if "total" in r]  # noqa: E731
        assert same(step0["s0h2"], seeded(2)) and same(step0["s2"], seeded(2)) and same(step0["s0"], seeded(0)) and not same(step0["s0h2"], step0["s0"]), "the head seed initialises the head (build_head after seed_all)"
        assert tot("s0h2") == tot("s2") and tot("s0h2") != tot("s0"), "the data (smoke: the synthetic batches) follow the head seed"
        assert same(st("s0h0"), st("s0")) and tot("s0h0") == tot("s0"), "--head-seed = --seed is the default run"
        a = LN.load_head("s0h2", "cpu", runs)[1]
        assert (a["seed"], a["head_seed"]) == (0, 2) and LN.load_head("s0", "cpu", runs)[1]["head_seed"] is None
        must_fail(JKT.check_start, dict(a, head_seed=3), os.path.join(runs, "s0h2"))                           # another head seed in the same folder
        # cache-free: a fake loader that returns a SHUFFLING DataLoader over 16 named synthetic batches; --seed chooses the cache, the head seed the batch order
        seen, order, now, loss_real = {}, {}, [None], LJK.jtoken_loss

        def fake_loader(split, seed, bs, workers, **k):
            seen[now[0]] = dict(seed=seed, **k)
            return None, torch.utils.data.DataLoader([dict(JK.synthetic_batch(bs, 48, seed=s), token=[f"batch{s}"] * bs) for s in range(16)], batch_size=None,
                                                     shuffle=True)

        def first_batch(out, batch, **k):
            order.setdefault(now[0], batch["token"][0])
            return loss_real(out, batch, **k)
        with loader_as(types.SimpleNamespace(loader=fake_loader)):
            for name, extra in (("f0", []), ("f0h0", ["--head-seed", "0"]), ("f0h2", ["--head-seed", "2"])):
                now[0] = name
                patched(LJK, "jtoken_loss", first_batch, JKT.train,
                        JKT.parse_args(["--name", name, "--seed", "0", "--steps", "1", "--bs", "2", "--workers", "0"] + extra), runs, 3)
        assert all(s["seed"] == 0 and s["ident"] == "e292_a" for s in seen.values()) and len(seen) == 3, "--seed chooses the cache of B' seed 0"
        assert order["f0h0"] == order["f0"] != order["f0h2"], f"the batch order follows the head seed, --head-seed 0 = the default: {order}"
        log = open(os.path.join(runs, "s0h2", "train.log"), encoding="utf-8").read()
        assert "cache seed 0, head seed 2" in log and "trainable 127131 parameters" in log and "cache seed 0, head seed 0" in open(os.path.join(runs, "s0", "train.log"), encoding="utf-8").read(), log[:400]
        # the real loader of the cache (when it is there): the cache directory is B' seed 0's for both runs, the frames of the first batch follow the head seed
        real = "SKIPPED (no cache)"
        if _cache_batch(1) is not None:
            from lane_center.net.prep import lane_ptok_data as LP
            dirs, first, loss0 = {}, {}, LJK.jtoken_loss

            def spy_loader(*x, **k):
                ds, dl = LP_loader(*x, **k)
                dirs[cur[0]] = ds.dir
                return ds, dl

            def spy_loss(out, batch, **k):
                first.setdefault(cur[0], list(batch["token"]))
                return loss0(out, batch, **k)
            LP_loader, cur = LP.loader, [None]
            for name, extra in (("c0", []), ("c0h2", ["--head-seed", "2"])):
                cur[0] = name
                patched(LP, "loader", spy_loader, patched, LJK, "jtoken_loss", spy_loss, JKT.train,
                        JKT.parse_args(["--name", name, "--seed", "0", "--steps", "1", "--bs", "2", "--workers", "0"] + extra), runs, 500)
            assert all(f"be292_a_0_K" in d for d in dirs.values()) and len(dirs) == 2, dirs
            assert first["c0"] != first["c0h2"], first
            real = f"real loader: both runs read {os.path.basename(os.path.dirname(dirs['c0']))}, first batch {first['c0']} vs {first['c0h2']}"
    print(f"head_seed: --seed 0 --head-seed 2 reads the seed-0 cache, initialises and orders the data as --seed 2 (step-0 weights and the loss curve equal), not as --seed 0; --head-seed 0 = the default run bit for bit; "
          f"head_seed in the recipe (another one refused); the log names both seeds and 127131 parameters; a shuffling DataLoader as the loader: first batch {order['f0']} (default, --head-seed 0) vs {order['f0h2']} (--head-seed 2); {real}: ok")


# ------------------------------------------------------------------------------------------------------------------------------ the champion's recorded numbers
# Recorded in this test's process (2 threads, CPU; another process may differ in the last digits, as `arch_options`) from the code before the switches of E379 /
# E392 / E395 existed (commit 866ba519 and git HEAD before E392).
# the champion recipe (--none-weight 0.25, seed 0, smoke bs 2, K 48): the first and the last of the 20 losses, the log row, the sum of |weights|
CHAMP = (4.647189617156982, 1.6313660144805908, 2.20220827460289, 8251.217476223794)
# `_champ_numbers` of a seeded head (torch seed 0) at head step 0 and SWITCH + 5, and of the stored E373 head `runs/e373_cb_s0` (train mode)
CHAMP_HEAD = {0: (118588089.77677026, 9123.041142880917, 503.1498308633454, 525.4964824039489, 4.633667469024658, 928.3080354075339),
              JK.SWITCH + 5: (118588330.5475591, 9126.07040989399, 496.1637700991705, 525.4964824039489, 4.695507526397705, 921.0818347715707),
              "e373": (118604369.3126266, 6105.978199899197, 2566.0501022301614, 2319.9599598338827, 5.47215461730957, 4672.238252198448)}
E373 = "e373_cb_s0"                                                           # the champion's stage-1 head of seed 0 (head seed 2)


def _champ_numbers(head):
    """forward + loss (none weight 0.25) + backward of `head` (a `JTokenHead` in train mode, its step as set) on a synthetic batch (3 frames, K 48) -> (sum |x|
    in float64 of logp, scale, types, types1; the loss; sum |grad| of every parameter)"""
    b = JK.synthetic_batch(3, 48, seed=0)
    out = head(b)
    loss = LJK.jtoken_loss(out, b, none_weight=0.25)[0]
    loss.backward()
    s = lambda t: float(t.double().abs().sum())  # noqa: E731
    return tuple(s(out[k]) for k in ("logp", "scale", "types", "types1")) + (float(loss), sum(s(p.grad) for p in head.parameters()))


def _twin_step():
    """one step of the champion's stage-1 recipe of seed 0 on the real TRAIN cache (CPU): the head's init is E373's rebuilt (seed_all(2), build_head of its
    args), the first batch is the first of E373's order and the first loss is E373's logged one (the GPU in bf16 there: to 2e-3) -> a note; skipped where the
    run or the cache is not on this machine"""
    import re
    from lane_center.net.prep import lane_ptok_data as LP
    e373 = os.path.join(JKT.T.RUNS, E373)
    try:
        LP.cache_dir("train", 0, "e292_a")                                        # asserts unless the finished cache is there
    except AssertionError as e:
        if not str(e).startswith("no finished cache"):
            raise                                                                 # several caches match: a real problem, not a skip
        return "the step on the real cache SKIPPED (no TRAIN cache of B' seed 0)"
    if not os.path.exists(os.path.join(e373, "model.pt")):
        return f"the step on the real cache SKIPPED (no run {E373})"
    built, tokens, real_bh, real_loss = [], [], LN.build_head, LJK.jtoken_loss

    def rec(args):                                                             # the trainer's step-0 head
        m = real_bh(args)
        built.append({k: v.clone() for k, v in m.state_dict().items()})
        return m

    def first_batch(out, batch, **k):
        tokens.append(list(batch["token"]))
        return real_loss(out, batch, **k)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as runs:
        patched(LN, "build_head", rec, patched, LJK, "jtoken_loss", first_batch, JKT.train,
                JKT.parse_args(["--name", "twin", "--seed", "0", "--head-seed", "2", "--ident", "e292_a", "--steps", "1", "--bs", "8", "--workers", "0",
                                "--none-weight", "0.25"]), runs, 500)
        log = open(os.path.join(runs, "twin", "train.log"), encoding="utf-8").read()
    JKT.T.seed_all(2)
    init = real_bh(torch.load(os.path.join(e373, "model.pt"), map_location="cpu", weights_only=False)["args"]).state_dict()
    JKT.T.seed_all(2)
    first = next(iter(LP.loader("train", 0, 8, 0, ident="e292_a")[1]))
    assert list(built[-1]) == list(init) and all(torch.equal(v, init[k]) for k, v in built[-1].items()), "the head's init is not E373's"
    assert tokens[0] == list(first["token"]), "the first batch is not the first of E373's order"
    mine, theirs = (float(re.search(r"first loss of this process: ([0-9.]+)", t).group(1))
                    for t in (log, open(os.path.join(e373, "train.log"), encoding="utf-8").read()))
    assert abs(mine - theirs) < 2e-3, (mine, theirs)
    return f"one step on the real cache: E373's rebuilt init, the first batch of its order, first loss {mine:.4f} against E373's logged {theirs:.4f}"


def test_champion():
    """the default path against RECORDED numbers (the known answer of every change of the head, its loss and the stage-1 trainer): a seeded head at two head
    steps and the stored E373 head (`load_model`; skipped when the run is not there) give the forward, the loss and the gradient sums of `CHAMP_HEAD`; 127131
    parameters, the champion's output keys; the 20 smoke steps of the champion recipe give `CHAMP`; `_twin_step` on the real cache"""
    keys = ["chord", "cand", "logp", "scale", "types", "types1", "valid"]
    for step in (0, JK.SWITCH + 5):
        torch.manual_seed(0)
        h = JK.JTokenHead()
        h.set_step(step)
        assert JK.count_params(h) == 127131 and sorted(h(_batch(2))) == sorted(keys), "the champion's parameters and output keys"
        torch.manual_seed(0)
        h = JK.JTokenHead()
        h.set_step(step)
        got = _champ_numbers(h)
        assert all(abs(g - w) <= 1e-9 * abs(w) for g, w in zip(got, CHAMP_HEAD[step])), (step, got, CHAMP_HEAD[step])
    note = f"the stored head {E373} SKIPPED (run not there)"
    if os.path.exists(os.path.join(JKT.T.RUNS, E373, "model.pt")):
        m, _ = LN.load_head(E373, "cpu")
        got = _champ_numbers(m.train())
        assert all(abs(g - w) <= 1e-9 * abs(w) for g, w in zip(got, CHAMP_HEAD["e373"])), (got, CHAMP_HEAD["e373"])
        note = f"the stored head {E373} (step {m._step_py - 1}) too"
    steps, real_ml = [], JKT.make_loss

    def recording(*a, **k):                                                    # the loss of every step of the run
        f = real_ml(*a, **k)

        def g(m, b):
            r = f(m, b)
            steps.append(float(r[0]))
            return r
        return g
    with tempfile.TemporaryDirectory(dir=SCRATCH) as runs:
        patched(JKT, "make_loss", recording, JKT.train,
                JKT.parse_args(["--name", "champ", "--seed", "0", "--smoke", "--bs", "2", "--workers", "0", "--none-weight", "0.25"]), runs, 500, 48)
        sd = torch.load(os.path.join(runs, "champ", "model.pt"), map_location="cpu", weights_only=False)["state"]
        row = [json.loads(x) for x in open(os.path.join(runs, "champ", "log.jsonl"))][-1]
    got = (steps[0], steps[-1], row["total"], sum(float(v.double().abs().sum()) for v in sd.values() if v.dtype.is_floating_point))
    assert len(steps) == 20 and all(g == w for g, w in zip(got, CHAMP)), (len(steps), got, CHAMP)
    print(f"champion: the forward, the loss and the gradient sums of a seeded head at head step 0 / {JK.SWITCH + 5} are the recorded ones to 1e-9, {note}; 127131 parameters, the champion's output keys; the 20 smoke steps of "
          f"the champion recipe: first loss {got[0]:.6f}, last {got[1]:.6f}, the log row and the weights as recorded; {_twin_step()}: ok")


def test_curve():
    """D177, `curves` by hand: one frame of 6 tokens, a GT lane along y at x = 0 (points every 0.5 m, tangent +y). A link on the line in its direction
    costs ~0; the same tokens 0.2 m across: 0.2; against the travel direction: DIR_W x 2; far off: CAP; a source with two successors of cost 0 and CAP
    costs CAP / 2, the same with half the mass on `none` too (no pull towards none); the gradient on the positions points across the line only; the
    successor choice moves towards the cheap link; a curve between two tokens off the line at both ends (a half-circle bow is not a line) costs more"""
    from lane_center.net.loss import curves as LCV
    K = 6
    G = np.stack([np.zeros(41), np.arange(-10.0, 10.01, 0.5)], 1)
    TG = np.tile([0.0, 1.0], (len(G), 1))
    lines = [(G, TG)]

    def out_of(p_rows, valid=None):
        """p_rows {(class, source): {dst or 'none': p}} -> the head's output dict with those probabilities (the rest none)"""
        lp = torch.full((1, 2, K, K + 1), -1e4)
        lp[..., K] = 0.0
        for (c, i), row in p_rows.items():
            lp[0, c, i] = -1e4
            for j, v in row.items():
                lp[0, c, i, K if j == "none" else j] = math.log(v)
        cand = torch.ones(1, 2, K, K, dtype=torch.bool) & ~torch.eye(K, dtype=torch.bool)
        return dict(logp=lp.requires_grad_(True), cand=cand, scale=torch.full((1, K, K, 2), 1.0 / 3.0), valid=torch.ones(1, K, dtype=torch.bool) if valid is None else valid)

    up = torch.tensor([0.0, 1.0])
    pos = torch.tensor([[0.0, 0.0], [0.0, 2.0], [0.0, 4.0], [5.0, 0.0], [5.0, 2.0], [0.0, -2.0]])
    dirv = up.expand(K, 2).clone()
    one = lambda i, j, P=pos, D=dirv: LCV.curve_loss(out_of({(0, i): {j: 1.0}}), P[None], D[None], lines)[0].item()  # noqa: E731
    assert one(0, 1) < 1e-3, one(0, 1)
    sh = pos + torch.tensor([0.2, 0.0])
    assert abs(one(0, 1, sh) - 0.2) < 1e-3, one(0, 1, sh)
    assert abs(one(1, 0, pos, -dirv) - 2 * LCV.DIR_W) < 1e-3, one(1, 0, pos, -dirv)
    assert abs(one(3, 4) - LCV.CAP) < 1e-3, one(3, 4)
    l_half = LCV.curve_loss(out_of({(0, 0): {1: 0.5, 3: 0.5}}), pos[None], dirv[None], lines)[0].item()
    l_none = LCV.curve_loss(out_of({(0, 0): {1: 0.25, 3: 0.25, "none": 0.5}}), pos[None], dirv[None], lines)[0].item()
    cost03 = LCV.curve_loss(out_of({(0, 0): {3: 1.0}}), pos[None], dirv[None], lines)[0].item()
    assert abs(l_half - cost03 / 2) < 1e-3 and abs(l_none - l_half) < 1e-4, (l_half, l_none, cost03)
    # two sources: their costs are weighted by their link mass
    two = LCV.curve_loss(out_of({(0, 0): {1: 1.0}, (0, 3): {4: 1.0}}), pos[None], dirv[None], lines)[0].item()
    assert abs(two - LCV.CAP / 2) < 1e-3, two
    # the gradient: positions across the line only (the y components zero); the cheap successor gains
    P = sh.clone().requires_grad_(True)
    loss, info = LCV.curve_loss(out_of({(0, 0): {1: 1.0}}), P[None], dirv[None], lines)
    loss.backward()
    assert float(P.grad[:, 1].abs().max()) < 1e-6 and float(P.grad[0, 0]) > 0 and float(P.grad[1, 0]) > 0, P.grad
    o = out_of({(0, 0): {1: 0.5, 3: 0.5}})
    LCV.curve_loss(o, pos[None], dirv[None], lines)[0].backward()
    g = o["logp"].grad[0, 0, 0]
    assert float(g[1]) < 0 < float(g[3]), g
    # a bow: both ends on the line with headings across it draws a curve off the line
    side = torch.tensor([1.0, 0.0])
    D = dirv.clone()
    D[0], D[1] = side, -side
    assert one(0, 1, pos, D) > 0.2, one(0, 1, pos, D)
    # a padded source is not measured; no link at all: a zero loss that still has a graph
    z, iz = LCV.curve_loss(out_of({(0, 0): {1: 1.0}}, valid=torch.tensor([[False] + [True] * (K - 1)])), pos[None], dirv[None], lines)
    assert float(z) == 0.0 and iz["curve_links"] == 0.0 and z.requires_grad
    print(f"curve: on the line ~0, 0.2 m across = 0.2, against the direction {2 * LCV.DIR_W}, far off {LCV.CAP}, the conditional mean (no pull to none), the gradient across the line only: ok")


def test_fork_data():
    """P2 (`lane_fork_data`): the cached batches with the successor groups, on a tiny cache labelled by the label step itself (the two frames of
    `_check_fork_labels`): the groups are the live path's and split the cached targets, another GT is refused; stage 1 with --fork-loss all reads them and asks
    for every successor; on the stored VAL cache of B' where it exists"""
    from lane_center.net.prep import lane_fork_data as LFD
    from lane_center.net.prep import lane_live_data as LLD
    from lane_center.net.prep import lane_tokcache as LC
    a = _fork_table([[0, 0], [4, 2.5], [4, -2.5], [8, 3], [4, 0], [4, 6], [8, 6]], [(0, 1), (0, 2), (0, 4), (0, 5), (5, 6), (1, 3)])
    b = _fork_table([[0, 0], [4, 2.5], [4, -2.5]], [(0, 1), (0, 2)])
    pos = np.array([[[0, 0.1], [4, 2.5], [4, -2.4], [4, 0], [8, 6], [8, 3], [4, 1.25], [30, 30]],
                    [[0, 0], [30, 30], [4, -2.5], [30, 30], [4, 2.5], [30, 30], [30, 30], [30, 30]]], np.float32)
    K = pos.shape[1]
    dirv = np.broadcast_to(np.array([1.0, 0.0], np.float32), pos.shape).copy()
    valid, e_p = np.ones((2, K), bool), np.full((2, K), 0.9, np.float32)

    class Tables:
        tokens = ["a", "b"]

        def table(self, i):
            return (a, b)[i]

    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        labs = [LC.label_frame(dict(pos=pos[f], dirv=dirv[f], valid=valid[f], e_p=e_p[f]), t, K=K) for f, t in enumerate((a, b))]
        arrays = dict(pos=pos, dirv=dirv, valid=valid, e_p=e_p, e=e_p, e_raw=e_p, s=e_p, uout=e_p, uin=e_p, s_p=e_p, tok=np.zeros((2, K, 4), np.float16),
                      flags=np.zeros((2, K, 8), np.float32), flags_p=np.zeros((2, K, 8), np.float32), cell=np.zeros((2, K), np.int16))
        arrays.update({n: np.stack([np.asarray(lab[n]) for lab in labs]) for n in ("gt_id", "gd", "gt_type", "gt_flags", "gt_aux", "gt_out", "ypair",
                                                                                      "ypair_long", "ypair_scale")})
        for n, v in arrays.items():
            np.save(os.path.join(d, n + ".npy"), v)
        for name, content in (("frames.json", dict(rows=[0, 1], tokens=["a", "b"])), ("progress.json", dict(done=2))):
            with open(os.path.join(d, name), "w", encoding="utf-8") as fh:
                json.dump(content, fh)
        batch = next(iter(LFD.loader("val", bs=2, workers=0, dir=d, tables=Tables())[1]))
        plain = next(iter(lane_ptok_data.loader("val", bs=2, workers=0, dir=d)[1]))
        assert sorted(batch) == sorted(list(plain) + ["ygroup"]) and all(torch.equal(batch[k], plain[k]) for k in ("y", "ylong", "valid", "ytype"))
        tk = dict(pos=torch.from_numpy(pos), dirv=torch.from_numpy(dirv), valid=torch.from_numpy(valid), e_p=torch.from_numpy(e_p),
                  cell=torch.zeros(2, K, dtype=torch.int16), flags_p=torch.zeros(2, K, 8), s_p=torch.zeros(2, K))
        live = LLD.label_batch(tk, [a, b], ["a", "b"], [0, 1], K, groups=True)[0]
        assert torch.equal(batch["ygroup"], live["ygroup"]) and int((batch["ygroup"] > 0).sum()) > 0, "the groups of the cached path are the live path's"

        class Swapped(Tables):
            def table(self, i):
                return (b, a)[i]

        must_fail(lambda: LFD.ForkData("val", dir=d, tables=Swapped())[0])
    # the trainer: --fork-loss all reads the groups' loader and asks for every successor; another recipe in the folder and --smoke refused
    seen, modes = {}, []
    real = LJK.jtoken_loss

    def fake(split, seed, bs, workers, **k):
        seen.update(split=split, seed=seed, bs=bs, workers=workers, **k)
        batches = [JK.synthetic_batch(bs, 48, seed=s) for s in range(3)]
        return None, [dict(x, ygroup=(x["y"] > 0).to(torch.uint8)) for x in batches]

    def spy(out, b_, **k):
        modes.append(k.get("fork"))
        return real(out, b_, **k)

    with tempfile.TemporaryDirectory(dir=SCRATCH) as runs:
        argv = ["--name", "t_fork", "--steps", "2", "--bs", "2", "--workers", "0", "--fork-loss", "all"]
        patched(LJK, "jtoken_loss", spy, patched, LFD, "loader", fake, JKT.train, JKT.parse_args(argv), runs=runs, ckpt_every=3)
        assert seen == dict(split="train", seed=0, bs=2, workers=0, ident="e292_a") and set(modes) == {"all"}, (seen, modes)
        assert "fork loss all" in open(os.path.join(runs, "t_fork", "train.log"), encoding="utf-8").read()
        must_fail(JKT.train, JKT.parse_args(argv[:-2]), runs=runs, ckpt_every=3)                              # the same folder without the option
        must_fail(JKT.train, JKT.parse_args(argv + ["--smoke"]), runs=runs, ckpt_every=3)
    # real frames: the stored VAL cache of B' where it exists (the groups are checked against its targets item by item)
    try:
        lane_ptok_data.cache_dir("val", 0, "e292_a")
    except AssertionError:
        print("fork_data: no stored VAL cache of e292_a: the real frames are not tested")
        forks = None
    else:
        ds = LFD.loader("val", 0, bs=4, workers=0, shuffle=False)[0]
        bits = np.stack([ds[i]["ygroup"] for i in range(40)])
        forks = int((np.bitwise_or.reduce(bits, axis=2) > 1).sum())                                           # sources with a second GT successor
        assert forks > 0, "40 VAL frames without one fork"
    print(f"fork_data: a labelled toy cache gives the live path's groups, another GT table is refused, stage 1 'all' reads them (recipe and smoke refused), "
          f"40 stored VAL frames with {forks} forking sources: ok")


def test_append():
    """E469: the appended context and the node-token width, off by default (no module: the champion's parameters); on, zero-initialised: the head starts as the head
    without it, parameter for parameter and output for output, and reads `ctxa` once the projection has moved"""
    torch.manual_seed(3)
    base = JK.JTokenHead(live_inputs=True).eval()
    torch.manual_seed(3)
    app = JK.JTokenHead(live_inputs=True, append_levels=(4, 8), append_in=21).eval()
    added = {"cnorm.weight", "cnorm.bias", "cproj.weight", "cproj.bias"}
    assert set(app.state_dict()) - set(base.state_dict()) == added and not set(base.state_dict()) - set(app.state_dict())
    assert all(torch.equal(v, app.state_dict()[k]) for k, v in base.state_dict().items()), "the option moves the start of the champion's tensors"
    b = dict(JK.synthetic_batch(2, 64, seed=1), ctxa=torch.randn(2, 64, 21, generator=torch.Generator().manual_seed(2)))
    with torch.no_grad():
        o, p = base(b), app(b)
        assert torch.equal(o["logp"], p["logp"]) and torch.equal(o["types"], p["types"]), "a zero projection changes the outputs"
        app.cproj.weight.normal_()
        assert not torch.equal(o["logp"], app(b)["logp"]), "the head does not read ctxa"
    assert JK.JTokenHead(tok_d=32).proj.in_features == 32 and LN.build_head({}).proj.in_features == 64
    assert LN.arch(dict(head_d=128, head_ffn=256)) == (128, 4, 3, 256) and LN.arch({}) == (64, 4, 3, 128)
    head = LN.build_head(dict(head_d=128, head_ffn=256, node_d=128, ctx_append=[4, 8]), width=48)
    assert head.proj.in_features == 128 and head.cproj.in_features == 336 and head.cproj.out_features == 128 and head.layers[0].ffn[0].out_features == 256
    print("append (E469): off = the champion's tensors, on = zero at the start and read after, the widths of the run's args: ok")


TESTS = [test_likelihood, test_none_weight, test_fork_all, test_label_cover, test_skip_suppress, test_close_gaps, test_fork_gate, test_open_ends, test_refine_positions, test_layers_train,
         test_wiring_logp,
         test_decode, test_head, test_key_bias, test_writer_free, test_overfit, test_trainer, test_arch_options,
         test_live_inputs, test_append, test_sigma_head, test_sigma_with_road_fuse, test_head_seed, test_champion, test_curve, test_fork_data]
if __name__ == "__main__":
    want = [n if n.startswith("test_") else "test_" + n for n in sys.argv[1:]]
    assert all(n in {t.__name__ for t in TESTS} for n in want), want
    for t_ in TESTS:
        if not want or t_.__name__ in want:
            t_()
    print("test_jtoken ok")
