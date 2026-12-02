"""Spec test of package A of the sigma chain (PLAN_sigma_chain.md 6.3): the Laplace NLL (`laplace.py`), the fusion to the more certain neighbour (`qfuse.fuse`) and
the output-curve loss with a scale and the token anchor (`curves.py`). CPU, a few seconds, no data. Every check takes the module under test as a parameter and runs
on the module itself and on textual mutants of it (the module's text with one edit, loaded as its own module): each mutant must fail the check made for it.

    python -P -m lane_center.net.tests.test_qfuse [name ...]

laplace: the value and the two gradients by hand (r / b = 2: d/db = -1), beta 0 = the plain NLL. fuse: two tokens by hand (the information form, the link gate,
the link of either direction, the slope term), every gate of the neighbour (link floor, window, heading, line distance, invalid token or neighbour, K = 1), no
fuse among equal scales, the most certain neighbour is the parent, a sure token fuses nothing and is the parent of both neighbours, rounds propagate, against a loop
reference on random frames, float64 gradcheck of the position and the scale on position, heading, scale and link, tokens permuted. curves: the D182 loss bit for
bit without sigma (recorded numbers), the NLL form against a numpy reference (the scale interpolated from the two ends plus the common term, r across the line only,
the distance beyond a line's end plain), the gradient on a position as D182's whatever b is, d / db = 1 - r / b, the b log b part gives the link probabilities
no gradient (two successors of equal geometry and unequal scales: none; unequal geometry: it wires). anchor: the value, the weights, the position detached.
"""
import math
import os
import sys
import types

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                      # this test never touches the GPU
import torch  # noqa: E402

from lane_center.net.loss import curves as LCV  # noqa: E402
from lane_center.net.loss import laplace as LP  # noqa: E402
from lane_center.net.model import qfuse as QF  # noqa: E402
from lane_center.net.tests.merged_source import must_fail  # noqa: E402

torch.set_num_threads(2)
F64 = torch.float64


def _mutant(of, *edits):
    """the text of the module `of` with each (old, new) replaced (old found exactly once), loaded as its own module: a textual mutant"""
    with open(of.__file__, encoding="utf-8") as fh:
        src = fh.read()
    for old, new in edits:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    mod = types.ModuleType(of.__name__ + "_mutant")
    mod.__file__ = of.__file__
    exec(compile(src, of.__file__, "exec"), mod.__dict__)
    return mod


def kill(check, of, mutants):
    """check(of) passes and check(mutant) fails for every (name, edits) of mutants -> their number"""
    check(of)
    for name, edits in mutants:
        try:
            must_fail(check, _mutant(of, *edits))
        except RuntimeError as e:
            raise RuntimeError(f"the mutant '{name}' of {of.__name__} passes {check.__name__}") from e
    return len(mutants)


def near(x, y, tol=2e-6):
    return torch.allclose(torch.as_tensor(x, dtype=F64), torch.as_tensor(y, dtype=F64), atol=tol, rtol=0.0)


# ------------------------------------------------------------------------------------------------------------------------------ the Laplace NLL
def check_laplace(lp):
    r, b = torch.tensor(0.6, dtype=F64, requires_grad=True), torch.tensor(0.3, dtype=F64, requires_grad=True)
    y = lp.laplace_nll(r, b, 0.5)
    gr, gb = torch.autograd.grad(y, (r, b))
    assert abs(y.item() - 0.238808) < 1e-6 and abs(gr.item() - 1.0) < 1e-12 and abs(gb.item() + 1.0) < 1e-12, (y.item(), gr.item(), gb.item())     # r / b = 2: d/db = 1 - 2
    y0 = lp.laplace_nll(r, b, 0.0)                                                        # beta 0: the plain NLL r / b + log b
    gr0, gb0 = torch.autograd.grad(y0, (r, b))
    assert abs(y0.item() - (2.0 + math.log(0.3))) < 1e-12 and abs(gr0.item() - 1 / 0.3) < 1e-9 and abs(gb0.item() - (0.3 - 0.6) / 0.09) < 1e-9, (y0.item(), gr0.item(), gb0.item())
    # the two parts (the miss, the scale alone) add up to the NLL in value and in both gradients (the curve loss weights them differently)
    for beta in (0.5, 0.25, 0.0):
        whole = lp.laplace_nll(r, b, beta)
        parts = lp.laplace_fit(r, b, beta) + lp.laplace_norm(b, beta)
        assert abs(whole.item() - parts.item()) < 1e-12, (beta, whole.item(), parts.item())
        assert all(abs(x.item() - y.item()) < 1e-12 for x, y in zip(torch.autograd.grad(whole, (r, b)), torch.autograd.grad(parts, (r, b)))), beta
    assert abs(lp.laplace_norm(b, 0.5).item() - 0.3 * math.log(0.3)) < 1e-12 and abs(lp.laplace_fit(r, b, 0.5).item() - 0.6) < 1e-12      # b log b and r (beta 0.5)


LAPLACE_MUTANTS = [("weight not detached", [("return b.detach() ** (2.0 * beta) * (r / b + b.log())", "return b ** (2.0 * beta) * (r / b + b.log())")]),
                   ("exponent beta, not 2 beta", [("return b.detach() ** (2.0 * beta) * (r / b + b.log())", "return b.detach() ** beta * (r / b + b.log())")]),
                   ("log b dropped", [("(r / b + b.log())", "(r / b)")]),
                   ("the norm part without its weight", [("return b.detach() ** (2.0 * beta) * b.log()", "return b.log()")]),
                   ("the fit part not detached", [("return b.detach() ** (2.0 * beta) * (r / b)", "return b ** (2.0 * beta) * (r / b)")])]


def test_laplace():
    return kill(check_laplace, LP, LAPLACE_MUTANTS)


# ------------------------------------------------------------------------------------------------------------------------------ the fusion
def fuse_of(qf, pos, d=None, b=None, links=(), valid=None, **kw):
    """qf.fuse on one float64 frame: pos (K, 2) rows, d the headings (default: all +y), b (K,) scales, links {(i, j): p} (the rest 0), valid (K,) bools ->
    the output dict, the batch dimension taken off"""
    K = len(pos)
    L = torch.zeros(1, K, K, dtype=F64)
    for (i, j), p in dict(links).items():
        L[0, i, j] = p
    v = torch.tensor([valid if valid is not None else [True] * K])
    out = qf.fuse(torch.tensor([pos], dtype=F64), torch.tensor([d if d is not None else [[0.0, 1.0]] * K], dtype=F64), torch.tensor([b], dtype=F64), L, v, **kw)
    return {k: x[0] for k, x in out.items()}


def pair(qf, xj=(0.6, 2.0), dj=(0.0, 1.0), link=1.0, rev=False, **kw):
    """i = (0, 0) heading +y with b 1 and j at xj with heading dj and b 0.1 (the sure one), the link i -> j (j -> i with rev)"""
    return fuse_of(qf, [[0.0, 0.0], list(xj)], [[0.0, 1.0], list(dj)], [1.0, 0.1], {(1, 0) if rev else (0, 1): link}, **kw)


def check_pair(qf):
    r = pair(qf)                                                                          # c_i = 1, c_j = 100: u = -100 x 0.6 / 101
    assert r["parent"].tolist() == [1, -1] and near(r["pos"][0], [0.594059, 0.0]) and abs(float(r["b"][0]) - 0.099504) < 1e-6, r
    assert torch.equal(r["pos"][1], torch.tensor([0.6, 2.0], dtype=F64)) and float(r["b"][1]) == 0.1, r       # the sure token fuses nothing
    r = pair(qf, link=0.8)                                                                # the gate: w = 0.8 x 100
    assert near(r["pos"][0], [80 * 0.6 / 81, 0.0]) and abs(float(r["b"][0]) - 1 / 9) < 1e-9, r
    r = pair(qf, rev=True)                                                                # the link of either direction
    assert r["parent"].tolist() == [1, -1] and near(r["pos"][0], [0.594059, 0.0]), r
    s10 = math.radians(10)                                                                # the slope term: j's line is tilted by 10 degrees
    r = pair(qf, xj=(0.7, 2.0), dj=(math.sin(s10), math.cos(s10)))
    assert near(r["pos"][0], [0.343907, 0.0]) and r["parent"].tolist() == [1, -1], r      # o = -0.347346; without the slope term 0.693069


PAIR_MUTANTS = [("certainty 1 / b", [("c = 1.0 / b ** 2", "c = 1.0 / b")]),
                ("gate g not applied", [("g.gather(2, jbest)[..., 0] * c.gather(1, jbest[..., 0])", "c.gather(1, jbest[..., 0])")]),
                ("moved against the normal", [("return pos + u[..., None] * n,", "return pos - u[..., None] * n,")]),
                ("link of one direction only", [("g = torch.maximum(link, link.transpose(1, 2))", "g = link")]),
                ("no slope term", [("o = lat - nd / dd.clamp_min(COS_MIN) * a", "o = lat")])]


def test_fuse_pair():
    return kill(check_pair, QF, PAIR_MUTANTS)


def check_gates(qf):
    """a gate stops the fuse (nothing changes, bit for bit) on its stop value and lets it through on its go value; every other gate is open in both"""
    p0, b0 = torch.tensor([[0.0, 0.0], [0.6, 2.0]], dtype=F64), torch.tensor([1.0, 0.1], dtype=F64)
    t50, t70 = math.tan(math.radians(50)), math.tan(math.radians(70))
    s50, c50, s70, c70 = (f(math.radians(a)) for a, f in ((50, math.sin), (50, math.cos), (70, math.sin), (70, math.cos)))
    cases = [("link floor", dict(link=0.31), dict(link=0.29)), ("window", dict(xj=(0.3, 2.9)), dict(xj=(0.3, 3.1))),
             ("heading", dict(xj=(t50 * 1.5, 1.5), dj=(s50, c50)), dict(xj=(t70, 1.0), dj=(s70, c70))),       # o = 0 on the line of j in both: only the heading differs
             ("line distance", dict(xj=(1.4, 2.0)), dict(xj=(1.6, 2.0))), ("window argument", dict(xj=(0.3, 2.5)), dict(xj=(0.3, 2.5), window=2.0)),
             ("link argument", dict(link=0.4), dict(link=0.4, thr=0.5))]
    for name, go, stop in cases:
        assert pair(qf, **go)["parent"].tolist() == [1, -1], (name, "go")
        r = pair(qf, **stop)
        x = torch.tensor(stop.get("xj", (0.6, 2.0)), dtype=F64)
        assert r["parent"].tolist() == [-1, -1] and torch.equal(r["pos"][0], p0[0]) and torch.equal(r["pos"][1], x) and torch.equal(r["b"], b0), (name, "stop", r)
    r = fuse_of(qf, [[0.0, 0.0]], b=[1.0], links={(0, 0): 1.0})                           # K = 1
    assert r["parent"].tolist() == [-1] and torch.equal(r["pos"], torch.zeros(1, 2, dtype=F64)) and float(r["b"][0]) == 1.0, r
    # an invalid token neither fuses nor is a parent: i at the origin (b 1), p valid (b 0.5), q invalid and sure (b 0.01), r invalid beside p
    pos = [[0.0, 0.0], [0.4, 2.0], [-0.3, -1.5], [0.5, 4.0]]
    r = fuse_of(qf, pos, b=[1.0, 0.5, 0.01, 1.0], links={(0, 1): 1.0, (0, 2): 1.0, (1, 3): 1.0}, valid=[True, True, False, False])
    assert r["parent"].tolist() == [1, -1, -1, -1] and near(r["pos"][0], [0.32, 0.0]) and abs(float(r["b"][0]) - 5 ** -0.5) < 1e-9, r   # u = 4 x -0.4 / 5
    assert torch.equal(r["pos"][1:], torch.tensor(pos[1:], dtype=F64)) and r["b"][1:].tolist() == [0.5, 0.01, 1.0], r


GATE_MUTANTS = [(name, [(old, new)]) for name, old, new in (
    ("link floor removed", "(g.detach() >= thr) & ", ""), ("window removed", "(rel.detach().norm(dim=-1) <= window) & ", ""),
    ("invalid token fuses", "valid[:, :, None] & ", ""), ("invalid neighbour is a parent", " & valid[:, None] & ", " & "),
    ("heading gate removed", " & (dd.detach() >= COS_MIN)", ""), ("line distance gate removed", " & (o.detach().abs() <= LAT_MAX)", ""))]


def test_fuse_gates():
    return kill(check_gates, QF, GATE_MUTANTS)


def check_parents(qf):
    # the sure token in the middle is the parent of both neighbours and fuses nothing: its line is x = 0
    pos = [[0.4, 0.0], [0.0, 2.0], [-0.3, 4.0]]
    r = fuse_of(qf, pos, b=[1.0, 0.1, 1.0], links={(0, 1): 1.0, (1, 2): 1.0})
    assert r["parent"].tolist() == [1, -1, 1] and torch.equal(r["pos"][1], torch.tensor(pos[1], dtype=F64)) and float(r["b"][1]) == 0.1, r
    assert near(r["pos"][:, 0], [0.4 / 101, 0.0, -0.3 / 101]), r
    # two linked neighbours that are both more certain: the more certain one is the parent (j2, not j1)
    r = fuse_of(qf, [[0.0, 0.0], [0.5, 2.0], [-0.5, -2.0]], b=[1.0, 0.3, 0.1], links={(0, 1): 1.0, (0, 2): 1.0})
    assert r["parent"].tolist() == [2, -1, -1] and near(r["pos"][0], [-100 * 0.5 / 101, 0.0]), r
    # equal scales fuse nothing, bit for bit, also over two rounds (the init state of the chain); a tie in the certainty is no parent
    g = torch.Generator().manual_seed(1)
    pos = torch.stack([0.3 * torch.randn(6, generator=g), torch.arange(6.0) * 1.0], -1).double()
    L = torch.ones(1, 6, 6, dtype=F64)
    for rounds in (1, 2):
        r = qf.fuse(pos[None], torch.tensor([[[0.0, 1.0]] * 6], dtype=F64), torch.full((1, 6), 0.7, dtype=F64), L, torch.ones(1, 6, dtype=torch.bool), rounds=rounds)
        assert torch.equal(r["pos"][0], pos) and r["parent"].eq(-1).all() and torch.equal(r["b"], torch.full((1, 6), 0.7, dtype=F64)), (rounds, r)
    # five tokens along a lane, the sure one in the middle: one round moves its two neighbours only, the next round the two beyond them (the window is 3 m)
    pos = [[0.5, 0.0], [0.4, 2.0], [0.0, 4.0], [-0.3, 6.0], [-0.4, 8.0]]
    b, links = [1.0, 1.0, 0.1, 1.0, 1.0], {(0, 1): 1.0, (1, 2): 1.0, (2, 3): 1.0, (3, 4): 1.0}
    r1 = fuse_of(qf, pos, b=b, links=links)
    P = torch.tensor(pos, dtype=F64)
    assert r1["parent"].tolist() == [-1, 2, -1, 2, -1] and all(torch.equal(r1["pos"][k], P[k]) for k in (0, 2, 4)) and (r1["pos"][[1, 3], 0] != P[[1, 3], 0]).all(), r1
    r2 = fuse_of(qf, pos, b=b, links=links, rounds=2)
    chained = fuse_of(qf, r1["pos"].tolist(), b=r1["b"].tolist(), links=links)                  # one more round from the result of the first
    assert torch.equal(r2["pos"], chained["pos"]) and torch.equal(r2["b"], chained["b"]), "a round fuses the previous round's values"
    assert r2["parent"][0] == 1 and r2["parent"][4] == 3 and (r2["pos"][[0, 4], 0] - r1["pos"][[0, 4], 0]).abs().min() > 0.1, r2
    assert torch.equal(r2["pos"][[1, 3]], r1["pos"][[1, 3]]), "the two fused tokens are not pulled by the unsure ones beyond them"


PARENT_MUTANTS = [("the least certain neighbour is the parent", [("torch.where(ok, cd[:, None, :], -1.0).argmax(-1, keepdim=True)", "torch.where(ok, -cd[:, None, :], -1e9).argmax(-1, keepdim=True)")]),
                  ("rounds ignored", [("for _ in range(rounds):", "for _ in range(1):")]),
                  ("a tie is a parent", [("(cd.gather(1, jbest[..., 0]) > cd)", "(cd.gather(1, jbest[..., 0]) >= cd)")])]


def test_fuse_parents():
    return kill(check_parents, QF, PARENT_MUTANTS)


def ref_fuse(pos, dirv, b, link, valid, window, thr, rounds):
    """the loop reference of `fuse` (numpy float64): per token, a loop over its neighbours"""
    pos, b = pos.copy(), b.copy()
    B, K = b.shape
    parent = np.full((B, K), -1)
    for _ in range(rounds):
        new_pos, new_b, parent = pos.copy(), b.copy(), np.full((B, K), -1)
        for f in range(B):
            for i in range(K):
                if not valid[f, i]:
                    continue
                ci, best = 1.0 / b[f, i] ** 2, None
                n = np.array([-dirv[f, i, 1], dirv[f, i, 0]])
                for j in range(K):
                    g, rel, dd = max(link[f, i, j], link[f, j, i]), pos[f, j] - pos[f, i], dirv[f, i] @ dirv[f, j]
                    o = n @ rel - (n @ dirv[f, j]) / max(dd, QF.COS_MIN) * (dirv[f, i] @ rel)
                    if j == i or not valid[f, j] or g < thr or np.linalg.norm(rel) > window or dd < QF.COS_MIN or abs(o) > QF.LAT_MAX:
                        continue
                    if best is None or 1.0 / b[f, j] ** 2 > best[0]:                            # the lowest index among equal certainties
                        best = (1.0 / b[f, j] ** 2, j, g, o)
                if best is not None and best[0] > ci:
                    w = best[2] * best[0]
                    new_pos[f, i], new_b[f, i], parent[f, i] = pos[f, i] + w * best[3] / (ci + w) * n, (ci + w) ** -0.5, best[1]
        pos, b = new_pos, new_b
    return pos, b, parent


def random_frames(seed=4, B=2, K=10):
    """B frames of K tokens along a winding lane (1.2 m apart, a sideways jitter, headings within about 20 degrees), mixed scales, random links, a few padded"""
    g = torch.Generator().manual_seed(seed)
    ang = 0.35 * torch.randn(B, K, generator=g, dtype=F64)
    pos = torch.stack([0.5 * torch.randn(B, K, generator=g, dtype=F64), 1.2 * torch.arange(K, dtype=F64).expand(B, K)], -1)
    dirv = torch.stack([ang.sin(), ang.cos()], -1)
    b = 0.15 + 1.05 * torch.rand(B, K, generator=g, dtype=F64)
    link = torch.rand(B, K, K, generator=g, dtype=F64) * (torch.rand(B, K, K, generator=g, dtype=F64) < 0.6)
    valid = torch.ones(B, K, dtype=torch.bool)
    valid[1, -2:] = False
    return pos, dirv, b, link, valid


def check_random(qf):
    """the vectorised fuse against the loop reference, rounds 1 and 2, on frames with padding; the dtype follows the input"""
    pos, dirv, b, link, valid = random_frames()
    for rounds in (1, 2):
        r = qf.fuse(pos, dirv, b, link, valid, window=3.0, thr=0.3, rounds=rounds)
        rp, rb, rpar = ref_fuse(pos.numpy(), dirv.numpy(), b.numpy(), link.numpy(), valid.numpy(), 3.0, 0.3, rounds)
        assert (r["parent"].numpy() == rpar).all() and np.allclose(r["pos"].numpy(), rp, atol=1e-12) and np.allclose(r["b"].numpy(), rb, atol=1e-12), rounds
        assert r["parent"].dtype == torch.long and not r["parent"].requires_grad and int((rpar >= 0).sum()) >= 4, (rounds, int((rpar >= 0).sum()))
    r32 = qf.fuse(pos.float(), dirv.float(), b.float(), link.float(), valid)
    assert r32["pos"].dtype == torch.float32 and r32["b"].dtype == torch.float32 and r32["parent"].dtype == torch.long


RANDOM_MUTANTS = [("the offset of the neighbour taken the wrong way round", [("rel = pos[:, None] - pos[:, :, None]", "rel = pos[:, :, None] - pos[:, None]")]),
                  ("the parent's normal in the slope term", [("(n[:, :, None] * dirv[:, None]).sum(-1)", "(n[:, None] * dirv[:, None]).sum(-1)")])]


def test_fuse_random():
    return kill(check_random, QF, RANDOM_MUTANTS)


def check_grad(qf):
    """float64 gradcheck of the fused position and scale on position, heading, scale and link (the parent fixed in the neighbourhood: an index and masks have no
    gradient); the tokens permuted give the permuted result"""
    pos, dirv, b, link, valid = random_frames(seed=6, K=8)
    ins = tuple(x.clone().requires_grad_(True) for x in (pos, dirv, b, link))
    assert int((qf.fuse(pos, dirv, b, link, valid)["parent"] >= 0).sum()) >= 3
    ok = torch.autograd.gradcheck(lambda p, d, s, l_: tuple(qf.fuse(p, d, s, l_, valid, rounds=2)[k] for k in ("pos", "b")), ins, eps=1e-6, atol=1e-6, rtol=1e-4, raise_exception=False)
    assert ok, "gradcheck"
    perm = torch.tensor([3, 0, 7, 5, 1, 6, 2, 4])
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(8)
    r, rp = qf.fuse(pos, dirv, b, link, valid), qf.fuse(pos[:, perm], dirv[:, perm], b[:, perm], link[:, perm][:, :, perm], valid[:, perm])
    par = torch.where(r["parent"][:, perm] >= 0, inv[r["parent"][:, perm].clamp_min(0)], torch.tensor(-1))
    assert torch.allclose(rp["pos"], r["pos"][:, perm], atol=1e-12) and torch.allclose(rp["b"], r["b"][:, perm], atol=1e-12) and torch.equal(rp["parent"], par), "permutation"


GRAD_MUTANTS = [("no gradient to the link", [("g = torch.maximum(link, link.transpose(1, 2))", "g = torch.maximum(link, link.transpose(1, 2)).detach()")]),
                ("no gradient to the scales", [("(c + w) ** -0.5", "(c.detach() + w) ** -0.5")])]


def test_fuse_grad():
    return kill(check_grad, QF, GRAD_MUTANTS)


# ------------------------------------------------------------------------------------------------------------------------------ the curve loss and the anchor
K6 = 6
GT = (np.stack([np.zeros(41), np.arange(-10.0, 10.01, 0.5)], 1), np.tile([0.0, 1.0], (41, 1)))        # one lane along y at x = 0, a point every 0.5 m
LINES = [GT]
UP = torch.tensor([0.0, 1.0])
POS6 = torch.tensor([[0.0, 0.0], [0.0, 2.0], [0.0, 4.0], [5.0, 0.0], [5.0, 2.0], [0.0, -2.0]])


def head_out(rows, K=K6, valid=None):
    """the head's output dict for the curve loss: rows {(class, source): {destination: p}}, the rest of a source's mass on none"""
    lp = torch.full((1, 2, K, K + 1), -1e4)
    lp[..., K] = 0.0
    for (c, i), row in rows.items():
        lp[0, c, i] = -1e4
        for j, v in row.items():
            lp[0, c, i, K if j == "none" else j] = math.log(v)
    return dict(logp=lp.requires_grad_(True), cand=torch.ones(1, 2, K, K, dtype=torch.bool) & ~torch.eye(K, dtype=torch.bool), scale=torch.full((1, K, K, 2), 1.0 / 3.0),
                valid=torch.ones(1, K, dtype=torch.bool) if valid is None else valid)


def sig(b, common=0.0, beta=0.5, K=K6):
    return dict(b=torch.full((1, K), float(b)) if not torch.is_tensor(b) else b, common=torch.tensor(float(common)), beta=beta)


def ref_curve(p0, h0, p1, h1, bi, bj, common, beta, s, lines_end=10.0):
    """numpy reference of one link with all its mass: the cost of `curve_loss` with sigma on the lane x = 0 (y in [-lines_end, lines_end], a point every 0.5 m, heading +y)
    -> (loss, curve_nll, curve_z, curve_b)"""
    p0, h0, p1, h1 = (np.asarray(x, float) for x in (p0, h0, p1, h1))
    c = np.linalg.norm(p1 - p0)
    q1, q2 = p0 + c * h0 / 3, p1 - c * h1 / 3
    cost, nll, z, bb = [], [], [], []
    for t in np.linspace(0.0, 1.0, s):
        x, y = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * q1 + 3 * (1 - t) * t ** 2 * q2 + t ** 3 * p1
        tx, ty = 3 * (1 - t) ** 2 * (q1 - p0) + 6 * (1 - t) * t * (q2 - q1) + 3 * t ** 2 * (p1 - q2)
        b = math.sqrt((1 - t) * bi ** 2 + t * bj ** 2 + common ** 2)
        r = min(math.sqrt(x * x + 1e-8), LCV.CAP)                                          # across the line only
        alo = min(max(abs(y - min(max(round(y * 2) / 2, -lines_end), lines_end)) - LCV.SLACK, 0.0), LCV.CAP)       # beyond the line's end: a plain distance
        cost.append(b ** (2 * beta) * (r / b + math.log(b)) + alo + LCV.DIR_W * (1 - ty / math.hypot(tx, ty)))
        nll.append(r / b + math.log(b))
        z.append(r / b)
        bb.append(b)
    return tuple(float(np.mean(v)) for v in (cost, nll, z, bb))


def one_link(lcv, p0, p1, sigma, s=LCV.S, h=(0.0, 1.0)):
    """curve_loss of the one link 0 -> 1 (all its mass) between tokens at p0 and p1 with heading h"""
    pos = POS6.clone()
    pos[0], pos[1] = torch.tensor(p0), torch.tensor(p1)
    dirv = UP.expand(K6, 2).clone()
    dirv[0] = dirv[1] = torch.tensor(h)
    return lcv.curve_loss(head_out({(0, 0): {1: 1.0}}), pos[None], dirv[None], LINES, s=s, sigma=sigma)


def check_curve(lcv):
    # b = 1, common 0, beta 0.5: the NLL is the distance of D182 when no sample lies beyond a line's end (on the line, 0.2 across, against the direction, far off)
    shifted = POS6 + torch.tensor([0.2, 0.0])
    for i, j, P, D, want in ((0, 1, POS6, UP.expand(K6, 2), 0.0), (0, 1, shifted, UP.expand(K6, 2), 0.2), (1, 0, POS6, -UP.expand(K6, 2), 2 * lcv.DIR_W), (3, 4, POS6, UP.expand(K6, 2), lcv.CAP)):
        got = lcv.curve_loss(head_out({(0, i): {j: 1.0}}), P[None], D[None].clone(), LINES, sigma=sig(1.0))[0].item()
        old = lcv.curve_loss(head_out({(0, i): {j: 1.0}}), P[None], D[None].clone(), LINES)[0].item()
        assert abs(got - old) < 2e-5 and abs(got - want) < 2e-3, (i, j, got, old, want)
    # the NLL form by hand: 0.2 across with b = 0.3 everywhere: r + b log b (the direction term of a parallel link is 0)
    got, info = one_link(lcv, (0.2, 0.0), (0.2, 2.0), sig(0.3))
    assert abs(float(got) - (0.2 + 0.3 * math.log(0.3))) < 2e-4 and abs(info["curve_b"] - 0.3) < 1e-6 and abs(info["curve_z"] - 0.2 / 0.3) < 1e-4, (float(got), info)
    assert abs(info["curve_nll"] - (0.2 / 0.3 + math.log(0.3))) < 1e-4 and abs(info["curve_lat"] - 0.2) < 1e-4, info
    # the scale along a link: from b_i at the source to b_j at the destination, plus the common term in quadrature (b(0) = 0.1, b(0.5) = 0.3606, b(1) = 0.5)
    got, info = one_link(lcv, (0.2, 0.0), (0.2, 2.0), dict(b=torch.tensor([[0.1, 0.5, 0.3, 0.3, 0.3, 0.3]]), common=torch.tensor(0.0), beta=0.5), s=3)
    assert abs(info["curve_b"] - (0.1 + math.sqrt(0.13) + 0.5) / 3) < 1e-6 and abs(float(got) - ref_curve((0.2, 0), (0, 1), (0.2, 2), (0, 1), 0.1, 0.5, 0.0, 0.5, 3)[0]) < 2e-5, info
    # the numpy reference: the scale asymmetric, a common term, r growing along the link; and a link beyond the end of the line (alo a plain distance), another beta
    for p0, p1, bi, bj, cm, beta, s in (((0.0, 0.0), (0.4, 2.0), 0.1, 0.5, 0.2, 0.5, 8), ((0.1, 11.0), (0.1, 13.0), 0.3, 0.3, 0.05, 0.25, 8), ((0.0, 0.0), (0.4, 2.0), 0.5, 0.1, 0.0, 0.5, 5)):
        sg = dict(b=torch.tensor([[bi, bj, 0.3, 0.3, 0.3, 0.3]]), common=torch.tensor(cm), beta=beta)
        got, info = one_link(lcv, p0, p1, sg, s=s)
        want = ref_curve(p0, (0, 1), p1, (0, 1), bi, bj, cm, beta, s)
        assert abs(float(got) - want[0]) < 3e-5 and all(abs(info[k] - w) < 3e-5 for k, w in zip(("curve_nll", "curve_z", "curve_b"), want[1:])), (p0, p1, float(got), info, want)
    # the gradient on a position is the one of the distance (the sign of the miss) whatever b is
    def grad_pos(sigma):
        P = shifted.clone().requires_grad_(True)
        lcv.curve_loss(head_out({(0, 0): {1: 1.0}}), P[None], UP.expand(1, K6, 2).clone(), LINES, sigma=sigma)[0].backward()
        return P.grad
    g0 = grad_pos(None)
    assert float(g0[0, 0]) > 0 and float(g0[1, 0]) > 0
    for b in (0.3, 1.0, 2.0):
        assert torch.allclose(grad_pos(sig(b)), g0, atol=2e-5, rtol=2e-4), (b, grad_pos(sig(b)), g0)
    # d loss / d b = 1 - r / b (the two ends of a parallel link at r = 0.2 together)
    bt = torch.full((1, K6), 0.3, requires_grad=True)
    lcv.curve_loss(head_out({(0, 0): {1: 1.0}}), shifted[None], UP.expand(1, K6, 2).clone(), LINES, sigma=dict(b=bt, common=torch.tensor(0.0), beta=0.5))[0].backward()
    assert abs(float(bt.grad[0, :2].sum()) - (1 - 0.2 / 0.3)) < 1e-3 and float(bt.grad[0, 2:].abs().sum()) == 0.0, bt.grad
    # no link: a zero loss that still has a graph, the info keys present
    z, iz = lcv.curve_loss(head_out({(0, 0): {1: 1.0}}, valid=torch.tensor([[False] + [True] * (K6 - 1)])), POS6[None], UP.expand(1, K6, 2).clone(), LINES, sigma=sig(0.3))
    assert float(z) == 0.0 and z.requires_grad and iz["curve_links"] == 0.0 and set(iz) >= {"curve_nll", "curve_b", "curve_z"}, iz


CURVE_MUTANTS = [(name, [(old, new)]) for name, old, new in (
    ("b_i at every sample", "ss[None] * bj[:, None] ** 2", "ss[None] * bi[:, None] ** 2"),
    ("the scale runs from b_j to b_i", "(1 - ss)[None] * bi[:, None] ** 2 + ss[None] * bj[:, None] ** 2", "ss[None] * bi[:, None] ** 2 + (1 - ss)[None] * bj[:, None] ** 2"),
    ("common term dropped", " + common ** 2).sqrt()", ").sqrt()"),
    ("r includes the distance along the line", "r = torch.sqrt(lat * lat + 1e-8).clamp(max=CAP).view(L, s)", "r = torch.sqrt(lat * lat + alo * alo + 1e-8).clamp(max=CAP).view(L, s)"),
    ("beta 0", 'nll_cost(pts, tan, G, TG, bs, sigma["beta"])', "nll_cost(pts, tan, G, TG, bs, 0.0)"))]


def test_curve_sigma():
    return kill(check_curve, LCV, CURVE_MUTANTS)


def check_wiring(lcv):
    """review S2: the b log b part of the NLL moves no mass between successors. Source 0 with two successors at the same place (the same curve, 0.2 across the line)
    whose scales are 0.1 and 0.8: the geometry is equal, so the link probabilities get NO gradient (with the link weight on b log b the old loss gave
    dL/dlogp = -/+ 0.0071 at p = 0.4 each: the successor whose scale lies nearer 0.37 was favoured); the scales still train; and the geometry still wires:
    a successor 0.4 m further off the line gets the positive gradient, the nearer one the negative"""
    pos, dirv = (POS6 + torch.tensor([0.2, 0.0]))[None], UP.expand(1, K6, 2).clone()
    pos[0, 2] = pos[0, 1]                                                                # token 2 sits where token 1 sits
    bt = torch.tensor([[0.3, 0.1, 0.8, 0.3, 0.3, 0.3]], requires_grad=True)
    out = head_out({(0, 0): {1: 0.4, 2: 0.4}})
    lcv.curve_loss(out, pos, dirv, LINES, sigma=dict(b=bt, common=torch.tensor(0.0), beta=0.5))[0].backward()
    assert float(out["logp"].grad.abs().max()) < 1e-7, out["logp"].grad[0, 0, 0]
    assert float(bt.grad[0, 1]) != 0.0 and float(bt.grad[0, 2]) != 0.0, bt.grad                # the scale gradient of the b log b part stays
    pos[0, 2] = pos[0, 1] + torch.tensor([0.4, 0.0])
    out = head_out({(0, 0): {1: 0.4, 2: 0.4}})
    lcv.curve_loss(out, pos, dirv, LINES, sigma=dict(b=torch.full((1, K6), 0.3), common=torch.tensor(0.0), beta=0.5))[0].backward()
    g = out["logp"].grad[0, 0, 0]
    assert float(g[1]) < -1e-3 < 1e-3 < float(g[2]), g


WIRING_MUTANTS = [("b log b carries the link weight", [("w.detach() * norm", "w * norm")]),
                  ("the scale part divided by the link mass with a gradient", [("src_cost + wn[has] / mass", "src_cost + wn[has] / ws[has]")]),
                  ("the scale part left in the link's cost", [("cost = laplace_fit(r, bs, beta) + alo.clamp", "cost = laplace_nll(r, bs, beta) + alo.clamp")])]


def test_curve_wiring():
    return kill(check_wiring, LCV, WIRING_MUTANTS)


def d182_toy():
    """a seeded frame pair for the recorded numbers of the D182 loss: 2 frames of 10 tokens (the second with 2 padded), a bent lane, and a bent lane with a crossing one"""
    g = torch.Generator().manual_seed(3)
    B, K = 2, 10
    pos = torch.randn(B, K, 2, generator=g) * 2.0
    ang = torch.rand(B, K, generator=g) * 6.2832
    dirv = torch.stack([ang.cos(), ang.sin()], -1)
    logp = torch.randn(B, 2, K, K + 1, generator=g).log_softmax(-1)
    cand = (torch.rand(B, 2, K, K, generator=g) > 0.3) & ~torch.eye(K, dtype=torch.bool)
    valid = torch.ones(B, K, dtype=torch.bool)
    valid[1, -2:] = False
    t = np.arange(-8.0, 8.01, 0.5)
    G0, TG0 = np.stack([t, 0.05 * t * t - 1.0], 1), np.stack([np.ones_like(t), 0.1 * t], 1)
    TG0 /= np.linalg.norm(TG0, axis=1, keepdims=True)
    G1, TG1 = np.stack([0.3 * t, t], 1), np.tile(np.array([0.3, 1.0]) / np.hypot(0.3, 1.0), (len(t), 1))
    return dict(logp=logp, cand=cand, scale=torch.rand(B, K, K, 2, generator=g) * 0.6 + 0.2, valid=valid), pos, dirv, [(G0, TG0), (np.concatenate([G0, G1]), np.concatenate([TG0, TG1]))]


# the loss, its info and the gradient sums of `curve_loss` of D182 on `d182_toy` (recorded with curves.py of before the sigma chain; CPU, float32, 2 threads)
D182 = dict(loss=1.6964085102081299, lat=1.308688223361969, links=54.0, gpos=0.363025426864624, gpos_abs=0.5678311586380005, gdir_abs=0.2242068350315094,
            glogp_abs=0.22922854125499725, cost_sum=58.8568115234375, d_sum=45.31525802612305)


def check_d182(lcv):
    """sigma=None is the loss of D182 bit for bit: the recorded numbers of a seeded toy, and `lane_cost` against its former text"""
    out, pos, dirv, lines = d182_toy()
    out["logp"], pos, dirv = out["logp"].requires_grad_(True), pos.requires_grad_(True), dirv.requires_grad_(True)
    loss, info = lcv.curve_loss(out, pos, dirv, lines)
    loss.backward()
    got = dict(loss=float(loss), lat=info["curve_lat"], links=info["curve_links"], gpos=float(pos.grad.sum()), gpos_abs=float(pos.grad.abs().sum()),
               gdir_abs=float(dirv.grad.abs().sum()), glogp_abs=float(out["logp"].grad.abs().sum()))
    assert set(info) == {"curve", "curve_lat", "curve_links"} and all(got[k] == D182[k] for k in got), (got, D182)
    g = torch.Generator().manual_seed(5)
    pts, tan = torch.randn(40, 2, generator=g) * 2, torch.randn(40, 2, generator=g)
    G, TG = (torch.as_tensor(x, dtype=torch.float32) for x in lines[1])
    cost, d = lcv.lane_cost(pts, tan, G, TG)
    assert float(cost.sum()) == D182["cost_sum"] and float(d.sum()) == D182["d_sum"], (float(cost.sum()), float(d.sum()))
    lat, alo, cos = lcv.lane_terms(pts, tan, G, TG)                                       # the former text of lane_cost, from the three terms
    d_ref = torch.sqrt(lat * lat + alo * alo + 1e-8).clamp(max=lcv.CAP)
    assert torch.equal(d, d_ref) and torch.equal(cost, d_ref + lcv.DIR_W * (1 - cos))


D182_MUTANTS = [("the cost of lane_cost shifted", [("return d + DIR_W * (1 - cos), d", "return d + DIR_W * (1 - cos) + 1e-6, d")]),
                ("the link mass of a source not held fixed", [("mass = ws.detach()[has]", "mass = ws[has]")])]


def test_curve_d182():
    return kill(check_d182, LCV, D182_MUTANTS)


def check_anchor(lcv):
    on, dirv = torch.tensor([[[0.0, 0.0]]]), UP.expand(1, 1, 2).clone()
    loss, info = lcv.anchor_loss(torch.tensor([[0.3]]), on, dirv, torch.ones(1, 1), LINES, 0.5)               # a token on the line: 0.3 (0 + log 0.3)
    assert abs(float(loss) - 0.3 * math.log(0.3)) < 2e-4 and abs(info["anchor"] - float(loss)) < 1e-9 and info["anchor_r"] < 2e-4, (float(loss), info)
    # 0.2 across: the gradient on the scale is 1 - r / b, on the position none (the anchor trains the scale only)
    bt, pos, dv = torch.tensor([[0.3]], requires_grad=True), torch.tensor([[[0.2, 0.0]]], requires_grad=True), dirv.clone().requires_grad_(True)
    loss, info = lcv.anchor_loss(bt, pos, dv, torch.ones(1, 1), LINES, 0.5)
    gb, gp, gd = torch.autograd.grad(loss, (bt, pos, dv), allow_unused=True)
    assert abs(float(gb) - (1 - 0.2 / 0.3)) < 1e-3 and (gp is None or float(gp.abs().max()) == 0.0) and (gd is None or float(gd.abs().max()) == 0.0), (gb, gp, gd)
    assert abs(info["anchor_z"] - 0.2 / 0.3) < 1e-3 and abs(info["anchor_r"] - 0.2) < 1e-3, info
    # the weights normalise per frame and the frames average; a token off the end of its line is a miss by its distance from the end (1.75 m: 2 m less the slack);
    # a token of weight 0 is out
    nll = lambda r, b: b * (r / b + math.log(b))  # noqa: E731
    pos = torch.tensor([[[0.2, 0.0], [0.5, 2.0], [0.0, 0.0]], [[0.0, 12.0], [3.0, 3.0], [0.0, 0.0]]])
    dirv = UP.expand(2, 3, 2).clone()
    bt = torch.tensor([[0.3, 0.8, 0.5], [0.4, 0.9, 0.5]])
    wt = torch.tensor([[1.0, 3.0, 0.0], [0.5, 0.0, 0.0]])
    loss, info = lcv.anchor_loss(bt, pos, dirv, wt, LINES * 2, 0.5)
    f0, f1 = (nll(0.2, 0.3) + 3 * nll(0.5, 0.8)) / 4, nll(1.75, 0.4)
    assert abs(float(loss) - (f0 + f1) / 2) < 2e-4, (float(loss), f0, f1)
    assert abs(info["anchor_r"] - ((0.2 + 3 * 0.5) / 4 + 1.75) / 2) < 2e-4 and abs(info["anchor_z"] - ((0.2 / 0.3 + 3 * 0.5 / 0.8) / 4 + 1.75 / 0.4) / 2) < 2e-3, info
    z, iz = lcv.anchor_loss(bt.clone().requires_grad_(True), pos, dirv, wt, [(np.zeros((0, 2)), np.zeros((0, 2)))] * 2, 0.5)       # no GT at all: zero, with a graph
    assert float(z) == 0.0 and z.requires_grad and iz["anchor"] == 0.0


ANCHOR_MUTANTS = [("position not detached", [("lane_terms(pos[f].detach().float(), dirv[f].detach().float(), G, TG)", "lane_terms(pos[f].float(), dirv[f].detach().float(), G, TG)")]),
                  ("weights not normalised", [("den = wf.sum().clamp_min(1e-12)", "den = torch.ones(())")]),
                  ("the distance along the line ignored", [("r = torch.sqrt(lat * lat + alo * alo + 1e-8).clamp(max=CAP)\n        b, wf", "r = torch.sqrt(lat * lat + 1e-8).clamp(max=CAP)\n        b, wf")])]


def test_anchor():
    return kill(check_anchor, LCV, ANCHOR_MUTANTS)


TESTS = [test_laplace, test_fuse_pair, test_fuse_gates, test_fuse_parents, test_fuse_random, test_fuse_grad, test_curve_sigma, test_curve_wiring, test_curve_d182, test_anchor]
if __name__ == "__main__":
    want = [n if n.startswith("test_") else "test_" + n for n in sys.argv[1:]]
    assert all(n in {t.__name__ for t in TESTS} for n in want), want
    killed = 0
    for t_ in TESTS:
        if not want or t_.__name__ in want:
            killed += t_()
    print(f"test_qfuse ok: laplace_nll, fuse (pair, gates, parents, rounds, loop reference, gradcheck, permutation), curve_loss with sigma (NLL against a numpy reference, scale "
          f"along the link, gradients) and without (D182 bit for bit), anchor_loss; {killed} mutants killed")
