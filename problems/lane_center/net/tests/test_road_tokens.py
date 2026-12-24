"""Tests of the sketch's context and road tokens (D200, PLAN_road_tokens.md; gate G2): `net/model/context.py`, the head's cross-attention `jtoken.RoadFuse`, their wiring into `lane_net.LaneNet` and
`training/train/jlive_train.py` (default off: the champion's network is untouched).

    python -P -m lane_center.net.tests.test_road_tokens            # the selftest (a toy `QGraph` on the CPU, no data, no GPU) and, when the champion's run and the caches exist, the real-data check
    python -P -m lane_center.net.tests.test_road_tokens selftest   # the selftest only
    python -P -m lane_center.net.tests.test_road_tokens real [--run E441.curves_s0] [--n 2]   # the champion's network + the new modules at 0 on real VAL frames: the same graph bit for bit

The selftest, by gate G2 of the plan: (a) with every output projection at 0 the tokens, the node-stage outputs and the head's output equal the network without the modules, bit for bit, in both modes
(attn: blocks 5 + 6; road: all); (b) with the projections moved, every new tensor but the named gap (the road loss's own heads: block 12's heads, block 14) receives a finite non-zero gradient from the lane loss,
those too with the road loss, and a planted fault (a loss that does not read the head) is caught by `jlive_train.ctx_reach`; (c) the cell-graph loss reaches the road heads; (d) no GT key reaches the new blocks (the head
reads the input keys and `rtok` only; `Context` reads the pyramid's outputs only); (e) a checkpoint with the modules reads back strictly (`LaneNet.from_checkpoint`), one with `ctx` args but no state is refused, a
champion checkpoint (no `ctx`) loads without them; the kill rules on records (`road_verdict`), the option checks of `jlive_train.parse_args`, the argv of phase R (`lane_train.phase_r_args`)."""
import copy
import os
import sys
import tempfile

import numpy as np
import torch

from lane_center.net.loss import loss_context as LRT
from lane_center.net.model import context as CX
from lane_center.net.model import jtoken as JK
from lane_center.net.model import lane_net as LN
from lane_center.net.model import qgraph as QG
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import road_cells as RC
from lane_center.training import bflc_paths as BP
from lane_center.training.train import jlive_train as JL
from lane_center.training.train import lane_train as LT

SOFT = ["mnms", 1.75, 0.1]
C4, C2 = 48, 48                                                    # the toy B' (width 16): feat4 = 3 w, feat2 = 3 w channels


def line(a, b):
    return np.linspace(a, b, int(np.hypot(*np.subtract(b, a))) + 1)


def crossing_targets(n=2):
    """the cell graph of a crossing of two straight roads, batched n times"""
    roads, succ = [line((-45, 0), (45, 0)), line((0, -45), (0, 45))], {0: [], 1: []}
    return RC.stack([RC.cell_graph(roads, succ, {}) for _ in range(n)])


def refuses(fn, text):
    try:
        fn()
    except (AssertionError, SystemExit, ValueError, KeyError) as e:
        assert text in str(e), f"refused, but with another text: {e}"
        return
    raise AssertionError(f"accepted although it must be refused ({text})")


def toy_b(seed=0):
    """a toy B' of width 16 as a checkpoint's `b_args` rebuild it (`qgraph.from_args`), with many valid tokens at the start"""
    torch.manual_seed(seed)
    m = QG.from_args(dict(width=16, soft_nms=SOFT))
    with torch.no_grad():
        m.nodes.head1.bias[0] = 3.0
    return m


def toy(seed=0, ctx=None, fuse=False, head_from=None, train_nodes=True):
    """a toy lane network: B' of width 16, the champion-architecture head; with `ctx` the context module, with `fuse` the head's cross-attention (its old tensors from `head_from`)"""
    b = toy_b(seed)
    torch.manual_seed(seed + 1)
    head = JK.JTokenHead(live_inputs=True, road_fuse=fuse)
    if head_from is not None:
        miss = head.load_state_dict(head_from.state_dict(), strict=False)
        assert not miss.unexpected_keys and all(k.startswith("rfuse.") for k in miss.missing_keys), miss
    head.set_step(JK.SWITCH + 1)
    return LN.LaneNet(b, head, K=64, train_nodes=train_nodes, ctx=ctx)


def lane_loss(net, x):
    no, tk = net.tokens(x)
    out = net.head(LN.head_batch(tk))
    return no, tk, out, out["logp"].float().exp().mean() + out["types"].float().square().mean() + out["scale"].float().mean()


def _t_zero(mode, fuse):
    """(a): the modules at their start change nothing"""
    x = torch.randn(2, 39, 200, 200).half()
    base = toy()
    ctx = CX.Context(mode=mode, c4=C4, c2=C2)
    net = toy(ctx=ctx, fuse=fuse, head_from=base.head)
    base.eval(), net.eval()
    with torch.no_grad():
        n0, t0 = base.tokens(x)
        n1, t1 = net.tokens(x)
        assert all(torch.equal(n0[k], n1[k]) for k in n0), f"{mode}: the node-stage outputs differ with the modules at 0"
        assert all(torch.equal(t0[k], t1[k]) for k in t0), f"{mode}: the tokens differ with the modules at 0"
        assert ("rtok" in t1) == (mode == "road") and ("road_cells" in n1) == (mode == "road")
        o0, o1 = base.head(LN.head_batch(t0)), net.head(LN.head_batch(t1))
        assert all(torch.equal(o0[k], o1[k]) for k in o0), f"{mode}: the head's output differs with the modules at 0"
    return net


def _t_reach():
    """(b), (c): gradients"""
    x = torch.randn(2, 39, 200, 200).half()
    base = toy()
    ctx = CX.Context(mode="road", c4=C4, c2=C2)
    net = toy(ctx=ctx, fuse=True, head_from=base.head).train()
    for p in (ctx.fuse.out.weight, ctx.fuse.out.bias, net.head.rfuse.o.weight, net.head.rfuse.o.bias):
        torch.nn.init.normal_(p, 0, 0.05)
    no, tk, out, loss = lane_loss(net, x)
    loss.backward(retain_graph=True)
    assert JL.ctx_reach(net, 0.0, 1) is None and JL.ctx_reach(net, 0.0, 50) is None, "the lane loss reaches every new tensor but the named gap"
    gap = sorted(net.ctx.reads_road_loss_only())
    assert gap and all(net.ctx.road.state_dict().get(n.split("road.", 1)[1]) is not None for n in gap), "the named gap is block 12's heads and block 14's wiring"
    assert all(dict(net.ctx.named_parameters())[n].grad is None or not bool(dict(net.ctx.named_parameters())[n].grad.ne(0).any()) for n in gap), "the road loss's own heads get nothing from the lane loss"
    why = JL.ctx_reach(net, 1.0, 50)
    assert why and "ctx.road." in why, "with the road loss in the loss, the gap tensors must hold a gradient: here they do not, so the check must say so"
    rt = crossing_targets()
    lr, info = LRT.road_cell_loss(no["road_cells"], rt)
    lr.backward()
    assert JL.ctx_reach(net, 1.0, 50) is None, "lane loss + road loss: every new tensor holds a gradient"
    assert all(np.isfinite(v) for v in info.values()) and info["total"] > 0
    # a planted fault: a loss that does not read the head leaves the cross-attention without a gradient
    net.zero_grad()
    no, tk = net.tokens(x)
    tk["tok"].float().square().mean().backward()
    why = JL.ctx_reach(net, 0.0, 1)
    assert why and "head.rfuse.o.weight" in why, f"a loss that does not read the head must be caught at step 1: {why}"
    assert JL.ctx_reach(net, 0.0, 7) is None, "the check acts at steps 1 and 50 only"
    assert len(net.ctx_params()) == len(list(ctx.parameters())) + len(list(net.head.rfuse.parameters())) and not {id(p) for p in net.head_params()} & {id(p) for p in net.ctx_params()}


def _t_inputs():
    """(d): no GT key reaches the new blocks"""
    x = torch.randn(2, 39, 200, 200).half()
    net = toy(ctx=CX.Context(mode="road", c4=C4, c2=C2), fuse=True, head_from=toy().head).eval()
    with torch.no_grad():
        no, tk = net.tokens(x)
        b = LN.head_batch(tk)
        assert sorted(b) == sorted(JK.INPUTS + ("rtok",)), sorted(b)
        full = dict(b, y=torch.ones(2, 64, 64), ytype=torch.ones(2, 64).long(), rcells=crossing_targets())      # GT keys beside the inputs: the forward must not read them
        o1, o2 = net.head(b), net.head(full)
    assert all(torch.equal(o1[k], o2[k]) for k in o1), "the head reads GT keys"
    refuses(lambda: net.head({k: v for k, v in b.items() if k != "rtok"}), "rtok")
    sig = CX.Context.forward.__code__.co_varnames[:CX.Context.forward.__code__.co_argcount]
    assert sig == ("self", "P"), "Context reads the pyramid's outputs only"


def _t_checkpoint():
    """(e)"""
    base = toy()
    ctx = CX.Context(mode="road", c4=C4, c2=C2)
    for p in (ctx.fuse.out.weight,):
        torch.nn.init.normal_(p, 0, 0.05)
    net = toy(ctx=ctx, fuse=True, head_from=base.head)
    args = dict(seed=0, ident="e292_a", live_inputs=True, ctx="road", none_weight=0.25)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "model.pt")
        ck = dict(state=net.head.state_dict(), args=args, steps=10, b_state=net.b.state_dict(), b_args=dict(width=16, soft_nms=SOFT), ctx_state=ctx.state_dict(), ctx_args=ctx.args)
        torch.save(ck, p)
        back, _ = LN.LaneNet.from_checkpoint(p, K=64)
        assert back.ctx is not None and back.head.rfuse is not None and all(torch.equal(v, back.ctx.state_dict()[k]) for k, v in ctx.state_dict().items())
        assert all(torch.equal(v, back.head.state_dict()[k]) for k, v in net.head.state_dict().items())
        x = torch.randn(2, 39, 200, 200).half()
        with torch.no_grad():
            net.eval()
            assert torch.equal(net.tokens(x)[1]["tok"], back.tokens(x)[1]["tok"]), "read back: the same tokens"
        from lane_center.tools.diagnose import ctx_ablate as AB                                       # the diagnostic copy with the new output projections at 0
        zero, done = AB.ablate(ck)
        assert sorted(done) == ["ctx.fuse.out.bias", "ctx.fuse.out.weight", "rfuse.o.bias", "rfuse.o.weight"] and float(ck["ctx_state"]["fuse.out.weight"].abs().sum()) > 0
        assert float(zero["ctx_state"]["fuse.out.weight"].abs().sum()) == 0 and float(zero["state"]["rfuse.o.weight"].abs().sum()) == 0
        torch.save(zero, p)
        z, _ = LN.LaneNet.from_checkpoint(p, K=64)
        with torch.no_grad():
            z.eval()
            assert torch.equal(z.tokens(x)[0]["e"], base.eval().tokens(x)[0]["e"]), "the ablated copy must give the champion's node stage back"
        torch.save(ck, p)
        torch.save({k: v for k, v in ck.items() if k not in ("ctx_state", "ctx_args")}, p)
        refuses(lambda: LN.LaneNet.from_checkpoint(p), "ctx_state")
        plain = {k: v for k, v in dict(ck, args=dict(args, ctx=None), state=base.head.state_dict()).items() if k not in ("ctx_state", "ctx_args")}
        torch.save(plain, p)
        assert LN.LaneNet.from_checkpoint(p)[0].ctx is None, "a champion checkpoint (no ctx) loads without the modules"


def _t_rules():
    r = JL.R_BY
    scratch = dict(r=[1.0] * 200 + [0.99] * (r - 200))
    assert JL.road_verdict(scratch, False) and "does not learn" in JL.road_verdict(scratch, False), "from scratch the road loss must fall by 20 %"
    assert JL.road_verdict(dict(r=[1.0] * 200 + [0.5] * (r - 200)), False) is None and JL.road_verdict(dict(r=[1.0] * (r - 1)), False) is None, "not before step R_BY"
    assert JL.road_verdict(dict(r=[1.0] * 200 + [1.4] * (r - 200)), True) is None and "rose" in JL.road_verdict(dict(r=[1.0] * 200 + [1.6] * (r - 200)), True)
    base = ["--name", "x", "--head-run", "h", "--train-nodes", "1"]
    for extra, text in ((["--road-weight", "1"], "need --ctx"), (["--ctx-init", "r"], "need --ctx"), (["--ctx", "attn", "--road-weight", "1"], "only with --ctx road"),
                        (["--ctx", "road", "--ctx-lr-mult", "0"], "> 0")):
        refuses(lambda e=extra: JL.parse_args(base + e), text)
    a = JL.parse_args(base + ["--ctx", "road", "--road-weight", "1", "--ctx-rounds", "2", "--ctx-lr-mult", "0.5"])
    assert (a.ctx, a.road_weight, a.ctx_rounds, a.ctx_lr_mult) == ("road", 1.0, 2, 0.5)
    refuses(lambda: CX.Context(mode="attn", rounds=3), "at most two")
    cfg = dict(name="E1_s0", seed=0, stage1=dict(ident="e292_a"), stage2=dict(ctx="road", ctx_rounds=None), phase_r=dict(steps=100, bs=16, lr=0.001, workers=2))
    assert LT.phase_r_args(cfg, "/x/stage2") == ["--name", "E1_s0/phase_r", "--seed", "0", "--ident", "e292_a", "--control-dir", "/x/stage2", "--steps", "100", "--bs", "16", "--lr", "0.001", "--workers", "2"]
    torch.manual_seed(5)
    w1 = CX.Context(mode="road").state_dict()
    torch.manual_seed(5)
    w2 = CX.Context(mode="road").state_dict()
    assert all(torch.equal(w1[k], w2[k]) for k in w1), "the start weights are a function of the seed"


def _t_axes():
    """the axes and grids the zero-start test cannot see: a transposed grid, a swapped along / across, a tiled upsampling, a wrong neighbour all leave the zero-start network unchanged"""
    ix, iy = 7, 3
    ctx = CX.Context(mode="road")
    seen = {}
    orig = ctx.fuse.forward

    def spy(feat2, ctx_grid, road_grid=None):
        seen["ctx"], seen["road"] = ctx_grid, road_grid
        return orig(feat2, ctx_grid, road_grid)
    ctx.fuse.forward = spy
    P = dict(feat4=torch.randn(1, 144, CX.GRID, CX.GRID), feat2=torch.randn(1, 144, 50, 50))
    ref = ctx.attn(P["feat4"])
    _, road = ctx(P)
    assert torch.allclose(seen["ctx"][0, :, ix, iy], ref[0, ix * CX.GRID + iy], atol=1e-5), "MapFuse's context grid: [ix, iy] = cell ix * 25 + iy"
    assert torch.allclose(seen["road"][0, :, ix, iy], road["tok"][0, ix * CX.GRID + iy], atol=1e-5), "MapFuse's road grid: [ix, iy] = cell ix * 25 + iy"
    # the road tokens' heads and the connection estimate
    rtk = CX.Context(mode="road").road
    with torch.no_grad():
        rtk.embed[-1].weight.zero_()
        rtk.embed[-1].bias.zero_()
        rtk.read.weight.zero_()
        rtk.read.weight[0, 0] = 1.0
        rtk.read.bias.zero_()
        for m in (rtk.nb_i, rtk.nb_o, rtk.sa.o, rtk.sa.ffn[-1]):
            m.weight.zero_()
            m.bias.zero_()
        rtk.nb_j.weight.zero_()
        rtk.nb_j.weight[0, 0] = 1.0
        rtk.nb_k.weight.zero_()
        rtk.nb_o.weight[0, 0] = 1.0
        c4 = torch.zeros(1, CX.N, CX.D)
        c4[0, :, 0] = torch.arange(CX.N).float() / 100.0
        _, out = rtk(c4)
    assert torch.allclose(out["exist"][0], c4[0, :, 0].view(CX.GRID, CX.GRID), atol=1e-6), "RoadTokens: exist[ix, iy] reads cell ix * 25 + iy"
    for k, (dx, dy) in enumerate(RC.NEIGH):
        want = torch.nn.functional.gelu(torch.tensor(((ix + dx) * CX.GRID + iy + dy) / 100.0)).item()
        assert abs(float(out["succ"][0, k, ix, iy]) - want) < 1e-4, f"succ channel {k} must read the neighbour NEIGH[{k}] = {(dx, dy)}"
    # nearest upsampling: a 4 m cell covers the 2 m cells 2 ix, 2 ix + 1 and 2 iy, 2 iy + 1 of the same -50 m origin
    g = torch.arange(CX.N, dtype=torch.float32).view(1, 1, CX.GRID, CX.GRID)
    up = CX.up2(g)
    assert up[0, 0, 2 * ix, 2 * iy] == up[0, 0, 2 * ix + 1, 2 * iy + 1] == g[0, 0, ix, iy] and up[0, 0, 2 * ix + 2, 2 * iy] == g[0, 0, ix + 1, iy]
    # block 5: the 4 m features at [ix, iy] reach the token of cell ix * 25 + iy (rounds made the identity), and the attention is a softmax over the KEYS (a constant v comes back unchanged)
    att = CX.ContextAttn(c4=8, d=CX.D, rounds=1)
    with torch.no_grad():
        for m in (att.rounds[0].o, att.rounds[0].ffn[-1]):
            m.weight.zero_()
            m.bias.zero_()
        f4 = torch.zeros(1, 8, CX.GRID, CX.GRID)
        base4 = att(f4)[0]
        f4[0, 2, ix, iy] = 5.0
        moved = (att(f4)[0] - base4).abs().sum(-1)
        assert int(moved.argmax()) == ix * CX.GRID + iy and int((moved > 1e-6).sum()) == 1, "ContextAttn: the features at [ix, iy] must reach the token of cell ix * 25 + iy only"
        cs = CX.CellSelf()
        cs.ffn[-1].weight.zero_()
        cs.ffn[-1].bias.zero_()
        cs.qkv.weight[2 * CX.D:].zero_()
        cs.qkv.bias[2 * CX.D:] = 1.0
        cs.o.weight.copy_(torch.eye(CX.D))
        cs.o.bias.zero_()
        xx = torch.randn(1, CX.N, CX.D)
        step = cs(xx) - xx
        assert torch.allclose(step, step[:, :1].expand_as(step), atol=1e-5), "CellSelf: the attention weights of a query must sum to 1 over the keys (a constant v comes back unchanged)"
    # RoadFuse: with q = k = 0 the attention is the geometry window only; a token at the origin: the peak of head h lies mu_h ahead of it in its own frame
    fz = CX.RoadFuse()
    with torch.no_grad():
        fz.q.weight.zero_()
        fz.q.bias.zero_()
        fz.k.weight.zero_()
        fz.v.weight.copy_(torch.eye(CX.D))
        fz.v.bias.zero_()
        fz.o.weight.copy_(torch.eye(CX.D))
        fz.o.bias.zero_()
        cent = CX.cell_centres()
        for name, d, axis in (("+y", (0.0, 1.0), 1), ("+x", (1.0, 0.0), 0)):
            for h in range(4):
                rel = cent - torch.zeros(2)
                along = (rel * torch.tensor(d)).sum(-1)
                across = rel[:, 1] * d[0] - rel[:, 0] * d[1]
                geo = -0.5 * (((along - fz.mu[h]) / fz.log_sa[h].exp()) ** 2 + (across / fz.log_sc[h].exp()) ** 2)
                peak = int(geo.argmax())
                assert abs(float(along[peak]) - float(fz.mu[h])) <= 2.0 + 1e-6 and abs(float(across[peak])) < 1e-6, f"head {h}, heading {name}: the window must peak mu ahead on the heading"
        pos, dv = torch.tensor([[[7.0, -11.0]]]), torch.tensor([[[0.6, 0.8]]])
        rt = torch.randn(1, CX.N, CX.D)
        got = fz(torch.randn(1, 1, CX.D), pos, dv, rt)
        kv = fz.lnk(rt)
        v = fz.v(kv).view(1, CX.N, 4, 16).transpose(1, 2)
        rel = cent[None, None] - pos[:, :, None]
        along = (rel * dv[:, :, None]).sum(-1)
        across = rel[..., 1] * dv[:, :, None][..., 0] - rel[..., 0] * dv[:, :, None][..., 1]
        geo = -0.5 * (((along[..., None] - fz.mu) / fz.log_sa.exp()) ** 2 + (across[..., None] / fz.log_sc.exp()) ** 2)
        want = (geo.permute(0, 3, 1, 2).softmax(-1) @ v).transpose(1, 2).reshape(1, 1, CX.D)
    assert torch.allclose(got, want, atol=1e-5), f"RoadFuse is not the geometry attention: {float((got - want).abs().max())}"
    # the start weights: the self-attention of the arms ctx / roadnosup / road is the same for one seed, whatever else the module holds
    a1, a2 = CX.Context(mode="attn", seed=11), CX.Context(mode="road", seed=11)
    assert all(torch.equal(v, a2.attn.state_dict()[k]) for k, v in a1.attn.state_dict().items()), "the attn start weights depend on the mode"
    assert not torch.equal(CX.Context(mode="attn", seed=12).attn.state_dict()["proj.weight"], a1.attn.state_dict()["proj.weight"])


def _t_rtok_path():
    """the lane loss reaches the road tokens through the cross-attention alone (only `rfuse.o` off zero: the map fusion carries nothing)"""
    base = toy()
    net = toy(ctx=CX.Context(mode="road", c4=C4, c2=C2), fuse=True, head_from=base.head).train()
    torch.nn.init.normal_(net.head.rfuse.o.weight, 0, 0.05)
    x = torch.randn(2, 39, 200, 200).half()
    lane_loss(net, x)[3].backward()
    dead = [n for n, p in net.named_parameters() if n.startswith(("ctx.road.embed", "ctx.road.sa", "ctx.attn")) and (p.grad is None or not bool(p.grad.ne(0).any()))]
    assert not dead, f"the cross-attention does not carry the lane loss to the road tokens: {dead[:4]}"


class _Run:
    def log(self, *a):
        pass


def _t_hook():
    """the trainer's hook on a toy Joint: the kill rules `ctx_reach` through `cur['i']`, the clip group, the logged numbers"""
    def make(road_w=0.0, mode="road"):
        torch.manual_seed(1)
        head = JK.JTokenHead(live_inputs=True, road_fuse=mode == "road")
        head.set_step(JK.SWITCH + 1)
        j = JL.Joint(toy_b(0), head, 64, True, False, ctx=CX.Context(mode=mode, c4=C4, c2=C2))
        opt = torch.optim.AdamW([dict(params=j.head_params() + j.trainable()), dict(params=j.ctx_params(), lr_mult=3.0)], lr=1e-4)
        return j, opt, JL.StepHook(_Run(), j, road_w)

    x = torch.randn(2, 39, 200, 200).half()

    def step(j, opt, hook, i, logged, kind="lane", info=None):
        opt.zero_grad(set_to_none=True)
        no, tk = j.tokens(x)
        out = j.head(LN.head_batch(tk))
        loss = out["logp"].float().exp().mean() + out["types"].float().square().mean() + out["scale"].float().mean() if kind == "lane" else tk["tok"].float().square().mean()
        loss.backward()
        hook.cur = dict(i=i, info={} if info is None else info, gb=None, logged=logged)
        hook(opt, (), {})

    def move(j):
        rf = j.head.rfuse
        for p in (j.ctx.fuse.out.weight, j.ctx.fuse.out.bias) + ((rf.o.weight, rf.o.bias) if rf is not None else ()):
            torch.nn.init.normal_(p, 0, 1e-3)
    j, opt, hook = make()
    step(j, opt, hook, 1, False)                                                                   # step 1: the zero projections hold a gradient
    move(j)
    info = {}
    step(j, opt, hook, 50, True, info=info)                                                        # step 50 with road_weight 0: the gap is allowed
    assert {"gn_ctx", "clip_ctx", "proj_norm"} <= set(info) and info["proj_norm"] > 0, sorted(info)
    j, opt, hook = make()
    try:
        step(j, opt, hook, 1, False, "nohead")
        raise AssertionError("a loss that does not read the head was not killed at step 1")
    except JL.Kill as e:
        assert "head.rfuse.o" in str(e), e
    j, opt, hook = make(road_w=1.0)
    move(j)
    try:
        step(j, opt, hook, 50, False)
        raise AssertionError("road_weight 1 without the road loss in the backward was not killed at step 50")
    except JL.Kill as e:
        assert "ctx.road" in str(e), e
    j, opt, hook = make(mode="attn")
    step(j, opt, hook, 1, False)
    move(j)
    step(j, opt, hook, 50, False)
    # the record: the road loss's list exists only where the road tokens are
    assert "r" not in JL.Joint(toy_b(0), JK.JTokenHead(live_inputs=True), 64, True, False).rec and "r" not in j.rec and "r" in make()[0].rec


def _t_delta():
    """E463: `MapFuse` keeps the sizes of its last delta only with `track` (`fuse_delta` of the trainer = delta over feat2): the delta is exactly 0 at the start, the norms are those of a non-zero projection by hand, and without `track` nothing is kept"""
    f = CX.MapFuse(c2=16, d=8)
    f2, g = torch.randn(2, 16, 50, 50), torch.randn(2, 8, 25, 25)
    assert f.last is None
    f(f2, g)
    assert f.last is None, "nothing is kept without track"
    f.track = True
    out = f(f2, g)
    assert torch.equal(out, f2) and float(f.last["delta_norm"]) == 0.0 and abs(float(f.last["x_norm"]) - float(f2.norm())) < 1e-3 * float(f2.norm()), "the zero start: no delta"
    torch.nn.init.normal_(f.out.weight, std=0.1)
    out = f(f2, g)
    d = float((out - f2).norm())
    assert d > 0 and abs(float(f.last["delta_norm"]) - d) < 1e-4 * d and not f.last["delta_norm"].requires_grad, "the delta's norm by hand, detached"


def selftest():
    CX._selftest()
    _t_delta()
    for mode, fuse in (("attn", False), ("road", True)):
        _t_zero(mode, fuse)
    _t_reach()
    _t_inputs()
    _t_axes()
    _t_rtok_path()
    _t_hook()
    _t_checkpoint()
    _t_rules()
    print("test_road_tokens selftest ok")


def real(run="E441.curves_s0", n=2):
    """the champion's network with the modules at their start on real VAL frames: the same tokens and the same head output bit for bit (the GATE G2 a on the real B')"""
    path = os.path.join(BP.RUNS, run, "model.pt")
    if not os.path.exists(path):
        print(f"real check skipped: {path} is not there")
        return
    base, ck = LN.LaneNet.from_checkpoint(path)
    ds = LLD.LiveData("val", ck["args"]["seed"], ck["args"].get("ident") or "e292_a", tables=False, carried=base.b.carried)
    x = torch.stack([ds[i]["x"] for i in range(n)])
    head = LN.build_head(dict(ck["args"], ctx="road"))
    miss = head.load_state_dict(ck["state"], strict=False)
    assert not miss.unexpected_keys and all(k.startswith("rfuse.") for k in miss.missing_keys), miss
    net = LN.LaneNet(copy.deepcopy(base.b), head, K=base.K, ctx=CX.Context(mode="road"), out_snap=base.out_snap, nms=base.nms).eval()
    with torch.no_grad():
        t0, t1 = base.tokens(x)[1], net.tokens(x)[1]
        assert all(torch.equal(t0[k], t1[k]) for k in t0), "real frames: the tokens differ with the modules at 0"
        o0, o1 = base.head(LN.head_batch(t0)), net.head(LN.head_batch(t1))
        assert all(torch.equal(o0[k], o1[k]) for k in o0), "real frames: the head's output differs with the modules at 0"
    print(f"real check ok: {run}, {n} VAL frames, tokens and head output bit for bit, context module {sum(p.numel() for p in net.ctx.parameters()) / 1e6:.3f} M + rfuse "
          f"{sum(p.numel() for p in head.rfuse.parameters()) / 1e6:.3f} M parameters")


def main(argv):
    if argv[:1] == ["real"]:
        run, n = (argv[argv.index("--run") + 1] if "--run" in argv else "E441.curves_s0"), int(argv[argv.index("--n") + 1]) if "--n" in argv else 2
        real(run, n)
        return 0
    selftest()
    if argv[:1] != ["selftest"]:
        real()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
