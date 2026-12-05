"""Tests of the road nodes beside the lane tokens (E473): the slot targets (`net/prep/road_nodes.py`), the road branch and the joint layers
(`net/model/road_nodes.py`, `jtoken.JointLayer`), their wiring into `lane_net`, the loss (`net/loss/loss_road_nodes.py`), the options of the trainer and the
road graph of the diagnostic (`tools/diagnose/road_nodes_eval.py`). All off by default.

    python -P -m lane_center.net.tests.test_road_nodes      # CPU, toy networks; the GT tool's road signature is read, no frame data

targets    slots, types, links on a hand-built road graph (a fork, a connection of length 0)
loss       the link targets against a brute force; every part against a per-frame numpy reference
off        without road nodes no module and no output of theirs; with them the lane-side random start (head, B', the CPU generator after the build) is that
           of the network without, and with no joint layer the lane outputs are that network's bit for bit
blocked    the lane outputs do not move when the road nodes are changed (open: they do), also in a frame without a valid lane token
gradients  both arms: the road loss reaches every road-side tensor and no lane tensor, not the pyramid, not the node head; the lane loss reaches the lane halves
           of the joint layers and, only when open, the road side, never the slot head (the road nodes' scores)
trainer   a few steps of both arms through `jlive_train.train`: the groups, the logged numbers, the record of the kill rule, model.pt read back, a predict
graph      the road graph of the diagnostic on three nodes"""
import json
import math
import os
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                             # the CPU only: `train` takes the GPU when it sees one

import numpy as np  # noqa: E402
import torch  # noqa: E402

import GtGenerator  # noqa: E402
from lane_center.net.loss import loss_road_nodes as LRN  # noqa: E402
from lane_center.net.model import jtoken as JK  # noqa: E402
from lane_center.net.model import lane_net as LN  # noqa: E402
from lane_center.net.model import qgraph as QG  # noqa: E402
from lane_center.net.model import road_nodes as RN  # noqa: E402
from lane_center.net.prep import road_nodes as RNP  # noqa: E402
from lane_center.net.tests import test_jlive_train as TJ  # noqa: E402  (its toy world and toy trainer)
from lane_center.tools.diagnose import road_nodes_eval as RNE  # noqa: E402
from lane_center.training import bflc_paths as BP  # noqa: E402
from lane_center.training.train import jlive_train as JL  # noqa: E402

SOFT = ["mnms", 1.75, 0.1]
D, FFN = 40, 56                                                                     # a width divisible by 4 only
ON = dict(road_nodes=1, road_joint=2, road_cross="open")


def line(a, b):
    return np.linspace(a, b, int(np.hypot(*np.subtract(b, a))) + 1)


def slot(ix, iy, sector):
    return (ix * 25 + iy) * 4 + sector


def fork_graph():
    """a road to the north that forks into one to the north and one to the east, cell by cell (cell ix spans [-50 + 4 ix, -46 + 4 ix) m)"""
    roads = [line((1, -22), (1, -2)), line((1, 6), (1, 26)), line((9, 2), (29, 2))]
    return roads, {0: [1, 2], 1: [], 2: []}, {(0, 1): line((1, -2), (1, 6)), (0, 2): line((1, -2), (9, 2))}


def refuses(fn, text):
    try:
        fn()
    except (AssertionError, SystemExit) as e:
        assert text in str(e), f"refused, but not for {text!r}: {e}"
        return
    raise AssertionError(f"accepted although it must be refused ({text})")


# ------------------------------------------------------------------------------------------------------------------------------ targets
def _t_targets():
    t = RNP.slot_targets(*fork_graph())
    r0, r1, r2 = [slot(12, y, 1) for y in range(7, 13)], [slot(12, y, 1) for y in range(14, 20)], [slot(x, 13, 0) for x in range(14, 20)]
    east = [slot(12, 12, 0), slot(13, 12, 0), slot(14, 12, 0), slot(14, 13, 0)]      # the connection into the east road: 27 degrees = sector 0
    want = sorted(set(r0 + r1 + r2 + east + [slot(12, 13, 1)]))
    assert t["exist"].nonzero().flatten().tolist() == want, "the occupied slots"
    s = slot(12, 9, 1)                                                              # y in [-14, -10): the samples -14 .. -10.5, x = 1, cell centre (0, -12)
    assert torch.allclose(t["off"][s], torch.tensor([1.0, -0.25]), atol=1e-5) and torch.allclose(t["dirv"][s], torch.tensor([0.0, 1.0]), atol=1e-5), (t["off"][s], t["dirv"][s])
    assert torch.allclose(RNP.slot_centres()[s], torch.tensor([0.0, -12.0])) and float(t["dirv"][r2[2]][0]) > 0.999
    kinds = {x: 0 for x in range(RNP.SLOTS)}
    kinds.update({x: 1 for x in want})
    kinds.update({r0[0]: 6, r0[-1]: 2, r1[0]: 5, r1[-1]: 6, r2[0]: 5, r2[-1]: 6})    # boundary, fork (before entry), exit, boundary
    assert t["type"].tolist() == [kinds[x] for x in range(RNP.SLOTS)], [(x, int(t["type"][x]), kinds[x]) for x in want if int(t["type"][x]) != kinds[x]]
    chain = lambda c: set(zip(c, c[1:]))  # noqa: E731
    links = chain(r0) | chain(r1) | chain(r2) | chain([r0[-1], slot(12, 13, 1), r1[0]]) | chain([r0[-1]] + east)
    assert {tuple(x) for x in t["links"].tolist()} == links, "links"
    two = {(a, c) for a, b in links for b2, c in links if b == b2 and a != c and (a, c) not in links}
    assert {tuple(x) for x in t["links2"].tolist()} == two and (r0[-1], r1[0]) in two, "two further"
    assert t["samples"].shape[1] == 4 and np.allclose(np.linalg.norm(t["samples"][:, 2:].numpy(), axis=1), 1.0, atol=1e-5)
    # a connection of length 0 (two roads meet in one point): no slot of its own, the roads linked directly; a meet is neither an entry nor an exit
    a, b = line((21, -30), (21, -10)), line((21, -10), (1, -10))                      # north, then west
    t = RNP.slot_targets([a, b], {0: [1], 1: []}, {(0, 1): np.array([(21.0, -10.0), (21.0, -10.0)])})
    north, west = slot(17, 10, 1), slot(17, 10, 2)
    assert t["exist"][slot(17, 10, 0)] == 0 and [north, west] in t["links"].tolist() and int(t["type"][north]) == 1 and int(t["type"][west]) == 1, t["links"].tolist()
    # the same two roads joined by a connection way (more than two points): the end of the first is an entry, the start of the second an exit
    t = RNP.slot_targets([a, line((21, -6), (1, -6))], {0: [1], 1: []}, {(0, 1): np.array([(21.0, -10.0), (21.0, -8.0), (21.0, -6.0)])})
    assert int(t["type"][slot(17, 10, 1)]) == 4 and int(t["type"][slot(17, 11, 2)]) == 5, t["type"].nonzero().flatten().tolist()
    # types: a merge wins over an exit; the empty graph gives empty targets
    t = RNP.slot_targets([line((1, -20), (1, -2)), line((-11, 2), (-2, 2)), line((1, 6), (1, 20))], {0: [2], 1: [2], 2: []},
                         {(0, 2): line((1, -2), (1, 6)), (1, 2): np.array([(-2.0, 2.0), (1.0, 6.0)])})
    assert int(t["type"][slot(12, 14, 1)]) == 3
    t = RNP.slot_targets([], {}, {})
    assert not t["exist"].any() and t["links"].shape == (0, 2) and t["links2"].shape == (0, 2) and t["samples"].shape == (0, 4)


# ------------------------------------------------------------------------------------------------------------------------------ the loss
def _random_case(seed, B=3, R=96):
    """B frames: the slot targets of random roads, road nodes at true slots, their neighbour slots and anywhere, random model outputs near the truth"""
    rng = np.random.RandomState(seed)
    items, sel = [], []
    for f in range(B):
        start = [rng.uniform(-30, 30, 2) for _ in range(3)]
        roads = [line(start[0], start[0] + (0, 18)), line(start[0] + (0, 22), start[0] + (0, 40)), line(start[1], start[1] + (18, 6)), line(start[2], start[2] - (15, 9))]
        succ, curves = {0: [1], 1: [], 2: [], 3: []}, {(0, 1): line(start[0] + (0, 18), start[0] + (0, 22))}
        t = RNP.slot_targets(roads, succ, curves) if f else RNP.slot_targets([], {}, {})            # frame 0 holds no road
        items.append(t)
        true = t["exist"].nonzero().flatten().numpy()
        near = np.concatenate([true + k for k in (1, 4, 100, -4, -100)]) % RNP.SLOTS
        pool = rng.permutation(np.setdiff1d(near, true))
        ids = np.concatenate([true[:R // 3], pool[:R // 2], rng.permutation(RNP.SLOTS)])
        sel.append(ids[np.sort(np.unique(ids, return_index=True)[1])][:R])
    rt = RNP.stack(items)
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)  # noqa: E731
    logit = r(B, RNP.SLOTS) * 6 - 4                                                                 # many above the deliverable bar
    off = (rt["off"] + (r(B, RNP.SLOTS, 2) - 0.5) * 2).clamp(-2.5, 2.5)
    axis = torch.tensor([(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]).repeat(625, 1)           # every slot's sector
    dirv = torch.nn.functional.normalize(torch.where(rt["exist"][..., None] > 0, rt["dirv"], axis[None]) + (r(B, RNP.SLOTS, 2) - 0.5), dim=-1)
    slots = dict(exist=logit, off=off, dirv=dirv, sel=torch.from_numpy(np.stack(sel)))
    cand = r(B, R, R) > 0.3
    out = dict(rn_link=r(B, R, R, 2) * 4 - 2, rn_cand=cand & ~torch.eye(R, dtype=torch.bool), rn_types=r(B, R, 7) * 3)
    return slots, out, rt


def _numpy_loss(slots, out, rt):
    """the loss of the module docstring frame by frame in numpy"""
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    bce = lambda x, y: np.maximum(x, 0) - x * y + np.log1p(np.exp(-np.abs(x)))  # noqa: E731
    centres = RNP.slot_centres().numpy().astype(float)
    sums = dict.fromkeys(LRN.WEIGHTS, 0.0)
    n = {k: 0 for k in ("true", "placed", "pairs", "real")}
    tp, said, pos_ = [0, 0], [0, 0], [0, 0]
    for f in range(len(slots["sel"])):
        sel = slots["sel"][f].numpy()
        x, off, dirv = (slots[k][f].numpy().astype(float) for k in ("exist", "off", "dirv"))
        ex, off_t, dir_t = (rt[k][f].numpy().astype(float) for k in ("exist", "off", "dirv"))
        p = sig(x)
        pt = p * ex + (1 - p) * (1 - ex)
        sums["exist"] += ((1 - pt) ** 2 * bce(x, ex)).sum()
        sums["off"] += (np.abs(off - off_t).sum(1) * ex).sum()
        sums["heading"] += ((1 - (dirv * dir_t).sum(1)) * ex).sum()
        n["true"] += ex.sum()
        samples = rt["samples"][f].numpy().astype(float)
        true = np.flatnonzero(ex)
        links = [set(map(tuple, rt[k][f].tolist())) for k in ("links", "links2")]
        node, deliv, real = [], [], []
        for i, s in enumerate(sel):
            is_real = ex[s] > 0
            d_ = is_real or p[s] >= 0.2
            here, head = centres[s] + off[s], dirv[s]
            stands = s if is_real else None
            if d_ and not is_real:
                alike = [(np.linalg.norm(here - q[:2]), k) for k, q in enumerate(samples) if head @ q[2:] > 0.5]
                if alike and min(alike)[0] <= 3.0:
                    q = samples[min(alike)[1]]
                    sums["off_extra"] += np.abs(off[s] - np.clip(q[:2] - centres[s], -2.5, 2.5)).sum()
                    sums["heading_extra"] += 1 - head @ q[2:]
                    n["placed"] += 1
                alike = [(np.linalg.norm(here - (centres[t] + off_t[t])), t) for t in true if head @ dir_t[t] > 0.5]
                if alike and min(alike)[0] <= 3.0:
                    stands = min(alike)[1]
            node.append(stands), deliv.append(d_), real.append(is_real)
            if is_real:
                logits = out["rn_types"][f, i].numpy().astype(float)
                sums["type"] += np.log(np.exp(logits).sum()) - logits[int(rt["type"][f, s])]
                n["real"] += 1
        cand = out["rn_cand"][f].numpy()
        link = out["rn_link"][f].numpy().astype(float)
        for i in range(len(sel)):
            for j in range(len(sel)):
                if cand[i, j] and deliv[i] and deliv[j]:
                    n["pairs"] += 1
                    for c, name in enumerate(("link", "skip")):
                        y = node[i] is not None and node[j] is not None and (node[i], node[j]) in links[c]
                        sums[name] += bce(link[i, j, c], float(y))
                        said[c] += link[i, j, c] > 0
                        pos_[c] += y
                        tp[c] += y and link[i, j, c] > 0
    per = dict(exist="true", off="true", heading="true", off_extra="placed", heading_extra="placed", link="pairs", skip="pairs", type="real")
    parts = {k: v / max(n[per[k]], 1) for k, v in sums.items()}
    parts["total"] = sum(LRN.WEIGHTS[k] * parts[k] for k in LRN.WEIGHTS)
    parts.update({name + "_f1": 2 * tp[c] / max(said[c] + pos_[c], 1) for c, name in enumerate(("link", "skip"))})
    return parts, dict(n, positives=pos_)


def _t_links():
    g = torch.Generator().manual_seed(3)
    ids = torch.randperm(RNP.SLOTS, generator=g)[:12]
    pairs = [ids[torch.randint(0, 12, (n, 2), generator=g)] for n in (9, 0, 25)]
    node = torch.cat([ids, torch.tensor([RNP.SLOTS] * 3)])[torch.randint(0, 15, (3, 20), generator=g)]
    got = LRN.linked(LRN._pad(pairs, -1), node)
    for f in range(3):
        have = set(map(tuple, pairs[f].tolist()))
        assert got[f].tolist() == [[(a, b) in have for b in node[f].tolist()] for a in node[f].tolist()], f"frame {f}"
    assert int(got.sum()) > 10 and not got[1].any()


def _t_loss():
    for seed in (0, 1):
        slots, out, rt = _random_case(seed)
        loss, info = LRN.road_node_loss(slots, out, rt)
        want, n = _numpy_loss(slots, out, rt)
        assert n["placed"] > 5 and n["real"] > 20 and min(n["positives"]) > 3, f"the case does not exercise every part: {n}"
        assert set(info) == set(want) and all(abs(info[k] - want[k]) < 2e-4 * max(abs(want[k]), 1) for k in want), {k: (info[k], want[k]) for k in want if abs(info[k] - want[k]) > 1e-4}
        assert abs(float(loss) - want["total"]) < 2e-3
    slots, out, rt = _random_case(0, B=1)                                            # a batch without any road: finite, nothing to find
    loss, info = LRN.road_node_loss(slots, out, rt)
    assert math.isfinite(float(loss)) and info["link_f1"] == 0 and info["off"] == 0 and info["type"] == 0, info


# ------------------------------------------------------------------------------------------------------------------------------ the network
def toy(road=None, K=64, **more):
    """a toy lane network (B' of width 16, a head of width D) with the pyramid trainable; road: the road settings (None: off)"""
    torch.manual_seed(0)
    b = QG.from_args(dict(width=16, soft_nms=SOFT))
    with torch.no_grad():
        b.nodes.head1.bias[0] = 3.0
    torch.manual_seed(1)
    head = LN.build_head(dict(dict(live_inputs=True, head_d=D, head_ffn=FFN, head_seed=0, **(road or {})), **more), 16)
    head.set_step(JK.SWITCH + 1)
    return LN.LaneNet(b, head, K=K, train_nodes=True, train_pyr=True)


def features(n=2):
    return torch.randn(n, 39, 200, 200, generator=torch.Generator().manual_seed(7)).half()


def lane_outputs(out):
    return {k: v for k, v in out.items() if not k.startswith("rn_")}


def _t_off():
    x = features()
    base, none = toy(), toy(dict(road_nodes=0, road_joint=2, road_cross="open"))
    assert base.head.rnodes is None and none.head.rnodes is None and not base.rnode_params() and list(base.head.state_dict()) == list(none.head.state_dict())
    assert not any(k.startswith("rnodes.") for k in base.head.state_dict())
    base.eval()
    with torch.no_grad():
        o0, t0 = base(x)
        assert not any(k.startswith("rn_") for k in list(o0) + list(t0)) and "road_slots" not in base.tokens(x)[0]
    # the random start of the lane side is that without road nodes: head, B' and the CPU generator after the build, as the trainer builds them
    argv = TJ.random_cli("x", "off", extra=["--head-d", str(D)])
    built = {}
    for name, extra in (("off", []), ("on", ["--road-nodes", "1"])):
        a = JL.resolve(JL.parse_args(argv + extra), BP.SCRATCH)
        old = JL.B_ARGS
        try:
            JL.B_ARGS = dict(width=16, soft_nms=SOFT)
            j = JL.build(a, BP.SCRATCH)[0]
        finally:
            JL.B_ARGS = old
        built[name] = (j, torch.rand(3))
    (j0, r0), (j1, r1) = built["off"], built["on"]
    s1 = j1.head.state_dict()
    assert all(torch.equal(v, s1[k]) for k, v in j0.head.state_dict().items()) and all(torch.equal(v, j1.b.state_dict()[k]) for k, v in j0.b.state_dict().items()), "the lane side starts otherwise"
    assert torch.equal(r0, r1), "the road branch moved the CPU generator"
    assert set(s1) - set(j0.head.state_dict()) == {"rnodes." + k for k in j1.head.rnodes.state_dict()}
    # with no joint layer the lanes are the network without road nodes bit for bit; with joint layers they are not
    for joint, same in ((0, True), (2, False)):
        net = toy(dict(ON, road_joint=joint)).eval()
        with torch.no_grad():
            o1, t1 = net(x)
        assert all(torch.equal(t0[k], t1[k]) for k in t0), "the tokens moved"
        assert all(torch.equal(o0[k], v) for k, v in lane_outputs(o1).items()) == same, f"road_joint {joint}"
        R = RN.NODES
        assert o1["rn_link"].shape == (2, R, R, 2) and o1["rn_types"].shape == (2, R, 7) and o1["rn_cand"].shape == (2, R, R) and t1["rn_tok"].shape == (2, R, D)
        assert not o1["rn_cand"].diagonal(0, 1, 2).any() and bool(((t1["rn_pos"][:, :, None] - t1["rn_pos"][:, None]).norm(dim=-1)[o1["rn_cand"]] <= RN.REACH + 1e-3).all())
    a, b = toy(ON), toy(ON, head_seed=1)
    assert not torch.equal(a.head.rnodes.cell.weight, b.head.rnodes.cell.weight) and torch.equal(a.head.proj.weight, b.head.proj.weight), "the road side's start follows the head seed"
    assert len(toy(dict(ON, road_joint=1)).head.rnodes.joints) == 1


def _t_blocked():
    x = features(2)
    for cross in ("blocked", "open"):
        net = toy(dict(ON, road_cross=cross)).eval()
        with torch.no_grad():
            tk = net.tokens(x)[1]
            batch = LN.head_batch(tk)
            batch["valid"] = batch["valid"].clone()
            batch["valid"][1] = False                                                # a frame without a valid lane token
            o0 = net.head(batch)
            g = torch.Generator().manual_seed(2)
            moved = dict(batch, rn_tok=batch["rn_tok"] + torch.randn(batch["rn_tok"].shape, generator=g), rn_pos=batch["rn_pos"] + 3.0,
                         rn_dirv=-batch["rn_dirv"], rn_e=batch["rn_e"] + 2.0)
            o1 = net.head(moved)
        same = all(torch.equal(o0[k], o1[k]) for k in lane_outputs(o0))
        assert same == (cross == "blocked"), f"{cross}: the lane outputs {'do not move' if same else 'move'} with the road nodes"
        assert not torch.equal(o0["rn_link"], o1["rn_link"])
        # a padded lane token is read by neither side: changing it moves nothing else
        pad = dict(batch, valid=batch["valid"].clone(), tok=batch["tok"].clone())
        pad["valid"][0, 5] = False
        with torch.no_grad():
            p0 = net.head(pad)
            pad["tok"][0, 5] += 10.0
            p1 = net.head(pad)
        others = torch.arange(64) != 5
        assert torch.equal(p0["rn_link"], p1["rn_link"]) and torch.equal(p0["types"][0, others], p1["types"][0, others]), f"{cross}: a padded lane token is read"
        assert not torch.equal(p0["types"][0, 5], p1["types"][0, 5])
        # the engagement numbers: the share of each side's attention on the other set
        for layer in net.head.rnodes.joints:
            layer.track = True
        with torch.no_grad():
            net.head(LN.head_batch(tk))
        shares = [float(layer.last[k]) for layer in net.head.rnodes.joints for k in ("lane", "road")]
        assert all(s == 0.0 for s in shares) if cross == "blocked" else all(0.0 < s < 1.0 for s in shares), (cross, shares)


def _targets_at(sel):
    """slot targets whose true slots are the road nodes `sel` (R,) themselves, linked in a chain along y, so that every part of the road loss has something to do"""
    ids = sel[:200].sort().values
    t = RNP.slot_targets([], {}, {})
    t["exist"][ids] = 1.0
    t["type"][ids] = 1 + torch.arange(len(ids)) % 6
    t["dirv"][ids, 1] = 1.0
    centres = RNP.slot_centres()[ids]
    near = torch.cdist(centres, centres) <= 12.0
    t["links"] = ids[(near & ~torch.eye(len(ids), dtype=torch.bool)).triu(1).nonzero()]
    t["links2"] = t["links"].flip(1)
    t["samples"] = torch.cat([centres + 0.5, torch.tensor([[0.0, 1.0]]).expand(len(ids), 2)], 1)
    return t


def _grads(params):
    return [p.grad is not None and bool(p.grad.ne(0).any()) for p in params]


def _t_gradients():
    x = features(2)
    for cross in ("blocked", "open"):
        net = toy(dict(ON, road_cross=cross)).train()
        rn = net.head.rnodes
        joint_lane = [p for j in rn.joints for p in j.lane.parameters()]
        road, lane_head, nodes, pyr = net.rnode_params(), net.head_params(), net.node_params(), net.pyr_params()
        assert {id(p) for p in road} | {id(p) for p in lane_head} == {id(p) for p in net.head.parameters()} and not {id(p) for p in road} & {id(p) for p in lane_head}
        assert {id(p) for p in joint_lane} <= {id(p) for p in lane_head} and {id(p) for j in rn.joints for p in j.road.parameters()} <= {id(p) for p in road}
        no, tk = net.tokens(x)
        out = net.head(LN.head_batch(tk))
        rt = RNP.stack([_targets_at(no["road_slots"]["sel"][f]) for f in range(2)])
        loss, info = LRN.road_node_loss(no["road_slots"], out, rt)
        assert info["link"] > 0 and info["skip"] > 0 and info["type"] > 0, info
        loss.backward(retain_graph=True)
        dead = [n for n, p in rn.named_parameters() if not (n.startswith("joints.") and ".lane." in n) and not _grads([p])[0]]
        assert not dead, f"{cross}: the road loss does not reach {dead[:5]}"
        assert not any(_grads(lane_head)) and not any(_grads(nodes)) and not any(_grads(pyr)), f"{cross}: the road loss reaches the lane side, the node head or the pyramid"
        assert all(p.grad is None for p in net.b.parameters() if not p.requires_grad)
        net.zero_grad(set_to_none=True)
        (out["logp"].float().exp().square().mean() + out["types"].float().square().mean() + out["scale"].float().mean()).backward()
        assert all(_grads(joint_lane)), f"{cross}: the lane loss does not reach the lane halves of the joint layers"
        assert any(_grads(pyr)) and any(_grads(nodes))
        got = sum(_grads(road))
        assert got == 0 if cross == "blocked" else got > 10, f"{cross}: the lane loss reaches {got} road-side tensors"
        assert not any(_grads(rn.slot.parameters())), f"{cross}: the lane loss moves the road nodes' own scores (the existence logit must be read detached)"
    # the trainer's clip: the road side is a group of its own, so that a large road gradient never scales the head's step
    net.zero_grad(set_to_none=True)
    hook = JL.StepHook(TJ.NoRun(), net)
    for p in net.head_params():
        p.grad = torch.full_like(p, 1e-4)
    for p in net.rnode_params():
        p.grad = torch.ones_like(p)
    hook(torch.optim.AdamW(net.head_params() + net.rnode_params()), (), {})
    assert all(torch.equal(p.grad, torch.full_like(p, 1e-4)) for p in net.head_params()), "the road side's gradient scales the head's"
    assert abs(math.sqrt(sum(float(p.grad.square().sum()) for p in net.rnode_params())) - JL.CLIP) < 1e-2, "the road side is not clipped"


# ------------------------------------------------------------------------------------------------------------------------------ the trainer
def _t_options():
    argv = TJ.random_cli("x", "o")
    a = JL.parse_args(argv)
    assert (a.road_nodes, a.road_cross, a.road_joint, a.road_nodes_weight) == (0, "open", 2, 1.0)
    for extra, text in ((["--road-cross", "blocked"], "need --road-nodes 1"), (["--road-joint", "1"], "need --road-nodes 1"), (["--road-nodes-weight", "2"], "need --road-nodes 1"),
                        (["--road-nodes", "1", "--road-nodes-weight", "0"], "> 0"), (["--road-nodes", "1", "--ctx", "attn"], "takes no --ctx")):
        refuses(lambda e=extra: JL.parse_args(argv + e), text)
    refuses(lambda: JL.parse_args(TJ.one_cli("e", "o", extra=["--road-nodes", "1"])), "needs --b-init random")
    refuses(lambda: JL.parse_args(["--name", "x", "--head-run", "h", "--train-nodes", "1", "--road-nodes", "1"]), "needs --b-init random")


def _t_trainer():
    from lane_center.training.train import qgates as QGt
    old = JL.K, JL.B_ARGS, QGt.gate
    JL.K, JL.B_ARGS = TJ.KT, dict(width=16, soft_nms=SOFT)
    QGt.gate = lambda *a, **k: dict(node_f1=0.5, node_prec_2m=0.5, node_rec_2m=0.5)       # the node gate reads real VAL frames
    try:
        with tempfile.TemporaryDirectory(dir=BP.SCRATCH) as tmp:
            batch = TJ.curve_batch(TJ.world(tmp), pixels=True)
            batch["rnodes"] = RNP.stack([RNP.slot_targets(*fork_graph())] * 2)
            for cross in ("blocked", "open"):
                argv = TJ.random_cli("x", cross, steps=3, extra=["--head-d", str(D), "--head-ffn", str(FFN), "--road-nodes", "1", "--road-cross", cross, "--pixel-weight", "1.0",
                                                                 "--curve-weight", "1.0", "--node-pos", "none", "--output-snap", "map", "--lr", "0.001"])
                a = JL.parse_args(argv)
                with TJ.Built(JL, [batch], tokens=True) as built:
                    JL.train(a, runs=tmp, ckpt_every=2)
                joint, kw = built.joints[0], built.kw[0]
                assert kw.get("rnodes") is True and kw.get("pixels") is True, kw
                groups = JL.param_groups(joint, a)
                want = [joint.head_params() + joint.node_params(), joint.rnode_params(), joint.pyr_params()]
                assert [[id(p) for p in g["params"]] for g in groups] == [[id(p) for p in w] for w in want], "head + node head, the road side, the pyramid"
                assert len(joint.rec["r"]) == 3 and all(math.isfinite(v) for v in joint.rec["r"]), joint.rec["r"]
                run = os.path.join(tmp, cross)
                row = [json.loads(r) for r in open(os.path.join(run, "log.jsonl"))][-1]
                keys = ["rn_" + k for k in list(LRN.WEIGHTS) + ["total", "link_f1", "skip_f1", "att_lane1", "att_lane2", "att_road1", "att_road2"]] + ["gn_road", "clip_road"]
                assert all(k in row and math.isfinite(row[k]) for k in keys) and row["gn_road"] > 0, sorted(set(keys) - set(row))
                assert all(row[f"rn_att_{s}{j}"] == 0 for s in ("lane", "road") for j in (1, 2)) == (cross == "blocked"), row
                args = json.load(open(os.path.join(run, "config.json")))["args"]
                assert args["road_signature"] == GtGenerator.road_signature() and (args["road_nodes"], args["road_cross"], args["road_joint"]) == (1, cross, 2)
                text = open(os.path.join(run, "train.log")).read()
                assert "road nodes (E473)" in text and cross in text
                refuses(lambda: JL.check_start(dict(args, road_cross="open" if cross == "blocked" else "blocked"), run), "of another run")
                net = LN.LaneNet.from_checkpoint(os.path.join(run, "model.pt"), K=TJ.KT)[0]
                state, back = joint.head.state_dict(), net.head.state_dict()
                assert list(state) == list(back) and all(torch.equal(state[k], back[k]) for k in state) and len(net.head.rnodes.joints) == 2
                assert net.head.rnodes.joints[0].cross_open == (cross == "open")
                first = JL.build(dict(args, b_state_from=None), tmp)[0].head.rnodes.state_dict()
                assert not torch.equal(first["cell.weight"], back["rnodes.cell.weight"]), "the road side did not train"
                # the predict path: the tokens in chunks, concatenated as `lane_predict.live_dump` does, then the head; and the delivered graph of `graph`
                x = batch["x"].float()
                with torch.no_grad():
                    tks = [net.tokens(x[i:i + 1])[1] for i in range(2)]
                    tk = {k: torch.cat([t[k] for t in tks]) for k in tks[0]}
                    out = net.head(LN.head_batch(tk))
                    dtk = net.delivered(tk, out)
                assert out["rn_link"].shape[0] == 2 and dtk["pos"].shape == (2, TJ.KT, 2)
                assert len(net.graph(x)) == 2
    finally:
        JL.K, JL.B_ARGS, QGt.gate = old


# ------------------------------------------------------------------------------------------------------------------------------ the road graph of the diagnostic
def _t_graph():
    pos = np.array([(0.0, 0.0), (0.0, 2.0), (0.0, 4.0), (9.0, 9.0)])
    exist = np.array([0.9, 0.8, 0.7, 0.2])
    cand = ~np.eye(4, dtype=bool)
    link = np.zeros((4, 4, 2))
    link[0, 1, 0], link[0, 2, 1], link[2, 3, 0] = 0.6, 0.6, 0.9                      # next 0 -> 1, two further 0 -> 2, next into a node that is off
    g = RNE.road_graph(pos, exist, cand, link, 0.5, 0.5, False)
    assert len(g["pts"]) == 3 + 3 and g["edges"].tolist() == [[0, 3], [3, 4], [4, 5], [5, 1]] and np.allclose(g["pts"][4], (0, 1.0)), (g["pts"], g["edges"])
    g = RNE.road_graph(pos, exist, cand, link, 0.5, 0.5, True)
    assert len(g["pts"]) == 3 + 3 + 7 and len(g["edges"]) == 4 + 8
    assert len(RNE.road_graph(pos, exist, cand & False, link, 0.5, 0.5, True)["edges"]) == 0 and len(RNE.road_graph(pos, exist, cand, link, 0.95, 0.5, True)["pts"]) == 0


def selftest():
    torch.set_num_threads(1)                                                        # bit-exact comparisons of two forwards: no sum split by a loaded box
    os.makedirs(BP.SCRATCH, exist_ok=True)
    for t in (_t_targets, _t_links, _t_loss, _t_off, _t_blocked, _t_gradients, _t_options, _t_trainer, _t_graph):
        t()
        print(f"{t.__name__[3:]}: ok", flush=True)
    print("test_road_nodes ok")


if __name__ == "__main__":
    sys.exit(selftest())
