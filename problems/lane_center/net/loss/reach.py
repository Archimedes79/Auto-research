"""The path loss through junctions (stage 2, off unless jlive_train gets --reach-weight): from a point a few ground-truth links before a stop line the head's
links must reach the points a few links after every exit the truth connects it to, and no other.

    loss, info = reach_loss(out, batch, tables, hops=24, false_weight=1.0)    # out of `jtoken.JTokenHead`, batch of the live label step, its GT tables

The truth lives on the tokens that have a ground-truth node of their own (`lane_live_data.assigned_graph`: the one-to-one assignment, links contracted
over nodes without a token). STOP / EXIT tokens = those whose node carries the flag (also where it is a fork or a merge). A SOURCE is a token UP links
before a STOP token, a TARGET the token DOWN links after an EXIT token (a shorter chain: its end), so the junction's own fork and merge lie inside the
paths. A pair is connected when the truth links reach the target from the source over pairs the head may link; a pair connected only over a pair outside
the gate is left out; every other pair is unconnected.

The prediction is the soft reach r_i = 1 - prod_j (1 - p_ij r_j) towards each target over the head's links (the pair's own class), `hops` rounds: the
probability that some path gets there, links taken as independent, so a fork does not split it.

    loss = mean over the connected pairs of -log R  +  false_weight x mean over the unconnected pairs of -log(1 - R)

Frames without a source or a target add nothing. Tests: net/tests/test_jlive_train.py"""
import numpy as np
import torch

from lane_center.net.prep import lane_live_data as LLD

STOP, EXIT = 0, 1           # the columns of the node flags (`qtargets.FLAGS`)
UP, DOWN = 2, 2             # links before the stop line / after the exit
EPS = 1e-4


def steps(a, start, n):
    """the tokens n links from the token `start` along a (K, K) bool (backwards: pass a.T); a chain that ends earlier gives its last tokens -> (K,) bool"""
    front = np.zeros(len(a), bool)
    front[start] = True
    seen = front.copy()
    for _ in range(n):
        nxt = a[front].any(0) & ~seen
        if not nxt.any():
            break
        front = nxt
        seen |= nxt
    return front


def reached(a, start, hops):
    """the tokens reachable from `start` along a in at most `hops` links -> (K,) bool"""
    front = np.zeros(len(a), bool)
    front[start] = True
    seen = np.zeros(len(a), bool)
    for _ in range(hops):
        front = a[front].any(0) & ~seen
        if not front.any():
            break
        seen |= front
    return seen


def truth(a, flags, allowed, hops, up=UP, down=DOWN):
    """one frame, numpy: a (K, K) bool the ground-truth links between the tokens with a node of their own (`lane_live_data.assigned_graph`), flags (K, 8)
    bool their nodes' flags, allowed (K, K) bool the pairs the head may link -> (sources (U,), targets (T,), con (U, T): connected over allowed links,
    off (U, T): not connected at all). A pair connected only over a cut link is neither"""
    src, tgt = np.zeros(len(a), bool), np.zeros(len(a), bool)
    for s in np.flatnonzero(flags[:, STOP]):
        src |= steps(a.T, s, up)
    for e in np.flatnonzero(flags[:, EXIT]):
        tgt |= steps(a, e, down)
    src, tgt = np.flatnonzero(src), np.flatnonzero(tgt)
    full = np.array([reached(a, u, hops)[tgt] for u in src], bool).reshape(len(src), len(tgt))
    con = np.array([reached(a & allowed, u, hops)[tgt] for u in src], bool).reshape(len(src), len(tgt))
    return src, tgt, con, ~full


def soft_reach(p, i, j, targets, K, hops):
    """p (E,) the link probabilities of the pairs i -> j (E,), targets (T,) -> r (K, T): r_i = 1 - prod over the links of i of (1 - p_ij r_j), r_t = 1 at the
    target of its column, after `hops` rounds (the probability that some path reaches the target, links taken as independent)"""
    T = len(targets)
    one = torch.zeros(K, T, dtype=torch.bool, device=p.device)
    one[targets, torch.arange(T, device=p.device)] = True
    r = one.to(p.dtype)
    for _ in range(hops):
        miss = torch.log1p(-(p[:, None] * r[j]).clamp(max=1.0 - EPS))                            # (E, T)
        s = torch.zeros(K, T, dtype=p.dtype, device=p.device).index_add_(0, i, miss)
        r = torch.where(one, torch.ones_like(s), -torch.expm1(s))
    return r


def reach_loss(out, batch, tables, hops=24, false_weight=1.0):
    """out of `jtoken.JTokenHead`, batch of the live label step (tokens_np), tables the frames' ground-truth tables -> (the loss, a float32 scalar with the
    graph; info: reach_pos, reach_neg, reach_hit = the mean R of the connected pairs, reach_false = of the unconnected, pairs = the connected pairs)"""
    K = out["cand"].shape[-1]
    prob = (out["logp"].float()[..., :K].exp() * out["cand"]).sum(1)                               # (B, K, K): i -> j in the class of the pair
    dev = prob.device
    allowed = out["cand"].any(1).cpu().numpy()
    pos, neg, hit, false = [], [], [], []
    for b in range(prob.shape[0]):
        a, flags = LLD.assigned_graph(batch["tokens_np"][b], tables[b], K)
        src, tgt, con, off = truth(a, flags, allowed[b], hops)
        if not len(src) or not len(tgt):
            continue
        i, j = out["cand"][b].any(0).nonzero(as_tuple=True)
        r = soft_reach(prob[b][i, j], i, j, torch.from_numpy(tgt).to(dev), K, hops)
        R = r[torch.from_numpy(src).to(dev)]                                                      # (U, T)
        c, o = torch.from_numpy(con).to(dev), torch.from_numpy(off).to(dev)
        if bool(c.any()):
            pos.append(-torch.log(R[c] + 1e-8))
            hit.append(R[c].detach())
        if bool(o.any()):
            neg.append(-torch.log1p(-R[o].clamp(max=1.0 - EPS)))
            false.append(R[o].detach())
    zero = prob.sum() * 0.0
    lpos = torch.cat(pos).mean() if pos else zero
    lneg = torch.cat(neg).mean() if neg else zero
    m = lambda v: float(torch.cat(v).mean()) if v else float("nan")  # noqa: E731
    info = dict(reach_pos=float(lpos.detach()), reach_neg=float(lneg.detach()), reach_hit=m(hit), reach_false=m(false), pairs=float(sum(len(v) for v in pos)))
    return lpos + false_weight * lneg, info
