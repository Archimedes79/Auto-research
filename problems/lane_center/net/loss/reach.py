"""The path loss through junctions (stage 2, off unless jlive_train gets --reach-weight): from a point a few ground-truth links before a stop line the head's
links must lead to the points a few links after every exit the truth connects it to, and to no other.

    loss, info = reach_loss(out, batch, hops=24, false_weight=1.0)    # out of `jtoken.JTokenHead`, batch of the live label step (y, pos, label.gt_flags)

Per frame, from the labels: STOP / EXIT tokens = the tokens whose ground-truth node carries the flag (the node table's `stop` / `exit`, also where the node
is a fork or a merge). A SOURCE is a token UP label links before a STOP token (a shorter chain: its first token). A TARGET is the token DOWN label links
after an EXIT token (a shorter chain: its last), with its group: the tokens within NEAR m of it that the labels accept beside it as a successor. So the
junction's own fork and merge lie inside the walked paths. The truth walks the label links from a source until the first target group.

The prediction walks the head's links: Q_ij = (p_short + p_long)_ij / max(1, the row's sum), `hops` steps from each source, the mass that reaches a target
group is absorbed there; R[u, k] = the mass of source u in target k's group, clamped below 1 - EPS.

    loss = mean over the connected pairs of -log R[u, k]  +  false_weight x mean over the unconnected pairs of -log(1 - R[u, k])

Frames without a source or a target add nothing. Tests: net/tests/test_jlive_train.py"""
import numpy as np
import torch

STOP, EXIT = 0, 1           # the columns of the node flags (`qtargets.FLAGS`)
UP, DOWN = 2, 2             # label links before the stop line / after the exit
NEAR = 1.5                  # m: the largest distance of a token of a target group from its target (the labels' own radius)
EPS = 1e-4


def steps(y, start, n):
    """the tokens n label links from the token `start` along y (K, K) bool (backwards: pass y.T); a chain that ends earlier gives its last tokens -> (K,) bool"""
    front = np.zeros(len(y), bool)
    front[start] = True
    seen = front.copy()
    for _ in range(n):
        nxt = y[front].any(0) & ~seen
        if not nxt.any():
            break
        front = nxt
        seen |= nxt
    return front


def truth(y, flags, valid, pos, hops, up=UP, down=DOWN):
    """one frame, numpy: y (K, K) bool, flags (K, 8) bool, valid (K,), pos (K, 2) -> (sources (U,), targets (T,), group (T, K) bool, con (U, T) bool)"""
    y = y & valid[:, None] & valid[None]
    stop, ex = np.flatnonzero(flags[:, STOP] & valid), np.flatnonzero(flags[:, EXIT] & valid)
    src = np.zeros(len(valid), bool)
    for s in stop:
        src |= steps(y.T, s, up)
    tgt = np.zeros(len(valid), bool)
    for e in ex:
        tgt |= steps(y, e, down)
    src, tgt = np.flatnonzero(src), np.flatnonzero(tgt)
    group = np.zeros((len(tgt), len(valid)), bool)
    for k, t in enumerate(tgt):
        pred = y[:, t]
        group[k] = y[pred].any(0) if pred.any() else False
        group[k] &= valid & (np.linalg.norm(pos - pos[t], axis=1) < NEAR)
        group[k, t] = True
    absorb = group.any(0)
    con = np.zeros((len(src), len(tgt)), bool)
    for i, u in enumerate(src):
        front = np.zeros(len(valid), bool)
        front[u] = True
        seen = front.copy()
        for _ in range(hops):
            nxt = y[front].any(0)
            if not nxt.any():
                break
            con[i] |= (group & nxt[None]).any(1)
            front = nxt & ~absorb & ~seen
            seen |= front
    return src, tgt, group, con


def walk(q, src, absorb, hops):
    """q (K, K) transition probabilities, src (U,) long, absorb (K,) bool -> (U, K): the mass that each source's walk puts into the absorbing tokens"""
    v = torch.nn.functional.one_hot(src, q.shape[0]).to(q.dtype)
    got = torch.zeros_like(v)
    stay = (~absorb).to(q.dtype)
    for _ in range(hops):
        v = v @ q
        got = got + v * (1.0 - stay)
        v = v * stay
    return got


def reach_loss(out, batch, hops=24, false_weight=1.0):
    """-> (the loss, a float32 scalar with the graph; info: reach_pos, reach_neg, reach_hit = the mean R of the connected pairs, reach_false = of the others,
    pairs = the connected pairs counted)"""
    K = out["cand"].shape[-1]
    p = (out["logp"].float()[..., :K].exp() * out["cand"]).sum(1)                                  # (B, K, K): i -> j, both classes
    q = p / p.sum(-1, keepdim=True).clamp_min(1.0)
    dev = q.device
    y = (batch["y"] > 0).cpu().numpy()
    flags, valid = batch["label"]["gt_flags"].cpu().numpy().astype(bool), out["valid"].cpu().numpy().astype(bool)
    pos_np = batch["pos"].detach().float().cpu().numpy()
    pos, neg, hit, false = [], [], [], []
    for b in range(q.shape[0]):
        src, tgt, group, con = truth(y[b], flags[b], valid[b], pos_np[b], hops)
        if not len(src) or not len(tgt):
            continue
        g = torch.from_numpy(group).to(dev)
        got = walk(q[b], torch.from_numpy(src).to(dev), g.any(0), hops)                            # (U, K)
        R = (got @ g.to(got.dtype).T).clamp(0.0, 1.0 - EPS)                                       # (U, T)
        c = torch.from_numpy(con).to(dev)
        if bool(c.any()):
            pos.append(-torch.log(R[c] + 1e-8))
            hit.append(R[c].detach())
        if bool((~c).any()):
            neg.append(-torch.log1p(-R[~c]))
            false.append(R[~c].detach())
    zero = p.sum() * 0.0
    lpos = torch.cat(pos).mean() if pos else zero
    lneg = torch.cat(neg).mean() if neg else zero
    m = lambda v: float(torch.cat(v).mean()) if v else float("nan")  # noqa: E731
    info = dict(reach_pos=float(lpos.detach()), reach_neg=float(lneg.detach()), reach_hit=m(hit), reach_false=m(false), pairs=float(sum(len(v) for v in pos)))
    return lpos + false_weight * lneg, info
