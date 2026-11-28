"""The reachability loss of the wiring (stage 2, off unless jlive_train gets --reach-weight): through a junction every exit must be reachable from an entry
that the ground truth connects to it, and an entry must not reach an exit it is not connected to.

    loss, info = reach_loss(out, batch, hops=24, false_weight=1.0)       # out of `jtoken.JTokenHead`, batch of the live label step (y, ytype, valid)

Per frame the entries are the tokens of type ENTRY, the exits those of type EXIT (the one-to-one types of the labels). An exit's GROUP is the exit token and
every token within NEAR metres of it that the labels accept as a successor of one of its predecessors (the tokens of the same ground-truth node). The truth: walk the
label links y from an entry until the first exit group. The prediction: the same walk with the head's link probabilities (both classes), the mass that
reaches an exit group is absorbed there; after `hops` steps R[e, a] = the mass that entry e put into exit a's group.

    positive   every exit a that the truth reaches: -log( 1 - product over its true entries e of (1 - R[e, a]) )
    negative   every pair (e, a) the truth does not connect: -log(1 - R[e, a])
    loss       mean over the positives + false_weight x mean over the negatives (frames without a junction add nothing)

R is clamped below 1 - EPS (a walk through a cycle may count more than once). Tests: net/tests/test_jlive_train.py"""
import numpy as np
import torch

ENTRY, EXIT = 4, 5
EPS = 1e-4
NEAR = 1.5                  # m: the largest distance of a token of an exit's group from the exit token (the labels' own radius)


def truth(y, ytype, valid, pos, hops):
    """one frame, numpy: y (K, K) bool, ytype (K,), valid (K,), pos (K, 2) -> (entries (E,), exits (A,), group (A, K) bool, con (E, A) bool: the truth
    connects)"""
    ytype = np.where(valid, ytype, 0)
    ent, ex = np.flatnonzero(ytype == ENTRY), np.flatnonzero(ytype == EXIT)
    group = np.zeros((len(ex), len(ytype)), bool)
    for k, a in enumerate(ex):
        pred = y[:, a]
        group[k] = y[pred].any(0) if pred.any() else False
        group[k] &= valid & (np.linalg.norm(pos - pos[a], axis=1) < NEAR)
        group[k, a] = True
    absorb = group.any(0)
    con = np.zeros((len(ent), len(ex)), bool)
    for i, e in enumerate(ent):
        front = np.zeros(len(ytype), bool)
        front[e] = True
        seen = front.copy()
        for _ in range(hops):
            nxt = y[front].any(0) & valid
            if not nxt.any():
                break
            con[i] |= (group & nxt[None]).any(1)
            front = nxt & ~absorb & ~seen
            seen |= front
    return ent, ex, group, con


def walk(p, ent, absorb, hops):
    """p (K, K) link probabilities, ent (E,) long, absorb (K,) bool -> (E, K): the mass that each entry's walk puts into the absorbing tokens"""
    v = torch.nn.functional.one_hot(ent, p.shape[0]).to(p.dtype)
    got = torch.zeros_like(v)
    stay = (~absorb).to(p.dtype)
    for _ in range(hops):
        v = v @ p
        got = got + v * (1.0 - stay)
        v = v * stay
    return got


def reach_loss(out, batch, hops=24, false_weight=1.0):
    """-> (the loss, a float32 scalar with the graph; info: reach_pos, reach_neg, reach_hit = the mean R of the true pairs' exits, reach_false = of the
    false pairs, exits = the exits counted)"""
    K = out["cand"].shape[-1]
    lp = out["logp"].float()
    p = (lp[..., :K].exp() * out["cand"]).sum(1)                                                  # (B, K, K): i -> j in the class of the pair
    dev = p.device
    y = (batch["y"] > 0).cpu().numpy()
    ytype, valid = batch["ytype"].cpu().numpy(), out["valid"].cpu().numpy().astype(bool)
    pos_np = batch["pos"].detach().float().cpu().numpy()
    pos, neg, hit, false = [], [], [], []
    for b in range(p.shape[0]):
        ent, ex, group, con = truth(y[b], ytype[b], valid[b], pos_np[b], hops)
        if not len(ent) or not len(ex):
            continue
        g = torch.from_numpy(group).to(dev)
        got = walk(p[b], torch.from_numpy(ent).to(dev), g.any(0), hops)                            # (E, K)
        R = (got @ g.to(got.dtype).T).clamp(0.0, 1.0 - EPS)                                       # (E, A)
        c = torch.from_numpy(con).to(dev)
        has = c.any(0)
        if bool(has.any()):
            miss = torch.where(c, torch.log1p(-R), torch.zeros_like(R)).sum(0)                     # log product over the true entries of (1 - R)
            pos.append(-torch.log((-torch.expm1(miss[has])).clamp_min(EPS)))
            hit.append((-torch.expm1(miss[has])).detach())
        if bool((~c).any()):
            neg.append(-torch.log1p(-R[~c]))
            false.append(R[~c].detach())
    zero = p.sum() * 0.0
    lpos = torch.cat(pos).mean() if pos else zero
    lneg = torch.cat(neg).mean() if neg else zero
    m = lambda v: float(torch.cat(v).mean()) if v else float("nan")  # noqa: E731
    info = dict(reach_pos=float(lpos.detach()), reach_neg=float(lneg.detach()), reach_hit=m(hit), reach_false=m(false), exits=float(sum(len(v) for v in pos)))
    return lpos + false_weight * lneg, info
