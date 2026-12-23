"""Losses of the token head (the wiring likelihood): the loss side of net/model/jtoken.py (D152; `jtoken` holds the network)."""
import torch
import torch.nn.functional as F

from lane_center.net.model.jtoken import NEG, SHORT  # noqa: E402,I001


def _frame_mean(x, m, w=None):
    """per frame the mean of x (B, N) over the entries of m, then the mean over the frames that have one (0 when none); w (B, N): the weight of every entry, the
    mean is then sum(w x) / sum(w) as torch's class-weighted cross-entropy (x is the already weighted term); w None = the plain mean"""
    per = (x * m).sum(1) / (m.sum(1).clamp_min(1) if w is None else (w * m).sum(1).clamp_min(1e-12))
    has = m.any(1)
    return per[has].mean() if has.any() else x.sum() * 0.0


# ------------------------------------------------------------------------------------------------------------------------------ loss
def _source_nll(lp, G, none_weight):
    """per source and class: lp (B, 2, K, K + 1) the log-probabilities of the per-source softmax (the none slot last), G (B, 2, K, K) the in-class GT successor
    groups -> (B, 2, K). G(i) non-empty: the likelihood of its GT successors, -log sum_{G(i)} p; G(i) empty: `none_weight` x -log p(none|i) (the sources with a
    GT successor are not touched by the weight)"""
    K = G.shape[-1]
    g = lp[..., :K].masked_fill(~G, NEG)
    return torch.where(G.any(-1), -torch.logsumexp(g, -1), -lp[..., K] * none_weight)


def source_rows(out):
    """(B, 2, K) bool: the sources of a class, the valid tokens with a candidate of it (the rows of the likelihood)"""
    return out["cand"].any(-1) & out["valid"][:, None]


# what the likelihood of a source with several GT successors asks for (`jtoken_loss` fork=)
FORKS = ("any", "all")


def _fork_nll(lp, G, bits, nll):
    """fork='all': per source and class the mean over its GT successors g of -log sum_{g's targets in the class} p; bits (B, K, K) uint8, bit g = a target of
    the g-th GT successor (`lane_live_data.successor_groups`). A source with one successor in a class keeps the value of `_source_nll` (the same set); one
    without keeps the none term of `nll`"""
    K = G.shape[-1]
    total, n = torch.zeros_like(nll), torch.zeros_like(nll)
    top = int(bits.max())
    for g in range(8):
        if (1 << g) > top:
            break
        H = G & ((bits & (1 << g)) > 0)[:, None]
        has = H.any(-1)
        term = -torch.logsumexp(lp[..., :K].masked_fill(~H, NEG), -1)
        total = total + torch.where(has, term, torch.zeros_like(term))
        n = n + has
    return torch.where(n > 0, total / n.clamp_min(1), nll)


def _direct(G):
    """the short GT links without the skips: G (B, K, K) bool -> the same without i -> j where i -> h -> j are two GT links. A token near two nodes in a row is a
    target of both their predecessors (`label_frame`: within 1.5 m); the nearer one along the lane is its own, the other leads to it anyway. The branches of a
    merge stay, for none leads to the other, but for one that ends within 1.5 m of the merge's node and so is a target of the other branch itself: then the farther
    branch is not asked for (0.2 % of the targets lose their own predecessor that way). A target that would lose every predecessor (a loop) keeps them all"""
    P = G.float()
    D = G & ~((P @ P) > 0)
    return torch.where(D.any(-2, keepdim=True), D, G)


def _target_nll(lp, G, none_weight):
    """E498, the mirror of `_source_nll` for a head with `mutual`: per TARGET of the short class the mean over its GT predecessors i of -log p_in(i|j), a
    predecessor whose link skips another one left out (`_direct`), so every branch of a merge is asked for and a chain has one; a target without one:
    `none_weight` x -log p_in(none|j). lp (B, K, K + 1) the head's `logp_in` (row = the target), G (B, K, K) the short GT links (row = the source) -> (B, K)"""
    H = _direct(G).transpose(-1, -2)
    n = H.sum(-1)
    return torch.where(n > 0, -(lp[..., :H.shape[-1]].masked_fill(~H, 0.0)).sum(-1) / n.clamp_min(1), -lp[..., H.shape[-1]] * none_weight)


def assign_nll(P, tgt, dust, w):
    """D172, the assignment of the tokens to the map's pieces: P (B, K, Kmap + 1) the head's `assign` (the dustbin last), tgt (B, K, Kmap) bool the map pieces a
    token belongs to, dust (B, K) bool its label is the dustbin, w (B, K) the label weight (`map_store.assign_targets`; 0 = no label) -> (the weighted mean of
    -log of the probability on the label, the share of the labelled tokens whose most probable column is right)"""
    Km = tgt.shape[-1]
    mass = torch.where(dust, P[..., -1], (P[..., :Km] * tgt.float()).sum(-1))
    nll = -torch.log(mass.clamp_min(1e-6))
    ws = w.sum().clamp_min(1e-6)
    top = P.argmax(-1)
    right = torch.where(dust, top == Km, tgt.gather(-1, top.clamp_max(Km - 1)[..., None])[..., 0] & (top < Km))
    return (nll * w).sum() / ws, float((right.float() * (w > 0)).sum() / (w > 0).sum().clamp_min(1))


def jtoken_loss(out, batch, type_w=0.5, scale_w=0.5, none_weight=1.0, fork="any"):
    """the likelihood of the module docstring -> (loss, info); batch: y (B, K, K), ylong (B, K, K), yscale (B, K, K, 2), ytype (B, K). info: nll_s, nll_l, ce1,
    ce3, scale_l1 and the counts gt_links, pos_pairs (in-gate GT links), gt_outside (links with no gate), gt_class (in the gate, but `ylong` disagrees with the
    token chord: a statistic, the class of a link is the token chord's). The long scale target is the fitted yscale of the long-class links (finite where the
    cache fitted one). none_weight W (default 1): multiplies (i) the loss of the sources whose G(i) is empty (their target is the none slot), in both classes,
    and (ii) the type cross-entropy of the tokens whose type is none (class 0 weight W, the six others 1, normalised by the sum of the weights of the valid
    tokens of the frame, as torch's weighted mean).
    fork 'any' (default): a source with several GT successors is satisfied by the sum of their probabilities, so by any one of them; 'all': by each of them,
    -log of every successor's probability, averaged (`_fork_nll`; needs batch ygroup (B, K, K)).
    A head with `mutual` (E498; out holds logp_out and logp_in): the likelihood above reads logp_out, and that of the short links' targets (`_target_nll` on
    logp_in, the valid tokens with a short candidate predecessor, the same frame means) is added at weight 1; info: in_s.
    scale_w = 0: no scale term, `yscale` is not read"""
    assert fork in FORKS, f"fork {fork!r}: one of {FORKS}"
    dev, cand, lp, valid = out["logp"].device, out["cand"], out.get("logp_out", out["logp"]), out["valid"]
    y, yl = batch["y"].to(dev) > 0, batch["ylong"].to(dev).bool()
    # (B, 2, K, K): the in-gate GT successors of each class (the class of a pair = its token chord)
    G = y[:, None] & cand
    yt = batch["ytype"].to(dev).long()
    nll = _source_nll(lp, G, none_weight)
    if fork == "all":
        nll = _fork_nll(lp, G, batch["ygroup"].to(dev), nll)
    rows = source_rows(out)
    nll_s, nll_l = (_frame_mean(nll[:, c], rows[:, c]) for c in range(2))
    wt = torch.where(yt == 0, none_weight, 1.0) if none_weight != 1.0 else None
    ce1, ce3 = (_frame_mean(F.cross_entropy(t.float().flatten(0, 1), yt.flatten(), reduction="none").view_as(yt) * (1.0 if wt is None else wt), valid,
                            wt) for t in (out["types1"], out["types"]))
    loss = nll_s + nll_l + type_w * (ce1 + ce3)
    info = dict(nll_s=float(nll_s), nll_l=float(nll_l), ce1=float(ce1), ce3=float(ce3), gt_links=float(y.sum()), pos_pairs=float(G.sum()),
                gt_outside=float((y & ~cand.any(1)).sum()),
                gt_class=float((y & cand.any(1) & (yl != (out["chord"] > SHORT))).sum()))
    if "logp_in" in out:
        in_s = _frame_mean(_target_nll(out["logp_in"], G[:, 0], none_weight), cand[:, 0].any(-2) & valid)
        loss = loss + in_s
        info.update(in_s=float(in_s))
    if not scale_w:
        return loss, info
    ys = batch["yscale"].to(dev).float()
    m = G[:, 1] & torch.isfinite(ys[..., 0])
    if m.any():
        l1 = (out["scale"].float()[m] - ys[m]).abs().mean()
        loss = loss + scale_w * l1
        info["scale_l1"] = float(l1)
    return loss, info
