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


def jtoken_loss(out, batch, type_w=0.5, scale_w=0.5, none_weight=1.0, fork="any", wire_w=0.0):
    """the likelihood of the module docstring -> (loss, info); batch: y (B, K, K), ylong (B, K, K), yscale (B, K, K, 2), ytype (B, K). info: nll_s, nll_l, ce1,
    ce3, scale_l1 and the counts gt_links, pos_pairs (in-gate GT links), gt_outside (links with no gate), gt_class (in the gate, but `ylong` disagrees with the
    token chord: a statistic, the class of a link is the token chord's). The long scale target is the fitted yscale of the long-class links (finite where the
    cache fitted one). none_weight W (default 1): multiplies (i) the loss of the sources whose G(i) is empty (their target is the none slot), in both classes,
    and (ii) the type cross-entropy of the tokens whose type is none (class 0 weight W, the six others 1, normalised by the sum of the weights of the valid
    tokens of the frame, as torch's weighted mean).
    fork 'any' (default): a source with several GT successors is satisfied by the sum of their probabilities, so by any one of them; 'all': by each of them,
    -log of every successor's probability, averaged (`_fork_nll`; needs batch ygroup (B, K, K)).
    wire_w (E392, E469; 0 = nothing read): + wire_w x (nll_s + nll_l) of every early read `out["logp_rounds"]` of a head with exchange rounds, the same likelihood on the same sources
    and targets as the final read; in info nll1_s, nll1_l, nll2_s, nll2_l.
    scale_w = 0: no scale term, `yscale` is not read"""
    assert fork in FORKS, f"fork {fork!r}: one of {FORKS}"
    dev, cand, lp, valid = out["logp"].device, out["cand"], out["logp"], out["valid"]
    y, yl = batch["y"].to(dev) > 0, batch["ylong"].to(dev).bool()
    # (B, 2, K, K): the in-gate GT successors of each class (the class of a pair = its token chord)
    G = y[:, None] & cand
    yt = batch["ytype"].to(dev).long()
    rows = source_rows(out)

    def wiring(lp_):
        """the likelihood of one read of the wiring -> (nll_s, nll_l)"""
        nll = _source_nll(lp_, G, none_weight)
        if fork == "all":
            nll = _fork_nll(lp_, G, batch["ygroup"].to(dev), nll)
        return tuple(_frame_mean(nll[:, c], rows[:, c]) for c in range(2))

    nll_s, nll_l = wiring(lp)
    wt = torch.where(yt == 0, none_weight, 1.0) if none_weight != 1.0 else None
    ce1, ce3 = (_frame_mean(F.cross_entropy(t.float().flatten(0, 1), yt.flatten(), reduction="none").view_as(yt) * (1.0 if wt is None else wt), valid,
                            wt) for t in (out["types1"], out["types"]))
    loss = nll_s + nll_l + type_w * (ce1 + ce3)
    info = dict(nll_s=float(nll_s), nll_l=float(nll_l), ce1=float(ce1), ce3=float(ce3), gt_links=float(y.sum()), pos_pairs=float(G.sum()),
                gt_outside=float((y & ~cand.any(1)).sum()),
                gt_class=float((y & cand.any(1) & (yl != (out["chord"] > SHORT))).sum()))
    if wire_w:
        assert "logp_rounds" in out, "wire_w > 0 needs a head with exchange rounds (the output has no early read)"
        for k, lp_k in enumerate(out["logp_rounds"], 1):
            s_k, l_k = wiring(lp_k)
            loss = loss + wire_w * (s_k + l_k)
            info.update({f"nll{k}_s": float(s_k), f"nll{k}_l": float(l_k)})
    if not scale_w:
        return loss, info
    ys = batch["yscale"].to(dev).float()
    m = G[:, 1] & torch.isfinite(ys[..., 0])
    if m.any():
        l1 = (out["scale"].float()[m] - ys[m]).abs().mean()
        loss = loss + scale_w * l1
        info["scale_l1"] = float(l1)
    return loss, info
