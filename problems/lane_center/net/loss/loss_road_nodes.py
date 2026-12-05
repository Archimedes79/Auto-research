"""The loss of the road nodes (E473, `net/model/road_nodes.py`) against the slot targets of the road-level GT (`net/prep/road_nodes.py`).

    loss, info = road_node_loss(slots, out, rt)    # loss float32 with the graph; info floats: the unweighted parts, total and the F1 of both link outputs

slots = the proposal's outputs (no["road_slots"]: exist, off, dirv, sel), out = the head's output (rn_link, rn_cand, rn_types), rt = `road_nodes.stack`.
A road node is REAL when its slot is a true one; it is DELIVERABLE when it is real or its existence probability is at least DELIVERABLE; an EXTRA node is
deliverable and not real. No true slot is forced into the road nodes.
Parts, each over the batch:
    exist          focal BCE (gamma 2, no alpha) over all 2500 slots, summed and divided by the true slots
    off, heading   at the true slots: L1 of the offset (x and y summed), 1 - cosine of the headings; divided by the true slots
    off_extra, heading_extra   the same for the extra nodes against the nearest true road sample within SAME m that drives alike (cosine above 0.5); the
                   offset target is that sample from the node's cell centre, clipped to +-2.5 m; divided by the extra nodes that have one
    link, skip     BCE of "next" and of "two further" over every candidate pair of deliverable nodes. A node stands for its own slot when real, an extra node
                   for the nearest true slot within SAME m that drives alike, else for none; a pair is positive when the two it stands for are linked
    type           cross-entropy of the seven types at the real nodes
Everything in float32, in fixed shapes: no step reads a value back to the host but the one read of `info`. Tested by net/tests/test_road_nodes.py."""
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from lane_center.net.prep import road_nodes as RNP

DELIVERABLE, SAME, ALIKE = 0.2, 3.0, 0.5                    # existence probability, m, cosine of the headings
OFF_MAX = 2.5                                               # m: the clip of an extra node's offset target (the model's largest offset)
WEIGHTS = dict(exist=1.0, off=0.5, heading=1.0, off_extra=0.5, heading_extra=1.0, link=5.0, skip=5.0, type=1.0)


def _pad(seq, fill):
    """the lists of the batch, (n_i, c) each -> (B, 1 + max n_i, c) padded with `fill` (at least one row, so that no search runs over nothing)"""
    seq = list(seq)
    return pad_sequence(seq + [seq[0].new_full((1 + max(len(x) for x in seq), seq[0].shape[1]), fill)], batch_first=True, padding_value=fill)[:-1]


def linked(pairs, node):
    """pairs (B, L, 2) of slot ids (a padded row negative), node (B, R) the slot each road node stands for (SLOTS: none) -> (B, R, R) bool: (node i, node j)
    is one of the pairs"""
    base = RNP.SLOTS + 1
    keys = (pairs[..., 0] * base + pairs[..., 1]).sort(1).values
    want = (node[:, :, None] * base + node[:, None, :]).flatten(1)
    at = torch.searchsorted(keys, want).clamp_max(keys.shape[1] - 1)
    return (keys.gather(1, at) == want).view(*node.shape, node.shape[1])


def _nearest(pos, dirv, ref_pos, ref_dir, usable):
    """for every node (pos, dirv (B, R, 2)) the nearest usable reference (B, M) that drives alike -> (its index (B, R), found within SAME m (B, R))"""
    # the difference written out, not torch.cdist: on the GPU these are the numbers of its exact mode bit for bit at 1/40 of its time (as `net/prep/targets.py`)
    d = (pos[:, :, None] - ref_pos[:, None]).square().sum(-1).sqrt()
    best, k = d.masked_fill(~((dirv @ ref_dir.transpose(1, 2) > ALIKE) & usable[:, None]), float("inf")).min(-1)
    return k, best <= SAME


def road_node_loss(slots, out, rt, w=WEIGHTS):
    """-> (loss, info): module docstring"""
    logit, off, dirv, sel = slots["exist"].float(), slots["off"].float(), slots["dirv"].float(), slots["sel"]
    dev = logit.device
    exist, off_t, dir_t = (rt[k].to(dev, non_blocking=True).float() for k in ("exist", "off", "dirv"))
    kind = rt["type"].to(dev, non_blocking=True)
    links, links2 = (_pad(rt[k], -1).to(dev, non_blocking=True) for k in ("links", "links2"))
    n_s = [len(x) for x in rt["samples"]]
    samples = _pad(rt["samples"], 0.0).to(dev, non_blocking=True).float()
    on_sample = torch.arange(samples.shape[1], device=dev) < torch.tensor(n_s, device=dev)[:, None]
    centres = RNP.slot_centres().to(dev)
    B = len(sel)
    n = exist.sum().clamp_min(1)
    p = logit.sigmoid()
    pt = p * exist + (1 - p) * (1 - exist)
    parts = dict(exist=((1 - pt) ** 2 * F.binary_cross_entropy_with_logits(logit, exist, reduction="none")).sum() / n,
                 off=((off - off_t).abs().sum(-1) * exist).sum() / n,
                 heading=((1 - (dirv * dir_t).sum(-1)) * exist).sum() / n)
    take = lambda t: t.gather(1, sel[..., None].expand(-1, -1, t.shape[-1]))  # noqa: E731
    real = exist.gather(1, sel) > 0
    deliv = real | (p.detach().gather(1, sel) >= DELIVERABLE)
    extra = deliv & ~real
    off_s, dir_s = take(off), take(dirv)
    pos, head = centres[sel] + off_s.detach(), dir_s.detach()
    # the extra nodes: place and heading of the nearest true road sample that drives alike
    k, found = _nearest(pos, head, samples[..., :2], samples[..., 2:], on_sample)
    near = samples.gather(1, k[..., None].expand(-1, -1, 4))
    ok = extra & found
    placed = ok.sum().clamp_min(1)
    parts["off_extra"] = ((off_s - (near[..., :2] - centres[sel]).clamp(-OFF_MAX, OFF_MAX)).abs().sum(-1) * ok).sum() / placed
    parts["heading_extra"] = ((1 - (dir_s * near[..., 2:]).sum(-1)) * ok).sum() / placed
    # the links: which true slot each node stands for
    k, found = _nearest(pos, head, centres[None] + off_t, dir_t, exist > 0)
    node = torch.where(real, sel, torch.where(extra & found, k, torch.full_like(sel, RNP.SLOTS)))
    link, cand = out["rn_link"].float(), out["rn_cand"]
    pairs = (cand & deliv[:, :, None] & deliv[:, None]).float()
    f1 = {}
    for c, (name, list_) in enumerate((("link", links), ("skip", links2))):
        y = linked(list_, node).float()
        parts[name] = (F.binary_cross_entropy_with_logits(link[..., c], y, reduction="none") * pairs).sum() / pairs.sum().clamp_min(1)
        said = (link[..., c].detach() > 0) * pairs
        f1[name + "_f1"] = 2 * (said * y).sum() / (said.sum() + (y * pairs).sum()).clamp_min(1)
    ce = F.cross_entropy(out["rn_types"].float().view(B * sel.shape[1], -1), kind.gather(1, sel).flatten(), reduction="none").view(B, -1)
    parts["type"] = (ce * real).sum() / real.sum().clamp_min(1)
    loss = sum(w[k_] * parts[k_] for k_ in w)
    values = dict(parts, total=loss, **f1)
    return loss, dict(zip(values, torch.stack([v.detach() for v in values.values()]).tolist()))
