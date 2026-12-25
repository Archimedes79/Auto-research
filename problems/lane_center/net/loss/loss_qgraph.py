"""Losses of the lane head (pixel, node, link and assignment stages): the loss side of net/model/qgraph.py (D152; `qgraph` holds the network). The loss switches
of E274 / E276 / E282 and the end head's loss (E284) are in the tag v1."""
import torch
import torch.nn.functional as F

from lane_center.net.model.qgraph import PHASE_FROZEN  # noqa: E402,I001
from lane_center.net.loss import losses as GL
from lane_center.net.model import qfuse as QF
from lane_center.net.model import qnodes as QN
from lane_center.net.loss import loss_sections as LSE  # noqa: E402


PHASE_UPTO = {2: "pyr", 3: "nodes", 4: "links", 5: "sections", 6: "assign", 7: "assign", 9: "assign", 10: "pyr"}


W = dict(pix=1.0, node=1.0, link=1.0, sec=1.0, asg=1.0)


def focal_bce(logit, y, alpha=0.5, gamma=2.0, norm=None):
    p = logit.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pt = p * y + (1 - p) * (1 - y)
    l = ce * (1 - pt) ** gamma * (alpha * y + (1 - alpha) * (1 - y))
    return l.sum() / (norm if norm is not None else y.sum().clamp_min(1.0))


def dice(logit, y, eps=1.0):
    p = logit.sigmoid()
    inter = (p * y).sum((-2, -1))
    return (1 - (2 * inter + eps) / (p.sum((-2, -1)) + y.sum((-2, -1)) + eps)).mean()


def pixel_loss(P, batch, pos="l1", pix_nll=0.0, beta=0.5, centre_width=None):
    """the pyramid's maps against the pixel targets; pix_nll > 0 (E293, `pix_sigma`): the Laplace NLL of the centre map's lateral residual against the pixel
    scale `qfuse.scale(P['logb1'])` joins the centre loss with that weight (`losses.grid_loss`); `centre` is then the centre loss without it, the NLL, the mean
    scale and the mean r / b are logged as `pix_nll`, `pix_b`, `pix_z`. centre_width (E478): the centre map's soft target is exp(-d^2 / 2 centre_width^2)
    (`grid_loss` sigma) instead of `losses.SIGMA`; the offset, coverage and precision terms keep their own scales (with pix_nll > 0 the NLL's pixel weight would
    follow the soft target too)"""
    dev = P["centre1"].device
    info = {}
    scale = {}
    if pix_nll > 0:
        assert "logb1" in P, "pix_nll > 0 needs the pyramid's pixel scale logb1 (QGraph(pix_sigma=True))"
        scale = dict(b1=QF.scale(P["logb1"][:, 0].float()), beta=beta, w=dict(GL.W, nll=pix_nll))
    width = {} if centre_width is None else dict(sigma=centre_width)      # E478: the sigma of the centre map's soft target; None: `losses.SIGMA`
    l1, i1 = GL.grid_loss(P["centre1"][:, :6], dict(g05=batch["g05"].to(dev), t05=batch["t05"].to(dev), m05=batch["m05"].to(dev)), pos=pos, **scale, **width)
    info["centre"] = float(l1)
    if scale:
        info.update(centre=float(l1) - pix_nll * i1["nll"], pix_nll=i1["nll"], pix_b=i1["b1_mean"], pix_z=i1["z1"])
    ev, evt = P["centre1"][:, 6:12].float(), batch["events1"].to(dev).float()
    l_ev = F.binary_cross_entropy_with_logits(ev, evt, pos_weight=torch.tensor(20.0, device=dev)) + dice(ev, evt)
    info["events"] = float(l_ev)
    lm, ld = P["lines05"][:, :3].float(), P["lines05"][:, 3:].float()
    ym, yd = batch["lines_mask"].to(dev).float(), batch["lines_dist"].to(dev).float()
    l_ln = F.binary_cross_entropy_with_logits(lm, ym, pos_weight=torch.tensor(8.0, device=dev)) + dice(lm, ym) + (2.0 * ld.sigmoid() - yd).abs().mean() * 0.5
    info["lines"] = float(l_ln)
    rd, yr = P["road2"].float(), batch["road2"].to(dev).float()
    l_rd = F.binary_cross_entropy_with_logits(rd, yr) + dice(rd, yr)
    info["road"] = float(l_rd)
    return l1 + l_ev + l_ln + l_rd, info


# what the position term of the node loss measures (`node_loss` pos=): "l1" the offset to the target point (both axes, the E273 loss); "lateral" (D172, D175) the
# distance perpendicular to the GT line through the target point (its tangent `dirv`), so the node may sit anywhere along the line inside its cell; an event
# node (a flag: stop, exit, split, merge, start, end, window) keeps the full L1, its place along the line matters; "none" (D177) no position term at all: the
# positions move only through the losses that read them (the curve loss of the token head's links, `curves`)
NODE_POS = ("l1", "lateral", "none")
# how a direction that is off by the angle a is paid (`node_loss` direction=, `curves.curve_loss` direction=): "cos" 1 - cos a, whose pull sin a fades for a small a and is
# gone at 180 deg; "chord" the length of the difference of the two directions: it grows with the angle itself, so a small zig-zag is paid. On a curve (unit vectors) it is
# 2 sin(a / 2), its pull cos(a / 2): stronger than sin a below 60 deg, weaker above, none at 180 deg either. The node head pays it on its RAW vector, |raw - t|: the gradient
# has the same size at every angle, so a turned vector shrinks through 0 and comes back; its length goes to about 1 (the trained length under "cos": about 9), also where two
# directions compete (the majority wins, as with a median); `node_loss` logs the length, because `unit` hands what later losses pull at the heading on times 1 / length.
# CHORD_EPS rounds the tip (no jitter within about 3 deg)
DIRECTION = ("cos", "chord")
CHORD_EPS = 0.05


def chord(sq):
    """the squared length of a difference of two directions -> its length, rounded at the tip: sqrt(sq + CHORD_EPS^2) - CHORD_EPS"""
    return (sq + CHORD_EPS ** 2).sqrt() - CHORD_EPS


def node_loss(no, batch, pos="l1", direction="cos"):
    """B''s node loss -> (loss, info); info["dir"] is the mean of 1 - cos in both forms of `direction`, so that the logs of two runs compare;
    with "chord" also len5 / len50, the 5 % and the 50 % length of the raw direction vectors at the GT nodes"""
    assert pos in NODE_POS, f"pos {pos!r}: one of {NODE_POS}"
    assert direction in DIRECTION, f"direction {direction!r}: one of {DIRECTION}"
    dev = no["e"].device
    ex = batch["exists"].to(dev).float()
    m = ex > 0.5
    npos = ex.sum().clamp_min(1.0)
    info = {}
    l_e = focal_bce(no["e"].float(), ex, norm=npos)
    fl = batch["flags"].to(dev).float()
    l_f = (F.binary_cross_entropy_with_logits(no["flags"].float(), fl, reduction="none", pos_weight=torch.tensor(6.0, device=dev)) * m[:, None]).sum() / npos
    off_t = batch["offset"].to(dev).float()
    if pos == "l1":
        l_o = ((no["off"].float() - off_t).abs().sum(1) * m).sum() / npos
    elif pos == "none":
        l_o = no["off"].float().sum() * 0.0
    else:
        err, t = no["off"].float() - off_t, batch["dirv"].to(dev).float()
        lat = (err[:, 0] * t[:, 1] - err[:, 1] * t[:, 0]).abs()                                # (B, n, n): across the line, in metres
        l_o = (torch.where((fl > 0.5).any(1), err.abs().sum(1), lat) * m).sum() / npos
    dr = QN.unit(no["dir_raw"].float())
    l_d = l_cos = ((1 - (dr * batch["dirv"].to(dev).float()).sum(1)) * m).sum() / npos
    if direction == "chord":
        ln = no["dir_raw"].detach().float().square().sum(1).sqrt()[m]
        info.update({k: float(ln.quantile(q)) if ln.numel() else 0.0 for k, q in (("len5", 0.05), ("len50", 0.5))})
        l_d = (chord((no["dir_raw"].float() - batch["dirv"].to(dev).float()).square().sum(1)) * m).sum() / npos
    l_s = (F.binary_cross_entropy_with_logits(no["s"].float(), batch["sstart"].to(dev).float(), reduction="none",
                                              pos_weight=torch.tensor(3.0, device=dev)) * m).sum() / npos
    l_u = sum((F.binary_cross_entropy_with_logits(no[k].float(), batch[k].to(dev).float(), reduction="none", pos_weight=torch.tensor(8.0, device=dev)) * m).sum() / npos for k in ("uout", "uin"))
    info.update(e=float(l_e), flags=float(l_f), off=float(l_o), dir=float(l_cos), s=float(l_s), u=float(l_u))
    return l_e + 0.5 * l_f + l_o + 0.5 * l_d + 0.5 * l_s + 2.0 * l_u, info


def link_loss(L, batch):
    dev = L["logit"].device
    y = L["label"]
    npos = y.sum().clamp_min(1.0)
    info = {}
    lg = L["is_long"]
    sh = ~lg
    l_b = focal_bce(L["logit"].float()[sh], y[sh], norm=y[sh].sum().clamp_min(1.0))               # short links: focal BCE over all candidate pairs
    l_long = torch.zeros((), device=dev)
    # long links: their positives are ~5 % of all positives and ~0.3 % of their own candidates: a balanced BCE of their own
    if lg.any():
        yl = y[lg]
        npl, nnl = yl.sum(), (1 - yl).sum()
        wgt = torch.where(yl > 0.5, (nnl / npl.clamp_min(1.0)).clamp(1.0, 15.0), torch.ones_like(yl))
        l_long = (F.binary_cross_entropy_with_logits(L["logit"].float()[lg], yl, reduction="none") * wgt).sum() / (wgt.sum() + 1.0)
    # degree: the expected number of outgoing links of every active node against the GT degree of its cell
    B, K = L["valid"].shape
    p = L["logit"].float().sigmoid()
    deg = torch.zeros(B, K, device=dev).index_put((L["pb"], L["pa"]), p, accumulate=True)
    lk = batch["lk"].to(dev)
    okl = lk[..., 0] >= 0
    gdeg = torch.zeros(B, QN.N * QN.N, device=dev)
    bb = torch.arange(B, device=dev)[:, None].expand_as(okl)
    gdeg.index_put_((bb[okl], lk[..., 0][okl] * QN.N + lk[..., 1][okl]), torch.ones(int(okl.sum()), device=dev), accumulate=True)
    gd = gdeg.gather(1, L["act"])
    l_deg = ((deg - gd).abs() * L["valid"]).sum() / L["valid"].sum().clamp_min(1.0)
    # handle scales of the positive long links against the fitted ones
    l_sc = torch.zeros((), device=dev)
    pos = (y > 0.5) & L["is_long"]
    if pos.any() and "lk_scale" in batch:
        sc = batch["lk_scale"].to(dev)
        key_g = (bb[okl] * QN.N * QN.N + lk[..., 0][okl] * QN.N + lk[..., 1][okl]) * (QN.N * QN.N) + lk[..., 2][okl] * QN.N + lk[..., 3][okl]
        order = key_g.argsort()
        kg = key_g[order]
        sg = sc[okl][order]
        key_p = (L["pb"] * QN.N * QN.N + L["act"][L["pb"], L["pa"]]) * (QN.N * QN.N) + L["act"][L["pb"], L["pc"]]
        j = torch.searchsorted(kg, key_p[pos]).clamp_max(len(kg) - 1)
        hit = (kg[j] == key_p[pos]) & ~torch.isnan(sg[j, 0])
        if hit.any():
            tgt = sg[j][hit]
            l_sc = ((L["sa"][pos][hit] - tgt[:, 0]).abs() + (L["sb"][pos][hit] - tgt[:, 1]).abs()).mean()
    info.update(link=float(l_b), long=float(l_long), deg=float(l_deg), scale=float(l_sc), pos=int(npos), pairs=len(y), miss=int(L.get("gt_missing", 0)))
    # the degree term is logged, not trained: with one-to-many labels a node has several true successors
    return l_b + 2.0 * l_long + 2.0 * l_sc, info


def assign_loss(A, L, batch):
    dev = A["P_piece"].device
    Pp = A["P_piece"]
    B, Ka, K1 = Pp.shape
    K = K1 - 1
    piece = batch["piece"].to(dev).flatten(1).gather(1, L["act"])                              # GT piece index of every active node (-1 none)
    valid = L["valid"] & (piece >= 0)
    pm = batch["piece_map"].to(dev)                                                            # (B, Pm, K)
    P_ = pm.shape[1]
    tgt = pm.gather(1, piece.clamp_min(0)[..., None].expand(-1, -1, K)) & valid[..., None]    # (B, Ka, K) multi-hot of the map pieces of the node's GT piece
    has = tgt.any(-1)
    mass = (Pp[..., :K] * tgt.float()).sum(-1) + torch.where(has, torch.zeros_like(Pp[..., K]), Pp[..., K])
    l_a = (-torch.log(mass.clamp_min(1e-6)) * valid).sum() / valid.sum().clamp_min(1.0)
    fp = L["valid"] & (piece < 0)
    l_fp = (-torch.log(Pp[..., K].clamp_min(1e-6)) * fp).sum() / fp.sum().clamp_min(1.0)
    # road level
    pr = batch["piece_road"].to(dev).gather(1, piece.clamp_min(0))                              # (B, Ka)
    Pr = A["P_road"]
    R = Pr.shape[-1] - 1
    rm = F.one_hot(pr.clamp(0, R - 1), R).float() * (pr >= 0)[..., None]
    rmass = (Pr[..., :R] * rm).sum(-1) + torch.where(pr >= 0, torch.zeros_like(Pr[..., R]), Pr[..., R])
    l_r = (-torch.log(rmass.clamp_min(1e-6)) * valid).sum() / valid.sum().clamp_min(1.0)
    # structure: GT-linked nodes must land on map pieces joined by the map's successor relation
    pos = L["label"] > 0.5
    l_st = torch.zeros((), device=dev)
    if pos.any():
        pb, pa, pc = L["pb"][pos], L["pa"][pos], L["pc"][pos]
        Pa, Pc = Pp[pb, pa], Pp[pb, pc]
        C = torch.eye(K1, device=dev)[None].repeat(len(pb), 1, 1)
        A1 = batch["map_adj"].to(dev)[pb, 0].float()
        # a long link crosses a suppressed connector piece: two successor steps
        C[:, :K, :K] += A1 + A1 @ A1
        C.clamp_(max=1.0)
        s = torch.einsum("pi,pij,pj->p", Pa, C, Pc)
        l_st = -torch.log(s.clamp_min(1e-6)).mean()
    info = dict(asg=float(l_a), fp=float(l_fp), road=float(l_r), struct=float(l_st))
    with torch.no_grad():
        info["acc"] = float((((Pp[..., :K] * tgt.float()).sum(-1) > 0.5) & has & valid).sum() / (has & valid).sum().clamp_min(1))
    return l_a + 0.3 * l_fp + 0.5 * l_r + 0.5 * l_st, info


def qgraph_loss(model, batch, phase, pos="l1", pix_nll=0.0, beta=0.5):
    """pos (D175): what the position terms of the pixel map and the node head measure: 'l1' the offset to the GT point, 'lateral' the distance across the GT
    line (`losses.grid_loss`, `node_loss`). pix_nll, beta (E293): the weight and the beta of the pixel scale's NLL in the pixel loss (phases 2, 7 and 10, the
    phase that trains the pyramid's additions alone: the pixel loss of phase 2); 0 = none"""
    out = model(batch, upto=PHASE_UPTO[phase], frozen=PHASE_FROZEN[phase])
    loss, info = 0.0, {}
    if phase in (2, 7, 10):
        l, i = pixel_loss(out["P"], batch, pos=pos, pix_nll=pix_nll, beta=beta)
        loss, info = loss + W["pix"] * l, {**info, **{"px_" + k: v for k, v in i.items()}}
    if phase in (3, 5, 7, 9):
        l, i = node_loss(out["no"], batch, pos=pos)
        loss, info = loss + W["node"] * l, {**info, **{"n_" + k: v for k, v in i.items()}}
    if phase in (4, 7, 9):
        l, i = link_loss(out["L"], batch)
        loss, info = loss + W["link"] * l, {**info, **{"l_" + k: v for k, v in i.items()}}
    if phase in (5, 7, 9):
        ce, pl = LSE.section_loss(out["M"], dict(piece=batch["piece"].to(out["L"]["act"].device), sstart=batch["sstart"].to(out["L"]["act"].device)), out["L"])
        loss, info = loss + W["sec"] * (ce + pl), {**info, "s_ce": float(ce), "s_pair": float(pl)}
    if phase in (6, 7, 9):
        l, i = assign_loss(out["A"], out["L"], batch)
        loss, info = loss + W["asg"] * l, {**info, **{"a_" + k: v for k, v in i.items()}}
    return loss, info
