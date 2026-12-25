"""The curve loss of the token head's links (D177, the owner's design of 2026-11-29): the curve a link draws between two tokens lies on the GT lane centre
and runs in its direction. No target point: the GT gives the lines, the tokens' positions and headings move through the curves (end to end).

    loss, info = curve_loss(out, pos, dirv, lines)       # out: the head's output; pos / dirv (B, K, 2) the tokens' (live: the node head's); lines: per frame (g05, t05)

The curve of a link i -> j is the read-out's Hermite curve (`lane_readout`: handles chord x 1/3 for a short link, the head's scales for a long one) from
pos_i with heading dirv_i to pos_j with dirv_j, sampled at S points (both ends included). A sample costs its distance to the lane: across the line at the
nearest GT point whose direction agrees with the curve's (cosine above COS_GATE, else the nearest of all; with its tangent), along it only beyond a line's
end (the GT points are 0.5 m apart: 0.25 m of slack), capped at CAP, plus DIR_W (1 - cos) between the curve's travel direction and the line's (a sample
costs at most CAP + 2 DIR_W = 3). Per source and class the TOP most probable successors (above P_MIN) are measured; the source's cost is
the expected cost of its links GIVEN that it links (sum p c / sum p), so the loss moves mass between successors and moves the curves, but never towards the
`none` slot: whether a token links stays the likelihood's (`loss_jtoken`). The sources are weighted by their link mass (sum p, held fixed).
info: curve (the loss), curve_lat (the mean distance of the samples, link-mass weighted), curve_links (the measured links per frame).

`direction` "chord" (`loss_qgraph.DIRECTION`): the direction term is DIR_W x the length of the difference of the two unit directions, 2 sin(a / 2) for an angle a, in
place of 1 - cos a: the same 2 DIR_W against the travel direction, but in proportion to the angle where it is small (at 3 deg fourteen times the pull), so a curve that sways about
the lane pays for its sway: two linked nodes that miss the lane by different amounts turn the curve between them, and this pull brings them to one side. Above 60 deg it pulls less than
1 - cos: it is a loss for small angles. Not joined with `sigma`.

With `sigma` (the sigma chain, PLAN_sigma_chain.md 6.1 - 6.3) the distance of a sample becomes a Laplace negative log-likelihood across the GT lane: the cost of a
sample is laplace_nll(r, b(s), beta) + alo + DIR_W (1 - cos), r = |lat| the distance across the line ONLY (R14: no pull along it), alo the plain distance beyond a
line's end (not a lateral miss), and b(s) = sqrt((1 - s) b_i^2 + s b_j^2 + b_common^2) the scale interpolated between the fused scales of the link's two tokens plus
a common-mode term (s the place along the curve, 0 at the source). With beta = 0.5 the gradient on a position is the one of the distance (the sign of the miss),
whatever b is; b is trained towards |r|. The b log b part of the NLL does not move mass between successors (review S2): the geometric part of a link's cost
is weighted by its probability, the scale part by the same probability held fixed. `sigma` = dict(b=(B, K) the fused scales, common=() tensor, beta=float); it adds to info curve_nll (the mean of
r / b + log b), curve_b (the mean b), curve_z (the mean r / b), link-mass weighted like curve_lat; `curve_lat` stays the mean distance d of D182.
`anchor_loss` is the same NLL on a token's own position: it trains the scale only, never a position."""
import torch
import torch.nn.functional as F

from lane_center.net.loss.laplace import laplace_fit, laplace_nll, laplace_norm
from lane_center.net.loss.loss_qgraph import DIRECTION, chord

S, TOP, P_MIN = 8, 3, 1e-3                           # the samples of a curve, the successors measured per source and class (class 0 short, 1 long), their floor
CAP, DIR_W, SLACK = 2.0, 0.5, 0.25
SIGMA_INFO = ("curve_nll", "curve_b", "curve_z")     # what a curve loss with `sigma` adds to info
COS_GATE, FAR = 0.5, 100.0                           # the nearest GT point is taken among those of the curve's direction (`nearest`)
CHUNK = 4096                                         # samples per block of `nearest` (its matrices are samples x GT points)
THIRD = 1.0 / 3.0


def hermite(p0, h0, p1, h1, a, b, s):
    """p0, h0, p1, h1 (N, 2), handle scales a, b (N,), s (S,) in [0, 1] -> points (N, S, 2) and travel tangents (N, S, 2) (not normalised) of the cubic of
    `qtargets.hermite`: control points p0, p0 + a c h0, p1 - b c h1, p1 with c the chord"""
    c = (p1 - p0).norm(dim=-1, keepdim=True)
    q1, q2 = p0 + a[:, None] * c * h0, p1 - b[:, None] * c * h1
    s = s[None, :, None]
    P = [x[:, None, :] for x in (p0, q1, q2, p1)]
    pts = (1 - s) ** 3 * P[0] + 3 * (1 - s) ** 2 * s * P[1] + 3 * (1 - s) * s ** 2 * P[2] + s ** 3 * P[3]
    tan = 3 * (1 - s) ** 2 * (P[1] - P[0]) + 6 * (1 - s) * s * (P[2] - P[1]) + 3 * s ** 2 * (P[3] - P[2])
    return pts, tan


def nearest(pts, tan, G, TG):
    """(M,) the index of the nearest GT point among those whose travel direction agrees with the curve's (cosine above COS_GATE; at a crossing or a merge
    the nearest point may lie on another line), the nearest of all where none agrees; no gradient"""
    with torch.no_grad():
        p, u = pts.detach().float(), F.normalize(tan.detach().float(), dim=1, eps=1e-6)
        return torch.cat([(torch.cdist(p[k:k + CHUNK], G) + FAR * (u[k:k + CHUNK] @ TG.T <= COS_GATE)).argmin(1) for k in range(0, len(p), CHUNK)]) \
            if len(p) else torch.zeros(0, dtype=torch.long, device=pts.device)


def lane_terms(pts, tan, G, TG):
    """sample points (M, 2) and their curve tangents (M, 2) against the GT centre points G (P, 2) and unit tangents TG (P, 2) -> (lat (M,), alo (M,), cos (M,))
    at the nearest GT point of their direction (`nearest`): the signed distance across the line, the distance along it beyond SLACK (0 within), the cosine of
    the travel directions"""
    j = nearest(pts, tan, G, TG)                                                        # a choice, no gradient
    g, t = G[j], TG[j]
    v = pts - g
    lat = v[:, 0] * t[:, 1] - v[:, 1] * t[:, 0]
    alo = F.relu((v * t).sum(1).abs() - SLACK)
    cos = (F.normalize(tan, dim=1, eps=1e-6) * t).sum(1)
    return lat, alo, cos


def lane_cost(pts, tan, G, TG, direction="cos"):
    """`lane_terms` -> (cost (M,), distance (M,)): the distance across the line (along it only beyond SLACK), capped at CAP, plus DIR_W (1 - cos) of the travel
    directions (`direction` chord: DIR_W 2 sin(a / 2))"""
    lat, alo, cos = lane_terms(pts, tan, G, TG)
    d = torch.sqrt(lat * lat + alo * alo + 1e-8).clamp(max=CAP)
    return d + DIR_W * (chord((2 * (1 - cos)).clamp_min(0.0)) if direction == "chord" else 1 - cos), d


def nll_cost(pts, tan, G, TG, bs, beta):
    """the NLL form of `lane_cost` for L curves of s samples each: pts, tan (L s, 2), bs (L, s) the scale at the samples -> per curve, the mean over its samples of
    (cost, norm, d, nll, z): cost = laplace_fit(r, bs, beta) + alo (capped) + DIR_W (1 - cos) with r the distance across the line only, capped at CAP: what the curve
    costs where it runs; norm = laplace_norm(bs, beta): the part of the NLL that holds the scale alone (cost + norm = laplace_nll + alo + the direction term); d the
    distance of `lane_cost` (info); nll = r / bs + log bs and z = r / bs without the weight (info, no gradient)"""
    lat, alo, cos = lane_terms(pts, tan, G, TG)
    L, s = bs.shape
    d = torch.sqrt(lat * lat + alo * alo + 1e-8).clamp(max=CAP).view(L, s)
    r = torch.sqrt(lat * lat + 1e-8).clamp(max=CAP).view(L, s)
    cost = laplace_fit(r, bs, beta) + alo.clamp(max=CAP).view(L, s) + DIR_W * (1 - cos.view(L, s))
    z = r.detach() / bs.detach()
    return cost.mean(1), laplace_norm(bs, beta).mean(1), d.mean(1), (z + bs.detach().log()).mean(1), z.mean(1)


def wmean(w, x):
    """the mean of x weighted by w, as a float; no gradient"""
    return float((w.detach() * x.detach()).sum() / w.detach().sum().clamp_min(1e-12))


def curve_loss(out, pos, dirv, lines, s=S, top=TOP, sigma=None, direction="cos"):
    """the module docstring -> (loss, info); out: logp (B, 2, K, K + 1), cand (B, 2, K, K), scale (B, K, K, 2), valid (B, K); lines: per frame (g05 (P, 2),
    t05 (P, 2)) arrays or tensors; sigma: None (the distance of D182) or dict(b (B, K) the scale of every token, common () tensor, beta float) (the NLL)"""
    assert direction in DIRECTION and (sigma is None or direction == "cos"), f"direction {direction!r}: one of {DIRECTION}, chord never with sigma"
    logp, cand, scale, valid = out["logp"], out["cand"], out["scale"], out["valid"]
    B, C, K, _ = logp.shape
    dev = logp.device
    ss = torch.linspace(0.0, 1.0, s, device=dev)
    p = logp[..., :K].float().exp() * cand
    common = None if sigma is None else torch.as_tensor(sigma["common"], device=dev).float()
    num, den, lat_num, extra, n_links = [], [], [], {}, 0
    for f in range(B):
        G, TG = (torch.as_tensor(x, dtype=torch.float32, device=dev) for x in lines[f])
        if len(G) == 0:
            continue
        val, idx = p[f].detach().topk(min(top, K), dim=-1)                             # (2, K, top): the most probable successors
        keep = (val > P_MIN) & valid[f][None, :, None]
        c_, i_, m_ = keep.nonzero(as_tuple=True)
        if len(c_) == 0:
            continue
        j_ = idx[c_, i_, m_]
        w = p[f][c_, i_, j_]                                                            # differentiable: the choice among the successors
        ab = torch.where((c_ == 1)[:, None], scale[f][i_, j_].float(), torch.full((len(c_), 2), THIRD, device=dev))
        pts, tan = hermite(pos[f][i_].float(), dirv[f][i_].float(), pos[f][j_].float(), dirv[f][j_].float(), ab[:, 0], ab[:, 1], ss)
        pts, tan = pts.reshape(-1, 2), tan.reshape(-1, 2)
        stats, norm = {}, None
        if sigma is None:
            cost, d = lane_cost(pts, tan, G, TG, direction)
            cost, d = cost.view(-1, s).mean(1), d.view(-1, s).mean(1)
        else:
            bi, bj = sigma["b"][f][i_].float(), sigma["b"][f][j_].float()               # the fused scales of the link's two ends
            bs = ((1 - ss)[None] * bi[:, None] ** 2 + ss[None] * bj[:, None] ** 2 + common ** 2).sqrt()     # (L, s)
            cost, norm, d, nll, z = nll_cost(pts, tan, G, TG, bs, sigma["beta"])
            stats = dict(curve_nll=nll, curve_b=bs.detach().mean(1), curve_z=z)
        src = c_ * K + i_                                                               # one row per source and class
        ws = torch.zeros(2 * K, device=dev).index_add(0, src, w)
        wc = torch.zeros(2 * K, device=dev).index_add(0, src, w * cost)
        has = ws > 0
        mass = ws.detach()[has]
        src_cost = wc[has] / ws[has]                                                    # the source's expected cost given that it links, weighted by its link mass below
        if norm is not None:
            # WIRING-NEUTRAL scale part (review S2): the b log b of the NLL is a property of the scale, not of where a link runs; with the link weight w on it a
            # successor whose b lies near 0.37 (the minimum of b log b) would be favoured whatever the geometry. It enters with w DETACHED (and the detached
            # link mass), so the scale keeps its gradient and the link probabilities get none from it
            wn = torch.zeros(2 * K, device=dev).index_add(0, src, w.detach() * norm)
            src_cost = src_cost + wn[has] / mass
        num.append((src_cost * mass).sum())
        den.append(mass.sum())
        lat_num.append(wmean(w, d))
        for k, x in stats.items():
            extra.setdefault(k, []).append(wmean(w, x))
        n_links += len(c_)
    if not num:
        z = logp.sum() * 0.0
        return z, dict(curve=0.0, curve_lat=float("nan"), curve_links=0.0, **({} if sigma is None else {k: float("nan") for k in SIGMA_INFO}))
    loss = torch.stack(num).sum() / torch.stack(den).sum().clamp_min(1e-12)
    return loss, dict(curve=float(loss), curve_lat=sum(lat_num) / len(lat_num), curve_links=n_links / B, **{k: sum(v) / len(v) for k, v in extra.items()})


def anchor_loss(btok, pos, dirv, wt, lines, beta):
    """the token anchor of the sigma chain (PLAN_sigma_chain.md 6.3): the Laplace NLL of every token's own miss r to the GT lane (`lane_terms` at the nearest GT
    point of its heading: across the line, and along it beyond a line's end, as a distance, capped at CAP) against its scale. btok, wt (B, K) (wt: the caller's
    weight, e.g. valid x (1 - p none), no gradient), pos, dirv (B, K, 2), lines as for `curve_loss`, beta of `laplace_nll` -> (loss, info). The loss is the
    weighted mean of the tokens of a frame, the mean over the frames that have a GT line. THE POSITION IS DETACHED: the anchor trains the scale only, never a
    node position (R14, D177). info: anchor (the loss), anchor_z (the weighted mean r / b), anchor_r (the weighted mean r)"""
    dev = btok.device
    num, zs, rs = [], [], []
    for f in range(len(btok)):
        G, TG = (torch.as_tensor(x, dtype=torch.float32, device=dev) for x in lines[f])
        if len(G) == 0:
            continue
        lat, alo, _ = lane_terms(pos[f].detach().float(), dirv[f].detach().float(), G, TG)
        r = torch.sqrt(lat * lat + alo * alo + 1e-8).clamp(max=CAP)
        b, wf = btok[f].float(), wt[f].detach().float()
        den = wf.sum().clamp_min(1e-12)
        num.append((wf * laplace_nll(r, b, beta)).sum() / den)
        zs.append(float((wf * (r / b.detach())).sum() / den))
        rs.append(float((wf * r).sum() / den))
    if not num:
        return btok.sum() * 0.0, dict(anchor=0.0, anchor_z=float("nan"), anchor_r=float("nan"))
    loss = torch.stack(num).mean()
    return loss, dict(anchor=float(loss), anchor_z=sum(zs) / len(zs), anchor_r=sum(rs) / len(rs))
