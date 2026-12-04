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
OWN PATH (E469, `own` given): a measured link i -> j that is a labelled GT pair of the step is measured against the GT path between its two matched GT nodes (its own lane,
`net/prep/own_paths.py`), not against every lane going its way; every other measured link as above.
info: curve (the loss), curve_lat (the mean distance of the samples, link-mass weighted), curve_links (the measured links per frame); with `own` also curve_own (the share of the
measured links that have their own path)."""
import torch
import torch.nn.functional as F

S, TOP, P_MIN = 8, 3, 1e-3                           # the samples of a curve, the successors measured per source and class (class 0 short, 1 long), their floor
CAP, DIR_W, SLACK = 2.0, 0.5, 0.25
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


def cost_at(pts, tan, g, t):
    """sample points (M, 2) and their curve tangents (M, 2) against their nearest GT points g (M, 2) with unit tangents t (M, 2) -> (cost (M,), distance (M,)): the distance across
    the line (along it only beyond SLACK), capped at CAP, plus DIR_W (1 - cos) of the travel directions"""
    v = pts - g
    lat = v[:, 0] * t[:, 1] - v[:, 1] * t[:, 0]
    alo = F.relu((v * t).sum(1).abs() - SLACK)
    d = torch.sqrt(lat * lat + alo * alo + 1e-8).clamp(max=CAP)
    cos = (F.normalize(tan, dim=1, eps=1e-6) * t).sum(1)
    return d + DIR_W * (1 - cos), d


def lane_cost(pts, tan, G, TG):
    """`cost_at` of the samples (M, 2) at the nearest GT point of their direction among the centre points G (P, 2) with unit tangents TG (P, 2) (`nearest`)"""
    j = nearest(pts, tan, G, TG)                                                        # a choice, no gradient
    return cost_at(pts, tan, G[j], TG[j])


def pair_cost(pts, tan, i, j, own, K, G, TG):
    """the samples pts / tan (n, s, 2) of the links i -> j (n,) of a frame with K tokens: a link that is a pair of `own` against its own path (`cost_at` at the nearest point of that path,
    its direction preferred as in `nearest`), every other link as `lane_cost`. own: pairs (Q, 2) the labelled GT pairs, path (Q,) the path of each (-1: none), pts / tan (U, L, 2) and n (U,) the paths'
    points, unit tangents and lengths (`own_paths.pair_paths`) -> (cost (n s,), distance (n s,), (n,) bool the links measured against their own path)"""
    dev, s = pts.device, pts.shape[1]
    which = torch.full((K, K), -1, dtype=torch.long, device=dev)
    pairs = torch.as_tensor(own["pairs"], dtype=torch.long, device=dev)
    which[pairs[:, 0], pairs[:, 1]] = torch.as_tensor(own["path"], dtype=torch.long, device=dev)
    u = which[i, j]
    mine = u >= 0
    cost, d = pts.new_zeros(pts.shape[:2]), pts.new_zeros(pts.shape[:2])
    if not mine.all():
        c_, d_ = lane_cost(pts[~mine].reshape(-1, 2), tan[~mine].reshape(-1, 2), G, TG)
        cost[~mine], d[~mine] = c_.view(-1, s), d_.view(-1, s)
    if mine.any():
        u = u[mine]
        P, T = (torch.as_tensor(own[k], dtype=torch.float32, device=dev)[u] for k in ("pts", "tan"))      # (m, L, 2)
        pad = torch.arange(P.shape[1], device=dev)[None] >= torch.as_tensor(own["n"], dtype=torch.long, device=dev)[u][:, None]
        p, tg = pts[mine], tan[mine]
        with torch.no_grad():                                                           # the nearest point of the own path: a choice, as `nearest`
            far = FAR * (F.normalize(tg.detach(), dim=2, eps=1e-6) @ T.transpose(1, 2) <= COS_GATE)
            k = (torch.cdist(p.detach(), P) + far).masked_fill(pad[:, None], float("inf")).argmin(2)[..., None].expand(-1, -1, 2)
        c_, d_ = cost_at(p.reshape(-1, 2), tg.reshape(-1, 2), P.gather(1, k).reshape(-1, 2), T.gather(1, k).reshape(-1, 2))
        cost[mine], d[mine] = c_.view(-1, s), d_.view(-1, s)
    return cost.reshape(-1), d.reshape(-1), mine


def curve_loss(out, pos, dirv, lines, s=S, top=TOP, own=None):
    """the module docstring -> (loss, info); out: logp (B, 2, K, K + 1), cand (B, 2, K, K), scale (B, K, K, 2), valid (B, K); lines: per frame (g05 (P, 2),
    t05 (P, 2)) arrays or tensors; own: per frame the own paths of the labelled pairs (`pair_cost`) or None"""
    logp, cand, scale, valid = out["logp"], out["cand"], out["scale"], out["valid"]
    B, C, K, _ = logp.shape
    dev = logp.device
    ss = torch.linspace(0.0, 1.0, s, device=dev)
    p = logp[..., :K].float().exp() * cand
    num, den, lat_num, n_links, n_own = [], [], [], 0, 0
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
        if own is None:
            cost, d = lane_cost(pts.reshape(-1, 2), tan.reshape(-1, 2), G, TG)
        else:
            cost, d, mine = pair_cost(pts, tan, i_, j_, own[f], K, G, TG)
            n_own += int(mine.sum())
        cost, d = cost.view(-1, s).mean(1), d.view(-1, s).mean(1)
        src = c_ * K + i_                                                               # one row per source and class
        ws = torch.zeros(2 * K, device=dev).index_add(0, src, w)
        wc = torch.zeros(2 * K, device=dev).index_add(0, src, w * cost)
        has = ws > 0
        mass = ws.detach()[has]
        num.append(((wc[has] / ws[has]) * mass).sum())                                  # the source's expected cost given that it links, weighted by its link mass
        den.append(mass.sum())
        lat_num.append(float((w.detach() * d.detach()).sum() / w.detach().sum().clamp_min(1e-12)))
        n_links += len(c_)
    if not num:
        z = logp.sum() * 0.0
        return z, dict(curve=0.0, curve_lat=float("nan"), curve_links=0.0, **({} if own is None else dict(curve_own=float("nan"))))
    loss = torch.stack(num).sum() / torch.stack(den).sum().clamp_min(1e-12)
    return loss, dict(curve=float(loss), curve_lat=sum(lat_num) / len(lat_num), curve_links=n_links / B, **({} if own is None else dict(curve_own=n_own / n_links)))
