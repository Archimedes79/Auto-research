"""Grid stages 1 + 2: the losses on the head output and on the sparse map; matching-free, every term differentiable.

batch: g05 (B, G, 2) GT lane points every 0.5 m in metres (padded with 1e4), t05 (B, G, 2) their travel tangents; m05 (B, G) the real-point mask.
out:   head output (B, 6, 100, 100) (`head.GridHead`); sparse = `soft_lines.sparsify(out)`.

L_p     BCE against the soft centre-lane target exp(-d^2 / 2 sigma^2) (sigma 1 m, d = cell centre to the nearest lane point) + soft Dice
L_dir   (1 - cos) between the heading and the tangent of the nearest lane point, weighted by the target
L_off   L1 of the sub-cell offset against nearest point - cell centre (cells, clipped to +-0.5), weighted by the target; pos="lateral" (D175): the
        distance of the offset position across the GT line through the nearest point (its tangent), so the GT gives the line, not a point on it
L_cov   coverage of the GT points by the vertex weights, noisy-or: C(g) = 1 - prod_c (1 - w_c K(g, c)), K = exp(-across^2 / 2 (1 m)^2 - along^2 / 2 (4
        m)^2) in the frame of the GT tangent, cell position = centre + offset; loss = mean(1 - C): a vertex pays for itself where it covers lane that nobody
        else covers
L_prec  mean over the vertex weight of the clipped distance (2 m) of the CELL CENTRE to the nearest lane point (the offset gets its gradient from L_off and
L_cov): weight off the lane is punished
L_bud   the vertex budget (`soft_lines.budget`), only the excess over `per100` vertices per 100 m of GT lane
L_nll   only with b1 (E293, `pix_sigma`): the Laplace NLL of the lateral residual against the pixel scale b1 (`scale_nll`), weighted like L_off; the residual is
        detached, the term trains the scale (and what feeds it), never the offset (R14)
Run the self-test: python -P -m lane_center.net.loss.losses
"""
import torch
import torch.nn.functional as F

from lane_center.net.loss.laplace import laplace_nll
from lane_center.net.model import soft_lines as SL
from lane_center.net.prep import targets as TG

W = dict(p=1.0, dice=1.0, dir=0.5, off=1.0, cov=2.0, prec=1.0, bud=1.0)
SIGMA = 1.0
PER100 = 12.0           # the budget the loss asks for (vertices per 100 m of GT lane); the read-out threshold is fixed separately on TRAIN
POS = ("l1", "lateral")  # what L_off measures (module docstring)


def lateral_residual(off, off_t, head_t, res=1.0):
    """the distance across the GT line of a predicted offset position, per cell (B, n, n) in metres (res: metres per cell): the part of the error `off - off_t`
    (B, 2, n, n cells; off_t the target unclipped) that lies across the line through the nearest GT point, whose unit tangent is head_t (B, 2, n, n); what
    `sparse_terms` measures with pos="lateral" (D175) and what the pixel scale is trained against"""
    err = off - off_t
    return (err[:, 0] * head_t[:, 1] - err[:, 1] * head_t[:, 0]).abs() * res


def scale_nll(r, b, wt, beta=0.5):
    """the loss of the pixel scale (E293): the Laplace NLL (`laplace.laplace_nll`) of the lateral residual r (B, n, n) metres against the scale b (B, n, n) metres,
    summed with the pixel weights wt (B, n, n; they sum to 1 per frame), mean over the frames -> (the loss, the weighted mean of r / b). r is detached here: the
    term trains the scale only, a second target for the offset would break R14 (the offset has L_off)"""
    r = r.detach()
    return (laplace_nll(r, b, beta) * wt).sum((1, 2)).mean(), ((r / b.detach()) * wt).sum((1, 2)).mean()


def sparse_terms(sp, d, off_t, g05, t05, m05, per100=PER100, k_along=4.0, k_across=1.0, head_t=None, pos="l1"):
    """the terms that act on a SPARSE map sp (B, 5, n, n) [w, cos, sin, ox, oy]: the head's own, or the fused map of the hold: offset, coverage (noisy-or),
    precision, vertex budget. d (B, n, n) distance of the cell centres to the nearest GT point, off_t the offset target (cells), g05 / t05 / m05 the padded GT
    points, tangents and mask, head_t (B, 2, n, n) the tangent at the nearest point (pos="lateral" only) -> dict of tensors"""
    assert pos in POS and (pos == "l1" or head_t is not None), f"pos {pos!r}: one of {POS}, 'lateral' with head_t"
    B = sp.shape[0]
    wt = TG.heat(d, SIGMA)
    wt = wt / (wt.sum((1, 2), keepdim=True) + 1e-6)
    if pos == "l1":
        l_off = ((sp[:, 3:5] - off_t.clamp(-0.5, 0.5)).abs().sum(1) * wt).sum((1, 2))
    else:
        l_off = (lateral_residual(sp[:, 3:5], off_t, head_t) * wt).sum((1, 2))      # the target unclipped: only its part across the line counts
    wv = sp[:, 0]
    pos = SL.positions(sp, 1.0, (-50.0, -50.0)).flatten(2)                       # (B, 2, n*n) metres
    pts = g05[:, ::2]                                                           # one lane point per metre
    tan = t05[:, ::2]
    ok = m05[:, ::2]
    l_cov = []
    for b in range(B):
        rel = pos[b].T[None, :, :] - pts[b][:, None, :]                          # (G, n*n, 2)
        lon = (rel * tan[b][:, None, :]).sum(-1)
        lat = rel[..., 0] * tan[b][:, None, 1] - rel[..., 1] * tan[b][:, None, 0]
        K = torch.exp(-(lat / k_across) ** 2 / 2 - (lon / k_along) ** 2 / 2)
        logsurv = torch.log1p(-(wv[b].flatten()[None, :] * K).clamp(max=0.999)).sum(1)       # log prod (1 - w K)
        l_cov.append((torch.exp(logsurv) * ok[b]).sum() / ok[b].sum().clamp_min(1.0))      # exp(logsurv) = 1 - C
    dc = d.clamp(max=2.0)
    l_prec = (wv * dc).sum((1, 2)) / (wv.sum((1, 2)) + 1.0)
    l_bud = SL.budget(sp, m05.sum(1) * 0.5, per100)
    return dict(off=l_off.mean(), cov=torch.stack(l_cov).mean(), prec=l_prec.mean(), bud=l_bud.mean())


def grid_loss(out, batch, w=W, per100=PER100, sigma=SIGMA, k_along=4.0, k_across=1.0, pos="l1", b1=None, beta=0.5):
    """-> (loss, dict of floats); pos: what L_off measures (POS); b1 (B, n, n) the pixel scale in metres (E293): adds L_nll with the weight w["nll"] (the caller
    passes `w=dict(W, nll=weight)`), with beta of the beta-NLL, and `b1_mean` (the pixel-weighted mean scale) and `z1` (the pixel-weighted mean r / b1; 1 =
    calibrated) to the info; b1=None is the loss of before, bit for bit"""
    with torch.autocast(device_type="cuda", enabled=False):
        out = out.float()
        g05, t05, m05 = batch["g05"].float(), batch["t05"].float(), batch["m05"].float()
        B, _, n, _ = out.shape
        with torch.no_grad():
            d, off_t, head_t, _ = TG.cell_targets(g05, t05, n=n)
            T = TG.heat(d, sigma)
        logit = out[:, 0]
        l_p = F.binary_cross_entropy_with_logits(logit, T)
        pr = torch.sigmoid(logit)
        dice = 1 - (2 * (pr * T).sum((1, 2)) + 1) / (pr.sum((1, 2)) + T.sum((1, 2)) + 1)
        wt = T / (T.sum((1, 2), keepdim=True) + 1e-6)
        h = out[:, 1:3] / torch.sqrt((out[:, 1:3] ** 2).sum(1, keepdim=True) + 1e-6)
        l_dir = ((1 - (h * head_t).sum(1)) * wt).sum((1, 2))
        sp = SL.sparsify(out)
        st = sparse_terms(sp, d, off_t, g05, t05, m05, per100, k_along, k_across, head_t=head_t, pos=pos)
        l_off, l_cov, l_prec, l_bud = st["off"], st["cov"], st["prec"], st["bud"]
        wv, lines_m = sp[:, 0], m05.sum(1) * 0.5
        terms = dict(p=l_p, dice=dice.mean(), dir=l_dir.mean(), off=l_off.mean(), cov=l_cov.mean(), prec=l_prec.mean(), bud=l_bud.mean())
        if b1 is not None:
            assert "nll" in w, "b1 given: the weight of the pixel NLL is w['nll']"
            b1 = b1.float()
            terms["nll"], z1 = scale_nll(lateral_residual(sp[:, 3:5], off_t, head_t), b1, wt, beta)
        loss = sum(w[k] * v for k, v in terms.items())
        info = {k: float(v) for k, v in terms.items()}
        info["vgt100"] = float((wv.sum((1, 2)) / lines_m.clamp_min(1.0)).mean() * 100)     # the soft vertex mass per 100 m (before the read-out)
        if b1 is not None:
            info["b1_mean"], info["z1"] = float((b1.detach() * wt).sum((1, 2)).mean()), float(z1)
    return loss, info


def _selftest():
    torch.manual_seed(0)
    B, n = 2, 100
    ys = torch.linspace(-40, 39.5, 160)
    # a lane along y at x = 0.2 (not between two cells: that is a tie of the ridge)
    g = torch.stack([torch.full((160,), 0.2), ys], 1)
    t = torch.tensor([0.0, 1.0]).expand(160, 2)
    batch = dict(g05=g[None].repeat(B, 1, 1), t05=t[None].repeat(B, 1, 1), m05=torch.ones(B, 160))
    # the perfect output must have a lower loss than the zero output and the shifted one
    from_oracle = torch.zeros(B, 6, n, n)
    d, off, head, _ = TG.cell_targets(batch["g05"], batch["t05"])
    p = TG.heat(d).clamp(1e-4, 1 - 1e-4)
    from_oracle[:, 0] = torch.log(p / (1 - p))
    from_oracle[:, 1:3] = head
    from_oracle[:, 3:5] = torch.atanh(off.clamp(-0.5, 0.5) * 2 * 0.999)
    gate = torch.full((B, n, n), -6.0)
    gate[:, 50, 5::9] = 6.0                                                           # a vertex every 9 m on the lane (cells x = 50 -> -50 + 50.5 = 0.5 m)
    from_oracle[:, 5] = gate
    l_or, i_or = grid_loss(from_oracle, batch)
    zero = torch.zeros(B, 6, n, n)
    l_zero, i_zero = grid_loss(zero, batch)
    shifted = torch.roll(from_oracle, 5, dims=2)
    l_sh, i_sh = grid_loss(shifted, batch)
    print("loss oracle", float(l_or), "zero", float(l_zero), "shifted 5 m", float(l_sh), "| oracle terms", {k: round(v, 3) for k, v in i_or.items()})
    sparse_gate = from_oracle.clone()
    sparse_gate[:, 5] = -6.0
    sparse_gate[:, 5, 50, 5::30] = 6.0                                                 # one vertex every 30 m: the coverage must be worse than every 9 m
    _, i_sg = grid_loss(sparse_gate, batch)
    print("cov miss: every 9 m", round(i_or["cov"], 3), "every 30 m", round(i_sg["cov"], 3))
    assert l_or < l_zero and l_or < l_sh and i_or["cov"] < i_sg["cov"] and i_or["cov"] < 0.35 and i_or["p"] < 0.1
    # every output channel gets a gradient
    o = (from_oracle.clone() + 0.1 * torch.randn_like(from_oracle)).requires_grad_(True)
    loss, _ = grid_loss(o, batch)
    loss.backward()
    g_ch = o.grad.abs().sum((0, 2, 3))
    print("gradient per channel", [f"{v:.2e}" for v in g_ch.tolist()])
    assert (g_ch > 0).all()
    # the compiled coverage and vertex terms (the stage-2 trainer's --compile 1) give the numbers and the gradient of the eager ones
    d_, off_, head_, _ = TG.cell_targets(batch["g05"], batch["t05"])
    sp0 = SL.sparsify(o.detach()).detach()

    def terms(f):
        s = sp0.clone().requires_grad_(True)
        out = f(s, d_, off_, batch["g05"], batch["t05"], batch["m05"], head_t=head_, pos="lateral")
        sum(out.values()).backward()
        return torch.stack([out[k] for k in sorted(out)]).detach(), s.grad

    (va, ga), (vb, gb) = terms(sparse_terms), terms(torch.compile(sparse_terms, dynamic=True))
    assert torch.allclose(va, vb, rtol=1e-5, atol=1e-6) and torch.allclose(ga, gb, rtol=1e-4, atol=1e-6), (va - vb, (ga - gb).abs().max())
    print("compiled sparse terms: largest value difference", float((va - vb).abs().max()), "gradient", float((ga - gb).abs().max()))
    print("losses selftest ok")


if __name__ == "__main__":
    _selftest()
