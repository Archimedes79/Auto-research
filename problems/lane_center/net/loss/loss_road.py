"""The losses of the road head (`road.RoadHead`, D199): its pixel layer against the 1 m targets, and its tracker rolled out along paths of the road graph
(`road_targets`), end to end through the pixel layer.

    loss, parts = pixel_loss(maps, targets)
    loss, parts, info = tracker_loss(head, maps, feat, batch, steps, noise=True)      # batch: the path arrays of `road_targets.sample_paths`

TRACKER. Each path starts a trace at s0 (position and heading disturbed with `noise`); `steps` control points are predicted, with the intent of the branch the
path took at the last fork behind it. Losses: the Catmull-Rom curve through the points close to the path (2.0) and along it (1.0), every step moves one STEP
forward on it (0.5), "goes on" while the path goes on (1.0), the branches at a fork (1.5), no jerk of the heading (SMOOTH), and the pixel loss (PIXEL).
A head that reads the node tokens (`road.READ`) adds: another lane merges here (1.5), where the fork and the merge lie along the way (1.0), and the point
after the first of two reads on the path (1.0). A head that LANDS (`road.READ` land) is rolled out along `landing`: its steps are to reach the forks, the
merges and the true end of the path themselves, its labels (the branches, a merge, goes on) are those of the place a step reaches, and `at` is the distance
of the control point to the fork, merge or end it is to stand on. Tested by net/tests/test_road.py and test_jlive_tracer.py.
"""
import torch
import torch.nn.functional as F

from lane_center.net.model.road import DIR, ENTRY, FORK, OFF, ON, SBOUND, STEP, normal, slots, unit, wrap
from lane_center.net.prep import road_targets as RT

WEIGHTS = dict(on=1.0, off=0.5, dir=4.0, entry=0.5, fork=0.5)
TRACK = dict(curve=2.0, head=1.0, progress=0.5, on=1.0, branch=1.5, smooth=1.5, pixel=0.7,
             merge=1.5, at=1.0, first=1.0)                      # a head that reads the tokens (`road.READ`): another lane merges here, where the fork and the merge lie, the point of the first read
START_NOISE = dict(across=0.7, along=0.5, heading=0.12, keep_curve=0.7)
GRID = True                 # a batch whose frames all have their paths rolls out with its rows as the grid (`road.spread`); False only in the test that compares the two
# A head that lands (`landing`): from the place it stands a step goes onto the next fork, merge or true end that lies more than NEAR and at most FAR m ahead;
# one at most NEAR further along the way than a place is that place's (a node can be a fork and a merge). Both lie where the step's stride (STEP +- SBOUND x
# tanh) is not flat, and a plain step of STEP towards one further off than FAR leaves it more than NEAR ahead: every fork, merge and end more than NEAR beyond
# the start gets a place. That holds for a trace ON its places; one that is off them along the way (the start's noise, a step that fell short) may need
# another stride: `tracker_loss` asks it for the place only as far as LOW to HIGH from where it stands.
NEAR, FAR = 1.2, 4.5
LOW, HIGH = STEP - 0.9 * SBOUND, STEP + 0.9 * SBOUND          # m: the strides a landing step is asked for (inside STEP +- SBOUND, where the tanh is not flat)
assert LOW <= NEAR + 1e-6 and NEAR < FAR - STEP and STEP < FAR <= HIGH, "the strides the places ask for lie inside what a landing step can say"


def landing(s0, steps, dpos, mpos, total, end):
    """the places the roll-out of a head that lands is to reach along each path: s0 (N,) where it starts, dpos, mpos (N, decisions) the forks and merges
    (arclength; 1e5 or more: none), total (N,) the path's length, end (N,) the way truly ends there -> (places (N, steps + 1) arclengths, the first s0;
    hit (N, steps): the step is to stand on a fork, a merge or the end). A place past the end of a way that ends is no place (`tracker_loss`: goes on = no)"""
    none = torch.full_like(total, float("inf"))
    ev = torch.cat([dpos, mpos, torch.where(end, total, none)[:, None]], 1)
    ev = torch.where(ev < 1e5, ev, none[:, None])
    s, places, hit = s0, [s0], []
    for _ in range(steps):
        nxt = torch.where(ev > (s + NEAR)[:, None], ev, none[:, None]).min(1).values
        hit.append(nxt <= s + FAR)
        s = torch.where(hit[-1], nxt, s + STEP)
        places.append(s)
    return torch.stack(places, 1), torch.stack(hit, 1)


def focal(logit, g):
    h = logit.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = (g > 0.999).float()
    return -((pos * (1 - h) ** 2 * h.log()) + ((1 - pos) * (1 - g) ** 4 * h**2 * (1 - h).log())).sum() / pos.sum().clamp_min(1)


def pixel_loss(maps, t):
    """maps (B, road.OUT, 100, 100), t (B, road_targets.CHANNELS, 100, 100) -> (loss, parts): road cells (cross entropy), the offset where one way only,
    the directions on road cells (cells where roads cross count three times), entry and fork heat (focal)"""
    on, one = t[:, RT.ON_T], t[:, RT.ONE_T]
    parts = {}
    parts["on"] = F.binary_cross_entropy_with_logits(maps[:, ON], on, pos_weight=torch.full((), 2.0, device=maps.device))
    parts["off"] = ((maps[:, OFF] - t[:, RT.OFF_T]).abs().sum(1) * one).sum() / one.sum().clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(maps[:, DIR], t[:, RT.DIR_T], pos_weight=torch.full((), 3.0, device=maps.device), reduction="none")
    crowd = 1.0 + 2.0 * (1 - one)
    parts["dir"] = (bce.mean(1) * on * crowd).sum() / (on * crowd).sum().clamp_min(1)
    parts["entry"] = focal(maps[:, ENTRY], t[:, RT.ENTRY_T])
    parts["fork"] = focal(maps[:, FORK], t[:, RT.FORK_T])
    return sum(WEIGHTS[k] * v for k, v in parts.items()), parts


def catmull(points, t):
    """points (..., 4, 2), t (T,) -> (positions, derivatives) (..., T, 2) of the segment between the second and third control point"""
    t = t[:, None]
    p0, p1, p2, p3 = (points[..., i : i + 1, :] for i in range(4))
    a, b, c = 2 * p1, p2 - p0, 2 * p0 - 5 * p1 + 4 * p2 - p3
    e = -p0 + 3 * p1 - 3 * p2 + p3
    return 0.5 * (a + b * t + c * t**2 + e * t**3), 0.5 * (b + 2 * c * t + 3 * e * t**2)


def project(q, path, s_path, n, expect, window=6.0):
    """the nearest place of a path for points q (N, T, 2), only on the stretch within `window` m of `expect` (N, T) -> (distance, arclength, direction)"""
    a, b = path[:, :-1], path[:, 1:]
    ab = b - a
    length2 = (ab**2).sum(-1).clamp_min(1e-6)
    u = (((q[:, :, None] - a[:, None]) * ab[:, None]).sum(-1) / length2[:, None]).clamp(0, 1)
    c = a[:, None] + u[..., None] * ab[:, None]
    d2 = ((q[:, :, None] - c) ** 2).sum(-1)
    seg = torch.arange(a.shape[1], device=q.device)
    far = ((s_path[:, :-1][:, None] - expect[..., None]).abs() > window) | (seg[None, None] >= (n - 1)[:, None, None])
    j = (d2 + far * 1e6).argmin(-1)
    uj = torch.gather(u, 2, j[..., None])[..., 0]
    sj = torch.gather(s_path[:, :-1], 1, j) + uj * torch.gather(length2.sqrt(), 1, j)
    tang = F.normalize(torch.gather(ab, 1, j[..., None].expand(-1, -1, 2)), dim=-1)
    near = torch.gather(c, 2, j[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
    return (q - near).norm(dim=-1), sj, tang


def tracker_loss(head, maps, feat, batch, steps, noise=True, tok=None):
    """-> (loss, parts, info); batch on the host or the device: pts (B, count, P, 2), n, s0, end, dpos, davail, dpick, ok (B, count, ...). A head that reads
    the tokens: tok = `head.token_cache` of the frames' node tokens, and the batch's mpos (the merges along each path). Its further terms: `merge` (another
    lane merges within 1.5 m of the reached place), `at` (where the fork and the merge lie along the way, only at a step whose label says there is one: a
    line has no target points, R14, a fork and a merge have theirs), `first` (the point after the first of two reads lies on the path). A head that lands
    is rolled out along `landing` instead of a place every STEP: the labels of a step are those of the place it is to reach (a fork, a merge, the end: on
    it or at most NEAR further along the way). Where a step is to go (`aim`) is counted from where the trace stood before it: onto its fork, merge or end
    as far as a stride of LOW to HIGH reaches, any other step one STEP on. `progress` asks for that, `at` is the distance of the control point of a step
    that is to stand on a fork, merge or end to that point of the path, and `first` also asks the first read's point to lie that far along. Logged for it:
    at_error (the distance of those control points to the fork, merge or end itself), stride_hit / stride_plain (the mean stride said at a step that is to
    land / at any other) and stride_error (at a step that is to land: |the stride said - the way that was left to the place|)"""
    reads = getattr(head, "read", None) is not None
    land = reads and head.read["land"]
    dev = maps.device
    B, count = batch["ok"].shape
    keep = batch["ok"].reshape(-1).nonzero()[:, 0]
    if not len(keep):
        zero = maps.sum() * 0
        return zero, {}, {}
    frame = torch.arange(B).repeat_interleave(count)[keep.cpu()]
    slot, most = slots(frame, B)
    # every frame has all its paths (9 of 10 batches): the rows are the (frame, path) grid in order, and a step spreads and gathers them as views
    # (`road.spread`: the same numbers and gradients, without the indexed writes and reads)
    layout = (None if GRID and len(frame) == B * most else slot.to(dev, non_blocking=True), most)
    frame = frame.to(dev, non_blocking=True)
    pick = lambda k: batch[k].flatten(0, 1)[keep].to(dev, non_blocking=True)  # noqa: E731
    path, n, s0, end, dpos, davail, dpick = (pick(k) for k in ("pts", "n", "s0", "end", "dpos", "davail", "dpick"))
    N = len(n)
    seg = (path[:, 1:] - path[:, :-1]).norm(dim=-1)
    s_path = torch.cat([torch.zeros(N, 1, device=dev), seg.cumsum(1)], 1)
    total = s_path.gather(1, (n - 1)[:, None])[:, 0]

    def at(s):
        j = (torch.searchsorted(s_path.contiguous(), s[:, None].contiguous()) - 1).clamp(0, path.shape[1] - 2)
        j = torch.minimum(j, (n - 2)[:, None])
        a = path.gather(1, j[..., None].expand(-1, -1, 2))[:, 0]
        c = path.gather(1, (j + 1)[..., None].expand(-1, -1, 2))[:, 0]
        w = (s[:, None] - s_path.gather(1, j)) / seg.gather(1, j).clamp_min(1e-6)
        t = F.normalize(c - a, dim=-1)
        return a + w * (c - a), torch.atan2(t[:, 1], t[:, 0])

    p0, th0 = at(s0)
    _, before = at((s0 - STEP).clamp_min(0))
    kappa = wrap(th0 - before).clamp(-0.5, 0.5)
    th = th0
    if noise:
        along, across = unit(th0), normal(unit(th0))
        p0 = p0 + across * (torch.randn(N, 1, device=dev) * START_NOISE["across"]) + along * (torch.randn(N, 1, device=dev) * START_NOISE["along"])
        th = th0 + torch.randn(N, device=dev) * START_NOISE["heading"]
        kappa = kappa * (torch.rand(N, device=dev) < START_NOISE["keep_curve"])
    p1 = p0 - STEP * unit(th)
    pts = [p1 - STEP * unit(th - kappa), p1, p0]
    mem = torch.zeros(N, head.hidden, device=dev)
    ons, branches, more, strides = [], [], dict(merge=[], fork_at=[], merge_at=[], first=[]), []
    # a head that reads the tokens: the maps a step samples are made once for the roll-out, as the read-out makes them once for a frame (a head of before
    # makes them in every step, as it did)
    pm = head.sampled(maps, feat) if reads and head.meas is not None else None
    mpos = pick("mpos") if reads else None
    if land:
        places, hit = landing(s0, steps, dpos, mpos, total, end)
    for k in range(steps):
        passed = dpos <= ((places[:, k] + NEAR) if land else (s0 + STEP * k + 1.5))[:, None]     # the forks behind the place the step starts from, and the one it stands on
        last = (passed.long() * torch.arange(1, dpos.shape[1] + 1, device=dev)).max(1).values
        intent = torch.where(last > 0, dpick.gather(1, (last - 1).clamp_min(0)[:, None])[:, 0], torch.ones_like(last))
        if reads:
            o = head.step(maps, feat, frame, torch.stack(pts[-3:], 1), th, kappa, mem, intent, layout, pm, tok=tok)
            for name, held in more.items():
                if o[name] is not None:
                    held.append(o[name])
            if land:
                strides.append(o["stride"])
        else:
            o = head.step(maps, feat, frame, torch.stack(pts[-3:], 1), th, kappa, mem, intent, layout)
        pts[-2], pts[-1] = o["prev"], o["last"]
        pts.append(o["new"])
        th, kappa, mem = o["th"], o["kappa"], o["mem"]
        ons.append(o["on"])
        branches.append(o["branch"])
    Q = torch.stack(pts, 1)
    Q = torch.cat([Q, 2 * Q[:, -1:] - Q[:, -2:-1]], 1)
    control = torch.stack([Q[:, 1 + k : 5 + k] for k in range(steps)], 1)
    t = torch.arange(1, 5, device=dev) / 4.0
    sx, sd = catmull(control, t)
    if land:                                                                # the places of `landing`: a step that is to stand on the end reaches `total` itself
        reached = places[:, 1:]
        expect = places[:, :-1, None] + places.diff(dim=1)[..., None] * t[None, None]
        exists = (~end[:, None]) | (reached <= total[:, None])
        here = lambda pos: ((pos[:, None] >= reached[..., None]) & (pos[:, None] <= reached[..., None] + NEAR))  # noqa: E731  (N, steps, decisions): the step's place is this fork's or merge's
    else:
        expect = s0[:, None, None] + STEP * (torch.arange(steps, device=dev)[None, :, None] + t[None, None])
        reached = s0[:, None] + STEP * torch.arange(1, steps + 1, device=dev)[None]
        exists = (~end[:, None]) | (reached <= total[:, None] + 1.5)
        here = lambda pos: (pos[:, None] - reached[..., None]).abs() <= 1.5  # noqa: E731
    inside = expect <= total[:, None, None] + 0.5
    dist, _, tang = project(sx.flatten(1, 2), path, s_path, n, expect.flatten(1, 2))
    w = (exists[..., None] & inside).flatten(1, 2).float()
    parts = {}
    parts["curve"] = (F.smooth_l1_loss(dist.clamp_max(12.0), torch.zeros_like(dist), reduction="none", beta=0.5) * w).sum() / w.sum().clamp_min(1)
    cos = (F.normalize(sd.flatten(1, 2), dim=-1) * tang).sum(-1)
    parts["head"] = ((1 - cos) * w).sum() / w.sum().clamp_min(1)
    _, s, _ = project(torch.stack(pts[3:], 1), path, s_path, n, reached)
    wp = (exists & (reached <= total[:, None])).float()
    if land:
        # where the trace stood before each step (the start as it was disturbed), and where the step is to go from there: onto its fork, merge or end as
        # far as a stride of LOW to HIGH reaches (a trace off its place would else be asked for a stride where the tanh is flat), any other step one STEP on
        _, s_start, _ = project(p0[:, None], path, s_path, n, s0[:, None])
        came = torch.cat([s_start, s[:, :-1]], 1).detach()
        aim = torch.where(hit, torch.minimum(torch.maximum(reached, came + LOW), came + HIGH), came + STEP)
        advance = torch.cat([s_start, s], 1).diff(dim=1)
        gap = torch.where(hit, s - aim, advance - STEP)
        parts["progress"] = (F.smooth_l1_loss(gap, torch.zeros_like(gap), reduction="none") * wp).sum() / wp.sum().clamp_min(1)
    else:
        advance = torch.cat([s0[:, None], s], 1).diff(dim=1)
        parts["progress"] = (F.smooth_l1_loss(advance, torch.full_like(advance, STEP), reduction="none") * wp).sum() / wp.sum().clamp_min(1)
    ons = torch.stack(ons, 1)
    parts["on"] = F.binary_cross_entropy_with_logits(ons, exists.float())
    label = (here(dpos)[..., None].float() * davail[:, None]).amax(2)
    branch = torch.stack(branches, 1)
    each = F.binary_cross_entropy_with_logits(branch, label, pos_weight=torch.full((), 4.0, device=dev), reduction="none").mean(-1)
    parts["branch"] = (each * exists).sum() / exists.sum().clamp_min(1)
    seg2 = torch.stack(pts, 1).diff(dim=1)
    ang = torch.atan2(seg2[..., 1], seg2[..., 0] + 1e-9)
    jerk = wrap(wrap(ang.diff(dim=1)).diff(dim=1))
    ws = torch.cat([torch.zeros_like(exists[:, :1]), exists[:, 1:]], 1).float()
    parts["smooth"] = (F.smooth_l1_loss(jerk, torch.zeros_like(jerk), reduction="none", beta=0.05) * ws).sum() / ws.sum().clamp_min(1)
    with torch.no_grad():                                                   # tensors: read (and waited for) only when printed
        info = dict(lateral=(dist.clamp_max(12.0) * w).sum() / w.sum().clamp_min(1), advance=(advance * wp).sum() / wp.sum().clamp_min(1),
                    forks_found=((branch.sigmoid() > 0.5) & (label > 0.5)).sum() / label.sum().clamp_min(1))
    if reads:
        merge = torch.stack(more["merge"], 1)
        m_near, f_near = here(mpos), here(dpos)
        m_label = m_near.any(2).float()
        each = F.binary_cross_entropy_with_logits(merge, m_label, pos_weight=torch.full((), 4.0, device=dev), reduction="none")
        parts["merge"] = (each * exists).sum() / exists.sum().clamp_min(1)
        if land:                                                            # the control point of a step that is to stand on a fork, a merge or the end lies on it
            def spot(sq):                                                   # (N, steps) arclengths -> the points of the path there
                j = (torch.searchsorted(s_path.contiguous(), sq.contiguous()) - 1).clamp(0, path.shape[1] - 2)
                j = torch.minimum(j, (n - 2)[:, None])
                a, c = path.gather(1, j[..., None].expand(-1, -1, 2)), path.gather(1, (j + 1)[..., None].expand(-1, -1, 2))
                return a + ((sq - s_path.gather(1, j)) / seg.gather(1, j).clamp_min(1e-6))[..., None] * (c - a)

            stood = torch.stack(pts[3:], 1)
            off = (stood - spot(aim)).norm(dim=-1).clamp_max(12.0)          # (a trace that is lost pulls no more than one of the curve's points does)
            wa = (hit & exists).float()
            parts["at"] = (F.smooth_l1_loss(off, torch.zeros_like(off), reduction="none", beta=0.5) * wa).sum() / wa.sum().clamp_min(1)
            with torch.no_grad():                                           # logged against the fork, merge or end itself, also where the step could not be asked for it
                at_error = ((stood - spot(reached)).norm(dim=-1).clamp_max(12.0) * wa).sum() / wa.sum().clamp_min(1)
                stride, plain = torch.stack(strides, 1), (~hit).float() * wp
                info.update(stride_hit=(stride * wa).sum() / wa.sum().clamp_min(1), stride_plain=(stride * plain).sum() / plain.sum().clamp_min(1),
                            stride_error=((stride - (reached - came)).abs() * wa).sum() / wa.sum().clamp_min(1))
        else:
            at_s = s.detach()                                               # the arclength each new point truly reached: what a fork or merge is measured from
            m_off, f_off = mpos[:, None] - at_s[..., None], dpos[:, None] - at_s[..., None]  # (N, steps, decisions): m from the new point on to each merge / fork
            bound = 0.9 * STEP / 2                                          # inside the output's bound (JBOUND x tanh): a trace off its nominal arclength has targets beyond it, which would sit where the tanh is flat
            want_m = (m_off * m_near).sum(2) / m_near.sum(2).clamp_min(1)   # (two in one window: their mean)
            want_f = (f_off * f_near).sum(2) / f_near.sum(2).clamp_min(1)
            wm, wf = (m_near.any(2) & exists).float(), (f_near.any(2) & exists).float()
            err = (F.smooth_l1_loss(torch.stack(more["merge_at"], 1), want_m.clamp(-bound, bound), reduction="none", beta=0.5) * wm).sum() \
                + (F.smooth_l1_loss(torch.stack(more["fork_at"], 1), want_f.clamp(-bound, bound), reduction="none", beta=0.5) * wf).sum()
            parts["at"] = err / (wm.sum() + wf.sum()).clamp_min(1)
            at_error = ((torch.stack(more["fork_at"], 1).detach() - want_f).abs() * wf).sum() / wf.sum().clamp_min(1)
        if more["first"]:
            d1, s1, _ = project(torch.stack(more["first"], 1), path, s_path, n, reached)
            w1 = (exists & (reached <= total[:, None])).float()
            miss = F.smooth_l1_loss(d1.clamp_max(12.0), torch.zeros_like(d1), reduction="none", beta=0.5)
            if land:                                                        # the second read looks from this point: it is to lie where the step is to go, along the way as well
                miss = miss + TRACK["progress"] * F.smooth_l1_loss(s1, aim, reduction="none")
            parts["first"] = (miss * w1).sum() / w1.sum().clamp_min(1)
        with torch.no_grad():
            info.update(merges_found=((merge.sigmoid() > 0.5) & (m_label > 0.5)).sum() / m_label.sum().clamp_min(1), at_error=at_error)
    return sum(TRACK[k] * v for k, v in parts.items()), parts, info
