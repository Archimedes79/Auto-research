"""The lane tracer's head inside the one training run (PLAN_lane_tracer.md, "The tracer's loss in the one training run"): the road head reads the pyramid of the
step itself, so its loss trains the pyramid with the lane head's. The pixel loss acts from the first step; the tracker's loss from step `start`, ramped over
`ramp` steps, its roll-out grown as in the tracker phase of `road_train`. Off without --tracer-weight (the champion's recipe is then untouched)."""
import torch

from lane_center.net.loss import loss_road as LR
from lane_center.net.model import road as RD
from lane_center.training.train import road_train as RDT

LEVELS = (1.0, 2.0)                  # the pyramid levels the head reads, as the tracer's probe (lane_tracer_s0 / s1)
SEED = 15838                         # added to the run's seed for the head's start weights
# --tracer-read: the tracker's step also reads the lane head's node tokens (`road.READ`, PLAN_token_tracer.md): the pixel maps and two reads; one read; the
# tokens alone (no measurement of the pixel maps in the step; the pixel layer stays for the seeds and the second pass), two reads; land2 = tok2 whose step
# lands: it says its stride and puts its control point on the fork, the merge or the end of the way (`road.READ` land, `loss_road.landing`)
READS = dict(tok2=dict(reads=2, maps=True, land=False), tok1=dict(reads=1, maps=True, land=False), tokonly2=dict(reads=2, maps=False, land=False),
             land2=dict(reads=2, maps=True, land=True))


def head(seed, pyramid_width, read=None, tok_d=None):
    """the head at its seeded start weights; the RNG of the process is left as it was. read: a key of READS (None: the step reads the pixel maps only), tok_d:
    the width of the node tokens it then reads"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + SEED)
        return RD.RoadHead(LEVELS, pyramid_width=pyramid_width, read=None if read is None else dict(READS[read], tok_d=tok_d))


def schedule(step, steps, start, ramp):
    """step (1 = the first) -> (the part of the tracker's loss that acts, 0 - 1; its roll-out length, 0 while it does not act)"""
    if step < start:
        return 0.0, 0
    k = step - start
    return (min(1.0, (k + 1) / ramp) if ramp else 1.0), RDT.roll("tracker", k, max(steps - start, 1))


def loss(net_head, Pyr, batch, step, steps, start, ramp, tk=None):
    """-> (the tracer's loss of the step, its numbers for the log); batch = dict(maps, pts, n, s0, end, dpos, davail, dpick, mpos, ok) of `road_targets`; tk =
    the step's node tokens (`LaneNet.tokens`), which a head that reads the tokens needs: the tracker's loss then reaches the node head through them"""
    dev = Pyr["feat1"].device
    maps, feat = net_head(Pyr)
    px, parts = LR.pixel_loss(maps, batch["maps"].to(dev, non_blocking=True))
    part, roll = schedule(step, steps, start, ramp)
    if not part:
        return px, dict(tr_px=float(px.detach()), **{"tr_" + k: float(v.detach()) for k, v in parts.items()})
    with torch.autocast(device_type=dev.type, enabled=False):              # the tracker in float32, as it runs when it delivers
        tok = net_head.token_cache(tk) if net_head.read is not None else None
        track, t_parts, more = LR.tracker_loss(net_head, maps, feat, batch, roll, tok=tok)
    info = dict(tr_px=float(px.detach()), tr_track=float(track.detach()), tr_part=part, tr_roll=roll, **{"tr_" + k: float(v.detach()) for k, v in parts.items()})
    info.update({"tr_t_" + k: float(v.detach()) for k, v in t_parts.items()}, **{"tr_" + k: float(v) for k, v in more.items()})
    return px * (1.0 - part * (1.0 - LR.TRACK["pixel"])) + part * track, info       # the pixel weight goes from 1 to road_train's joint 0.7 with the tracker
