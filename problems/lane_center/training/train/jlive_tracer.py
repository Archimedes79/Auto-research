"""The lane tracer's head inside the one training run (PLAN_lane_tracer.md, "The tracer's loss in the one training run"): the road head reads the pyramid of the
step itself, so its loss trains the pyramid with the lane head's. The pixel loss acts from the first step; the tracker's loss from step `start`, ramped over
`ramp` steps, its roll-out grown as in the tracker phase of `road_train`. Off without --tracer-weight (the champion's recipe is then untouched)."""
import torch

from lane_center.net.loss import loss_road as LR
from lane_center.net.model import road as RD
from lane_center.training.train import road_train as RDT

LEVELS = (1.0, 2.0)                  # the pyramid levels the head reads, as the tracer's probe (lane_tracer_s0 / s1)
SEED = 15838                         # added to the run's seed for the head's start weights


def head(seed, pyramid_width):
    """the head at its seeded start weights; the RNG of the process is left as it was"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + SEED)
        return RD.RoadHead(LEVELS, pyramid_width=pyramid_width)


def schedule(step, steps, start, ramp):
    """step (1 = the first) -> (the part of the tracker's loss that acts, 0 - 1; its roll-out length, 0 while it does not act)"""
    if step < start:
        return 0.0, 0
    k = step - start
    return (min(1.0, (k + 1) / ramp) if ramp else 1.0), RDT.roll("tracker", k, max(steps - start, 1))


def loss(net_head, Pyr, batch, step, steps, start, ramp):
    """-> (the tracer's loss of the step, its numbers for the log); batch = dict(maps, pts, n, s0, end, dpos, davail, dpick, ok) of `road_targets`"""
    dev = Pyr["feat1"].device
    maps, feat = net_head(Pyr)
    px, parts = LR.pixel_loss(maps, batch["maps"].to(dev, non_blocking=True))
    part, roll = schedule(step, steps, start, ramp)
    if not part:
        return px, dict(tr_px=float(px.detach()), **{"tr_" + k: float(v.detach()) for k, v in parts.items()})
    with torch.autocast(device_type=dev.type, enabled=False):              # the tracker in float32, as it runs when it delivers
        track, t_parts, more = LR.tracker_loss(net_head, maps, feat, batch, roll)
    info = dict(tr_px=float(px.detach()), tr_track=float(track.detach()), tr_part=part, tr_roll=roll, **{"tr_" + k: float(v.detach()) for k, v in parts.items()})
    info.update({"tr_t_" + k: float(v.detach()) for k, v in t_parts.items()}, **{"tr_" + k: float(v) for k, v in more.items()})
    return px * (1.0 - part * (1.0 - LR.TRACK["pixel"])) + part * track, info       # the pixel weight goes from 1 to road_train's joint 0.7 with the tracker
