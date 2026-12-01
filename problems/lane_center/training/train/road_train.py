"""Training of the road head (D199) on a lane network that stays as it is: its pyramid is frozen, the lane head is not touched, so the lanes of the written
network are the base's bit for bit.

    python -P -m lane_center.training.train.road_train --name <run>/road --base runs/<lane run>/model.pt --levels 4 --steps 6000 7000 5500 --out <model.pt>

Three phases, each a fit of its own below <name> (checkpoint, resume, stop requests: `trainer.fit`): `pixel` the pixel layer alone (`loss_road.pixel_loss`),
`tracker` the tracker on the frozen pixel layer (the roll-out grows from 3 to 12 steps in the first third), `joint` both together (the tracker's loss reaches
the pixel layer; its rate PIXEL_LR_JOINT of the tracker's). Ground truth: the GT tool's stored road level (`road_targets.RoadData`, TRAIN). Written: --out =
the base's checkpoint with `road_state`, `road_args` and `road_base` (the base file's sha256) added; a phase that is complete is not run again.
Self-test: python -P -m lane_center.net.tests.test_road
"""
import argparse
import os
import sys

import torch

from lane_center.net.loss import loss_road as LR
from lane_center.net.model import lane_net as LN
from lane_center.net.model import road as RD
from lane_center.net.prep import road_targets as RT
from lane_center.training import bflc_paths as BP
from lane_center.training import trainer as TR

PHASES = ("pixel", "tracker", "joint")
LR_PHASE = dict(pixel=1.5e-3, tracker=1.2e-3, joint=6e-4)
PIXEL_LR_JOINT = 0.25
GROW = ((0.06, 3), (0.15, 6), (0.3, 9))                # the tracker phase: the roll-out length until this part of its steps; then RD.STEP times 12
ROLL = 12


def roll(phase, done, steps):
    if phase != "tracker":
        return ROLL
    return next((k for part, k in GROW if done < part * steps), ROLL)


def parse(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="the folder of the phases below the run root")
    p.add_argument("--base", required=True, help="the lane network's model.pt (runs/... is below the run root)")
    p.add_argument("--out", required=True, help="the model.pt to write: the base with the road head")
    p.add_argument("--levels", type=float, nargs="+", default=[4.0])
    p.add_argument("--steps", type=int, nargs=3, default=[6000, 7000, 5500])
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--nf", type=int, default=16)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mem", type=float, default=None, help="cap of the GPU memory as a part of the card")
    return p.parse_args(argv)


def phase_loss(net, phase, steps):
    """-> loss_fn(head, batch) of one phase; the pyramid under no_grad (frozen)"""
    state = dict(done=0)

    def loss_fn(head, batch):
        dev = next(head.parameters()).device
        with torch.no_grad():
            P = net.pyramid(batch["x"].to(dev, non_blocking=True).float())
        maps_t = batch["maps"].to(dev, non_blocking=True)
        if phase == "tracker":
            with torch.no_grad():
                maps, feat = head(P)
        else:
            maps, feat = head(P)
        maps, feat = maps.float(), feat.float()
        info = {}
        loss = 0.0
        if phase != "tracker":
            px, parts = LR.pixel_loss(maps, maps_t)
            loss = px if phase == "pixel" else LR.TRACK["pixel"] * px
            info.update({k: v.detach() for k, v in parts.items()})
        if phase != "pixel":
            k = roll(phase, state["done"], steps)
            tr, parts, more = LR.tracker_loss(head, maps, feat, batch, k)
            loss = loss + tr
            info.update({"t_" + n: v.detach() for n, v in parts.items()}, **more, roll=k)
        state["done"] += 1
        return loss, info
    return loss_fn


def main(argv):
    a = parse(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.mem and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.mem)
    base = BP.resolve(a.base)
    net = LN.LaneNet.from_checkpoint(base, "cpu")[0]
    net.road = None                                       # a base that holds a road head is trained anew
    torch.manual_seed(a.seed)
    head = RD.RoadHead(a.levels, a.width, a.nf, a.hidden, net.b.pyr.w)
    net.to(dev).eval()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    done_before = []
    for phase, steps in zip(PHASES, a.steps):
        run = TR.Run(f"{a.name}/{phase}")
        if os.path.exists(run.path(".done")):
            head.load_state_dict(TR.stored_model(run))
            done_before.append(phase)
            continue
        if steps <= 0:
            continue
        head.requires_grad_(False)
        pixel, tracker = head.pixel_params(), head.tracker_params()
        groups = dict(pixel=[dict(params=pixel)], tracker=[dict(params=tracker)],
                      joint=[dict(params=pixel, lr_mult=PIXEL_LR_JOINT), dict(params=tracker)])[phase]
        for g in groups:
            for p in g["params"]:
                p.requires_grad_(True)
        data = RT.RoadData("train", paths=0 if phase == "pixel" else RT.PATHS)
        loader = torch.utils.data.DataLoader(data, a.bs, shuffle=True, drop_last=True, num_workers=a.workers, pin_memory=dev == "cuda")
        TR.fit(head, phase_loss(net, phase, steps), run, steps=steps, loader=loader, lr=LR_PHASE[phase], wd=0.02, params=groups, clip=5.0, seed=a.seed,
               device=dev, args=vars(a), guard=False)
        run.mark_done()
    assert all(torch.equal(v, net.state_dict()[k]) for k, v in before.items()), "the lane network changed: its weights must stay as the base holds them"
    ck = LN.load_checkpoint(base)
    ck.update(road_state={k: v.cpu() for k, v in head.state_dict().items()}, road_args=head.args,
              road_base=dict(path=a.base, sha256=BP.file_sha256(base)), road_train=dict(vars(a), phases_before=done_before))
    out = BP.resolve(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(ck, out + ".part")
    os.replace(out + ".part", out)
    print("written", out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
