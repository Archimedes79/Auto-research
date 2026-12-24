"""Training of the road head (D199) on a lane network that stays as it is: its pyramid is frozen, the lane head is not touched, so the lanes of the written
network are the base's bit for bit.

    python -P -m lane_center.training.train.road_train --name <run>/road --base runs/<lane run>/model.pt --levels 2 4 --steps 6000 7000 5500 --out <model.pt>
    ... --graph lane --ego 0.15 --levels 1 2                 # the lane tracer: the same head on the lane pieces (`road_targets.truth_graph`)

Three phases, each a fit of its own below <name> (`trainer.fit`: checkpoint and resume): `pixel` the pixel layer alone (`loss_road.pixel_loss`), `tracker`
the tracker on the frozen pixel layer (the roll-out grows from 3 to 12 steps in the first third of the phase), `joint` both together (the tracker's loss
reaches the pixel layer; its rate PIXEL_LR_JOINT of the tracker's). The pyramid runs in float32 as at inference, the pixel layer in the fit's bf16, the
tracker in float32. Ground truth: `road_targets.RoadData` (TRAIN), the GT tool's stored road level or with --graph lane its lane pieces, the paths drawn from
the loader's seed; --ego: the share of them that begin under the car.
STOP: CONTROL in --control-dir (the step folder of the research worker) stops the running phase at a step boundary with its checkpoint; without the option
the folder <name> is watched, and a stale request there is moved aside once at the start. The phases' logs are in their folders (kill rules of a card read
the step's own log, not these).
RECORD: each phase folder holds road_phase.json (the base file's sha256, the settings, the GT's signature; graph and ego only when not the default); a folder
whose record differs is refused,
finished or not. Written: --out (never the base itself) = the base's checkpoint with `road_state`, `road_args`, `road_base` and `road_train` added.
Self-test: python -P -m lane_center.net.tests.test_road
"""
import argparse
import json
import os
import sys

import torch

from lane_center.net.loss import loss_road as LR
from lane_center.net.model import lane_net as LN
from lane_center.net.model import road as RD
from lane_center.net.prep import road_targets as RT
from lane_center.training import bflc_paths as BP
from lane_center.training import trainer as TR
from trainkit import control

PHASES = ("pixel", "tracker", "joint")
LR_PHASE = dict(pixel=1.5e-3, tracker=1.2e-3, joint=6e-4)
WD_PHASE = dict(pixel=0.03, tracker=0.02, joint=0.02)
WARMUP = dict(pixel=0.06, tracker=0.05, joint=0.05)
PIXEL_LR_JOINT = 0.25
GROW = ((0.06, 3), (0.15, 6), (0.3, 9))                # the tracker phase: the roll-out length until this part of its steps; then RD.STEP times 12
ROLL = 12


def roll(phase, step, steps):
    """the roll-out length at the phase's step `step` of `steps`"""
    if phase != "tracker":
        return ROLL
    return next((k for part, k in GROW if step < part * steps), ROLL)


def parse(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="the folder of the phases below the run root")
    p.add_argument("--base", required=True, help="the lane network's model.pt (runs/... is below the run root)")
    p.add_argument("--out", required=True, help="the model.pt to write: the base with the road head")
    p.add_argument("--levels", type=float, nargs="+", default=[2.0, 4.0])
    p.add_argument("--steps", type=int, nargs=3, default=[6000, 7000, 5500])
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--nf", type=int, default=16)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--graph", default="road", choices=RT.GRAPHS, help="what the head learns: the road level, or the lane pieces (the lane tracer)")
    p.add_argument("--ego", type=float, default=0.0, help="share of the training paths that begin under the car")
    p.add_argument("--mem", type=float, default=None, help="cap of the GPU memory as a part of the card")
    p.add_argument("--control-dir", default=None, help="the folder whose CONTROL stops the training (default <name>)")
    return p.parse_args(argv)


def phase_loss(net, phase, steps, done=0):
    """-> loss_fn(head, batch) of one phase, from its step `done` on; the pyramid under no_grad (frozen)"""
    state = dict(step=done)

    def loss_fn(head, batch):
        dev = next(head.parameters()).device
        with torch.no_grad():
            P = net.pyramid(batch["x"].to(dev, non_blocking=True).float())
        maps_t = batch["maps"].to(dev, non_blocking=True)
        with torch.set_grad_enabled(phase != "tracker"):
            maps, feat = head(P)
        info, loss = {}, 0.0
        if phase != "tracker":
            px, parts = LR.pixel_loss(maps, maps_t)
            loss = px if phase == "pixel" else LR.TRACK["pixel"] * px
            info.update({k: v.detach() for k, v in parts.items()})
        if phase != "pixel":
            k = roll(phase, state["step"], steps)
            with torch.autocast(device_type=dev.type, enabled=False):      # the tracker in float32, as it runs when it delivers
                tr, parts, more = LR.tracker_loss(head, maps, feat, batch, k)
            loss = loss + tr
            info.update({"t_" + n: v.detach() for n, v in parts.items()}, **more, roll=k)
        state["step"] += 1
        return loss, info
    return loss_fn


def check_record(run, record):
    """the phase folder's record is written, or must say the same: a folder made from other inputs is refused, finished or not"""
    path = run.path("road_phase.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            have = json.load(f)
        if have != record:
            differ = sorted(k for k in set(have) | set(record) if have.get(k) != record.get(k))
            raise SystemExit(f"{run.dir} was made from other inputs ({', '.join(differ)}): give another --name")
        return
    if os.path.exists(run.path("ckpt.pt")):
        raise SystemExit(f"{run.dir} holds a checkpoint without its record road_phase.json: give another --name")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)


def main(argv):
    a = parse(argv)
    base, out = BP.resolve(a.base), BP.resolve(a.out)
    if os.path.realpath(base) == os.path.realpath(out):
        raise SystemExit(f"--out {a.out} is the base itself: the base network is never rewritten")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.mem and dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.mem)
    if a.control_dir is None:
        cdir = os.path.join(BP.RUNS, a.name)
        os.makedirs(cdir, exist_ok=True)
        control.clear_stale(cdir)                              # once, before the phases: a stop request between two of them is obeyed by the next
    else:
        cdir = BP.resolve(a.control_dir)
    net = LN.LaneNet.from_checkpoint(base, "cpu")[0]
    net.road = None                                            # a base that holds a road head is trained anew
    torch.manual_seed(a.seed)
    head = RD.RoadHead(a.levels, a.width, a.nf, a.hidden, net.b.pyr.w)
    net.to(dev).eval()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    inputs = dict(base_sha256=BP.file_sha256(base), levels=list(head.levels), steps=list(a.steps), bs=a.bs, width=a.width, nf=a.nf, hidden=a.hidden,
                  seed=a.seed, road_signature=RT.signature(a.graph))
    inputs.update({k: v for k, v, default in (("graph", a.graph, "road"), ("ego", a.ego, 0.0)) if v != default})     # the records of before stay as they are
    done_before = []
    for phase, steps in zip(PHASES, a.steps):
        run = TR.Run(f"{a.name}/{phase}")
        check_record(run, dict(inputs, phase=phase))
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
        data = RT.RoadData("train", paths=0 if phase == "pixel" else RT.PATHS, graph=a.graph, ego=a.ego, carried=net.b.carried)
        loader = torch.utils.data.DataLoader(data, a.bs, shuffle=True, drop_last=True, num_workers=a.workers, pin_memory=dev == "cuda")
        TR.fit(head, phase_loss(net, phase, steps, TR.stored_step(run)), run, steps=steps, loader=loader, lr=LR_PHASE[phase], wd=WD_PHASE[phase],
               betas=(0.9, 0.999), eps=1e-8, warmup=WARMUP[phase], params=groups, clip=5.0, seed=a.seed, device=dev, args=vars(a), guard=False,
               control_dir=cdir)
        run.mark_done()
    assert all(torch.equal(v, net.state_dict()[k]) for k, v in before.items()), "the lane network changed: its weights must stay as the base holds them"
    ck = LN.load_checkpoint(base)
    ck.update(road_state={k: v.cpu() for k, v in head.state_dict().items()}, road_args=head.args, road_base=dict(path=a.base, sha256=inputs["base_sha256"]),
              road_train=dict(vars(a), road_signature=inputs["road_signature"], phases_before=done_before))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(ck, out + ".part")
    os.replace(out + ".part", out)
    print("written", out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
