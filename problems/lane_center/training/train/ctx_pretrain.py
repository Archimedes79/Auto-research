"""Phase R of the road-token arm (D200, PLAN_road_tokens.md section 4 and gate G1): the context module's self-attention (block 5) and the road tokens (blocks 12 - 14) are trained
ALONE on the frozen pyramid of B' against the cell graph of the road-level ground truth, before the arm's stage 2 starts from them. The lane network is not touched: only
`pyramid` of the B' run runs (float32, no gradient); the lane head, the node head and the road head are not read.

    python -P -m lane_center.training.train.ctx_pretrain --name <run>/phase_r --seed 0 --steps 4000 [--bs 16 --lr 1e-3 --workers 6 --ctx-rounds 1 --b-run runs/e292_a_s0 --ident e292_a --val-frames 300]

Data: the TRAIN frames of the E365 cache of B' seed `seed` (`lane_live_data.LiveData(tables=False, rcells=True)`: the frames' features and `road_cells.cells_of_token`, the road-level
GT of the GT tool, signature pinned in the record). Loss: `loss_context.road_cell_loss` (weights as the card). One AdamW group (lr, wd 0.02, 5 % warm-up, cosine, clip 3), the context
module's output projection of block 6 frozen (it is not on the road tokens' path). The fit's folder is <name>/fit (checkpoint, resume, STOP as every fit); the record
<name>/phase_r.json holds the inputs (B' file sha256, steps, bs, lr, rounds, road signature): a folder made from other inputs is refused. At the end <name>/model.pt = ctx_state +
ctx_args + the numbers of GATE G1 (the cell-graph scores of exist and succ at 0.5 on --val-frames VAL frames, the check of the module before any lane-side change; VAL serves the gate, no
choice is tuned on it) and `.done`. `jlive_train --ctx road --ctx-init <name>` starts the arm `road` from it. Test: net/tests/test_road_tokens.py"""
import argparse
import json
import os
import sys

import torch
import torch.nn as nn

import GtGenerator
from lane_center.net.loss import loss_context as LRT
from lane_center.net.model import context as CX
from lane_center.net.model import lane_net as LN
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import lane_ptok_data as LP
from lane_center.net.prep import road_cells as RC
from lane_center.training import bflc_paths as BP
from lane_center.training import trainer as TR
from trainkit import control

WD, WARMUP, CLIP = 0.02, 0.05, 3.0


def parse(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="the folder of the phase below the run root (<run>/phase_r)")
    p.add_argument("--seed", type=int, default=0, help="B''s seed: its E365 cache's frame order and the default --b-run")
    p.add_argument("--ident", default="e292_a")
    p.add_argument("--b-run", default=None, dest="b_run", help="B''s run folder (default runs/<ident>_s<seed>)")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--ctx-rounds", type=int, choices=(1, 2), default=1, dest="ctx_rounds")
    p.add_argument("--val-frames", type=int, default=300, dest="val_frames", help="the VAL frames of the gate G1 numbers at the end (every n-th of the split)")
    p.add_argument("--control-dir", default=None, dest="control_dir", help="the folder whose CONTROL stops the training (default <name>)")
    return p.parse_args(argv)


class Phase(nn.Module):
    """the context module as the fit trains it (blocks 5 and 12 - 14; the map fusion of block 6 stays at its start)"""

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        ctx.fuse.requires_grad_(False)


def collate(b):
    return dict(x=torch.stack([o["x"] for o in b]), token=[o["token"] for o in b], rcells=RC.stack([o["rcell"] for o in b]))


def loader(split, a, shuffle, every=1):
    ds = LLD.LiveData(split, a.seed, a.ident, tables=False, rcells=True)
    if every > 1:
        ds = torch.utils.data.Subset(ds, list(range(0, len(ds), every)))
    return torch.utils.data.DataLoader(ds, a.bs, shuffle=shuffle, drop_last=shuffle, num_workers=a.workers, collate_fn=collate, persistent_workers=a.workers > 0 and shuffle)


def road_forward(net, ctx, x):
    """the pyramid of the frozen B' (float32, no gradient), then blocks 5 and 12 - 14 in float32 (as `LaneNet.tokens` runs them) -> the cell grid outputs"""
    dev = next(ctx.parameters()).device
    with torch.no_grad():
        P = net.pyramid(x.to(dev, non_blocking=True).float())
    with torch.autocast(device_type=dev.type, enabled=False):
        return ctx.road_only(P)[1]


def loss_fn(net):
    def fn(model, batch):
        out = road_forward(net, model.ctx, batch["x"])
        dev = next(model.parameters()).device
        rt = {k: v.to(dev, non_blocking=True) for k, v in batch["rcells"].items()}
        loss, info = LRT.road_cell_loss(out, rt)
        with torch.no_grad():
            info.update(LRT.cell_scores({k: v.detach() for k, v in out.items()}, rt))
        return loss, info
    return fn


def check_record(run_dir, record):
    """the phase's record is written, or must say the same (a folder made from other inputs is refused, finished or not)"""
    path = os.path.join(run_dir, "phase_r.json")
    if os.path.exists(path):
        have = json.load(open(path, encoding="utf-8"))
        if have != record:
            raise SystemExit(f"{run_dir} was made from other inputs ({', '.join(sorted(k for k in set(have) | set(record) if have.get(k) != record.get(k)))}): give another --name")
        return
    os.makedirs(run_dir, exist_ok=True)
    json.dump(record, open(path, "w", encoding="utf-8"), indent=1)


@torch.no_grad()
def gate(net, ctx, a, dev):
    """the cell-graph scores on VAL frames (module docstring): the means of `cell_scores` over the batches"""
    ctx.eval()
    sums, n = {}, 0
    n_val = len(LLD.LiveData("val", a.seed, a.ident, tables=False, rcells=False))
    every = max(1, n_val // max(a.val_frames, 1))
    for b in loader("val", argparse.Namespace(**dict(vars(a), workers=0)), False, every):
        out = road_forward(net, ctx, b["x"])
        sc = LRT.cell_scores(out, {k: v.to(dev) for k, v in b["rcells"].items()})
        for k, v in sc.items():
            sums[k] = sums.get(k, 0.0) + float(v) * len(b["x"])
        n += len(b["x"])
    return {k: v / n for k, v in sums.items()} | dict(frames=n)


def main(argv):
    a = parse(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    b_run = a.b_run or LP.b_run(a.ident, a.seed)
    run_dir = os.path.join(BP.RUNS, a.name)
    if os.path.exists(os.path.join(run_dir, ".done")):
        print(f"{a.name} is complete")
        return 0
    b_file = os.path.join(BP.resolve(b_run), "model.pt")
    record = dict(b_run=b_run, b_sha256=BP.file_sha256(b_file), ident=a.ident, seed=a.seed, steps=a.steps, bs=a.bs, lr=a.lr, ctx_rounds=a.ctx_rounds, road_signature=GtGenerator.road_signature())
    check_record(run_dir, record)
    LLD.check_run_sha(LP.cache_dir("train", a.seed, a.ident, 512), b_run)            # the E365 cache was made from this B' file
    net = LN.LaneNet(LN.load_b(BP.resolve(b_run)), None).to(dev).eval()
    c = 3 * net.b.pyr.w                                                                       # feat4 and feat2 are 3 x the pyramid's width wide
    model = Phase(CX.Context(mode="road", rounds=a.ctx_rounds, c4=c, c2=c, seed=a.seed + 7919))
    cdir = BP.resolve(a.control_dir) if a.control_dir else run_dir
    os.makedirs(cdir, exist_ok=True)
    if not a.control_dir:
        control.clear_stale(cdir)
    run = TR.Run(f"{a.name}/fit")
    params = [dict(params=[p for p in model.parameters() if p.requires_grad])]
    TR.fit(model, loss_fn(net), run, steps=a.steps, loader=loader("train", a, True), lr=a.lr, wd=WD, betas=(0.9, 0.999), eps=1e-8, warmup=WARMUP, sched="cosine", params=params, clip=CLIP,
           seed=a.seed, device=dev, args=vars(a), guard=False, control_dir=cdir)
    run.mark_done()
    model.load_state_dict(TR.stored_model(run))
    scores = gate(net, model.ctx.to(dev), a, dev)
    out = os.path.join(run_dir, "model.pt")
    torch.save(dict(ctx_state={k: v.cpu() for k, v in model.ctx.state_dict().items()}, ctx_args=model.ctx.args, phase_r=dict(record, gate_g1=scores)), out + ".part")
    os.replace(out + ".part", out)
    open(os.path.join(run_dir, ".done"), "w").close()
    print("gate G1 (VAL cell-graph scores):", json.dumps(scores))
    print("written", out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
