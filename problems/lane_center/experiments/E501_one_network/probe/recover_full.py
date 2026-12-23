"""does a direction loss repair the broken directions of a trained network UNDER THE WHOLE LOSS of its recipe? The real stage-2 step of the code this is run from (`fit` replaced by a plain loop: AdamW,
one constant rate, the gradient clipped at 3.0 per part), from the stored weights, small batches; before, during and after: the share of GT cells on VAL more than 90 deg off (`recover.read`).
    cos      the recipe
    vector   the direction term exchanged for |raw - t|^2 / 2 (`recover.py`); the direction rows are divided by the median length first, the directions stay
    cos_one  the recipe without the target side's likelihood (what E498 adds)
One form per call (the trainer's module is patched).
    python -P recover_full.py E501.one_s0 --form vector [--steps 300] [--bs 2] [--lr 1e-4] [--out x.json]"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recover  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--form", choices=("cos", "vector", "cos_one"), required=True)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--bs", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--every", type=int, default=8)
ap.add_argument("--out")
A = ap.parse_args()
torch.set_num_threads(3)

from lane_center.net.model import lane_net as LN  # noqa: E402
from lane_center.net.model import qnodes as QN  # noqa: E402
from lane_center.net.prep import lane_live_data as LLD  # noqa: E402
from lane_center.training import bflc_paths as BP  # noqa: E402
from lane_center.training import trainer as T  # noqa: E402
from lane_center.training.train import jlive_train as JT  # noqa: E402
from lane_center.training.train import jtoken_train as JKT  # noqa: E402
from lane_center.training.train import lane_train as LT  # noqa: E402

cfg = json.load(open(os.path.join(BP.RUNS, A.run, "config.json"), encoding="utf-8"))
argv = LT.stage_args(cfg, "stage2")
argv[argv.index("--name") + 1] = "_scratch/E501/recover_full"
argv += ["--bs", str(A.bs), "--workers", "0"]
a = JT.parse_args(argv)
res, t0 = {}, time.time()


class Done(Exception):
    pass


def vector_loss(no, batch, **kw):
    loss, info = NODE(no, batch, **kw)
    m, t = batch["exists"].to(loss.device) > 0.5, batch["dirv"].to(loss.device).float()
    n, raw = m.sum().clamp_min(1), no["dir_raw"].float()
    cos = ((1 - (QN.unit(raw) * t).sum(1)) * m).sum() / n
    return loss + 0.5 * ((0.5 * (raw - t).square().sum(1) * m).sum() / n - cos), info


NODE, HEAD = JT.LQG.node_loss, JKT.LJK.jtoken_loss
if A.form == "vector":
    JT.LQG.node_loss = vector_loss
if A.form == "cos_one":
    JKT.LJK.jtoken_loss = lambda out, b, **kw: HEAD({k: v for k, v in out.items() if k != "logp_in"}, b, **kw)


def fake_fit(model, loss_fn, run, *, steps, loader=None, seed=0, **kw):
    T.seed_all(seed)
    ck = LN.load_checkpoint(os.path.join(BP.RUNS, A.run, "model.pt"))
    model.b.load_state_dict(ck["b_state"])
    model.head.load_state_dict(ck["state"])
    if "road_state" in ck and getattr(model, "road", None) is not None:
        model.road.load_state_dict(ck["road_state"])
    dev = next(model.parameters()).device
    V = LLD.LiveData("val", seed=0, ident=ck["args"]["ident"], carried=model.b.carried or False)
    say = lambda k, i=None: (res.__setitem__(k, recover.read(model, V, A.every, dev)), print(A.form, k, "" if i is None else f"train dir {i:.4f}", res[k], f"{time.time() - t0:.0f} s", flush=True))  # noqa: E731
    say("before")
    if A.form == "vector":
        with torch.no_grad():
            for h in (model.b.nodes.head1, model.b.nodes.head2):
                h.weight[QN.CH["dir"]] /= res["before"]["length"]
                h.bias[QN.CH["dir"]] /= res["before"]["length"]
    parts = [[p for p in ps if p.requires_grad] for ps in (model.pyr_params(), model.node_params(), model.head_params(), model.road.parameters() if getattr(model, "road", None) is not None else [])]
    opt = torch.optim.AdamW([p for ps in parts for p in ps], lr=A.lr, weight_decay=0.01)
    it = T._endless(loader)
    for k in ("b", "h", "cov", "nact"):
        if k in model.rec:
            model.rec[k] = [0.5] * (int(a.steps) - A.steps - 200)                         # every ramp of the schedule is over
    last = []
    for k in range(A.steps):
        model.train()
        loss, info = loss_fn(model, next(it))
        opt.zero_grad(set_to_none=True)
        if loss.requires_grad and torch.isfinite(loss):
            loss.backward()
            for ps in parts:
                if ps:
                    torch.nn.utils.clip_grad_norm_(ps, 3.0)
            opt.step()
        last.append(float((info or {}).get("b_dir", float("nan"))))
        if (k + 1) % 100 == 0:
            say(f"step{k + 1}", sum(last[-100:]) / 100)
    raise Done


T.fit = fake_fit
try:
    JT.train(a, BP.RUNS)
except Done:
    pass
if A.out:
    json.dump(res, open(A.out, "w", encoding="utf-8"), indent=1)
