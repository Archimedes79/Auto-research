"""which loss term holds the broken directions of a trained network: the real stage-2 step of the code this is run from (the recipe of the stored run, `fit` replaced, no update), the gradient of every
term on the node head's raw direction, read as a torque: -d term / d angle, positive = toward the GT heading, negative = away from it. Summed over the GT cells of a batch, split by how far the
direction is off. In these units the length of the raw vector plays no part: every term reads the unit vector.
    python -P who_turns.py E501.one_s0 [--batches 30] [--bs 2] [--out x.json]"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--batches", type=int, default=30)
ap.add_argument("--bs", type=int, default=2)
ap.add_argument("--seed", type=int, default=None, help="the seed of the batch order (default: the run's)")
ap.add_argument("--out")
A = ap.parse_args()
torch.set_num_threads(3)

from lane_center.net.loss import loss_jtoken as LJ  # noqa: E402
from lane_center.net.model import lane_net as LN  # noqa: E402
from lane_center.net.model import qnodes as QN  # noqa: E402
from lane_center.training import bflc_paths as BP  # noqa: E402
from lane_center.training import trainer as T  # noqa: E402
from lane_center.training.train import jlive_train as JT  # noqa: E402
from lane_center.training.train import jtoken_train as JKT  # noqa: E402
from lane_center.training.train import lane_train as LT  # noqa: E402

BINS = (("right, below 45", 0, 45), ("45 - 90", 45, 90), ("90 - 135", 90, 135), ("above 135", 135, 181))
cfg = json.load(open(os.path.join(BP.RUNS, A.run, "config.json"), encoding="utf-8"))
argv = LT.stage_args(cfg, "stage2")
argv[argv.index("--name") + 1] = "_scratch/E501/who_turns"
argv += ["--bs", str(A.bs), "--workers", "0"]
a = JT.parse_args(argv)
seen, rows, res = {}, [], {}


class Done(Exception):
    pass


def keep(name, fn, pick=lambda r: r[0]):
    def g(*x, **k):
        r = fn(*x, **k)
        seen[name] = pick(r)
        return r
    return g


def jtoken_loss(out, batch, none_weight=1.0, fork="any", **kw):
    """the head's likelihood; its parts once more, each with its graph"""
    r = ORIG(out, batch, none_weight=none_weight, fork=fork, **kw)
    lp, cand, valid = out.get("logp_out", out["logp"]), out["cand"], out["valid"]
    G = (batch["y"].to(lp.device) > 0)[:, None] & cand
    nll = LJ._fork_nll(lp, G, batch["ygroup"].to(lp.device), LJ._source_nll(lp, G, none_weight)) if fork == "all" else LJ._source_nll(lp, G, none_weight)
    row, has = LJ.source_rows(out), G.any(-1)
    zero = torch.zeros_like(nll)
    for part, m in (("none", ~has), ("link", has)):                                      # the same frame means, only the terms of the sources without / with a successor
        seen["sources: " + part] = sum(LJ._frame_mean(torch.where(m, nll, zero)[:, c], row[:, c]) for c in range(2))
    yt = batch["ytype"].to(lp.device).long()
    wt = torch.where(yt == 0, none_weight, 1.0)
    seen["types"] = 0.5 * sum(LJ._frame_mean(torch.nn.functional.cross_entropy(t.float().flatten(0, 1), yt.flatten(), reduction="none").view_as(yt) * wt, valid, wt) for t in (out["types1"], out["types"]))
    if "logp_in" in out:
        n, hin, r_in = LJ._target_nll(out["logp_in"], G[:, 0], none_weight), G[:, 0].any(-2), cand[:, 0].any(-2) & valid
        for part, m in (("none", ~hin), ("link", hin)):
            seen["targets: " + part] = LJ._frame_mean(torch.where(m, n, torch.zeros_like(n)), r_in)
    return r


ORIG = JKT.LJK.jtoken_loss


def fake_fit(model, loss_fn, run, *, steps, loader=None, seed=0, **kw):
    T.seed_all(seed if A.seed is None else A.seed)
    net = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, A.run, "model.pt"), device="cpu", K=JT.K)[0]
    model.b.load_state_dict(net.b.state_dict())
    model.head.load_state_dict(net.head.state_dict())
    ck = LN.load_checkpoint(os.path.join(BP.RUNS, A.run, "model.pt"))
    if "road_state" in ck and getattr(model, "road", None) is not None:
        model.road.load_state_dict(ck["road_state"])
    del net
    model.train()
    JKT.LJK.jtoken_loss = jtoken_loss
    JT.LCV.curve_loss = keep("curve", JT.LCV.curve_loss)
    JT.JTR.loss = keep("tracer", JT.JTR.loss)
    tokens = model.tokens
    model.tokens = lambda *x, **k: seen.setdefault("tokens", []).append(tokens(*x, **k)) or seen["tokens"][-1]
    it = T._endless(loader)
    model.rec["b"] = [0.5] * (int(a.steps) - A.batches - 60)                              # the schedule of the last steps: every ramp is over, no gate row, no log row
    for k in ("h", "cov", "nact"):
        if k in model.rec:
            model.rec[k] = [0.5] * len(model.rec["b"])
    for k in range(A.batches):
        batch = next(it)
        seen.clear()
        loss_fn(model, batch)
        no = seen["tokens"][0][0]
        raw = no["dir_raw"]
        ex, t = batch["targets"]["exists"].to(raw.device) > 0.5, batch["targets"]["dirv"].to(raw.device).float()
        d = QN.unit(raw.detach().float())
        cos = (d * t).sum(1)
        r = t - cos[:, None] * d
        r = r / r.norm(dim=1, keepdim=True).clamp_min(1e-6)                               # the turn toward the GT heading
        ln = raw.detach().float().norm(dim=1)
        seen["direction"] = 0.5 * ((1 - (QN.unit(raw.float()) * t).sum(1)) * ex).sum() / ex.sum().clamp_min(1)
        ang = torch.rad2deg(torch.arccos(cos.clamp(-1, 1)))[ex].cpu().numpy()
        cols = {}
        for n in ("direction", "sources: link", "sources: none", "targets: link", "targets: none", "types", "curve", "tracer"):
            if n in seen and torch.is_tensor(seen[n]) and seen[n].requires_grad:
                g = torch.autograd.grad(seen[n], raw, retain_graph=True, allow_unused=True)[0]
                if g is not None:
                    cols[n] = (-(g.float() * r).sum(1) * ln)[ex].cpu().numpy()
        rows.append((ang, cols))
        print(k + 1, f"cells {len(ang)}, more than 90 deg off {(ang > 90).mean():.3f}", flush=True)
    raise Done


T.fit = fake_fit
try:
    JT.train(a, BP.RUNS)
except Done:
    pass
names = sorted({n for _, c in rows for n in c}, key=lambda n: ("direction", "sources: link", "sources: none", "targets: link", "targets: none", "types", "curve", "tracer").index(n))
ang = np.concatenate([x for x, _ in rows])
for name, lo, hi in BINS:
    m = (ang >= lo) & (ang < hi)
    res[name] = dict(cells=int(m.sum()))
    for n in names:
        v = np.concatenate([c.get(n, np.zeros(len(x))) for x, c in rows])[m] * 1e4
        res[name][n] = dict(mean=round(float(v.mean()), 3), away=round(float((v < 0).mean()), 3)) if m.any() else None
    print(f"{name:<18} {m.sum():>6} cells", "  ".join(f"{n} {res[name][n]['mean']:+.2f} ({res[name][n]['away']:.2f} away)" for n in names if res[name][n]), flush=True)
if A.out:
    json.dump(res, open(A.out, "w", encoding="utf-8"), indent=1)
sys.exit(0)
