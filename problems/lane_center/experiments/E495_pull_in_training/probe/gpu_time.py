"""E495 step 4, the D189 timing: the real stage-2 trainer of the CODE THIS IS RUN FROM (`research py lane_center` from a checkout's autoresearch/), built from the
recipe of E479.a_s0 (its start state, its loader with 4 workers, bs 8, the optimiser and `--compile 1`, the recipe's 20000 steps so that the learning-rate warm-up is
the real one), stopped after `--total` steps. The wall time of every step is the time between two entries of the loss function (a GPU sync before each; `fit` syncs
anyway with its `float(gn)`); the report is the mean and median of the steps after `--warm`, the peak GPU memory, and the valid tokens and the label seconds of the
steps. Writes a JSON. The scratch run folder is `<runs>/_scratch/E495/time_<tag>` (a stopped `fit` marks it failed: it is a timing, not a run).
    research py lane_center <this file> --tag map --out <json> [--extra=--train-pull=map] [--total 40] [--warm 20]
The tags `map` (arm: `--extra=--train-pull=map`) and `off` (the control's settings) are the two timings of step 4; run each when the GPU is free."""
import argparse
import json
import os
import statistics as st
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--control", default="E479.a_s0")
ap.add_argument("--extra", action="append", default=[], help="an option of the trainer, one per use, as --extra=--train-pull=map")
ap.add_argument("--total", type=int, default=40, help="steps run (the first --warm of them are not timed: compile, caches, the loader's first batches)")
ap.add_argument("--warm", type=int, default=20)
ap.add_argument("--weights", choices=("start", "trained"), default="start", help="start = the run's own random-init start (few valid tokens); trained = the control's model.pt (about 320 valid tokens)")
A = ap.parse_args()
assert torch.cuda.is_available() and 0 < A.warm < A.total - 5, (A.warm, A.total)

from lane_center.training import bflc_paths as BP  # noqa: E402
from lane_center.training import trainer as T  # noqa: E402
from lane_center.training.train import jlive_train as JT  # noqa: E402
from lane_center.training.train import lane_train as LT  # noqa: E402

cfg = json.load(open(os.path.join(BP.RUNS, A.control, "config.json"), encoding="utf-8"))
argv = LT.stage_args(cfg, "stage2")
argv[argv.index("--name") + 1] = f"_scratch/E495/time_{A.tag}"
for e in A.extra:                                                                           # --extra=--train-pull=map -> ["--train-pull", "map"]
    k, _, v = e.partition("=")
    argv += [k] + ([v] if v else [])
a = JT.parse_args(argv)
out = dict(tag=A.tag, control=A.control, argv=argv, total=A.total, warm=A.warm, weights=A.weights, t=[], info=[])
print("steps", a.steps, "bs", a.bs, "workers", a.workers, "compile", a.compile, "train_pull", getattr(a, "train_pull", None), flush=True)


class Done(BaseException):
    pass


orig_fit = T.fit


def timed_fit(model, loss_fn, run, **kw):
    if A.weights == "trained":                                                                   # a step of a run that has learned: ~320 valid tokens, as the control's late steps
        from lane_center.net.model import lane_net as LN
        net = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, A.control, "model.pt"), device="cpu", K=JT.K)[0]
        model.b.load_state_dict(net.b.state_dict())
        model.head.load_state_dict(net.head.state_dict())
        del net

    def wrapped(m, batch):
        torch.cuda.synchronize()
        out["t"].append(time.perf_counter())
        n = len(out["t"])
        if n > 1:
            print(f"step {n - 1}: {out['t'][-1] - out['t'][-2]:.3f} s", flush=True)
        if n > A.total:
            raise Done
        loss, info = loss_fn(m, batch)
        out["info"].append({k: float(v) for k, v in (info or {}).items() if k in ("n_valid", "label_s", "nact_mean", "gate_node_prec_2m", "gt_cov")})
        return loss, info
    return orig_fit(model, wrapped, run, **kw)


T.fit = timed_fit
try:
    JT.train(a, BP.RUNS)
except Done:
    pass
t = out["t"]
d = [t[i + 1] - t[i] for i in range(len(t) - 1)]
out["step_s"] = d
w = d[A.warm:]
out.update(mean_s=st.mean(w), median_s=st.median(w), min_s=min(w), max_s=max(w), first_s=d[0], peak_alloc_gb=torch.cuda.max_memory_allocated() / 1e9,
           peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9, n_valid_mean=st.mean(i["n_valid"] for i in out["info"][A.warm:] if "n_valid" in i))
print(f"{A.tag}: steps {A.warm + 1}-{len(d)}: mean {out['mean_s']:.3f} s, median {out['median_s']:.3f}, min {out['min_s']:.3f}, max {out['max_s']:.3f}; first step {out['first_s']:.1f} s; "
      f"peak GPU {out['peak_alloc_gb']:.2f} GB allocated, {out['peak_reserved_gb']:.2f} GB reserved; valid tokens {out['n_valid_mean']:.0f}")
os.makedirs(os.path.dirname(A.out), exist_ok=True)
json.dump(out, open(A.out, "w", encoding="utf-8"), indent=1)
print("written", A.out)
