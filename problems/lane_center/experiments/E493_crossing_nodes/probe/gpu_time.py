"""E493 task 6, D189's timing and the smoke (GPU): the real stage-2 trainer of the CODE THIS IS RUN FROM (`research py lane_center` from a checkout's autoresearch/), built
from the recipe of E479.a_s0 (its start state, its loader, bs 8, the optimiser, the recipe's 20000 steps so that the learning-rate warm-up is the real one) with the settings of
one arm of this card's json block merged into it key by key (as the arms do: nested sections), stopped after `--total` steps. The wall time of every step is the time
between two entries of the loss function (a GPU sync before each); the report is the mean / median / min / max of the steps after `--warm`, the peak GPU memory, the valid
tokens, the label seconds and the card's two counts (`n_nosrc`, `n_noown`: logged on the trainer's logging steps) and whether every loss was finite. A LabelOverflow or
any other exception of the trainer stops the script with its traceback (that is the smoke's answer). Writes a JSON. The run folder is `<runs>/_scratch/E493/time_<tag>`
(a stopped `fit` marks it failed: it is a timing, not a run).
    research py lane_center <this file> --arm steprule --tag steprule_eager --compile 0 --out <json> [--total 300 --warm 100]
    research py lane_center <this file> --arm steprule --tag steprule_comp --out <json>
    research py lane_center <this file> --arm nodestep --tag nodestep_comp --out <json>
    research py lane_center <this file> --arm steprule --dry              (CPU: builds the arguments, prints them and stops)
D189's pair is the same code, GPU and frames; the `_nodes1` tables are warm (task 5), so the build does not enter the measured steps. Run each when the GPU is free."""
import argparse
import copy
import json
import math
import os
import re
import statistics as st
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True, choices=("steprule", "nodestep"))
ap.add_argument("--tag", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--control", default="E479.a_s0")
ap.add_argument("--compile", type=int, default=None, help="override the arm's `compile` (0 = eager): the pair of D189 times steprule both ways")
ap.add_argument("--total", type=int, default=300)
ap.add_argument("--warm", type=int, default=100, help="the first --warm steps are not timed (compile, recompiles, caches, the loader's first batches)")
ap.add_argument("--dry", action="store_true")
A = ap.parse_args()
A.tag = A.tag or A.arm
assert A.dry or A.out, "--out"
assert A.dry or (torch.cuda.is_available() and 0 < A.warm < A.total - 5), (A.warm, A.total)


def merge(base, over):
    """nested sections key by key, as an arm's `set` changes the base config"""
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            merge(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


from lane_center.training import bflc_paths as BP  # noqa: E402
from lane_center.training import trainer as T  # noqa: E402
from lane_center.training.train import jlive_train as JT  # noqa: E402
from lane_center.training.train import lane_train as LT  # noqa: E402

card = open(os.path.join(HERE, "..", "experiment.md"), encoding="utf-8").read()
arms = json.loads(re.search(r"```json card\n(.*?)\n```", card, re.S).group(1))["arms"]
cfg = merge(json.load(open(os.path.join(BP.RUNS, A.control, "config.json"), encoding="utf-8")), arms[A.arm]["set"])
cfg["stage2"].pop("compile", None) if A.compile == 0 else None
if A.compile:
    cfg["stage2"]["compile"] = A.compile
argv = LT.stage_args(cfg, "stage2")
argv[argv.index("--name") + 1] = f"_scratch/E493/time_{A.tag}"
a = JT.parse_args(argv)
print("arm", A.arm, "| steps", a.steps, "bs", a.bs, "workers", a.workers, "compile", a.compile, "token_nms", getattr(a, "token_nms", None), "deliver_nms", getattr(a, "deliver_nms", None),
      "label_cover", getattr(a, "label_cover", None), "gt_intersections", getattr(a, "gt_intersections", None), flush=True)
if A.dry:
    print(" ".join(argv))
    raise SystemExit(0)
out = dict(tag=A.tag, arm=A.arm, control=A.control, argv=argv, total=A.total, warm=A.warm, t=[], info=[], losses=[])


class Done(BaseException):
    pass


orig_fit = T.fit
KEYS = ("n_valid", "label_s", "nact_mean", "gt_cov", "n_nosrc", "n_noown", "pair_cov")


def timed_fit(model, loss_fn, run, **kw):
    def wrapped(m, batch):
        torch.cuda.synchronize()
        out["t"].append(time.perf_counter())
        n = len(out["t"])
        if n > 1:
            print(f"step {n - 1}: {out['t'][-1] - out['t'][-2]:.3f} s", flush=True)
        if n > A.total:
            raise Done
        loss, info = loss_fn(m, batch)
        out["losses"].append(float(loss))
        out["info"].append(dict(step=n, **{k: float(v) for k, v in (info or {}).items() if k in KEYS}))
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
logged = [i for i in out["info"] if "n_nosrc" in i]
out.update(mean_s=st.mean(w), median_s=st.median(w), min_s=min(w), max_s=max(w), first_s=d[0], peak_alloc_gb=torch.cuda.max_memory_allocated() / 1e9,
           peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9, all_losses_finite=all(math.isfinite(x) for x in out["losses"]), first_valid_step=next((i["step"] for i in out["info"] if i.get("n_valid", 0) > 0), None),
           n_valid_last=next((i["n_valid"] for i in reversed(out["info"]) if "n_valid" in i), None), n_nosrc_last=logged[-1]["n_nosrc"] if logged else None,
           n_noown_last=logged[-1]["n_noown"] if logged else None, logged_steps=[i["step"] for i in logged])
print(f"{A.tag}: steps {A.warm + 1}-{len(d)}: mean {out['mean_s']:.3f} s, median {out['median_s']:.3f}, min {out['min_s']:.3f}, max {out['max_s']:.3f}; first step {out['first_s']:.1f} s; peak GPU "
      f"{out['peak_alloc_gb']:.2f} GB allocated, {out['peak_reserved_gb']:.2f} GB reserved; losses finite {out['all_losses_finite']}; first step with a valid token {out['first_valid_step']}; "
      f"valid tokens (last logged) {out['n_valid_last']}; n_nosrc {out['n_nosrc_last']}, n_noown {out['n_noown_last']} (logged at steps {out['logged_steps'][:6]}...)")
os.makedirs(os.path.dirname(A.out), exist_ok=True)
json.dump(out, open(A.out, "w", encoding="utf-8"), indent=1)
print("written", A.out)
