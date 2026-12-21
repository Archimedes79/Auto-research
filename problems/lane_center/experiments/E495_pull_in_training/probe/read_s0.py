"""E495, the reading of seed 0 (no verdict: the judge is INCOMPLETE because seed 1 was stopped by the card's rule): the paired comparison pull_s0 - E479.a_s0 on the score and the
guards, from the judge's own computation (`research.judge._compute`, the stored evaluations), one seed, so `pooled` is seed 0 itself.
    research py lane_center <this file> --out <json>
"""
import argparse
import json
import os
import sys

ROOT = "/mnt/c/Linux/auto-research/.claude/worktrees/pull-train"          # the E495 branch's checkout (the snapshot's code computes, evaluator files unchanged)
sys.path.insert(0, os.path.join(ROOT, "autoresearch"))
from research import judge as J  # noqa: E402
from research.launch import load_problem  # noqa: E402

PROBLEM = "lane_center"
METRICS = ("graph.topo_F1", "graph.junction_F1", "graph.F1@1.0", "graph.lanes_found", "graph.dup_frac", "graph.vert100_dp")
EXTRA = ("graph.junction_P", "graph.junction_R", "graph.F1@0.5", "graph.heading_err")

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--extra", type=int, default=0)
ap.add_argument("--metrics", default="", help="comma list of metrics instead of the default set")
a = ap.parse_args()
if a.metrics:
    METRICS, EXTRA = tuple(a.metrics.split(",")), ()
p = load_problem(PROBLEM)


def eval_id(run):
    got, missing, killed = J._results(PROBLEM, {"0": run})
    assert not missing and not killed, (run, missing, killed)
    return got["0"]["result"]["evaluation"]["id"]


c, v = eval_id("E479.a_s0"), eval_id("E495.pull_s0")
print("evaluations: control", c, "pull", v, flush=True)
out = {}
for m in METRICS + (EXTRA if a.extra else ()):
    try:
        num = J._compute(PROBLEM, ROOT, p, {"score": m, "guards": [], "boot": a.boot, "control": {"0": c}, "variant": {"0": v}})
    except Exception as e:  # noqa: BLE001
        print(f"{m:<20} ERROR {type(e).__name__}: {str(e)[:160]}", flush=True)
        out[m] = dict(error=str(e)[:300])
        continue
    po = num["pooled"]
    out[m] = dict(diff=po["diff"], lo=po["lo"], hi=po["hi"], control=po["control"], variant=po["variant"], n_scenes=po["n_scenes"])
    print(f"{m:<20} pull - control {po['diff']:+.4f} [{po['lo']:+.4f}, {po['hi']:+.4f}]  (control {po['control']:.4f}, pull {po['variant']:.4f}, {po['n_scenes']} scenes)", flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)                                # after every metric: a timeout loses nothing
json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
print("written", a.out)
