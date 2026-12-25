"""E494, the twin check (card critic, point 8): before the tracker starts (step < `--before`, 6000) the arm and its control train the same node stage on the
same data in the same order from the same start state (B' and the token head); the road head's start weights differ (the GRU takes one more input), and its
pixel loss trains the pyramid from the first step, so the rows are close, not equal. This prints, per logged key, the largest relative difference between the
arm's rows and the control's over those steps, and, where `--other` gives a second run of the control (another seed), the same for control against it: an
arm that differs from its control by about what two seeds of the control differ by has nothing systematic before the tracker; a key where it differs by
far more points at a change of the path the arm was not to change.

    python -m research py lane_center experiments/E494_top_down_lines/probe/twin.py --arm runs/E494.lines_s0 --control runs/E492.tok2_s0 [--other runs/E492.tok2_s1]
"""
import argparse
import json
import math
import os

import numpy as np

SKIP_PREFIX = ("tr_", "gpu_", "gn_tracer")                               # the tracker's rows (not started) and the memory
SKIP_KEYS = ("step", "t", "s_per_step", "lr")                            # the step and the clock


def rows(run, before):
    root = "/mnt/c/Linux/auto-research-data/runs/lane_center"                # a run as `research` names it: runs/<name> or runs/_scratch/<...> below the problem's run root
    inside = run[len("runs/"):] if run.startswith("runs/") else run
    path = next((p for p in (os.path.join(run, "stage2", "log.jsonl"), os.path.join(root, inside, "stage2", "log.jsonl")) if os.path.exists(p)), None)
    assert path, f"no stage2/log.jsonl of {run}"
    out = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            if r["step"] < before:
                out[r["step"]] = r
    return out


def spread(a, b):
    """key -> the largest |a - b| / max(|a|, |b|, 1e-9) over the steps both have"""
    out = {}
    for s in sorted(set(a) & set(b)):
        for k, v in a[s].items():
            w = b[s].get(k)
            if k in SKIP_KEYS or k.startswith(SKIP_PREFIX) or not isinstance(v, (int, float)) or not isinstance(w, (int, float)):
                continue
            if not (math.isfinite(v) and math.isfinite(w)):
                continue
            out[k] = max(out.get(k, 0.0), abs(v - w) / max(abs(v), abs(w), 1e-9))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True)
    p.add_argument("--control", required=True)
    p.add_argument("--other", default=None)
    p.add_argument("--before", type=int, default=6000)
    a = p.parse_args()
    arm, control = rows(a.arm, a.before), rows(a.control, a.before)
    d_arm = spread(arm, control)
    d_seed = spread(control, rows(a.other, a.before)) if a.other else {}
    steps = sorted(set(arm) & set(control))
    print(f"{len(steps)} logged steps below {a.before} in common ({steps[0] if steps else '-'} .. {steps[-1] if steps else '-'})")
    print(f"{'key':22s} {'arm vs control':>15s} {'control vs other':>17s}")
    for k in sorted(d_arm, key=lambda k: -d_arm[k]):
        print(f"{k:22s} {d_arm[k]:15.4g} {(d_seed.get(k, float('nan'))):17.4g}")
    if d_seed:
        worse = [k for k in d_arm if k in d_seed and d_arm[k] > 3 * max(d_seed[k], 0.01)]
        print("keys where the arm differs from the control by more than 3 times what two seeds of the control do (and 1 %):", worse or "none")
    else:
        print(f"median over keys {np.median(list(d_arm.values())):.4g}: no second seed of the control given, no reading of how much is much")


if __name__ == "__main__":
    main()
