"""A diagnostic of the card E458 (D200): a copy of a run's model.pt whose NEW output projections are set to 0 (the map fusion's `ctx.fuse.out` and the head's cross-attention `rfuse.o`),
so that the network is the champion's lanes again with the context module's other tensors still in place. Predicting and scoring that copy beside the run tells what the context bought:
a difference under 0.002 topo F1 together with `fuse_ratio` of the log under 0.01 is the card's reading 'not engaged'. The run folder is never changed; a record is not made (a by-hand diagnostic).

    python -P -m lane_center.tools.diagnose.ctx_ablate --run E458.road_s0 --out E458.road_s0_abl     # runs/<out>/model.pt; then lane_predict / the evaluation on it as for any run
"""
import argparse
import os

import torch

from lane_center.net.model import lane_net as LN
from lane_center.training import bflc_paths as BP

ZERO = ("ctx.fuse.out.weight", "ctx.fuse.out.bias", "rfuse.o.weight", "rfuse.o.bias")


def ablate(ck):
    """the checkpoint dict `ck` of a run with ctx, its new output projections at 0 (a new dict; the tensors are copies) -> (dict, the names set to 0)"""
    assert "ctx_state" in ck, "this run has no context module"
    out = dict(ck, state=dict(ck["state"]), ctx_state=dict(ck["ctx_state"]))
    done = []
    for k in list(out["ctx_state"]):
        if "ctx." + k in ZERO:
            out["ctx_state"][k] = torch.zeros_like(out["ctx_state"][k])
            done.append("ctx." + k)
    for k in list(out["state"]):
        if k in ZERO:
            out["state"][k] = torch.zeros_like(out["state"][k])
            done.append(k)
    return out, done


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a run under the run root with a context module")
    ap.add_argument("--out", required=True, help="the new run folder (never an existing one)")
    a = ap.parse_args(argv)
    src, dst = os.path.join(BP.RUNS, a.run, "model.pt"), os.path.join(BP.RUNS, a.out, "model.pt")
    assert not os.path.exists(dst), f"{dst} exists: give another --out"
    ck, done = ablate(LN.load_checkpoint(src))
    os.makedirs(os.path.dirname(dst))
    torch.save(ck, dst + ".part")
    os.replace(dst + ".part", dst)
    print(f"written {dst}: set to 0: {done}")


if __name__ == "__main__":
    main()
