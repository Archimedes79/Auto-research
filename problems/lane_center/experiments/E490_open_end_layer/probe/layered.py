"""E490, tasks 5 to 7: a layered network = a copy of a source network's model.pt with the open-end layer's key `open_ends` added to its args (the
five settings of `jtoken.ENDS_KEYS`, the card's table with `flag` given), every tensor and every other entry equal to the source's; `import.json`
beside it (the source, both sha256, the added args, as the imports of E436 / E472).

    research py lane_center <this file> <source run> <out> [--flag F]

<source run> is a run folder below the runs root (E477.forkall_s0); <out> is a folder below the runs root, absolute or relative to the runs root
(the fence lets `research py` write there): a trial network below `_scratch/E490/nets/` (tasks 5, 6) or an import `e490_<arm>_s<seed>` (task
7). It must not exist yet; nothing is overwritten. The folder is written as `<out>.part`, read back (every entry equal to the source's but the
added key; the head of its args, and of the whole network loaded as the predict step loads it, carries the layer at exactly these settings) and
only then renamed to <out>: a failed check leaves no <out>."""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

from lane_center.net.model import jtoken as JK
from lane_center.net.model import lane_net as LN
from lane_center.training import bflc_paths as BP

SETTINGS = dict(sigma=0.01, flag=0.5, t_short=0.3, t_long=0.2, keep=0.6)   # the card's table; `flag` is chosen in task 5


def same(a, b, where="ck"):
    """a and b equal entry for entry: tensors and numpy arrays bit for bit (dtype, shape, values; NaN equals NaN), dicts / lists / tuples by their
    parts, a float NaN equals a NaN, the rest by =="""
    if torch.is_tensor(a):
        ok = torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape
        if ok and a.is_floating_point():
            ok = torch.equal(a.isnan(), b.isnan()) and torch.equal(a.nan_to_num(0.0), b.nan_to_num(0.0))
        elif ok:
            ok = torch.equal(a, b)
        assert ok, f"{where}: the tensor differs"
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"), f"{where}: the array differs"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and sorted(a, key=repr) == sorted(b, key=repr), f"{where}: the keys differ"
        for k in a:
            same(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), f"{where}: the lengths differ"
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    elif isinstance(a, (float, np.floating)) and math.isnan(a):
        assert type(a) is type(b) and math.isnan(b), f"{where}: NaN against {b!r}"
    else:
        assert type(a) is type(b) and a == b, f"{where}: {a!r} != {b!r}"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--flag", type=float, default=SETTINGS["flag"])
    a = ap.parse_args(argv)
    cfg = dict(SETTINGS, flag=a.flag)
    assert sorted(cfg) == sorted(JK.ENDS_KEYS) and 0.0 < a.flag < 1.0, cfg
    root = os.path.normpath(BP.RUNS)
    src = os.path.join(root, a.source, "model.pt")
    out = os.path.normpath(a.out if os.path.isabs(a.out) else os.path.join(root, a.out))
    part = out + ".part"
    assert os.path.commonpath([out, root]) == root and out != root, f"{out}: not below the runs root"
    for p in (out, part):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists: a layered network is never overwritten (a {os.path.basename(part)} is a failed write: look at it first)")
    ck = LN.load_checkpoint(src)
    if "open_ends" in ck["args"]:
        raise SystemExit(f"{src}: its args hold open_ends already")
    os.makedirs(part)
    dst = os.path.join(part, "model.pt")
    torch.save(dict(ck, args=dict(ck["args"], open_ends=cfg)), dst)
    back = LN.load_checkpoint(dst)
    same({k: v for k, v in ck.items() if k != "args"}, {k: v for k, v in back.items() if k != "args"})
    same(dict(ck["args"], open_ends=cfg), back["args"], "args")
    assert LN.build_head(back["args"]).ends == cfg, "the head of the written args does not carry the layer at these settings"
    net = LN.LaneNet.from_checkpoint(dst)[0]
    assert net.head.ends == cfg, "the network loaded from the written file does not carry the layer at these settings"
    meta = dict(source=src, source_sha256=BP.file_sha256(src), model_sha256=BP.file_sha256(dst), added_args=dict(open_ends=cfg))
    with open(os.path.join(part, "import.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    os.rename(part, out)
    print(f"written {os.path.join(out, 'model.pt')}: {a.source} with open_ends {cfg}; model sha256 {meta['model_sha256'][:16]} (source {meta['source_sha256'][:16]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
