"""E490, tasks 5 to 7: a layered network = a copy of a source network's model.pt with the open-end layer's key `open_ends` added to its args (the
five settings of `jtoken.ENDS_KEYS`, the card's table with `flag` given), every tensor and every other entry equal to the source's; `import.json`
beside it (the source, both sha256, the added args, as the imports of E436 / E472).

    research py lane_center --write <out> <this file> <source run> <out> [--flag F]

<source run> is a run folder below the runs root (E477.forkall_s0); <out> is a folder below the runs root, absolute or relative to it: a trial
network below `_scratch/E490/nets/` (tasks 5, 6) or an import `e490_<arm>_s<seed>` (task 7). It must not exist yet; nothing is overwritten. The
written file is read back: every tensor equal to the source's, and the head built from its args (`lane_net.build_head`) carries the layer at
exactly these settings."""
import argparse
import json
import os
import sys

import torch

from lane_center.net.model import jtoken as JK
from lane_center.net.model import lane_net as LN
from lane_center.training import bflc_paths as BP

SETTINGS = dict(sigma=0.01, flag=0.5, t_short=0.3, t_long=0.2, keep=0.6)   # the card's table; `flag` is chosen in task 5


def same(a, b, where="ck"):
    """a and b equal entry for entry: tensors bit for bit (dtype, shape, values), dicts / lists / tuples by their parts, the rest by =="""
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), f"{where}: the tensor differs"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and sorted(a) == sorted(b), f"{where}: the keys differ"
        for k in a:
            same(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), f"{where}: the lengths differ"
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--flag", type=float, default=SETTINGS["flag"])
    a = ap.parse_args(argv)
    cfg = dict(SETTINGS, flag=a.flag)
    assert sorted(cfg) == sorted(JK.ENDS_KEYS) and 0.0 < a.flag < 1.0, cfg
    src = os.path.join(BP.RUNS, a.source, "model.pt")
    out = os.path.normpath(a.out if os.path.isabs(a.out) else os.path.join(BP.RUNS, a.out))
    assert os.path.commonpath([out, os.path.normpath(BP.RUNS)]) == os.path.normpath(BP.RUNS) and out != os.path.normpath(BP.RUNS), f"{out}: not below the runs root"
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: a layered network is never overwritten")
    ck = LN.load_checkpoint(src)
    if "open_ends" in ck["args"]:
        raise SystemExit(f"{src}: its args hold open_ends already")
    new = dict(ck, args=dict(ck["args"], open_ends=cfg))
    os.makedirs(out)
    dst = os.path.join(out, "model.pt")
    torch.save(new, dst + ".part")
    os.replace(dst + ".part", dst)
    back = LN.load_checkpoint(dst)
    same({k: v for k, v in ck.items() if k != "args"}, {k: v for k, v in back.items() if k != "args"})
    same(dict(ck["args"], open_ends=cfg), back["args"], "args")
    assert LN.build_head(back["args"]).ends == cfg, "the head of the written args does not carry the layer at these settings"
    meta = dict(source=src, source_sha256=BP.file_sha256(src), model_sha256=BP.file_sha256(dst), added_args=dict(open_ends=cfg))
    with open(os.path.join(out, "import.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print(f"written {dst}: {a.source} with open_ends {cfg}; model sha256 {meta['model_sha256'][:16]} (source {meta['source_sha256'][:16]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
