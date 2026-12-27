"""E512's lower reference: a copy of the champion's model.pt whose args name none of the five fixed steps (close tokens, skip links, gaps, open ends, map snap). Every tensor and every other entry is the source's, bit for bit;
`import.json` beside it says the source, both sha256 and what was changed.

    python3 -P bare.py <source run> <out>            # E503.memory_s0 e512_bare_s0, both below the runs root (E503's probe folder on PYTHONPATH: `same`)

Nothing is overwritten: <out> must not exist; it is written as <out>.part, read back, compared, loaded as the predict step loads it, and only then renamed."""
import json
import os
import sys

import torch
from deliver import same  # path work: E503's probe

from lane_center.net.model import lane_net as LN
from lane_center.training import bflc_paths as BP

STEPS = ("token_nms", "deliver_nms", "skip_suppress", "close_gaps", "open_ends", "deliver_layers", "output_snap")


def main(source, out):
    src, out = os.path.join(BP.RUNS, source, "model.pt"), os.path.join(BP.RUNS, out)
    part = out + ".part"
    for p in (out, part):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists: a delivered network is never overwritten (a .part is a failed write: look at it first)")
    ck = LN.load_checkpoint(src)
    a = ck["args"]
    was = LN.LaneNet.from_checkpoint(src)[0]
    assert all((was.nms, was.head.skip, was.head.gap, was.head.ends, was.out_snap)), "the source does not deliver with all five steps"
    changed = {k: None for k in STEPS if a.get(k)}
    os.makedirs(part)
    dst = os.path.join(part, "model.pt")
    torch.save(dict(ck, args=dict(a, **changed)), dst)
    back = LN.load_checkpoint(dst)
    same({k: v for k, v in ck.items() if k != "args"}, {k: v for k, v in back.items() if k != "args"}, "the source")
    same({k: v for k, v in a.items() if k not in changed}, {k: v for k, v in back["args"].items() if k not in changed}, "the source's args")
    net = LN.LaneNet.from_checkpoint(dst)[0]
    assert not any((net.nms, net.head.skip, net.head.gap, net.head.ends, net.out_snap)) and net.b.carried == was.b.carried, "the network loaded from the file still delivers with a step"
    meta = dict(source=src, source_sha256=BP.file_sha256(src), model_sha256=BP.file_sha256(dst), changed=changed)
    with open(os.path.join(part, "import.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    os.rename(part, out)
    print(f"written {out}: {source} with {changed}; sha256 {meta['model_sha256'][:16]} (source {meta['source_sha256'][:16]})")


if __name__ == "__main__":
    main(*sys.argv[1:])
