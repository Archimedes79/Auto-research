"""E506: a run of the card with the champion's open-end layer on = a copy of its model.pt whose args also name `jtoken.DELIVER_LAYERS["skipgapends"]`, as the champion E503.memory delivers. The start rule is in
the run's file already (`jlive_train.export`). Every tensor and every other entry is the run's, bit for bit; `import.json` beside it says the source, both sha256 and what was added.

    python3 -m research py lane_center <this file> E506.more_s0 e506_more_ends_s0        # both below the runs root

Nothing is overwritten: <out> must not exist; it is written as <out>.part, read back, compared, loaded as the predict step loads it, and only then renamed."""
import json
import os
import sys

import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "E503_delivered_memory", "probe"))
from deliver import LAYERS, same  # noqa: E402  E503's probe

from lane_center.net.model import jtoken as JK
from lane_center.net.model import lane_net as LN
from lane_center.net.prep import carried as CR
from lane_center.training import bflc_paths as BP


def main(source, out):
    src, out = os.path.join(BP.RUNS, source, "model.pt"), os.path.join(BP.RUNS, out)
    part = out + ".part"
    for p in (out, part):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists: a delivered network is never overwritten (a .part is a failed write: look at it first)")
    ck, layers = LN.load_checkpoint(src), JK.DELIVER_LAYERS[LAYERS]
    a = ck["args"]
    assert a["deliver_layers"] == {k: v for k, v in layers.items() if k != "open_ends"} and not a.get("open_ends"), "the source does not deliver with the two layers of D222 alone"
    assert a.get("more") and a["output_snap"] and ck["b_args"]["carried"] == CR.DELIVERED, "the source is no run of E506 as it was exported"
    added = dict(deliver_layers=layers, open_ends=layers["open_ends"])
    new = dict(ck, args=dict(a, **added))
    os.makedirs(part)
    dst = os.path.join(part, "model.pt")
    torch.save(new, dst)
    back = LN.load_checkpoint(dst)
    same(new, back, "the file read back")
    same({k: v for k, v in ck.items() if k != "args"}, {k: v for k, v in back.items() if k != "args"}, "the source")
    same({k: v for k, v in a.items() if k not in added}, {k: v for k, v in back["args"].items() if k not in added}, "the source's args")
    net = LN.LaneNet.from_checkpoint(dst)[0]
    assert (net.head.skip, net.head.gap, net.head.ends, net.b.carried, net.out_snap) == (layers["skip_suppress"], layers["close_gaps"], layers["open_ends"], CR.DELIVERED, a["output_snap"]), "the network loaded from the file does not deliver this way"
    meta = dict(source=src, source_sha256=BP.file_sha256(src), model_sha256=BP.file_sha256(dst), added=dict(deliver_layers=LAYERS, open_ends=layers["open_ends"]))
    with open(os.path.join(part, "import.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    os.rename(part, out)
    print(f"written {out}: {source} with {meta['added']}; sha256 {meta['model_sha256'][:16]} (source {meta['source_sha256'][:16]})")


if __name__ == "__main__":
    main(*sys.argv[1:])
