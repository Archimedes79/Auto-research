"""E503: the memory network as it is delivered = a copy of E499.carried's model.pt whose args also name the open-end layer (the delivery `jtoken.DELIVER_LAYERS["skipgapends"]`, as `jlive_train.export`
writes a delivery) and whose b_args name the read of the carried state with the start rule (`carried.DELIVERED`). Every tensor and every other entry is the source's, bit for bit; `import.json` beside it
says the source, both sha256 and what was added.

    python3 -m research py lane_center <this file> <source run> <out> [start]    # E499.carried_s0 e503_memory_s0, both below the runs root; `start`: the start rule alone (the arm `start`)

Nothing is overwritten: <out> must not exist; it is written as <out>.part, read back, compared, loaded as the predict step loads it, and only then renamed."""
import json
import os
import sys

import numpy as np
import torch

from lane_center.net.model import jtoken as JK
from lane_center.net.model import lane_net as LN
from lane_center.net.prep import carried as CR
from lane_center.training import bflc_paths as BP

LAYERS = "skipgapends"


def same(a, b, where):
    """a and b equal entry for entry: tensors and arrays bit for bit, a float NaN equals a NaN"""
    if torch.is_tensor(a):
        ok = torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.numpy(), b.numpy(), equal_nan=a.is_floating_point())
    elif isinstance(a, np.ndarray):
        ok = isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
    elif isinstance(a, dict):
        ok = isinstance(b, dict) and list(a) == list(b)
        for k in a if ok else ():
            same(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        ok = type(a) is type(b) and len(a) == len(b)
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    else:
        ok = type(a) is type(b) and (a == b or (a != a and b != b))
    assert ok, f"{where} differs"


def main(argv):
    source, out, only = argv + [None] * (3 - len(argv))
    assert only in (None, "start"), only
    src, out = os.path.join(BP.RUNS, source, "model.pt"), os.path.join(BP.RUNS, out)
    part = out + ".part"
    for p in (out, part):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists: a delivered network is never overwritten (a .part is a failed write: look at it first)")
    ck = LN.load_checkpoint(src)
    layers = JK.DELIVER_LAYERS[LAYERS]
    old = {k: v for k, v in layers.items() if k != "open_ends"}
    assert ck["args"]["deliver_layers"] == old and all(ck["args"][k] == v for k, v in old.items()) and "open_ends" not in ck["args"], "the source does not deliver with the two layers of D222 alone"
    assert ck["b_args"]["carried"] == ck["args"]["carried"] == CR.SIGNATURE, "the source is not a network of the carried state in its plain read"
    added = {} if only else dict(deliver_layers=layers, open_ends=layers["open_ends"])
    new = dict(ck, args=dict(ck["args"], **added), b_args=dict(ck["b_args"], carried=CR.DELIVERED))
    os.makedirs(part)
    dst = os.path.join(part, "model.pt")
    torch.save(new, dst)
    back = LN.load_checkpoint(dst)
    same(new, back, "the file read back")
    same({k: v for k, v in ck.items() if k not in ("args", "b_args")}, {k: v for k, v in back.items() if k not in ("args", "b_args")}, "the source")
    net = LN.LaneNet.from_checkpoint(dst)[0]
    assert (net.head.skip, net.head.gap, net.head.ends, net.b.carried) == (layers["skip_suppress"], layers["close_gaps"], None if only else layers["open_ends"], CR.DELIVERED), "the network loaded from the file does not deliver this way"
    meta = dict(source=src, source_sha256=BP.file_sha256(src), model_sha256=BP.file_sha256(dst), added=dict(args={} if only else dict(deliver_layers=LAYERS, open_ends=layers["open_ends"]), b_args=dict(carried=CR.DELIVERED)))
    with open(os.path.join(part, "import.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    os.rename(part, out)
    print(f"written {out}: {source} with {meta['added']}; sha256 {meta['model_sha256'][:16]} (source {meta['source_sha256'][:16]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
