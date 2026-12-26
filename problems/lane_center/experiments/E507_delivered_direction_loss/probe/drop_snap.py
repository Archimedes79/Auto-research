"""E507: the network trained with the length-form direction losses (E504 `both`) as it would be delivered = a copy of its model.pt whose args name the open-end layer (`jtoken.DELIVER_LAYERS["skipgapends"]`,
as E503's delivery) and no map snap (`output_snap` None: the step that moves the delivered nodes onto the pixel map is not made). The start rule is in the file already (`jlive_train.export`). Every tensor and
every other entry is the source's, bit for bit; `import.json` beside it says the source, both sha256 and what was changed.

    python3 -m research py lane_center <this file> <source run> <out> [snap]    # E504.both_s0 e507_both_s0, both below the runs root; `snap`: the same with the snap kept (the arm `withsnap`)
    ... E503.memory_s0 e507_nosnap_s0                                            # the champion, which delivers with the layer already: only the snap goes (the arm `nosnap`)
    (E503's probe folder on PYTHONPATH: `same`)

Nothing is overwritten: <out> must not exist; it is written as <out>.part, read back, compared, loaded as the predict step loads it, and only then renamed."""
import json
import os
import sys

import torch
from deliver import LAYERS, same  # path work: E503's probe

from lane_center.net.model import jtoken as JK
from lane_center.net.model import lane_net as LN
from lane_center.net.prep import carried as CR
from lane_center.training import bflc_paths as BP


def main(argv):
    source, out, keep = argv + [None] * (3 - len(argv))
    assert keep in (None, "snap"), keep
    src, out = os.path.join(BP.RUNS, source, "model.pt"), os.path.join(BP.RUNS, out)
    part = out + ".part"
    for p in (out, part):
        if os.path.exists(p):
            raise SystemExit(f"{p} exists: a delivered network is never overwritten (a .part is a failed write: look at it first)")
    ck = LN.load_checkpoint(src)
    a, layers = ck["args"], JK.DELIVER_LAYERS[LAYERS]
    old = {k: v for k, v in layers.items() if k != "open_ends"}
    champ = a["deliver_layers"] == layers and a["open_ends"] == layers["open_ends"]
    assert all(a[k] == v for k, v in old.items()) and (champ or (a["deliver_layers"] == old and not a.get("open_ends"))), "the source delivers with the layers of D222 alone or with those of E503"
    assert a.get("dir_loss") == (None if champ else "both") and a["output_snap"] and ck["b_args"]["carried"] == CR.DELIVERED, "the source is neither a run with E504.both's loss as it was exported nor the champion"
    assert not (champ and keep), "that is the champion itself"
    changed = dict(deliver_layers=layers, open_ends=layers["open_ends"], **({} if keep else dict(output_snap=None)))
    new = dict(ck, args=dict(a, **changed))
    os.makedirs(part)
    dst = os.path.join(part, "model.pt")
    torch.save(new, dst)
    back = LN.load_checkpoint(dst)
    same(new, back, "the file read back")
    same({k: v for k, v in ck.items() if k != "args"}, {k: v for k, v in back.items() if k != "args"}, "the source")
    same({k: v for k, v in a.items() if k not in changed}, {k: v for k, v in back["args"].items() if k not in changed}, "the source's args")
    net = LN.LaneNet.from_checkpoint(dst)[0]
    assert (net.head.skip, net.head.gap, net.head.ends, net.b.carried, net.out_snap) == (layers["skip_suppress"], layers["close_gaps"], layers["open_ends"], CR.DELIVERED, a["output_snap"] if keep else None), \
        "the network loaded from the file does not deliver what its args name"
    meta = dict(source=src, source_sha256=BP.file_sha256(src), model_sha256=BP.file_sha256(dst), changed=dict(deliver_layers=LAYERS, **{k: v for k, v in changed.items() if k != "deliver_layers"}))
    with open(os.path.join(part, "import.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    os.rename(part, out)
    print(f"written {out}: {source} with {meta['changed']}; sha256 {meta['model_sha256'][:16]} (source {meta['source_sha256'][:16]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
