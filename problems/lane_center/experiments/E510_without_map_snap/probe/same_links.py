"""E510, the check before any number is read: a step that only moves the delivered nodes leaves the graph alone. The links (`cand`), `pnone` and `keep` of every dumped frame of two runs must be equal bit for bit;
every other field that differs is named with the number of frames (the moved positions and directions are expected there).

    python3 -P same_links.py <run> <run> [<run> <run>]      # E510.champ_s0 E510.nosnap_s0 E510.champ_s1 E510.nosnap_s1, below the runs root; CPU, seconds; exit 1 = the links differ"""
import os
import pickle
import sys

import numpy as np

from lane_center.training import bflc_paths as BP

GRAPH = ("cand", "pnone", "keep")


def equal(a, b):
    """-> the same types, shapes and bits, whatever the nesting"""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(equal, a, b))
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return a == b


def frames(run):
    with open(os.path.join(BP.RUNS, run, "token_val_live.pkl"), "rb") as fh:
        return {f["token"]: f for f in pickle.load(fh)["frames"]}


def main(runs):
    bad = 0
    for x, y in zip(runs[::2], runs[1::2], strict=True):
        a, b = frames(x), frames(y)
        assert a.keys() == b.keys() and all(k in f for f in a.values() for k in GRAPH), "other frames, or a dump without the links"
        off = {k: sum(not equal(a[t].get(k), b[t].get(k)) for t in a) for k in next(iter(a.values())) if k != "ms"}
        graph = {k: off[k] for k in GRAPH}
        bad += any(graph.values())
        print(f"{x} / {y}: {len(a)} frames; the graph differs in {graph}; other fields that differ: {({k: v for k, v in off.items() if v and k not in GRAPH}) or 'none'}")
    print("the links are the same" if not bad else "THE LINKS DIFFER")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
