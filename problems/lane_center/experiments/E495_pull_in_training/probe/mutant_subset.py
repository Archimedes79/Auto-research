"""E495 step 3 (the master chat's reading of D235, 2026-12-20): only the NEW and CHANGED mutants of test_lane_net and test_jlive_train, each through the
module's own `one`; the full `--all` comes before the merge into main. Names from `git diff 1045f222 lane/pull-train` of the two test files.
    research py lane_center <this file> [workers]       (2 workers: about 2.5 GB each)"""
import concurrent.futures as cf
import sys
import tempfile
import time

from lane_center.training import bflc_paths as BP
from lane_center.net.tests import test_jlive_train as B
from lane_center.net.tests import test_lane_net as A

W = int(sys.argv[1]) if len(sys.argv) > 1 else 2
NA = {"tok is gathered from the wrong cells", "the pull of a run is not read", "the pull does not reach the node stage", "a pulled network keeps the unturned directions",
      "a pulled network moves its nodes again at delivery", "the pull with the fusion is accepted", "the pull with refine_positions is accepted", "a wrapped pulled B' loses its pull",
      "the grid pull keeps the unmoved positions", "the grid pull puts the cells back transposed"}
NB = {"the fusion's chain is not passed to the network (sigma chain)", "the pull's option reaches nothing", "the pull does not reach the network", "--train-pull with --fuse is accepted"}
ma = [(k, m) for k, m in enumerate(A.MUTANTS) if m[1] in NA]
mb = [(k, m) for k, m in enumerate(B.MUTANTS) if m[0] in NB]
assert len(ma) == len(NA) and len(mb) == len(NB), (len(ma), len(NA), len(mb), len(NB))
t0 = time.time()
left = []
with tempfile.TemporaryDirectory(dir=BP.SCRATCH) as tmp, cf.ThreadPoolExecutor(W) as ex:
    first = {w: open(p, encoding="utf-8").readline() for w, p in A.SOURCES.items()}
    for name, res in ex.map(A.one, [(f"same_{w}", (w, f"unmutated copy {w}", first[w], first[w]), tmp) for w in sorted({m[0] for _, m in ma})]):
        assert res == "SURVIVED", f"{name}: {res}: the launcher, not a mutant, makes the child fail"
    src = open(B.TRAIN, encoding="utf-8").read()
    name, res = B.one(("same", ("the unmutated copy", None, None), src, tmp))
    assert res == "SURVIVED", f"{name}: {res}: the launcher, not a mutant, makes the child fail"
    print(f"launcher checks ok ({time.time() - t0:.0f} s)", flush=True)
    for name, res in list(ex.map(A.one, [(k, m, tmp) for k, m in ma])) + list(ex.map(B.one, [(k, m, src, tmp) for k, m in mb])):
        print(f"{res[:170]:<12} {name}", flush=True)
        if not res.startswith("killed"):
            left.append(name)
print(f"{len(ma) + len(mb) - len(left)} of {len(ma) + len(mb)} killed in {time.time() - t0:.0f} s; left: {left}", flush=True)
sys.exit(1 if left else 0)
