"""E495 step 3: ONE mutant of test_lane_net again (its expected crash text was added), through the module's own `one`, after the unmutated copy of its source.
    research py lane_center <this file> "<mutant name>" """
import sys
import tempfile

from lane_center.training import bflc_paths as BP
from lane_center.net.tests import test_lane_net as A

name = sys.argv[1]
ms = [(k, m) for k, m in enumerate(A.MUTANTS) if m[1] == name]
assert len(ms) == 1, (name, len(ms))
k, m = ms[0]
with tempfile.TemporaryDirectory(dir=BP.SCRATCH) as tmp:
    first = open(A.SOURCES[m[0]], encoding="utf-8").readline()
    n0, r0 = A.one((f"same_{m[0]}", (m[0], "unmutated copy", first, first), tmp))
    assert r0 == "SURVIVED", f"{n0}: {r0}: the launcher, not the mutant, makes the child fail"
    n, r = A.one((k, m, tmp))
    print(f"{r[:170]:<12} {n}", flush=True)
sys.exit(0 if r == "killed" else 1)
