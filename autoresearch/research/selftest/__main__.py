"""The test of the research system: known answers of its parts, then the whole chain on the toy problem in a throw-away repository (nothing
of this checkout and no machine state is touched).

    python -m research.selftest [--quick]        (from autoresearch/, with the interpreter that has torch; --quick: the parts only, seconds)

The chain: new -> check -> start (snapshot, tag, workers) -> runs from the snapshot -> judge (verdict, ledger, commit) -> adopt (anchor) and
the refusals: code from outside the snapshot (the working tree raises while the runs go; a second root on the module path; an install ahead
of a run's snapshot gets no number), a break of the package style at check, a card changed after its start, a standard rule changed since
the snapshot (and its acceptance by hand under a decided decision), a score read the wrong way round, a second TEST of a run, an adoption
whose anchor test or commit fails or whose run folder is gone (base config and champions/ put back), a champion declared on an accepting
review (and not on a doubt, a stale review or none), the champion's recipe as tests see it (an imported weight never written; an open recipe
where the base config does not say what ran), an untrained control (INVALID), a kill rule (also on a later row, in a step's own folder),
stop and resume, a registration without a DONE verdict, a holdout read (also with the variables of a TEST run but no log row), an evaluation
by hand, an edit of a protected file or the state folder without and with a grant (also with a broken gates.py), clean (a list, then exactly
it under the decided row that names its hash), a forged verdict at adoption, a GPU step's device, a GPU step behind a scheduler
(machine.json step_prefix), push-check against a bare remote, and the fence (a step that writes into the checkout, a job's temp folder,
an experiment's scratch from new over the verdict to rm; the delete program's refusals among the parts)."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

from research.selftest.champion import adopt, register, reviewed_adopt
from research.selftest.common import CORE, make_repo
from research.selftest.fence import fence_parts, fenced
from research.selftest.guards import holdout, hook, installed, push_check, wrong_way
from research.selftest.runs import clean, device, new_problem, recovered, runs_start, scheduler, status, verdicts
from research.selftest.units import parts


def chain(tmp: str) -> None:
    root = make_repo(tmp)
    machine = os.path.join(tmp, "machine", "machine.json")
    os.makedirs(os.path.dirname(machine))
    json.dump({"data": os.path.join(tmp, "data"), "runs": os.path.join(tmp, "runs"), "python": {"gcar": sys.executable}, "gpu_slots": 2},
              open(machine, "w"))
    core = os.path.join(root, "autoresearch")
    env = dict(os.environ, RESEARCH_MACHINE=machine, PYTHONPATH=core, RESEARCH_TMP_CORE=core)
    for k in ("RESEARCH_REPO", "RESEARCH_RUN", "RESEARCH_RECORD", "RESEARCH_HOLDOUT_RUN", "RESEARCH_RUNS", "RESEARCH_DATA"):
        env.pop(k, None)
    quick = {"steps": 60, "eval_every": 60, "save_every": 30, "log_every": 10, "threads": 1}
    c = SimpleNamespace(tmp=tmp, root=root, env=env, core=core, machine=machine, quick=quick)
    for section in (runs_start, adopt, verdicts, holdout, hook, status, clean, register, device, recovered, reviewed_adopt):
        section(c)
    installed(tmp, root, env, quick)
    wrong_way(tmp, root, env, quick)
    new_problem(tmp, root, env, quick)
    push_check(tmp, root, env)
    scheduler(c)                                     # these two last: they take the next experiment numbers, the sections above name theirs
    fenced(c)


def main(argv) -> int:
    sys.path.insert(0, CORE)
    tmp = tempfile.mkdtemp(prefix="research_selftest_")
    try:
        parts(tmp)
        fence_parts(tmp)
        if "--quick" not in argv:
            try:                                             # the chain trains the toy with this interpreter (the machine file names it)
                import numpy, torch  # noqa: F401,E401
            except ImportError as e:
                raise SystemExit(f"the chain needs numpy and torch ({e}): run it with the problems' python, "
                                 "e.g. ~/miniconda3/envs/gcar/bin/python -m research.selftest")
            chain(tmp)
    finally:
        if "--keep" not in argv:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"kept {tmp}")
    print("research selftest passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
