"""Where a run's records are: config.json, run.json, result.json and test.json (who writes which: research/REFERENCE.md, "Records").

While an experiment runs they lie in the run root, `<runs>/<problem>/_records/E###_slug/runs/<run>/`, the layout of the checkout (a snapshot's
own evaluation step finds its card from there as before), so neither a worker nor a machine that only runs steps writes into a checkout.
`research judge --write` copies them into git, `experiments/E###_slug/runs/<run>/` (paths.record_dir), with the verdict. A reader takes the
run root's copy when there is one, else git's: runs of before 2026-11-29 (D174) and runs of another machine are in git only. `research clean`
deletes run folders, never `_records/`."""
from __future__ import annotations

import os
import shutil
from typing import List

from research.paths import RUN_ID, experiment_dir, parse_run, record_dir, runs_root

NAMES = ("config.json", "run.json", "result.json", "test.json")


def live(problem: str, rid: str) -> str:
    """the run root's record folder of a run (it may not exist yet)"""
    exp = os.path.basename(experiment_dir(problem, parse_run(rid)[0]))
    return os.path.join(runs_root(problem), "_records", exp, "runs", rid)


def where(problem: str, rid: str) -> str:
    """the folder a reader takes: the run root's when it holds run.json, else git's"""
    folder = live(problem, rid)
    return folder if os.path.isfile(os.path.join(folder, "run.json")) else record_dir(problem, rid)


def path(problem: str, rid: str, name: str) -> str:
    return os.path.join(where(problem, rid), name)


def exists(problem: str, rid: str, name: str) -> bool:
    """is the record in either place (a TEST result is used once, wherever it lies)"""
    return any(os.path.isfile(os.path.join(d, name)) for d in (live(problem, rid), record_dir(problem, rid)))


def opened(problem: str, rid: str) -> str:
    """the run root's record folder, first filled from git's when only git has the run (a run of before D174 that is resumed): the folder
    the worker and `resume` write"""
    folder = live(problem, rid)
    if not os.path.isfile(os.path.join(folder, "run.json")):
        src = record_dir(problem, rid)
        os.makedirs(folder, exist_ok=True)
        for name in NAMES:
            if os.path.isfile(os.path.join(src, name)):
                shutil.copyfile(os.path.join(src, name), os.path.join(folder, name))
    return folder


def runs(problem: str, exp_id: str) -> List[str]:
    """the run ids of an experiment that have records, in git or in the run root"""
    exp = experiment_dir(problem, exp_id)
    found = set()
    for base in (os.path.join(exp, "runs"), os.path.join(runs_root(problem), "_records", os.path.basename(exp), "runs")):
        found |= {d for d in (os.listdir(base) if os.path.isdir(base) else []) if RUN_ID.match(d)}
    return sorted(found)


def archive(problem: str, rids: List[str]) -> List[str]:
    """the run root's records of these runs copied into git where git's differ -> the paths written (to be committed by the caller)"""
    written = []
    for rid in rids:
        src, dest = live(problem, rid), record_dir(problem, rid)
        for name in NAMES:
            s, d = os.path.join(src, name), os.path.join(dest, name)
            if not os.path.isfile(s):
                continue
            with open(s, "rb") as f:
                data = f.read()
            try:
                with open(d, "rb") as f:
                    if f.read() == data:
                        continue
            except OSError:
                pass
            os.makedirs(dest, exist_ok=True)
            tmp = f"{d}.tmp{os.getpid()}"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, d)
            written.append(d)
    return written
