"""Does a run's code come from its snapshot? (hard rule 3) Standard library only.

outside_snapshot   the files of the LOADED modules of the problem's package and the shared packages that do not lie below the snapshot
                   (the evaluation step asks it before it predicts and before it writes its record)
python -P snapcheck.py <snapshot> <problem>
                   where the names of those packages RESOLVE for a process started like this one (interpreter, environment, working folder,
                   -P): prints the places outside the snapshot as json, exit 1 when there are any. The worker runs it, from the working
                   tree's core and with a step's own environment, before every step of the problem, so it serves every snapshot. It sees an
                   install, a .pth file or a second root on the module path; what a step does to its module path while it runs is refused
                   statically (pkgcheck.py P3), and a process the step starts with another environment is not seen"""
from __future__ import annotations

import json
import os
import sys
from typing import List

SHARED = ("Evaluation", "trainkit", "research", "GtGenerator")     # the packages a run imports besides its problem's own


def _below(path: str, code: str) -> bool:
    return os.path.realpath(path).startswith(os.path.realpath(code) + os.sep)


def outside_snapshot(code: str, problem: str) -> List[str]:
    """the files of the loaded modules of the problem's package and the shared packages that do not lie below `code`, the run's snapshot
    (a module path that reaches another tree, or an install, would score with code that no commit holds)"""
    out = []
    for name, mod in sorted(sys.modules.items()):
        if name.split(".")[0] in SHARED + (problem,):
            # a namespace package: its folders
            files = [mod.__file__] if getattr(mod, "__file__", None) else list(getattr(mod, "__path__", []))
            out += [f for f in files if not _below(f, code)]
    return out


def resolved_outside(code: str, problem: str) -> List[str]:
    """the places outside `code` that the top-level names of the problem's package and the shared packages resolve to (a regular package:
    its __init__.py; a namespace package: every folder of it). Nothing is imported"""
    from importlib.util import find_spec
    out = []
    for name in SHARED + (problem,):
        spec = find_spec(name)
        if spec is None:
            continue
        places = ([spec.origin] if spec.origin and os.path.isabs(spec.origin) else []) + list(spec.submodule_search_locations or [])
        out += [f"{name}: {p}" for p in places if not _below(p, code)]
    return out


if __name__ == "__main__":
    found = resolved_outside(sys.argv[1], sys.argv[2])
    print(json.dumps(found))
    sys.exit(1 if found else 0)
