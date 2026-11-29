"""Do a run's numbers come from its snapshot's code? (hard rule 3) Standard library only.

outside_snapshot   the files of the LOADED modules of the problem's package and the shared packages that do not lie below the snapshot.
                   The evaluation step asks it before it predicts and before it writes its record, so no number is scored with code that
                   no commit holds (an install, a .pth file, a second root on the module path). A training step is not asked: one that
                   ran with such code ends in an evaluation that refuses. What a step does to its module path is refused statically
                   (pkgcheck.py P3)."""
from __future__ import annotations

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
