"""The fence, the temp folder, an experiment's scratch and the delete program: where what `research` starts may write, and what deletes
(D233).

fence    a process `research` starts (a run step, a test, `py`, the anchor test) may create, write, rename and delete only below the
         problem's run root (its run folders, shared caches, records, `_scratch`), the data root, its own temp folder and a few caches
         of the home folder (`writable`); reading stays free. The kernel refuses the rest (Landlock, Linux 5.13 on: `restrict`, called
         between fork and exec, cannot be undone and holds for everything the process starts). A kernel without it runs the process
         unfenced. The process is told (`banner`: the first line of a step's log), and a failed one whose output shows a refused write
         gets the reason into its record (`told`). It cannot write byte code into a checkout either: python then compiles in memory.
job      the temp folder of one such process, `<tmp>/research-<uid>/<pid>-<name>-<random>/`, given as TMPDIR, TEMP, TMP and RESEARCH_TMP
         and removed when the process ends; what a maker that died left is removed when the next job starts (`sweep`).
scratch  `<runs>/<problem>/_scratch/E<n>/`: what work on an experiment leaves beside its runs (probe outputs, pictures). `close` deletes
         it when a command closes a phase of the experiment (judge --write, review, adopt, register). While REVIEW_FIRST holds (the
         introduction of D233) it waits for a cross-check instead. `waiting` names the scratch that experiments with a verdict still
         have: `research new` refuses until it is settled.
remove   the only deleter (`research rm`): inside a problem's `_scratch`, the temp root, and the `temp/` at the top of a checkout (retired;
         what is left there). Every path is named in full and checked before anything is deleted; a link is unlinked, never followed."""
from __future__ import annotations

import ctypes
import glob
import json
import os
import re
import shutil
import stat
import tempfile
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from research.paths import EXP_ID, ResearchError, exp_number, experiment_dir, machine, runs_root

REVIEW_FIRST = True                # D233's introduction: scratch is deleted only after a cross-check; the owner's word makes it False
LOG = "deleted.jsonl"              # what `remove` deleted below a root, one line each
HOME_CACHES = (".cache", ".nv", ".triton")                         # of the home folder: libraries cache there (torch, matplotlib, CUDA)

# Landlock (linux/landlock.h): the system calls, and the rights a ruleset here handles: to write a file, to remove and to make entries of
# every kind; from ABI 2 on to move between folders, from ABI 3 on to truncate. Reading and executing are not handled, so they stay free.
LL_CREATE, LL_ADD, LL_RESTRICT = 444, 445, 446
WRITES = sum(1 << bit for bit in (1, 4, 5, 6, 7, 8, 9, 10, 11, 12))
REFER, TRUNCATE = 1 << 13, 1 << 14
PR_SET_NO_NEW_PRIVS = 38


class _Ruleset(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _Beneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def abi() -> int:
    """the Landlock version of this kernel, 0 when it has none (or this is not Linux)"""
    try:
        return max(0, ctypes.CDLL(None, use_errno=True).syscall(LL_CREATE, None, 0, 1))
    except (OSError, AttributeError, TypeError):
        return 0


def restrict(folders: Sequence[str]) -> None:
    """from now on this process, and all it starts, writes only below `folders` (those that are folders now). OSError when the kernel
    refuses the fence: a caller that wanted one must not go on without it. A folder of a Windows drive must be held open by a process
    that outlives this one's work (`job` does it)"""
    libc = ctypes.CDLL(None, use_errno=True)
    version = libc.syscall(LL_CREATE, None, 0, 1)
    rights = WRITES | (REFER if version >= 2 else 0) | (TRUNCATE if version >= 3 else 0)
    attr = _Ruleset(rights)
    ruleset = libc.syscall(LL_CREATE, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset")
    try:
        for folder in folders:
            try:
                fd = os.open(folder, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                continue
            try:
                rule = _Beneath(rights, fd)
                if stat.S_ISDIR(os.fstat(fd).st_mode) and libc.syscall(LL_ADD, ruleset, 1, ctypes.byref(rule), 0):
                    raise OSError(ctypes.get_errno(), f"landlock_add_rule {folder}")
            finally:
                os.close(fd)
        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) or libc.syscall(LL_RESTRICT, ruleset, 0):
            raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    finally:
        os.close(ruleset)


# ------------------------------------------------------------------------------------------------ the temp folder of a job
def tmp_root() -> str:
    """the folder that holds the temp folders of this user's jobs (below the temp folder of the caller: a job started inside a job lies
    inside it)"""
    path = os.path.join(tempfile.gettempdir(), f"research-{os.getuid()}")
    os.makedirs(path, mode=0o700, exist_ok=True)
    return path


def sweep(root: str) -> List[str]:
    """the temp folders of jobs whose maker is gone (`<pid>-...`, the process dead: a killed worker, a reboot), removed -> their names"""
    gone = []
    for name in os.listdir(root):
        m = re.match(r"^(\d+)-", name)
        if not m:
            continue
        try:
            os.kill(int(m.group(1)), 0)
        except ProcessLookupError:
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)
            gone.append(name)
        except OSError:                                              # it lives, under another user
            pass
    return gone


def writable(problem: str, tmp: str, extra: Sequence[str] = ()) -> Tuple[List[str], List[str]]:
    """the folders a fenced process of this problem may write below: (those it is told of, the rest: devices and caches)"""
    home = os.path.expanduser("~")
    caches = [os.path.join(home, d) for d in HOME_CACHES] + sorted(glob.glob(os.path.join(home, ".numba_cache*")))
    return [runs_root(problem), machine()["data"], tmp, *extra], ["/dev", "/proc", *caches]


@contextmanager
def job(problem: str, name: str, extra: Sequence[str] = (), first: Optional[Callable[[], None]] = None,
        fenced: bool = True) -> Iterator[SimpleNamespace]:
    """one process `research` starts: its temp folder (removed at the end) and its fence -> .env (what its environment adds), .enter (its
    preexec_fn: `first`, then the fence), .banner (what it is told), .told (the sentence for a failed one's output: was a write
    refused?), .folders (where it may write; [] when it is not fenced), .tmp. `extra`: more folders it may write below (they must
    exist). fenced=False: the temp folder only (a step a scheduler runs elsewhere)"""
    missing = [d for d in extra if not os.path.isdir(d)]
    if missing:
        raise ResearchError(f"no such folder: {', '.join(missing)} (a fenced process cannot make it: make it first)")
    root = tmp_root()
    sweep(root)
    tmp = tempfile.mkdtemp(prefix=f"{os.getpid()}-{re.sub(r'[^A-Za-z0-9_.]', '_', name)}-", dir=root)
    folders: List[str] = []
    held: List[int] = []
    named = ""
    if fenced and abi():
        told, rest = writable(problem, tmp, [os.path.abspath(d) for d in extra])
        for made in told[:2]:                                        # the run root and the data root: a first step makes folders in them
            try:
                os.makedirs(made, exist_ok=True)
            except OSError:
                pass
        folders = [d for d in told + rest if os.path.isdir(d)]
        named = ", ".join(d for d in told if d in folders)
        banner = (f"fenced (D233): this process and all it starts write only below {named}; an experiment's scratch is "
                  f"{scratch_dir(problem)}/E<n>/")
    else:
        banner = "not fenced: " + ("a scheduler runs this step elsewhere" if not fenced else "this kernel has no Landlock")

    def enter() -> None:
        if first:
            first()
        if folders:
            restrict(folders)

    def told_of(output: str) -> str:
        """the sentence for a failed process whose output shows a refused write, '' when it shows none (or nothing was fenced)"""
        for line in reversed(output.splitlines()[-400:]) if folders else []:
            if "Permission denied" in line or "Errno 13" in line:
                return (f"a write was refused, and this process was fenced (D233): it writes only below {named} "
                        f"(`research py --write <folder>` adds one). Its output: {line.strip()[:300]}")
        return ""

    env = {"TMPDIR": tmp, "TEMP": tmp, "TMP": tmp, "RESEARCH_TMP": tmp, "RESEARCH_FENCE": os.pathsep.join(folders)}
    try:
        # held open while the process runs: a rule is its folder's inode, and a Windows drive in WSL (9p) makes a new inode at every
        # lookup of a folder that nobody holds, which the fence would then refuse (measured: every write below it, EACCES)
        held += [os.open(d, os.O_PATH | os.O_DIRECTORY) for d in folders]
        yield SimpleNamespace(env=env, enter=enter, banner=banner, told=told_of, folders=folders, tmp=tmp)
    finally:
        for fd in held:
            os.close(fd)
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ the scratch of an experiment
def scratch_dir(problem: str, exp_id: str = "") -> str:
    """<runs>/<problem>/_scratch, or the folder of one experiment in it (E<n>, the number without leading zeros)"""
    base = os.path.join(runs_root(problem), "_scratch")
    return os.path.join(base, f"E{exp_number(exp_id)}") if exp_id else base


def measure(path: str) -> Tuple[int, int]:
    """(files, bytes) of a file or a folder; links are counted, not followed"""
    files, size = 0, 0
    if os.path.islink(path) or not os.path.isdir(path):
        tops: List[Tuple[str, List[str]]] = [(os.path.dirname(path), [os.path.basename(path)])]
    else:
        tops = [(d, names + [x for x in dirs if os.path.islink(os.path.join(d, x))]) for d, dirs, names in os.walk(path)]
    for folder, names in tops:
        for name in names:
            try:
                files, size = files + 1, size + os.lstat(os.path.join(folder, name)).st_size
            except OSError:
                continue
    return files, size


def _said(exp_id: str, folder: str) -> str:
    files, size = measure(folder)
    return f"the scratch of {exp_id} ({files} files, {size / 1e6:.1f} MB, {folder})" if files else ""


def close(problem: str, exp_id: str, by: str) -> str:
    """a command (`by`) closed a phase of the experiment: its scratch goes -> what happened to it, '' when there was none. It never
    fails its command: what cannot be settled is said"""
    try:
        folder = scratch_dir(problem, exp_id)
        if not os.path.isdir(folder):
            return ""
        said = _said(exp_id, folder)
        if not said:
            shutil.rmtree(folder, ignore_errors=True)                # empty folders only
            return ""
        if REVIEW_FIRST:
            return (f"{said} waits for the cross-check (D233): ar-critic in mode delete, then "
                    f"research rm {folder} --reviewed-by ar-critic --why \"...\"")
        remove([folder], f"{by} closed a phase of {exp_id}")
        return f"{said} is deleted"
    except (ResearchError, OSError) as e:
        return f"the scratch of {exp_id} is not settled: {e}"


def waiting(problem: str) -> List[str]:
    """the scratch that experiments with a verdict still have, one sentence each"""
    base = scratch_dir(problem)
    out = []
    for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        folder = os.path.join(base, name)
        if not EXP_ID.match(name) or not os.path.isdir(folder):
            continue
        try:
            judged = os.path.isfile(os.path.join(experiment_dir(problem, name), "verdict.json"))
        except ResearchError:                                        # an experiment of another worktree: not this checkout's to hold up
            judged = False
        if judged and _said(name, folder):
            out.append(_said(name, folder))
    return out


# ------------------------------------------------------------------------------------------------ the delete program
def _checkout_temp(path: str) -> str:
    """the `temp/` at the top of the research checkout that holds `path` below it, '' if none"""
    d = os.path.dirname(path)
    while d != os.path.dirname(d):
        top = os.path.dirname(d)
        if os.path.basename(d) == "temp" and os.path.isdir(os.path.join(top, "autoresearch", "research")) \
                and os.path.isdir(os.path.join(top, "problems")):
            return d
        d = top
    return ""


def _root_of(path: str) -> Tuple[str, str]:
    """(the root `remove` may delete below that holds `path`, its kind scratch | tmp | temp), ('', '') when none does"""
    below = lambda root: (path + os.sep).startswith(root + os.sep) and path != root         # noqa: E731
    tmp = os.path.realpath(tmp_root())
    if below(tmp):
        return tmp, "tmp"
    try:
        runs = os.path.realpath(machine()["runs"])
    except ResearchError:
        runs = ""
    parts = os.path.relpath(path, runs).split(os.sep) if runs and below(runs) else []
    if len(parts) >= 3 and parts[1] == "_scratch":
        return os.path.join(runs, parts[0], "_scratch"), "scratch"
    temp = _checkout_temp(path)
    return (temp, "temp") if temp else ("", "")


def _user(path: str) -> str:
    """a running process that works in `path`, names it in its command line or has a file open in it ('pid N: its command'), '' when
    none does"""
    inside = lambda w: (w + os.sep).startswith(path + os.sep)                                # noqa: E731
    for pid in (p for p in os.listdir("/proc") if p.isdigit() and int(p) != os.getpid()):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                words = f.read().decode("utf-8", "replace").split("\0")
            used = [os.readlink(f"/proc/{pid}/cwd")] + words
            used += [os.readlink(f"/proc/{pid}/fd/{fd}") for fd in os.listdir(f"/proc/{pid}/fd")]
        except OSError:                                              # gone meanwhile, or another user's
            continue
        if any(inside(w) for w in used):
            return f"pid {pid}: {' '.join(words)[:160]}"
    return ""


def _mount_in(path: str) -> str:
    """the first mount point at or below the folder `path` ('' when none): what lies behind it is another disk"""
    if os.path.ismount(path):
        return path
    dev = os.lstat(path).st_dev
    for d, dirs, _ in os.walk(path):
        for x in dirs:
            sub = os.path.join(d, x)
            if os.lstat(sub).st_dev != dev or os.path.ismount(sub):
                return sub
    return ""


def _checked(raw: str, reviewed_by: str) -> Optional[Dict[str, Any]]:
    """one path of `remove`, checked: what to delete and where it is logged; None when it is gone already; ResearchError = refused"""
    odd = sorted(set("*?[:\\") & set(raw))
    if odd:
        raise ResearchError(f"{raw!r} holds {' '.join(odd)}: name every entry in full, as a Linux path (a pattern or a Windows path "
                            "can mean a whole drive)")
    full = os.path.abspath(raw)
    path = os.path.join(os.path.realpath(os.path.dirname(full)), os.path.basename(full))    # the entry itself, also when it is a link
    root, kind = _root_of(path)
    if not root:
        raise ResearchError(f"{raw} is not inside a problem's _scratch, research's temp root or the temp/ of a checkout: `research rm` "
                            "deletes scratch only (run folders: `research clean`; data and everything else: the owner)")
    if os.path.basename(path) == LOG and os.path.dirname(path) == root:
        raise ResearchError(f"{raw} is the record of what was deleted")
    if not os.path.lexists(path):
        return None
    folder = os.path.isdir(path) and not os.path.islink(path)
    if folder:
        mount = _mount_in(path)
        if mount:
            raise ResearchError(f"{raw} is or holds a mount point ({mount}): another disk is never deleted through it")
        user = _user(path)
        if user:
            raise ResearchError(f"{raw} is in use ({user}): another chat's job is not touched")
    files, size = measure(path)
    if REVIEW_FIRST and kind != "tmp" and files and not reviewed_by:
        raise ResearchError(f"{raw} ({files} files, {size / 1e6:.1f} MB) waits for the cross-check of D233's introduction: ar-critic "
                            "in mode delete looks at what it holds, then --reviewed-by ar-critic")
    return {"path": path, "folder": folder, "files": files, "bytes": size, "log": os.path.join(root, LOG) if kind != "tmp" else ""}


def _rmtree(path: str) -> None:
    try:
        shutil.rmtree(path)
    except PermissionError:                                          # Windows marks files read-only: made writable, once more
        for d, dirs, names in os.walk(path):
            for x in dirs + names:
                if not os.path.islink(os.path.join(d, x)):
                    os.chmod(os.path.join(d, x), stat.S_IRWXU)
        shutil.rmtree(path)


def remove(paths: Sequence[str], why: str, reviewed_by: str = "") -> Dict[str, Any]:
    """delete these scratch entries, at once: all of them are checked first (`_checked`), then each is deleted and logged"""
    if not why.strip():
        raise ResearchError("say why (--why): the reason goes into the record of what was deleted")
    todo = [(raw, _checked(raw, reviewed_by)) for raw in paths]
    done: Dict[str, Any] = {"deleted": [], "gone": [raw for raw, item in todo if item is None], "files": 0, "bytes": 0}
    for _, item in todo:
        if item is None or item["path"] in done["deleted"]:
            continue
        if item["folder"]:
            _rmtree(item["path"])
        else:
            os.unlink(item["path"])
        done["deleted"].append(item["path"])
        done["files"], done["bytes"] = done["files"] + item["files"], done["bytes"] + item["bytes"]
        if item["log"]:
            row = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "path": item["path"], "files": item["files"], "bytes": item["bytes"],
                   "why": why, "reviewed_by": reviewed_by}
            with open(item["log"], "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
    return done
