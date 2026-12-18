"""The fence, the temp folder, an experiment's scratch and the delete program: where what `research` starts may write, and what deletes
(D233).

fence    a process `research` starts (a run step, a test, `py`, the anchor test) may create, write, rename and delete only below the
         problem's run root (its run folders, shared caches, records, `_scratch`), the data root, its own temp folder and a few caches
         of the home folder (`writable`); reading stays free. The kernel refuses the rest (Landlock from its version 3 on, Linux 6.2:
         `restrict`, called between fork and exec, cannot be undone and holds for everything the process starts). An older kernel runs
         the process unfenced. The process is told (`banner`: the first line of a step's log), and a failed one whose output shows a
         refusal gets the reason into its record (`told`). It cannot write byte code into a checkout either: python then compiles in
         memory.
job      the temp folder of one such process, `<tmp>/research-<uid>/<pid>-<name>-<random>/`, given as TMPDIR, TEMP, TMP and RESEARCH_TMP
         and removed when the process ends; what a maker that died left is removed when the next job starts (`sweep`). What a library
         keeps in the temp folder between processes needs a place of its own: torch's compile cache gets one in the home folder.
scratch  `<runs>/<problem>/_scratch/E<n>/`: what work on an experiment leaves beside its runs (probe outputs, pictures). `close` deletes
         it when a command closes a phase of the experiment (judge --write, review, adopt, register). While REVIEW_FIRST holds (the
         introduction of D233) it waits for a cross-check instead. `waiting` names the scratch that experiments with a verdict still
         have: `research new` refuses until it is settled.
remove   the only deleter (`research rm`): inside a problem's `_scratch`, the temp root, and the `temp/` at the top of a checkout (retired;
         what is left there). Every path is named in full and checked before anything is deleted; a link is unlinked, never followed;
         a folder that cannot be listed is never taken for an empty one."""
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
JOB_DIR = re.compile(r"^(\d+)-[A-Za-z0-9_.]+-[a-z0-9_]{8}$")       # a job's temp folder: its maker's pid, its name, mkdtemp's letters

# Landlock (linux/landlock.h): the system calls, and the rights a ruleset here handles: to write a file, to remove and to make entries of
# every kind, to move between folders (version 2 on) and to truncate (version 3 on). Reading and executing are not handled: they stay
# free. A kernel below version 3 is not fenced at all: it could not fence a truncate, and version 1 refuses every move between folders.
LL_CREATE, LL_ADD, LL_RESTRICT = 444, 445, 446
RIGHTS = sum(1 << bit for bit in (1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14))
MIN_ABI = 3
PR_SET_NO_NEW_PRIVS = 38
UNFENCED = "not fenced: this kernel cannot fence (Landlock of Linux 6.2 or later, CONFIG_SECURITY_LANDLOCK)"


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


def fences() -> bool:
    """can this kernel fence what `research` starts?"""
    return abi() >= MIN_ABI


def restrict(folders: Sequence[str]) -> None:
    """from now on this process, and all it starts, writes only below `folders`. OSError when one of them is no folder or the kernel
    refuses the fence: a caller that wanted one must not go on without it. A folder of a Windows drive must be held open by a process
    that outlives this one's work (`job` does it)"""
    libc = ctypes.CDLL(None, use_errno=True)
    attr = _Ruleset(RIGHTS)
    ruleset = libc.syscall(LL_CREATE, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset")
    try:
        for folder in folders:
            fd = os.open(folder, os.O_PATH | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                rule = _Beneath(RIGHTS, fd)
                if libc.syscall(LL_ADD, ruleset, 1, ctypes.byref(rule), 0):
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
    inside it). It must be a folder of this user alone: `sweep` and `remove` delete in it"""
    path = os.path.join(tempfile.gettempdir(), f"research-{os.getuid()}")
    os.makedirs(path, mode=0o700, exist_ok=True)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
        raise ResearchError(f"{path} is a link, another user's folder or writable for others: research keeps its temp folders in a "
                            "folder of its own. Look at it and move it away")
    return path


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:                                                  # it lives, under another user
        pass
    return True


def sweep(root: str) -> List[str]:
    """the temp folders of jobs whose maker is gone (JOB_DIR, the process dead: a killed worker, a reboot), removed -> their names"""
    gone = []
    for name in os.listdir(root):
        m = JOB_DIR.match(name)
        if m and not _alive(int(m.group(1))):
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)
            gone.append(name)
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
    preexec_fn: `first`, then the fence), .banner (what it is told), .told (the sentence for a failed one's output: was it refused?),
    .folders (where it may write; [] when it is not fenced), .tmp. `extra`: more folders it may write below (they must exist). `first`
    should bind the process to its maker (worker.with_parent): the temp folder and the fence's folders are held by the maker.
    fenced=False: a step a scheduler runs elsewhere, which neither a temp folder of this host nor its fence reaches"""
    if not fenced:
        yield SimpleNamespace(env={}, enter=first, banner="not fenced: a scheduler runs this step elsewhere", told=lambda output: "",
                              folders=[], tmp="")
        return
    missing = [d for d in extra if not os.path.isdir(d)]
    if missing:
        raise ResearchError(f"no such folder: {', '.join(missing)} (a fenced process cannot make it: make it first)")
    root = tmp_root()
    sweep(root)
    tmp = tempfile.mkdtemp(prefix=f"{os.getpid()}-{re.sub(r'[^A-Za-z0-9_.]', '_', name)}-", dir=root)
    folders: List[str] = []
    held: List[int] = []
    named, banner = "", UNFENCED
    if fences():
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

    def enter() -> None:
        if first:
            first()
        if folders:
            restrict(folders)

    def told_of(output: str) -> str:
        """the sentence for a failed process whose output shows a refusal, '' when it shows none (or nothing was fenced). The fence is
        the likely cause, not the only one: a file that Windows locks is refused the same way"""
        for line in reversed(output.splitlines()[-400:]) if folders else []:
            if "Permission denied" in line or "Errno 13" in line:
                return (f"permission was denied, and this process is fenced (D233): it writes only below {named} "
                        f"(`research py --write <folder>` adds one). Its output: {line.strip()[:300]}")
        return ""

    # torch's compiler caches in the temp folder unless it is told a place: a job's temp folder goes with the job, the cache must not
    compiled = os.environ.get("TORCHINDUCTOR_CACHE_DIR") or os.path.join(os.path.expanduser("~"), HOME_CACHES[0], "torchinductor")
    env = {"TMPDIR": tmp, "TEMP": tmp, "TMP": tmp, "RESEARCH_TMP": tmp, "RESEARCH_FENCE": os.pathsep.join(folders),
           "TORCHINDUCTOR_CACHE_DIR": compiled}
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


def _fail(e: OSError) -> None:
    raise e


def measure(path: str) -> Tuple[int, int]:
    """(files, bytes) of a file or a folder; links are counted, not followed. OSError when a folder in it cannot be listed (a Windows
    drive under load does that): what cannot be read is not empty"""
    files, size = 0, 0
    if os.path.islink(path) or not os.path.isdir(path):
        tops: List[Tuple[str, List[str]]] = [(os.path.dirname(path), [os.path.basename(path)])]
    else:
        tops = [(d, names + [x for x in dirs if os.path.islink(os.path.join(d, x))]) for d, dirs, names in os.walk(path, onerror=_fail)]
    for folder, names in tops:
        for name in names:
            files, size = files + 1, size + os.lstat(os.path.join(folder, name)).st_size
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
        if said and REVIEW_FIRST:
            return (f"{said} waits for the cross-check (D233): ar-critic in mode delete, then "
                    f"research rm {folder} --reviewed-by ar-critic --why \"...\"")
        if said:
            remove([folder], f"{by} closed a phase of {exp_id}")
            return f"{said} is deleted"
        try:
            remove([folder], f"{by} closed a phase of {exp_id}")    # empty folders only: they go without a word, or stay (in use)
        except ResearchError:
            pass
        return ""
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
        try:
            said = _said(name, folder) if judged else ""
        except OSError as e:
            said = f"the scratch of {name} ({folder}; not readable just now: {e})"
        if said:
            out.append(said)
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
    none does. By name: a process that reaches the folder through another mount of the same disk is not seen"""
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
    for d, dirs, _ in os.walk(path, onerror=_fail):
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
    if not os.path.isabs(raw):
        raise ResearchError(f"{raw!r} is no absolute path: name every entry in full (a relative path, or an empty variable, means the "
                            "folder the command runs in)")
    full = os.path.abspath(raw)
    path = os.path.join(os.path.realpath(os.path.dirname(full)), os.path.basename(full))    # the entry itself, also when it is a link
    root, kind = _root_of(path)
    if not root:
        raise ResearchError(f"{raw} is not inside a problem's _scratch, research's temp root or the temp/ of a checkout: `research rm` "
                            "deletes scratch only (run folders: `research clean`; data and everything else: the owner)")
    if os.path.dirname(path) == root and os.path.basename(path).lower() == LOG:
        raise ResearchError(f"{raw} is the record of what was deleted")
    maker = JOB_DIR.match(os.path.relpath(path, root).split(os.sep)[0]) if kind == "tmp" else None
    if maker and _alive(int(maker.group(1))):
        raise ResearchError(f"{raw} is the temp folder of a running job (pid {maker.group(1)}), or lies in it: it goes when the job ends")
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
        os.chmod(path, stat.S_IRWXU)
        for d, dirs, names in os.walk(path):
            for x in dirs + names:
                st = os.lstat(os.path.join(d, x))                    # not a file with a second name: its mode is that name's too
                if stat.S_ISDIR(st.st_mode) or (stat.S_ISREG(st.st_mode) and st.st_nlink == 1):
                    os.chmod(os.path.join(d, x), stat.S_IRWXU)
        shutil.rmtree(path)


def _rmdirs(path: str) -> None:
    """a folder measured as empty: its folders only, so a file that came meanwhile stops it (OSError)"""
    for d, _, _ in os.walk(path, topdown=False, onerror=_fail):
        os.rmdir(d)


def remove(paths: Sequence[str], why: str, reviewed_by: str = "") -> Dict[str, Any]:
    """delete these scratch entries, at once: all of them are checked first (`_checked`), then each is deleted and logged. A delete that
    fails on the way is logged with its error and ends the list"""
    if not why.strip():
        raise ResearchError("say why (--why): the reason goes into the record of what was deleted")
    try:
        todo = [(raw, _checked(raw, reviewed_by)) for raw in paths]
    except OSError as e:
        raise ResearchError(f"not readable just now, nothing is deleted: {e}") from None
    items = {item["path"]: item for _, item in todo if item}        # a path given twice is one
    done: Dict[str, Any] = {"deleted": [], "gone": [raw for raw, item in todo if item is None], "files": 0, "bytes": 0}
    for path, item in items.items():
        if any(o["folder"] and path.startswith(other + os.sep) for other, o in items.items()):
            continue                                                 # it goes with a folder of the list and is counted there
        error = ""
        try:
            if not item["folder"]:
                os.unlink(path)
            elif item["files"]:
                _rmtree(path)
            else:
                _rmdirs(path)
        except OSError as e:
            error = f"{type(e).__name__}: {e}"
        if item["log"] and (item["files"] or error):
            row = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "path": path, "files": item["files"], "bytes": item["bytes"],
                   "why": why, "reviewed_by": reviewed_by, **({"error": error} if error else {})}
            with open(item["log"], "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        if error:
            raise ResearchError(f"{path} is not deleted, or in part only ({error}); deleted before it: "
                                f"{', '.join(done['deleted']) or 'nothing'}")
        done["deleted"].append(path)
        done["files"], done["bytes"] = done["files"] + item["files"], done["bytes"] + item["bytes"]
    return done
