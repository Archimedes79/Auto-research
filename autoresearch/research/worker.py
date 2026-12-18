"""The worker of one run: its steps in order, from the run's snapshot, never from the working tree.

The code is the snapshot commit unpacked once per commit into <runs>/<problem>/_code/<commit>/. A step is a command of problem.json (its
words may name {python} {config} {run_dir} {data} {runs} {seed}) or the core's evaluation step, which refuses to score with code from
outside the snapshot (snapcheck.py).
A GPU step waits for as many of the machine's GPU slots as its `gpus` (`gpu_slots`); on a machine with several GPUs a step of one GPU sees
the device of its slot (`gpu_env`); a step that declares a memory need (`spec.gpu_need`) then takes that memory as slots of its GPU and
starts once it is also free now (`gpu_memory`); while it waits for memory it gives its GPU slot back. On a machine whose file names a
`step_prefix` (a scheduler: `["srun", "--gpus={gpus}"]`) a GPU step runs as that prefix before its command (`scheduled`): the slots still
cap how many run at once, the scheduler gives the device (no binding, no memory check here). The prefix process (srun) is the step for
the worker: its pid, the stop request, the kill.
Exit 0 = done; 75 = stopped (trainkit's stop protocol; `research resume` continues); anything else = failed. A kill rule of the card that
fires stops the training and marks the run killed; a step's log.jsonl and CONTROL lie in its folder (problem.json step "dir", default the
run folder). run.json (in the records) changes at step boundaries only; the heartbeat lies in the run folder."""
from __future__ import annotations

import ctypes
import fcntl
import json
import math
import os
import signal
import socket
import subprocess
import time
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from research import fence, gitio, records, spec
from research.launch import SNAPSHOT_PATHS
from research.paths import (ResearchError, child_env, core_step, expand, experiment_dir, interpreter, machine, module_path, parse_run,
                            read_json, rel, repo, run_dir, runs_root, state_dir, write_json)

EXIT_STOPPED = 75
BEAT_S = 15
UNIT_MB = 512                                                    # GPU memory is given out in slots of this size
# what steps side by side leave of a GPU for the display and the driver (1.4 - 1.9 GB measured when idle); a step alone may take all
HEADROOM_MB = 2000


@contextmanager
def flocked(path: str, wait: bool = True) -> Iterator[bool]:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True
    finally:
        os.close(fd)


class Stopped(Exception):
    """a stop request came while the run waited"""


def slot_path(k: int) -> str:
    """the file of GPU slot k: locked while a step holds the slot"""
    return os.path.join(state_dir(), "slots", f"gpu{k}.lock")


def memory_path(device: str, k: int) -> str:
    """the file of memory slot k (UNIT_MB) of the GPU nvidia-smi numbers `device`: locked while a step holds it"""
    return os.path.join(state_dir(), "slots", f"mem{device}_{k}.lock")


def take(paths: Sequence[str], n: int) -> Optional[List[Tuple[int, int]]]:
    """n of these lock files, in their order and all at once -> [(index, fd)], else None: a caller that cannot get all of them keeps none,
    so two that need several cannot hold some each and wait for each other. A lock ends with its process (a killed worker frees its
    slots)"""
    os.makedirs(os.path.join(state_dir(), "slots"), exist_ok=True)
    held: List[Tuple[int, int]] = []
    for k, path in enumerate(paths):
        if len(held) == n:
            break
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held.append((k, fd))
        except BlockingIOError:
            os.close(fd)
    if len(held) == n:
        return held
    for _, fd in held:
        os.close(fd)
    return None


@contextmanager
def gpu_slots(n_slots: int, need: int, beat, stopped=lambda: False) -> Iterator[List[int]]:
    """`need` of the machine's GPU slots, all at once (`take`), waited for (the heartbeat goes on while waiting; a stop request ends the
    wait: Stopped). Waiting has no order: a step of several slots can starve while steps of one slot keep taking them"""
    if need > n_slots:
        raise ResearchError(f"the step needs {need} GPU slot(s) and this machine has {n_slots} (machine.json gpu_slots)")
    while True:
        held = take([slot_path(k) for k in range(n_slots)], need)
        if held is not None:
            try:
                yield [k for k, _ in held]
                return
            finally:
                for _, fd in held:
                    os.close(fd)
        if stopped():
            raise Stopped()
        beat(f"waiting for {need} GPU slot(s)")
        time.sleep(5)


def held_device(env: Dict[str, str]) -> str:
    """the nvidia-smi number of the one GPU a step with this environment uses, '*' when that is not certain (see `visible_free`)"""
    shown = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    return shown if env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and shown.isdigit() else "*"


def memory_units(need: int, total: int) -> Tuple[int, int]:
    """(the memory slots a need of `need` MiB takes, the slots a GPU of `total` MiB has): its memory less HEADROOM_MB in slots of UNIT_MB.
    A need above that takes them all: the step runs alone on that GPU and may use the whole of it"""
    have = max(1, (total - HEADROOM_MB) // UNIT_MB)
    return min(have, -(-need // UNIT_MB)), have


def smi(fields: str) -> str:
    """nvidia-smi's rows of these fields (csv), "" when it cannot be asked"""
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout if r.returncode == 0 else ""


def listed_gpus() -> List[str]:
    """the GPU numbers nvidia-smi lists, [] when it cannot be asked"""
    return [x for x in smi("index").split() if x.isdigit()]


def gpu_model(env: Dict[str, str], query: Callable[[str], str] = smi) -> Optional[str]:
    """the model of the GPUs a step with this environment sees ("NVIDIA GeForce RTX 4070"; several joined by " + "); None when nvidia-smi
    cannot be asked or a device of CUDA_VISIBLE_DEVICES cannot be named: a number is nvidia-smi's under CUDA_DEVICE_ORDER=PCI_BUS_ID or
    when all GPUs are one model, a uuid is looked up, the list ends at a negative number (as CUDA reads it)"""
    rows = [r for r in ([c.strip() for c in line.split(",")] for line in query("index,uuid,name").splitlines()) if len(r) == 3]
    picked = rows
    if "CUDA_VISIBLE_DEVICES" in env:
        ids = [d.strip() for d in env["CUDA_VISIBLE_DEVICES"].split(",") if d.strip()]
        ids = ids[:next((i for i, d in enumerate(ids) if d.startswith("-")), len(ids))]
        by_number = env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" or len({r[2] for r in rows}) == 1
        picked = [r for d in ids for r in rows if d == r[1] or (by_number and d == r[0])]
        if len(picked) != len(ids):
            return None
    return " + ".join(sorted({r[2] for r in picked})) or None


def gpu_env(slot: int, env: Dict[str, str], listed: Callable[[], List[str]] = listed_gpus) -> Dict[str, str]:
    """what binds a step to the GPU of its slot on a machine with several: the devices are those the caller's environment shows
    (CUDA_VISIBLE_DEVICES), else those nvidia-smi lists, and slot k takes device k modulo their number. With one device, or none, nothing is
    set: the step sees what it saw"""
    shown = env.get("CUDA_VISIBLE_DEVICES")
    devices = listed() if shown is None else [d.strip() for d in shown.split(",") if d.strip()]
    end = next((i for i, d in enumerate(devices) if d.startswith("-")), len(devices))
    # CUDA ends the list at a negative number: what follows stays hidden
    devices = devices[:end]
    if len(devices) < 2:
        return {}
    out = {"CUDA_VISIBLE_DEVICES": devices[slot % len(devices)]}
    if shown is None:
        out["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"                          # nvidia-smi counts in this order
    return out


def gpu_free_mb() -> Dict[str, Tuple[int, int]]:
    """GPU number -> (its free memory, its whole memory) in MiB as nvidia-smi reports them; {} when it cannot be asked"""
    return parse_free(smi("index,memory.free,memory.total"))


def parse_free(text: str) -> Dict[str, Tuple[int, int]]:
    out = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) == 3 and all(c.isdigit() for c in cells):
            out[cells[0]] = (int(cells[1]), int(cells[2]))
    return out


def visible_free(env: Dict[str, str], free: Callable[[], Dict[str, Tuple[int, int]]] = gpu_free_mb) -> Optional[Tuple[int, int]]:
    """(the least free memory, the least whole memory) in MiB among the GPUs a step with this environment would use; None when nvidia-smi
    cannot be asked. The step's own devices count when their numbers are nvidia-smi's (CUDA_VISIBLE_DEVICES with
    CUDA_DEVICE_ORDER=PCI_BUS_ID, as the worker sets it on a machine with several GPUs); in any other case ALL GPUs count: CUDA's own
    numbering need not be nvidia-smi's, and waiting too long is the safe side (a caller that pins a device sets the order too)"""
    table = free()
    if not table:
        return None
    shown = [d.strip() for d in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    mine = [table[d] for d in shown] if env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and shown and all(d in table for d in shown) \
        else list(table.values())
    return min(f for f, _ in mine), min(t for _, t in mine)


class NotFree(Exception):
    """`gpu_memory(wait=False)`: the memory is not there now (the text says why)"""


@contextmanager
def gpu_memory(need: int, env: Dict[str, str], beat, stopped=lambda: False,
               free: Callable[[], Dict[str, Tuple[int, int]]] = gpu_free_mb, wait: bool = True) -> Iterator[Optional[int]]:
    """`need` MiB of GPU memory for a step, held while it runs: its memory slots (`memory_units`) on its GPU, or on every GPU when its GPU
    is not certain (`held_device`), all at once (`take`), so a step that has not allocated yet is counted all the same. It goes only when
    that much is free now too: a job outside this system, or a step that took more than it asked for, holds it back. Waiting has no order
    (a large need can starve behind small ones). -> the free MiB it saw; None when nvidia-smi cannot be asked: no wait, nothing held.
    More than its GPU has at all fails the step. wait=False: one look, NotFree when the memory is not there (the worker then gives its GPU
    slot back while it waits, `run_step`)"""
    table = free()
    if not table:                                                # nvidia-smi under WSL fails now and then: once more
        time.sleep(2)
        table = free()
    if not table:
        yield None
        return
    device = held_device(env)
    devices = [device] if device in table else sorted(table)
    least = min(table[d][1] for d in devices)
    if need > least:
        raise ResearchError(f"the step needs {need} MiB of GPU memory (gpu_mb) but its GPU has {least} MiB")
    while True:
        held: List[Tuple[int, int]] = []
        for d in devices:
            n, have = memory_units(need, table[d][1])
            got = take([memory_path(d, k) for k in range(have)], n)
            if got is None:
                why = f"{need} MiB of GPU memory on GPU {d}: its memory slots are held by the steps beside it"
                break
            held += got
        else:
            now = visible_free(env, free)
            why = "" if now is None or now[0] >= need else f"{need} MiB of GPU memory ({now[0]} free now)"
        try:
            if not why:
                yield None if now is None else now[0]
                return
        finally:
            for _, fd in held:
                os.close(fd)
        if not wait:
            raise NotFree(why)
        if stopped():
            raise Stopped()
        beat(f"waiting for {why}")
        time.sleep(BEAT_S)


def ensure_code(problem: str, commit: str) -> str:
    """the snapshot unpacked (once per commit; a half-written folder is never used)"""
    base = os.path.join(runs_root(problem), "_code")
    dest = os.path.join(base, commit[:12])
    if os.path.isfile(os.path.join(dest, ".complete")):
        return dest
    with flocked(dest + ".lock"):
        if not os.path.isfile(os.path.join(dest, ".complete")):
            if os.path.exists(dest):
                os.rename(dest, f"{dest}.broken{int(time.time())}")
            root = repo()
            paths = [x for x in SNAPSHOT_PATHS if gitio.git(root, "ls-tree", "--name-only", commit, "--", x)] + [f"problems/{problem}"]
            gitio.unpack(root, commit, dest, paths)
            open(os.path.join(dest, ".complete"), "w").close()
    return dest


def scheduled(prefix: List[str], cmd: List[str], gpus: int, gpu_mb: int, run: str, step: str) -> List[str]:
    """the command of a GPU step handed to a scheduler: the machine file's `step_prefix` before it; its words may name {gpus} {gpu_mb}
    {run} {step}"""
    names = {"gpus": str(gpus), "gpu_mb": str(gpu_mb), "run": run, "step": step}
    try:
        return [w.format(**names) for w in prefix] + list(cmd)
    except (KeyError, IndexError, ValueError, AttributeError) as e:
        raise ResearchError(f"machine.json step_prefix {prefix}: unknown placeholder {e}") from None


PR_SET_PDEATHSIG = 1                                             # prctl: the signal a process gets when its parent dies


def with_parent(parent: int) -> Callable[[], None]:
    """what a step runs before its command: it is killed when its worker dies (a crash, a SIGKILL, a reboot), so no step outlives its
    worker and the worker's lock alone says whether a run still runs; a worker that died before the call ends the step at once"""
    def bind() -> None:
        ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
        if os.getppid() != parent:
            os._exit(1)
    return bind


def end_step(proc: subprocess.Popen, grace: float) -> None:
    """SIGTERM to the step's own process only (a trainer on trainkit saves and exits 75; its data loader's workers, which a SIGTERM would
    end, are not signalled), then, after it ended or `grace` seconds, SIGKILL to what is left of its process group"""
    os.kill(proc.pid, signal.SIGTERM)
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)                      # the group outlives its reaped leader only while a member lives
    except ProcessLookupError:
        pass


STALE_S = 600                                                    # a heartbeat older than this: the worker is gone


def heartbeat_age(problem: str, rid: str) -> float:
    try:
        with open(os.path.join(run_dir(problem, rid), "heartbeat"), encoding="utf-8") as f:
            return time.time() - float(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return float("inf")


def worker_alive(problem: str, rid: str, host: str = "") -> bool:
    """does the run still run? Its steps die with its worker (`with_parent`), so its worker answers. On its own host (`host` of run.json;
    none yet: this one) the worker's lock does: worker.lock in the run folder, held while the worker runs and freed with its process, so a
    reboot or a killed WSL frees it at once. On another host (a second login node) its heartbeat does (STALE_S); a step behind a scheduler
    that outlived its srun is not seen: ask the scheduler before a resume"""
    if host and host != socket.gethostname():
        return heartbeat_age(problem, rid) <= STALE_S
    path = os.path.join(run_dir(problem, rid), "worker.lock")
    if not os.path.exists(path):
        return False
    with flocked(path, wait=False) as free:
        return not free


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Kill:
    """the card's kill rules, checked on every row of the step's log.jsonl as it grows (from the rule's after_step on); NaN fires a rule"""

    def __init__(self, rules: List[Dict[str, Any]], log_path: str):
        self.rules, self.path, self.pos, self.done = list(rules), log_path, 0, set()

    def fired(self) -> str:
        if not self.rules or not os.path.exists(self.path):
            return ""
        with open(self.path, encoding="utf-8") as f:
            f.seek(self.pos)
            chunk = f.read()
        lines = chunk.split("\n")
        self.pos += len(chunk) - len(lines[-1])                 # a half-written last line is read again next time
        for line in lines[:-1]:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or not _number(row.get("step")):
                continue                                         # not a row of a step
            for i, r in enumerate(self.rules):
                value = row.get(r["metric"])
                if i in self.done or row["step"] < r["after_step"] or not _number(value):
                    # not a number in this row (a nested validation block): the next row may carry it
                    continue
                v = float(value)
                if math.isnan(v):
                    why = f"kill rule: {r['metric']} is not a number at step {row['step']}"
                elif "above" in r and v > r["above"]:
                    why = f"kill rule: {r['metric']} = {v:.4g} at step {row['step']} is above {r['above']}"
                elif "below" in r and v < r["below"]:
                    why = f"kill rule: {r['metric']} = {v:.4g} at step {row['step']} is below {r['below']}"
                else:
                    continue
                self.done.add(i)
                return why
        return ""


class Worker:
    def __init__(self, problem: str, rid: str, test: bool = False):
        self.problem, self.rid, self.test = problem, rid, test
        self.rec = records.opened(problem, rid)                  # the run root's records: a worker never writes into a checkout
        self.out = run_dir(problem, rid)
        self.run_path = os.path.join(self.rec, "run.json")
        self.run = read_json(self.run_path)
        self.m = machine()

    # ---------------------------------------------------------------------------------------- bookkeeping
    def save(self, **fields: Any) -> None:
        self.run.update(fields)
        write_json(self.run_path, self.run)

    def beat(self, text: str = "") -> None:
        path = os.path.join(self.out, "heartbeat")
        with open(path + ".tmp", "w", encoding="utf-8") as f:     # replaced whole: a reader on another host never sees it empty
            f.write(f"{time.time():.0f} {text}\n")
        os.replace(path + ".tmp", path)

    def stop_requested(self) -> bool:
        return os.path.exists(os.path.join(self.out, "STOP_REQUESTED"))

    # ---------------------------------------------------------------------------------------- the steps
    def command(self, step: Dict[str, Any], code: str, cfg_path: str, p: Dict[str, Any]) -> List[str]:
        if step["run"] == "evaluate":
            return core_step(p["python"], "research.evaluate", self.problem, self.rid, *(["--test"] if self.test else []))
        names = {"python": interpreter(p["python"]), "config": cfg_path, "run_dir": self.out, "data": self.m["data"],
                 "runs": runs_root(self.problem), "seed": str(self.run["seed"]), "split": self.split}
        try:
            return [w.format(**names) for w in step["run"]]
        except (KeyError, IndexError, ValueError) as e:
            raise ResearchError(f"step command {step['run']}: unknown placeholder {e}") from None

    def env(self, code: str) -> Dict[str, str]:
        e = child_env(RESEARCH_REPO=repo(), RESEARCH_PROBLEM=self.problem, RESEARCH_RUN=self.rid, RESEARCH_RUN_DIR=self.out,
                      RESEARCH_RECORD=self.rec, RESEARCH_DATA=self.m["data"], RESEARCH_RUNS=runs_root(self.problem),
                      RESEARCH_COMMIT=self.run["commit"], RESEARCH_CODE=code, RESEARCH_SPLIT=self.split,
                      PYTHONPATH=module_path(code, self.problem), PYTHONUNBUFFERED="1")
        if self.test:
            e["RESEARCH_HOLDOUT_RUN"] = self.rid
        return e

    def execute(self, name: str, cmd: List[str], code: str, kill: Optional[Kill], where: str,
                device: Optional[Dict[str, str]] = None, fenced: bool = True) -> Dict[str, Any]:
        """one step, inside the fence and with a temp folder of its own (fence.job; fenced=False: a scheduler runs it elsewhere); `where`
        is its folder (CONTROL goes there), `device` the environment that binds it to its GPU"""
        log_path = os.path.join(self.out, f"{name}.log")
        control = os.path.join(where, "CONTROL")
        t0 = time.time()
        with open(log_path, "ab") as log, fence.job(self.problem, f"{self.rid}.{name}", first=with_parent(os.getpid()),
                                                    fenced=fenced) as job:
            log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n=== {job.banner}\n".encode())
            log.flush()
            begun = log.tell()
            proc = subprocess.Popen(cmd, cwd=os.path.join(code, "problems", self.problem),
                                    env={**self.env(code), **job.env, **(device or {})}, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=job.enter)
            reason, asked = "", 0.0
            try:
                while proc.poll() is None:
                    self.beat(name)
                    if not reason:
                        reason = kill.fired() if kill else ""
                        if not reason and self.stop_requested():
                            reason = "stop requested"
                    # written again while it is missing: a trainer that starts moves an early one aside
                    if reason and not os.path.exists(control):
                        write_json(control, {"cmd": "stop", "by": "research worker", "reason": reason})
                        asked = asked or time.time()
                    if asked and time.time() - asked > 600:      # a step that ignores the stop protocol is ended
                        end_step(proc, 30)
                    for _ in range(BEAT_S):
                        if proc.poll() is not None:
                            break
                        time.sleep(1)
            finally:
                if proc.poll() is None:                          # the worker itself fails: its step must not run on alone
                    end_step(proc, 60)
            code_ = proc.returncode
            status = "ok" if code_ == 0 and not reason else ("killed" if reason.startswith("kill rule") else
                                                             "stopped" if reason or code_ == EXIT_STOPPED else "failed")
            if status == "failed":                               # did the fence refuse a write? then the record and the log say so
                try:
                    with open(log_path, "rb") as f:              # the log's end only: a training's log is long
                        f.seek(max(begun, os.path.getsize(log_path) - 200_000))
                        reason = job.told(f.read().decode("utf-8", "replace"))
                except OSError:                                  # not readable just now: the record goes without the hint
                    reason = ""
                log.write(f"=== {reason}\n".encode() if reason else b"")
        return {"status": status, "exit": code_, "seconds": round(time.time() - t0, 1), "log": os.path.basename(log_path),
                **({"why": reason} if reason else {})}

    def run_step(self, name: str, kill_rules: List[Dict[str, Any]]) -> Dict[str, Any]:
        """one step of problem.json, with its GPU slots (and GPU memory, `gpu_mb`) when it needs a GPU -> its record"""
        step = self.p["steps"][name]
        cmd = self.command(step, self.code, self.cfg_path, self.p)
        where = os.path.join(self.out, step.get("dir", ""))
        kill = Kill(kill_rules, os.path.join(where, "log.jsonl")) if kill_rules and step["run"] != "evaluate" else None
        if not step.get("gpus", 0):
            return self.execute(name, cmd, self.code, kill, where)
        need = spec.gpu_need(self.cfg, name, step)
        try:
            while True:
                # the memory is asked for with the slot held, but not waited for with it: a step that waits for memory gives its slot back,
                # so it never keeps a step that would fit from running (two stage-0 steps of 8100 MiB on a 12 GB GPU held both slots)
                with gpu_slots(self.m["gpu_slots"], step["gpus"], self.beat, self.stop_requested) as slots:
                    if self.m.get("step_prefix"):                    # a scheduler gives the device
                        cmd = scheduled(self.m["step_prefix"], cmd, step["gpus"], need, self.rid, name)
                        return {**self.execute(name, cmd, self.code, kill, where, fenced=False), "gpu_slots": slots,
                                "scheduler": cmd[0], "gpu_need_mb": need}
                    # a step of several GPUs sees them all
                    device = gpu_env(slots[0], dict(os.environ)) if step["gpus"] == 1 else {}
                    env = {**os.environ, **device}
                    held = gpu_memory(need, env, self.beat, self.stop_requested, wait=False) if need > 0 else nullcontext()
                    try:
                        with held as free:                           # NotFree comes from the look at the memory, never from the step
                            res = {**self.execute(name, cmd, self.code, kill, where, device), "gpu_slots": slots,
                                   "gpu": gpu_model({**os.environ, **device})}     # judge warns when the arms ran on different ones
                    except NotFree as e:
                        why = str(e)
                    else:
                        if device:
                            res["gpu_device"] = device["CUDA_VISIBLE_DEVICES"]
                        if need > 0:
                            res.update(gpu_need_mb=need, gpu_free_mb=free)  # free: what it saw before it started (null: not asked)
                        return res
                if self.stop_requested():
                    raise Stopped()
                self.beat(f"waiting for {why}")
                time.sleep(BEAT_S)
        except Stopped:
            return {"status": "stopped", "why": "stop requested while it waited for GPU slots or for GPU memory"}

    def main(self) -> int:
        os.makedirs(self.out, exist_ok=True)
        with flocked(os.path.join(self.out, "worker.lock"), wait=False) as mine:
            if not mine:
                print(f"{self.rid}: another worker runs it", flush=True)
                return 0
            try:
                return self._main()
            except Exception as e:                                # noqa: BLE001 - a worker always leaves a record
                if self.test:                                      # a TEST evaluation never changes the run's own record
                    print(f"TEST evaluation of {self.rid} failed: {type(e).__name__}: {e}", flush=True)
                else:                                              # no step is left "running" (one whose command could not be built)
                    for s in self.run.get("steps", {}).values():
                        if s.get("status") == "running":
                            s["status"] = "failed"
                    self.save(status="failed", error=f"{type(e).__name__}: {e}"[:500], ended=_now())
                raise

    @staticmethod
    def _rotate(folder: str, names: tuple) -> None:
        """a fresh attempt: an earlier stop is history"""
        for f in names:
            path = os.path.join(folder, f)
            if os.path.exists(path):
                os.replace(path, f"{path}.{int(time.time())}")

    def _prepare(self) -> Dict[str, Any]:
        """the snapshot's code and problem.json, the frozen card (the working tree's card must say the same), the split, and the config the
        steps read; a fresh attempt moves the files of an earlier stop aside -> the frozen card"""
        self._rotate(self.out, ("CONTROL", "STOPPED", "STOP_REQUESTED"))
        self.code = ensure_code(self.problem, self.run["commit"])
        self.p = read_json(os.path.join(self.code, "problems", self.problem, "problem.json"))
        for d in sorted({s.get("dir", "") for s in self.p["steps"].values()} - {""}):
            self._rotate(os.path.join(self.out, d), ("CONTROL", "STOPPED"))
        card_path = os.path.join(experiment_dir(self.problem, parse_run(self.rid)[0]), "experiment.md")
        card = spec.parse_card(open(card_path, encoding="utf-8").read())
        frozen = spec.parse_card(gitio.show(repo(), self.run["commit"], rel(card_path)))
        if not spec.same_rule(frozen, card):
            raise ResearchError("the card in the working tree is not the card of the snapshot: the run follows the snapshot, "
                                "and so must the records")
        self.split = self.p["holdout"][0] if self.test else spec.split_of(frozen, self.p)
        self.cfg = expand(read_json(os.path.join(self.rec, "config.json")), self.problem)
        self.cfg_path = os.path.join(self.out, "config.json")
        write_json(self.cfg_path, spec.step_config(self.cfg))        # what the steps read: without the core's own keys (gpu_mb)
        return frozen

    def _main(self) -> int:
        """the run's steps in order: a finished one is skipped (a resumed run), a stop request ends the run between steps, each step's
        record is saved as it ends"""
        if self.test:
            return self._test()
        frozen = self._prepare()
        self.save(status="running", host=socket.gethostname(), started=self.run.get("started") or _now())
        for name in self.run["steps"]:
            if self.run["steps"][name].get("status") == "ok":
                continue
            if self.stop_requested():
                self.save(status="stopped", ended=_now())
                return EXIT_STOPPED
            self.run["steps"][name] = {"status": "running", "since": _now()}
            self.save()
            res = self.run["steps"][name] = self.run_step(name, frozen.get("kill", []))
            if res["status"] != "ok":
                self.save(status=res["status"], ended=_now())
                return 1 if res["status"] in ("failed", "killed") else EXIT_STOPPED
            self.save()
        self.save(status="ok", ended=_now())
        return 0

    def _test(self) -> int:
        """the TEST evaluation of a finished run: the problem's test steps on its holdout split, once; the run's own record stays as it
        is. No stop between its steps: `research stop` asks running and queued runs only"""
        if records.exists(self.problem, self.rid, "test.json"):     # before any step: the evaluation step refuses too
            raise ResearchError(f"{self.rid} has a TEST result already: a run's TEST is used once")
        self._prepare()
        for name in self.p.get("test_steps", ["evaluate"]):
            res = self.run_step(name, [])
            if res["status"] != "ok":
                print(f"TEST step {name} of {self.rid}: {res}", flush=True)
                return 1
        return 0


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def main(problem: str, rid: str, test: bool = False) -> int:
    return Worker(problem, rid, test).main()
