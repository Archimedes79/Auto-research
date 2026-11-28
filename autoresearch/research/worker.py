"""The worker of one run: its steps in order, from the run's snapshot, never from the working tree.

The code is the snapshot commit unpacked once per commit into <runs>/<problem>/_code/<commit>/. A step is a command of problem.json (its words
may name {python} {config} {run_dir} {data} {runs} {seed}) or the core's evaluation step. Before a step of the problem starts, its interpreter
is asked where the problem's package and the shared ones resolve (`foreign`, snapcheck.py): a place outside the snapshot fails the step.
A GPU step waits for as many of the machine's GPU slots as its `gpus` (`gpu_slots`); on a machine with several GPUs a step of one GPU sees
the device of its slot (`gpu_env`); a step that declares a memory need (`spec.gpu_need`) then waits until that much is free and not
reserved by the running steps, and reserves it (`wait_memory`).
Exit 0 = done; 75 = stopped (trainkit's stop protocol; `research resume` continues); anything else = failed. A kill rule of the card that fires
stops the training and marks the run killed; a step's log.jsonl and CONTROL lie in its folder (problem.json step "dir", default the run
folder). run.json (in the records) changes at step boundaries only; the heartbeat lies in the run folder."""
from __future__ import annotations

import fcntl
import json
import math
import os
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from research import spec
from research.launch import SNAPSHOT_PATHS
from research.paths import (CORE, ResearchError, child_env, core_step, expand, interpreter, machine, module_path, read_json, record_dir, repo, run_dir,
                            runs_root, state_dir, write_json)
from research import gitio

EXIT_STOPPED = 75
BEAT_S = 15
SETTLE_S = 45                                                    # after a step with a memory need started, the next one waits this long before it reads the free memory
HEADROOM_MB = 2000                                               # what steps side by side leave of a GPU for the display and the driver (1.4 - 1.9 GB measured when idle); a step alone may take all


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
    """the file of GPU slot k: locked while a step holds the slot; it says whether that step waits for memory or what it reserved
    (`write_slot`, `slot_lines`)"""
    return os.path.join(state_dir(), "slots", f"gpu{k}.lock")


@contextmanager
def gpu_slots(n_slots: int, need: int, beat, stopped=lambda: False) -> Iterator[List[int]]:
    """`need` of the machine's GPU slots, waited for (the heartbeat goes on while waiting; a stop request ends the wait: Stopped). They are
    taken in the order of their numbers and all at once: a step that cannot get all of them gives back what it got before it waits, so two
    steps of several slots cannot hold one each and wait for each other"""
    if need > n_slots:
        raise ResearchError(f"the step needs {need} GPU slot(s) and this machine has {n_slots} (machine.json gpu_slots)")
    os.makedirs(os.path.join(state_dir(), "slots"), exist_ok=True)
    while True:
        held: List[Tuple[int, int]] = []                           # (slot, fd)
        for k in range(n_slots):
            fd = os.open(slot_path(k), os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held.append((k, fd))
            except BlockingIOError:
                os.close(fd)
            if len(held) == need:
                break
        try:
            if len(held) == need:
                for _, fd in held:
                    os.ftruncate(fd, 0)                          # what an earlier holder reserved is gone, also one that was killed
                yield [k for k, _ in held]
                return
        finally:
            for _, fd in held:
                os.ftruncate(fd, 0)
                os.close(fd)
        if stopped():
            raise Stopped()
        beat(f"waiting for {need} GPU slot(s)")
        time.sleep(5)


def held_device(env: Dict[str, str]) -> str:
    """the nvidia-smi number of the one GPU a step with this environment uses, '*' when that is not certain (see `visible_free`)"""
    shown = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    return shown if env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and shown.isdigit() else "*"


def write_slot(slot: int, kind: str, number: float, device: str, rid: str) -> None:
    """what the holder of a slot says: `run <MiB reserved>` or `wait <since when>`, with its device, its process and its run"""
    with open(slot_path(slot), "w", encoding="utf-8") as f:
        f.write(f"{kind} {number} {device} {os.getpid()} {rid}\n")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def slot_lines(n_slots: int, mine: Sequence[int], device: str) -> List[Tuple[str, float, int, str]]:
    """(kind, number, slot, run) of what the holders of the slots that are not `mine` say for this device ('*' counts with every device).
    A line counts only while its slot is held and the process that wrote it lives: what a killed worker left is not taken for its slot's
    next holder's, who may run older code that writes nothing"""
    out = []
    for k in range(n_slots):
        if k in mine:
            continue
        try:
            fd = os.open(slot_path(k), os.O_RDONLY)
        except OSError:
            continue
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)   # it can be had: nobody is in this slot
            except BlockingIOError:
                p = os.read(fd, 500).decode("utf-8", "replace").split()
                if len(p) == 5 and p[0] in ("run", "wait") and p[3].isdigit() and (device == "*" or p[2] in ("*", device)) and alive(int(p[3])):
                    out.append((p[0], float(p[1]), k, p[4]))
        finally:
            os.close(fd)
    return out


def reserved_mb(n_slots: int, mine: Sequence[int], device: str) -> List[Tuple[int, str]]:
    """(MiB, run) of the steps that run in the other slots with a memory need"""
    return [(int(x), rid) for kind, x, _, rid in slot_lines(n_slots, mine, device) if kind == "run"]


def waiting_before(n_slots: int, mine: Sequence[int], since: float, device: str) -> str:
    """the run of another step that has waited for memory longer than one that waits since `since` in the slots `mine`, else ''"""
    me = (since, min(mine, default=0))
    older = sorted((x, k, rid) for kind, x, k, rid in slot_lines(n_slots, mine, device) if kind == "wait" and (x, k) < me)
    return older[0][2] if older else ""


def listed_gpus() -> List[str]:
    """the GPU numbers nvidia-smi lists, [] when it cannot be asked"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [x for x in r.stdout.split() if x.isdigit()] if r.returncode == 0 else []


def gpu_env(slot: int, env: Dict[str, str], listed: Callable[[], List[str]] = listed_gpus) -> Dict[str, str]:
    """what binds a step to the GPU of its slot on a machine with several: the devices are those the caller's environment shows
    (CUDA_VISIBLE_DEVICES), else those nvidia-smi lists, and slot k takes device k modulo their number. With one device, or none, nothing is
    set: the step sees what it saw"""
    shown = env.get("CUDA_VISIBLE_DEVICES")
    devices = listed() if shown is None else [d.strip() for d in shown.split(",") if d.strip()]
    end = next((i for i, d in enumerate(devices) if d.startswith("-")), len(devices))
    devices = devices[:end]                                              # CUDA ends the list at a negative number: what follows stays hidden
    if len(devices) < 2:
        return {}
    out = {"CUDA_VISIBLE_DEVICES": devices[slot % len(devices)]}
    if shown is None:
        out["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"                          # nvidia-smi counts in this order
    return out


def gpu_free_mb() -> Dict[str, Tuple[int, int]]:
    """GPU number -> (its free memory, its whole memory) in MiB as nvidia-smi reports them; {} when it cannot be asked"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return parse_free(r.stdout) if r.returncode == 0 else {}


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
    mine = [table[d] for d in shown] if env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and shown and all(d in table for d in shown) else list(table.values())
    return min(f for f, _ in mine), min(t for _, t in mine)


def memory_wait(need: int, free: int, since_start: float, total: int = 0, held: Sequence[Tuple[int, str]] = ()) -> str:
    """'' when a step that needs `need` MiB of GPU memory may start, else what it waits for: the step that started less than SETTLE_S
    ago (its memory is not taken yet, so the free number still counts it as free), the memory, or the running steps whose reservations
    (`held`) and this need together exceed the GPU's `total` less HEADROOM_MB (they may still grow into what is free now)"""
    if 0 <= since_start < SETTLE_S:                              # a clock that went back (a negative age) does not hold a step
        return f"a GPU step started {since_start:.0f} s ago: its memory is not taken yet"
    if free < need:
        return f"{need} MiB of GPU memory ({free} free)"
    taken = sum(mb for mb, _ in held)
    if held and total and taken + need > total - HEADROOM_MB:
        return f"{need} MiB of GPU memory ({taken} of {total - HEADROOM_MB} reserved by {', '.join(r for _, r in held)})"
    return ""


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


def step_alive(problem: str, rid: str) -> bool:
    """does the process group of the run's current step (step.pid in the run folder) still exist?"""
    try:
        with open(os.path.join(run_dir(problem, rid), "step.pid"), encoding="utf-8") as f:
            pid = int(f.read().strip())
        os.killpg(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def needed(other: str, status: Optional[str], stop: bool) -> Optional[str]:
    """the rule for a run this one needs: None = wait, '' = go on, else why this run ends; a text that starts with 'stopped' ends it as
    stopped (`resume` takes it again), any other as failed. A stop request comes first; a needed run that was stopped stops this one too"""
    if status == "ok":
        return ""
    if stop:
        return f"stopped while it waited for {other}"
    if status == "stopped":
        return f"stopped: the needed run {other} is stopped (resume it and this one)"
    if status in ("failed", "killed", "missing"):
        return f"the needed run {other} is {status}"
    return None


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
                    continue                                     # not a number in this row (a nested validation block): the next row may carry it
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
        self.rec = record_dir(problem, rid)
        self.out = run_dir(problem, rid)
        self.run_path = os.path.join(self.rec, "run.json")
        self.run = read_json(self.run_path)
        self.m = machine()

    # ---------------------------------------------------------------------------------------- bookkeeping
    def save(self, **fields: Any) -> None:
        self.run.update(fields)
        write_json(self.run_path, self.run)

    def beat(self, text: str = "") -> None:
        with open(os.path.join(self.out, "heartbeat"), "w", encoding="utf-8") as f:
            f.write(f"{time.time():.0f} {text}\n")

    def stop_requested(self) -> bool:
        return os.path.exists(os.path.join(self.out, "STOP_REQUESTED"))

    # ---------------------------------------------------------------------------------------- the steps
    def command(self, step: Dict[str, Any], code: str, cfg_path: str, p: Dict[str, Any]) -> List[str]:
        if step["run"] == "evaluate":
            return core_step(p["python"], "research.evaluate", self.problem, self.rid, *(["--test"] if self.test else []))
        names = {"python": interpreter(p["python"]), "config": cfg_path, "run_dir": self.out, "data": self.m["data"], "runs": runs_root(self.problem),
                 "seed": str(self.run["seed"]), "split": self.split}
        try:
            return [w.format(**names) for w in step["run"]]
        except (KeyError, IndexError, ValueError) as e:
            raise ResearchError(f"step command {step['run']}: unknown placeholder {e}") from None

    def env(self, code: str) -> Dict[str, str]:
        e = child_env(RESEARCH_REPO=repo(), RESEARCH_PROBLEM=self.problem, RESEARCH_RUN=self.rid, RESEARCH_RUN_DIR=self.out, RESEARCH_RECORD=self.rec,
                      RESEARCH_DATA=self.m["data"], RESEARCH_RUNS=runs_root(self.problem), RESEARCH_COMMIT=self.run["commit"], RESEARCH_CODE=code,
                      RESEARCH_SPLIT=self.split, PYTHONPATH=module_path(code, self.problem), PYTHONUNBUFFERED="1")
        if self.test:
            e["RESEARCH_HOLDOUT_RUN"] = self.rid
        return e

    def execute(self, name: str, cmd: List[str], code: str, kill: Optional[Kill], where: str, device: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """one step; `where` is its folder (CONTROL goes there), `device` the environment that binds it to its GPU"""
        log_path = os.path.join(self.out, f"{name}.log")
        pid_path = os.path.join(self.out, "step.pid")
        control = os.path.join(where, "CONTROL")
        t0 = time.time()
        with open(log_path, "ab") as log:
            log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n".encode())
            log.flush()
            proc = subprocess.Popen(cmd, cwd=os.path.join(code, "problems", self.problem), env={**self.env(code), **(device or {})}, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            with open(pid_path, "w") as f:
                f.write(str(proc.pid))
            reason, asked = "", 0.0
            try:
                while proc.poll() is None:
                    self.beat(name)
                    if not reason:
                        reason = kill.fired() if kill else ""
                        if not reason and self.stop_requested():
                            reason = "stop requested"
                    if reason and not os.path.exists(control):  # written again while it is missing: a trainer that starts moves an early one aside
                        write_json(control, {"cmd": "stop", "by": "research worker", "reason": reason})
                        asked = asked or time.time()
                    if asked and time.time() - asked > 600:      # a step that ignores the stop protocol is ended
                        os.killpg(proc.pid, signal.SIGTERM)
                        time.sleep(30)
                        if proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGKILL)
                    for _ in range(BEAT_S):
                        if proc.poll() is not None:
                            break
                        time.sleep(1)
            finally:
                if proc.poll() is None:                          # the worker itself fails: its step must not run on alone
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(60)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                if os.path.exists(pid_path):
                    os.remove(pid_path)
        code_ = proc.returncode
        status = "ok" if code_ == 0 and not reason else ("killed" if reason.startswith("kill rule") else "stopped" if reason or code_ == EXIT_STOPPED else "failed")
        return {"status": status, "exit": code_, "seconds": round(time.time() - t0, 1), "log": os.path.basename(log_path), **({"why": reason} if reason else {})}

    def foreign(self, cmd: List[str], code: str, p: Dict[str, Any]) -> List[str]:
        """where the step's interpreter, with the step's environment and folder, finds the problem's package and the shared ones outside the
        snapshot (snapcheck.py of this core, so it serves every snapshot); [] for a command that is not the problem's interpreter"""
        python = interpreter(p["python"])
        if not cmd or cmd[0] != python:
            return []
        try:
            r = subprocess.run([python, "-P", os.path.join(CORE, "research", "snapcheck.py"), code, self.problem], cwd=os.path.join(code, "problems", self.problem),
                               env=self.env(code), capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return ["the check did not end within 300 s"]
        try:
            return [] if r.returncode == 0 else list(json.loads(r.stdout)) or ["(none named)"]
        except ValueError:
            return [f"the check did not run: {r.stderr.strip()[-500:]}"]

    def wait_memory(self, need: int, env: Dict[str, str], slots: Sequence[int], n_slots: int) -> Optional[int]:
        """waits, inside its GPU slots, until the step's GPU has `need` MiB (`spec.gpu_need`) both free and not reserved by the steps in
        other slots, no such step started within SETTLE_S and none has waited longer for memory; then reserves `need` in the first of
        `slots`. -> the free MiB it saw, None when nvidia-smi cannot be asked twice in a row (the step then starts without waiting, its
        need reserved). A `need` above the GPU's whole memory fails the step: it could only wait for ever. The slots are held while it
        waits, so a smaller step behind it does not overtake it. Nothing is reserved against a step without a need or a job outside this
        system: of those only what they hold NOW counts"""
        stamp = os.path.join(state_dir(), "slots", "gpu_start")
        device, first = held_device(env), time.time()
        while True:
            with flocked(stamp + ".lock"):                       # the reading and the claim of the start are one step for all workers
                got = visible_free(env)
                if got is None:
                    time.sleep(2)
                    got = visible_free(env)
                if got is None:
                    if slots:
                        write_slot(slots[0], "run", need, device, self.rid)
                    return None
                free, total = got
                if need > total:
                    raise ResearchError(f"the step needs {need} MiB of GPU memory (gpu_mb) but its GPU has {total} MiB")
                try:
                    since = time.time() - os.path.getmtime(stamp)
                except OSError:
                    since = float("inf")
                ahead = waiting_before(n_slots, slots, first, device)
                why = f"{ahead}, which has waited longer for GPU memory" if ahead else memory_wait(need, free, since, total, reserved_mb(n_slots, slots, device))
                if slots:
                    write_slot(slots[0], *(("wait", first) if why else ("run", need)), device, self.rid)
                if not why:
                    with open(stamp, "w", encoding="utf-8") as f:
                        f.write(f"{self.rid}\n")
                    return free
            if self.stop_requested():
                raise Stopped()
            self.beat(f"waiting for {why}")
            time.sleep(BEAT_S)

    def wait_needs(self, card_needs: Dict[str, str]) -> str:
        """'' when every run this one needs is finished, else why it cannot go on (see `needed`)"""
        for key, ref in card_needs.items():
            other = f"{ref}_s{self.run['seed']}"
            path = os.path.join(record_dir(self.problem, other), "run.json")
            while True:
                try:
                    st = read_json(path).get("status")
                except (OSError, ValueError):
                    st = "missing"
                why = needed(other, st, self.stop_requested())
                if why is None:
                    self.beat(f"waiting for {other}")
                    time.sleep(BEAT_S)
                    continue
                if why:
                    return why
                break
        return ""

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
                else:
                    self.save(status="failed", error=f"{type(e).__name__}: {e}"[:500], ended=time.strftime("%Y-%m-%d %H:%M:%S"))
                raise

    @staticmethod
    def _rotate(folder: str, names: tuple) -> None:
        """a fresh attempt: an earlier stop is history"""
        for f in names:
            path = os.path.join(folder, f)
            if os.path.exists(path):
                os.replace(path, f"{path}.{int(time.time())}")

    def _main(self) -> int:
        if self.test and os.path.exists(os.path.join(self.rec, "test.json")):     # the evaluation step refuses too; this serves the snapshots of before
            raise ResearchError(f"{self.rid} has a TEST result already: a run's TEST is used once")
        self._rotate(self.out, ("CONTROL", "STOPPED", "STOP_REQUESTED"))
        code = ensure_code(self.problem, self.run["commit"])
        p = read_json(os.path.join(code, "problems", self.problem, "problem.json"))
        for d in sorted({s.get("dir", "") for s in p["steps"].values()} - {""}):
            self._rotate(os.path.join(self.out, d), ("CONTROL", "STOPPED"))
        card = spec.parse_card(open(os.path.join(self.rec, "..", "..", "experiment.md"), encoding="utf-8").read())
        frozen = spec.parse_card(gitio.show(repo(), self.run["commit"], os.path.relpath(os.path.join(self.rec, "..", "..", "experiment.md"), repo()).replace(os.sep, "/")))
        if not spec.same_rule(frozen, card):
            raise ResearchError("the card in the working tree is not the card of the snapshot: the run follows the snapshot, and so must the records")
        self.split = p["holdout"][0] if self.test else spec.split_of(frozen, p)
        cfg = expand(read_json(os.path.join(self.rec, "config.json")), self.problem)
        cfg_path = os.path.join(self.out, "config.json")
        write_json(cfg_path, spec.step_config(cfg))                  # what the steps read: without the core's own keys (gpu_mb)
        if not self.test:
            self.save(status="running", host=socket.gethostname(), started=self.run.get("started") or time.strftime("%Y-%m-%d %H:%M:%S"))
        steps = list(p.get("test_steps", ["evaluate"])) if self.test else list(self.run["steps"])
        why = "" if self.test else self.wait_needs(frozen["arms"][self.run["arm"]].get("needs", {}))
        if why:
            stopped = why.startswith("stopped")
            self.save(status="stopped" if stopped else "failed", error=why, ended=time.strftime("%Y-%m-%d %H:%M:%S"))
            return EXIT_STOPPED if stopped else 1
        for name in steps:
            if not self.test and self.run["steps"][name].get("status") == "ok":
                continue
            if self.stop_requested():
                if not self.test:
                    self.save(status="stopped", ended=time.strftime("%Y-%m-%d %H:%M:%S"))
                return EXIT_STOPPED
            step = p["steps"][name]
            cmd = self.command(step, code, cfg_path, p)
            where = os.path.join(self.out, step.get("dir", ""))
            kill = Kill(frozen.get("kill", []), os.path.join(where, "log.jsonl")) if step["run"] != "evaluate" and not self.test else None
            if not self.test:
                self.run["steps"][name] = {"status": "running", "since": time.strftime("%Y-%m-%d %H:%M:%S")}
                self.save()
            foreign = self.foreign(cmd, code, p) if step["run"] != "evaluate" else []          # the evaluation step checks what it loaded itself
            if foreign:
                res = {"status": "failed", "why": f"the step could import code outside its snapshot: {'; '.join(foreign[:5])}"}
            elif step.get("gpus", 0) > 0:
                try:
                    with gpu_slots(self.m["gpu_slots"], step["gpus"], self.beat, self.stop_requested) as slots:
                        device = gpu_env(slots[0], dict(os.environ)) if step["gpus"] == 1 else {}       # a step of several GPUs sees them all
                        need = spec.gpu_need(cfg, name, step)
                        free = self.wait_memory(need, {**os.environ, **device}, slots, self.m["gpu_slots"]) if need > 0 else None
                        res = {**self.execute(name, cmd, code, kill, where, device), "gpu_slots": slots}
                        if device:
                            res["gpu_device"] = device["CUDA_VISIBLE_DEVICES"]
                        if need > 0:
                            res.update(gpu_need_mb=need, gpu_free_mb=free)                          # free: what it saw before it started (null: not asked)
                except Stopped:
                    res = {"status": "stopped", "why": "stop requested while it waited for GPU slots or for GPU memory"}
            else:
                res = self.execute(name, cmd, code, kill, where)
            if self.test:
                if res["status"] != "ok":
                    print(f"TEST step {name} of {self.rid}: {res}", flush=True)
                    return 1
                continue
            self.run["steps"][name] = res
            if res["status"] != "ok":
                self.save(status=res["status"], ended=time.strftime("%Y-%m-%d %H:%M:%S"))
                return 1 if res["status"] in ("failed", "killed") else EXIT_STOPPED
            self.save()
        if not self.test:
            self.save(status="ok", ended=time.strftime("%Y-%m-%d %H:%M:%S"))
        return 0


def main(problem: str, rid: str, test: bool = False) -> int:
    return Worker(problem, rid, test).main()
