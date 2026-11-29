"""The stop protocol between a trainer and whoever stops it (the research worker on `research stop`): a CONTROL file in the run directory, read by the trainer at a step boundary. Standard library only.

    caller:   request_stop(run_dir, reason)      writes CONTROL = {"cmd": "stop", "reason": ..., "t": ...}
    trainer:  clear_stale(run_dir)               at its START moves CONTROL and STOPPED of an earlier stop aside (to CONTROL.old, STOPPED.old):
                                                 a new process never obeys an old request; no clocks are compared. From then on a SIGTERM of
                                                 the process is a stop request too (a scheduler that preempts the job, a worker that ends)
              stop_requested(run_dir)            at every step boundary: the reason (a string, maybe empty) or None
              mark_stopped(run_dir, step, why)   after saving a checkpoint; the trainer then exits with EXIT_STOPPED

The exit code is not 0 on purpose: only exit code 0 counts as "finished correctly" (the worker's run.json) and a stopped run must not. This module is the one
place that implements the contract. A CONTROL written before the trainer's start is moved aside as stale. A second SIGTERM, or a SIGKILL,
ends the trainer at once (a phase without step boundaries, an evaluation after the fit, never stops by itself); a process the trainer
forks later (a data loader's worker) keeps the default SIGTERM action. So the SIGTERM must reach the trainer alone, as the research
worker sends it: a SIGTERM to the whole process group (a scheduler that signals every process of a job) ends the data loader's workers,
and a trainer that has them fails instead of stopping.
"""
import json
import os
import signal
import threading
import time

CONTROL, STOPPED, EXIT_STOPPED = "CONTROL", "STOPPED", 75      # 75 = EX_TEMPFAIL
_SIGNALLED = []                                                  # the SIGTERM that asked this process to stop, once one came
_FORK_HOOK = []                                                  # register_at_fork is called once per process


def _on_sigterm(signum, frame):
    if _SIGNALLED:                                               # the second one: the default action, at once
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
        return
    _SIGNALLED.append(signum)


def _default_in_child():
    if signal.getsignal(signal.SIGTERM) is _on_sigterm:         # a forked child is no trainer: a SIGTERM ends it as it always did
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


def request_stop(run_dir, reason=""):
    path = os.path.join(run_dir, CONTROL)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"cmd": "stop", "reason": reason, "t": time.time()}, f)
    os.replace(tmp, path)
    return path


def stop_requested(run_dir):
    """reason (a string, maybe empty but never None) when CONTROL says stop or the process had a SIGTERM since clear_stale, else None"""
    if _SIGNALLED:
        return "SIGTERM: the process was asked to stop"
    try:
        with open(os.path.join(run_dir, CONTROL), encoding="utf-8") as f:
            d = json.load(f)
        return str(d.get("reason", "")) if d.get("cmd") == "stop" else None
    except (OSError, ValueError, AttributeError):
        return None


def clear_stale(run_dir):
    """at a trainer's start: move the files of an earlier stop aside (nothing is deleted), forget an earlier SIGTERM, and take a SIGTERM
    as a stop request from now on (only the main thread can set a signal handler); returns the names moved"""
    moved = []
    for n in (CONTROL, STOPPED):
        p = os.path.join(run_dir, n)
        if os.path.exists(p):
            os.replace(p, p + ".old")
            moved.append(n)
    _SIGNALLED.clear()
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _on_sigterm)
        if not _FORK_HOOK:
            os.register_at_fork(after_in_child=_default_in_child)
            _FORK_HOOK.append(True)
    return moved


def mark_stopped(run_dir, step, reason=""):
    with open(os.path.join(run_dir, STOPPED), "w", encoding="utf-8") as f:
        json.dump({"step": step, "reason": reason, "t": time.time()}, f)
