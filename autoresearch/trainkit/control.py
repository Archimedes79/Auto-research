"""The stop protocol between a trainer and whoever stops it (the research worker on `research stop`): a CONTROL file in the run directory, read by the trainer at a step boundary. Standard library only.

    caller:   request_stop(run_dir, reason)      writes CONTROL = {"cmd": "stop", "reason": ..., "t": ...}
    trainer:  clear_stale(run_dir)               at its START moves CONTROL and STOPPED of an earlier stop aside (to CONTROL.old, STOPPED.old):
                                                 a new process never obeys an old request; no clocks are compared. From then on a SIGTERM of
                                                 the process is a stop request too (a scheduler that preempts the job, a worker that ends)
              stop_requested(run_dir)            at every step boundary: the reason (a string, maybe empty) or None
              mark_stopped(run_dir, step, why)   after saving a checkpoint; the trainer then exits with EXIT_STOPPED
    loader:   loader_worker_init                 worker_init_fn of a data loader: its workers outlive one SIGTERM, as a scheduler that
                                                 preempts a job signals every process of it; the trainer reaches its step boundary. A
                                                 problem's own worker_init_fn calls it (else its workers keep SIGTERM blocked)
              opened(loader)                     `with opened(loader) as batches:` one pass (an evaluation): its workers start with SIGTERM
                                                 held (sigterm_held) and end in order when the block ends (close_loader); `fit` does both
                                                 for its own passes
              sigterm_held()                     SIGTERM held back while a loader starts its workers: a worker gets it only once
                                                 loader_worker_init has run (two SIGTERMs inside the hold arrive as one)
              close_loader(iterator)             the loader's workers ended in order, so the exit never has to terminate them

The exit code is not 0 on purpose: only exit code 0 counts as "finished correctly" (the worker's run.json) and a stopped run must not. This module is the one
place that implements the contract. A CONTROL written before the trainer's start is moved aside as stale. A second SIGTERM, or a SIGKILL,
ends the trainer at once (a phase without step boundaries, an evaluation after the fit, never stops by itself). Any other process the
trainer forks gets the default SIGTERM action back; a loader worker left alive at a process's exit (an evaluation that raised before its
loader was closed) is killed then, since the one SIGTERM of multiprocessing's exit would not end it and its join would wait for ever.
"""
import atexit
import contextlib
import json
import multiprocessing
import multiprocessing.util  # noqa: F401 - its exit function is registered before _end_children, so it runs after it
import os
import signal
import threading
import time

CONTROL, STOPPED, EXIT_STOPPED = "CONTROL", "STOPPED", 75      # 75 = EX_TEMPFAIL
_SIGNALLED = []                                                  # the SIGTERM that asked this process to stop, once one came
_OWNER = []                                                      # the process that took SIGTERM as a request (a forked child inherits
                                                                 # the handler, not the role: in it a SIGTERM acts as it always did)


def _on_sigterm(signum, frame):
    if _SIGNALLED or os.getpid() not in _OWNER:                  # the second one, or a forked child: the default action, at once
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
        return
    _SIGNALLED.append(signum)


def _default_in_child():
    """a forked child gets the default SIGTERM action back at once (one stuck in C code still dies of it); a loader worker takes SIGTERM
    again in loader_worker_init"""
    if signal.getsignal(signal.SIGTERM) is _on_sigterm:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _end_children():
    """at a process's exit: its daemon children still alive are killed - multiprocessing's exit would end them with one SIGTERM, which a
    data loader worker ignores - all before the first join (torch's SIGCHLD handler, which raises on a worker's death, is put aside
    first). A raw-forked child does not touch its parent's"""
    left = [c for c in multiprocessing.active_children() if c.daemon and getattr(c, "_parent_pid", None) == os.getpid()]
    if left:
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        for child in left:
            child.kill()
        for child in left:
            child.join(10)


os.register_at_fork(after_in_child=_default_in_child)
atexit.register(_end_children)


def _take_sigterm():
    """from now on a SIGTERM of this process is a request (the main thread only can set a signal handler)"""
    if threading.current_thread() is threading.main_thread():
        _SIGNALLED.clear()
        _OWNER[:] = [os.getpid()]
        signal.signal(signal.SIGTERM, _on_sigterm)


def loader_worker_init(worker_id=None):
    """worker_init_fn of a data loader (or called in the problem's own): the first SIGTERM is taken and ignored, the second ends the worker;
    a SIGTERM held back while the worker started (sigterm_held) arrives now"""
    _take_sigterm()
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})


@contextlib.contextmanager
def sigterm_held():
    """SIGTERM held back while a data loader starts its workers (`fit` opens every pass so): a worker that starts now gets it only once
    loader_worker_init has run - before, it would die of it and fail the trainer -, the trainer right after the block"""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    before = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)


def close_loader(iterator):
    """end the worker processes behind a data loader's iterator in order (torch's `_shutdown_workers`); any other iterator is left alone"""
    shut = getattr(iterator, "_shutdown_workers", None)
    if callable(shut):
        shut()


@contextlib.contextmanager
def opened(loader):
    """one pass over a data loader whose workers take SIGTERM (loader_worker_init): they start with it held and end in order when the
    block ends, by its end, a break or an error"""
    with sigterm_held():
        batches = iter(loader)
    try:
        yield batches
    finally:
        close_loader(batches)
        if getattr(loader, "_iterator", None) is batches:      # persistent workers: the next pass starts new ones
            loader._iterator = None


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
    _take_sigterm()
    return moved


def mark_stopped(run_dir, step, reason=""):
    with open(os.path.join(run_dir, STOPPED), "w", encoding="utf-8") as f:
        json.dump({"step": step, "reason": reason, "t": time.time()}, f)
