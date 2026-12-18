"""The command line: python -m research <verb> ... (from autoresearch/, or with autoresearch/ on PYTHONPATH). Exit 0 done, 1 refused or
failed, 2 wrong arguments. --json prints the result as json."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from typing import Any, Dict, Iterator, List, Tuple

from research import adopt as adopt_mod
from research import champions, fence, gates, gitio, index, judge, launch, records, review, worker
from research.paths import ResearchError, machine, machine_file, parse_run, problem_dir, read_json, rel, repo, run_dir, write_json


def _runs(problem: str, target: str) -> List[str]:
    """the run ids a target names: one run, or every run of an experiment with records (in git or in the run root)"""
    if "." in target:
        parse_run(target)
        return [target]
    return records.runs(problem, target)


def _step_dirs(problem: str, commit: str, cache: Dict[str, Dict[str, str]]) -> Dict[str, str]:
    """step -> its folder in the run folder (problem.json "dir") as the run's snapshot says"""
    if commit not in cache:
        try:
            p = launch.load_problem(problem, at=commit or None)
        except ResearchError:
            p = {"steps": {}}
        cache[commit] = {n: s.get("dir", "") for n, s in p["steps"].items() if isinstance(s, dict)}
    return cache[commit]


def last_row(problem: str, rid: str, run: Dict[str, Any], cache: Dict[str, Dict[str, str]]) -> str:
    """the last row of the log.jsonl of the step that runs, else of the last step that ran and wrote one (in the step's own folder)"""
    steps = run.get("steps", {})
    ran = [n for n, s in steps.items() if s.get("status") not in (None, "pending")]
    dirs = _step_dirs(problem, run.get("commit", ""), cache)
    for name in [n for n in ran if steps[n].get("status") == "running"] + ran[::-1]:
        try:
            with open(os.path.join(run_dir(problem, rid), dirs.get(name, ""), "log.jsonl"), encoding="utf-8") as f:
                lines = [ln for ln in f.read().splitlines() if ln.strip()]
            row = json.loads(lines[-1]) if lines else {}
        except (OSError, ValueError, ResearchError):
            continue
        if isinstance(row, dict):
            return f"{name} step {row.get('step')} " + " ".join(f"{k} {v:.4g}" for k, v in row.items()
                                                                if k != "step" and isinstance(v, (int, float)))[:120]
    return ""


def _records(problem: str, target: str = "") -> Iterator[Tuple[str, Dict[str, Any]]]:
    """(run id, run.json) of every run a target names (an experiment or a run; none: every experiment of the problem) that has a readable
    record"""
    base = os.path.join(problem_dir(problem), "experiments")
    exps = [target.split(".")[0]] if target else sorted({d.split("_")[0] for d in os.listdir(base) if re.match(r"^E\d+(_|$)", d)}
                                                        if os.path.isdir(base) else [])
    for exp in exps:
        for rid in _runs(problem, target if target and "." in target else exp):
            try:
                yield rid, read_json(records.path(problem, rid, "run.json"))
            except (OSError, ValueError, ResearchError):
                continue


def status(problem: str, target: str = "") -> List[Dict[str, Any]]:
    rows, dirs = [], {}
    for rid, run in _records(problem, target):
        beat = ""
        try:
            t, _, what = open(os.path.join(run_dir(problem, rid), "heartbeat"), encoding="utf-8").read().partition(" ")
            beat = f"{time.time() - float(t):.0f} s ago ({what.strip()})"
        except (OSError, ValueError, ResearchError):
            pass
        steps = " ".join(f"{k}:{v.get('status')}" for k, v in run.get("steps", {}).items())
        rows.append({"run": rid, "status": run.get("status"), "steps": steps, "heartbeat": beat, "last": last_row(problem, rid, run, dirs)})
    return rows


def _run_record(problem: str, rid: str) -> Dict[str, Any]:
    path = records.path(problem, rid, "run.json")
    if not os.path.isfile(path):
        raise ResearchError(f"no run {rid}: {rel(path)} is missing (`research status {problem}` lists the runs)")
    return read_json(path)


def stop(problem: str, target: str) -> List[str]:
    done = []
    for rid in _runs(problem, target):
        run = _run_record(problem, rid)
        if run.get("status") in ("running", "queued"):
            os.makedirs(run_dir(problem, rid), exist_ok=True)
            write_json(os.path.join(run_dir(problem, rid), "STOP_REQUESTED"), {"at": time.strftime("%Y-%m-%d %H:%M:%S")})
            done.append(rid)
    return done


def _repo_path(top: str, path: str) -> str:
    """a path for `commit`, relative to the top of the repository: as git reads it (relative to here), else relative to the top (the
    commands run from autoresearch/, the records are named from the top); a path that is in neither place is left to commit_paths to
    refuse"""
    here = os.path.relpath(os.path.abspath(path), top).replace("\\", "/")
    if os.path.exists(os.path.join(top, here)) or os.path.isabs(path):
        return here
    from_top = os.path.normpath(path).replace("\\", "/")
    return from_top if os.path.exists(os.path.join(top, from_top)) else here


def _grant_path(path: str) -> str:
    """the protected file (or the folder above files, ending in /) a grant names, as gates reads it: relative to the top of this checkout;
    given from here or from the top"""
    top = repo()
    p = _repo_path(top, path)
    if not os.path.exists(os.path.join(top, p)):
        p = os.path.normpath(path).replace("\\", "/")                           # a file that does not exist yet: named from the top
    if p == "." or p.startswith("..") or os.path.isabs(p):
        raise ResearchError(f"{path}: not a path inside {top}")
    folder = path.replace("\\", "/").endswith("/") or os.path.isdir(os.path.join(top, p))
    return p.rstrip("/") + ("/" if folder else "")


def resume(problem: str, target: str, failed: bool = False) -> List[str]:
    """start the worker again for stopped runs (and failed ones with --failed); finished steps are skipped, a training resumes from its
    checkpoint"""
    return _resume(problem, {rid: _run_record(problem, rid) for rid in _runs(problem, target)}, failed)


def lost(problem: str, rid: str, run: Dict[str, Any]) -> bool:
    """a run whose worker is gone (a reboot, a killed WSL) although its record says it runs or waits to"""
    return run.get("status") in ("running", "queued") and not worker.worker_alive(problem, rid, run.get("host", ""))


def recover() -> Dict[str, Any]:
    """after a reboot: every lost run of every problem started again (`resume`); a problem whose runs cannot be resumed is named under
    "left" with the reason"""
    out: Dict[str, Any] = {"resumed": [], "left": {}}
    base = os.path.join(repo(), "problems")
    for problem in sorted(p for p in os.listdir(base) if os.path.isfile(os.path.join(base, p, "problem.json"))):
        runs = {rid: run for rid, run in _records(problem) if lost(problem, rid, run)}
        if runs:
            try:
                out["resumed"] += _resume(problem, runs)
            except ResearchError as e:
                out["left"][problem] = str(e)
    return out


def _resume(problem: str, runs: Dict[str, Dict[str, Any]], failed: bool = False) -> List[str]:
    live = [rid for rid, run in runs.items() if worker.worker_alive(problem, rid, run.get("host", ""))]
    if live:                                                     # checked for all before any is touched
        raise ResearchError(f"the worker of {', '.join(live)} still runs (its worker.lock is held): stop it first; nothing was resumed")
    done = []
    for rid, run in runs.items():
        if run.get("status") in ("stopped", "queued") or lost(problem, rid, run) or (failed and run.get("status") == "failed"):
            # not a final state any more: the worker takes it from here
            run.update(status="queued", resumed=time.strftime("%Y-%m-%d %H:%M:%S"))
            write_json(os.path.join(records.opened(problem, rid), "run.json"), run)
            done.append(rid)
    for rid in done:                                             # every record first, then the workers
        launch.spawn_worker(problem, rid)
    return done


def machine_init(data: str, runs: str, python: List[str], gpu_slots: int) -> str:
    path = machine_file()
    if os.path.exists(path):
        raise ResearchError(f"{path} exists: edit it by hand")
    if not data or not runs or any("=" not in x for x in python):
        raise ResearchError("machine init --data <dir> --runs <dir> --python <name>=<interpreter> [--python ...] [--gpu-slots N]")
    envs = dict(x.split("=", 1) for x in python)
    write_json(path, {"data": os.path.abspath(data), "runs": os.path.abspath(runs), "python": envs, "gpu_slots": gpu_slots})
    machine()
    return path


TORCH = ("import sys\nv = 'python ' + sys.version.split()[0]\ntry:\n    import torch\n"
         "    v += ', torch ' + torch.__version__ + (', CUDA' if torch.cuda.is_available() else ', no CUDA')\n"
         "except ImportError:\n    v += ', no torch'\nprint(v)")


def machine_check() -> List[Dict[str, str]]:
    """is this machine ready, read only: the machine file, its interpreters, the data and runs roots, the GPUs, git's identity and push
    credentials -> rows (what, state ok | warn | FAIL, detail)"""
    rows: List[Dict[str, str]] = []
    add = lambda what, ok, detail, bad="FAIL": rows.append({"what": what, "state": "ok" if ok else bad, "detail": detail})  # noqa: E731
    try:
        m = machine()
    except ResearchError as e:
        add("machine file", False, str(e))
        return rows
    add("machine file", True, machine_file())
    for name, py in sorted(m["python"].items()):
        try:
            r = subprocess.run([py, "-I", "-c", TORCH], capture_output=True, text=True, timeout=120)
            said = (r.stdout if r.returncode == 0 else r.stderr).strip()[-200:]
            add(f"python {name}", r.returncode == 0 and "no " not in said, f"{py}: {said}", "warn" if r.returncode == 0 else "FAIL")
        except (OSError, subprocess.TimeoutExpired) as e:
            add(f"python {name}", False, f"{py}: {e}")
    for key in ("data", "runs"):
        ok = os.path.isdir(m[key]) and os.access(m[key], os.W_OK)
        add(f"{key} root", ok, m[key] + ("" if ok else ": missing or not writable"))
    add("fence", fence.fences(), f"Landlock version {fence.abi()}" if fence.fences() else
        f"what research starts is {fence.UNFENCED}; this kernel: version {fence.abi()}, needed {fence.MIN_ABI}", "warn")
    if m.get("step_prefix"):
        add("GPUs", True, f"behind {' '.join(m['step_prefix'])}; {m['gpu_slots']} slots")
    else:
        gpu = worker.gpu_model(dict(os.environ))
        add("GPUs", gpu, f"{gpu or 'nvidia-smi gives none'}; {m['gpu_slots']} slots", "warn")
    top = repo()
    name, mail = (gitio.git(top, "config", k, check=False) for k in ("user.name", "user.email"))
    add("git identity", name and mail, name if name and mail else "user.name or user.email missing: research commits need both")
    helper = gitio.git(top, "config", "credential.helper", check=False)
    add("push credentials", helper, helper or "no credential.helper: push from a shell that has credentials", "warn")
    return rows


def _closed(res: Dict[str, Any], a: argparse.Namespace) -> Dict[str, Any]:
    """the command closed a phase of its experiment: the experiment's scratch goes (fence.close), and the result says what became of it"""
    said = fence.close(a.problem, a.experiment, a.verb)
    return {**res, "scratch": said} if said else res


def build() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="research", description=__doc__)
    ap.add_argument("--json", action="store_true", help="print the result as json")
    sub = ap.add_subparsers(dest="verb", required=True)
    s = sub.add_parser("new", help="a new experiment folder with the card template")
    s.add_argument("problem"), s.add_argument("slug"), s.add_argument("title")
    s = sub.add_parser("new-problem", help="a new problem folder from the toy, under a decided decision (it writes protected files)")
    s.add_argument("name"), s.add_argument("--decision", required=True)
    for verb, text in (("check", "everything start would refuse"), ("start", "snapshot and start the runs of an experiment")):
        s = sub.add_parser(verb, help=text)
        s.add_argument("problem"), s.add_argument("experiment")
        if verb == "start":
            s.add_argument("--arms", default=""), s.add_argument("--seeds", default="")
    s = sub.add_parser("status", help="the runs and their state")
    s.add_argument("problem"), s.add_argument("target", nargs="?", default="")
    for verb, text in (("stop", "ask runs to stop at their next checkpoint"), ("resume", "continue stopped runs")):
        s = sub.add_parser(verb, help=text)
        s.add_argument("problem"), s.add_argument("target")
        if verb == "resume":
            s.add_argument("--failed", action="store_true", help="also failed runs")
    sub.add_parser("recover", help="after a reboot: every run of every problem whose worker is gone, started again")
    s = sub.add_parser("judge", help="the verdict by the snapshot's rule")
    s.add_argument("problem"), s.add_argument("experiment")
    s.add_argument("--write", action="store_true", help="write verdict.json and the ledger and commit the records")
    s.add_argument("--no-commit", action="store_true")
    s.add_argument("--rule-changed", default="", metavar="WHY",
                   help="judge with today's rule although the snapshot's differs (by hand, with --decision: both go into the verdict)")
    s.add_argument("--decision", default="", help="the decided decision that allows --rule-changed")
    s = sub.add_parser("review", help="record the reviewer's report on an arm (sections '## Numbers' and '## Pictures') and its verdict")
    s.add_argument("problem"), s.add_argument("experiment"), s.add_argument("arm")
    s.add_argument("--verdict", choices=("accept", "doubt", "reject"), required=True), \
        s.add_argument("--report", required=True, metavar="FILE")
    s.add_argument("--by", required=True, help="who reviewed (ar-critic)"), s.add_argument("--no-commit", action="store_true")
    s = sub.add_parser("adopt", help="a KEEP arm becomes the champion (on an accepting review, or the owner's decision)")
    s.add_argument("problem"), s.add_argument("experiment"), s.add_argument("arm")
    s.add_argument("--decision", default="",
                   help="the owner's decided decision, for every case of doubt; without it an accepting review declares")
    s.add_argument("--by-hand", default=""), \
        s.add_argument("--tolerance", type=float, default=None, help="default: problem.json evaluate.anchor_tolerance"), \
        s.add_argument("--no-commit", action="store_true")
    s.add_argument("--recipe", default=None, metavar="JSON",
                   help="settings (as an arm's \"set\") a run of the base config needs to give this network, "
                        "for an arm that takes weights from a run; without it the recipe stays open")
    s = sub.add_parser("register", help="a measured network as champion or comparison network "
                                        "(on an accepting review, or the owner's decision)")
    s.add_argument("problem"), s.add_argument("experiment"), s.add_argument("arm")
    s.add_argument("--decision", default="",
                   help="the owner's decided decision, for every case of doubt; without it an accepting review declares")
    s.add_argument("--role", choices=("champion", "comparison"), required=True), s.add_argument("--no-commit", action="store_true")
    s = sub.add_parser("test", help="evaluate a finished run once on the holdout split (a TEST log row under a decided decision)")
    s.add_argument("problem"), s.add_argument("run")
    s = sub.add_parser("report", help="build a report again from the records and the stored predictions (into the run root)")
    s.add_argument("problem"), s.add_argument("folder"), s.add_argument("--strict", action="store_true")
    s = sub.add_parser("tests", help="the problem's own tests (problem.json \"tests\") with its interpreter and module path; "
                                     "exit 1 when one fails")
    s.add_argument("problem"), s.add_argument("--only", default="", help="only the tests whose name contains this text")
    s.add_argument("--all", action="store_true",
                   help="the slow tests too (problem.json \"tests_slow\"): before a merge into main and a push")
    s = sub.add_parser("py", help="python by hand with the problem's interpreter and module path, inside the fence, "
                                  "e.g. `py toy -m toy.tests.test_toy --quick`")
    s.add_argument("problem")
    s.add_argument("args", nargs=argparse.REMAINDER,
                   help="the arguments of python; before them `--write <folder>` (also several) names a folder it may write below "
                        "besides the run root, the data root and its temp folder")
    s = sub.add_parser("rm", help="delete scratch, at once: entries inside a problem's _scratch, research's temp root or the temp/ of a "
                                  "checkout, each named by its absolute path (the only deleter; run folders: clean)")
    s.add_argument("paths", nargs="+"), s.add_argument("--why", required=True, help="the reason, for the record of what was deleted")
    s.add_argument("--reviewed-by", default="", metavar="WHO",
                   help="who cross-checked that nothing in it matters (ar-critic, mode delete): needed while D233's introduction lasts")
    s = sub.add_parser("anchor", help="evaluate a finished run again with the working tree's code: do its numbers still come out?")
    s.add_argument("problem"), s.add_argument("run"), s.add_argument("--tolerance", type=float, default=None)
    s = sub.add_parser("compare", help="two finished runs side by side (a diagnostic, never a verdict)")
    s.add_argument("problem"), s.add_argument("control"), s.add_argument("variant"), s.add_argument("--boot", type=int, default=2000)
    s = sub.add_parser("clean", help="list the run folders nothing needs any more into a list file in the run root; --delete <list file> "
                                     "--decision D<n> deletes the runs of that list that are still deletable")
    s.add_argument("problem"), s.add_argument("--delete", default="", metavar="LIST", help="the list file the owner confirmed")
    s.add_argument("--decision", default="", help="the decided decision whose row names the list's hash (the owner saw that list)")
    s = sub.add_parser("index", help="write ledger.csv from the records")
    s.add_argument("problem"), s.add_argument("--check", action="store_true", help="exit 1 when ledger.csv is not what the records give")
    s = sub.add_parser("grant", help="allow edits of a protected path for some hours under a decided decision")
    s.add_argument("path"), s.add_argument("--decision", required=True), s.add_argument("--hours", type=float, default=2.0), \
        s.add_argument("--note", required=True)
    s = sub.add_parser("machine", help="show the machine file, write it (init), or check that the machine is ready (exit 1 on a FAIL)")
    s.add_argument("action", nargs="?", default="show", choices=("show", "init", "check"))
    s.add_argument("--data", default=""), s.add_argument("--runs", default=""), s.add_argument("--python", action="append", default=[])
    s.add_argument("--gpu-slots", type=int, default=2)
    s = sub.add_parser("commit", help="commit the working-tree state of these paths only (what other chats edit or stage stays out)")
    s.add_argument("paths", nargs="+"), s.add_argument("-m", "--message", required=True)
    s = sub.add_parser("push-check", help="the commits and tags not yet pushed and what in them never belongs into git "
                                          "(exit 1 when something does)")
    s.add_argument("--upstream", default="@{upstream}")
    s.add_argument("--no-tags", action="store_true", help="the branch only: the tags are not compared with the remote")
    s = sub.add_parser("worker", help="(internal) run the steps of one run")
    s.add_argument("problem"), s.add_argument("run"), s.add_argument("--test", action="store_true")
    return ap


def run(a: argparse.Namespace) -> Any:
    v = a.verb
    if v == "new":
        folder = launch.new(a.problem, a.title, a.slug)
        return {"folder": rel(folder), "scratch": launch.scratch_of(a.problem, folder)}
    if v == "rm":
        return fence.remove(a.paths, a.why, a.reviewed_by)
    if v == "new-problem":
        return launch.new_problem(a.name, a.decision)
    if v == "check":
        res, why = launch.check(a.problem, a.experiment), champions.open_recipe(a.problem)
        if why:
            res["warnings"] = [f"the champion's recipe is open: the base config an arm starts from is not the champion's network "
                               f"({why[:300]})"]
        return res
    if v == "start":
        try:
            seeds = [int(x) for x in a.seeds.split(",") if x]
        except ValueError:
            raise ResearchError(f"--seeds {a.seeds!r}: numbers, comma separated") from None
        return launch.start(a.problem, a.experiment, [x for x in a.arms.split(",") if x] or None, seeds or None)
    if v == "status":
        return status(a.problem, a.target)
    if v == "stop":
        return {"stop requested": stop(a.problem, a.target)}
    if v == "resume":
        return {"resumed": resume(a.problem, a.target, a.failed)}
    if v == "recover":
        return recover()
    if v == "judge":
        res = judge.judge(a.problem, a.experiment, a.rule_changed, a.decision)
        if a.write and res["verdict"] == "DONE":
            res["records_commit"] = judge.write(a.problem, a.experiment, res, commit=not a.no_commit)
            return _closed(res, a)
        return res
    if v == "review":
        return _closed(review.review(a.problem, a.experiment, a.arm, a.verdict, a.report, a.by, commit=not a.no_commit), a)
    if v == "adopt":
        return _closed(adopt_mod.adopt(a.problem, a.experiment, a.arm, a.decision, a.by_hand, a.tolerance, commit=not a.no_commit,
                                       recipe=a.recipe), a)
    if v == "register":
        return _closed(adopt_mod.register(a.problem, a.experiment, a.arm, a.decision, a.role, commit=not a.no_commit), a)
    if v == "test":
        return launch.test(a.problem, a.run)
    if v == "report":
        from research import report
        return report.build(a.problem, a.folder, a.strict)
    if v in ("tests", "py", "anchor", "compare", "clean"):
        from research import upkeep
        if v == "py":
            args, write = list(a.args), []
            while len(args) >= 2 and args[0] == "--write":       # ours, before python's own arguments
                write, args = write + [args[1]], args[2:]
            sys.exit(upkeep.py(a.problem, args, write))
        if v == "tests":
            res = upkeep.tests(a.problem, a.only, slow=a.all)
            if not res["passed"]:
                raise ResearchError("failed:\n" + "\n".join(f"  {r['test']} (exit {r['exit']}): {r['last']}" for r in res["tests"]
                                                            if not r["passed"]))
            return res
        if v == "anchor":
            res = upkeep.anchor(a.problem, a.run, a.tolerance)
            if not res["agree"]:
                raise ResearchError("the numbers do not come out:\n" + json.dumps(res["differ"], indent=1, default=str))
            return res
        if v == "compare":
            return upkeep.compare(a.problem, a.control, a.variant, a.boot)
        return upkeep.clean(a.problem, a.delete, a.decision)
    if v == "commit":
        trailer = "\n\nCo-Authored-By: " + os.environ["RESEARCH_COAUTHOR"] if os.environ.get("RESEARCH_COAUTHOR") else ""
        top = gitio.git(os.getcwd(), "rev-parse", "--show-toplevel")
        c = gitio.commit_paths(top, [_repo_path(top, p) for p in a.paths], a.message + trailer)
        return {"commit": c or "nothing changed"}
    if v == "push-check":
        res = gitio.push_problems(gitio.git(os.getcwd(), "rev-parse", "--show-toplevel"), a.upstream, tags=not a.no_tags)
        if isinstance(res["private"], str):                      # a check that did not look must say so where it is seen
            print(f"warning: private patterns {res['private']}", file=sys.stderr)
        found = res["forbidden"] + (res["private"] if isinstance(res["private"], list) else [])
        if found:
            raise ResearchError("never into git:\n  " + "\n  ".join(found))
        return res
    if v == "index":
        if a.check:
            ok = index.current(a.problem)
            if not ok:
                raise ResearchError(f"{rel(index.path_of(a.problem))} is not what the records give: `research index {a.problem}`")
            return {"current": True}
        return {"written": rel(index.write(a.problem))}
    if v == "grant":
        path = _grant_path(a.path)
        prob = path.split("/")[1] if path.startswith("problems/") and path.count("/") >= 2 else None
        return gates.grant(path, a.decision, a.hours, a.note, prob)
    if v == "machine":
        if a.action == "init":
            return {"written": machine_init(a.data, a.runs, a.python, a.gpu_slots)}
        if a.action == "check":
            rows = machine_check()
            if any(r["state"] == "FAIL" for r in rows):
                raise ResearchError("the machine is not ready:\n" + show(rows))
            return rows
        return {"file": machine_file(), **machine()}
    if v == "worker":
        sys.exit(worker.main(a.problem, a.run, a.test))
    raise ResearchError(f"unknown verb {v}")


def show(res: Any) -> str:
    if isinstance(res, list):
        return "\n".join("  ".join(str(v) for v in r.values()) if isinstance(r, dict) else str(r) for r in res) or "(nothing)"
    return json.dumps(res, indent=1, default=str)


def main(argv: List[str]) -> int:
    a = build().parse_args(argv)
    try:
        res = run(a)
    except ResearchError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    print(json.dumps(res, indent=1, default=str) if a.json else show(res))
    return 1 if a.verb == "check" and res["errors"] else 0                       # `check && start` must not go on when start would refuse
