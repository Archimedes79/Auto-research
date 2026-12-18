"""what the parts and the chain of the self-test share: its messages, the throw-away repository, cards, runs"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time

CORE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = os.path.dirname(CORE)


LONG = 1200                      # the steps of the run that is stopped and resumed: enough to be still training when the stop arrives


def say(text: str) -> None:
    print(f"ok  {text}", flush=True)


def expect_error(fn, text: str, *a, **k):
    from research.paths import ResearchError
    try:
        fn(*a, **k)
    except (ResearchError, PermissionError, ValueError) as e:
        assert text in str(e), f"expected {text!r} in {e}"
        return str(e)
    raise AssertionError(f"no refusal ({text})")


def ended(pid: int, seconds: float = 5.0) -> bool:
    """has the process ended (gone or a zombie) within some seconds?"""
    end = time.time() + seconds
    while time.time() < end:
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                if f.read().rsplit(")", 1)[-1].split()[0] in ("Z", "X"):
                    return True
        except (FileNotFoundError, ProcessLookupError):                  # gone, also between the open and the read
            return True
        time.sleep(0.1)
    return False


def sh(cmd, cwd, env, ok=(0,)):
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    assert r.returncode in ok, f"{' '.join(cmd)} -> {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    return r


def research(args, env, ok=(0,)):
    return sh([sys.executable, "-m", "research", "--json", *args], env["RESEARCH_TMP_CORE"], env, ok)


STAGE_PROBE = '''"""selftest: a step that writes its log into <run>/stage1 (problem.json step "dir") and stops when CONTROL appears there"""
import json, os, sys, time
if __name__ == "__main__":
    d = os.path.join(sys.argv[1], "stage1")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "log.jsonl"), "w") as f:
        f.write("".join(json.dumps(r) + "\\n" for r in ({"step": 10, "total": 0.1}, [1, 2], {"step": 15, "total": "n/a"},
                                                         {"step": 20, "total": 0.9})))
    end = time.time() + 60
    while time.time() < end:
        if os.path.exists(os.path.join(d, "CONTROL")):
            sys.exit(75)
        time.sleep(0.2)
'''


DEVICE_PROBE = '''"""selftest: a GPU step that writes which devices it was shown into a file of its run folder"""
import os, sys
if __name__ == "__main__":
    with open(os.path.join(sys.argv[1], sys.argv[2]), "w") as f:
        f.write(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
'''


FENCE_PROBE = '''"""selftest: a step that writes where it may (its temp folder, its experiment's scratch) and then into the checkout"""
import os
if __name__ == "__main__":
    scratch = os.path.join(os.environ["RESEARCH_RUNS"], "_scratch", os.environ["RESEARCH_RUN"].split(".")[0])
    os.makedirs(scratch, exist_ok=True)
    with open(os.path.join(os.environ["TMPDIR"], "t.txt"), "w") as f:
        f.write("a temp file")
    with open(os.path.join(scratch, "note.txt"), "w") as f:
        f.write(os.environ["TMPDIR"])
    with open(os.path.join(os.environ["RESEARCH_REPO"], "stray_by_step.txt"), "w") as f:
        f.write("a step wrote into the checkout")
'''


def make_repo(tmp: str) -> str:
    root = os.path.join(tmp, "repo")
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "temp", "eval_out", "state", "history")
    for d in ("research", "Evaluation", "trainkit", "templates", "reporter", "literature"):
        shutil.copytree(os.path.join(CORE, d), os.path.join(root, "autoresearch", d), ignore=skip)
    # the chain waits for kill rules and stop requests: a short beat
    beat = os.path.join(root, "autoresearch", "research", "worker.py")
    text = open(beat, encoding="utf-8").read()
    assert text.count("\nBEAT_S = 15\n") == 1
    open(beat, "w", encoding="utf-8").write(text.replace("\nBEAT_S = 15\n", "\nBEAT_S = 2\n"))
    toy = os.path.join(root, "problems", "toy")
    shutil.copytree(os.path.join(REPO, "problems", "toy"), toy, ignore=shutil.ignore_patterns("__pycache__", "experiments", "ledger.csv"))
    prob = json.load(open(os.path.join(toy, "problem.json"), encoding="utf-8"))
    module = ["{python}", "-P", "-m"]                             # the probes are modules of the toy, started as its own steps are
    prob["steps"]["stage"] = {"run": [*module, "toy.stage_probe", "{run_dir}"], "dir": "stage1",
                              "note": "selftest: a step with its own folder"}
    for name, gpus in (("one", 1), ("all", 2)):
        prob["steps"][name] = {"run": [*module, "toy.device_probe", "{run_dir}", f"{name}.txt"], "gpus": gpus,
                               "note": "selftest: a GPU step"}
    prob["steps"]["one"]["gpu_mb"] = 1                           # selftest: the step asks for free GPU memory before it starts
    prob["steps"]["stray"] = {"run": [*module, "toy.fence_probe"], "note": "selftest: a step that writes outside the fence"}
    json.dump(prob, open(os.path.join(toy, "problem.json"), "w", encoding="utf-8"), indent=1)
    base = json.load(open(os.path.join(toy, prob["config"]), encoding="utf-8"))
    # an arm may raise it
    json.dump(dict(base, gpu_mb={"one": None}), open(os.path.join(toy, prob["config"]), "w", encoding="utf-8"), indent=1)
    for name, text in (("stage_probe.py", STAGE_PROBE), ("device_probe.py", DEVICE_PROBE), ("fence_probe.py", FENCE_PROBE)):
        with open(os.path.join(toy, name), "w", encoding="utf-8") as f:
            f.write(text)
    with open(os.path.join(root, "DECISIONS.md"), "w", encoding="utf-8") as f:
        f.write("# Decisions\n\n## Decided\n| date | decision |\n|---|---|\n| 2026-11-27 | D1: the selftest's owner says yes |\n\n"
                "## Open\n| id | question |\n|---|---|\n")
    with open(os.path.join(root, "problems", "toy", "TEST_LOG.md"), "w", encoding="utf-8") as f:
        f.write("# TEST log\n\n## Runs\n| date | run | decision | note |\n|---|---|---|---|\n")
    with open(os.path.join(root, ".gitignore"), "w") as f:
        f.write("__pycache__/\n*.pyc\n")
    for cmd in (["git", "init", "-q"], ["git", "config", "user.name", "research selftest"],
                ["git", "config", "user.email", "selftest@example.invalid"], ["git", "add", "-A"],
                ["git", "commit", "-qm", "selftest repository"]):
        subprocess.run(cmd, cwd=root, check=True, capture_output=True)
    return root


def card_text(card: dict) -> str:
    return f"# {card['id']} {card['title']}\n\n```json card\n{json.dumps(card, indent=1)}\n```\n\n## Conclusion\n"


def write_card(root: str, folder: str, card: dict) -> None:
    with open(os.path.join(root, folder, "experiment.md"), "w", encoding="utf-8") as f:
        f.write(card_text(card))


def rec_path(root: str, folder: str, rid: str, name: str) -> str:
    """a run's record as research/records.py finds it: in the run root (<tmp>/runs/<problem>/_records/E###_slug/runs/<run>/, the layout of
    the checkout) while it is there, else in git"""
    live = os.path.join(os.path.dirname(root), "runs", folder.split("/")[1], "_records", os.path.basename(folder), "runs", rid)
    return os.path.join(live if os.path.isfile(os.path.join(live, "run.json")) else os.path.join(root, folder, "runs", rid), name)


def wait(root: str, folder: str, rids, states=("ok", "failed", "killed", "stopped"), seconds=900) -> dict:
    end = time.time() + seconds
    got = {}
    while time.time() < end:
        for rid in rids:
            try:
                got[rid] = json.load(open(rec_path(root, folder, rid, "run.json"), encoding="utf-8"))["status"]
            except (OSError, ValueError, KeyError):
                got[rid] = "none"
        if all(s in states for s in got.values()):
            return got
        time.sleep(1)
    raise AssertionError(f"runs did not end in {seconds} s: {got}")


def run_trace(tmp: str, root: str, folder: str, rid: str) -> str:
    """what a failed run left: its record and the tails of its logs (for an assertion message)"""
    out = []
    for path in [rec_path(root, folder, rid, "run.json")] + sorted(glob.glob(os.path.join(tmp, "runs", "toy", rid, "*.log"))):
        try:
            out.append(f"--- {os.path.basename(path)}\n" + open(path, encoding="utf-8", errors="replace").read()[-1500:])
        except OSError as e:
            out.append(f"--- {path}: {e}")
    return "\n".join(out)
