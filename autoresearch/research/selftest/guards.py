"""the chain's refusals: code from outside the snapshot, TEST, protected files, a wrong-way score, push-check"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys

from research.selftest.common import rec_path, research, run_trace, say, sh, wait, write_card


def foreign_code(tmp: str, root: str, env: dict, snap: str, rec_a0: str) -> None:
    """hard rule 3 around a finished run: code of another tree on the module path of a step, of a hand-started python and of an
    Evaluation"""
    from research.paths import module_path
    core, code = os.path.join(root, "autoresearch"), os.path.join(tmp, "runs", "toy", "_code", snap[:12])
    toy_code, run_a0 = os.path.join(code, "problems", "toy"), os.path.join(tmp, "runs", "toy", "E1.a_s0")
    as_step = dict(env, RESEARCH_REPO=root, RESEARCH_PROBLEM="toy", RESEARCH_RUN="E1.a_s0", RESEARCH_RECORD=os.path.dirname(rec_a0),
                   RESEARCH_RUN_DIR=run_a0, RESEARCH_RUNS=os.path.join(tmp, "runs", "toy"), RESEARCH_DATA=os.path.join(tmp, "data"),
                   RESEARCH_COMMIT=snap, RESEARCH_CODE=code)
    # the evaluation step with another tree ahead of the snapshot's (what an install or a path of the checkout does) writes no record and
    # names the foreign file: the core's root (the guard of the step), the problem's root alone (the adapter is not the project's)
    record, stored = open(rec_a0, "rb").read(), sorted(glob.glob(os.path.join(run_a0, "eval", "**"), recursive=True))
    for ahead, said, named in ((core, "the run imported code outside its snapshot", os.path.join(core, "Evaluation")),
                               (os.path.join(root, "problems"), "outside the project",
                                os.path.join(root, "problems", "toy", "evaluation", "adapter.py"))):
        leaked = sh([sys.executable, "-P", "-m", "research.evaluate", "toy", "E1.a_s0"], toy_code,
                    dict(as_step, PYTHONPATH=os.pathsep.join([ahead, module_path(code, "toy")])), ok=(1,)).stderr
        assert said in leaked and named in leaked and open(rec_a0, "rb").read() == record, (ahead, leaked)
    assert sorted(glob.glob(os.path.join(run_a0, "eval", "**"), recursive=True)) == stored, "a refusal before the evaluation stores nothing"
    # before a step of the problem the worker asks where the packages resolve for it (snapcheck.py): the snapshot alone passes, another tree
    # ahead of it is named
    where = [sys.executable, "-P", os.path.join(core, "research", "snapcheck.py"), code, "toy"]
    assert sh(where, toy_code, dict(as_step, PYTHONPATH=module_path(code, "toy"))).stdout.strip() == "[]"
    ahead = sh(where, toy_code, dict(as_step, PYTHONPATH=os.pathsep.join([core, module_path(code, "toy")])), ok=(1,)).stdout
    assert f"research: {os.path.join(core, 'research', '__init__.py')}" in ahead \
        and f"Evaluation: {os.path.join(core, 'Evaluation')}" in ahead, ahead
    # a module that only the working tree has is not importable from a step: not on the step's module path, and not with the working tree's
    # roots behind it either (a package is bound to one folder); ahead of it, it would be - the probe sees a leak when there is one
    only = os.path.join(root, "problems", "toy", "net", "model", "only_in_work.py")
    probe = ("import toy.net.model as m; print(m.__file__)\ntry:\n    import toy.net.model.only_in_work\n    print('LEAK')\n"
             "except ModuleNotFoundError as e:\n    print(e)\n")
    seen = lambda *roots: sh([sys.executable, "-P", "-c", probe], toy_code,  # noqa: E731
                             dict(as_step, PYTHONPATH=os.pathsep.join(roots))).stdout.splitlines()
    snapshot_only = [os.path.join(toy_code, "net", "model", "__init__.py"), "No module named 'toy.net.model.only_in_work'"]
    open(only, "w", encoding="utf-8").write("WHERE = 'the working tree'\n")
    try:
        assert seen(module_path(code, "toy")) == snapshot_only, seen(module_path(code, "toy"))
        assert seen(module_path(code, "toy"), module_path(root, "toy")) == snapshot_only, \
            "the working tree behind the snapshot adds nothing"
        assert seen(module_path(root, "toy"), module_path(code, "toy"))[1] == "LEAK", "the probe is blind"
    finally:
        os.remove(only)
    # by hand: python as a test gets it (the working tree's module path, -P for a package, no run), from any folder
    by_hand = sh([sys.executable, "-m", "research", "py", "toy", "-c",
                  "import os, sys, Evaluation; print(os.environ.get('RESEARCH_RUN'), sys.path[0]); sys.exit(3)"],
                 tmp, dict(as_step, PYTHONPATH=core), ok=(3,)).stdout.split()
    assert by_hand == ["None", module_path(root, "toy").split(os.pathsep)[0]], by_hand
    assert "toy tests passed" in sh([sys.executable, "-m", "research", "py", "toy", "-m", "toy.tests.test_toy", "--quick"], tmp,
                                    dict(env, PYTHONPATH=core)).stdout
    # an Evaluation by hand finds the adapter from the project folder alone; a copy under another name whose adapter still carries the
    # package name of the original would score with the original's code: refused
    adapter = json.load(open(os.path.join(toy_code, "evaluation", "evaluation.json"), encoding="utf-8"))["adapter"]
    load = ("import sys; from Evaluation.project import load_adapter\n"
            "try:\n    load_adapter(None, sys.argv[1]); print(sys.modules[sys.argv[2]].__file__)\n"
            "except Exception as e:\n    print(type(e).__name__, e)\n")
    found = lambda project, *roots: sh([sys.executable, "-P", "-c", load, project, adapter], tmp,  # noqa: E731
                                       dict(env, PYTHONPATH=os.pathsep.join([*roots, os.path.join(code, "autoresearch")]))).stdout.strip()
    assert found(toy_code) == os.path.join(toy_code, "evaluation", "adapter.py"), found(toy_code)
    other = os.path.join(tmp, "copied", "other")
    shutil.copytree(toy_code, other)
    copied = found(other, os.path.join(code, "problems"))
    assert copied.startswith("EvaluationError") and "outside the project" in copied and toy_code in copied, copied
    say("another tree ahead of the snapshot's: the evaluation step refuses before it stores anything and writes no record; a module that "
        "only the working tree has is not importable from a step; `research py`: the problem's module path, no run; an Evaluation by hand "
        "finds the project's adapter and refuses one from outside the project")


def installed(tmp: str, root: str, env: dict, quick: dict) -> None:
    """a step whose interpreter finds the core of the working tree ahead of the snapshot's (here: a .pth file of the user's site, as an
    install leaves one) fails before it starts, with the place named"""
    userbase = os.path.join(tmp, "userbase")
    site_dir = sh([sys.executable, "-c", "import site; print(site.getusersitepackages() if site.ENABLE_USER_SITE else '')"], tmp,
                  dict(env, PYTHONUSERBASE=userbase)).stdout.strip()
    assert site_dir, "this interpreter reads no user site, so the test cannot plant an install"
    os.makedirs(site_dir)
    with open(os.path.join(site_dir, "ahead.pth"), "w", encoding="utf-8") as f:
        f.write(f"import sys; sys.path.insert(0, {os.path.join(root, 'autoresearch')!r})\n")
    e9 = json.loads(research(["new", "toy", "installed", "an install ahead of the snapshot"], env).stdout)["folder"]
    write_card(root, e9, {"id": "E9", "title": "installed", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0],
                          "arms": {"m": {"set": quick}}})
    research(["start", "toy", "E9"], dict(env, PYTHONUSERBASE=userbase))
    assert wait(root, e9, ["E9.m_s0"], seconds=120) == {"E9.m_s0": "failed"}, run_trace(tmp, root, e9, "E9.m_s0")
    first = json.load(open(rec_path(root, e9, "E9.m_s0", "run.json"), encoding="utf-8"))["steps"]["prepare"]
    assert first["status"] == "failed" and "outside its snapshot" in first["why"] \
        and os.path.join(root, "autoresearch", "research") in first["why"], first
    say("a step whose interpreter would import the core from outside the snapshot (an install's .pth) fails before it starts")


def wrong_way(tmp: str, root: str, env: dict, quick: dict) -> None:
    """a snapshot whose problem.json reads the score the wrong way round (lower is better for an IoU): its evaluation step writes no record,
    and its comparison of stored runs is INVALID"""
    git = lambda *a: subprocess.run(["git", *a], cwd=root, check=True, capture_output=True)                            # noqa: E731
    pj = os.path.join(root, "problems", "toy", "problem.json")
    keep = open(pj, encoding="utf-8").read()
    json.dump(dict(json.loads(keep), score=dict(json.loads(keep)["score"], better="lower")), open(pj, "w", encoding="utf-8"), indent=1)
    git("commit", "-qm", "the score read the wrong way round", "--", pj)
    try:
        e10, e11 = (json.loads(research(["new", "toy", slug, slug], env).stdout)["folder"] for slug in ("reread", "rescored"))
        write_card(root, e10, {"id": "E10", "title": "reread", "question": "q", "hypothesis": "h", "prediction": 0.0, "control": "c",
                               "seeds": [0], "arms": {"c": {"from": "E1.c"}, "a": {"from": "E1.a"}}})
        write_card(root, e11, {"id": "E11", "title": "rescored", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0],
                               "arms": {"m": {"set": quick}}})
        research(["start", "toy", "E10"], env)
        started = json.loads(research(["start", "toy", "E11"], env).stdout)["started"]
    finally:
        open(pj, "w", encoding="utf-8").write(keep)
        git("commit", "-qm", "the score read the right way again", "--", pj)
    assert wait(root, e11, started, seconds=300) == {"E11.m_s0": "failed"}, run_trace(tmp, root, e11, "E11.m_s0")
    log = open(os.path.join(tmp, "runs", "toy", "E11.m_s0", "evaluate.log"), encoding="utf-8").read()
    assert "score.better is 'lower', but the metric says seg.iou is better when high" in log \
        and not os.path.exists(rec_path(root, e11, "E11.m_s0", "result.json")), log[-1500:]
    v10 = json.loads(research(["judge", "toy", "E10"], env).stdout)
    assert v10["arms"]["a"]["verdict"] == "INVALID" and "score.better is 'lower'" in v10["arms"]["a"]["reason"], v10["arms"]["a"]
    say("problem.json reads the score the wrong way round: the evaluation step writes no record, the judge calls the comparison INVALID")


def holdout(c) -> None:
    """TEST and holdout reads"""
    from research.paths import module_path
    tmp, root, env, e1, rec_a0, code, toy_code, run_a0 = c.tmp, c.root, c.env, c.e1, c.rec_a0, c.code, c.toy_code, c.run_a0
    # holdout, an evaluation by hand, TEST without a log row
    hand = sh([sys.executable, "-m", "research.evaluate", "toy", "E1.a_s0"], os.path.join(root, "problems", "toy"),
              dict(env, PYTHONPATH=module_path(root, "toy")), ok=(1,))
    assert "inside a worker" in hand.stderr
    assert "TEST refused" in research(["test", "toy", "E1.a_s0"], env, ok=(1,)).stderr
    read = ("    Evaluation(project=os.getcwd()).run(sys.argv[1], 'test', metrics=('seg',), device='cpu')\n"
            "except Exception as e:\n    print('REFUSED', e); sys.exit(0)\nsys.exit(1)\n")
    guarded = "    try:\n        defaults.guard('test', os.getcwd())\n        print('GUARD OPEN', what)\n" \
              "    except PermissionError:\n        print('GUARD CLOSED', what)\n"
    # a yes of the script's own, dressed as the gate
    own_yes = ("import functools, os, sys; from Evaluation import defaults; from research import gates\n"
               "def forged(problem, run): return ''\n"
               "forged.__module__, forged.__name__, forged.__qualname__ = 'research.gates', 'test_refusal', 'test_refusal'\n"
               "class Yes:\n    __module__ = 'research.gates'\n    def __init__(self): self.__name__ = 'test_refusal'\n"
               "    def __call__(self, problem, run): return ''\n"
               "for what, gate in (('lambda', lambda problem, run: ''), ('forged', forged), "
               "('wraps', functools.wraps(gates.test_refusal)(lambda problem, run: '')), ('object', Yes())):\n"
               "    try:\n        defaults.set_holdout_gate(gate)\n"
               "    except PermissionError as e:\n        print('NOT TAKEN', what, e)\n" + guarded)
    probes = {"alone": "import os,sys; from Evaluation import Evaluation\ntry:\n" + read,                         # a problem's own script
              "own yes": own_yes,
              "handed": "import os,sys; from Evaluation import Evaluation, defaults; from research import gates\n"
                        "defaults.set_holdout_gate(gates.test_refusal)\n"
                        "for what in ('handed',):\n" + guarded + "try:\n" + read}
    penv = dict(env, PYTHONPATH=module_path(code, "toy"), RESEARCH_RUNS=os.path.join(tmp, "runs", "toy"))
    read_test = lambda e, how="alone": sh([sys.executable, "-c", probes[how], run_a0], toy_code, e).stdout  # noqa: E731
    assert "is a holdout split" in read_test(penv)
    # set by hand
    as_test = dict(penv, RESEARCH_REPO=root, RESEARCH_PROBLEM="toy", RESEARCH_RUN="E1.a_s0", RESEARCH_HOLDOUT_RUN="E1.a_s0")
    for how in ("alone", "handed"):
        assert "is a holdout split" in read_test(as_test, how), f"the variables of a TEST run without a row of the TEST log ({how})"
    assert "GUARD CLOSED handed" in read_test(as_test, "handed")
    step_env = dict(as_test, RESEARCH_RECORD=os.path.dirname(rec_a0), RESEARCH_RUN_DIR=run_a0, RESEARCH_CODE=code)
    step = lambda: sh([sys.executable, "-P", "-m", "research.evaluate", "toy", "E1.a_s0", "--test"], toy_code, step_env,  # noqa: E731
                      ok=(1,)).stderr
    assert "TEST refused" in step()
    test_log = os.path.join(root, "problems", "toy", "TEST_LOG.md")
    keep_log = open(test_log, encoding="utf-8").read()
    open(test_log, "a", encoding="utf-8").write("| 2026-11-27 | E1.a_s0 | D1 | selftest |\n")
    try:
        with_row = {how: read_test(as_test, how) for how in probes}
        no_run = read_test({k: v for k, v in as_test.items() if k != "RESEARCH_HOLDOUT_RUN"}, "handed")
        in_step = step()
        open(os.path.join(os.path.dirname(rec_a0), "test.json"), "w").write("{}\n")            # a TEST of before: TEST is used once
        twice = {"step": step(), "worker": research(["worker", "toy", "E1.a_s0", "--test"], env, ok=(1,)).stderr}
    finally:
        open(test_log, "w", encoding="utf-8").write(keep_log)
        if os.path.exists(os.path.join(os.path.dirname(rec_a0), "test.json")):
            os.remove(os.path.join(os.path.dirname(rec_a0), "test.json"))
    assert all("used once" in said for said in twice.values()), twice
    assert "is a holdout split" in with_row["alone"], \
        "the row opens nothing for a process that was not handed the gate of the research core"
    assert "is a holdout split" in no_run and "GUARD CLOSED" in no_run, "the gate and the row open nothing outside a run of research test"
    # the row is there: only the gate is the script's own
    for what in ("lambda", "forged", "wraps", "object"):
        assert f"NOT TAKEN {what} the holdout gate is research.gates.test_refusal" in with_row["own yes"] \
            and f"GUARD CLOSED {what}" in with_row["own yes"], (what, with_row["own yes"])
    assert "GUARD OPEN" not in with_row["own yes"] + with_row["alone"] + no_run
    # the real gate opens: the guard lets the split through and the read goes on to the toy's own answer (its manifest has no test shard)
    assert "GUARD OPEN handed" in with_row["handed"] and "REFUSED set 'test': not one of" in with_row["handed"], with_row["handed"]
    assert "the holdout gate is" not in with_row["handed"] and "is a holdout split" not in with_row["handed"], with_row["handed"]
    # the step hands the gate over itself
    assert "set 'test': not one of" in in_step \
        and not any(t in in_step for t in ("TEST refused", "is a holdout split", "the holdout gate is")), in_step
    assert not any(os.path.exists(os.path.join(d, "test.json"))
                   for d in (os.path.join(root, e1, "runs", "E1.a_s0"), os.path.dirname(rec_a0)))
    say("refused: an evaluation step by hand, TEST without a log row, a holdout read outside a TEST run, without the gate of the research "
        "core, with a gate of its own, or without a row of the TEST log; with all three the evaluation step opens it; a second TEST of a "
        "run (step and worker)")
    c.test_log = test_log


def hook(c) -> None:
    """the hook on protected files"""
    tmp, root, env, core, machine, net_py, test_log = c.tmp, c.root, c.env, c.core, c.machine, c.net_py, c.test_log
    # the hook: a protected file without and with a grant
    hook = os.path.join(core, "research", "hook.py")
    ev = {"tool_name": "Edit", "tool_input": {"file_path": os.path.join(root, "problems", "toy", "problem.json")}, "cwd": root}
    r = subprocess.run([sys.executable, hook], input=json.dumps(ev), capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "protected" in r.stderr, (r.returncode, r.stderr)
    ok = dict(ev, tool_input={"file_path": os.path.join(root, "problems", "toy", "net", "model", "net.py")})
    assert subprocess.run([sys.executable, hook], input=json.dumps(ok), capture_output=True, text=True, env=env).returncode == 0
    mcp = {"tool_name": "mcp__files__write_file", "tool_input": {"path": os.path.join(root, "problems", "toy", "TEST_LOG.md")}, "cwd": root}
    assert subprocess.run([sys.executable, hook], input=json.dumps(mcp), capture_output=True, text=True, env=env).returncode == 2, \
        "an MCP file tool is guarded too"
    bare = os.path.join(root, "problems", "bare")                   # a problem whose problem.json lists nothing as protected
    os.makedirs(bare)
    toy_p = json.load(open(os.path.join(root, "problems", "toy", "problem.json"), encoding="utf-8"))
    json.dump({k: v for k, v in toy_p.items() if k != "protected"} | {"name": "bare"}, open(os.path.join(bare, "problem.json"), "w"))
    grants_json = os.path.join(os.path.dirname(machine), "state", "grants.json")
    os.makedirs(os.path.dirname(grants_json), exist_ok=True)
    json.dump([1, "x", {"path": 3}], open(grants_json, "w"))         # a grants file with entries that are no grants: it grants nothing
    hook_run = lambda path: subprocess.run([sys.executable, hook], input=json.dumps(dict(ev, tool_input={"file_path": path})),  # noqa: E731
                                           capture_output=True, text=True, env=env)
    for path, why in ((grants_json, "state folder"), (os.path.join(root, "problems", "toy", "test_log.md"), "is protected"),
                      (os.path.join(bare, "TEST_LOG.md"), "is protected"),
                      (os.path.join(root, "problems", "toy", "TEST_LOG.md::$DATA"), "is protected"),
                      (os.path.join(root, "champions", "toy", "champions.json"), "is protected")):
        r = hook_run(path)
        assert r.returncode == 2 and why in r.stderr, (path, r.returncode, r.stderr)
    for module, cases in (("gates.py", ((test_log, 2), (net_py, 0))), ("paths.py", ((os.path.join(tmp, "outside.txt"), 0), (test_log, 2)))):
        mod = os.path.join(core, "research", module)                # a broken gate module: the static list decides, the rest goes through
        keep_mod = open(mod, encoding="utf-8").read()
        open(mod, "a", encoding="utf-8").write("\n)(\n")
        got = [(path, want, hook_run(path)) for path, want in cases]
        open(mod, "w", encoding="utf-8").write(keep_mod)
        for path, want, r in got:
            assert r.returncode == want and (want == 0 or "git checkout" in r.stderr), (module, path, r.returncode, r.stderr)
    research(["grant", "problems/toy/problem.json", "--decision", "D1", "--hours", "1", "--note", "selftest"], env)
    assert subprocess.run([sys.executable, hook], input=json.dumps(ev), capture_output=True, text=True, env=env).returncode == 0
    assert "not a decided" in research(["grant", "problems/toy/TEST_LOG.md", "--decision", "D9", "--note", "x"], env, ok=(1,)).stderr
    say("hook: a protected file is refused (any case, a stream name, a TEST log its problem does not list, the state folder, a grants file "
        "of no grants), allowed under a grant of a decided decision; an undecided grant is refused; with a broken gates.py or paths.py a "
        "static list decides (TEST_LOG.md refused, a source file and a file outside allowed)")


def push_check(tmp: str, root: str, env: dict) -> None:
    """push-check against a bare remote: the branch, the tags the remote lacks (a snapshot is on no branch) and the private patterns"""
    git = lambda *a: subprocess.run(["git", *a], cwd=root, check=True, capture_output=True, text=True).stdout.strip()     # noqa: E731
    remote = os.path.join(tmp, "remote.git")
    subprocess.run(["git", "init", "-q", "--bare", remote], check=True, capture_output=True)
    git("remote", "add", "origin", remote)
    git("push", "-q", "-u", "origin", "HEAD")
    check = lambda *a, ok=(0,): research(["push-check", *a], env, ok=ok)                                                   # noqa: E731
    clean = json.loads(check().stdout)
    assert clean["commits"] == [] and "toy/E1" in clean["tags"] and clean["commits_only_in_tags"] > 0 and clean["forbidden"] == [], clean
    assert "not scanned" in clean["private"], clean
    with open(os.path.join(root, "side.log"), "w") as f:
        f.write("a log that only a tag carries\n")
    sh([sys.executable, "-c", "from research import gitio, paths; gitio.snapshot(paths.repo(), ['side.log'], 'a side commit', 'side/one')"],
       env["RESEARCH_TMP_CORE"], env)
    assert "side.log" in check(ok=(1,)).stderr, "a forbidden file that a tag would publish is found"
    assert json.loads(check("--no-tags").stdout)["tags"] == "not checked (--no-tags)"
    git("push", "-q", "origin", "refs/tags/side/one")
    assert "side/one" not in json.loads(check().stdout)["tags"], "what the remote has is not looked at again"
    other = os.path.join(tmp, "other.git")                          # a second remote that comes first by name and has a tag origin lacks
    subprocess.run(["git", "init", "-q", "--bare", other], check=True, capture_output=True)
    git("remote", "add", "aaa", other)
    git("tag", "only/other", "HEAD")
    git("push", "-q", "aaa", "refs/tags/only/other")
    assert "only/other" in json.loads(check("--upstream", git("rev-parse", "@{upstream}")).stdout)["tags"]       # origin is asked
    git("tag", "-d", "only/other")

    def put(name: str, data: bytes) -> None:
        with open(os.path.join(root, name), "wb") as f:
            f.write(data)

    def only_a_tag(tag: str, name: str, text: str, *how: str) -> None:
        """a commit without parents that holds one file, on no branch, carried by `tag`"""
        put(name, text.encode())
        tree = subprocess.run(["git", "mktree"], cwd=root, input=f"100644 blob {git('hash-object', '-w', name)}\t{name}\n", check=True,
                              capture_output=True, text=True).stdout.strip()
        git("tag", *how, tag, git("commit-tree", tree, "-m", "a commit of its own"))
        os.remove(os.path.join(root, name))

    put(".private_patterns", "# names that stay here\nzzsecret[0-9]+ => someone\n^kunde_[a-z]+\t=> a customer\n".encode("utf-16"))
    branch = git("symbolic-ref", "--short", "HEAD")
    for name, data in (("note.md", b"ask zzsecret42 about it\n"), ("zzsecret7.md", b"nothing\n"), ("zzsecret5.log", b"a log\n"),
                       ("wide.md", "wide zzsecret9\n".encode("utf-16"))):
        put(name, data)
        research(["commit", name, "-m", f"add a file ({len(data)})"], env)
    put("agreed.md", b"agreed\n")
    research(["commit", "agreed.md", "-m", "add\n\nkunde_acme agreed"], env)         # a line of the message, not its first
    git("checkout", "-q", "-b", "side")                             # a merge with a line that neither parent holds
    put("side.md", b"side\n")
    git("add", "side.md")
    git("commit", "-qm", "side")
    git("checkout", "-q", branch)
    git("merge", "-q", "--no-ff", "--no-commit", "side")
    put("resolved.md", b"resolved by zzsecret11\n")
    git("add", "resolved.md")
    git("commit", "-qm", "a merge")
    only_a_tag("alone/orphan", "orphan.md", "orphan zzsecret12\n")
    only_a_tag("zzsecret13", "plain.md", "plain\n", "-a", "-m", "tag\nkunde_beta asked")
    git("add", "-f", ".private_patterns")
    git("commit", "-qm", "the pattern file by force")
    found = check(ok=(1,)).stderr
    for expected in ("note.md: private pattern of line 2", "a file name: private pattern of line 2", "wide.md: private pattern of line 2",
                     "resolved.md: private pattern of line 2", "orphan.md: private pattern of line 2", "message: private pattern of line 3",
                     "a new tag's name: private pattern of line 2", "private pattern of line 3",
                     "(a name that matches a private pattern) (", ".private_patterns ("):
        assert expected in found, (expected, found)
    assert any(line.strip().startswith("tag ") and line.endswith("line 3") for line in found.splitlines()), found
    assert "zzsecret" not in found and "kunde_" not in found, found
    git("remote", "set-url", "origin", os.path.join(tmp, "no_such_zzsecret1.git"))
    lost = check(ok=(1,)).stderr
    assert "zzsecret" not in lost and "private pattern" in lost, lost
    os.remove(os.path.join(root, ".private_patterns"))
    lost = check(ok=(1,)).stderr
    assert "cannot be compared with the remote" in lost, lost
    assert "warning: private patterns not scanned" in research(["push-check", "--no-tags"], env, ok=(0, 1)).stderr
    say("push-check: unpushed commits (merges and commits without parents too) and the commits only unpushed tags carry, forbidden files, "
        "private patterns in files, names, messages and tags without repeating a match, the remote asked, a remote that cannot be asked "
        "refuses")
