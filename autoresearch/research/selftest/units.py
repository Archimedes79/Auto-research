"""known answers of the core's parts, in this process (seconds)"""
from __future__ import annotations

import ast
import contextlib
import glob
import io
import json
import os
import shutil
import subprocess
import sys
import types
from typing import Dict, List, Tuple

from research.selftest.common import CORE, REPO, ended, expect_error, say, write_card


def champion_recipe() -> None:
    """what an adoption writes into the base config, and what counts as a difference between the base config and a champion's recipe"""
    from research import champions
    named = ("head.run",)                                                # a bare run name: only the base config says that it takes weights
    base = {"_about": "x", "_weights_from": list(named), "name": "n", "seed": 0, "out_root": "{runs}", "gpu_mb": {"train": 1}, "from": "",
            "layers": 2, "extra": None, "head": {"width": 8, "run": None, "snap": "off", "workers": 4}, "pre": {"enabled": 0, "steps": 5}}
    ran = dict(base, name="E1.a_s1", seed=1, gpu_mb={"train": 9}, **{"from": "runs/e1_s{seed}"})     # the run: its name, memory, imports
    ran["head"] = {"width": 8, "run": "e2_c_s{seed}", "snap": "off", "workers": 2}
    diff = lambda config, other: champions.recipe_differences(config, other, "the champion", named)            # noqa: E731
    assert diff(base, ran) == [], diff(base, ran)
    off = dict(base, new=0, more={"a": None, "b": []}, later={"enabled": 0, "steps": 7}, pre={"enabled": 0, "steps": 9})
    assert diff(off, ran) == [], ("a new option that is off, and a section that is switched off, change nothing", diff(off, ran))
    differ = diff(dict(base, layers=3, new="on", head={"width": 8, "run": None}, pre={"enabled": 1, "steps": 5}), ran)
    assert [d.split(":")[0] for d in differ] == ["head.snap", "layers", "new", "pre.enabled"], differ
    assert champions.recipe_differences(base, ran) != [], "a bare run name that no list names is a difference"
    assert diff(dict(base, **{"from": "runs/mine"}), base), "an import written into the base config is a difference"
    assert diff(dict(base, head=dict(base["head"], run="e9_s0")), base), "a named import written into the base config is a difference"
    assert diff({k: v for k, v in base.items() if k != "layers"}, ran), "a setting the champion has is gone"
    arm = {"set": {"layers": 3, "from": "runs/e1_s{seed}", "head": {"run": "e2_c_s{seed}", "width": 12}}}
    expect_error(champions.adopted_settings, "takes weights from a run (from, head.run)", arm, base, None)
    assert champions.adopted_settings(arm, base, "{}")[0] == {"layers": 3, "head": {"width": 12}}
    assert champions.adopted_settings(arm, base, '{"head": {"snap": "map"}}')[0] == {"layers": 3, "head": {"width": 12, "snap": "map"}}
    assert champions.adopted_settings({"set": {"layers": 4, "head": {"run": None}}}, base, None) \
        == ({"layers": 4, "head": {"run": None}}, {})
    for text, why in (("{", "not json"), ("[1]", "an object"), ('{"layer": 3}', "layer"), ('{"seed": 3}', "seed"),
                      ('{"_weights_from": []}', "_weights_from"), ('{"from": "runs/x"}', "takes weights"),
                      ('{"head": {"run": "e9_s0"}}', "takes weights")):
        expect_error(champions.adopted_settings, why, arm, base, text)
    say("champion recipe: an import (by its value, or named by the base config) is never written, an arm with one needs --recipe; "
        "differences between base config and recipe")


def parts(tmp: str) -> None:
    from research import gates, hook, judge, spec, worker
    from research.paths import child_env, machine_file, parse_run, run_id, runs_root
    p = json.load(open(os.path.join(REPO, "problems", "toy", "problem.json"), encoding="utf-8"))
    assert spec.problem_errors(p, "toy") == []
    bad = dict(p, scroe=1)
    assert any("unknown key 'scroe'" in e for e in spec.problem_errors(bad, "toy"))
    stage = lambda d: dict(p, steps=dict(p["steps"], stage={"run": ["{python}", "x.py"], "dir": d}))      # noqa: E731
    assert spec.problem_errors(stage("stage1"), "toy") == [] and any("subfolder" in e for e in spec.problem_errors(stage("../x"), "toy"))
    tests = lambda *t: spec.problem_errors(dict(p, tests=list(t)), "toy")                                           # noqa: E731
    assert tests("toy.tests.test_toy --quick", "tests/test_toy.py") == [], \
        "a test is a module of the problem, or a script of one that is no package yet"
    assert len(tests("tests.test_toy", "toys.tests.test_toy", "../x.py", 3)) == 4
    assert any("unknown key 'pythonpath'" in e for e in spec.problem_errors(dict(p, pythonpath=["net"]), "toy")), \
        "a package needs no search path"
    # directions: a guard has none of its own; score.better must be what the metric says of the score
    assert any("no 'better'" in e
               for e in spec.problem_errors(dict(p, guards=[{"metric": "seg.recall", "better": "low", "max_drop": 0.1}]), "toy"))
    assert spec.direction_error(p, {"seg.iou": "high"}) == "" and "better when low" in spec.direction_error(p, {"seg.iou": "low"})
    assert "unknown" in spec.direction_error(p, {})
    base = json.load(open(os.path.join(REPO, "problems", "toy", "training", "configs", "base.json"), encoding="utf-8"))
    card = {"id": "E1", "title": "t", "question": "q", "hypothesis": "h", "prediction": 0.02, "control": "c", "seeds": [0, 1],
            "arms": {"c": {"set": {"width": 4}}, "a": {"set": {"widht": 8}}}}
    errs = spec.card_errors(card, p, base)
    assert any("'widht' is not a setting" in e for e in errs) and len(errs) == 1, errs
    assert any("holdout" in e for e in spec.card_errors(dict(card, split="test", arms={"c": {}, "a": {}}), p, base))
    assert any("control" in e for e in spec.card_errors(dict(card, control="x", arms={"c": {}, "a": {}}), p, base))
    measure = {**{k: v for k, v in card.items() if k not in ("control", "prediction")}, "kind": "measure", "arms": {"m": {}}}
    assert spec.card_errors(measure, p, base) == []
    written = dict(card, hypothesis=spec.PLACEHOLDERS["hypothesis"], arms={"c": {"set": {"width": 4}}, "a": {"set": {"width": 8}}})
    assert spec.card_errors(written, p, base) == ["card: 'hypothesis' is still the template's text"], spec.card_errors(written, p, base)
    same = dict(card, arms={"c": {}, "a": {"set": {"width": base["width"]}}})
    assert any("same settings as the control" in e for e in spec.card_errors(same, p, base))
    template = open(os.path.join(CORE, "templates", "experiment.md"), encoding="utf-8").read()
    assert all(v in template for v in spec.PLACEHOLDERS.values()), "the placeholders are the template's texts"
    cfg = spec.compose(base, {"arms": {"a": {"set": {"width": 12}}}}, "a", 1, "E1.a_s1")
    assert cfg["width"] == 12 and cfg["seed"] == 1 and cfg["name"] == "E1.a_s1" and cfg["out_root"] == "{runs}"
    assert any("'needs'" in e for e in spec.card_errors(dict(card, arms={"c": {}, "a": {"needs": {"x": "E3.b"}}}), p, base)), \
        "an arm key that is gone is refused"
    champion_recipe()
    assert parse_run(run_id("E12", "b2", 3)) == ("E12", "b2", 3)
    expect_error(run_id, "an arm is", "E1", "B", 0)
    # the standard rule
    assert judge.standard(0.05, 0.02, 0.08, 0.01)[0] == "KEEP"
    assert judge.standard(0.005, 0.001, 0.009, 0.01)[0] == "TIE"
    assert judge.standard(-0.05, -0.08, -0.02, 0.01)[0] == "CUT"
    assert judge.standard(-0.002, -0.005, -0.0001, 0.01)[0] == "TIE"           # significant but inside the band: a tie
    assert judge.standard(0.05, -0.01, 0.1, 0.01)[0] == "INCONCLUSIVE"
    assert judge.standard(float("nan"), 0.0, 0.1, 0.01)[0] == "INCONCLUSIVE"
    # a KEEP needs two seeds that agree; no other verdict is touched
    assert judge.seed_check("KEEP", "r", {"0": 0.03, "1": 0.02}) == ("KEEP", "r")
    assert judge.seed_check("KEEP", "r", {"0": 0.03})[0] == "INCONCLUSIVE" and "one seed" in judge.seed_check("KEEP", "r", {"0": 0.03})[1]
    assert judge.seed_check("KEEP", "r", {"0": 0.03, "1": -0.01})[0] == "INCONCLUSIVE" \
        and "disagree" in judge.seed_check("KEEP", "r", {"0": 0.03, "1": 0.0})[1]
    assert all(judge.seed_check(v, "r", {"0": -0.03}) == (v, "r") for v in ("CUT", "TIE", "INCONCLUSIVE"))
    # lower is better: a variant 0.05 lower than the control is a gain of +0.05; guards in both directions, an undefined number breaks its
    # guard
    assert judge.gain_interval({"diff": -0.05, "lo": -0.08, "hi": -0.02}, -1.0) == (0.05, 0.02, 0.08)
    assert judge.standard(*judge.gain_interval({"diff": -0.05, "lo": -0.08, "hi": -0.02}, -1.0), 0.01)[0] == "KEEP"
    nums = {"m.up": {"control": 0.80, "variant": 0.78, "better": "high"}, "m.down": {"control": 10.0, "variant": 11.5, "better": "low"},
            "m.nan": {"control": 0.5, "variant": float("nan"), "better": "high"}}
    assert judge.guards_broken([{"metric": "m.up", "max_drop": 0.01}], nums) \
        and not judge.guards_broken([{"metric": "m.up", "max_drop": 0.05}], nums)
    assert judge.guards_broken([{"metric": "m.down", "max_drop": 1.0}], nums) \
        and not judge.guards_broken([{"metric": "m.down", "max_drop": 2.0}], nums)
    assert judge.guards_broken([{"metric": "m.nan", "min": 0.0}], nums)
    # the control: an undefined seed fails the floor and the spread
    assert judge.control_problems({"0": 0.50, "1": 0.52}, 0.3, 0.05, 1.0, "s") == []
    assert len(judge.control_problems({"0": float("nan"), "1": 0.5}, 0.3, 0.05, 1.0, "s")) == 2
    assert judge.control_problems({"0": 0.5, "1": 0.6}, None, 0.05, 1.0, "s") and judge.control_problems({"0": 0.2}, 0.3, None, 1.0, "s")
    # the rule as the snapshot holds it: a docstring, a comment or a blank line change nothing, an operator or a constant does; only the
    # names of RULE count; every name of RULE and RULE_SPEC is defined
    rule = 'BOOT = 2000  # draws\n\n\ndef standard(g, e):\n    """why"""\n\n    return g < e\n\n\ndef other():\n    return 1\n'
    reworded = rule.replace('"""why"""', '"""because"""').replace("g < e", "g < e  # band").replace("return 1", "return 2") \
        .replace("\n\n    return", "\n    return")
    assert judge.rule_of(rule, "") == judge.rule_of(reworded, "") and sorted(judge.rule_of(rule, "")) == ["judge.BOOT", "judge.standard"]
    assert judge.rule_of(rule, "") != judge.rule_of(rule.replace("g < e", "g <= e"), "") != judge.rule_of(rule.replace("2000", "300"), "")
    assert len(judge.rule_of(*judge._texts())) == len(judge.RULE) + len(spec.RULE_SPEC), "every name of the rule is defined"
    # a snapshot from before `decide` holds another rule: judged by hand only
    old = 'def judge(x):\n    return standard(x)\n\n\ndef standard(x):\n    return x\n'
    real_texts = judge._texts
    try:
        judge._texts = lambda commit=None: (old, "") if commit else real_texts()
        assert "judge.decide" in judge.rule_changes("snap") and "judge.standard" in judge.rule_changes("snap")
    finally:
        judge._texts = real_texts
    # the engine's files that shape a number: every .py of Evaluation outside tests/ is named on one side; only those of ENGINE move the
    # hash
    from research import evaluate
    engine = shutil.copytree(os.path.join(CORE, "Evaluation"), os.path.join(tmp, "engine"),
                             ignore=shutil.ignore_patterns("__pycache__", "tests"))
    found = {os.path.relpath(os.path.join(d, f), engine).replace(os.sep, "/")
             for d, _, fs in os.walk(engine) for f in fs if f.endswith(".py")}
    assert not set(evaluate.ENGINE) & set(evaluate.NOT_ENGINE) and found == set(evaluate.ENGINE) | set(evaluate.NOT_ENGINE), \
        f"name every engine file in evaluate.ENGINE (shapes a number) or NOT_ENGINE: " \
        f"{sorted(found ^ (set(evaluate.ENGINE) | set(evaluate.NOT_ENGINE)))}"
    first = evaluate.engine_hash(engine)
    open(os.path.join(engine, "selftest.py"), "a").write("# an edit of a test\n")
    assert evaluate.engine_hash(engine) == first
    open(os.path.join(engine, "stats.py"), "a").write("# an edit of a file that shapes a number\n")
    assert evaluate.engine_hash(engine) != first
    # kill rules on a growing log: every row from after_step on (a later row fires), NaN fires, rows that are no step rows are skipped
    log = os.path.join(tmp, "log.jsonl")
    k = worker.Kill([{"metric": "total", "after_step": 5, "above": 0.5}], log)
    rows = [{"step": 2, "total": 0.9}, {"step": 10, "total": 0.1}, [1, 2], {"step": 15, "total": "n/a"}, {"step": "x", "total": 0.9}]
    with open(log, "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows) + '{"step": 20, "tot')
    assert k.fired() == ""
    with open(log, "a") as f:
        f.write('al": 0.7}\n')
    assert "= 0.7 at step 20 is above 0.5" in k.fired()
    with open(log, "w") as f:
        f.write(json.dumps({"step": 1, "total": 0.0}) + "\n" + json.dumps({"step": 2, "total": float("nan")}) + "\n")
    assert "not a number at step 2" in worker.Kill([{"metric": "total", "after_step": 0, "below": -1.0}], log).fired()
    # decisions and the TEST log
    root = os.path.join(tmp, "repo_g")
    os.makedirs(os.path.join(root, "problems", "x"))
    json.dump(p | {"name": "x", "tests": ["hang.py"]}, open(os.path.join(root, "problems", "x", "problem.json"), "w"))
    open(os.path.join(root, "DECISIONS.md"), "w").write("# D\n## Decided\n| date | decision |\n|---|---|\n| 2026-11-27 | D7: ok |\n\n"
                                                        "## Open\n| D8 | asked |\n")
    assert gates.decided("x", root) == {"D7"} and gates.decided_rows("x", root)["D7"] == "| 2026-11-27 | D7: ok |"
    log_path = os.path.join(root, "problems", "x", "TEST_LOG.md")
    open(log_path, "w").write("# TEST\n## Runs\n| date | run | decision | note |\n|---|---|---|---|\n"
                              "| 2026-11-27 | E1.a_s0 | D8 | asked |\n| 2026-11-27 | E1.c_s0 | D7 | once |\n")
    assert "not a decided" in gates.test_refusal("x", "E1.a_s0", root)
    assert gates.test_refusal("x", "E1.c_s0", root) == ""
    assert "not named" in gates.test_refusal("x", "E1.b_s0", root)
    assert gates.is_protected("problems/x/problem.json", root) and gates.is_protected("problems/x/evaluation/adapter.py", root)
    assert gates.is_protected("champions/x/E1.a/network.json", root) and not gates.is_protected("problems/x/net/model/net.py", root)
    os.makedirs(os.path.join(root, "problems", "y"))                  # a problem whose list does not name its TEST log
    json.dump({k: v for k, v in p.items() if k != "protected"} | {"name": "y"},
              open(os.path.join(root, "problems", "y", "problem.json"), "w"))
    assert gates.is_protected("problems/y/TEST_LOG.md", root) and gates.is_protected("problems/x/test_log.md", root)
    assert gates.is_protected("autoresearch/Evaluation/defaults.py", root) and not gates.is_protected("problems/x/DECISIONS.md", root)
    if os.name != "nt":
        assert hook.to_local("\\\\wsl.localhost\\Ubuntu\\home\\u\\.research\\state\\grants.json") == "/home/u/.research/state/grants.json"
    assert hook.strip_stream("C:\\x\\TEST_LOG.md::$DATA") == "C:/x/TEST_LOG.md" and hook.strip_stream("a/TEST_LOG.md:s") == "a/TEST_LOG.md"
    assert hook.strip_stream("C:/x/y.md") == "C:/x/y.md"
    assert {pat.lower() for pat in gates.ROOT_PROTECTED} <= set(hook.STATIC_PROTECTED), \
        "the hook's static list (a broken gate module) covers the root list"
    # a step's environment: nothing of the caller's trees, the machine file and its own values; the rest (PATH) kept
    saved = dict(os.environ)
    try:
        os.environ.update(AR_PROJECT="/elsewhere", RESEARCH_EVAL_OUT="/elsewhere", RESEARCH_RUN="E9.z_s0", GIT_DIR="/elsewhere/.git")
        e = child_env(RESEARCH_RUN="E1.a_s0")
        assert not {"AR_PROJECT", "RESEARCH_EVAL_OUT", "GIT_DIR"} & set(e) and e["RESEARCH_RUN"] == "E1.a_s0" \
            and e["RESEARCH_MACHINE"] == machine_file()
        assert e.get("PATH") == os.environ.get("PATH")
        # clean: a card names runs by from and by a {runs}/<run> path in its settings
        from research import upkeep
        machine_p = os.path.join(tmp, "machine_p", "machine.json")
        os.makedirs(os.path.dirname(machine_p))
        json.dump({"data": os.path.join(tmp, "data_p"), "runs": os.path.join(tmp, "runs_p"), "python": {"gcar": sys.executable},
                   "gpu_slots": 0}, open(machine_p, "w"))
        os.environ.update(RESEARCH_REPO=root, RESEARCH_MACHINE=machine_p)
        os.makedirs(os.path.join(root, "problems", "x", "experiments", "E001_a"))
        write_card(os.path.join(root, "problems", "x", "experiments"), "E001_a",
                   {"id": "E1", "title": "t", "arms": {"r": {"from": "E2.c"}, "w": {"set": {"init": "{runs}/E3.b_s1"}}}})
        refs = upkeep.referenced("x")
        assert "names E3.b_s1" in upkeep.why_kept("x", "E3.b_s1", [], refs) \
            and "names E2.c" in upkeep.why_kept("x", "E2.c_s0", [], refs), refs
        assert upkeep.kept_runs("x") == [], "nothing registered yet: nothing kept, no refusal"
        from research import index
        assert index.current("x"), "no run recorded yet: no ledger needed"
        os.makedirs(os.path.join(root, "champions", "x", "E1.a"))
        open(os.path.join(root, "champions", "x", "E1.a", "network.json"), "w").write("{}")
        expect_error(upkeep.kept_runs, "cannot be read", "x")                       # a network without champions.json
        from research import cli
        assert cli._grant_path("problems/x/problem.json") == "problems/x/problem.json" and cli._grant_path("champions") == "champions/"
        assert cli._grant_path(os.path.join(root, "problems", "x", "TEST_LOG.md")) == "problems/x/TEST_LOG.md"
        expect_error(cli._grant_path, "not a path inside", "../elsewhere.md")
        # machine check: a root that is missing fails, an interpreter that starts passes
        ready = {r["what"]: r["state"] for r in cli.machine_check()}
        assert ready["machine file"] == "ok" and ready["python gcar"] != "FAIL" and ready["fence"] in ("ok", "warn") \
            and ready["data root"] == ready["runs root"] == "FAIL", ready
        with contextlib.redirect_stderr(io.StringIO()) as said:
            assert cli.main(["machine", "check"]) == 1 and "data root" in said.getvalue(), "a FAIL is exit 1"
        # GPU memory as slots: a step with `gpu_mb` takes that memory as slots of its GPU and goes once it is also free now; a stop
        # request ends the wait; a machine whose nvidia-smi cannot be asked gates nothing
        quiet, never = (lambda text="": None), (lambda: True)                                                       # noqa: E731
        real_beat = worker.BEAT_S
        try:
            worker.BEAT_S = 0
            seen = [2000, 2000, 9000]
            gpu = lambda: {"0": ((seen.pop(0) if seen else 9000), 12288)}                                          # noqa: E731
            with worker.gpu_memory(6000, {}, quiet, free=gpu) as got:
                assert got == 9000 and not seen, "it waits until the memory is free now"
            # it fails, it does not wait for ever
            expect_error(lambda: worker.gpu_memory(20000, {}, quiet, free=gpu).__enter__(), "its GPU has 12288 MiB")
            with worker.gpu_memory(6000, {}, quiet, free=dict) as got:
                assert got is None, "nvidia-smi cannot be asked: no wait"
            assert worker.memory_units(7000, 12288) == (14, 20) and worker.memory_units(12000, 12288) == (20, 20)
            # what a running step holds counts for the next one although it looks free (a training grows after its start)
            looks_free = lambda: {"0": (11000, 12288)}                                                             # noqa: E731
            with worker.gpu_memory(7000, {}, quiet, free=looks_free):
                with worker.gpu_memory(3000, {}, quiet, free=looks_free) as got:
                    assert got == 11000, "3000 beside 7000 of 12288 fit"
                try:
                    with worker.gpu_memory(5000, {}, quiet, never, free=looks_free):
                        raise AssertionError("5000 beside 7000 of 12288 must wait, whatever looks free")
                except worker.Stopped:
                    pass
                try:                                                                    # one look: NotFree, no wait
                    with worker.gpu_memory(5000, {}, quiet, free=looks_free, wait=False):
                        raise AssertionError("5000 beside 7000 of 12288 given at one look")
                except worker.NotFree as e:
                    assert "memory slots are held" in str(e), e
            with worker.gpu_memory(7000, {}, quiet, free=looks_free), worker.gpu_memory(3000, {}, quiet, free=looks_free):
                pass                                                                    # what the earlier holders held is free again
            # a step that waits for memory gives its GPU slot back while it waits (two 8100 MiB steps on 12 GB held both slots before)
            looks, slot_free = [], []

            @contextlib.contextmanager
            def short(need, env, beat, stopped=None, free=None, wait=True):
                looks.append(wait)
                if len(looks) < 3:
                    raise worker.NotFree("test: not yet")
                yield 4000

            def beat(text=""):
                if text.startswith("waiting for test"):
                    got_ = worker.take([worker.slot_path(0)], 1)
                    slot_free.append(got_ is not None)
                    for _, fd_ in got_ or []:
                        os.close(fd_)
            fake = types.SimpleNamespace(p={"steps": {"train": {"run": ["x"], "gpus": 1, "gpu_mb": 6000}}}, m={"gpu_slots": 1}, cfg={},
                                         code="", cfg_path="", out=tmp, rid="E1.a_s0", beat=beat, stop_requested=lambda: False,
                                         command=lambda *a: ["x"], execute=lambda *a, **k: {"status": "ok"})
            real_memory, worker.gpu_memory = worker.gpu_memory, short
            try:
                res = worker.Worker.run_step(fake, "train", [])
            finally:
                worker.gpu_memory = real_memory
            assert res["status"] == "ok" and res["gpu_need_mb"] == 6000 and res["gpu_free_mb"] == 4000, res
            assert looks == [False] * 3 and slot_free == [True, True], (looks, slot_free)
            with worker.gpu_memory(12000, {}, quiet, free=lambda: {"0": (12288, 12288)}):
                pass                                                                    # a step alone may take the whole GPU
            try:
                with worker.gpu_memory(3000, {}, quiet, never, free=lambda: {"0": (1000, 12288)}):
                    raise AssertionError("a job outside the system holds the memory: wait")
            except worker.Stopped:
                pass
            # a step pinned to its GPU takes slots there only; a step whose GPU is not certain takes them on every GPU
            two = lambda: {"0": (11000, 12288), "1": (11000, 12288)}                                              # noqa: E731
            on = lambda d: {"CUDA_VISIBLE_DEVICES": d, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}                          # noqa: E731
            with worker.gpu_memory(9000, on("1"), quiet, free=two):
                with worker.gpu_memory(9000, on("0"), quiet, free=two):
                    pass
                try:
                    with worker.gpu_memory(3000, {}, quiet, never, free=two):
                        raise AssertionError("a step whose GPU is not certain needs the memory on every GPU")
                except worker.Stopped:
                    pass
            # a lock ends with its process: what a killed worker held is free again
            hold = "import fcntl, os, sys, time\nfd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT)\nfcntl.flock(fd, fcntl.LOCK_EX)\n" \
                   "print('held', flush=True)\ntime.sleep(60)\n"
            holder = subprocess.Popen([sys.executable, "-c", hold, worker.memory_path("0", 0)], stdout=subprocess.PIPE, text=True)
            assert holder.stdout.readline().strip() == "held" and worker.take([worker.memory_path("0", 0)], 1) is None
            holder.kill()
            holder.wait()
            got = worker.take([worker.memory_path("0", 0)], 1)
            assert got is not None, "the slot of a killed holder is free"
            os.close(got[0][1])
        finally:
            worker.BEAT_S = real_beat
        # GPU slots: a step takes as many as its `gpus`, all at once; one that cannot get them all holds none while it waits
        never = lambda: True                                                                                       # noqa: E731
        with worker.gpu_slots(3, 2, print) as two:
            assert two == [0, 1]
            with worker.gpu_slots(3, 1, print) as one:
                assert one == [2]
            try:
                with worker.gpu_slots(3, 2, print, never):
                    raise AssertionError("two slots given while only one is free")
            except worker.Stopped:
                pass
            with worker.gpu_slots(3, 1, print) as again:
                assert again == [2], "a step that could not get all its slots gave back the one it got"
        expect_error(lambda: worker.gpu_slots(1, 2, print).__enter__(), "needs 2 GPU slot(s) and this machine has 1")
        # a scheduler (machine.json step_prefix): its words before a GPU step's command, the placeholders filled
        assert worker.scheduled(["srun", "--gpus={gpus}", "--comment=gpu_mb:{gpu_mb}", "-J", "{run}.{step}"], ["py", "-m", "x"], 1, 6000,
                                "E1.a_s0", "train") == ["srun", "--gpus=1", "--comment=gpu_mb:6000", "-J", "E1.a_s0.train", "py", "-m", "x"]
        expect_error(lambda: worker.scheduled(["srun", "{node}"], ["py"], 1, 0, "r", "s"), "unknown placeholder")
        expect_error(lambda: worker.scheduled(["srun", "{run.x}"], ["py"], 1, 0, "r", "s"), "unknown placeholder")
        # a run runs while its worker holds worker.lock (freed with its process: a reboot frees it at once); on another host (a second login
        # node) while its heartbeat is fresh
        import socket
        import time
        from research.paths import run_dir
        rd = run_dir("x", "E1.a_s0")
        os.makedirs(rd)
        lock, beat_file = os.path.join(rd, "worker.lock"), os.path.join(rd, "heartbeat")
        assert not worker.worker_alive("x", "E1.a_s0"), "no lock file: no worker"
        holder = subprocess.Popen([sys.executable, "-c", hold, lock], stdout=subprocess.PIPE, text=True)
        assert holder.stdout.readline().strip() == "held" and worker.worker_alive("x", "E1.a_s0", socket.gethostname())
        holder.kill()
        holder.wait()
        assert not worker.worker_alive("x", "E1.a_s0"), "the worker's process is gone: its lock is free"
        open(beat_file, "w").write(f"{time.time():.0f} train\n")
        assert worker.worker_alive("x", "E1.a_s0", "another-host") and not worker.worker_alive("x", "E1.a_s0", ""), \
            "another host: the heartbeat"
        open(beat_file, "w").write(f"{time.time() - worker.STALE_S - 5:.0f} train\n")
        assert not worker.worker_alive("x", "E1.a_s0", "another-host"), "another host, stale heartbeat: its worker is gone"
        # a step dies with its worker (with_parent): no step outlives the lock that says the run runs
        parent = ("import os, subprocess, sys, time\nsys.path.insert(0, sys.argv[1])\nfrom research import worker\n"
                  "c = subprocess.Popen(['sleep', '120'], start_new_session=True, preexec_fn=worker.with_parent(os.getpid()))\n"
                  "print(c.pid, flush=True)\ntime.sleep(120)\n")
        dad = subprocess.Popen([sys.executable, "-c", parent, CORE], stdout=subprocess.PIPE, text=True)
        child = int(dad.stdout.readline())
        dad.kill()
        dad.wait()
        assert ended(child), "the step of a killed worker is killed with it"
        # research new: the number is not given twice, also when another caller takes it between the look at the folders and the claim
        from research import launch
        experiments = os.path.join(root, "problems", "x", "experiments")
        os.mkdir(os.path.join(experiments, ".E2.claim"))             # another caller holds 2, or died holding it
        assert launch.new("x", "t", "b").endswith("E003_b")
        mkdir = os.mkdir

        def another_first(path, *a, **k):
            if path.endswith(".E4.claim") and not os.path.isdir(os.path.join(experiments, "E004_other")):
                mkdir(os.path.join(experiments, "E004_other"))
            if path.endswith("_c"):                                  # the folder is made while its number's claim is held
                assert os.path.isdir(os.path.join(experiments, f".E{int(os.path.basename(path)[1:4])}.claim")), path
            return mkdir(path, *a, **k)

        os.mkdir = another_first
        try:
            made = launch.new("x", "t", "c")
        finally:
            os.mkdir = mkdir
        assert made.endswith("E005_c") and sorted(os.listdir(experiments)) == [".E2.claim", "E001_a", "E003_b", "E004_other", "E005_c"], \
            (made, os.listdir(experiments))
        # ... nor a number another chat took on its branch (folder E009 there only), in its worktree before a commit (E014) or a snapshot
        # tag holds (<tag_prefix>/E12)
        os.environ.pop("GIT_DIR", None)                              # the step-environment check above set it; git here is the repo's own

        def g(*a):
            subprocess.run(["git", "-C", root, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
        g("init", "-q", "-b", "main")
        far = os.path.join(experiments, "E009_far")
        os.mkdir(far)
        open(os.path.join(far, "experiment.md"), "w").close()
        g("add", far)
        g("commit", "-q", "-m", "far")
        g("branch", "elsewhere")
        g("rm", "-q", "-r", far)
        g("commit", "-q", "-m", "gone here")
        assert launch.new("x", "t", "d").endswith("E010_d"), "E009 lives on the branch elsewhere only"
        g("tag", f"{p['tag_prefix']}/E12")
        assert launch.new("x", "t", "e").endswith("E013_e"), "E12 holds a snapshot tag"
        tree = os.path.join(tmp, "wt_other")
        g("worktree", "add", "-q", tree, "elsewhere")
        os.mkdir(os.path.join(tree, "problems", "x", "experiments", "E014_card"))        # a card not committed yet
        assert launch.new("x", "t", "f").endswith("E015_f"), "E014 is a folder in another worktree"
        shutil.rmtree(tree)
        shutil.rmtree(os.path.join(root, ".git"))
        for d in ("E010_d", "E013_e", "E015_f"):
            shutil.rmtree(os.path.join(experiments, d))
        # research py starts with -P: the script's folder is not on the module path
        sub = os.path.join(root, "problems", "x", "sub")
        os.makedirs(sub)
        open(os.path.join(sub, "sib.py"), "w").close()
        with open(os.path.join(sub, "tool.py"), "w") as f:
            f.write("import sys\ntry:\n    import sib\nexcept ImportError:\n    sys.exit(7)\n")
        assert upkeep.py("x", [os.path.join(sub, "tool.py")]) == 7
        # research tests: a test past its timeout is killed with everything it started (it writes below the run root: a test is fenced)
        with open(os.path.join(root, "problems", "x", "hang.py"), "w") as f:
            f.write("import os, subprocess, time\nopen(os.path.join(os.environ['RESEARCH_RUNS'], 'child.pid'), 'w')"
                    ".write(str(subprocess.Popen(['sleep', '60']).pid))\ntime.sleep(60)\n")
        t = upkeep.tests("x", timeout=2)
        child = int(open(os.path.join(runs_root("x"), "child.pid")).read())
        assert not t["passed"] and "timed out" in t["tests"][0]["last"] and ended(child), (t, child)
        # the slow tests run only with --all
        pj = os.path.join(root, "problems", "x", "problem.json")
        with open(pj, encoding="utf-8") as f:
            px = json.load(f)
        with open(pj, "w", encoding="utf-8") as f:
            json.dump(dict(px, tests=["quick.py"], tests_slow=["hang.py"]), f)
        open(os.path.join(root, "problems", "x", "quick.py"), "w").close()
        assert [r["test"] for r in upkeep.tests("x", timeout=2)["tests"]] == ["quick.py"]
        assert [r["test"] for r in upkeep.tests("x", timeout=2, slow=True)["tests"]] == ["quick.py", "hang.py"]
    finally:
        os.environ.clear()
        os.environ.update(saved)
    # a card may only gain seeds after its start; nested settings merge key by key; results scored differently are not comparable
    assert spec.same_rule(card, dict(card, seeds=[0, 1, 2])) and not spec.same_rule(card, dict(card, seeds=[1, 0])) \
        and not spec.same_rule(card, dict(card, prediction=0.1))
    assert spec.merged({"m": {"a": 1, "b": 2}, "c": 3}, {"m": {"b": 5}}) == {"m": {"a": 1, "b": 5}, "c": 3}
    assert spec.unknown_settings({"m": {"x": 1}}, {"m": {"a": 1}}) == ["m.x"]
    r = {"split": "val", "frames": 160, "evaluation": {"gt": "g1", "evaluator": "e1", "metrics": ["seg"]}}
    assert judge.incomparable([{"result": r}, {"result": r}]) == []
    assert any("ground truth" in x
               for x in judge.incomparable([{"result": r}, {"result": dict(r, evaluation=dict(r["evaluation"], gt="g2"))}]))
    # what a record holds only since it is kept (signature, engine, torch / CUDA, scene list): compared where both hold it, else a warning
    # (none for the scene list, which only some sources name); an engine of an older record is read from its identity
    full = dict(r["evaluation"], gt_signature="s1", engine="e1", runtime={"torch": "2.8"}, scenes_hash="h1")
    for key, other in (("gt_signature", "s2"), ("engine", "e2"), ("runtime", {"torch": "2.9"}), ("scenes_hash", "h2")):
        name = next(n for n, k, _ in judge.RECORDED if k == key)
        held = lambda rid, **ev: {"run": rid,  # noqa: E731
                                  "result": dict(r, evaluation={k: v for k, v in dict(full, **ev).items() if v is not None})}
        assert judge.incomparable([held("E1.a_s0"), held("E1.c_s0")]) == [] and judge.unrecorded([held("E1.a_s0"), held("E1.c_s0")]) == []
        assert any(name in x for x in judge.incomparable([held("E1.a_s0"), held("E1.c_s0", **{key: other})])), key
        assert judge.incomparable([held("E1.a_s0"), held("E1.c_s0", **{key: None})]) == [], key
        said = judge.unrecorded([held("E1.a_s0"), held("E1.c_s0", **{key: None})])
        assert said == [] if key == "scenes_hash" else (len(said) == 1 and name in said[0] and "E1.c_s0" in said[0]), (key, said)
    # an older record: the identity's hash of every engine file
    old_engine = {"run": "E1.c_s0", "result": dict(r, identity={"engine": "e2"})}
    assert judge.incomparable([old_engine, {"run": "E1.a_s0", "result": dict(r, evaluation=dict(r["evaluation"], engine="e1"))}]) == []
    # the GPU model a step saw: a number only in nvidia-smi's order (or of one model), a uuid looked up, else unknown; and judge's
    # warning when the runs of a comparison differ in it
    smi = lambda fields: "0, GPU-a, RTX 4070\n1, GPU-b, A100\nnot a row\n"                                                    # noqa: E731
    pci = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    assert worker.gpu_model({}, smi) == "A100 + RTX 4070" and worker.gpu_model({}, lambda f: "") is None
    assert worker.gpu_model(dict(pci, CUDA_VISIBLE_DEVICES="1"), smi) == "A100" == worker.gpu_model({"CUDA_VISIBLE_DEVICES": "GPU-b"}, smi)
    assert worker.gpu_model({"CUDA_VISIBLE_DEVICES": "1"}, smi) is None, "CUDA's own order need not be nvidia-smi's"
    assert worker.gpu_model({"CUDA_VISIBLE_DEVICES": "MIG-x"}, smi) is None
    assert worker.gpu_model({"CUDA_VISIBLE_DEVICES": "-1"}, smi) is None
    assert worker.gpu_model(dict(pci, CUDA_VISIBLE_DEVICES="0,-1,1"), smi) == "RTX 4070"
    on = lambda rid, gpu: {"run": rid, "gpu": gpu}                                                                   # noqa: E731
    assert judge.other_gpus([on("E1.a_s0", "A100"), on("E1.c_s0", "A100"), on("E1.c_s1", "")]) == []
    assert "E1.c_s0" in judge.other_gpus([on("E1.a_s0", "A100"), on("E1.c_s0", "RTX 4070")])[0]
    # a GPU slot's device: with several GPUs slot k takes device k modulo their number; with one or none the environment stays as it is
    two = {"CUDA_VISIBLE_DEVICES": "2,3"}
    assert [worker.gpu_env(k, two) for k in (0, 1, 2)] == [{"CUDA_VISIBLE_DEVICES": d} for d in ("2", "3", "2")]
    assert all(worker.gpu_env(1, {"CUDA_VISIBLE_DEVICES": one}) == {} for one in ("0", "", "-1"))
    assert worker.gpu_env(1, {}, lambda: ["0", "1"]) == {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    assert worker.gpu_env(1, {}, lambda: ["0"]) == {} and worker.gpu_env(0, {}, lambda: []) == {}
    assert worker.gpu_env(1, {"CUDA_VISIBLE_DEVICES": "0,-1"}) == {} and worker.gpu_env(1, {"CUDA_VISIBLE_DEVICES": "-1,0"}) == {}
    assert worker.gpu_env(1, {"CUDA_VISIBLE_DEVICES": "4,7,-1,9"}) == {"CUDA_VISIBLE_DEVICES": "7"}
    # what nvidia-smi says: a step's own devices count only when their numbers are nvidia-smi's, else every GPU
    table = lambda: worker.parse_free("0, 11000, 12288\n1, 3000, 24576\nnot a row\n1, 2\n")                              # noqa: E731
    assert table() == {"0": (11000, 12288), "1": (3000, 24576)} and worker.parse_free("") == {}
    assert worker.visible_free({}, table) == (3000, 12288) and worker.visible_free({"CUDA_VISIBLE_DEVICES": "0"}, table) == (3000, 12288)
    assert worker.visible_free({"CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, table) == (11000, 12288)
    assert worker.visible_free({"CUDA_VISIBLE_DEVICES": "1,0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, table) == (3000, 12288)
    assert worker.visible_free({"CUDA_VISIBLE_DEVICES": "7", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, table) == (3000, 12288) \
        and worker.visible_free({}, dict) is None
    gated = lambda **keys: [e for e in spec.problem_errors(  # noqa: E731
        dict(p, steps=dict(p["steps"], train=dict(p["steps"]["train"], **keys)))) if "gpu_mb" in e]
    assert gated(gpus=1, gpu_mb=6000) == [] and gated(gpu_mb=6000) and gated(gpus=1, gpu_mb=0) and gated(gpus=1, gpu_mb="6000")
    # a run's need: its config's gpu_mb.<step> (an arm may raise it), else the step's of problem.json; held_device names one certain GPU
    step = {"gpus": 1, "gpu_mb": 8000}
    assert [spec.gpu_need(c, "train", step) for c in ({}, {"gpu_mb": None}, {"gpu_mb": {"train": None}}, {"gpu_mb": {"train": 7500}})] \
        == [8000] * 3 + [7500]
    assert spec.gpu_need({"gpu_mb": {"other": 1}}, "train", {"gpus": 1}) == 0
    wrong = lambda table: spec.gpu_mb_errors({"gpu_mb": table}, {"train": step, "evaluate": {}}, "")      # noqa: E731
    assert wrong({}) == [] == wrong({"train": 5000}) == wrong({"train": None}) == spec.gpu_mb_errors({}, {}, "")
    assert all(wrong(t) for t in ({"evaluate": 5000}, {"nosuch": 5000}, {"train": 0}, {"train": "5000"}, {"train": True}, [5000]))
    same = spec._same_as_control({"control": "c", "arms": {"c": {}, "m": {"set": {"gpu_mb": {"train": 7500}}}}},
                                 {"gpu_mb": {"train": None}})
    # more memory alone changes nothing that is compared
    assert len(same) == 1 and "the same settings" in same[0], same
    assert worker.held_device({}) == "*" == worker.held_device({"CUDA_VISIBLE_DEVICES": "1"}) \
        == worker.held_device({"CUDA_VISIBLE_DEVICES": "0,1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    assert worker.held_device({"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}) == "1"
    scored_by_the_snapshot(tmp, p, card)
    packages(tmp)
    # the core's lines are at most 140 characters, but for the gate files and the rule's source (judge.RULE, spec.RULE_SPEC: its text is
    # hashed, a reflowed line would make every snapshot refuse its verdict)
    frozen, too_long = {"judge.py": judge.RULE, "spec.py": spec.RULE_SPEC}, []
    files = glob.glob(os.path.join(CORE, "research", "*.py")) + glob.glob(os.path.join(CORE, "research", "selftest", "*.py"))
    for path in files:
        name = os.path.relpath(path, os.path.join(CORE, "research")).replace(os.sep, "/")
        if name in ("paths.py", "gates.py", "hook.py", "__init__.py"):
            continue
        src = open(path, encoding="utf-8").read()
        defs = [n for n in ast.parse(src).body if (n.name if isinstance(n, ast.FunctionDef) else
                getattr(n.targets[0], "id", None) if isinstance(n, ast.Assign) else None) in frozen.get(name, ())]
        skip = {i for n in defs for i in range(n.lineno, n.end_lineno + 1)}
        too_long += [f"{name}:{i}" for i, line in enumerate(src.split("\n"), 1) if len(line) > 140 and i not in skip]
    assert len(files) > 20 and not too_long, f"lines over 140 characters (wrap them by hand): {too_long}"
    texts = {os.path.relpath(p, os.path.join(CORE, "research")).replace(os.sep, "/"): open(p, encoding="utf-8").read() for p in files}
    broken = core_shape(texts)
    assert not broken, f"the core's shape (selftest/units.py LAYERS; imports one way, nothing unused): {broken}"
    # every way of breaking it is found: a relative import, `research.a.x`, import_module, a module LAYERS lacks; an import hidden behind
    # an attribute of its name; a private name used only by itself or by an unrelated attribute; tuple and annotated assignments
    planted = {"spec.py": "from . import adopt\nimport research as r\nimport time\nx = r.cli.y.time\n_a, _b = 1, 2\nT[_k] = 1\n",
               "stray.py": "x = 1\n",
               "launch.py": "import importlib\nimportlib.import_module('research.worker')\nfrom research import stray\n"
                            "def _dead(n):\n    return _dead(n - 1)\n\n_kept: int = 1\n",
               "worker.py": "from research import launch as lm\nlm._kept\no._b\n"}
    assert sorted(core_shape(planted)) == sorted([
        "spec.py imports adopt", "spec.py imports cli", "spec.py: import adopt", "spec.py: import time", "spec.py: _a", "spec.py: _b",
        "stray.py: not in LAYERS",
        "launch.py imports stray, which LAYERS does not list", "launch.py imports worker", "launch.py: import stray",
        "launch.py: _dead"]), core_shape(planted)
    docs_match(tmp)
    for tool, said in (("topic_table.py --selftest", "topic_table selftest passed"), ("code_digest.py selftest", "selftest ok")):
        name, *args = tool.split()
        r = subprocess.run([sys.executable, os.path.join(CORE, "literature", name), *args], capture_output=True, text=True, timeout=300)
        assert r.returncode == 0 and said in r.stdout, (tool, r.stdout[-1500:], r.stderr[-1500:])
    say("parts: schemas and typos, compose, run ids, the standard rule, the control check, kill rules, decisions, the TEST "
        "log, protected paths, stream names, a step's environment, the references clean keeps, experiment numbers, a test past its "
        "timeout, a GPU slot's device, its model, GPU memory as slots, the snapshot's card, the module path of a package and of a "
        "problem that is none yet, the style check of a package (every planted violation found), the core's line length, its imports "
        "one way and nothing unused, the docs' commands against the CLI, the literature tools' own tests")


# the core's modules from the bottom up: a module imports only modules of the layers below its own (a lazy import too)
LAYERS = ("paths", "spec gitio gates records snapcheck index pkgcheck compute fence", "launch anchor draw",
          "worker champions evaluate report",
          "judge review upkeep", "adopt", "cli hook", "__main__")
GATE_FILES = ("paths.py", "gates.py", "hook.py", "__init__.py")                 # protected: what they hold is the owner's to change


def core_modules(tree: ast.AST) -> Tuple[Dict[str, str], List[str]]:
    """the core modules a file imports: (the name a module is bound to -> the module: `from research import a as b`, `import research.a`,
    `from . import a`; the modules it reaches otherwise: `from .a import x`, `from research.a import x`, `research.a.x` after `import
    research`, import_module)"""
    bound: Dict[str, str] = {}
    other: List[str] = []
    plain = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names if a.name == "research"}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and (n.level or n.module == "research"):
            if n.module and n.level:                                                    # from .a import x
                other.append(n.module.split(".")[0])
            else:
                bound.update({a.asname or a.name: a.name for a in n.names})
        elif isinstance(n, ast.ImportFrom) and (n.module or "").startswith("research."):
            other.append(n.module.split(".")[1])
        elif isinstance(n, ast.Import):
            bound.update({a.asname or a.name: a.name.split(".")[1] for a in n.names if a.name.startswith("research.")})
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in plain:
            other.append(n.attr)
        elif isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) == "import_module" and n.args \
                and isinstance(n.args[0], ast.Constant) and str(n.args[0].value).startswith("research."):
            other.append(n.args[0].value.split(".")[1])
    return bound, other


def core_shape(texts: Dict[str, str]) -> List[str]:
    """what breaks the core's shape (file name -> its text): an import against LAYERS (lazy ones and every other way too) or of a module
    LAYERS does not list; an import its file never uses; a module-level private name (`_x`) used nowhere outside its own definition (in
    its file, or as `m._x` / `from research.m import _x` elsewhere)"""
    layer = {m: i for i, row in enumerate(LAYERS) for m in row.split()}
    trees = {name: ast.parse(text) for name, text in texts.items()}
    mods = {name: core_modules(tree) for name, tree in trees.items()}
    loads = {name: [n for n in ast.walk(tree) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Store)]
             for name, tree in trees.items()}
    reached = {(mods[name][0].get(n.value.id), n.attr) for name, tree in trees.items() for n in ast.walk(tree)
               if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    reached |= {(n.module.split(".")[-1], a.name) for tree in trees.values() for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and n.module for a in n.names}
    found = []
    for name, tree in trees.items():
        me, top = name[:-3], "/" not in name
        if top and name not in GATE_FILES:
            found += [f"{name}: not in LAYERS"] if me not in layer else []
            imported = set(mods[name][0].values()) | set(mods[name][1])
            found += [f"{name} imports {m}, which LAYERS does not list" if m not in layer else f"{name} imports {m}"
                      for m in sorted(imported - {me}) if m not in layer or layer[m] >= layer.get(me, -1)]
        if name in GATE_FILES:
            continue
        lines, used = texts[name].split("\n"), {n.id for n in loads[name]}
        for node in ast.walk(tree):                                  # an import made only to see that it works says noqa
            if isinstance(node, (ast.Import, ast.ImportFrom)) and getattr(node, "module", "") != "__future__" \
                    and "noqa" not in lines[node.lineno - 1]:
                found += [f"{name}: import {b}" for a in node.names for b in [a.asname or a.name.split(".")[0]] if b not in used]
        for node in tree.body if top else []:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
            while any(isinstance(t, (ast.Tuple, ast.List)) for t in targets):                # `_a, _b = ...`, not `T[_k] = ...`
                targets = [e for t in targets for e in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t])]
            named = [node.name] if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else \
                [t.id for t in targets if isinstance(t, ast.Name)]
            found += [f"{name}: {x}" for x in named if x.startswith("_") and not x.startswith("__") and (me, x) not in reached
                      and not any(n.id == x and not node.lineno <= n.lineno <= node.end_lineno for n in loads[name])]
    return found


def docs_disagree(pages: List[str], ap) -> Tuple[List[str], set]:
    """(what in these pages the CLI `ap` would not take: a `python[3] -m research ...` command that does not parse - placeholders `<x>`
    filled, `[optional]` parts dropped, `a|b` the first - or a `research <word>` that names no verb; the verbs of REFERENCE.md's table)"""
    import re
    import shlex
    verbs = set(next(a for a in ap._actions if a.dest == "verb").choices)
    wrong, table, call = [], set(), re.compile(r"python3? -m research ")
    for page in pages:
        name, block, in_verbs = os.path.relpath(page, REPO).replace(os.sep, "/"), False, False
        for i, line in enumerate(open(page, encoding="utf-8").read().replace("\\|", "|").split("\n"), 1):
            block ^= line.lstrip().startswith("```")
            in_verbs = line == "## Verbs" or (in_verbs and not line.startswith("#"))
            if in_verbs and name.endswith("REFERENCE.md") and line.startswith("| `"):
                table |= {s.split()[0] for s in re.findall(r"`([^`]+)`", line.split(" | ")[0])}
            for span in [line] if block else re.findall(r"`([^`]+)`", line):
                said = re.findall(r"(?:^|\s)research ([a-z][a-z-]*)", call.split(span)[0])
                wrong += [f"{name}:{i}: no verb '{w}'" for w in said if w not in verbs]
                for cmd in call.split(span)[1:] if "<verb>" not in span else []:
                    cmd = re.sub(r"\[[^\]]*\]", "", re.sub(r"\b(\w+)(\|\w+)+", r"\1", cmd.split("&&")[0]))
                    try:
                        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                            ap.parse_args(shlex.split(re.sub(r"<[^>]*>", "1", cmd), comments=True))
                    except SystemExit as e:
                        if e.code:
                            wrong.append(f"{name}:{i}: {cmd.strip()}")
                    except ValueError as e:                              # shlex: an open quote, a lone backslash
                        wrong.append(f"{name}:{i}: {cmd.strip()} ({e})")
    return wrong, table


def docs_match(tmp: str) -> None:
    """the system's pages say what the CLI does (docs_disagree), and REFERENCE.md's table lists exactly the verbs; planted errors are
    found"""
    from research import cli
    ap = cli.build()
    pages = [os.path.join(REPO, n) for n in ("CLAUDE.md", "README.md", os.path.join("problems", "README.md"))]
    pages += glob.glob(os.path.join(CORE, "**", "*.md"), recursive=True)
    pages += glob.glob(os.path.join(REPO, "problems", "toy", "**", "*.md"), recursive=True)
    wrong, table = docs_disagree(pages, ap)
    verbs = set(next(a for a in ap._actions if a.dest == "verb").choices) - {"worker"}       # worker: internal
    assert len(pages) > 10 and not wrong, f"the docs and the CLI disagree: {wrong}"
    assert table == verbs, f"REFERENCE.md, Verbs: missing {sorted(verbs - table)}, not a verb {sorted(table - verbs)}"
    planted = os.path.join(tmp, "planted.md")
    with open(planted, "w", encoding="utf-8") as f:
        f.write("Use `research hold toy E1` and `python3 -m research start toy E1 --bogus`.\n  ```\n"
                "  python -m research judge toy E1 --wrte\n  python3 -m research py toy -m 'open\n  ```\n")
    wrong, _ = docs_disagree([planted], ap)
    assert [w.split(":")[1] for w in wrong] == ["1", "1", "3", "4"], wrong


def packages(tmp: str) -> None:
    """the module path of a problem (a package: the three roots; one that is none yet: the list of before, element for element), and the
    style check of a package: a clean one passes, every planted violation is found and nothing else, what is loaded twice is named"""
    from research import pkgcheck
    from research.paths import module_path
    root = os.path.join(tmp, "repo_p")
    old, pk = os.path.join(root, "problems", "old"), os.path.join(root, "problems", "pk")
    os.makedirs(old)
    shared, join = [os.path.join(root, "autoresearch"), root], os.pathsep.join
    assert module_path(root, "old") == join([old] + shared), "no problem.json: the problem folder, autoresearch/, the root"
    json.dump({"pythonpath": ["net", "net/prep"]}, open(os.path.join(old, "problem.json"), "w"))
    assert module_path(root, "old") == join([old, os.path.join(old, "net"), os.path.join(old, "net/prep")] + shared), \
        "no package: the list of before"
    open(os.path.join(old, "__init__.py"), "w").close()
    assert module_path(root, "old") == join([os.path.join(root, "problems")] + shared), \
        "a package: problems/ instead, whatever problem.json lists"
    good = {"steps": {"train": {"run": ["{python}", "-P", "-m", "pk.a.m", "{config}"]}, "evaluate": {"run": "evaluate"}},
            "tests": ["pk.a.n --quick"]}
    clean = {"__init__.py": "", "a/__init__.py": "", "a/n.py": "import json\n\nimport pk.a.m\nfrom pk.a import m\nfrom pk.a.m import X\n",
             "a/m.py": '"""PYTHONPATH in a docstring is prose"""\nimport os\n\nX = 1\n\n\ndef go():\n    os.chdir("/")\n\n\n'
                       'if __name__ == "__main__":\n    os.chdir("/")\n',
             "experiments/E001_a/judge.py": "import sys\nsys.path.insert(0, 'x')\n", "temp/scratch.py": "import m\n", "problem.json": good}

    def package(**changed) -> str:
        shutil.rmtree(pk, ignore_errors=True)
        for rel_, text in {**clean, **changed}.items():
            os.makedirs(os.path.dirname(os.path.join(pk, rel_)), exist_ok=True)
            with open(os.path.join(pk, rel_), "w", encoding="utf-8") as f:
                f.write(text if isinstance(text, str) else json.dumps(text))
        return pk

    assert pkgcheck.check(package()) == [], pkgcheck.check(pk)
    assert pkgcheck.imports(pk) == {"a/m.py": [], "a/n.py": ["pk.a.m"]}, pkgcheck.imports(pk)
    n = "a/n.py"
    planted = [(n, "import m\n", "is flat"), (n, "from a.m import X\n", "from the problem folder"), (n, "from . import m\n", "is relative"),
               (n, "from problems.pk.a import m\n", "through the repository"),
               (n, "import autoresearch.Evaluation\n", "through the repository"),
               (n, "from old.a import m\n", "another problem's package"), (n, "from pk.b import x\n", "no such module"),
               (n, "import sys\nsys.path.insert(0, 'x')\n", "sys.path"), (n, "import site\nsite.addsitedir('x')\n", "addsitedir"),
               (n, "import os\nenv = dict(os.environ, PYTHONPATH='x')\n", "PYTHONPATH"),
               (n, "import importlib.util\nspec = importlib.util.spec_from_file_location('m', 'p')\n", "spec_from_file_location"),
               (n, "import runpy\n\n\ndef go():\n    runpy.run_path('p')\n", "run_path"), (n, "import imp\n", "the module imp"),
               (n, "import sys as s\ns.path.insert(0, 'x')\n", ": sys.path:"),
               (n, "import os\nos.sys.path.insert(0, 'x')\n", "os.sys.path"),
               (n, "from sys import path\npath.insert(0, 'x')\n", ": sys.path:"),
               (n, "import runpy as r\n\n\ndef go():\n    r.run_path('p')\n", "runpy.run_path"),
               (n, "from importlib.machinery import SourceFileLoader\nm = SourceFileLoader('m', 'p')\n", "SourceFileLoader"),
               (n, "import pk\npk.__path__.append('x')\n", "pk.__path__"), (n, "CMD = 'PYTHONPATH=x python t.py'\n", "PYTHONPATH"),
               (n, "import importlib\nm = importlib.import_module('a.m')\n", "import of a.m is from the problem folder"),
               (n, "from os import chdir\nchdir('/')\n", "os.chdir at import time"),
               (n, "from pk.a import nope\n", "import of pk.a is no such module"),
               # a module of the tree named like one of the standard library
               ("a/json.py", "X = 1\n", "import of json is flat"),
               (n, "import os\nos.chdir('/')\n", "os.chdir at import time"), ("a/b/c.py", "X = 1\n", "a/b/: modules and no __init__.py"),
               ("a/__init__.py", "X = 1\n", "a/__init__.py: not empty"),
               ("problem.json", dict(good, steps={"train": {"run": ["{python}", "a/m.py", "{config}"]}}), "steps.train"),
               ("problem.json", dict(good, steps={"train": {"run": ["{python}", "-m", "pk.a.m"]}}), "steps.train"),
               ("problem.json", dict(good, tests=["a/n.py --quick"]), "tests: 'a/n.py --quick'")]
    for rel_, text, want in planted:
        found = pkgcheck.check(package(**{rel_: text}))
        assert len(found) == 1 and want in found[0], (rel_, text, want, found)
    # a marked line may
    passes = ("import sys\nsys.path.insert(0, 'x')  # path work: the clone of a foreign code base\n",
              # a text that only mentions the name
              "HELP = 'PYTHONPATH is what research gives'\n",
              # another package's m: no module of this tree
              "import numpy.m\nfrom m.zoo import x\n")
    for text in passes:
        assert pkgcheck.check(package(**{n: text})) == [], (text, pkgcheck.check(pk))
    # the core's own steps start with -P: a folder `research` in the working folder does not take the place of the core's, and every one
    # of them is built by paths.core_step
    from research import paths
    for place, said in (("shadow", "SHADOW"), ("real", "REAL")):
        os.makedirs(os.path.join(tmp, place, "research"))
        open(os.path.join(tmp, place, "research", "__init__.py"), "w").close()
        with open(os.path.join(tmp, place, "research", "probe.py"), "w") as f:
            f.write(f"print({said!r})\n")
    saved = os.environ.get("RESEARCH_MACHINE")
    os.environ["RESEARCH_MACHINE"] = os.path.join(tmp, "machine_p", "machine.json")
    try:
        step = paths.core_step("gcar", "research.probe")
    finally:
        os.environ.pop("RESEARCH_MACHINE") if saved is None else os.environ.update(RESEARCH_MACHINE=saved)
    started = lambda cmd: subprocess.run(cmd, cwd=os.path.join(tmp, "shadow"),  # noqa: E731
                                         env=dict(os.environ, PYTHONPATH=os.path.join(tmp, "real")),
                                         capture_output=True, text=True).stdout.strip()
    assert started(step) == "REAL" and started([w for w in step if w != "-P"]) == "SHADOW", (step, started(step))
    for module in ("worker", "judge", "upkeep", "report"):
        source = open(os.path.join(CORE, "research", f"{module}.py"), encoding="utf-8").read()
        assert "core_step(" in source and '"-m", "research.' not in source, \
            f"research/{module}.py starts a step of the core without paths.core_step"
    # what is loaded: every module once and under its package's name; a module reached from the problem folder as well is named
    loaded = lambda first, *roots: subprocess.run(                                                                   # noqa: E731
        [sys.executable, "-P", "-c", f"{first}; from research import pkgcheck; print(pkgcheck.identity_errors({package()!r}))"],
        env=dict(os.environ, PYTHONPATH=join([*roots, os.path.join(root, "problems"), CORE])), capture_output=True, text=True,
        check=True).stdout.strip()
    assert loaded("pass") == "[]", loaded("pass")
    twice = loaded("import a.m", pk)
    assert "is loaded as a.m, not as pk.<...>" in twice and "is loaded as a.m and pk.a.m" in twice, twice


def scored_by_the_snapshot(tmp: str, p: dict, card: dict) -> None:
    """the evaluation step asks `Evaluation` for the frames the snapshot's card names, whatever the card in the checkout says by then"""
    from research import evaluate

    class Asked(Exception):
        pass

    class Probe:
        def __init__(self, project):
            pass

        def run(self, out, frames, **k):
            raise Asked(frames)

    for place, split in (("checkout", "val"), ("snapshot", "train")):
        os.makedirs(os.path.join(tmp, place, "experiments", "E001_a"))
        write_card(os.path.join(tmp, place, "experiments"), "E001_a", dict(card, split=split))
    json.dump(p, open(os.path.join(tmp, "snapshot", "problem.json"), "w", encoding="utf-8"))
    record = os.path.join(tmp, "checkout", "experiments", "E001_a", "runs", "E1.a_s0")
    os.makedirs(record)
    saved, here, real = dict(os.environ), os.getcwd(), sys.modules.get("Evaluation")
    sys.modules["Evaluation"] = type(sys)("Evaluation")
    sys.modules["Evaluation"].Evaluation = Probe
    run_dir, elsewhere = os.path.join(tmp, "snapshot"), os.path.join(tmp, "elsewhere", "trainkit", "late.py")
    kept = [os.path.join(run_dir, "eval", *d.split("/")) for d in ("suite/quant/other", "results/other")]

    class Late(Probe):
        """an evaluation that stores predictions and counts and, while it runs, loads a module of a shared package from another tree"""
        ad = type("Adapter", (), {"out": staticmethod(lambda net: os.path.join(net, "eval"))})

        def resolve(self, net):
            return net

        def run(self, out, frames, **k):
            for d in ("suite/quant/e1", "suite/quant/other", "results/r1", "results/other"):
                os.makedirs(os.path.join(out, "eval", *d.split("/")))
            sys.modules["trainkit.late"] = type(sys)("trainkit.late")
            sys.modules["trainkit.late"].__file__ = elsewhere
            return {"id": "snapshot@e1", "results": "snapshot@r1"}

    # RESEARCH_CODE: this checkout, which the core of this process is loaded from
    try:
        os.environ.update(RESEARCH_RECORD=record, RESEARCH_RUN="E1.a_s0", RESEARCH_RUN_DIR=run_dir, RESEARCH_CODE=REPO)
        os.chdir(run_dir)
        try:
            evaluate.main("toy", "E1.a_s0")
            raise AssertionError("the evaluation step did not ask for frames")
        except Asked as asked:
            assert str(asked) == "train", asked
        # a module from outside the snapshot that the evaluation itself loaded: no record, and what it stored is removed (a resumed run
        # would reuse it under the snapshot's identity); the stores of other evaluations of the run stay
        sys.modules["Evaluation"].Evaluation = Late
        said = expect_error(evaluate.main, "the run imported code outside its snapshot", "toy", "E1.a_s0")
        assert elsewhere in said and os.listdir(record) == [] and all(os.path.isdir(d) for d in kept), (said, os.listdir(record))
        assert sorted(os.listdir(os.path.join(run_dir, "eval", "results")) + os.listdir(os.path.join(run_dir, "eval", "suite", "quant"))) \
            == ["other", "other"]
        # the guard names the problem's own package and the shared ones, by their files; a module below the snapshot and other names pass
        for name, file in (("toy.leak", "/elsewhere/problems/toy/leak.py"), ("toy.fine", os.path.join(REPO, "problems", "toy", "fine.py")),
                           ("toyish", "/elsewhere/toyish.py")):
            sys.modules[name] = type(sys)(name)
            sys.modules[name].__file__ = file
        from research.snapcheck import outside_snapshot
        assert outside_snapshot(REPO, "toy") == ["/elsewhere/problems/toy/leak.py", elsewhere], outside_snapshot(REPO, "toy")
    finally:
        os.chdir(here)
        os.environ.clear()
        os.environ.update(saved)
        for name in ("Evaluation", "trainkit.late", "toy.leak", "toy.fine", "toyish"):
            sys.modules.pop(name, None)
        if real is not None:
            sys.modules["Evaluation"] = real
