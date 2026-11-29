"""The test of the research system: known answers of its parts, then the whole chain on the toy problem in a throw-away repository (nothing of
this checkout and no machine state is touched).

    python -m research.selftest [--quick]        (from autoresearch/, with the interpreter that has torch; --quick: the parts only, seconds)

The chain: new -> check -> start (snapshot, tag, workers) -> runs from the snapshot -> judge (verdict, ledger, commit) -> adopt (anchor) and the
refusals: code from outside the snapshot (the working tree raises while the runs go; a second root on the module path; an install ahead of a
step's snapshot), a break of the package style at check, a card changed after its start, a standard rule changed since the snapshot (and
its acceptance by hand under a decided decision), a score read the wrong way round, a second TEST of a run, an adoption whose anchor test or commit fails or whose run folder is gone (base config and
champions/ put back), a champion declared on an accepting review (and not on a doubt, a stale review or none), the champion's recipe and
README as tests see them (an imported weight never written; an open recipe where the base config does not say what ran), an untrained
control (INVALID), a kill rule (also on a later row, in a step's own folder), stop and resume, a
registration without a DONE verdict, a holdout read (also with the variables of a TEST run but no log row), an evaluation by hand, an edit of
a protected file or the state folder without and with a grant (also with a broken gates.py), clean (a list, then exactly it under the
decided row that names its hash), a forged verdict at adoption, a GPU step's device, and push-check against a bare remote."""
from __future__ import annotations

import fcntl
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

CORE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(CORE)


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


# ------------------------------------------------------------------------------------------------ parts
def champion_recipe() -> None:
    """what an adoption writes into the base config, and what counts as a difference between the base config and a champion's recipe"""
    from research import adopt
    named = ("head.run",)                                                # a bare run name: only the base config says that it takes weights
    base = {"_about": "x", "_weights_from": list(named), "name": "n", "seed": 0, "out_root": "{runs}", "gpu_mb": {"train": 1}, "from": "",
            "layers": 2, "extra": None, "head": {"width": 8, "run": None, "snap": "off", "workers": 4}, "pre": {"enabled": 0, "steps": 5}}
    ran = dict(base, name="E1.a_s1", seed=1, gpu_mb={"train": 9}, **{"from": "runs/e1_s{seed}"})     # the run: its name, memory, imports
    ran["head"] = {"width": 8, "run": "e2_c_s{seed}", "snap": "off", "workers": 2}
    diff = lambda config, other: adopt.recipe_differences(config, other, "the champion", named)            # noqa: E731
    assert diff(base, ran) == [], diff(base, ran)
    off = dict(base, new=0, more={"a": None, "b": []}, later={"enabled": 0, "steps": 7}, pre={"enabled": 0, "steps": 9})
    assert diff(off, ran) == [], ("a new option that is off, and a section that is switched off, change nothing", diff(off, ran))
    differ = diff(dict(base, layers=3, new="on", head={"width": 8, "run": None}, pre={"enabled": 1, "steps": 5}), ran)
    assert [d.split(":")[0] for d in differ] == ["head.snap", "layers", "new", "pre.enabled"], differ
    assert adopt.recipe_differences(base, ran) != [], "a bare run name that no list names is a difference"
    assert diff(dict(base, **{"from": "runs/mine"}), base), "an import written into the base config is a difference"
    assert diff(dict(base, head=dict(base["head"], run="e9_s0")), base), "a named import written into the base config is a difference"
    assert diff({k: v for k, v in base.items() if k != "layers"}, ran), "a setting the champion has is gone"
    arm = {"set": {"layers": 3, "from": "runs/e1_s{seed}", "head": {"run": "e2_c_s{seed}", "width": 12}}}
    expect_error(adopt._adopted_settings, "takes weights from a run (from, head.run)", arm, base, None)
    assert adopt._adopted_settings(arm, base, "{}")[0] == {"layers": 3, "head": {"width": 12}}
    assert adopt._adopted_settings(arm, base, '{"head": {"snap": "map"}}')[0] == {"layers": 3, "head": {"width": 12, "snap": "map"}}
    assert adopt._adopted_settings({"set": {"layers": 4, "head": {"run": None}}}, base, None) == ({"layers": 4, "head": {"run": None}}, {})
    for text, why in (("{", "not json"), ("[1]", "an object"), ('{"layer": 3}', "layer"), ('{"seed": 3}', "seed"), ('{"_weights_from": []}', "_weights_from"),
                      ('{"from": "runs/x"}', "takes weights"), ('{"head": {"run": "e9_s0"}}', "takes weights")):
        expect_error(adopt._adopted_settings, why, arm, base, text)
    say("champion recipe: an import (by its value, or named by the base config) is never written, an arm with one needs --recipe; "
        "differences between base config and recipe")


def parts(tmp: str) -> None:
    from research import gates, hook, judge, spec, worker
    from research.paths import child_env, machine_file, parse_run, run_id
    p = json.load(open(os.path.join(REPO, "problems", "toy", "problem.json"), encoding="utf-8"))
    assert spec.problem_errors(p, "toy") == []
    bad = dict(p, scroe=1)
    assert any("unknown key 'scroe'" in e for e in spec.problem_errors(bad, "toy"))
    stage = lambda d: dict(p, steps=dict(p["steps"], stage={"run": ["{python}", "x.py"], "dir": d}))      # noqa: E731
    assert spec.problem_errors(stage("stage1"), "toy") == [] and any("subfolder" in e for e in spec.problem_errors(stage("../x"), "toy"))
    tests = lambda *t: spec.problem_errors(dict(p, tests=list(t)), "toy")                                           # noqa: E731
    assert tests("toy.tests.test_toy --quick", "tests/test_toy.py") == [], "a test is a module of the problem, or a script of one that is no package yet"
    assert len(tests("tests.test_toy", "toys.tests.test_toy", "../x.py", 3)) == 4
    listed = dict(p, pythonpath=["net"])                             # the search path of a problem that is no package: refused in one that is
    assert spec.problem_errors(listed, "toy") == [] and any("pythonpath" in e for e in spec.problem_errors(listed, "toy", packaged=True))
    # directions: a guard has none of its own; score.better must be what the metric says of the score
    assert any("no 'better'" in e for e in spec.problem_errors(dict(p, guards=[{"metric": "seg.recall", "better": "low", "max_drop": 0.1}]), "toy"))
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
    cfg = spec.compose(base, {"arms": {"a": {"set": {"width": 12}, "needs": {"data_root": "E3.b"}}}}, "a", 1, "E1.a_s1")
    assert cfg["width"] == 12 and cfg["seed"] == 1 and cfg["name"] == "E1.a_s1" and cfg["out_root"] == "{runs}" and cfg["data_root"] == "{runs}/E3.b_s1"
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
    assert judge.seed_check("KEEP", "r", {"0": 0.03, "1": -0.01})[0] == "INCONCLUSIVE" and "disagree" in judge.seed_check("KEEP", "r", {"0": 0.03, "1": 0.0})[1]
    assert all(judge.seed_check(v, "r", {"0": -0.03}) == (v, "r") for v in ("CUT", "TIE", "INCONCLUSIVE"))
    # lower is better: a variant 0.05 lower than the control is a gain of +0.05; guards in both directions, an undefined number breaks its guard
    assert judge.gain_interval({"diff": -0.05, "lo": -0.08, "hi": -0.02}, -1.0) == (0.05, 0.02, 0.08)
    assert judge.standard(*judge.gain_interval({"diff": -0.05, "lo": -0.08, "hi": -0.02}, -1.0), 0.01)[0] == "KEEP"
    nums = {"m.up": {"control": 0.80, "variant": 0.78, "better": "high"}, "m.down": {"control": 10.0, "variant": 11.5, "better": "low"},
            "m.nan": {"control": 0.5, "variant": float("nan"), "better": "high"}}
    assert judge.guards_broken([{"metric": "m.up", "max_drop": 0.01}], nums) and not judge.guards_broken([{"metric": "m.up", "max_drop": 0.05}], nums)
    assert judge.guards_broken([{"metric": "m.down", "max_drop": 1.0}], nums) and not judge.guards_broken([{"metric": "m.down", "max_drop": 2.0}], nums)
    assert judge.guards_broken([{"metric": "m.nan", "min": 0.0}], nums)
    # the control: an undefined seed fails the floor and the spread
    assert judge.control_problems({"0": 0.50, "1": 0.52}, 0.3, 0.05, 1.0, "s") == []
    assert len(judge.control_problems({"0": float("nan"), "1": 0.5}, 0.3, 0.05, 1.0, "s")) == 2
    assert judge.control_problems({"0": 0.5, "1": 0.6}, None, 0.05, 1.0, "s") and judge.control_problems({"0": 0.2}, 0.3, None, 1.0, "s")
    # the rule as the snapshot holds it: a docstring, a comment or a blank line change nothing, an operator or a constant does; only the
    # names of RULE count; every name of RULE and RULE_SPEC is defined
    rule = 'BOOT = 2000  # draws\n\n\ndef standard(g, e):\n    """why"""\n\n    return g < e\n\n\ndef other():\n    return 1\n'
    reworded = rule.replace('"""why"""', '"""because"""').replace("g < e", "g < e  # band").replace("return 1", "return 2").replace("\n\n    return", "\n    return")
    assert judge.rule_of(rule, "") == judge.rule_of(reworded, "") and sorted(judge.rule_of(rule, "")) == ["judge.BOOT", "judge.standard"]
    assert judge.rule_of(rule, "") != judge.rule_of(rule.replace("g < e", "g <= e"), "") != judge.rule_of(rule.replace("2000", "300"), "")
    assert len(judge.rule_of(*judge._texts())) == len(judge.RULE) + len(spec.RULE_SPEC), "every name of the rule is defined"
    # a snapshot from before `decide` holds the rule EQUIVALENT names for its LEGACY definitions, or an unknown one
    old = 'def judge(x):\n    return standard(x)\n\n\ndef standard(x):\n    return x\n'
    real_texts, real_eq = judge._texts, dict(judge.EQUIVALENT)
    try:
        judge._texts = lambda commit=None: (old, "") if commit else real_texts()
        assert judge.rule_changes("snap") == ["the rule of a snapshot from before `decide`"]
        judge.EQUIVALENT[judge.rule_hash(judge.rule_of(old, "", judge.LEGACY, judge.LEGACY_SPEC))] = judge.rule_hash(judge.rule_of(*real_texts()))
        assert judge.rule_changes("snap") == []
    finally:
        judge._texts = real_texts
        judge.EQUIVALENT.clear()
        judge.EQUIVALENT.update(real_eq)
    # the engine's files that shape a number: every .py of Evaluation outside tests/ is named on one side; only those of ENGINE move the hash
    from research import evaluate
    engine = shutil.copytree(os.path.join(CORE, "Evaluation"), os.path.join(tmp, "engine"), ignore=shutil.ignore_patterns("__pycache__", "tests"))
    found = {os.path.relpath(os.path.join(d, f), engine).replace(os.sep, "/") for d, _, fs in os.walk(engine) for f in fs if f.endswith(".py")}
    assert not set(evaluate.ENGINE) & set(evaluate.NOT_ENGINE) and found == set(evaluate.ENGINE) | set(evaluate.NOT_ENGINE), \
        f"name every engine file in evaluate.ENGINE (shapes a number) or NOT_ENGINE: {sorted(found ^ (set(evaluate.ENGINE) | set(evaluate.NOT_ENGINE)))}"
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
    # a run that another needs: a stop request comes first, a stopped needed run stops this one (resumable), a failed one fails it
    assert worker.needed("E1.c_s0", "running", False) is None and worker.needed("E1.c_s0", "ok", True) == ""
    assert worker.needed("E1.c_s0", "failed", True).startswith("stopped") and worker.needed("E1.c_s0", "stopped", False).startswith("stopped")
    assert worker.needed("E1.c_s0", "failed", False) == "the needed run E1.c_s0 is failed"
    # decisions and the TEST log
    root = os.path.join(tmp, "repo_g")
    os.makedirs(os.path.join(root, "problems", "x"))
    json.dump(p | {"name": "x", "tests": ["hang.py"]}, open(os.path.join(root, "problems", "x", "problem.json"), "w"))
    open(os.path.join(root, "DECISIONS.md"), "w").write("# D\n## Decided\n| date | decision |\n|---|---|\n| 2026-11-27 | D7: ok |\n\n## Open\n| D8 | asked |\n")
    assert gates.decided("x", root) == {"D7"} and gates.decided_rows("x", root)["D7"] == "| 2026-11-27 | D7: ok |"
    log_path = os.path.join(root, "problems", "x", "TEST_LOG.md")
    open(log_path, "w").write("# TEST\n## Runs\n| date | run | decision | note |\n|---|---|---|---|\n| 2026-11-27 | E1.a_s0 | D8 | asked |\n| 2026-11-27 | E1.c_s0 | D7 | once |\n")
    assert "not a decided" in gates.test_refusal("x", "E1.a_s0", root)
    assert gates.test_refusal("x", "E1.c_s0", root) == ""
    assert "not named" in gates.test_refusal("x", "E1.b_s0", root)
    assert gates.is_protected("problems/x/problem.json", root) and gates.is_protected("problems/x/evaluation/adapter.py", root)
    assert gates.is_protected("champions/x/E1.a/network.json", root) and not gates.is_protected("problems/x/net/model/net.py", root)
    os.makedirs(os.path.join(root, "problems", "y"))                  # a problem whose list does not name its TEST log
    json.dump({k: v for k, v in p.items() if k != "protected"} | {"name": "y"}, open(os.path.join(root, "problems", "y", "problem.json"), "w"))
    assert gates.is_protected("problems/y/TEST_LOG.md", root) and gates.is_protected("problems/x/test_log.md", root)
    assert gates.is_protected("autoresearch/Evaluation/defaults.py", root) and not gates.is_protected("problems/x/DECISIONS.md", root)
    if os.name != "nt":
        assert hook.to_local("\\\\wsl.localhost\\Ubuntu\\home\\u\\.research\\state\\grants.json") == "/home/u/.research/state/grants.json"
    assert hook.strip_stream("C:\\x\\TEST_LOG.md::$DATA") == "C:/x/TEST_LOG.md" and hook.strip_stream("a/TEST_LOG.md:s") == "a/TEST_LOG.md"
    assert hook.strip_stream("C:/x/y.md") == "C:/x/y.md"
    assert {pat.lower() for pat in gates.ROOT_PROTECTED} <= set(hook.STATIC_PROTECTED), "the hook's static list (a broken gate module) covers the root list"
    # a step's environment: nothing of the caller's trees, the machine file and its own values; the rest (PATH) kept
    saved = dict(os.environ)
    try:
        os.environ.update(AR_PROJECT="/elsewhere", RESEARCH_EVAL_OUT="/elsewhere", RESEARCH_RUN="E9.z_s0", GIT_DIR="/elsewhere/.git")
        e = child_env(RESEARCH_RUN="E1.a_s0")
        assert not {"AR_PROJECT", "RESEARCH_EVAL_OUT", "GIT_DIR"} & set(e) and e["RESEARCH_RUN"] == "E1.a_s0" and e["RESEARCH_MACHINE"] == machine_file()
        assert e.get("PATH") == os.environ.get("PATH")
        # clean: a card names runs by from / needs and by a {runs}/<run> path in its settings
        from research import upkeep
        machine_p = os.path.join(tmp, "machine_p", "machine.json")
        os.makedirs(os.path.dirname(machine_p))
        json.dump({"data": os.path.join(tmp, "data_p"), "runs": os.path.join(tmp, "runs_p"), "python": {"gcar": sys.executable}, "gpu_slots": 0}, open(machine_p, "w"))
        os.environ.update(RESEARCH_REPO=root, RESEARCH_MACHINE=machine_p)
        os.makedirs(os.path.join(root, "problems", "x", "experiments", "E001_a"))
        write_card(os.path.join(root, "problems", "x", "experiments"), "E001_a",
                   {"id": "E1", "title": "t", "arms": {"r": {"from": "E2.c"}, "w": {"set": {"init": "{runs}/E3.b_s1"}}}})
        refs = upkeep.referenced("x")
        assert "names E3.b_s1" in upkeep.why_kept("x", "E3.b_s1", [], refs) and "names E2.c" in upkeep.why_kept("x", "E2.c_s0", [], refs), refs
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
        # a step with `gpu_mb` waits for the memory; the next one waits while the first one's start is fresh, and a stop request ends
        # that wait; a machine whose nvidia-smi cannot be asked gates nothing
        w = object.__new__(worker.Worker)
        w.rid, w.out = "E1.a_s0", os.path.join(tmp, "gated_step")
        os.makedirs(w.out)
        seen, real = [2000, 2000, 9000], (worker.visible_free, worker.BEAT_S, worker.SETTLE_S)
        try:
            worker.BEAT_S, worker.visible_free = 0, lambda env: ((seen.pop(0) if seen else 9000), 12288)
            assert w.wait_memory(6000, {}, [], 0) == 9000 and not seen, "it waits until the memory is free"
            expect_error(w.wait_memory, "its GPU has 12288 MiB", 20000, {}, [], 0)  # more than the GPU has: it fails, it does not wait for ever
            worker.SETTLE_S = 3600
            open(os.path.join(w.out, "STOP_REQUESTED"), "w").close()
            try:
                w.wait_memory(6000, {}, [], 0)
                raise AssertionError("a step that started a moment ago makes the next one wait, although the memory looks free")
            except worker.Stopped:
                pass
            worker.visible_free = lambda env: None
            assert w.wait_memory(6000, {}, [], 0) is None
            quiet = lambda text="": None                                                    # noqa: E731
            slot = lambda: worker.gpu_slots(2, 1, quiet)                                    # noqa: E731
            with slot() as s0:                                          # nvidia-smi cannot be asked: the need is reserved all the same
                assert w.wait_memory(6000, {}, s0, 2) is None and worker.reserved_mb(2, [1], "*") == [(6000, "E1.a_s0")]
            # what a running step reserved counts for the next one although the memory still looks free (a training grows after its
            # start); a slot that was left reserves nothing
            worker.visible_free, worker.SETTLE_S = lambda env: (11000, 12288), 0
            os.remove(os.path.join(w.out, "STOP_REQUESTED"))
            nxt = object.__new__(worker.Worker)
            nxt.rid, nxt.out = "E1.b_s0", os.path.join(tmp, "second_step")
            os.makedirs(nxt.out)
            with slot() as s0:
                assert w.wait_memory(7000, {}, s0, 2) == 11000
                with slot() as s1:
                    assert s1 != s0 and worker.reserved_mb(2, s1, "*") == [(7000, "E1.a_s0")] == worker.reserved_mb(2, s1, "1")
                    assert nxt.wait_memory(3000, {}, s1, 2) == 11000, "3000 beside 7000 of 12288 fit"
                    open(os.path.join(nxt.out, "STOP_REQUESTED"), "w").close()
                    try:
                        nxt.wait_memory(5000, {}, s1, 2)
                        raise AssertionError("5000 beside 7000 of 12288 must wait, whatever looks free")
                    except worker.Stopped:
                        pass
            with slot(), slot() as s1:
                assert worker.reserved_mb(2, s1, "*") == [], "the earlier holder's reservation is gone"
            with worker.gpu_slots(3, 2, quiet) as two, worker.gpu_slots(3, 1, quiet) as one:    # a step of two slots reserves once
                assert w.wait_memory(7000, {}, two, 3) == 11000
                assert worker.reserved_mb(3, one, "*") == [(7000, "E1.a_s0")] and worker.reserved_mb(3, two, "*") == []
            pinned = {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
            with slot() as s0:
                assert w.wait_memory(7000, pinned, s0, 2) == 11000
                with slot() as s1:
                    assert worker.reserved_mb(2, s1, "0") == [] and worker.reserved_mb(2, s1, "1") == worker.reserved_mb(2, s1, "*") != []
            # what a killed worker left in a slot file: nothing while the slot is free, nothing under a holder that writes nothing
            # (older code), and gone once a holder of this code takes the slot
            dead = subprocess.Popen(["true"])
            dead.wait()
            with open(worker.slot_path(0), "w") as f:
                f.write(f"run 9000 * {dead.pid} E1.dead_s0\n")
            assert worker.reserved_mb(2, [1], "*") == []
            old = os.open(worker.slot_path(0), os.O_RDWR)
            fcntl.flock(old, fcntl.LOCK_EX)
            assert worker.reserved_mb(2, [1], "*") == [], "its writer is gone"
            os.write(old, f"run 9000 * {os.getpid()} E1.live_s0\n".encode().ljust(80))
            os.lseek(old, 0, os.SEEK_SET)
            assert worker.reserved_mb(2, [1], "*") == [(9000, "E1.live_s0")], "a living writer's line counts"
            os.close(old)
            assert worker.reserved_mb(2, [1], "*") == [], "a free slot reserves nothing"
            with slot() as s0:
                assert s0 == [0] and os.path.getsize(worker.slot_path(0)) == 0
            # the step that has waited longer goes first, even where the younger one would fit
            with slot() as s0, slot() as s1:
                worker.write_slot(s0[0], "wait", 1.0, "*", "E1.a_s0")
                try:
                    nxt.wait_memory(1000, {}, s1, 2)
                    raise AssertionError("a step that waits longer is not overtaken")
                except worker.Stopped:
                    pass
                assert worker.waiting_before(2, s1, 2.0, "*") == "E1.a_s0" and worker.waiting_before(2, s0, 1.0, "*") == "", "the younger one blocks nobody"
                worker.write_slot(s0[0], "run", 1000, "*", "E1.a_s0")
                assert nxt.wait_memory(1000, {}, s1, 2) == 11000
        finally:
            worker.visible_free, worker.BEAT_S, worker.SETTLE_S = real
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
        assert made.endswith("E005_c") and sorted(os.listdir(experiments)) == [".E2.claim", "E001_a", "E003_b", "E004_other", "E005_c"], (made, os.listdir(experiments))
        # ... nor a number another chat took on its branch (folder E009 there only), in its worktree before a commit (E014) or a snapshot tag
        # holds (<tag_prefix>/E12)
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
        # research tests: a test past its timeout is killed with everything it started
        with open(os.path.join(root, "problems", "x", "hang.py"), "w") as f:
            f.write("import subprocess, time\nopen('child.pid', 'w').write(str(subprocess.Popen(['sleep', '60']).pid))\ntime.sleep(60)\n")
        t = upkeep.tests("x", timeout=2)
        child = int(open(os.path.join(root, "problems", "x", "child.pid")).read())
        assert not t["passed"] and "timed out" in t["tests"][0]["last"] and ended(child), (t, child)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    # a card may only gain seeds after its start; nested settings merge key by key; results scored differently are not comparable
    assert spec.same_rule(card, dict(card, seeds=[0, 1, 2])) and not spec.same_rule(card, dict(card, seeds=[1, 0])) and not spec.same_rule(card, dict(card, prediction=0.1))
    assert spec.merged({"m": {"a": 1, "b": 2}, "c": 3}, {"m": {"b": 5}}) == {"m": {"a": 1, "b": 5}, "c": 3}
    assert spec.unknown_settings({"m": {"x": 1}}, {"m": {"a": 1}}) == ["m.x"]
    r = {"split": "val", "frames": 160, "evaluation": {"gt": "g1", "evaluator": "e1", "metrics": ["seg"]}}
    assert judge.incomparable([{"result": r}, {"result": r}]) == []
    assert any("ground truth" in x for x in judge.incomparable([{"result": r}, {"result": dict(r, evaluation=dict(r["evaluation"], gt="g2"))}]))
    # what a record holds only since it is kept (signature, engine, torch / CUDA, scene list): compared where both hold it, else a warning
    # (none for the scene list, which only some sources name); an engine of an older record is read from its identity
    full = dict(r["evaluation"], gt_signature="s1", engine="e1", runtime={"torch": "2.8"}, scenes_hash="h1")
    for key, other in (("gt_signature", "s2"), ("engine", "e2"), ("runtime", {"torch": "2.9"}), ("scenes_hash", "h2")):
        name = next(n for n, k, _ in judge.RECORDED if k == key)
        held = lambda rid, **ev: {"run": rid, "result": dict(r, evaluation={k: v for k, v in dict(full, **ev).items() if v is not None})}   # noqa: E731
        assert judge.incomparable([held("E1.a_s0"), held("E1.c_s0")]) == [] and judge.unrecorded([held("E1.a_s0"), held("E1.c_s0")]) == []
        assert any(name in x for x in judge.incomparable([held("E1.a_s0"), held("E1.c_s0", **{key: other})])), key
        assert judge.incomparable([held("E1.a_s0"), held("E1.c_s0", **{key: None})]) == [], key
        said = judge.unrecorded([held("E1.a_s0"), held("E1.c_s0", **{key: None})])
        assert said == [] if key == "scenes_hash" else (len(said) == 1 and name in said[0] and "E1.c_s0" in said[0]), (key, said)
    old_engine = {"run": "E1.c_s0", "result": dict(r, identity={"engine": "e2"})}    # an older record: the identity's hash of every engine file
    assert judge.incomparable([old_engine, {"run": "E1.a_s0", "result": dict(r, evaluation=dict(r["evaluation"], engine="e1"))}]) == []
    # a GPU slot's device: with several GPUs slot k takes device k modulo their number; with one or none the environment stays as it is
    two = {"CUDA_VISIBLE_DEVICES": "2,3"}
    assert [worker.gpu_env(k, two) for k in (0, 1, 2)] == [{"CUDA_VISIBLE_DEVICES": d} for d in ("2", "3", "2")]
    assert all(worker.gpu_env(1, {"CUDA_VISIBLE_DEVICES": one}) == {} for one in ("0", "", "-1"))
    assert worker.gpu_env(1, {}, lambda: ["0", "1"]) == {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    assert worker.gpu_env(1, {}, lambda: ["0"]) == {} and worker.gpu_env(0, {}, lambda: []) == {}
    assert worker.gpu_env(1, {"CUDA_VISIBLE_DEVICES": "0,-1"}) == {} and worker.gpu_env(1, {"CUDA_VISIBLE_DEVICES": "-1,0"}) == {}
    assert worker.gpu_env(1, {"CUDA_VISIBLE_DEVICES": "4,7,-1,9"}) == {"CUDA_VISIBLE_DEVICES": "7"}
    # a step's `gpu_mb`: it waits for the memory and for a step that started a moment ago; its own devices count only when their numbers
    # are nvidia-smi's, else every GPU; a machine that cannot be asked gates nothing
    table = lambda: worker.parse_free("0, 11000, 12288\n1, 3000, 24576\nnot a row\n1, 2\n")                              # noqa: E731
    assert table() == {"0": (11000, 12288), "1": (3000, 24576)} and worker.parse_free("") == {}
    assert worker.visible_free({}, table) == (3000, 12288) and worker.visible_free({"CUDA_VISIBLE_DEVICES": "0"}, table) == (3000, 12288)
    assert worker.visible_free({"CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, table) == (11000, 12288)
    assert worker.visible_free({"CUDA_VISIBLE_DEVICES": "1,0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, table) == (3000, 12288)
    assert worker.visible_free({"CUDA_VISIBLE_DEVICES": "7", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, table) == (3000, 12288) and worker.visible_free({}, dict) is None
    assert worker.memory_wait(6000, 11000, 1e9) == "" and worker.memory_wait(6000, 6000, worker.SETTLE_S) == "" and worker.memory_wait(6000, 11000, -5.0) == ""
    assert "MiB" in worker.memory_wait(6000, 5999, 1e9) and "started" in worker.memory_wait(6000, 11000, worker.SETTLE_S - 1)
    gated = lambda **keys: [e for e in spec.problem_errors(dict(p, steps=dict(p["steps"], train=dict(p["steps"]["train"], **keys)))) if "gpu_mb" in e]   # noqa: E731
    assert gated(gpus=1, gpu_mb=6000) == [] and gated(gpu_mb=6000) and gated(gpus=1, gpu_mb=0) and gated(gpus=1, gpu_mb="6000")
    # a run's need: its config's gpu_mb.<step> (an arm may raise it), else the step's of problem.json; held_device names one certain GPU
    step = {"gpus": 1, "gpu_mb": 8000}
    assert [spec.gpu_need(c, "train", step) for c in ({}, {"gpu_mb": None}, {"gpu_mb": {"train": None}}, {"gpu_mb": {"train": 7500}})] == [8000] * 3 + [7500]
    assert spec.gpu_need({"gpu_mb": {"other": 1}}, "train", {"gpus": 1}) == 0
    wrong = lambda table: spec.gpu_mb_errors({"gpu_mb": table}, {"train": step, "evaluate": {}}, "")      # noqa: E731
    assert wrong({}) == [] == wrong({"train": 5000}) == wrong({"train": None}) == spec.gpu_mb_errors({}, {}, "")
    assert all(wrong(t) for t in ({"evaluate": 5000}, {"nosuch": 5000}, {"train": 0}, {"train": "5000"}, {"train": True}, [5000]))
    same = spec._same_as_control({"control": "c", "arms": {"c": {}, "m": {"set": {"gpu_mb": {"train": 7500}}}}}, {"gpu_mb": {"train": None}})
    assert len(same) == 1 and "the same settings" in same[0], same                            # more memory alone changes nothing that is compared
    assert worker.held_device({}) == "*" == worker.held_device({"CUDA_VISIBLE_DEVICES": "1"}) == worker.held_device({"CUDA_VISIBLE_DEVICES": "0,1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    assert worker.held_device({"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}) == "1"
    beside = lambda need: worker.memory_wait(need, 11000, 1e9, 12288, [(7000, "E1.a_s0")])        # noqa: E731
    assert beside(12288 - worker.HEADROOM_MB - 7000) == "" and "reserved by E1.a_s0" in beside(12288 - worker.HEADROOM_MB - 6999)
    assert worker.memory_wait(12000, 12288, 1e9, 12288) == "", "a step alone may take the whole GPU"
    scored_by_the_snapshot(tmp, p, card)
    packages(tmp)
    for tool, said in (("topic_table.py --selftest", "topic_table selftest passed"), ("code_digest.py selftest", "selftest ok")):
        name, *args = tool.split()
        r = subprocess.run([sys.executable, os.path.join(CORE, "literature", name), *args], capture_output=True, text=True, timeout=300)
        assert r.returncode == 0 and said in r.stdout, (tool, r.stdout[-1500:], r.stderr[-1500:])
    say("parts: schemas and typos, compose, run ids, the standard rule, the control check, kill rules, a needed run, decisions, the TEST log, "
        "protected paths, stream names, a step's environment, the references clean keeps, experiment numbers, a test past its timeout, a GPU "
        "slot's device, GPU memory needs and reservations, the snapshot's card, the module path of a package and of a problem that is none yet, the style check of a package "
        "(every planted violation found), the literature tools' own tests")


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
    assert module_path(root, "old") == join([old, os.path.join(old, "net"), os.path.join(old, "net/prep")] + shared), "no package: the list of before"
    open(os.path.join(old, "__init__.py"), "w").close()
    assert module_path(root, "old") == join([os.path.join(root, "problems")] + shared), "a package: problems/ instead, whatever problem.json lists"
    good = {"steps": {"train": {"run": ["{python}", "-P", "-m", "pk.a.m", "{config}"]}, "evaluate": {"run": "evaluate"}}, "tests": ["pk.a.n --quick"]}
    clean = {"__init__.py": "", "a/__init__.py": "", "a/n.py": "import json\n\nimport pk.a.m\nfrom pk.a import m\nfrom pk.a.m import X\n",
             "a/m.py": '"""PYTHONPATH in a docstring is prose"""\nimport os\n\nX = 1\n\n\ndef go():\n    os.chdir("/")\n\n\nif __name__ == "__main__":\n    os.chdir("/")\n',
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
               (n, "from problems.pk.a import m\n", "through the repository"), (n, "import autoresearch.Evaluation\n", "through the repository"),
               (n, "from old.a import m\n", "another problem's package"), (n, "from pk.b import x\n", "no such module"),
               (n, "import sys\nsys.path.insert(0, 'x')\n", "sys.path"), (n, "import site\nsite.addsitedir('x')\n", "addsitedir"),
               (n, "import os\nenv = dict(os.environ, PYTHONPATH='x')\n", "PYTHONPATH"),
               (n, "import importlib.util\nspec = importlib.util.spec_from_file_location('m', 'p')\n", "spec_from_file_location"),
               (n, "import runpy\n\n\ndef go():\n    runpy.run_path('p')\n", "run_path"), (n, "import imp\n", "the module imp"),
               (n, "import sys as s\ns.path.insert(0, 'x')\n", ": sys.path:"), (n, "import os\nos.sys.path.insert(0, 'x')\n", "os.sys.path"),
               (n, "from sys import path\npath.insert(0, 'x')\n", ": sys.path:"), (n, "import runpy as r\n\n\ndef go():\n    r.run_path('p')\n", "runpy.run_path"),
               (n, "from importlib.machinery import SourceFileLoader\nm = SourceFileLoader('m', 'p')\n", "SourceFileLoader"),
               (n, "import pk\npk.__path__.append('x')\n", "pk.__path__"), (n, "CMD = 'PYTHONPATH=x python t.py'\n", "PYTHONPATH"),
               (n, "import importlib\nm = importlib.import_module('a.m')\n", "import of a.m is from the problem folder"),
               (n, "from os import chdir\nchdir('/')\n", "os.chdir at import time"), (n, "from pk.a import nope\n", "import of pk.a is no such module"),
               ("a/json.py", "X = 1\n", "import of json is flat"),              # a module of the tree named like one of the standard library
               (n, "import os\nos.chdir('/')\n", "os.chdir at import time"), ("a/b/c.py", "X = 1\n", "a/b/: modules and no __init__.py"),
               ("a/__init__.py", "X = 1\n", "a/__init__.py: not empty"), ("problem.json", dict(good, pythonpath=["a"]), "pythonpath"),
               ("problem.json", dict(good, steps={"train": {"run": ["{python}", "a/m.py", "{config}"]}}), "steps.train"),
               ("problem.json", dict(good, steps={"train": {"run": ["{python}", "-m", "pk.a.m"]}}), "steps.train"),
               ("problem.json", dict(good, tests=["a/n.py --quick"]), "tests: 'a/n.py --quick'")]
    for rel_, text, want in planted:
        found = pkgcheck.check(package(**{rel_: text}))
        assert len(found) == 1 and want in found[0], (rel_, text, want, found)
    passes = ("import sys\nsys.path.insert(0, 'x')  # path work: the clone of a foreign code base\n",       # a marked line may
              "HELP = 'PYTHONPATH is what research gives'\n",                                               # a text that only mentions the name
              "import numpy.m\nfrom m.zoo import x\n")                                                      # another package's m: no module of this tree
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
    started = lambda cmd: subprocess.run(cmd, cwd=os.path.join(tmp, "shadow"), env=dict(os.environ, PYTHONPATH=os.path.join(tmp, "real")),        # noqa: E731
                                         capture_output=True, text=True).stdout.strip()
    assert started(step) == "REAL" and started([w for w in step if w != "-P"]) == "SHADOW", (step, started(step))
    for module in ("worker", "judge", "upkeep", "report"):
        source = open(os.path.join(CORE, "research", f"{module}.py"), encoding="utf-8").read()
        assert "core_step(" in source and '"-m", "research.' not in source, f"research/{module}.py starts a step of the core without paths.core_step"
    # what is loaded: every module once and under its package's name; a module reached from the problem folder as well is named
    loaded = lambda first, *roots: subprocess.run(                                                                   # noqa: E731
        [sys.executable, "-P", "-c", f"{first}; from research import pkgcheck; print(pkgcheck.identity_errors({package()!r}))"],
        env=dict(os.environ, PYTHONPATH=join([*roots, os.path.join(root, "problems"), CORE])), capture_output=True, text=True, check=True).stdout.strip()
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

    try:                                                         # RESEARCH_CODE: this checkout, which the core of this process is loaded from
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
        assert sorted(os.listdir(os.path.join(run_dir, "eval", "results")) + os.listdir(os.path.join(run_dir, "eval", "suite", "quant"))) == ["other", "other"]
        # the guard names the problem's own package and the shared ones, by their files; a module below the snapshot and other names pass
        for name, file in (("toy.leak", "/elsewhere/problems/toy/leak.py"), ("toy.fine", os.path.join(REPO, "problems", "toy", "fine.py")), ("toyish", "/elsewhere/toyish.py")):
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


def ended(pid: int, seconds: float = 5.0) -> bool:
    """has the process ended (gone or a zombie) within some seconds?"""
    end = time.time() + seconds
    while time.time() < end:
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                if f.read().rsplit(")", 1)[-1].split()[0] in ("Z", "X"):
                    return True
        except FileNotFoundError:
            return True
        time.sleep(0.1)
    return False


# ------------------------------------------------------------------------------------------------ the chain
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
        f.write("".join(json.dumps(r) + "\\n" for r in ({"step": 10, "total": 0.1}, [1, 2], {"step": 15, "total": "n/a"}, {"step": 20, "total": 0.9})))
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


def make_repo(tmp: str) -> str:
    root = os.path.join(tmp, "repo")
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "temp", "eval_out", "state", "history")
    for d in ("research", "Evaluation", "trainkit", "templates", "reporter", "literature"):
        shutil.copytree(os.path.join(CORE, d), os.path.join(root, "autoresearch", d), ignore=skip)
    toy = os.path.join(root, "problems", "toy")
    shutil.copytree(os.path.join(REPO, "problems", "toy"), toy, ignore=shutil.ignore_patterns("__pycache__", "experiments", "ledger.csv"))
    prob = json.load(open(os.path.join(toy, "problem.json"), encoding="utf-8"))
    module = ["{python}", "-P", "-m"]                             # the probes are modules of the toy, started as its own steps are
    prob["steps"]["stage"] = {"run": [*module, "toy.stage_probe", "{run_dir}"], "dir": "stage1", "note": "selftest: a step with its own folder"}
    for name, gpus in (("one", 1), ("all", 2)):
        prob["steps"][name] = {"run": [*module, "toy.device_probe", "{run_dir}", f"{name}.txt"], "gpus": gpus, "note": "selftest: a GPU step"}
    prob["steps"]["one"]["gpu_mb"] = 1                           # selftest: the step asks for free GPU memory before it starts
    json.dump(prob, open(os.path.join(toy, "problem.json"), "w", encoding="utf-8"), indent=1)
    base = json.load(open(os.path.join(toy, prob["config"]), encoding="utf-8"))
    json.dump(dict(base, gpu_mb={"one": None}), open(os.path.join(toy, prob["config"]), "w", encoding="utf-8"), indent=1)   # an arm may raise it
    for name, text in (("stage_probe.py", STAGE_PROBE), ("device_probe.py", DEVICE_PROBE)):
        with open(os.path.join(toy, name), "w", encoding="utf-8") as f:
            f.write(text)
    with open(os.path.join(root, "DECISIONS.md"), "w", encoding="utf-8") as f:
        f.write("# Decisions\n\n## Decided\n| date | decision |\n|---|---|\n| 2026-11-27 | D1: the selftest's owner says yes |\n\n## Open\n| id | question |\n|---|---|\n")
    with open(os.path.join(root, "problems", "toy", "TEST_LOG.md"), "w", encoding="utf-8") as f:
        f.write("# TEST log\n\n## Runs\n| date | run | decision | note |\n|---|---|---|---|\n")
    with open(os.path.join(root, ".gitignore"), "w") as f:
        f.write("__pycache__/\n*.pyc\n")
    for cmd in (["git", "init", "-q"], ["git", "config", "user.name", "research selftest"], ["git", "config", "user.email", "selftest@example.invalid"],
                ["git", "add", "-A"], ["git", "commit", "-qm", "selftest repository"]):
        subprocess.run(cmd, cwd=root, check=True, capture_output=True)
    return root


def card_text(card: dict) -> str:
    return f"# {card['id']} {card['title']}\n\n```json card\n{json.dumps(card, indent=1)}\n```\n\n## Conclusion\n"


def write_card(root: str, folder: str, card: dict) -> None:
    with open(os.path.join(root, folder, "experiment.md"), "w", encoding="utf-8") as f:
        f.write(card_text(card))


def wait(root: str, folder: str, rids, states=("ok", "failed", "killed", "stopped"), seconds=900) -> dict:
    end = time.time() + seconds
    got = {}
    while time.time() < end:
        for rid in rids:
            try:
                got[rid] = json.load(open(os.path.join(root, folder, "runs", rid, "run.json"), encoding="utf-8"))["status"]
            except (OSError, ValueError, KeyError):
                got[rid] = "none"
        if all(s in states for s in got.values()):
            return got
        time.sleep(1)
    raise AssertionError(f"runs did not end in {seconds} s: {got}")


def run_trace(tmp: str, root: str, folder: str, rid: str) -> str:
    """what a failed run left: its record and the tails of its logs (for an assertion message)"""
    out = []
    for path in [os.path.join(root, folder, "runs", rid, "run.json")] + sorted(glob.glob(os.path.join(tmp, "runs", "toy", rid, "*.log"))):
        try:
            out.append(f"--- {os.path.basename(path)}\n" + open(path, encoding="utf-8", errors="replace").read()[-1500:])
        except OSError as e:
            out.append(f"--- {path}: {e}")
    return "\n".join(out)


def chain(tmp: str) -> None:
    root = make_repo(tmp)
    machine = os.path.join(tmp, "machine", "machine.json")
    os.makedirs(os.path.dirname(machine))
    json.dump({"data": os.path.join(tmp, "data"), "runs": os.path.join(tmp, "runs"), "python": {"gcar": sys.executable}, "gpu_slots": 2}, open(machine, "w"))
    core = os.path.join(root, "autoresearch")
    env = dict(os.environ, RESEARCH_MACHINE=machine, PYTHONPATH=core, RESEARCH_TMP_CORE=core)
    for k in ("RESEARCH_REPO", "RESEARCH_RUN", "RESEARCH_RECORD", "RESEARCH_HOLDOUT_RUN", "RESEARCH_RUNS", "RESEARCH_DATA"):
        env.pop(k, None)
    quick = {"steps": 60, "eval_every": 60, "save_every": 30, "log_every": 10, "threads": 1}
    # E1: two arms, two seeds
    e1 = json.loads(research(["new", "toy", "width", "width of the network"], env).stdout)["folder"]
    assert e1 == "problems/toy/experiments/E001_width", e1
    blank = json.loads(research(["check", "toy", "E1"], env, ok=(1,)).stdout)["errors"]     # the unwritten card: check exits 1
    assert any("template's text" in e for e in blank) and any("same settings" in e for e in blank), blank
    assert "a typo" not in blank and "no problem" in research(["hold", "toyy", "a typo"], env, ok=(1,)).stderr
    card = {"id": "E1", "title": "width", "question": "does a wider network find the disc better?", "hypothesis": "more channels, better masks",
            "prediction": 0.05, "control": "c", "seeds": [0, 1],
            "arms": {"c": {"set": {**quick, "steps": 300, "width": 8}}, "a": {"set": {**quick, "steps": 300, "width": 12}}},
            "rule": {"boot": 300}, "kill": [{"metric": "total", "after_step": 10, "above": 100.0}]}
    write_card(root, e1, card)
    assert json.loads(research(["check", "toy", "E1"], env).stdout)["errors"] == []
    with open(os.path.join(root, "notes.md"), "w", encoding="utf-8") as f:          # commit: a path named from the top, run from autoresearch/
        f.write("a note\n")
    assert json.loads(research(["commit", "notes.md", "-m", "a note"], env).stdout)["commit"] != "nothing changed"
    assert subprocess.run(["git", "log", "-1", "--format=%s"], cwd=root, capture_output=True, text=True).stdout.strip() == "a note"
    typo = research(["commit", "no/such.md", "-m", "a typo"], env, ok=(1,))
    assert "no such path" in typo.stdout + typo.stderr, typo
    net_py = os.path.join(root, "problems", "toy", "net", "model", "net.py")
    keep = open(net_py, encoding="utf-8").read()
    open(net_py, "a", encoding="utf-8").write("# a half-done edit of another chat, which also breaks the package style\nimport sys\nsys.path.insert(0, 'x')\n")
    dirty = json.loads(research(["check", "toy", "E1"], env, ok=(1,)).stdout)["errors"]
    assert any("not committed" in e and "problems/toy/net/model/net.py" in e for e in dirty), dirty
    assert any("package style" in e and "net/model/net.py" in e and "sys.path" in e for e in dirty), dirty
    assert "not committed" in research(["start", "toy", "E1"], env, ok=(1,)).stderr
    open(net_py, "w", encoding="utf-8").write(keep)
    reading = os.path.join(root, "problems", "toy", "literature", "topics", "discs")      # a note being written never blocks a run
    os.makedirs(reading)
    with open(os.path.join(reading, "overview.md"), "w", encoding="utf-8") as f:
        f.write("# Overview, half written\n")
    assert json.loads(research(["check", "toy", "E1"], env).stdout)["errors"] == []
    started = json.loads(research(["start", "toy", "E1"], env).stdout)
    assert sorted(started["started"]) == ["E1.a_s0", "E1.a_s1", "E1.c_s0", "E1.c_s1"] and started["tag"] == "toy/E1", started
    snap = subprocess.run(["git", "rev-parse", "toy/E1^{commit}"], cwd=root, capture_output=True, text=True).stdout.strip()
    assert snap and subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip() != snap
    # from here until after the judge the checkout's network module raises (uncommitted): neither the runs nor the judge's computation import it
    open(net_py, "a", encoding="utf-8").write("raise RuntimeError('the working tree was imported')\n")
    st = wait(root, e1, started["started"])
    assert set(st.values()) == {"ok"}, (st, run_trace(tmp, root, e1, "E1.c_s0"))
    rec_a0 = os.path.join(root, e1, "runs", "E1.a_s0", "result.json")
    res = json.load(open(rec_a0))
    assert res["identity"]["commit"] == snap and res["split"] == "val" and res["frames"] == 160 and "seg.iou" in res["numbers"], res
    say(f"start: one snapshot {started['tag']}, four runs from it while the working tree's network raises, results (E1.a_s0 IoU {res['score']['value']:.3f})")
    # a second start of the same experiment starts nothing and keeps the tag
    again = json.loads(research(["start", "toy", "E1"], env).stdout)
    assert again["started"] == [] and len(again["skipped"]) == 4 and again["commit"] == snap[:12]
    # the card may not change after its start
    text = open(os.path.join(root, e1, "experiment.md")).read()
    write_card(root, e1, dict(card, rule={"boot": 300, "min_effect": 0.5}))
    assert any("changed since its snapshot" in e for e in json.loads(research(["check", "toy", "E1"], env, ok=(1,)).stdout)["errors"])
    assert "changed since its snapshot" in research(["judge", "toy", "E1"], env, ok=(1,)).stderr
    assert "no run E1.zz_s0" in research(["stop", "toy", "E1.zz_s0"], env, ok=(1,)).stderr
    assert "numbers, comma separated" in research(["start", "toy", "E1", "--seeds", "abc"], env, ok=(1,)).stderr
    open(os.path.join(root, e1, "experiment.md"), "w").write(text + "\nThe conclusion may be written; the card block may not change.\n")
    v = json.loads(research(["judge", "toy", "E1", "--write"], env).stdout)
    arm = v["arms"]["a"]
    assert arm["verdict"] in ("KEEP", "TIE", "CUT", "INCONCLUSIVE") and len(arm["interval"]) == 2 and v["records_commit"] and v["snapshot"] == snap, v
    assert v["boot"] == 300 and "rule_changed" not in v and v["judge_code"]["rule"], v
    # the standard rule as the snapshot holds it: today's judge.py with another rule refuses; by hand, with a reason, it judges and says so
    judge_py = os.path.join(core, "research", "judge.py")
    keep_judge = open(judge_py, encoding="utf-8").read()
    assert keep_judge.count("if abs(gain) < e:") == 1
    open(judge_py, "w", encoding="utf-8").write(keep_judge.replace("if abs(gain) < e:", "if abs(gain) <= e:"))
    why = ["--rule-changed", "the selftest accepts it"]
    try:
        changed = research(["judge", "toy", "E1"], env, ok=(1,)).stderr
        undecided = research(["judge", "toy", "E1", *why, "--decision", "D2"], env, ok=(1,)).stderr
        by_hand = json.loads(research(["judge", "toy", "E1", *why, "--decision", "D1"], env).stdout)
    finally:
        open(judge_py, "w", encoding="utf-8").write(keep_judge)
    assert "rule changed since the snapshot toy/E1 (judge.standard)" in changed and "--decision D<n>" in changed, changed
    assert "'D2' is not a decided one" in undecided, undecided
    assert by_hand["rule_changed"] == {"changed": ["judge.standard"], "reason": "the selftest accepts it", "decision": "D1"}, by_hand.get("rule_changed")
    assert by_hand["judge_code"]["rule"] != v["judge_code"]["rule"] and by_hand["arms"]["a"]["gain"] == arm["gain"]
    log = subprocess.run(["git", "log", "-1", "--name-only", "--format=%s"], cwd=root, capture_output=True, text=True).stdout
    assert "verdict" in log and "problems/toy/ledger.csv" in log and "verdict.json" in log, log
    assert json.loads(research(["index", "toy", "--check"], env).stdout)["current"]
    say(f"judge: {arm['verdict']} (gain {arm['gain']:+.3f} [{arm['interval'][0]:+.3f}, {arm['interval'][1]:+.3f}]), verdict.json, ledger, one commit; "
        "a standard rule other than the snapshot's refuses, by hand it judges with the reason in the verdict")
    open(net_py, "w", encoding="utf-8").write(keep)                  # the working tree is whole again
    foreign_code(tmp, root, env, snap, rec_a0)
    code = os.path.join(tmp, "runs", "toy", "_code", snap[:12])
    toy_code, run_a0 = os.path.join(code, "problems", "toy"), os.path.join(tmp, "runs", "toy", "E1.a_s0")
    from research.paths import module_path
    # adopt (by hand when it was no KEEP): the anchor evaluates again with the working tree's code and must agree bit for bit; an anchor test
    # that dies (here: a record is missing) puts the base config back
    by_hand = [] if arm["verdict"] == "KEEP" else ["--by-hand", "the selftest adopts whatever won"]
    base_json = os.path.join(root, "problems", "toy", "training", "configs", "base.json")
    before = open(base_json, encoding="utf-8").read()
    if arm["verdict"] != "KEEP":                                 # a KEEP written into verdict.json by hand does not come out of the records
        verdict_json = os.path.join(root, e1, "verdict.json")
        judged = open(verdict_json, encoding="utf-8").read()
        forged = json.loads(judged)
        forged["arms"]["a"]["verdict"] = "KEEP"
        json.dump(forged, open(verdict_json, "w", encoding="utf-8"))
        refused = research(["adopt", "toy", "E1", "a", "--decision", "D1"], env, ok=(1,)).stderr
        assert "does not come out of the records" in refused and open(base_json, encoding="utf-8").read() == before, refused[-2000:]
        open(verdict_json, "w", encoding="utf-8").write(judged)
    anyway = ["--by-hand", "the selftest looks at what comes after the verdict"]     # a KEEP would be judged again first
    os.replace(rec_a0, rec_a0 + ".away")
    died = research(["adopt", "toy", "E1", "a", "--decision", "D1", *anyway], env, ok=(1,))
    os.replace(rec_a0 + ".away", rec_a0)
    assert "anchor test of E1.a_s0 did not run" in died.stderr and open(base_json, encoding="utf-8").read() == before, died.stderr[-2000:]
    run_a1 = os.path.join(tmp, "runs", "toy", "E1.a_s1")
    os.replace(run_a1, run_a1 + ".away")                             # a seed's run folder is gone: refused before anything is written
    gone = research(["adopt", "toy", "E1", "a", "--decision", "D1", *anyway], env, ok=(1,)).stderr
    assert "run folders of E1.a_s1 are gone" in gone, gone[-2000:]
    os.replace(run_a1 + ".away", run_a1)
    branch = subprocess.run(["git", "symbolic-ref", "--short", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "checkout", "-q", "--detach"], cwd=root, check=True)       # the anchor test passes, the commit fails: all put back
    late = research(["adopt", "toy", "E1", "a", "--decision", "D1", *anyway], env, ok=(1,))
    subprocess.run(["git", "checkout", "-q", branch], cwd=root, check=True)
    assert "detached" in late.stderr and open(base_json, encoding="utf-8").read() == before and not os.path.exists(os.path.join(root, "champions", "toy")), late.stderr[-2000:]
    ad = json.loads(research(["adopt", "toy", "E1", "a", "--decision", "D1", *by_hand], env).stdout)
    champ = json.load(open(os.path.join(root, "champions", "toy", "champions.json")))
    assert ad["champion"] == "E1.a" and champ["champion"] == "E1.a" and ad["commit"]
    assert json.load(open(os.path.join(root, "problems", "toy", "training", "configs", "base.json")))["width"] == 12
    expect = research(["adopt", "toy", "E1", "a", "--decision", "D2"], env, ok=(1,)).stderr
    assert "not a decided decision" in expect
    say("adopt: a failed anchor test, a missing run folder or a failed commit leave base config and champions/; anchor test passed, "
        "champions/toy/ written, the arm's settings in the base config, one commit; an undecided decision is refused")
    # the champion as `research tests` sees it: base config = recipe, the README = what the records give
    top = os.path.join(root, "champions", "toy")
    page_path = os.path.join(top, "README.md")
    page = open(page_path, encoding="utf-8").read()
    facts = json.load(open(os.path.join(top, "E1.a", "network.json"), encoding="utf-8"))
    assert facts["recipe"]["width"] == 12 and "_about" not in facts["recipe"] and ad["settings"]["width"] == 12, (facts["recipe"], ad)
    assert "| champion | `E1.a` |" in page and "seg.iou" in page and "experiments/E001_width/experiment.md" in page and "its runs trained them" in page, page
    log = subprocess.run(["git", "log", "-1", "--name-only", "--format=%s"], cwd=root, capture_output=True, text=True).stdout
    assert "champions/toy/README.md" in log and "problems/toy/training/configs/base.json" in log, log
    own = lambda ok=(0,): research(["tests", "toy", "--only", "champion"], env, ok=ok)                    # noqa: E731
    assert len(json.loads(own().stdout)["tests"]) == 2
    adopted = open(base_json, encoding="utf-8").read()
    json.dump(dict(json.loads(adopted), width=10), open(base_json, "w", encoding="utf-8"))
    assert "width: 10 in the config, 12 in the champion" in own((1,)).stderr
    network = os.path.join(top, "E1.a", "network.json")                      # facts of before the recipe was kept: the runs' configs stand for it
    keep_net = open(network, encoding="utf-8").read()
    json.dump({k: v for k, v in facts.items() if k != "recipe"}, open(network, "w", encoding="utf-8"))
    assert "width: 10 in the config, 12 in the champion" in own((1,)).stderr
    open(network, "w", encoding="utf-8").write(keep_net)
    open(base_json, "w", encoding="utf-8").write(adopted)
    open(page_path, "a", encoding="utf-8").write("edited by hand\n")
    assert "not what the records give" in own((1,)).stderr
    assert "not a decided" in research(["champions", "toy", "--decision", "D2"], env, ok=(1,)).stderr
    assert json.loads(research(["champions", "toy", "--decision", "D1"], env).stdout)["commit"] == "", "the same text as committed: no commit"
    assert open(page_path, encoding="utf-8").read() == page
    own()
    outside = dict(os.environ)                                      # two rules asked in this process: what a review hashes, an import without --recipe
    os.environ.update(env, RESEARCH_REPO=root)
    try:
        from research import adopt as ad_rules
        e1_card = ad_rules._card("toy", "E1")
        assert sorted(ad_rules._looked_at("toy", "E1", "a", e1_card)) == ["E1.a_s0", "E1.a_s1", "E1.c_s0", "E1.c_s1"]
        settings, why = ad_rules._base_settings("toy", {"set": {"init": "{runs}/E1.a_s0"}}, None, [])
        assert settings == {} and why.startswith("the arm takes weights"), why
    finally:
        os.environ.clear()
        os.environ.update(outside)
    json.dump(dict(json.loads(adopted), keep=4), open(base_json, "w", encoding="utf-8"))       # an open change: never committed along
    open_base = open(base_json, encoding="utf-8").read()
    held = {path: open(path, "rb").read() for path in (network, os.path.join(top, "champions.json"), page_path)}
    half = json.loads(research(["adopt", "toy", "E1", "a", "--decision", "D1", *anyway], env).stdout)
    assert "not committed" in half["recipe_open"] and open(base_json, encoding="utf-8").read() == open_base, half
    assert "base.json" not in subprocess.run(["git", "log", "-1", "--name-only", "--format="], cwd=root, capture_output=True, text=True).stdout
    for path, data in held.items():
        open(path, "wb").write(data)
    open(base_json, "w", encoding="utf-8").write(adopted)
    research(["commit", "champions/toy", "-m", "the champion as before"], env)
    assert "layer" in research(["adopt", "toy", "E1", "a", "--decision", "D1", *anyway, "--recipe", '{"layer": 1}'], env, ok=(1,)).stderr
    assert open(base_json, encoding="utf-8").read() == adopted
    json.dump(dict(json.loads(adopted), keep=5), open(base_json, "w", encoding="utf-8"))       # the base config moved on since the runs
    research(["commit", "problems/toy/training/configs/base.json", "-m", "keep more checkpoints"], env)
    moved_base = open(base_json, encoding="utf-8").read()
    held = {path: open(path, "rb").read() for path in (network, os.path.join(top, "champions.json"), page_path)}
    moved = json.loads(research(["adopt", "toy", "E1", "a", "--decision", "D1", *anyway, "--no-commit"], env).stdout)
    assert "keep: 5 in the config, 1 in the runs" in moved["recipe_open"] and moved["settings"] == {}, moved      # declared, the files stay
    assert open(base_json, encoding="utf-8").read() == moved_base and json.load(open(network, encoding="utf-8"))["recipe"] is None
    own()
    for path, data in held.items():
        open(path, "wb").write(data)
    again = json.loads(research(["adopt", "toy", "E1", "a", "--decision", "D1", *anyway, "--recipe", '{"keep": 3}'], env).stdout)
    assert again["settings"]["keep"] == 3 and again["settings"]["width"] == 12 and not again["recipe_open"], again
    assert json.load(open(base_json, encoding="utf-8"))["keep"] == 3 and again["commit"], again
    say("champion: facts hold the recipe, the README comes from the records; tests fail on a base config or a README that says something else; "
        "an adoption on a base config the runs did not run declares the champion with an open recipe and leaves the file")
    # E2: an untrained control -> INVALID
    e2 = json.loads(research(["new", "toy", "broken_control", "a control that did not train"], env).stdout)["folder"]
    write_card(root, e2, {"id": "E2", "title": "broken control", "question": "q", "hypothesis": "h", "prediction": 0.1, "control": "c", "seeds": [0],
                          "arms": {"c": {"set": {**quick, "steps": 1, "lr": 1e-9, "warmup": 1, "save_every": 1, "eval_every": 1}}, "a": {"set": quick}}, "rule": {"boot": 200}})
    wait(root, e2, json.loads(research(["start", "toy", "E2"], env).stdout)["started"])
    v2 = json.loads(research(["judge", "toy", "E2", "--write"], env).stdout)
    assert v2["arms"]["a"]["verdict"] == "INVALID" and "floor" in v2["arms"]["a"]["reason"], v2
    assert v2["judge_code"]["files"] and "autoresearch/research/compute.py" in v2["judge_code"]["from_snapshot"], v2["judge_code"]
    say("an untrained control makes the verdict INVALID, not KEEP")
    # E3: a kill rule fires; E5 (next to it): a kill rule on a later row of a step that writes into its own folder (problem.json "dir"), the
    # stop through CONTROL there (exit 75); E4: stop and resume
    e3, e4, e5 = (json.loads(research(["new", "toy", slug, title], env).stdout)["folder"]
                  for slug, title in (("kill", "kill rule"), ("long", "stop and resume"), ("stage", "a step with its own folder")))
    write_card(root, e3, {"id": "E3", "title": "kill", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0],
                          "arms": {"k": {"set": {**quick, "steps": 3000, "log_every": 1, "save_every": 500}}}, "kill": [{"metric": "total", "after_step": 5, "above": 0.0}]})
    write_card(root, e5, {"id": "E5", "title": "stage", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0], "arms": {"s": {}},
                          "steps": ["stage"], "kill": [{"metric": "total", "after_step": 5, "above": 0.5}]})
    research(["start", "toy", "E5"], env)
    st3 = wait(root, e3, json.loads(research(["start", "toy", "E3"], env).stdout)["started"])
    assert st3 == {"E3.k_s0": "killed"}, st3
    assert wait(root, e5, ["E5.s_s0"], seconds=120) == {"E5.s_s0": "killed"}, run_trace(tmp, root, e5, "E5.s_s0")
    s5 = json.load(open(os.path.join(root, e5, "runs", "E5.s_s0", "run.json")))["steps"]["stage"]
    assert s5["exit"] == 75 and "at step 20" in s5["why"], s5
    say("a kill rule stops the training and marks the run killed; also on a later row, in a step's own folder (log.jsonl and CONTROL there)")
    write_card(root, e4, {"id": "E4", "title": "long", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0],
                          "arms": {"m": {"set": {**quick, "steps": 4000, "log_every": 1, "save_every": 500, "eval_every": 4000}}}})
    research(["start", "toy", "E4"], env)
    logf = os.path.join(tmp, "runs", "toy", "E4.m_s0", "log.jsonl")
    end = time.time() + 300
    while not (os.path.exists(logf) and os.path.getsize(logf) > 0) and time.time() < end:
        time.sleep(0.2)
    assert json.loads(research(["stop", "toy", "E4"], env).stdout)["stop requested"] == ["E4.m_s0"]
    assert wait(root, e4, ["E4.m_s0"]) == {"E4.m_s0": "stopped"}
    assert json.loads(research(["resume", "toy", "E4"], env).stdout)["resumed"] == ["E4.m_s0"]
    assert wait(root, e4, ["E4.m_s0"]) == {"E4.m_s0": "ok"}
    m4 = json.loads(research(["judge", "toy", "E4"], env).stdout)
    assert m4["arms"]["m"]["verdict"] == "MEASURED" and m4["arms"]["m"]["seeds"]["0"]["numbers"]["seg.iou"] > 0.3, m4
    assert "no DONE verdict" in research(["register", "toy", "E4", "m", "--decision", "D1", "--role", "comparison"], env, ok=(1,)).stderr
    say("stop (exit 75, status stopped) and resume (the finished steps skipped, the training continued) to the end; a measurement")
    # holdout, an evaluation by hand, TEST without a log row
    hand = sh([sys.executable, "-m", "research.evaluate", "toy", "E1.a_s0"], os.path.join(root, "problems", "toy"), dict(env, PYTHONPATH=module_path(root, "toy")), ok=(1,))
    assert "inside a worker" in hand.stderr
    assert "TEST refused" in research(["test", "toy", "E1.a_s0"], env, ok=(1,)).stderr
    read = ("    Evaluation(project=os.getcwd()).run(sys.argv[1], 'test', metrics=('seg',), device='cpu')\n"
            "except Exception as e:\n    print('REFUSED', e); sys.exit(0)\nsys.exit(1)\n")
    guarded = "    try:\n        defaults.guard('test', os.getcwd())\n        print('GUARD OPEN', what)\n    except PermissionError:\n        print('GUARD CLOSED', what)\n"
    own_yes = ("import functools, os, sys; from Evaluation import defaults; from research import gates\n"          # a yes of the script's own, dressed as the gate
               "def forged(problem, run): return ''\n"
               "forged.__module__, forged.__name__, forged.__qualname__ = 'research.gates', 'test_refusal', 'test_refusal'\n"
               "class Yes:\n    __module__ = 'research.gates'\n    def __init__(self): self.__name__ = 'test_refusal'\n    def __call__(self, problem, run): return ''\n"
               "for what, gate in (('lambda', lambda problem, run: ''), ('forged', forged), ('wraps', functools.wraps(gates.test_refusal)(lambda problem, run: '')), ('object', Yes())):\n"
               "    try:\n        defaults.set_holdout_gate(gate)\n    except PermissionError as e:\n        print('NOT TAKEN', what, e)\n" + guarded)
    probes = {"alone": "import os,sys; from Evaluation import Evaluation\ntry:\n" + read,                         # a problem's own script
              "own yes": own_yes,
              "handed": "import os,sys; from Evaluation import Evaluation, defaults; from research import gates\ndefaults.set_holdout_gate(gates.test_refusal)\n"
                        "for what in ('handed',):\n" + guarded + "try:\n" + read}
    penv = dict(env, PYTHONPATH=module_path(code, "toy"), RESEARCH_RUNS=os.path.join(tmp, "runs", "toy"))
    read_test = lambda e, how="alone": sh([sys.executable, "-c", probes[how], run_a0], toy_code, e).stdout  # noqa: E731
    assert "is a holdout split" in read_test(penv)
    as_test = dict(penv, RESEARCH_REPO=root, RESEARCH_PROBLEM="toy", RESEARCH_RUN="E1.a_s0", RESEARCH_HOLDOUT_RUN="E1.a_s0")      # set by hand
    for how in ("alone", "handed"):
        assert "is a holdout split" in read_test(as_test, how), f"the variables of a TEST run without a row of the TEST log ({how})"
    assert "GUARD CLOSED handed" in read_test(as_test, "handed")
    step_env = dict(as_test, RESEARCH_RECORD=os.path.dirname(rec_a0), RESEARCH_RUN_DIR=run_a0, RESEARCH_CODE=code)
    step = lambda: sh([sys.executable, "-P", "-m", "research.evaluate", "toy", "E1.a_s0", "--test"], toy_code, step_env, ok=(1,)).stderr  # noqa: E731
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
    assert "is a holdout split" in with_row["alone"], "the row opens nothing for a process that was not handed the gate of the research core"
    assert "is a holdout split" in no_run and "GUARD CLOSED" in no_run, "the gate and the row open nothing outside a run of research test"
    for what in ("lambda", "forged", "wraps", "object"):                                                        # the row is there: only the gate is the script's own
        assert f"NOT TAKEN {what} the holdout gate is research.gates.test_refusal" in with_row["own yes"] and f"GUARD CLOSED {what}" in with_row["own yes"], (what, with_row["own yes"])
    assert "GUARD OPEN" not in with_row["own yes"] + with_row["alone"] + no_run
    # the real gate opens: the guard lets the split through and the read goes on to the toy's own answer (its manifest has no test shard)
    assert "GUARD OPEN handed" in with_row["handed"] and "REFUSED set 'test': not one of" in with_row["handed"], with_row["handed"]
    assert "the holdout gate is" not in with_row["handed"] and "is a holdout split" not in with_row["handed"], with_row["handed"]
    assert "set 'test': not one of" in in_step and not any(t in in_step for t in ("TEST refused", "is a holdout split", "the holdout gate is")), in_step   # the step hands the gate over itself
    assert not os.path.exists(os.path.join(root, e1, "runs", "E1.a_s0", "test.json"))
    say("refused: an evaluation step by hand, TEST without a log row, a holdout read outside a TEST run, without the gate of the research core, with a gate of "
        "its own, or without a row of the TEST log; with all three the evaluation step opens it; a second TEST of a run (step and worker)")
    # the hook: a protected file without and with a grant
    hook = os.path.join(core, "research", "hook.py")
    ev = {"tool_name": "Edit", "tool_input": {"file_path": os.path.join(root, "problems", "toy", "problem.json")}, "cwd": root}
    r = subprocess.run([sys.executable, hook], input=json.dumps(ev), capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "protected" in r.stderr, (r.returncode, r.stderr)
    ok = dict(ev, tool_input={"file_path": os.path.join(root, "problems", "toy", "net", "model", "net.py")})
    assert subprocess.run([sys.executable, hook], input=json.dumps(ok), capture_output=True, text=True, env=env).returncode == 0
    mcp = {"tool_name": "mcp__files__write_file", "tool_input": {"path": os.path.join(root, "problems", "toy", "TEST_LOG.md")}, "cwd": root}
    assert subprocess.run([sys.executable, hook], input=json.dumps(mcp), capture_output=True, text=True, env=env).returncode == 2, "an MCP file tool is guarded too"
    bare = os.path.join(root, "problems", "bare")                   # a problem whose problem.json lists nothing as protected
    os.makedirs(bare)
    toy_p = json.load(open(os.path.join(root, "problems", "toy", "problem.json"), encoding="utf-8"))
    json.dump({k: v for k, v in toy_p.items() if k != "protected"} | {"name": "bare"}, open(os.path.join(bare, "problem.json"), "w"))
    grants_json = os.path.join(os.path.dirname(machine), "state", "grants.json")
    os.makedirs(os.path.dirname(grants_json), exist_ok=True)
    json.dump([1, "x", {"path": 3}], open(grants_json, "w"))         # a grants file with entries that are no grants: it grants nothing
    hook_run = lambda path: subprocess.run([sys.executable, hook], input=json.dumps(dict(ev, tool_input={"file_path": path})), capture_output=True,  # noqa: E731
                                           text=True, env=env)
    for path, why in ((grants_json, "state folder"), (os.path.join(root, "problems", "toy", "test_log.md"), "is protected"),
                      (os.path.join(bare, "TEST_LOG.md"), "is protected"), (os.path.join(root, "problems", "toy", "TEST_LOG.md::$DATA"), "is protected"),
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
    say("hook: a protected file is refused (any case, a stream name, a TEST log its problem does not list, the state folder, a grants file of "
        "no grants), allowed under a grant of a decided decision; an undecided grant is refused; with a broken gates.py or paths.py a static "
        "list decides (TEST_LOG.md refused, a source file and a file outside allowed)")
    open(os.path.join(root, e1, "runs", "README.md"), "w").write("not a run\n")
    st = {row["run"]: row for row in json.loads(research(["status", "toy"], env).stdout)}
    assert "E1.a_s0" in st and "E4.m_s0" in st
    assert st["E5.s_s0"]["last"].startswith("stage step 20 total 0.9"), st["E5.s_s0"]      # the log of the step's own folder (dir)
    tr = json.loads(research(["tests", "toy"], env).stdout)
    assert tr["passed"] and [t["test"] for t in tr["tests"]] == ["champion recipe: the base config against E1.a", "champion README against the records",
                                                                 "toy.tests.test_toy --quick", "archdraw check training/architecture.json"], tr
    drawing = os.path.join(root, "problems", "toy", "training", "architecture.svg")
    keep_svg = open(drawing, encoding="utf-8").read()
    open(drawing, "a", encoding="utf-8").write("<!-- edited by hand -->\n")
    assert "archdraw check" in research(["tests", "toy", "--only", "archdraw"], env, ok=(1,)).stderr, "a stale drawing fails the tests"
    open(drawing, "w", encoding="utf-8").write(keep_svg)
    say("tests: the problem's own tests with its interpreter and module path, and its drawing against the code")
    # clean: E2 is judged (INVALID): its runs go on the list; E3 has a KEEP arm, E5 a MEASURED one, E4's step lives, E1.a is the champion:
    # they stay; E1's control goes too when E1's arm is CUT (KEEP, INCONCLUSIVE and TIE keep it)
    runs = os.path.join(tmp, "runs", "toy")
    for folder, arms in ((e3, {"k": {"verdict": "KEEP"}}), (e4, {"m": {"verdict": "CUT", "seeds": {"0": {}}}}), (e5, {"s": {"verdict": "MEASURED", "seeds": {"0": {}}}})):
        json.dump({"verdict": "DONE", "arms": arms}, open(os.path.join(root, folder, "verdict.json"), "w"))
    reg = research(["register", "toy", "E5", "s", "--decision", "D1", "--role", "comparison"], env, ok=(1,)).stderr     # E5 has no result.json
    assert "refused: E5.s_s0: its records cannot be read" in reg, reg
    alive = subprocess.Popen(["sleep", "300"], start_new_session=True)
    try:
        open(os.path.join(runs, "E4.m_s0", "step.pid"), "w").write(str(alive.pid))
        listed = json.loads(research(["clean", "toy"], env).stdout)
        expect = {"E2.a_s0", "E2.c_s0"} | ({"E1.c_s0", "E1.c_s1"} if arm["verdict"] == "CUT" else set())
        assert {i["run"] for i in listed["runs"]} == expect and os.path.isfile(listed["list"]), listed
        kept = listed["kept"]
        assert "step still runs" in kept["E4.m_s0"] and "KEEP" in kept["E3.k_s0"] and "MEASURED" in kept["E5.s_s0"] and "champion" in kept["E1.a_s0"], kept
    finally:
        alive.kill()
        alive.wait()
    # after the listing: a new card builds on E2.c (it must stay), E4's step ended (deletable now, but not on the list)
    e6 = json.loads(research(["new", "toy", "reuse", "builds on E2.c"], env).stdout)["folder"]
    write_card(root, e6, {"id": "E6", "title": "reuse", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0], "arms": {"r": {"from": "E2.c"}}})
    h = listed["hash"][:12]
    unbound = research(["clean", "toy", "--delete", listed["list"], "--decision", "D1"], env, ok=(1,)).stderr
    assert "does not name this list" in unbound and h in unbound, unbound       # a decided decision that does not name the list's hash
    from research.upkeep import _list_hash                          # a list written by hand, with a non-run id after a deletable run
    crafted = {"problem": "toy", "made": "by hand", "runs": [{"run": "E2.a_s0", "bytes": 1}, {"run": "../x", "bytes": 0}], "bytes": 1}
    crafted["hash"] = _list_hash(crafted)
    crafted_path = os.path.join(tmp, "crafted.json")
    json.dump(crafted, open(crafted_path, "w"))
    decisions = os.path.join(root, "DECISIONS.md")
    owner = "| 2026-11-27 | D1: the selftest's owner says yes |\n"
    text = open(decisions, encoding="utf-8").read()
    assert owner in text
    with open(decisions, "w", encoding="utf-8") as f:
        f.write(text.replace(owner, owner + f"| 2026-11-27 | D2: delete the runs of clean list {h} |\n"
                             f"| 2026-11-27 | D3: delete the runs of clean list {crafted['hash'][:12]} |\n"))
    assert "no runs" in research(["clean", "toy", "--delete", crafted_path, "--decision", "D3"], env, ok=(1,)).stderr
    assert os.path.isdir(os.path.join(runs, "E2.a_s0")), "a list is checked as a whole before anything is deleted"
    champs = os.path.join(root, "champions", "toy", "champions.json")
    keep_champs = open(champs, encoding="utf-8").read()
    open(champs, "w").write("{")
    assert "cannot be read" in research(["clean", "toy", "--delete", listed["list"], "--decision", "D2"], env, ok=(1,)).stderr
    open(champs, "w", encoding="utf-8").write(keep_champs)
    done = json.loads(research(["clean", "toy", "--delete", listed["list"], "--decision", "D2"], env).stdout)
    assert set(done["deleted"]) == expect - {"E2.c_s0"} and list(done["kept"]) == ["E2.c_s0"] and "E006" in done["kept"]["E2.c_s0"], done
    assert not os.path.exists(os.path.join(runs, "E2.a_s0")) and os.path.isdir(os.path.join(runs, "E2.c_s0")) and os.path.isdir(os.path.join(runs, "E4.m_s0"))
    say("clean: a list (a live step, KEEP and MEASURED experiments, the champion kept), then exactly that list under the decided row that names "
        "its hash, checked as a whole first and each run again; another decision, a list by hand and an unreadable champions.json refuse")
    # register: a champion is declared whatever the base config says; its recipe is the base config only where that says what the measured
    # runs ran (E4: other settings), else it is recorded as open
    keep_base = open(base_json, encoding="utf-8").read()
    kept_top = {path: open(path, "rb").read() for path in (os.path.join(root, "champions", "toy", f) for f in ("champions.json", "README.md"))}
    e4_facts = os.path.join(root, "champions", "toy", "E4.m", "network.json")

    def back() -> None:                                                        # a registration that was only looked at: taken back
        for path, data in kept_top.items():
            open(path, "wb").write(data)
        shutil.rmtree(os.path.join(root, "champions", "toy", "E4.m"))

    on = lambda role, *more, ok=(1,): research(["register", "toy", "E4", "m", "--role", role, *more], env, ok=ok)        # noqa: E731
    assert "no review of E4.m" in on("champion").stderr and "no review of E4.m" in on("comparison").stderr
    assert "not a decided" in on("champion", "--decision", "D7").stderr
    e4_card = os.path.join(root, e4, "experiment.md")
    keep_card = open(e4_card, encoding="utf-8").read()
    with open(e4_card, "w", encoding="utf-8") as f:                       # a seed more than the verdict was over
        f.write(re.sub(r'"seeds"\s*:\s*\[[^\]]*\]', '"seeds": [0, 1]', keep_card))
    assert "is over the seeds 0 and the card has 0, 1" in on("champion", "--decision", "D1").stderr
    open(e4_card, "w", encoding="utf-8").write(keep_card)
    e4_note = os.path.join(tmp, "review_e4.md")
    with open(e4_note, "w", encoding="utf-8") as f:
        f.write("## Numbers\nmeasured\n\n## Pictures\nlooked at\n")
    look = lambda verdict, ok=(0,): research(["review", "toy", "E4", "m", "--verdict", verdict, "--report", e4_note, "--by", "ar-critic"], env, ok=ok)  # noqa: E731
    look("accept")
    seen_by = json.loads(on("comparison", "--no-commit", ok=(0,)).stdout)
    assert seen_by["declared_on"] == "review (ar-critic)", seen_by
    back()
    look("doubt")
    assert "says doubt" in on("comparison").stderr
    look("reject")
    assert "says reject" in on("comparison").stderr
    assert "it stands" in look("accept", ok=(1,)).stderr                 # no second review talks a doubt or a reject away
    said = json.loads(on("champion", "--decision", "D1", "--no-commit", ok=(0,)).stdout)
    assert "steps: 300 in the config, 4000 in the runs" in said["recipe_open"], said
    assert "recipe is open" in " ".join(json.loads(research(["check", "toy", "E4"], env, ok=(0, 1)).stdout).get("warnings", []))
    assert json.load(open(e4_facts, encoding="utf-8"))["how"].endswith("review reject"), "the owner declared against it: said"
    opened = json.load(open(e4_facts, encoding="utf-8"))
    assert opened["recipe"] is None and opened["recipe_open"] == said["recipe_open"], opened["recipe"]
    seen = json.loads(research(["tests", "toy", "--only", "champion"], env).stdout)
    assert seen["passed"] and "open for E4.m" in seen["tests"][0]["test"], seen        # said, not failed
    assert "## Open recipe" in open(os.path.join(root, "champions", "toy", "README.md"), encoding="utf-8").read()
    back()
    e1_net = os.path.join(root, "champions", "toy", "E1.a", "network.json")
    keep_e1 = open(e1_net, encoding="utf-8").read()
    open(e1_net, "w", encoding="utf-8").write(json.dumps(dict(json.loads(keep_e1), note="changed")))
    on("champion", "--decision", "D1", "--no-commit", ok=(0,))
    stale = json.load(open(e4_facts, encoding="utf-8"))
    assert stale["review"]["stale"] and "review" not in stale["how"], (stale["how"], stale["review"])   # not of what was declared
    open(e1_net, "w", encoding="utf-8").write(keep_e1)
    back()
    ran = json.load(open(os.path.join(root, e4, "runs", "E4.m_s0", "config.json"), encoding="utf-8"))
    own_keys = ("name", "seed", "out_root", "gpu_mb")
    json.dump(dict(json.loads(keep_base), **{k: v for k, v in ran.items() if k not in own_keys}), open(base_json, "w", encoding="utf-8"))
    as_champion = ["register", "toy", "E4", "m", "--decision", "D1", "--role", "champion", "--no-commit"]
    assert "not committed" in json.loads(research(as_champion, env).stdout)["recipe_open"]
    back()
    research(["commit", "problems/toy/training/configs/base.json", "-m", "the settings of E4.m"], env)
    assert json.loads(research(as_champion, env).stdout)["recipe_open"] == ""
    now = json.load(open(champs, encoding="utf-8"))
    assert now["champion"] == "E4.m" and "E1.a" in now["comparison"], now
    assert json.load(open(os.path.join(root, "champions", "toy", "E4.m", "network.json"), encoding="utf-8"))["recipe"]["steps"] == 4000
    again = research(["register", "toy", "E4", "m", "--decision", "D1", "--role", "comparison"], env, ok=(1,)).stderr
    assert "would lose its recipe" in again, again[-2000:]
    open(base_json, "w", encoding="utf-8").write(keep_base)                    # this registration was only looked at: taken back
    # (what follows: back to the champion before)
    research(["commit", "problems/toy/training/configs/base.json", "-m", "the champion's settings again"], env)
    for path, data in kept_top.items():
        open(path, "wb").write(data)
    shutil.rmtree(os.path.join(root, "champions", "toy", "E4.m"))
    comp = json.loads(research(["register", "toy", "E4", "m", "--decision", "D1", "--role", "comparison"], env).stdout)
    page = open(os.path.join(root, "champions", "toy", "README.md"), encoding="utf-8").read()
    assert comp["commit"] and "| comparison | `E4.m` |" in page and "| champion | `E1.a` |" in page, page
    assert json.loads(research(["tests", "toy", "--only", "champion"], env).stdout)["passed"]
    say("register: a champion with an open recipe where the base config does not say what ran, a comparison network beside it, both in the README")
    # a step of one GPU on a machine that shows two is bound to the device of its slot; a step of two GPUs sees what the machine shows
    e7 = json.loads(research(["new", "toy", "device", "the device of a slot"], env).stdout)["folder"]
    write_card(root, e7, {"id": "E7", "title": "device", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0],
                          "arms": {"d": {"set": {"gpu_mb": {"one": 2}}}}, "steps": ["one", "all"]})
    research(["start", "toy", "E7"], dict(env, CUDA_VISIBLE_DEVICES="5,6"))
    assert wait(root, e7, ["E7.d_s0"], seconds=120) == {"E7.d_s0": "ok"}, run_trace(tmp, root, e7, "E7.d_s0")
    steps = json.load(open(os.path.join(root, e7, "runs", "E7.d_s0", "run.json"), encoding="utf-8"))["steps"]
    seen = {name: open(os.path.join(runs, "E7.d_s0", f"{name}.txt")).read() for name in ("one", "all")}
    assert seen == {"one": "5", "all": "5,6"} and steps["one"]["gpu_device"] == "5" and "gpu_device" not in steps["all"], (seen, steps)
    assert "gpu_free_mb" in steps["one"] and "gpu_free_mb" not in steps["all"], steps       # the step with gpu_mb asked for the memory (null: no nvidia-smi)
    assert steps["one"]["gpu_need_mb"] == 2 and "gpu_need_mb" not in steps["all"], steps    # the arm's need, not the 1 of problem.json
    given = json.load(open(os.path.join(runs, "E7.d_s0", "config.json"), encoding="utf-8"))
    assert "gpu_mb" not in given and "name" in given, given                                  # the core's key: the steps do not get it
    say("a GPU step on a machine with two devices: one GPU sees the device of its slot, two see all")
    # a KEEP (the card's rule script says so): a verdict.json whose gain was edited is refused, the verdict as judged is adopted
    e8 = json.loads(research(["new", "toy", "kept", "a rule that keeps"], env).stdout)["folder"]
    with open(os.path.join(root, e8, "judge.py"), "w", encoding="utf-8") as f:
        f.write('print(\'{"verdict": "KEEP", "reason": "the selftest rule keeps"}\')\n')
    write_card(root, e8, {"id": "E8", "title": "kept", "question": "q", "hypothesis": "h", "prediction": 0.1, "control": "c", "seeds": [0],
                          "arms": {"c": {"from": "E1.c"}, "a": {"set": {**quick, "steps": 300, "width": 12}}}, "rule": {"script": "judge.py", "boot": 250}})
    wait(root, e8, json.loads(research(["start", "toy", "E8"], env).stdout)["started"])
    # the control comes from E1 (`from`) with a record of before the engine's hash was kept: compared without it, with a warning, not INVALID
    c_rec = os.path.join(root, e1, "runs", "E1.c_s0", "result.json")
    keep_c = open(c_rec, encoding="utf-8").read()
    older = json.loads(keep_c)
    older["evaluation"].pop("engine")
    older["identity"]["engine"] = "an older hash of every engine file"
    json.dump(older, open(c_rec, "w", encoding="utf-8"))
    try:
        v8 = json.loads(research(["judge", "toy", "E8", "--write"], env).stdout)
    finally:
        open(c_rec, "w", encoding="utf-8").write(keep_c)
    assert v8["arms"]["a"]["verdict"] == "KEEP" and v8["boot"] == 250, v8
    assert any(w.startswith("evaluation engine not compared: the records of E1.c_s0 hold none") for w in v8["arms"]["a"]["warnings"]), v8["arms"]["a"]
    assert v8["arms"]["a"]["standard"]["verdict"] != "KEEP", v8      # one seed: the standard rule itself never keeps (the card's script did)
    verdict_json = os.path.join(root, e8, "verdict.json")
    judged = open(verdict_json, encoding="utf-8").read()
    forged = json.loads(judged)
    forged["arms"]["a"]["gain"] += 0.1
    json.dump(forged, open(verdict_json, "w", encoding="utf-8"))
    assert "does not come out of the records" in research(["adopt", "toy", "E8", "a", "--decision", "D1"], env, ok=(1,)).stderr
    open(verdict_json, "w", encoding="utf-8").write(judged)
    # a champion is declared on the numbers and a review (no decision): an accept of what is there now; every doubt asks for the owner
    alone = lambda *more, ok=(1,): research(["adopt", "toy", "E8", "a", *more], env, ok=ok)                       # noqa: E731
    assert "no review of E8.a" in alone().stderr
    assert "case of doubt" in alone("--by-hand", "no").stderr
    note = os.path.join(tmp, "review.md")

    def reviewed(verdict: str, text: str = "## Numbers\nthe gain holds\n\n## Pictures\nthe maps look alike\n", exp: str = "E8", arm: str = "a", ok=(0,)):
        with open(note, "w", encoding="utf-8") as f:
            f.write(text)
        return research(["review", "toy", exp, arm, "--verdict", verdict, "--report", note, "--by", "ar-critic"], env, ok=ok)

    assert "'## Pictures'" in reviewed("accept", "## Numbers\nfine\n\n## Pictures\n\n## Other\nx\n", ok=(1,)).stderr
    assert "is the control" in reviewed("accept", arm="c", ok=(1,)).stderr
    os.replace(verdict_json, verdict_json + ".away")
    assert "no DONE verdict" in reviewed("accept", ok=(1,)).stderr
    os.replace(verdict_json + ".away", verdict_json)
    reviewed("accept", exp="E1")                                     # E1.a was no KEEP: an accept adopts nothing there
    assert "only a KEEP" in research(["adopt", "toy", "E1", "a"], env, ok=(1,)).stderr
    branch = subprocess.run(["git", "symbolic-ref", "--short", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "checkout", "-q", "--detach"], cwd=root, check=True)      # the commit of a review fails: nothing is left
    late = reviewed("accept", ok=(1,))
    subprocess.run(["git", "checkout", "-q", branch], cwd=root, check=True)
    assert "detached" in late.stderr and not os.path.exists(os.path.join(root, e8, "review_a.json")), late.stderr[-1000:]
    json.dump(forged, open(verdict_json, "w", encoding="utf-8"))     # an accept of a forged verdict: the re-judge refuses it all the same
    reviewed("accept")
    assert "does not come out of the records" in alone().stderr
    open(verdict_json, "w", encoding="utf-8").write(judged)
    assert "(the verdict changed)" in alone().stderr
    assert json.loads(reviewed("accept").stdout)["commit"]
    a_rec = os.path.join(root, e8, "runs", "E8.a_s0", "result.json")
    note_in = lambda text: json.dumps(dict(json.loads(text), note="changed"))                      # noqa: E731
    for path, said in ((c_rec, "the result records"), (a_rec, "the result records"), (e1_net, "the champion's facts")):
        was = open(path, encoding="utf-8").read()
        open(path, "w", encoding="utf-8").write(note_in(was))
        try:
            got = alone().stderr
            assert said in got and "review again" in got, got[-1000:]
        finally:
            open(path, "w", encoding="utf-8").write(was)
    champs_json = os.path.join(root, "champions", "toy", "champions.json")
    was = open(champs_json, encoding="utf-8").read()
    open(champs_json, "w", encoding="utf-8").write("{")              # records of the champion that cannot be read are not "no champion"
    assert "cannot be read" in reviewed("accept", ok=(1,)).stderr
    open(champs_json, "w", encoding="utf-8").write(was)
    was_bytes = open(a_rec, "rb").read()
    open(a_rec, "wb").write(was_bytes.replace(b"\n", b"\r\n"))       # the same record with the other line ends is the record the review saw
    ad = json.loads(alone(ok=(0,)).stdout)
    open(a_rec, "wb").write(was_bytes)
    assert ad["champion"] == "E8.a" and ad["declared_on"] == "review (ar-critic)" and not ad["recipe_open"] and ad["commit"], ad
    facts = json.load(open(os.path.join(root, "champions", "toy", "E8.a", "network.json"), encoding="utf-8"))
    assert facts["decision"] == "review (ar-critic)" and facts["review"]["verdict"] == "accept" and facts["recipe"]["width"] == 12, facts["review"]
    assert "review (ar-critic)" in open(os.path.join(root, "champions", "toy", "README.md"), encoding="utf-8").read()
    assert "the champion" in alone().stderr                                      # the champion has changed since: that review is of another comparison
    say("adopt: a KEEP is judged again first; without a decision an accepting review of the records and the champion of now declares it; no "
        "review, a doubt, other records or another champion ask for the owner")
    installed(tmp, root, env, quick)
    wrong_way(tmp, root, env, quick)
    new_problem(tmp, root, env, quick)
    push_check(tmp, root, env)


def foreign_code(tmp: str, root: str, env: dict, snap: str, rec_a0: str) -> None:
    """hard rule 3 around a finished run: code of another tree on the module path of a step, of a hand-started python and of an Evaluation"""
    from research.paths import module_path
    core, code = os.path.join(root, "autoresearch"), os.path.join(tmp, "runs", "toy", "_code", snap[:12])
    toy_code, run_a0 = os.path.join(code, "problems", "toy"), os.path.join(tmp, "runs", "toy", "E1.a_s0")
    as_step = dict(env, RESEARCH_REPO=root, RESEARCH_PROBLEM="toy", RESEARCH_RUN="E1.a_s0", RESEARCH_RECORD=os.path.dirname(rec_a0), RESEARCH_RUN_DIR=run_a0,
                   RESEARCH_RUNS=os.path.join(tmp, "runs", "toy"), RESEARCH_DATA=os.path.join(tmp, "data"), RESEARCH_COMMIT=snap, RESEARCH_CODE=code)
    # the evaluation step with another tree ahead of the snapshot's (what an install or a path of the checkout does) writes no record and
    # names the foreign file: the core's root (the guard of the step), the problem's root alone (the adapter is not the project's)
    record, stored = open(rec_a0, "rb").read(), sorted(glob.glob(os.path.join(run_a0, "eval", "**"), recursive=True))
    for ahead, said, named in ((core, "the run imported code outside its snapshot", os.path.join(core, "Evaluation")),
                               (os.path.join(root, "problems"), "outside the project", os.path.join(root, "problems", "toy", "evaluation", "adapter.py"))):
        leaked = sh([sys.executable, "-P", "-m", "research.evaluate", "toy", "E1.a_s0"], toy_code,
                    dict(as_step, PYTHONPATH=os.pathsep.join([ahead, module_path(code, "toy")])), ok=(1,)).stderr
        assert said in leaked and named in leaked and open(rec_a0, "rb").read() == record, (ahead, leaked)
    assert sorted(glob.glob(os.path.join(run_a0, "eval", "**"), recursive=True)) == stored, "a refusal before the evaluation stores nothing"
    # before a step of the problem the worker asks where the packages resolve for it (snapcheck.py): the snapshot alone passes, another tree
    # ahead of it is named
    where = [sys.executable, "-P", os.path.join(core, "research", "snapcheck.py"), code, "toy"]
    assert sh(where, toy_code, dict(as_step, PYTHONPATH=module_path(code, "toy"))).stdout.strip() == "[]"
    ahead = sh(where, toy_code, dict(as_step, PYTHONPATH=os.pathsep.join([core, module_path(code, "toy")])), ok=(1,)).stdout
    assert f"research: {os.path.join(core, 'research', '__init__.py')}" in ahead and f"Evaluation: {os.path.join(core, 'Evaluation')}" in ahead, ahead
    # a module that only the working tree has is not importable from a step: not on the step's module path, and not with the working tree's
    # roots behind it either (a package is bound to one folder); ahead of it, it would be - the probe sees a leak when there is one
    only = os.path.join(root, "problems", "toy", "net", "model", "only_in_work.py")
    probe = ("import toy.net.model as m; print(m.__file__)\ntry:\n    import toy.net.model.only_in_work\n    print('LEAK')\n"
             "except ModuleNotFoundError as e:\n    print(e)\n")
    seen = lambda *roots: sh([sys.executable, "-P", "-c", probe], toy_code, dict(as_step, PYTHONPATH=os.pathsep.join(roots))).stdout.splitlines()   # noqa: E731
    snapshot_only = [os.path.join(toy_code, "net", "model", "__init__.py"), "No module named 'toy.net.model.only_in_work'"]
    open(only, "w", encoding="utf-8").write("WHERE = 'the working tree'\n")
    try:
        assert seen(module_path(code, "toy")) == snapshot_only, seen(module_path(code, "toy"))
        assert seen(module_path(code, "toy"), module_path(root, "toy")) == snapshot_only, "the working tree behind the snapshot adds nothing"
        assert seen(module_path(root, "toy"), module_path(code, "toy"))[1] == "LEAK", "the probe is blind"
    finally:
        os.remove(only)
    # by hand: python as a test gets it (the working tree's module path, -P for a package, no run), from any folder
    by_hand = sh([sys.executable, "-m", "research", "py", "toy", "-c", "import os, sys, Evaluation; print(os.environ.get('RESEARCH_RUN'), sys.path[0]); sys.exit(3)"],
                 tmp, dict(as_step, PYTHONPATH=core), ok=(3,)).stdout.split()
    assert by_hand == ["None", module_path(root, "toy").split(os.pathsep)[0]], by_hand
    assert "toy tests passed" in sh([sys.executable, "-m", "research", "py", "toy", "-m", "toy.tests.test_toy", "--quick"], tmp, dict(env, PYTHONPATH=core)).stdout
    # an Evaluation by hand finds the adapter from the project folder alone; a copy under another name whose adapter still carries the
    # package name of the original would score with the original's code: refused
    adapter = json.load(open(os.path.join(toy_code, "evaluation", "evaluation.json"), encoding="utf-8"))["adapter"]
    load = ("import sys; from Evaluation.project import load_adapter\ntry:\n    load_adapter(None, sys.argv[1]); print(sys.modules[sys.argv[2]].__file__)\n"
            "except Exception as e:\n    print(type(e).__name__, e)\n")
    found = lambda project, *roots: sh([sys.executable, "-P", "-c", load, project, adapter], tmp,                                               # noqa: E731
                                       dict(env, PYTHONPATH=os.pathsep.join([*roots, os.path.join(code, "autoresearch")]))).stdout.strip()
    assert found(toy_code) == os.path.join(toy_code, "evaluation", "adapter.py"), found(toy_code)
    other = os.path.join(tmp, "copied", "other")
    shutil.copytree(toy_code, other)
    copied = found(other, os.path.join(code, "problems"))
    assert copied.startswith("EvaluationError") and "outside the project" in copied and toy_code in copied, copied
    say("another tree ahead of the snapshot's: the evaluation step refuses before it stores anything and writes no record; a module that only the "
        "working tree has is not importable from a step; `research py`: the problem's module path, no run; an Evaluation by hand finds the "
        "project's adapter and refuses one from outside the project")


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
    write_card(root, e9, {"id": "E9", "title": "installed", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0], "arms": {"m": {"set": quick}}})
    research(["start", "toy", "E9"], dict(env, PYTHONUSERBASE=userbase))
    assert wait(root, e9, ["E9.m_s0"], seconds=120) == {"E9.m_s0": "failed"}, run_trace(tmp, root, e9, "E9.m_s0")
    first = json.load(open(os.path.join(root, e9, "runs", "E9.m_s0", "run.json"), encoding="utf-8"))["steps"]["prepare"]
    assert first["status"] == "failed" and "outside its snapshot" in first["why"] and os.path.join(root, "autoresearch", "research") in first["why"], first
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
        write_card(root, e10, {"id": "E10", "title": "reread", "question": "q", "hypothesis": "h", "prediction": 0.0, "control": "c", "seeds": [0],
                               "arms": {"c": {"from": "E1.c"}, "a": {"from": "E1.a"}}})
        write_card(root, e11, {"id": "E11", "title": "rescored", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0], "arms": {"m": {"set": quick}}})
        research(["start", "toy", "E10"], env)
        started = json.loads(research(["start", "toy", "E11"], env).stdout)["started"]
    finally:
        open(pj, "w", encoding="utf-8").write(keep)
        git("commit", "-qm", "the score read the right way again", "--", pj)
    assert wait(root, e11, started, seconds=300) == {"E11.m_s0": "failed"}, run_trace(tmp, root, e11, "E11.m_s0")
    log = open(os.path.join(tmp, "runs", "toy", "E11.m_s0", "evaluate.log"), encoding="utf-8").read()
    assert "score.better is 'lower', but the metric says seg.iou is better when high" in log and not os.path.exists(os.path.join(root, e11, "runs", "E11.m_s0", "result.json")), log[-1500:]
    v10 = json.loads(research(["judge", "toy", "E10"], env).stdout)
    assert v10["arms"]["a"]["verdict"] == "INVALID" and "score.better is 'lower'" in v10["arms"]["a"]["reason"], v10["arms"]["a"]
    say("problem.json reads the score the wrong way round: the evaluation step writes no record, the judge calls the comparison INVALID")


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
                     "a new tag's name: private pattern of line 2", "private pattern of line 3", "(a name that matches a private pattern) (",
                     ".private_patterns ("):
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
    say("push-check: unpushed commits (merges and commits without parents too) and the commits only unpushed tags carry, forbidden files, private "
        "patterns in files, names, messages and tags without repeating a match, the remote asked, a remote that cannot be asked refuses")


def new_problem(tmp: str, root: str, env: dict, quick: dict) -> None:
    """the extension recipe of EXTENDING.md: the toy copied under a new name (problem.json name and tag prefix, the data root of the base
    config, the package name `toy.` in its code and json files) is a problem of its own - nothing in the core or the copy names the toy"""
    new = os.path.join(root, "problems", "disc")
    shutil.copytree(os.path.join(root, "problems", "toy"), new, ignore=shutil.ignore_patterns("__pycache__", "experiments", "ledger.csv"))
    for path, change in ((os.path.join(new, "problem.json"), {"name": "disc", "tag_prefix": "disc"}),
                         (os.path.join(new, "training", "configs", "base.json"), {"name": "disc", "data_root": "{data}/disc"})):
        cfg = json.load(open(path, encoding="utf-8"))
        json.dump(cfg | change, open(path, "w", encoding="utf-8"), indent=1)
    for path in (p for ext in ("py", "json") for p in glob.glob(os.path.join(new, "**", f"*.{ext}"), recursive=True)):
        text = open(path, encoding="utf-8").read()                   # the package is named like its folder: imports, steps, tests, the adapter
        if re.search(r"\btoy\.", text):
            open(path, "w", encoding="utf-8").write(re.sub(r"\btoy\.", "disc.", text))
    for cmd in (["git", "add", "problems/disc"], ["git", "commit", "-qm", "a second problem"]):
        subprocess.run(cmd, cwd=root, check=True, capture_output=True)
    e = json.loads(research(["new", "disc", "first", "the copy runs"], env).stdout)["folder"]
    write_card(root, e, {"id": "E1", "title": "the copy runs", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0],
                         "arms": {"m": {"set": quick}}})
    research(["start", "disc", "E1"], env)
    st = wait(root, e, ["E1.m_s0"])
    assert st["E1.m_s0"] == "ok", (st, run_trace(tmp, root, e, "E1.m_s0"))
    m = json.loads(research(["judge", "disc", "E1", "--write"], env).stdout)
    assert m["arms"]["m"]["verdict"] == "MEASURED" and os.path.isdir(os.path.join(tmp, "data", "disc")), m
    say("a new problem: the toy copied under a new name runs from start to its verdict, with its own data folder")


def main(argv) -> int:
    sys.path.insert(0, CORE)
    tmp = tempfile.mkdtemp(prefix="research_selftest_")
    try:
        parts(tmp)
        if "--quick" not in argv:
            try:                                             # the chain trains the toy with this interpreter (the machine file names it)
                import numpy, torch  # noqa: F401,E401
            except ImportError as e:
                raise SystemExit(f"the chain needs numpy and torch ({e}): run it with the problems' python, e.g. ~/miniconda3/envs/gcar/bin/python -m research.selftest")
            chain(tmp)
    finally:
        if "--keep" not in argv:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"kept {tmp}")
    print("research selftest passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
