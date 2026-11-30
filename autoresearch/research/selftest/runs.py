"""the chain's runs: start and judge, verdicts, kill and resume, status, clean, a GPU step's device and a step behind a scheduler, a new
problem"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import time

from research.selftest.common import LONG, research, rec_path, run_trace, say, wait, write_card
from research.selftest.guards import foreign_code


def runs_start(c) -> None:
    """E1: two arms, two seeds from one snapshot, and their verdict"""
    tmp, root, env, core, quick = c.tmp, c.root, c.env, c.core, c.quick
    # E1: two arms, two seeds
    e1 = json.loads(research(["new", "toy", "width", "width of the network"], env).stdout)["folder"]
    assert e1 == "problems/toy/experiments/E001_width", e1
    blank = json.loads(research(["check", "toy", "E1"], env, ok=(1,)).stdout)["errors"]     # the unwritten card: check exits 1
    assert any("template's text" in e for e in blank) and any("same settings" in e for e in blank), blank
    card = {"id": "E1", "title": "width", "question": "does a wider network find the disc better?",
            "hypothesis": "more channels, better masks", "prediction": 0.05, "control": "c", "seeds": [0, 1],
            "arms": {"c": {"set": {**quick, "steps": 300, "width": 8}}, "a": {"set": {**quick, "steps": 300, "width": 12}}},
            "rule": {"boot": 300}, "kill": [{"metric": "total", "after_step": 10, "above": 100.0}]}
    write_card(root, e1, card)
    assert json.loads(research(["check", "toy", "E1"], env).stdout)["errors"] == []
    # commit: a path named from the top, run from autoresearch/
    with open(os.path.join(root, "notes.md"), "w", encoding="utf-8") as f:
        f.write("a note\n")
    assert json.loads(research(["commit", "notes.md", "-m", "a note"], env).stdout)["commit"] != "nothing changed"
    assert subprocess.run(["git", "log", "-1", "--format=%s"], cwd=root, capture_output=True, text=True).stdout.strip() == "a note"
    typo = research(["commit", "no/such.md", "-m", "a typo"], env, ok=(1,))
    assert "no such path" in typo.stdout + typo.stderr, typo
    with open(os.path.join(root, "notes.md"), "a", encoding="utf-8") as f:         # another git command holds the index: nothing moves
        f.write("a second line\n")
    lock = os.path.join(root, ".git", "index.lock")
    open(lock, "w").close()
    busy = research(["commit", "notes.md", "-m", "a second line"], env, ok=(1,))
    os.remove(lock)
    assert "nothing committed" in busy.stdout + busy.stderr, busy
    assert subprocess.run(["git", "log", "-1", "--format=%s"], cwd=root, capture_output=True, text=True).stdout.strip() == "a note"
    research(["commit", "notes.md", "-m", "a second line"], env)
    after = subprocess.run(["git", "status", "--porcelain", "--", "notes.md"], cwd=root, capture_output=True, text=True).stdout
    assert after == "", f"the index must follow the commit: {after!r}"
    net_py = os.path.join(root, "problems", "toy", "net", "model", "net.py")
    keep = open(net_py, encoding="utf-8").read()
    open(net_py, "a", encoding="utf-8").write("# a half-done edit of another chat, which also breaks the package style\n"
                                              "import sys\nsys.path.insert(0, 'x')\n")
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
    # from here until after the judge the checkout's network module raises (uncommitted): neither the runs nor the judge's computation
    # import it
    open(net_py, "a", encoding="utf-8").write("raise RuntimeError('the working tree was imported')\n")
    st = wait(root, e1, started["started"])
    assert set(st.values()) == {"ok"}, (st, run_trace(tmp, root, e1, "E1.c_s0"))
    rec_a0 = rec_path(root, e1, "E1.a_s0", "result.json")
    assert "_records" in rec_a0 and not os.path.exists(os.path.join(root, e1, "runs")), "the records stay in the run root until the verdict"
    res = json.load(open(rec_a0))
    assert res["identity"]["commit"] == snap and res["split"] == "val" and res["frames"] == 160 and "seg.iou" in res["numbers"], res
    say(f"start: one snapshot {started['tag']}, four runs from it while the working tree's network raises, "
        f"results (E1.a_s0 IoU {res['score']['value']:.3f})")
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
    assert arm["verdict"] in ("KEEP", "TIE", "CUT", "INCONCLUSIVE") and len(arm["interval"]) == 2 and v["records_commit"] \
        and v["snapshot"] == snap, v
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
    assert by_hand["rule_changed"] == {"changed": ["judge.standard"], "reason": "the selftest accepts it", "decision": "D1"}, \
        by_hand.get("rule_changed")
    assert by_hand["judge_code"]["rule"] != v["judge_code"]["rule"] and by_hand["arms"]["a"]["gain"] == arm["gain"]
    log = subprocess.run(["git", "log", "-1", "--name-only", "--format=%s"], cwd=root, capture_output=True, text=True).stdout
    assert "verdict" in log and "problems/toy/ledger.csv" in log and "verdict.json" in log and "runs/E1.a_s0/result.json" in log, log
    assert open(os.path.join(root, e1, "runs", "E1.a_s0", "result.json"), "rb").read() == open(rec_a0, "rb").read(), \
        "the verdict's commit holds the records"
    assert json.loads(research(["index", "toy", "--check"], env).stdout)["current"]
    say(f"judge: {arm['verdict']} (gain {arm['gain']:+.3f} [{arm['interval'][0]:+.3f}, {arm['interval'][1]:+.3f}]), "
        "verdict.json, ledger, one commit; "
        "a standard rule other than the snapshot's refuses, by hand it judges with the reason in the verdict")
    open(net_py, "w", encoding="utf-8").write(keep)                  # the working tree is whole again
    foreign_code(tmp, root, env, snap, rec_a0)
    code = os.path.join(tmp, "runs", "toy", "_code", snap[:12])
    toy_code, run_a0 = os.path.join(code, "problems", "toy"), os.path.join(tmp, "runs", "toy", "E1.a_s0")
    c.e1, c.snap, c.rec_a0, c.arm, c.net_py, c.code, c.toy_code, c.run_a0 = e1, snap, rec_a0, arm, net_py, code, toy_code, run_a0


def verdicts(c) -> None:
    """an untrained control, kill rules, stop and resume"""
    tmp, root, env, quick = c.tmp, c.root, c.env, c.quick
    # E2: an untrained control -> INVALID
    e2 = json.loads(research(["new", "toy", "broken_control", "a control that did not train"], env).stdout)["folder"]
    write_card(root, e2, {"id": "E2", "title": "broken control", "question": "q", "hypothesis": "h", "prediction": 0.1, "control": "c",
                          "seeds": [0],
                          "arms": {"c": {"set": {**quick, "steps": 1, "lr": 1e-9, "warmup": 1, "save_every": 1, "eval_every": 1}},
                                   "a": {"set": quick}}, "rule": {"boot": 200}})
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
                          "arms": {"k": {"set": {**quick, "steps": 3000, "log_every": 1, "save_every": 500}}},
                          "kill": [{"metric": "total", "after_step": 5, "above": 0.0}]})
    write_card(root, e5, {"id": "E5", "title": "stage", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0],
                          "arms": {"s": {}}, "steps": ["stage"], "kill": [{"metric": "total", "after_step": 5, "above": 0.5}]})
    research(["start", "toy", "E5"], env)
    st3 = wait(root, e3, json.loads(research(["start", "toy", "E3"], env).stdout)["started"])
    assert st3 == {"E3.k_s0": "killed"}, st3
    assert wait(root, e5, ["E5.s_s0"], seconds=120) == {"E5.s_s0": "killed"}, run_trace(tmp, root, e5, "E5.s_s0")
    s5 = json.load(open(rec_path(root, e5, "E5.s_s0", "run.json")))["steps"]["stage"]
    assert s5["exit"] == 75 and "at step 20" in s5["why"], s5
    say("a kill rule stops the training and marks the run killed; also on a later row, in a step's own folder "
        "(log.jsonl and CONTROL there)")
    write_card(root, e4, {"id": "E4", "title": "long", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0],
                          "arms": {"m": {"set": {**quick, "steps": LONG, "log_every": 1, "save_every": 500, "eval_every": LONG}}}})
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
    c.e3, c.e4, c.e5 = e3, e4, e5


def status(c) -> None:
    """`research status` and `research tests` of the toy"""
    root, env, e1 = c.root, c.env, c.e1
    open(os.path.join(root, e1, "runs", "README.md"), "w").write("not a run\n")
    st = {row["run"]: row for row in json.loads(research(["status", "toy"], env).stdout)}
    assert "E1.a_s0" in st and "E4.m_s0" in st
    assert st["E5.s_s0"]["last"].startswith("stage step 20 total 0.9"), st["E5.s_s0"]      # the log of the step's own folder (dir)
    tr = json.loads(research(["tests", "toy"], env).stdout)
    assert tr["passed"] and [t["test"] for t in tr["tests"]] == ["champion recipe: the base config against E1.a",
                                                                 "toy.tests.test_toy --quick",
                                                                 "archdraw check training/architecture.json"], tr
    drawing = os.path.join(root, "problems", "toy", "training", "architecture.svg")
    keep_svg = open(drawing, encoding="utf-8").read()
    open(drawing, "a", encoding="utf-8").write("<!-- edited by hand -->\n")
    assert "archdraw check" in research(["tests", "toy", "--only", "archdraw"], env, ok=(1,)).stderr, "a stale drawing fails the tests"
    open(drawing, "w", encoding="utf-8").write(keep_svg)
    say("tests: the problem's own tests with its interpreter and module path, and its drawing against the code")


def clean(c) -> None:
    """`research clean`: the list, then exactly that list"""
    tmp, root, env, arm, e3, e4, e5 = c.tmp, c.root, c.env, c.arm, c.e3, c.e4, c.e5
    # clean: E2 is judged (INVALID): its runs go on the list; E3 has a KEEP arm, E5 a MEASURED one, E4's worker lives, E1.a is the champion:
    # they stay; E1's control goes too when E1's arm is CUT (KEEP, INCONCLUSIVE and TIE keep it)
    runs = os.path.join(tmp, "runs", "toy")
    for folder, arms in ((e3, {"k": {"verdict": "KEEP"}}), (e4, {"m": {"verdict": "CUT", "seeds": {"0": {}}}}),
                         (e5, {"s": {"verdict": "MEASURED", "seeds": {"0": {}}}})):
        json.dump({"verdict": "DONE", "arms": arms}, open(os.path.join(root, folder, "verdict.json"), "w"))
    # E5 has no result.json
    reg = research(["register", "toy", "E5", "s", "--decision", "D1", "--role", "comparison"], env, ok=(1,)).stderr
    assert "refused: E5.s_s0: its records cannot be read" in reg, reg
    hold = "import fcntl, os, sys, time\nfd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT)\nfcntl.flock(fd, fcntl.LOCK_EX)\n" \
           "print('held', flush=True)\ntime.sleep(300)\n"
    alive = subprocess.Popen([sys.executable, "-c", hold, os.path.join(runs, "E4.m_s0", "worker.lock")], stdout=subprocess.PIPE, text=True)
    try:
        assert alive.stdout.readline().strip() == "held"                       # E4's worker still runs
        listed = json.loads(research(["clean", "toy"], env).stdout)
        expect = {"E2.a_s0", "E2.c_s0"} | ({"E1.c_s0", "E1.c_s1"} if arm["verdict"] == "CUT" else set())
        assert {i["run"] for i in listed["runs"]} == expect and os.path.isfile(listed["list"]), listed
        kept = listed["kept"]
        assert "worker still runs" in kept["E4.m_s0"] and "KEEP" in kept["E3.k_s0"] and "MEASURED" in kept["E5.s_s0"] \
            and "champion" in kept["E1.a_s0"], kept
    finally:
        alive.kill()
        alive.wait()
    # after the listing: a new card builds on E2.c (it must stay), E4's worker ended (deletable now, but not on the list)
    e6 = json.loads(research(["new", "toy", "reuse", "builds on E2.c"], env).stdout)["folder"]
    write_card(root, e6, {"id": "E6", "title": "reuse", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0],
                          "arms": {"r": {"from": "E2.c"}}})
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
    assert not os.path.exists(os.path.join(runs, "E2.a_s0")) and os.path.isdir(os.path.join(runs, "E2.c_s0")) \
        and os.path.isdir(os.path.join(runs, "E4.m_s0"))
    say("clean: a list (a live step, KEEP and MEASURED experiments, the champion kept), then exactly that list under the decided row "
        "that names its hash, checked as a whole first and each run again; another decision, a list by hand and an unreadable "
        "champions.json refuse")
    c.runs, c.champs = runs, champs


def device(c) -> None:
    """the device of a GPU slot"""
    tmp, root, env, quick, runs = c.tmp, c.root, c.env, c.quick, c.runs
    # a step of one GPU on a machine that shows two is bound to the device of its slot; a step of two GPUs sees what the machine shows
    e7 = json.loads(research(["new", "toy", "device", "the device of a slot"], env).stdout)["folder"]
    write_card(root, e7, {"id": "E7", "title": "device", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0],
                          "arms": {"d": {"set": {"gpu_mb": {"one": 2}}}}, "steps": ["one", "all"]})
    research(["start", "toy", "E7"], dict(env, CUDA_VISIBLE_DEVICES="5,6"))
    assert wait(root, e7, ["E7.d_s0"], seconds=120) == {"E7.d_s0": "ok"}, run_trace(tmp, root, e7, "E7.d_s0")
    steps = json.load(open(rec_path(root, e7, "E7.d_s0", "run.json"), encoding="utf-8"))["steps"]
    seen = {name: open(os.path.join(runs, "E7.d_s0", f"{name}.txt")).read() for name in ("one", "all")}
    assert seen == {"one": "5", "all": "5,6"} and steps["one"]["gpu_device"] == "5" and "gpu_device" not in steps["all"], (seen, steps)
    # the step with gpu_mb asked for the memory (null: no nvidia-smi)
    assert "gpu_free_mb" in steps["one"] and "gpu_free_mb" not in steps["all"], steps
    assert steps["one"]["gpu_need_mb"] == 2 and "gpu_need_mb" not in steps["all"], steps    # the arm's need, not the 1 of problem.json
    given = json.load(open(os.path.join(runs, "E7.d_s0", "config.json"), encoding="utf-8"))
    assert "gpu_mb" not in given and "name" in given, given                                  # the core's key: the steps do not get it
    say("a GPU step on a machine with two devices: one GPU sees the device of its slot, two see all")


def scheduler(c) -> None:
    """a machine whose file names a step_prefix (a scheduler such as srun): a GPU step runs behind it, unbound and without the memory
    check"""
    tmp, root = c.tmp, c.root
    machine = os.path.join(tmp, "machine_s", "machine.json")
    os.makedirs(os.path.dirname(machine))
    json.dump(dict(json.load(open(c.machine)), step_prefix=["env", "SCHEDULED={run}.{step}.{gpus}.{gpu_mb}"]), open(machine, "w"))
    env = dict(c.env, RESEARCH_MACHINE=machine)
    folder = json.loads(research(["new", "toy", "scheduler", "a step behind a scheduler"], env).stdout)["folder"]
    n = int(os.path.basename(folder)[1:4])
    write_card(root, folder, {"id": f"E{n}", "title": "scheduler", "question": "q", "hypothesis": "h", "kind": "measure", "seeds": [0],
                              "arms": {"s": {"set": {"gpu_mb": {"one": 2}}}}, "steps": ["one"]})
    rid = f"E{n}.s_s0"
    research(["start", "toy", f"E{n}"], dict(env, CUDA_VISIBLE_DEVICES="5,6"))
    assert wait(root, folder, [rid], seconds=120) == {rid: "ok"}, run_trace(tmp, root, folder, rid)
    step = json.load(open(rec_path(root, folder, rid, "run.json"), encoding="utf-8"))["steps"]["one"]
    runs = os.path.join(tmp, "runs", "toy")
    log = open(os.path.join(runs, rid, "one.log"), encoding="utf-8").read()
    assert step["scheduler"] == "env" and step["gpu_slots"] == [0] and step["gpu_need_mb"] == 2 \
        and f"env SCHEDULED={rid}.one.1.2 " in log, (step, log[-500:])
    assert open(os.path.join(runs, rid, "one.txt")).read() == "5,6" and "gpu_device" not in step and "gpu_free_mb" not in step, step
    bad = dict(json.load(open(machine)), step_prefix="srun")
    json.dump(bad, open(machine, "w"))
    refused = research(["machine"], env, ok=(1,))
    assert "'step_prefix' must be a list of words" in refused.stdout + refused.stderr, (refused.stdout, refused.stderr)
    say("a GPU step behind a scheduler (machine.json step_prefix): the prefix with the run, step, GPUs and memory before its command; "
        "no device binding and no memory check of its own; a prefix that is no list of words is refused")


def recovered(c) -> None:
    """after a reboot: a run whose record says it runs but whose worker is gone is started again by `research recover`, in every problem"""
    tmp, root, env = c.tmp, c.root, c.env
    e7 = next(f"problems/toy/experiments/{d}" for d in os.listdir(os.path.join(root, "problems", "toy", "experiments"))
              if d.startswith("E007_"))
    path = rec_path(root, e7, "E7.d_s0", "run.json")
    run = json.load(open(path, encoding="utf-8"))
    assert run["status"] == "ok", run["status"]
    json.dump(dict(run, status="running"), open(path, "w", encoding="utf-8"))          # what a reboot leaves: "running", no worker
    done = json.loads(research(["recover"], env).stdout)
    assert done == {"resumed": ["E7.d_s0"], "left": {}}, done
    assert wait(root, e7, ["E7.d_s0"], seconds=120) == {"E7.d_s0": "ok"}, run_trace(tmp, root, e7, "E7.d_s0")
    assert json.loads(research(["recover"], env).stdout)["resumed"] == [], "nothing lost any more"
    say("recover: a run that a reboot left as running without a worker (its lock free) is started again; its finished steps skipped")


def new_problem(tmp: str, root: str, env: dict, quick: dict) -> None:
    """research new-problem: the toy copied under a new name (problem.json name and tag prefix, the data root of the base config, the
    package name in its code and json files, an empty TEST log) is a problem of its own - nothing in the core or the copy names the toy"""
    no = research(["new-problem", "disc", "--decision", "D99"], env, ok=(1,))
    assert "not a decided decision" in no.stdout + no.stderr and not os.path.exists(os.path.join(root, "problems", "disc")), \
        "a new problem needs a decided row"
    made = json.loads(research(["new-problem", "disc", "--decision", "D1"], env).stdout)
    new = os.path.join(root, made["folder"])
    named = [p for p in glob.glob(os.path.join(new, "**", "*.*"), recursive=True)
             if p.endswith((".py", ".json")) and re.search(r"\btoy\.|\"toy\"", open(p).read())]
    assert not named and "| E" not in open(os.path.join(new, "TEST_LOG.md")).read(), named
    assert open(os.path.join(new, "PROBLEM.md")).read().startswith("# PROBLEM - disc") \
        and "## Rules" in open(os.path.join(new, "DESIGN.md")).read(), "the two pages a problem is read by"
    assert "PROBLEM.md" in json.load(open(os.path.join(new, "problem.json")))["protected"], "PROBLEM.md is the owner's"
    research(["new-problem", "disc", "--decision", "D1"], env, ok=(1,))                   # it exists: refused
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
    say("research new-problem: the toy copied under a new name (only under a decided row, never over a folder) runs from start to its "
        "verdict, with its own data folder")
