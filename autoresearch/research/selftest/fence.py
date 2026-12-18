"""the fence, the temp folder, an experiment's scratch and the delete program (research/fence.py): their known answers in this process
(`fence_parts`), then in the chain a step that writes outside the fence and an experiment's scratch from `new` over the verdict to `rm`
(`fenced`)"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile

from research.selftest.common import CORE, expect_error, rec_path, research, run_trace, say, wait, write_card

WRITER = '''import json, os, sys
out = {}
for name, path in json.loads(sys.argv[1]).items():
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("x")
        out[name] = "written"
    except OSError as e:
        out[name] = type(e).__name__
try:
    os.remove(sys.argv[2])
    out["remove"] = "removed"
except OSError as e:
    out["remove"] = type(e).__name__
print(json.dumps(out))
'''

NESTED = '''import json, os, subprocess, sys
from research import fence
with fence.job("toy", "inner") as job:
    write = "import sys\\nfor p in sys.argv[1:]:\\n    open(p, 'w').write('x')"
    r = subprocess.run([sys.executable, "-c", write, sys.argv[1], os.path.join(job.tmp, "i.txt")], env={**os.environ, **job.env},
                       preexec_fn=job.enter)
    print(json.dumps({"exit": r.returncode, "tmp": job.tmp}))
'''


def _jobs(fence, base: str, runs: str, data: str, co: str, outside: str) -> str:
    """a job's temp folder and its fence -> what the kernel did ('fenced' or the reason it was not)"""
    victim, extra = os.path.join(outside, "kept.txt"), os.path.join(base, "extra")
    os.makedirs(extra)
    open(victim, "w").write("x")
    expect_error(lambda: fence.job("toy", "selftest", extra=[os.path.join(base, "none")]).__enter__(), "no such folder")
    with fence.job("toy", "E1.a_s0/train", extra=[extra]) as job:
        mine = job.tmp
        assert os.path.isdir(mine) and job.env["TMPDIR"] == job.env["RESEARCH_TMP"] == mine and "/" not in os.path.basename(mine), mine
        assert not job.env["TORCHINDUCTOR_CACHE_DIR"].startswith(mine), "a cache that outlives the job is not kept in its temp folder"
        writes = {"run": os.path.join(runs, "toy", "E1.a_s0", "x.txt"), "scratch": os.path.join(runs, "toy", "_scratch", "E1", "p.txt"),
                  "data": os.path.join(data, "toy", "x.bin"), "tmp": os.path.join(mine, "t.txt"), "extra": os.path.join(extra, "e.txt"),
                  "outside": os.path.join(outside, "new", "stray.txt"), "checkout": os.path.join(co, "temp", "stray.sh")}
        r = subprocess.run([sys.executable, "-c", WRITER, json.dumps(writes), victim], env={**os.environ, **job.env},
                           preexec_fn=job.enter, capture_output=True, text=True)
        got = json.loads(r.stdout)
        nested = subprocess.run([sys.executable, "-c", NESTED, os.path.join(runs, "toy", "nested.txt")], capture_output=True, text=True,
                                env={**os.environ, **job.env, "PYTHONPATH": CORE}, preexec_fn=job.enter)
        inner = json.loads(nested.stdout) if nested.returncode == 0 else {"error": nested.stderr[-800:]}
        refused = "x\nPermissionError: [Errno 13] Permission denied: '/home/x/stray'\n"
        told = job.told(refused), job.told("it failed for another reason")
        fenced, banner = bool(job.folders), job.banner
    assert not os.path.exists(mine), "a job's temp folder goes when the job ends"
    # a job inside a job: its temp folder lies in the outer one, and it still writes below the run root
    assert inner.get("exit") == 0 and inner["tmp"].startswith(mine + os.sep), inner
    assert os.path.isfile(os.path.join(runs, "toy", "nested.txt")), inner
    allowed = {k: "written" for k in ("run", "scratch", "data", "tmp", "extra")}
    if not fenced:                                                           # a kernel that cannot fence: all of it written
        assert not fence.fences() and banner == fence.UNFENCED and told == ("", ""), (banner, told)
        assert got == {**allowed, "outside": "written", "checkout": "written", "remove": "removed"}, got
        os.remove(os.path.join(co, "temp", "stray.sh"))
        open(victim, "w").write("x")
        return "this kernel cannot fence: nothing was fenced"
    assert got == {**allowed, "outside": "PermissionError", "checkout": "PermissionError", "remove": "PermissionError"}, got
    assert os.path.isfile(victim) and not os.path.exists(os.path.join(outside, "new")) and os.listdir(os.path.join(co, "temp")) == []
    assert "fenced (D233)" in banner and os.path.join(runs, "toy") in banner and data in banner and extra in banner, banner
    assert "fenced (D233)" in told[0] and "Permission denied: '/home/x/stray'" in told[0] and told[1] == "", told
    with fence.job("toy", "selftest") as job:                              # without --write the extra folder is outside too
        r = subprocess.run([sys.executable, "-c", WRITER, json.dumps({"extra": os.path.join(extra, "f.txt")}), victim],
                           env={**os.environ, **job.env}, preexec_fn=job.enter, capture_output=True, text=True)
    assert json.loads(r.stdout) == {"extra": "PermissionError", "remove": "PermissionError"}, r.stdout
    # where no fence is put up the job says so: a kernel that cannot fence (an old Landlock too) still gives the temp folder, a step
    # behind a scheduler gets neither (the folder would be this host's)
    real, fence.abi = fence.abi, lambda: fence.MIN_ABI - 1
    try:
        with fence.job("toy", "selftest") as bare, fence.job("toy", "selftest", fenced=False) as sent:
            assert bare.folders == [] == sent.folders and os.path.isdir(bare.tmp) and bare.told(refused) == "", bare
            assert bare.banner == fence.UNFENCED and "a scheduler runs this step elsewhere" in sent.banner
            assert sent.env == {} and sent.tmp == "" and sent.enter is None and sent.told(refused) == "", sent
            free = subprocess.run([sys.executable, "-c", WRITER, json.dumps({"extra": os.path.join(extra, "f.txt")}), victim],
                                  env={**os.environ, **bare.env}, preexec_fn=bare.enter, capture_output=True, text=True)
    finally:
        fence.abi = real
    assert json.loads(free.stdout) == {"extra": "written", "remove": "removed"}, free.stdout
    open(victim, "w").write("x")
    return "fenced"


def _sweep(fence, base: str) -> None:
    """the temp folder of a maker that died is swept, a living maker's stays, and so does what is no job's folder; a temp root that is
    not this user's own folder is refused"""
    root = fence.tmp_root()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    left, live = os.path.join(root, f"{dead.pid}-gone-selftest"), os.path.join(root, f"{os.getpid()}-live-selftest")
    other = os.path.join(root, f"{dead.pid}-06-01_x")                      # a number and a dash do not make a job's folder
    os.makedirs(os.path.join(left, "sub"))
    os.makedirs(live)
    os.makedirs(other)
    try:
        assert fence.sweep(root) == [os.path.basename(left)] and not os.path.exists(left) and os.path.isdir(live) and os.path.isdir(other)
    finally:
        os.rmdir(live)
        os.rmdir(other)
    fake = os.path.join(base, "tmp_of_another")
    os.makedirs(fake)
    os.symlink(base, os.path.join(fake, f"research-{os.getuid()}"))
    keep, tempfile.tempdir = tempfile.tempdir, fake
    try:
        expect_error(fence.tmp_root, "is a link")
        expect_error(fence.remove, "is a link", [os.path.join(base, "runs", "toy", "E1.a_s0")], "selftest")
    finally:
        tempfile.tempdir = keep


def _scratch(fence, runs: str, co: str) -> None:
    """an experiment's scratch: where it is, what `close` does with it, what `waiting` names"""
    e12 = fence.scratch_dir("toy", "E012")
    assert e12 == os.path.join(runs, "toy", "_scratch", "E12") == fence.scratch_dir("toy", "E12"), e12
    assert fence.close("toy", "E12", "judge") == ""                         # none
    os.makedirs(os.path.join(e12, "empty", "folders"))
    assert fence.close("toy", "E12", "judge") == "" and not os.path.exists(e12), "empty folders go without a word"
    os.makedirs(e12)
    open(os.path.join(e12, "pic.png"), "w").write("x" * 10)
    assert fence.waiting("toy") == [], "an experiment without a verdict holds nothing up"
    waits = fence.close("toy", "E12", "judge")
    assert "waits for the cross-check" in waits and "1 files" in waits and os.path.isfile(os.path.join(e12, "pic.png")), waits
    open(os.path.join(co, "problems", "toy", "experiments", "E012_x", "verdict.json"), "w").write("{}")
    os.makedirs(os.path.join(runs, "toy", "_scratch", "E13"))                # an experiment this checkout does not have
    open(os.path.join(runs, "toy", "_scratch", "E13", "note.txt"), "w").write("x")
    named = fence.waiting("toy")
    assert len(named) == 1 and "the scratch of E12 (1 files" in named[0], named
    fence.REVIEW_FIRST = False                                               # after the introduction: deleted at once
    try:
        done = fence.close("toy", "E12", "judge")
    finally:
        fence.REVIEW_FIRST = True
    assert "is deleted" in done and not os.path.exists(e12) and fence.waiting("toy") == [], done
    row = json.loads(open(os.path.join(runs, "toy", "_scratch", "deleted.jsonl")).read().splitlines()[-1])
    assert row["path"] == os.path.realpath(e12) and row["why"] == "judge closed a phase of E12" and row["files"] == 1, row


def _rm(fence, runs: str, co: str, outside: str) -> None:
    """the delete program: what it refuses, what it deletes, what it logs"""
    scratch, victim = os.path.join(runs, "toy", "_scratch"), os.path.join(outside, "kept.txt")
    e13, note = os.path.join(scratch, "E13"), os.path.join(scratch, "E13", "note.txt")

    def refuse(text: str, *paths: str, why: str = "selftest", by: str = "") -> None:
        expect_error(fence.remove, text, list(paths), why, by)

    for path in (victim, scratch, os.path.join(runs, "toy", "E1.a_s0"), os.path.join(runs, "toy"), os.path.join(co, "temp"),
                 os.path.join(co, "problems", "toy"), "/", os.path.join(scratch, "E13", "..", "..", "E1.a_s0")):
        refuse("is not inside", path, by="ar-critic")
    for odd in (os.path.join(scratch, "*"), os.path.join(scratch, "E1?"), os.path.join(scratch, "[E]13"), "C:\\Linux\\temp\\x",
                "C:/Linux/temp/x"):
        refuse("name every entry in full", odd, by="ar-critic")
    for relative in ("", ".", "E13/note.txt"):                              # an empty variable would mean the folder of the command
        refuse("is no absolute path", relative, by="ar-critic")
    for record in ("deleted.jsonl", "DELETED.JSONL"):                       # a Windows drive knows it under both names
        refuse("the record of what was deleted", os.path.join(scratch, record), by="ar-critic")
    with fence.job("toy", "selftest") as live:                             # the temp folder of a job that runs is the job's
        refuse("the temp folder of a running job", live.tmp)
        refuse("the temp folder of a running job", os.path.join(live.tmp, "sub", "x"))
    refuse("say why", note, why=" ", by="ar-critic")
    refuse("waits for the cross-check", note)                               # the introduction: not without the reviewer
    refuse("is not inside", note, victim, by="ar-critic")                  # all are checked before one is deleted
    assert os.path.isfile(note) and os.path.isfile(victim) and os.path.isdir(os.path.join(runs, "toy", "E1.a_s0"))
    link = os.path.join(e13, "to_outside")                                  # a link is unlinked, what it names stays
    os.symlink(outside, link)
    got = fence.remove([link], "selftest", "ar-critic")
    assert got["deleted"] == [os.path.realpath(e13) + "/to_outside"] and not os.path.lexists(link) and os.path.isfile(victim), got
    os.symlink(outside, link)
    busy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], cwd=e13)
    try:
        refuse("is in use", e13, by="ar-critic")                           # a running process works there
    finally:
        busy.kill()
        busy.wait()
    # a folder, an entry of it and the folder once more: deleted once, counted once
    got = fence.remove([e13, note, e13, os.path.join(scratch, "nothing")], "selftest", "ar-critic")
    assert got["files"] == 2 and got["gone"] == [os.path.join(scratch, "nothing")] and not os.path.exists(e13), got
    assert got["deleted"] == [os.path.realpath(e13)] and os.path.isfile(victim), "a link inside a deleted folder is not followed"
    e14 = os.path.join(scratch, "E14")
    dark, ro = os.path.join(e14, "dark"), os.path.join(e14, "ro")
    os.makedirs(dark)
    os.makedirs(ro)
    open(os.path.join(dark, "f"), "w").write("x")
    os.chmod(dark, 0)
    try:                                                                    # a folder that cannot be listed is not an empty one
        if os.getuid():                                                     # (root lists everything)
            refuse("not readable just now", e14, by="ar-critic")
            assert "is not settled" in fence.close("toy", "E14", "judge") and os.path.isdir(dark)
    finally:
        os.chmod(dark, 0o700)
    os.link(victim, os.path.join(ro, "second_name"))                        # read-only entries go; a file's other name keeps its mode
    os.chmod(victim, 0o444)
    os.chmod(ro, 0o500)
    got = fence.remove([e14], "selftest", "ar-critic")
    assert got["files"] == 2 and not os.path.exists(e14) and stat.S_IMODE(os.lstat(victim).st_mode) == 0o444, got
    os.chmod(victim, 0o644)
    assert fence._mount_in("/proc") == "/proc"                              # another disk is never deleted through its mount point
    old = os.path.join(co, "temp", "probe.sh")                              # what is left in the temp/ of a checkout
    open(old, "w").write("x")
    refuse("waits for the cross-check", old)
    fence.remove([old], "an old probe", "ar-critic")
    row = json.loads(open(os.path.join(co, "temp", "deleted.jsonl")).read().splitlines()[-1])
    assert not os.path.exists(old) and row["why"] == "an old probe" and row["reviewed_by"] == "ar-critic", row
    left = os.path.join(fence.tmp_root(), "selftest_left")                  # the temp root: no cross-check, no record
    os.makedirs(left)
    open(os.path.join(left, "f"), "w").write("x")
    assert fence.remove([left], "selftest")["files"] == 1 and not os.path.exists(left)


def fence_parts(tmp: str) -> None:
    from research import fence
    base = os.path.join(tmp, "fence")
    runs, data, co, outside = (os.path.join(base, d) for d in ("runs", "data", "co", "outside"))
    for d in (os.path.join(runs, "toy", "_scratch"), data, outside, os.path.join(co, "autoresearch", "research"), os.path.join(co, "temp"),
              os.path.join(co, "problems", "toy", "experiments", "E012_x")):
        os.makedirs(d)
    open(os.path.join(co, "problems", "toy", "problem.json"), "w").write("{}")
    machine = os.path.join(base, "machine.json")
    json.dump({"data": data, "runs": runs, "python": {"gcar": sys.executable}, "gpu_slots": 1}, open(machine, "w"))
    keep = {k: os.environ.get(k) for k in ("RESEARCH_MACHINE", "RESEARCH_REPO")}
    os.environ.update(RESEARCH_MACHINE=machine, RESEARCH_REPO=co)
    try:
        kernel = _jobs(fence, base, runs, data, co, outside)
        _sweep(fence, base)
        _scratch(fence, runs, co)
        _rm(fence, runs, co, outside)
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None) if v is None else os.environ.update({k: v})
    say(f"fence ({kernel}): a job writes below the run root, the data root, its temp folder and a folder named to it, and nowhere else "
        "(nothing made, nothing removed), also a job inside a job; its temp folder goes with it, a dead maker's is swept, a temp root "
        "that is a link is refused; an experiment's scratch waits for the cross-check, after the introduction it is deleted when a "
        "phase closes; rm refuses what is not scratch, a root, a pattern, a Windows path, a relative path, its own record, a running "
        "job's temp folder, a folder in use or not readable and, in the introduction, what nobody cross-checked, checks every path "
        "before it deletes one, counts a folder and its entry once, and never follows a link or changes a file's other name")


def fenced(c) -> None:
    """in the chain: a step that writes into the checkout fails and its record says why; an experiment's scratch from `new` over the
    verdict to `rm`, and deleted by the command that closes a phase once the introduction is over"""
    from research import fence
    tmp, root, env, core, quick = c.tmp, c.root, c.env, c.core, c.quick
    runs = os.path.join(tmp, "runs", "toy")

    def new(slug: str, steps: dict):
        made = json.loads(research(["new", "toy", slug, slug], env).stdout)
        n = int(os.path.basename(made["folder"])[1:4])
        assert made["scratch"] == os.path.join(runs, "_scratch", f"E{n}") and os.path.isdir(made["scratch"]), made
        write_card(root, made["folder"], {"id": f"E{n}", "title": slug, "question": "q", "hypothesis": "h", "kind": "measure",
                                          "seeds": [0], "arms": {"m": {"set": dict(quick)}}, **steps})
        research(["start", "toy", f"E{n}"], env)
        return made["folder"], f"E{n}", f"E{n}.m_s0", made["scratch"]

    folder, exp, rid, scratch = new("stray", {"steps": ["stray"]})
    stray = os.path.join(root, "stray_by_step.txt")
    state = wait(root, folder, [rid], seconds=120)[rid]
    step = json.load(open(rec_path(root, folder, rid, "run.json"), encoding="utf-8"))["steps"]["stray"]
    log = open(os.path.join(runs, rid, "stray.log"), encoding="utf-8").read()
    job_tmp = open(os.path.join(scratch, "note.txt"), encoding="utf-8").read()
    assert job_tmp and not os.path.exists(job_tmp), f"the step's temp folder must be gone: {job_tmp}"
    if fence.fences():
        assert state == "failed" and "fenced (D233)" in step.get("why", "") and "stray_by_step.txt" in step["why"], (state, step)
        assert "=== fenced (D233): this process and all it starts write only below" in log, log
        assert "=== permission was denied, and this process is fenced (D233)" in log, log
        assert not os.path.exists(stray), "the step wrote into the checkout"
    else:
        assert state == "ok" and "=== not fenced" in log, (state, log, run_trace(tmp, root, folder, rid))
        os.remove(stray)
    # the scratch of an experiment: nothing holds up the next one before a verdict; with it, `new` waits until the scratch is settled
    folder, exp, rid, scratch = new("scratch", {})
    assert wait(root, folder, [rid]) == {rid: "ok"}, run_trace(tmp, root, folder, rid)
    pic = os.path.join(scratch, "probe", "pic.png")
    os.makedirs(os.path.dirname(pic))
    open(pic, "w").write("x" * 2000)
    judged = json.loads(research(["judge", "toy", exp, "--write"], env).stdout)
    assert judged["verdict"] == "DONE" and "waits for the cross-check" in judged["scratch"] and os.path.isfile(pic), judged
    held = research(["new", "toy", "next", "next"], env, ok=(1,)).stderr
    assert "still has scratch" in held and f"the scratch of {exp} (1 files" in held, held
    assert "waits for the cross-check" in research(["rm", scratch, "--why", "the probe's picture"], env, ok=(1,)).stderr
    gone = json.loads(research(["rm", scratch, "--why", "the probe's picture", "--reviewed-by", "ar-critic"], env).stdout)
    assert gone["deleted"] == [os.path.realpath(scratch)] and gone["files"] == 1 and not os.path.exists(scratch), gone
    row = json.loads(open(os.path.join(runs, "_scratch", "deleted.jsonl"), encoding="utf-8").read().splitlines()[-1])
    assert row["why"] == "the probe's picture" and row["reviewed_by"] == "ar-critic" and row["bytes"] == 2000, row
    # the introduction over (the constant, in the throw-away core): the command that closes a phase deletes the scratch itself
    os.makedirs(os.path.dirname(pic))
    open(pic, "w").write("x")
    note = os.path.join(tmp, "review_scratch.md")
    open(note, "w", encoding="utf-8").write("## Numbers\nmeasured\n\n## Pictures\nlooked at\n")
    fence_py = os.path.join(core, "research", "fence.py")
    keep = open(fence_py, encoding="utf-8").read()
    assert keep.count("\nREVIEW_FIRST = True ") == 1
    open(fence_py, "w", encoding="utf-8").write(keep.replace("\nREVIEW_FIRST = True ", "\nREVIEW_FIRST = False "))
    try:
        seen = json.loads(research(["review", "toy", exp, "m", "--verdict", "accept", "--report", note, "--by", "ar-critic"], env).stdout)
    finally:
        open(fence_py, "w", encoding="utf-8").write(keep)
    assert "is deleted" in seen["scratch"] and not os.path.exists(scratch), seen
    row = json.loads(open(os.path.join(runs, "_scratch", "deleted.jsonl"), encoding="utf-8").read().splitlines()[-1])
    assert row["why"] == f"review closed a phase of {exp}" and row["reviewed_by"] == "", row
    assert "scratch" in json.loads(research(["new", "toy", "next", "next"], env).stdout), "nothing waits any more"
    say("a step inside the fence: it writes its temp folder and its experiment's scratch, its write into the checkout is refused and "
        "its record says so, its temp folder is gone afterwards; an experiment's scratch: made by new, kept by judge --write for the "
        "cross-check, new refuses meanwhile, rm deletes it once it is cross-checked and records it; with the introduction over the "
        "command that closes a phase deletes it")
