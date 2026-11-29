"""the chain's champion: adopt, the recipe, register, review"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess

from research.selftest.common import LONG, rec_path, research, say, wait, write_card


def adopt(c) -> None:
    """an adoption: the anchor test, and what stays when it or the commit fails"""
    tmp, root, env, e1, rec_a0, arm = c.tmp, c.root, c.env, c.e1, c.rec_a0, c.arm
    # adopt (by hand when it was no KEEP): the anchor evaluates again with the working tree's code and must agree bit for bit; an anchor
    # test that dies (here: a record is missing) puts the base config back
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
    # the anchor test passes, the commit fails: all put back
    subprocess.run(["git", "checkout", "-q", "--detach"], cwd=root, check=True)
    late = research(["adopt", "toy", "E1", "a", "--decision", "D1", *anyway], env, ok=(1,))
    subprocess.run(["git", "checkout", "-q", branch], cwd=root, check=True)
    assert "detached" in late.stderr and open(base_json, encoding="utf-8").read() == before \
        and not os.path.exists(os.path.join(root, "champions", "toy")), late.stderr[-2000:]
    ad = json.loads(research(["adopt", "toy", "E1", "a", "--decision", "D1", *by_hand], env).stdout)
    champ = json.load(open(os.path.join(root, "champions", "toy", "champions.json")))
    assert ad["champion"] == "E1.a" and champ["champion"] == "E1.a" and ad["commit"]
    assert json.load(open(os.path.join(root, "problems", "toy", "training", "configs", "base.json")))["width"] == 12
    expect = research(["adopt", "toy", "E1", "a", "--decision", "D2"], env, ok=(1,)).stderr
    assert "not a decided decision" in expect
    say("adopt: a failed anchor test, a missing run folder or a failed commit leave base config and champions/; anchor test passed, "
        "champions/toy/ written, the arm's settings in the base config, one commit; an undecided decision is refused")
    # the champion as `research tests` sees it: base config = recipe; the README as the records give it
    top = os.path.join(root, "champions", "toy")
    page_path = os.path.join(top, "README.md")
    page = open(page_path, encoding="utf-8").read()
    facts = json.load(open(os.path.join(top, "E1.a", "network.json"), encoding="utf-8"))
    assert facts["recipe"]["width"] == 12 and "_about" not in facts["recipe"] and ad["settings"]["width"] == 12, (facts["recipe"], ad)
    assert "| champion | `E1.a` |" in page and "seg.iou" in page and "experiments/E001_width/experiment.md" in page \
        and "its runs trained them" in page, page
    log = subprocess.run(["git", "log", "-1", "--name-only", "--format=%s"], cwd=root, capture_output=True, text=True).stdout
    assert "champions/toy/README.md" in log and "problems/toy/training/configs/base.json" in log, log
    own = lambda ok=(0,): research(["tests", "toy", "--only", "champion"], env, ok=ok)                    # noqa: E731
    assert len(json.loads(own().stdout)["tests"]) == 1
    adopted = open(base_json, encoding="utf-8").read()
    json.dump(dict(json.loads(adopted), width=10), open(base_json, "w", encoding="utf-8"))
    assert "width: 10 in the config, 12 in the champion" in own((1,)).stderr
    # facts of before the recipe was kept: the runs' configs stand for it
    network = os.path.join(top, "E1.a", "network.json")
    keep_net = open(network, encoding="utf-8").read()
    json.dump({k: v for k, v in facts.items() if k != "recipe"}, open(network, "w", encoding="utf-8"))
    assert "width: 10 in the config, 12 in the champion" in own((1,)).stderr
    open(network, "w", encoding="utf-8").write(keep_net)
    open(base_json, "w", encoding="utf-8").write(adopted)
    open(page_path, "a", encoding="utf-8").write("edited by hand\n")                 # `research champions` writes it again
    assert "not a decided" in research(["champions", "toy", "--decision", "D2"], env, ok=(1,)).stderr
    assert json.loads(research(["champions", "toy", "--decision", "D1"], env).stdout)["commit"] == "", \
        "the same text as committed: no commit"
    assert open(page_path, encoding="utf-8").read() == page
    own()
    # two rules asked in this process: what a review hashes, an import without --recipe
    outside = dict(os.environ)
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
    assert "base.json" not in subprocess.run(["git", "log", "-1", "--name-only", "--format="],
                                             cwd=root, capture_output=True, text=True).stdout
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
    say("champion: facts hold the recipe, the README comes from the records (`research champions` writes it again); tests fail on a "
        "base config that says something else; an adoption on a base config the runs did not run declares the champion with an open "
        "recipe and leaves the file")
    c.base_json = base_json


def register(c) -> None:
    """register: roles, reviews that stand, open recipes"""
    tmp, root, env, e4, base_json, champs = c.tmp, c.root, c.env, c.e4, c.base_json, c.champs
    # register: a champion is declared whatever the base config says; its recipe is the base config only where that says what the measured
    # runs ran (E4: other settings), else it is recorded as open
    keep_base = open(base_json, encoding="utf-8").read()
    kept_top = {path: open(path, "rb").read()
                for path in (os.path.join(root, "champions", "toy", f) for f in ("champions.json", "README.md"))}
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
    look = lambda verdict, ok=(0,): research(["review", "toy", "E4", "m", "--verdict", verdict, "--report", e4_note,  # noqa: E731
                                              "--by", "ar-critic"], env, ok=ok)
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
    assert f"steps: 300 in the config, {LONG} in the runs" in said["recipe_open"], said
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
    ran = json.load(open(rec_path(root, e4, "E4.m_s0", "config.json"), encoding="utf-8"))
    own_keys = ("name", "seed", "out_root", "gpu_mb")
    json.dump(dict(json.loads(keep_base), **{k: v for k, v in ran.items() if k not in own_keys}), open(base_json, "w", encoding="utf-8"))
    as_champion = ["register", "toy", "E4", "m", "--decision", "D1", "--role", "champion", "--no-commit"]
    assert "not committed" in json.loads(research(as_champion, env).stdout)["recipe_open"]
    back()
    research(["commit", "problems/toy/training/configs/base.json", "-m", "the settings of E4.m"], env)
    assert json.loads(research(as_champion, env).stdout)["recipe_open"] == ""
    now = json.load(open(champs, encoding="utf-8"))
    assert now["champion"] == "E4.m" and "E1.a" in now["comparison"], now
    assert json.load(open(os.path.join(root, "champions", "toy", "E4.m", "network.json"), encoding="utf-8"))["recipe"]["steps"] == LONG
    again = research(["register", "toy", "E4", "m", "--decision", "D1", "--role", "comparison"], env, ok=(1,)).stderr
    assert "would lose its recipe" in again, again[-2000:]
    open(base_json, "w", encoding="utf-8").write(keep_base)                    # this registration was only looked at: taken back
    # (what follows: back to the champion before)
    research(["commit", "problems/toy/training/configs/base.json", "-m", "the champion's settings again"], env)
    for path, data in kept_top.items():
        open(path, "wb").write(data)
    shutil.rmtree(os.path.join(root, "champions", "toy", "E4.m"))
    open(champs, "w").write("{")                                   # an unreadable champions.json refuses: never started afresh
    torn = research(["register", "toy", "E4", "m", "--decision", "D1", "--role", "comparison"], env, ok=(1,)).stderr
    assert "cannot be read" in torn and open(champs).read() == "{" \
        and not os.path.exists(os.path.join(root, "champions", "toy", "E4.m")), torn[-2000:]
    open(champs, "wb").write(kept_top[champs])
    comp = json.loads(research(["register", "toy", "E4", "m", "--decision", "D1", "--role", "comparison"], env).stdout)
    page = open(os.path.join(root, "champions", "toy", "README.md"), encoding="utf-8").read()
    assert comp["commit"] and "| comparison | `E4.m` |" in page and "| champion | `E1.a` |" in page, page
    assert json.loads(research(["tests", "toy", "--only", "champion"], env).stdout)["passed"]
    say("register: a champion with an open recipe where the base config does not say what ran, a comparison network beside it, "
        "both in the README")
    c.e1_net = e1_net


def reviewed_adopt(c) -> None:
    """a KEEP declared on an accepting review"""
    tmp, root, env, quick, e1, e1_net = c.tmp, c.root, c.env, c.quick, c.e1, c.e1_net
    # a KEEP (the card's rule script says so): a verdict.json whose gain was edited is refused, the verdict as judged is adopted
    e8 = json.loads(research(["new", "toy", "kept", "a rule that keeps"], env).stdout)["folder"]
    with open(os.path.join(root, e8, "judge.py"), "w", encoding="utf-8") as f:
        f.write('print(\'{"verdict": "KEEP", "reason": "the selftest rule keeps"}\')\n')
    write_card(root, e8, {"id": "E8", "title": "kept", "question": "q", "hypothesis": "h", "prediction": 0.1, "control": "c", "seeds": [0],
                          "arms": {"c": {"from": "E1.c"}, "a": {"set": {**quick, "width": 12}}},
                          "rule": {"script": "judge.py", "boot": 250}})
    wait(root, e8, json.loads(research(["start", "toy", "E8"], env).stdout)["started"])
    # the control comes from E1 (`from`) with a record of before the engine's hash was kept: compared without it, with a warning, not
    # INVALID
    c_rec = rec_path(root, e1, "E1.c_s0", "result.json")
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
    assert any(w.startswith("evaluation engine not compared: the records of E1.c_s0 hold none") for w in v8["arms"]["a"]["warnings"]), \
        v8["arms"]["a"]
    # one seed: the standard rule itself never keeps (the card's script did)
    assert v8["arms"]["a"]["standard"]["verdict"] != "KEEP", v8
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

    def reviewed(verdict: str, text: str = "## Numbers\nthe gain holds\n\n## Pictures\nthe maps look alike\n",
                 exp: str = "E8", arm: str = "a", ok=(0,)):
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
    a_rec = rec_path(root, e8, "E8.a_s0", "result.json")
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
    assert facts["decision"] == "review (ar-critic)" and facts["review"]["verdict"] == "accept" and facts["recipe"]["width"] == 12, \
        facts["review"]
    assert "review (ar-critic)" in open(os.path.join(root, "champions", "toy", "README.md"), encoding="utf-8").read()
    # the champion has changed since: that review is of another comparison
    assert "the champion" in alone().stderr
    say("adopt: a KEEP is judged again first; without a decision an accepting review of the records and the champion of now declares it; "
        "no review, a doubt, other records or another champion ask for the owner")
