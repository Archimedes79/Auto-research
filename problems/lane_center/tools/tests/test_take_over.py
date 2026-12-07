"""Test of the take-over tool (`tools/take_over.py`): the default reading of D228 / D230 (the judge's verdict TIE or better and no guard broken; the budget's readings
are information, never pass or fail), and with `--rule budget` B1 - B5 and the third-seed flag on verdicts built here (the numbers of E461 and E476 are the stored
ones), the `from` lookup of a control through an older card, `pending` for a cost that was not measured quiet, the composed bars and the parameters. CPU, standard
library only, a second.

    python -P -m lane_center.tools.tests.test_take_over        (with the module path: README.md; not listed in problem.json: it is protected, the owner adds the line)"""
import contextlib
import io
import json
import os
import tempfile

from lane_center.tools import take_over as TO

RULE = dict(TO.BUDGET, rule="budget", d228_on="verdict")           # the budget as rules (--rule budget)
COMPOSED = dict(RULE, **TO.COMPOSED)
D228 = dict(RULE, rule="d228")                                              # the default of the tool since D230


def arm(diff, lo, hi, seeds, broken=(), verdict="TIE"):
    return dict(verdict=verdict, numbers=dict(pooled=dict(diff=diff, lo=lo, hi=hi), seeds={str(i): dict(diff=d) for i, d in enumerate(seeds)}), guards_broken=list(broken))


E461 = arm(-0.005575, -0.011875, 0.001259, (-0.004611, -0.006540))                      # E461 no8: pooled -0.0056 [-0.0119, +0.0013]
E476 = arm(-0.004662, -0.011619, 0.002483, (-0.001513, -0.007815), ("graph.lanes_found worse by 0.0131 > 0.01",))     # E476 mapnodes: a guard broken
GOOD = arm(0.004, -0.002, 0.010, (0.003, 0.005), verdict="TIE")


def status(rows):
    return {r["check"]: r["status"] for r in rows}


def checks():
    s = status(TO.pooled_checks(E461, RULE))
    assert s == dict(B1="fail", B2="fail", B3="fail", B4="pass"), s                      # E461: refused by B1 (-0.0119), and by the point and by seed 1
    s = status(TO.pooled_checks(E476, RULE))
    assert s == dict(B1="fail", B2="fail", B3="fail", B4="fail"), s                      # E476: -0.0116 (lower end), -0.0047, seed 1 -0.0078, lanes_found broken
    assert status(TO.pooled_checks(GOOD, RULE)) == dict(B1="pass", B2="pass", B3="pass", B4="pass")
    # each line alone: only the named one fails
    only = lambda a, k: [c for c, v in status(TO.pooled_checks(a, RULE)).items() if v == "fail"] == [k]    # noqa: E731
    assert only(arm(0.0, -0.0101, 0.01, (0.0, 0.0)), "B1")
    assert only(arm(-0.0031, -0.0099, 0.01, (-0.003, -0.003)), "B2")
    assert only(arm(0.0, -0.005, 0.01, (0.004, -0.0061)), "B3")
    assert only(arm(0.0, -0.005, 0.01, (0.0, 0.0), ("g",)), "B4")
    # the edges are in: exactly at the bar passes
    assert status(TO.pooled_checks(arm(-0.003, -0.010, 0.0, (-0.006, 0.0)), RULE)) == dict(B1="pass", B2="pass", B3="pass", B4="pass")
    # an arm without numbers (a killed arm) is refused; one seed is not enough for B3
    s = status(TO.pooled_checks(dict(verdict="CUT", guards_broken=None), RULE))
    assert s == dict(B1="fail", B2="fail", B3="fail", B4="fail"), s
    assert status(TO.pooled_checks(arm(0.01, 0.005, 0.02, (0.01,)), RULE))["B3"] == "fail"


def flag():
    f = TO.lo135_flag(E461, RULE)                                                        # 1.35 of the half width below the point
    assert abs(f["value"] - (-0.005575 - 1.35 * (-0.005575 + 0.011875))) < 1e-9 and f["flag"], f
    f = TO.lo135_flag(arm(0.02, 0.01, 0.03, (0.02, 0.02)), RULE)
    assert not f["flag"] and abs(f["value"] - (0.02 - 1.35 * 0.01)) < 1e-9, f
    f = TO.lo135_flag(arm(-0.0015, -0.004, 0.001, (0.0, -0.003)), RULE)                  # lo135 -0.0049 is fine, but B2 is met by 0.0015 only
    assert f["flag"] and len(f["why"]) == 1 and "B2 met by only" in f["why"][0], f
    assert not TO.lo135_flag(arm(0.0, -0.004, 0.004, (0.0, 0.0)), RULE)["flag"]            # B2 met by 0.003: no flag
    assert TO.lo135_flag(dict(verdict="CUT"), RULE) is None
    f = TO.lo135_flag(arm(0.0, -0.008, 0.008, (0.0, 0.0)), dict(RULE, lo135_floor=-0.020))  # a parameter
    assert not f["flag"], f


def cost():
    c = lambda ms, st: dict(ms=ms, step_s=st, why=dict(ms=["x"], step_s=["y"]), origin="E0.x")      # noqa: E731
    r = TO.cost_rows(c(21.5, 0.55), c(21.0, 0.50), RULE)                                  # +0.5 ms, +10 % (not above the bar)
    assert r["status"] == "pass", r
    assert TO.cost_rows(c(22.2, 0.50), c(21.0, 0.50), RULE)["status"] == "fail"           # +1.2 ms
    assert TO.cost_rows(c(21.0, 0.56), c(21.0, 0.50), RULE)["status"] == "fail"           # +12 % step time
    r = TO.cost_rows(c(None, 0.50), c(21.0, 0.50), RULE)
    assert r["status"] == "pending" and "pending" in r["value"], r                        # a missing quiet number is never a pass
    r = TO.cost_rows(c(None, 0.60), c(21.0, 0.50), RULE)
    assert r["status"] == "fail", r                                                      # a failed line still fails
    assert TO.cost_rows(c(22.2, 0.55), c(21.0, 0.50), COMPOSED)["status"] == "pass"       # the composed bars: +2.0 ms, +20 %
    assert TO.cost_rows(c(23.5, 0.50), c(21.0, 0.50), COMPOSED)["status"] == "fail"
    assert TO.cost_rows(c(22.2, 0.50), c(21.0, 0.50), dict(RULE, cost_ms=2.0))["status"] == "pass"   # a parameter


def decisions():
    rows = lambda *s: [dict(check=f"B{i}", status=v) for i, v in enumerate(s, 1)]         # noqa: E731
    assert TO.decision(rows("pass", "pass", "pass", "pass", "pass")) == "TAKE OVER"
    assert TO.decision(rows("pass", "pass", "pass", "pass", "pending")) == "PENDING (B5)"
    assert TO.decision(rows("fail", "pass", "fail", "pass", "pending")) == "REFUSED (B1, B3)"


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        if isinstance(obj, str):
            fh.write(obj)
        else:
            json.dump(obj, fh)


def run(root, eid, name, seed, ms=None, quiet=1.0, stage2=None, resumed=False, steps=20000):
    p = os.path.join(root, eid, "runs", f"{eid[:4]}.{name}_s{seed}")
    nums = {} if ms is None else {"cost.ms_median": ms, "cost.quiet": quiet}
    write(os.path.join(p, "result.json"), dict(numbers=nums))
    rec = dict(steps={} if stage2 is None else dict(stage2=dict(seconds=stage2)))
    if resumed:
        rec["resumed"] = "2026-12-05 10:25:01"
    write(os.path.join(p, "run.json"), rec)
    write(os.path.join(p, "config.json"), dict(stage2=dict(steps=steps)))


def card(root, eid, control, arms, from_arms=None):
    """a card folder `<eid>_x` with its verdict.json and the json block of an experiment.md (`from_arms` = {arm: 'E<n>.<arm>'})"""
    folder = os.path.join(root, f"{eid}_x")
    write(os.path.join(folder, "verdict.json"), dict(experiment=eid, control=control, seeds=[0, 1], min_effect=0.01, verdict="DONE", arms=arms))
    block = dict(id=eid, arms={a: {"from": f} for a, f in (from_arms or {}).items()})
    write(os.path.join(folder, "experiment.md"), f"# {eid}\n\n```json card\n{json.dumps(block)}\n```\n")
    return folder


def files():
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "experiments")
        # E100: an old card whose arm `base` is the stored base (quiet 21.0 ms, 0.50 s a step); E200: a part `a` against `from E100.base`
        for s in (0, 1):
            run(root, "E100_x", "base", s, ms=21.0, stage2=10000.0)
            run(root, "E200_x", "a", s, ms=21.6, stage2=11000.0)
        folder = card(root, "E200", "ctl", {"a": GOOD}, {"ctl": "E100.base"})
        res = TO.judge_card(folder, RULE)
        a = res["arms"]["a"]
        assert status(a["rows"]) == dict(B1="pass", B2="pass", B3="pass", B4="pass", B5="pass") and a["decision"] == "TAKE OVER", a
        assert "+0.60" in a["rows"][-1]["value"] and "+10.0%" in a["rows"][-1]["value"], a["rows"][-1]
        assert not a["third_seed"]
        # the same through the verdict.json path, and a card that is judged by the composed bars
        assert TO.judge_card(os.path.join(folder, "verdict.json"), RULE)["arms"]["a"]["decision"] == "TAKE OVER"
        assert "B1, B2, B3" in TO.judge_card(card(root, "E300", "ctl", {"no8": E461}, {"ctl": "E100.base"}), RULE)["arms"]["no8"]["decision"]
        # not quiet, a missing seed, a resumed run: pending, never pass
        run(root, "E200_x", "a", 1, ms=21.6, quiet=0.0, stage2=11000.0)
        a = TO.judge_card(folder, RULE)["arms"]["a"]
        assert a["decision"] == "PENDING (B5)" and "not timed quiet" in a["rows"][-1]["detail"], a
        run(root, "E200_x", "a", 1, ms=21.6, stage2=11000.0, resumed=True)
        a = TO.judge_card(folder, RULE)["arms"]["a"]
        assert a["decision"] == "PENDING (B5)" and "resumed" in a["rows"][-1]["detail"], a
        a = TO.judge_card(folder, RULE, step_s={"a": 0.55})["arms"]["a"]                   # the log's clock given by hand fills the step line (+10.0 %: at the bar)
        assert a["decision"] == "TAKE OVER", a
        # one run of the control that was never quiet: the control's ms is unknown
        run(root, "E200_x", "a", 1, ms=21.6, stage2=11000.0)
        run(root, "E100_x", "base", 1, ms=21.0, quiet=0.0, stage2=10000.0)
        a = TO.judge_card(folder, RULE)["arms"]["a"]
        assert a["decision"] == "PENDING (B5)", a
        # the control is a chain: E400's `ctl` is `from E200.a`, E200's `a` has its runs in its own folder
        top = card(root, "E400", "ctl", {"b": GOOD}, {"ctl": "E200.a"})
        for s in (0, 1):
            run(root, "E400_x", "b", s, ms=21.9, stage2=11100.0)
        assert TO.judge_card(top, RULE)["arms"]["b"]["decision"] == "TAKE OVER"
        # +1.1 ms: refused by the part's bar (1.0), taken over by the composed bar (2.0)
        for s in (0, 1):
            run(root, "E400_x", "b", s, ms=22.7, stage2=11000.0)
        assert TO.judge_card(top, RULE)["arms"]["b"]["decision"] == "REFUSED (B5)"
        assert TO.judge_card(top, COMPOSED)["arms"]["b"]["decision"] == "TAKE OVER"
        # a card that names no runs and has no `from`
        bare = card(root, "E500", "ctl", {"b": GOOD})
        assert TO.judge_card(bare, RULE)["arms"]["b"]["decision"] == "PENDING (B5)"


def d228():
    verdict = lambda v: dict(GOOD, verdict=v)                                                # noqa: E731
    # the default reading (D230): the judge's verdict TIE or better
    for v, want in (("KEEP", "pass"), ("TIE", "pass"), ("CUT", "fail"), ("INCONCLUSIVE", "fail"), ("INVALID", "fail")):
        assert status(TO.d228_rows(verdict(v), D228, 0.01))["D228"] == want, v
    assert status(TO.d228_rows(E461, D228, 0.01)) == dict(D228="pass", B4="pass")             # E461: a TIE, its lower end reaches below the band: taken over by D228
    assert TO.decision(TO.d228_rows(E476, D228, 0.01)) == "REFUSED (B4)"                      # E476: a TIE with a guard broken
    assert TO.decision(TO.d228_rows(dict(GOOD, verdict="CUT", guards_broken=["g"]), D228, 0.01)) == "REFUSED (D228, B4)"
    # the other readings of "no worse than the band": the pooled gain, the pooled lower end
    for a, lo_reading, diff_reading in ((E461, "fail", "pass"), (E476, "fail", "pass"), (GOOD, "pass", "pass")):       # E461 / E476: inside the band by the point, not by the lower end
        assert status(TO.d228_rows(a, dict(D228, d228_on="diff"), 0.01))["D228"] == diff_reading
        assert status(TO.d228_rows(a, dict(D228, d228_on="lo"), 0.01))["D228"] == lo_reading
    assert TO.decision(TO.d228_rows(E476, dict(D228, d228_on="lo"), 0.01)) == "REFUSED (D228, B4)"
    with tempfile.TemporaryDirectory() as tmp:
        folder = card(tmp, "E600", "ctl", {"no8": E461, "m": E476, "g": GOOD, "cut": dict(E461, verdict="CUT")})
        res = TO.judge_card(folder, D228)["arms"]
        assert [res[k]["decision"] for k in ("no8", "m", "g", "cut")] == ["TAKE OVER", "REFUSED (B4)", "TAKE OVER", "REFUSED (D228)"], {k: v["decision"] for k, v in res.items()}
        assert all({x["check"] for x in r["rows"]} == {"D228", "B4"} and not r["third_seed"] for r in res.values())            # only D228 and the guards decide
        # the budget's readings are there as information: B1 - B3 and the cost, every line `info`, none pass or fail; the cost is pending and does not hold E461 back
        no8 = res["no8"]
        assert [x["check"] for x in no8["info"]] == ["B1", "B2", "B3", "B5"] and {x["status"] for x in no8["info"]} == {"info"}, no8["info"]
        assert [x["note"] for x in no8["info"]] == ["bar missed", "bar missed", "bar missed", "pending"], no8["info"]
        assert no8["lo135"]["flag"], no8                                                          # shown (information), but no third seed is asked in this mode
        text = TO.render({"experiment": "E600", "control": "ctl", "mode": "part", "rule": "d228", "verdict": "DONE", "arms": {"no8": no8}})
        assert "information, not rules" in text and "INFO (bar missed)" in text and "=> TAKE OVER" in text and "FAIL" not in text and "PASS" in text and "third seed first" not in text, text
        assert "(information)" in text and "FLAG" in text, text
        lo = TO.judge_card(folder, dict(D228, d228_on="lo"))["arms"]
        assert lo["no8"]["decision"] == "REFUSED (D228)"
        # --rule budget: the same card, the budget decides
        assert TO.judge_card(folder, RULE)["arms"]["no8"]["decision"] == "REFUSED (B1, B2, B3)"


def cli():
    with contextlib.redirect_stdout(io.StringIO()) as out_help:
        try:
            TO.main(["--help"])
        except SystemExit as e:
            assert e.code == 0
    assert "--composed" in out_help.getvalue() and "--rule" in out_help.getvalue()          # the help text itself formats (a bare % in a help string breaks it)
    with tempfile.TemporaryDirectory() as tmp:
        folder = card(tmp, "E700", "ctl", {"no8": E461})
        with contextlib.redirect_stdout(io.StringIO()):
            out = TO.main([folder, "--rule", "budget", "--b1", "-0.02", "--b2", "-0.01", "--b3", "-0.01", "--json"])
        assert out[0]["arms"]["no8"]["rows"][0]["status"] == "pass" and out[0]["arms"]["no8"]["decision"] == "PENDING (B5)", out    # the thresholds are parameters
        with contextlib.redirect_stdout(io.StringIO()):
            out = TO.main([folder])                                                               # the default: D228 / D230
        assert out[0]["rule"] == "d228" and out[0]["arms"]["no8"]["decision"] == "TAKE OVER" and out[0]["arms"]["no8"]["info"], out
        with contextlib.redirect_stdout(io.StringIO()):
            out = TO.main([folder, "--rule", "d228", "--d228-on", "lo"])
        assert out[0]["arms"]["no8"]["decision"] == "REFUSED (D228)"
        text = TO.render(TO.judge_card(folder, RULE))
        assert "REFUSED (B1, B2, B3)" in text and "FLAG" in text and "-0.0056" in text and "third seed first" not in text, text    # a refused part needs no third seed
        flagged = arm(0.006, -0.004, 0.016, (0.007, 0.005))                                     # lo135 = 0.006 - 1.35 x 0.010 = -0.0075: no flag; shrink the margin of B2 instead
        near = TO.render(TO.judge_card(card(tmp, "E701", "ctl", {"x": arm(-0.0015, -0.004, 0.001, (0.0, -0.003))}), dict(RULE, b1=-0.02)))
        assert "PENDING (B5)  + a third seed first" in near and "B2 met by only" in near, near
        assert not TO.judge_card(card(tmp, "E702", "ctl", {"x": flagged}), RULE)["arms"]["x"]["third_seed"]


def main():
    for t in (checks, flag, cost, decisions, files, d228, cli):
        t()
    print("test_take_over ok: the D228 / D230 default (verdict TIE or better, no guard) with the budget as information; --rule budget: B1 - B5, the third-seed flag, `from` lookups, "
          "pending costs, the composed bars, the parameters")


if __name__ == "__main__":
    main()
