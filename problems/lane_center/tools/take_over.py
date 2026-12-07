"""The take-over of a part of base v2, computed from the files of a finished card, never by hand.

**The rule is D228's own (D230, the owner, 2026-12-07; `--rule d228`, the default).** A *part* is one arm that changes the base. It is taken over where its run is no
worse than its card's control by the band and breaks no guard: the judge's verdict TIE or better (`--d228-on verdict`, the default; the judge's own band rule) and
`guards_broken` empty (the judge's own guards). `--d228-on diff` reads the pooled gain against the band instead, `--d228-on lo` the pooled lower end against the band
(stricter: a TIE whose interval reaches below the band is refused).

**The budget's readings are named and optional (`--rule budget` makes them rules; in the default mode they are printed as information, never as pass or fail).**
Against the control, two seeds, from `verdict.json`:
    B1  numbers.pooled.lo                 >= -0.010   (the pooled lower end)
    B2  numbers.pooled.diff               >= -0.003   (the pooled point)
    B3  every numbers.seeds.<s>.diff      >= -0.006
    B4  guards_broken                     empty       (a rule in both modes)
    B5  cost: quiet ms per frame <= control + 1.0 ms, training time a step <= control + 10 %   (a missing quiet number is `pending`, never `pass`)
plus the flag lo135 = diff - 1.35 * (diff - lo): below -0.010, or B2 met by less than 0.002, would ask for a third seed (the bootstrap is over 22 scenes, the true
interval is wider than the printed one). `--composed` takes the cost bars of the composed base against the champion (+ 2.0 ms, + 20 % step time); the composed base
is reported against `E472.skipgap` as information. Every threshold is a parameter; the defaults are the values of the cards' README.

    python3 -m research py lane_center -m lane_center.tools.take_over experiments/E<n>_<slug> [more cards] [--rule budget] [--composed] [--d228-on verdict|diff|lo] [--json]

Reads only `verdict.json` of a card; for B5 also `result.json` (cost.ms_median, cost.quiet) and `run.json` + `config.json` (the stage 2 wall time and its
step count) of the arm's runs and of the control's: an arm with `from` is looked up through the card's `experiment.md` in its experiment's folder (the
card's sibling folder, or `--experiments DIR`). The wall time of a resumed run is not a step time (`pending`); `--step-s ARM=SECONDS` gives the measured
seconds a step of an arm (the log's clock) where the records have none, e.g. for a champion that was imported. CPU, standard library only."""
import argparse
import glob
import json
import os
import re
import sys

BUDGET = dict(b1=-0.010, b2=-0.003, b3=-0.006, cost_ms=1.0, cost_step=0.10, lo135_factor=1.35, lo135_floor=-0.010, b2_margin=0.002, min_seeds=2)
COMPOSED = dict(cost_ms=2.0, cost_step=0.20)                       # the composed base against the champion (README, "the composed base")
FROM = re.compile(r"^(E\d+)\.([A-Za-z0-9_]+)$")
MAX_HOPS = 5                                                       # a `from` arm may itself be a `from` arm of an older card
EPS = 1e-9                                                         # a number exactly at a bar passes (float noise must not decide)
D228_OK = ("TIE", "KEEP")                                          # the judge's verdicts that are "TIE or better"
INFO = {"pass": "bar met", "fail": "bar missed", "pending": "pending"}   # what an information line says of a budget reading: never pass or fail


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def row(key, text, status, value="", detail=""):
    return dict(check=key, text=text, status=status, value=value, detail=detail)


def as_info(r):
    """a budget reading shown as information: no pass or fail, only whether its bar is met"""
    return dict(r, status="info", note=INFO[r["status"]])


# ------------------------------------------------------------------------------------------------------------------------------ B1 - B4, lo135
def pooled_checks(arm, rule):
    """-> rows B1 - B4 of one arm of a verdict (`arm` = verdict["arms"][name]); an arm without numbers fails B1 - B3"""
    nums = arm.get("numbers") or {}
    pooled = nums.get("pooled") or {}
    seeds = nums.get("seeds") or {}
    out = []
    lo, diff = pooled.get("lo"), pooled.get("diff")
    if lo is None or diff is None:
        why = f"no numbers (verdict {arm.get('verdict')})"
        out += [row("B1", f"pooled lo >= {rule['b1']:+.3f}", "fail", "-", why), row("B2", f"pooled diff >= {rule['b2']:+.3f}", "fail", "-", why),
                row("B3", f"every seed >= {rule['b3']:+.3f}", "fail", "-", why)]
    else:
        out.append(row("B1", f"pooled lo >= {rule['b1']:+.3f}", "pass" if lo >= rule["b1"] - EPS else "fail", f"{lo:+.4f}"))
        out.append(row("B2", f"pooled diff >= {rule['b2']:+.3f}", "pass" if diff >= rule["b2"] - EPS else "fail", f"{diff:+.4f}"))
        diffs = {s: v.get("diff") for s, v in seeds.items()}
        if not diffs or any(v is None for v in diffs.values()):
            out.append(row("B3", f"every seed >= {rule['b3']:+.3f}", "fail", "-", "no seed numbers"))
        else:
            worst = min(diffs, key=lambda s: diffs[s])
            ok = diffs[worst] >= rule["b3"] - EPS and len(diffs) >= rule["min_seeds"]
            detail = f"worst seed {worst}" + (f"; only {len(diffs)} seed(s), {rule['min_seeds']} needed" if len(diffs) < rule["min_seeds"] else "")
            out.append(row("B3", f"every seed >= {rule['b3']:+.3f}", "pass" if ok else "fail", f"{diffs[worst]:+.4f}", detail))
    broken = arm.get("guards_broken")
    out.append(row("B4", "guards_broken empty", "pass" if broken == [] else "fail", "none" if broken == [] else ("unknown" if broken is None else f"{len(broken)}"),
                   "; ".join(broken or [])))
    return out


def lo135_flag(arm, rule):
    """lo135 = diff - f (diff - lo), f = 1.35: -> dict(value, flag, why). Flag: below the floor, or B2 met by less than the margin. None without numbers"""
    pooled = (arm.get("numbers") or {}).get("pooled") or {}
    lo, diff = pooled.get("lo"), pooled.get("diff")
    if lo is None or diff is None:
        return None
    value = diff - rule["lo135_factor"] * (diff - lo)
    why = []
    if value < rule["lo135_floor"]:
        why.append(f"lo135 {value:+.4f} < {rule['lo135_floor']:+.3f}")
    if 0 <= diff - rule["b2"] < rule["b2_margin"]:
        why.append(f"B2 met by only {diff - rule['b2']:.4f} (< {rule['b2_margin']})")
    return dict(value=value, flag=bool(why), why=why)


# ------------------------------------------------------------------------------------------------------------------------------ B5, the cost
def card_json(folder):
    """the json block of a card's experiment.md ({} if there is none)"""
    try:
        text = open(os.path.join(folder, "experiment.md"), encoding="utf-8").read()
        return json.loads(text.split("```json card")[1].split("```")[0])
    except (OSError, IndexError, ValueError):
        return {}


def experiment_folder(experiments, eid):
    found = sorted(glob.glob(os.path.join(experiments, f"{eid}_*")))
    return found[0] if found else None


def run_folders(folder, eid, arm, seeds, experiments, hops=0):
    """the run folder of every seed of an arm: the card's own runs/, else through the arm's `from` (an older card's folder) -> ({seed: folder or None}, origin text)"""
    own = {s: os.path.join(folder, "runs", f"{eid}.{arm}_s{s}") for s in seeds}
    if all(os.path.isdir(p) for p in own.values()):
        return own, f"{eid}.{arm}"
    src = (card_json(folder).get("arms", {}).get(arm) or {}).get("from")
    m = FROM.match(src or "")
    if not m or hops >= MAX_HOPS:
        return {s: None for s in seeds}, f"{eid}.{arm}: no run folders" + ("" if m else " and no `from`")
    other = experiment_folder(experiments, m.group(1))
    if other is None:
        return {s: None for s in seeds}, f"{src}: experiment folder {m.group(1)}_* not found in {experiments}"
    return run_folders(other, m.group(1), m.group(2), seeds, experiments, hops + 1)


def run_cost(path):
    """-> dict(ms, quiet, step_s, why) of one run folder: cost.ms_median and cost.quiet of result.json, seconds / steps of stage 2 of run.json + config.json;
    why = {"ms": [...], "step_s": [...]}: what is missing and why"""
    out = dict(ms=None, quiet=False, step_s=None, why=dict(ms=[], step_s=[]))
    if path is None or not os.path.isdir(path):
        out["why"]["ms"].append("no run folder")
        out["why"]["step_s"].append("no run folder")
        return out
    try:
        nums = read_json(os.path.join(path, "result.json")).get("numbers", {})
        out["ms"], out["quiet"] = nums.get("cost.ms_median"), nums.get("cost.quiet") == 1.0
        if out["ms"] is None:
            out["why"]["ms"].append("no cost.ms_median")
        elif not out["quiet"]:
            out["why"]["ms"].append("not timed quiet (cost.quiet is not 1)")
    except (OSError, ValueError):
        out["why"]["ms"].append("no result.json")
    try:
        rec, cfg = read_json(os.path.join(path, "run.json")), read_json(os.path.join(path, "config.json"))
        sec = (rec.get("steps", {}).get("stage2") or {}).get("seconds")
        steps = (cfg.get("stage2") or {}).get("steps")
        if rec.get("resumed"):
            out["why"]["step_s"].append("stage 2 was resumed (its wall time covers the last piece only)")
        elif sec and steps:
            out["step_s"] = sec / steps
        else:
            out["why"]["step_s"].append("no stage 2 time in the records")
    except (OSError, ValueError):
        out["why"]["step_s"].append("no run.json / config.json")
    return out


def arm_cost(folder, eid, arm, seeds, experiments, step_s=None):
    """-> dict(ms, step_s, why, origin): the mean over the seeds; None where one seed lacks the number (never a mean of the others); step_s given = a measured override"""
    dirs, origin = run_folders(folder, eid, arm, seeds, experiments)
    runs = {s: run_cost(p) for s, p in dirs.items()}
    ms = [r["ms"] for r in runs.values() if r["ms"] is not None and r["quiet"]]
    ms = sum(ms) / len(ms) if len(ms) == len(runs) and runs else None
    st = [r["step_s"] for r in runs.values() if r["step_s"] is not None]
    st = sum(st) / len(st) if len(st) == len(runs) and runs else None
    if step_s is not None:
        st = step_s
    why = {k: list(dict.fromkeys(w for r in runs.values() for w in r["why"][k])) for k in ("ms", "step_s")}
    if origin.count(":"):                                                                  # the run folders were not found: the origin says why
        why = {k: [origin] for k in why}
    return dict(ms=ms, step_s=st, why=why, origin=origin)


def cost_rows(arm, control, rule):
    """-> the B5 row: pass / fail / pending from the arm's and the control's dict(ms, step_s, why, origin); a number that is missing is `pending`"""
    parts, status, why = [], [], []
    for key, label, bar, rel in (("ms", "quiet ms", rule["cost_ms"], False), ("step_s", "s / step", rule["cost_step"], True)):
        a, c = arm.get(key), control.get(key)
        if a is None or c is None:
            parts.append(f"{label}: pending")
            status.append("pending")
            why += [f"{label} of {who.get('origin', '?')}: {', '.join(who['why'][key]) or 'missing'}" for who in (arm, control) if who.get(key) is None]
            continue
        delta = a / c - 1.0 if rel else a - c
        parts.append(f"{label} {c:.3f} -> {a:.3f} ({delta:+.1%}, bar {bar:+.0%})" if rel else f"{label} {c:.2f} -> {a:.2f} ({delta:+.2f}, bar {bar:+.2f})")
        status.append("pass" if delta <= bar + EPS else "fail")
    final = "fail" if "fail" in status else ("pending" if "pending" in status else "pass")
    return row("B5", f"cost <= control + {rule['cost_ms']:.1f} ms, + {rule['cost_step']:.0%} step", final, "; ".join(parts), "; ".join(why) if final == "pending" else "")


# ------------------------------------------------------------------------------------------------------------------------------ one card
def d228_rows(arm, rule, band):
    """D228 (1) as D230 reads it: no worse than the control by the band (the judge's verdict TIE or better; `--d228-on diff` / `lo`: the pooled gain / lower end against
    the band) and no guard broken. -> the two rows that decide"""
    on = rule["d228_on"]
    if on == "verdict":
        v = arm.get("verdict")
        ok = v in D228_OK
        rows = [row("D228", "judge's verdict TIE or better", "pass" if ok else "fail", str(v), "" if ok else (arm.get("reason") or ""))]
    else:
        x = ((arm.get("numbers") or {}).get("pooled") or {}).get(on)
        rows = [row("D228", f"pooled {on} >= -{band:.3f} (the band)", "fail" if x is None else ("pass" if x >= -band - EPS else "fail"),
                    "-" if x is None else f"{x:+.4f}", "no numbers" if x is None else "")]
    broken = arm.get("guards_broken")
    rows.append(row("B4", "guards_broken empty", "pass" if broken == [] else "fail", "none" if broken == [] else "unknown" if broken is None else f"{len(broken)}", "; ".join(broken or [])))
    return rows


def decision(rows):
    fails = [r["check"] for r in rows if r["status"] == "fail"]
    pend = [r["check"] for r in rows if r["status"] == "pending"]
    if fails:
        return "REFUSED (" + ", ".join(fails) + ")"
    return "PENDING (" + ", ".join(pend) + ")" if pend else "TAKE OVER"


def judge_card(card, rule, experiments=None, composed=False, step_s=None):
    """-> dict for one card folder (or its verdict.json): per arm `rows` (what decides: D228 + guards, or B1 - B5 with `--rule budget`), `info` (the budget readings
    in the default mode), lo135, the decision"""
    card = os.path.dirname(card) if card.endswith(".json") else card
    experiments = experiments or os.path.dirname(os.path.abspath(card))
    verdict = read_json(os.path.join(card, "verdict.json"))
    eid, control, seeds = verdict["experiment"], verdict.get("control"), [str(s) for s in verdict.get("seeds", [])]
    band = verdict.get("min_effect", 0.01)
    budget = rule["rule"] == "budget"
    out = dict(experiment=eid, control=control, mode="composed" if composed else "part", rule=rule["rule"], verdict=verdict.get("verdict"), arms={})
    cost_control = arm_cost(card, eid, control, seeds, experiments, (step_s or {}).get(control))
    for name, arm in verdict["arms"].items():
        checks, flag = pooled_checks(arm, rule), lo135_flag(arm, rule)
        cost = cost_rows(arm_cost(card, eid, name, seeds, experiments, (step_s or {}).get(name)), cost_control, rule)
        rows, info = (checks + [cost], []) if budget else (d228_rows(arm, rule, band), [as_info(r) for r in checks[:3] + [cost]])
        p = (arm.get("numbers") or {}).get("pooled") or {}
        out["arms"][name] = dict(judge=arm.get("verdict"), pooled=[p.get(k) for k in ("diff", "lo", "hi")], seeds={s: v.get("diff") for s, v in ((arm.get("numbers") or {}).get("seeds") or {}).items()},
                                 rows=rows, info=info, lo135=flag, decision=decision(rows), third_seed=bool(budget and flag and flag["flag"]))
    return out


def render(result):
    lines = [f"{result['experiment']}  control {result['control']}  mode {result['mode']}  rule {result['rule']}" + ("" if result["verdict"] == "DONE" else f"  (verdict.json says {result['verdict']})")]

    def show(r):
        status = f"INFO ({r['note']})" if r["status"] == "info" else r["status"].upper()
        return f"    {r['check']:<4} {r['text']:<46} {r['value']:<44} {status}" + (f"  [{r['detail']}]" if r["detail"] else "")

    for name, a in result["arms"].items():
        d, lo, hi = a["pooled"]
        pooled = "no pooled numbers" if d is None else f"pooled {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  seeds " + " ".join(f"{s}:{v:+.4f}" for s, v in a["seeds"].items())
        lines.append(f"  arm {name}  (judge: {a['judge']})  {pooled}")
        lines += [show(r) for r in a["rows"]]
        if a["info"]:
            lines.append("    information, not rules (the budget's readings; `--rule budget` makes them rules):")
            lines += [show(r) for r in a["info"]]
        f = a["lo135"]
        if f is not None:
            lines.append(f"    lo135 = {f['value']:+.4f}" + (f"   FLAG: {'; '.join(f['why'])} -> a third seed" if f["flag"] else "   no flag") + ("" if result["rule"] == "budget" else "   (information)"))
        lines.append(f"    => {a['decision']}" + ("  + a third seed first (lo135 flag)" if a["third_seed"] and not a["decision"].startswith("REFUSED") else ""))
    return "\n".join(lines)


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cards", nargs="+", help="experiment folders (or their verdict.json)")
    ap.add_argument("--composed", action="store_true", help=f"the cost bars of the composed base against the champion: {COMPOSED['cost_ms']} ms and {COMPOSED['cost_step'] * 100:.0f} %% of the step time")
    ap.add_argument("--rule", choices=("d228", "budget"), default="d228", help="d228 (default, D230): the judge's verdict TIE or better and no guard broken decide, the "
                    "budget's readings B1 - B3, B5 and lo135 are information; budget: B1 - B5 decide")
    ap.add_argument("--d228-on", choices=("verdict", "diff", "lo"), default="verdict", help="what --rule d228 holds against the band: the judge's verdict (default), the pooled gain "
                    "or its lower end")
    for k, v in BUDGET.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=None, help=f"default {v}" + (f" ({COMPOSED[k]} with --composed)" if k in COMPOSED else ""))
    ap.add_argument("--experiments", help="the folder that holds the experiments a `from` arm points to (default: the card's parent)")
    ap.add_argument("--step-s", action="append", default=[], metavar="ARM=SECONDS", help="the measured seconds a training step of an arm (the log's clock)")
    ap.add_argument("--json", action="store_true", help="print the result as json")
    return ap.parse_args(argv)


def rule_of(args):
    rule = dict(BUDGET, **(COMPOSED if args.composed else {}), rule=args.rule, d228_on=args.d228_on)
    rule.update({k: getattr(args, k) for k in BUDGET if getattr(args, k) is not None})
    return rule


def main(argv=None):
    args = parse_args(argv)
    rule = rule_of(args)
    step_s = {k: float(v) for k, v in (s.split("=", 1) for s in args.step_s)}
    results = [judge_card(c, rule, args.experiments, args.composed, step_s) for c in args.cards]
    print(json.dumps(results, indent=1) if args.json else "\n\n".join(render(r) for r in results))
    return results


if __name__ == "__main__":
    main(sys.argv[1:])
