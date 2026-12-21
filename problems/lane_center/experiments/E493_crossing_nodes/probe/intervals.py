"""E493 task 4: the paired intervals of the card's three comparisons on the two scores the card names (graph.topo_F1, graph.junction_F1), per seed and pooled, from the
judge's own computation (`research.judge._compute`, the bootstrap over the 22 VAL scenes, in the snapshot's environment: cwd `<code>/problems/lane_center`, as E459 did).
It is no verdict: the verdict is `research judge`'s; this gives the intervals the card reads beside it that the judge's single score does not (the junction F1 interval, and
the pair nodestep against steprule).

    research py lane_center [--write <folder>] <this file> [--exp E493] [--boot 2000] [--code <checkout>] [--json OUT]
    research py lane_center <this file> --test E479                       # the test: recompute a stored verdict, it must equal the judge's numbers

The pairs (variant minus control): nodestep - base, steprule - base, nodestep - steprule; `base` = E479.a (the card's stored control). Runs are the experiment's own
`<exp>.<arm>_s<seed>` records (a record must be a finished run with a result). `--code` is the checkout whose code computes (default: the one this file is in; after the start
the snapshot's, `research.worker.ensure_code`). `--json` writes below the runs root or a `--write` folder, e.g. next to the verdict."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 5))                                       # the checkout this file is in
sys.path.insert(0, os.path.join(ROOT, "autoresearch"))

from research import judge as J  # noqa: E402
from research.launch import load_card, load_problem  # noqa: E402

PROBLEM = "lane_center"
METRICS = ("graph.topo_F1", "graph.junction_F1")
BASE = "E479.a"                                                                             # the stored control: its runs E479.a_s0, E479.a_s1


def runs_of(arm, seeds):
    exp, name = arm.split(".")
    return {str(s): f"{exp}.{name}_s{s}" for s in seeds}


def records(arm, seeds):
    """the finished, unkilled run records of an arm's seeds (the judge's own reading of them); a missing or killed run stops the script"""
    got, missing, killed = J._results(PROBLEM, runs_of(arm, seeds))
    assert not missing and not killed, (arm, missing, killed)
    return got


def eval_ids(arm, seeds):
    return {s: r["result"]["evaluation"]["id"] for s, r in records(arm, seeds).items()}


def found_seeds(arm, upto=4):
    """the seeds of an arm that have a finished, unkilled run (what a verdict of `arm` could use)"""
    out = []
    for s in range(upto):
        got, missing, killed = J._results(PROBLEM, runs_of(arm, [s]))
        if not missing and not killed:
            out.append(s)
    return out


def compute(p, code, metric, control, variant, boot):
    seeds = sorted(set(control) & set(variant), key=int)
    q = {"score": metric, "guards": [], "boot": boot, "control": {s: control[s] for s in seeds}, "variant": {s: variant[s] for s in seeds}}
    return J._compute(PROBLEM, code, p, q)


def pair(p, code, variant_arm, control_arm, seeds, boot):
    """variant - control on the card's scores. The judge's own test first (`research.judge.incomparable`): the records of both arms must be scored on the same split, frames, ground
    truth, evaluator and metrics (and the recorded engine, runtime and scene list where both hold them); `_compute` itself reduces both arms with the control's definitions and would pass
    arms that were not"""
    v, c = records(variant_arm, seeds), records(control_arm, seeds)
    bad = J.incomparable(list(v.values()) + list(c.values()))
    assert not bad, f"{variant_arm} and {control_arm} are not comparable: {bad}"
    ids = lambda recs: {s: r["result"]["evaluation"]["id"] for s, r in recs.items()}  # noqa: E731
    return {m: compute(p, code, m, ids(c), ids(v), boot) for m in METRICS}


def show(name, res):
    for m, num in res.items():
        po = num["pooled"]
        line = f"{name:<24} {m:<20} pooled {po['diff']:+.4f} [{po['lo']:+.4f}, {po['hi']:+.4f}]  (control {po['control']:.4f}, variant {po['variant']:.4f}, {po['n_scenes']} scenes)"
        print(line + "".join(f"  s{s} {x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]" for s, x in sorted(num["seeds"].items())), flush=True)
        for w in num.get("warnings") or []:                                                      # e.g. "N scenes are in only one arm: the interval uses the M common ones"
            print(f"    WARNING {m}: {w}", flush=True)


def test(exp, code, p):
    """the stored verdict of `exp` recomputed: every arm's pooled and per-seed numbers of the score must equal the judge's to the last digit"""
    card = load_card(PROBLEM, exp)
    verdict = json.load(open(os.path.join(ROOT, "problems", PROBLEM, "experiments", next(d for d in os.listdir(os.path.join(ROOT, "problems", PROBLEM, "experiments"))
                                                                                              if d.startswith(exp + "_")), "verdict.json"), encoding="utf-8"))
    control = card["control"]
    c = J._results(PROBLEM, J._arm_runs(PROBLEM, card, control))[0]
    bad = n = 0
    for arm, stored in verdict["arms"].items():
        if "numbers" not in stored:
            continue
        v = J._results(PROBLEM, J._arm_runs(PROBLEM, card, arm))[0]
        seeds = sorted(set(c) & set(v), key=int)
        num = compute(p, code, verdict["score"], {s: c[s]["result"]["evaluation"]["id"] for s in seeds}, {s: v[s]["result"]["evaluation"]["id"] for s in seeds}, verdict["boot"])
        for key in ("lo", "hi", "diff", "control", "variant"):
            n += 1
            same = num["pooled"][key] == stored["numbers"]["pooled"][key]
            bad += not same
            print(f"{arm} pooled {key}: recomputed {num['pooled'][key]!r} stored {stored['numbers']['pooled'][key]!r} {'ok' if same else 'DIFFERENT'}")
        for s, x in stored["numbers"]["seeds"].items():
            for key in ("lo", "hi", "diff"):
                n += 1
                same = num["seeds"][s][key] == x[key]
                bad += not same
                print(f"{arm} seed {s} {key}: recomputed {num['seeds'][s][key]!r} stored {x[key]!r} {'ok' if same else 'DIFFERENT'}")
    assert n > 0, f"the verdict of {exp} holds no arm with numbers: nothing was compared (a vacuous pass)"
    print(f"the stored verdict of {exp} against its recomputation: {n - bad} of {n} numbers equal")
    return not bad


def selftest(exp, p):
    """the main path without its bootstrap (seconds): `records`, `eval_ids`, `found_seeds`, the judge's comparability test on the records of a stored verdict's arms, and `show` fed with the
    stored numbers of that verdict. The pair path itself (`pair`) is the same functions around `compute`, which `--test` ran"""
    card = load_card(PROBLEM, exp)
    folder = next(d for d in os.listdir(os.path.join(ROOT, "problems", PROBLEM, "experiments")) if d.startswith(exp + "_"))
    verdict = json.load(open(os.path.join(ROOT, "problems", PROBLEM, "experiments", folder, "verdict.json"), encoding="utf-8"))
    c = J._results(PROBLEM, J._arm_runs(PROBLEM, card, card["control"]))[0]
    for arm, stored in verdict["arms"].items():
        if "numbers" not in stored:
            continue
        v = J._results(PROBLEM, J._arm_runs(PROBLEM, card, arm))[0]
        bad = J.incomparable(list(c.values()) + list(v.values()))
        assert not bad, bad
        show(f"{exp} {arm} (stored)", {verdict["score"]: stored["numbers"]})
    exp_arm = next(a for a in card["arms"] if a != card["control"] and "from" not in card["arms"][a])
    seeds = found_seeds(f"{exp}.{exp_arm}")
    print(f"{exp}.{exp_arm}: seeds with a finished run {seeds}; eval ids {eval_ids(f'{exp}.{exp_arm}', seeds)}")
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="E493")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--code", default=ROOT)
    ap.add_argument("--seeds", default="auto", help="'auto' = the seeds that have a finished, unkilled run in both arms of a comparison (the card runs seed 0 first), else a comma list")
    ap.add_argument("--json")
    ap.add_argument("--test", metavar="EXP", help="recompute the stored verdict of EXP and compare")
    ap.add_argument("--selftest", metavar="EXP", help="the main path without its bootstrap, on the records and the stored numbers of EXP (seconds)")
    a = ap.parse_args()
    p = load_problem(PROBLEM)
    if a.test:
        sys.exit(0 if test(a.test, a.code, p) else 1)
    if a.selftest:
        selftest(a.selftest, p)
        return
    out = {}
    for variant, control in ((f"{a.exp}.nodestep", BASE), (f"{a.exp}.steprule", BASE), (f"{a.exp}.nodestep", f"{a.exp}.steprule")):
        name = f"{variant.split('.')[1]} - {control.split('.')[1] if control.startswith(a.exp) else 'base'}"
        seeds = sorted(set(found_seeds(variant)) & set(found_seeds(control))) if a.seeds == "auto" else [int(s) for s in a.seeds.split(",")]
        assert seeds, f"{variant} and {control} have no seed with a finished run in both"
        print(f"{name}: seeds {seeds}", flush=True)
        out[name] = pair(p, a.code, variant, control, seeds, a.boot)
        show(name, out[name])
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(dict(exp=a.exp, boot=a.boot, code=a.code, base=BASE, pairs=out), open(a.json, "w", encoding="utf-8"), indent=1)
        print("written", a.json)


if __name__ == "__main__":
    main()
