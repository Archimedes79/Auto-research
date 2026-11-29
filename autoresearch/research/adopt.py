"""adopt: a winning arm becomes the problem's champion, on the owner's decided decision. One command makes the whole change.

1. the arm's verdict is KEEP and comes out again when judged once more from the records (or the adoption is by hand, with a reason);
2. the arm's settings become the defaults of the base config (its code is committed already: `start` refuses uncommitted code, and a new option
   enters the code default-off). A setting that takes weights from a stored run is never written: such an arm needs `--recipe`, the settings
   a run of the base config needs to give this network. Which settings take weights, a base config says in "_weights_from"; a value that
   starts with runs/ or {runs}/ is one without being listed. The new base config must be what the arm's runs ran, except in what --recipe
   names; it must have no change that is not committed;
3. the anchor test: the arm's runs (their folders must still exist) are evaluated again with the working tree's code, into a fresh folder,
   and must give the numbers of their records (within problem.json evaluate.anchor_tolerance). It repeats what the evaluation step does (the
   stored weights predict again, or - a problem that predicts in a step of its own - the stored predictions are scored again; the commit
   message says which): the new defaults of the base config are not run, a run of them is a new experiment;
4. champions/<problem>/ records the champion (its facts with the recipe, the base config as written; the old one stays as a comparison
   network) and its README is written from the records; one commit of base config and champion files.
Unless it gets through to that commit (a failed anchor test, an error, an interrupt), the base config and the champion files are put back
as they were.

register: the same facts for a network measured by an experiment of kind `measure` (an imported or re-measured network), without a code change;
its verdict must be DONE (`research judge --write`) and its run folders must exist. As champion only when the committed base config says what
the measured runs ran (it is the recipe).

`research tests` checks a registered champion (`checks`): the base config against its recipe, and the README against the records."""
from __future__ import annotations

import json
import os
import shutil
import stat
import time
from typing import Any, Dict, List, Optional, Tuple

from research import gates, gitio, records, spec
from research.launch import load_card, load_problem
from research.paths import ResearchError, experiment_dir, problem_dir, read_json, record_dir, rel, repo, run_dir, runs_root, write_json

NOT_RECIPE = ("_about", "_weights_from", "name", "seed", "out_root", "gpu_mb")   # top-level keys that say nothing about the network: text, the run, memory
MACHINE_KNOBS = ("workers",)                                                        # at any depth: how a run uses the machine


def champions_dir(problem: str) -> str:
    return os.path.join(repo(), "champions", problem)


def _config_path(problem: str) -> str:
    return os.path.join(problem_dir(problem), load_problem(problem)["config"])


def _index(problem: str) -> Dict[str, Any]:
    """champions.json; a problem with none has nothing registered. One that cannot be read (a merge conflict, a cut write) refuses: started
    afresh, the comparison networks and the history would be lost in the next commit"""
    path = os.path.join(champions_dir(problem), "champions.json")
    try:
        return read_json(path)
    except FileNotFoundError:
        return {"champion": None, "comparison": [], "history": []}
    except (OSError, ValueError) as e:
        raise ResearchError(f"{rel(path)} cannot be read ({type(e).__name__}: {e}): repair it from git first") from None


def _named(config: Dict[str, Any]) -> Tuple[str, ...]:
    """the settings a base config lists as taking weights from a stored run: "_weights_from": ["stage2.head_run", ...]"""
    return tuple(config.get("_weights_from", ()))


def names_a_run(value: Any) -> bool:
    """a value that points below the run root: it takes weights from a run, listed in "_weights_from" or not"""
    if isinstance(value, list):
        return any(names_a_run(v) for v in value)
    return isinstance(value, str) and value.startswith(("{runs}/", "runs/"))


def _off(value: Any) -> bool:
    """a switch that is off: null, 0, false, empty; a section whose "enabled" is off, or one of nothing but switches that are off"""
    if isinstance(value, dict):
        return _off(value["enabled"]) if "enabled" in value else all(_off(v) for v in value.values())
    return value in (None, False, "", [])


def _weight_settings(settings: Dict[str, Any], named: Tuple[str, ...], prefix: str = "") -> List[str]:
    """the settings (nested: 'stage2.head_run') by which these settings take weights from a stored run"""
    out = []
    for k, v in settings.items():
        path = prefix + k
        if isinstance(v, dict) and path not in named:
            out += _weight_settings(v, named, f"{path}.")
        elif not _off(v) and (path in named or names_a_run(v)):
            out.append(path)
    return out


def _without(settings: Dict[str, Any], paths: List[str], prefix: str = "") -> Dict[str, Any]:
    return {k: _without(v, paths, f"{prefix}{k}.") if isinstance(v, dict) else v for k, v in settings.items() if prefix + k not in paths}


def recipe_differences(config: Dict[str, Any], other: Dict[str, Any], them: str = "the champion", named: Tuple[str, ...] = (),
                       prefix: str = "") -> List[str]:
    """where a config and `other` (a champion's recipe, or what runs ran) say something else. Not compared: the keys of NOT_RECIPE, the
    machine's knobs, a section both switch off, and a setting by which the other side takes weights from a run while the config takes none.
    A setting only one side has must be off there (a new option enters the code default-off)"""
    out: List[str] = []
    for k in sorted(set(config) | set(other)):
        path = prefix + k
        if k in MACHINE_KNOBS or (not prefix and k in NOT_RECIPE):
            continue
        a, b = config.get(k), other.get(k)
        if isinstance(a, dict) and isinstance(b, dict) and path not in named:
            if not ("enabled" in a and "enabled" in b and _off(a) and _off(b)):
                out += recipe_differences(a, b, them, named, f"{path}.")
        elif _off(a) and not _off(b) and (path in named or names_a_run(b)):
            continue
        elif k not in config or k not in other:
            there, value = ("the config", a) if k in config else (them, b)
            if not _off(value):
                out.append(f"{path}: only in {there}, with {json.dumps(value)}")
        elif a != b:
            out.append(f"{path}: {json.dumps(a)} in the config, {json.dumps(b)} in {them}")
    return out


def _differ_from_runs(config: Dict[str, Any], ran: List[Dict[str, Any]], named: Tuple[str, ...]) -> List[str]:
    return list(dict.fromkeys(d for r in ran for d in recipe_differences(config, r, "the runs", named)))


def _as_recipe(config: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in config.items() if k not in ("_about", "_weights_from")}


def _committed(path: str) -> None:
    """the champion's recipe is the committed base config: an adoption or a registration neither takes along nor records an open change"""
    if gitio.git(repo(), "status", "--porcelain", "--", rel(path)):
        raise ResearchError(f"{rel(path)} has changes that are not committed: commit them (or put them aside) first")


def _run_config(problem: str, rid: str) -> Dict[str, Any]:
    try:
        return read_json(records.path(problem, rid, "config.json"))
    except (OSError, ValueError) as e:
        raise ResearchError(f"{rid}: its config.json cannot be read ({type(e).__name__}: {e})") from None


def _adopted_settings(arm: Dict[str, Any], base: Dict[str, Any], recipe: Optional[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """-> (what an adoption writes into the base config: the arm's settings without those that take weights from a run, then those of
    --recipe; the settings of --recipe, json text)"""
    given, named = arm.get("set", {}), _named(base)
    took = _weight_settings(given, named)
    if recipe is None and took:
        raise ResearchError(f"the arm takes weights from a run ({', '.join(took)}): the base config gets settings, never that import. Say with "
                            "--recipe '<json>' which settings a run of the base config needs to give this network ('{}' when the arm's other "
                            "settings say it all)")
    try:
        more = json.loads("{}" if recipe is None else recipe)
    except ValueError as e:
        raise ResearchError(f"--recipe is not json ({e})") from None
    if not isinstance(more, dict):
        raise ResearchError("--recipe: an object of settings, as an arm's \"set\"")
    wrong = [k for k in more if k in NOT_RECIPE and k != "gpu_mb"] + spec.unknown_settings(more, base)
    if wrong:
        raise ResearchError(f"--recipe: not a setting an adoption writes: {', '.join(wrong)}")
    if _weight_settings(more, named):
        raise ResearchError(f"--recipe takes weights from a run ({', '.join(_weight_settings(more, named))}): the base config gets settings, never an import")
    return spec.merged(_without(given, took), more), more


def _registered(problem: str) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """champions.json and the network.json of the champion and every comparison network, the champion first"""
    base = champions_dir(problem)
    idx = read_json(os.path.join(base, "champions.json"))
    names = ([idx["champion"]] if idx.get("champion") else []) + idx["comparison"]
    return idx, {n: read_json(os.path.join(base, n, "network.json")) for n in names}


def _result(problem: str, rid: str) -> Dict[str, Any]:
    """a run's result record, {} when it cannot be read"""
    try:
        got = read_json(records.path(problem, rid, "result.json"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError, ResearchError):
        return {}


def _imported(net: Dict[str, Any], named: Tuple[str, ...]) -> List[str]:
    """the settings by which a network's runs took weights from stored runs and which its recipe does not set"""
    def recipe_sets(path: str) -> bool:
        value: Any = net.get("recipe") or {}
        for part in path.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        return not _off(value)
    return sorted({p for s in net["seeds"].values() for p in _weight_settings(s["config"], named) if not recipe_sets(p)})


def _row(cells: List[Any]) -> str:
    text = lambda v: "-" if v is None else f"{v:.4g}" if isinstance(v, float) else " ".join(str(v).split()).replace("|", "\\|")   # noqa: E731
    return "| " + " | ".join(text(c) for c in cells) + " |"


def readme(problem: str) -> str:
    """champions/<problem>/README.md as champions.json, the network.json files and the runs' records give it"""
    idx, nets = _registered(problem)
    top = champions_dir(problem)
    named = _named(read_json(_config_path(problem)))
    lines = [f"# {problem} champions", "",
             "Written by the research system from `champions.json`, the `network.json` files and the runs' records: by `research adopt` and",
             f"`register`, or again by `research champions {problem} --decision D<n>`. Not edited by hand.",
             f"The code of a network is `../../problems/{problem}/` as its snapshot tag holds it; its weights are in the runs root of the machine file.",
             "Its settings are in `<network>/network.json`; `research tests` compares the base config with the champion's. Weights \"imported\":",
             "its runs took them from stored runs through the named settings, so no run here shows that the base config trains them.", ""]
    if not idx.get("champion"):
        lines += ["No champion yet.", ""]
    lines += [_row(["role", "network", "experiment", "snapshot tag", "decision", "how", "date", "weights"]), "|---" * 8 + "|"]
    for name, net in nets.items():
        try:
            card = os.path.relpath(os.path.join(experiment_dir(problem, net["experiment"]), "experiment.md"), top).replace(os.sep, "/")
            link = f"[{net['experiment']}]({card})"
        except ResearchError:
            link = net["experiment"]
        role = "champion" if name == idx.get("champion") else "comparison"
        took = _imported(net, named)
        weights = f"imported ({', '.join(f'`{p}`' for p in took)})" if took else "its runs trained them"
        lines.append(_row([role, f"`{name}`", link, f"`{net['tag']}`", net["decision"], net["how"], net["date"], weights]))
    rows = [(name, seed, s, _result(problem, s["run"])) for name, net in nets.items() for seed, s in net["seeds"].items()]
    held = {k: None for _, _, s, _ in rows for k in s["numbers"]}
    metrics = list(spec.key_numbers(load_problem(problem), held))                 # the score, the guards, the control floor
    costs = list(dict.fromkeys(k for *_, r in rows for k in r.get("numbers", {}) if k.startswith("cost.")))
    lines += ["", "## Numbers", "", "Numbers of different evaluators or splits are not comparable; times only between quiet runs.", "",
              _row(["network", "seed", "split", "frames", "evaluator", *metrics, *costs]), "|---" * (5 + len(metrics) + len(costs)) + "|"]
    for name, seed, s, r in rows:
        evaluator = str(r.get("evaluation", {}).get("evaluator") or "-")[:12]
        lines.append(_row([f"`{name}`", seed, s["split"], s["frames"], evaluator, *(s["numbers"].get(k) for k in metrics),
                           *(r.get("numbers", {}).get(k) for k in costs)]))
    return "\n".join(lines) + "\n"


def _write_readme(problem: str) -> str:
    path = os.path.join(champions_dir(problem), "README.md")
    text = readme(problem)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


def checks(problem: str) -> List[Tuple[str, str]]:
    """what `research tests` looks at once a problem has champions/<problem>/champions.json -> [(check, what is wrong, '' when nothing)]"""
    path = os.path.join(champions_dir(problem), "champions.json")
    if not os.path.isfile(path):
        return []
    out = []
    try:
        idx, nets = _registered(problem)
        name = idx.get("champion")
        if name:
            champ = nets[name]
            config = read_json(_config_path(problem))
            named = _named(config)
            recipes = [champ["recipe"]] if champ.get("recipe") else [s["config"] for s in champ["seeds"].values()]   # of before the recipe was kept
            differ = list(dict.fromkeys(d for r in recipes for d in recipe_differences(config, r, "the champion", named)))
            more = f"; and {len(differ) - 3} more" if len(differ) > 3 else ""
            took = _imported(champ, named)
            said = f" (weights imported through {', '.join(took)}: no run shows that the base config trains them)" if took else ""
            out.append((f"champion recipe: the base config against {name}{said}", "" if not differ else
                        "; ".join(differ[:3]) + more + ". A change of the recipe is measured and registered (`research register`)"))
        on_disk = os.path.join(champions_dir(problem), "README.md")
        text = ""
        if os.path.isfile(on_disk):
            with open(on_disk, encoding="utf-8") as f:
                text = f.read()
        out.append(("champion README against the records", "" if text == readme(problem) else
                    f"champions/{problem}/README.md is not what the records give: `research champions {problem} --decision D<n>` writes it"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ResearchError) as e:
        out.append(("champion records", f"champions/{problem} cannot be read ({type(e).__name__}: {e})"))
    return out


def write_readme(problem: str, decision: str, commit: bool = True) -> Dict[str, Any]:
    """champions/<problem>/README.md written again from the records (its form changed), on the owner's decided decision"""
    if decision not in gates.decided(problem):
        raise ResearchError(f"{decision} is not a decided decision of {problem}")
    path = os.path.join(champions_dir(problem), "README.md")
    if not os.path.isfile(os.path.join(champions_dir(problem), "champions.json")):
        raise ResearchError(f"champions/{problem} has no champions.json: nothing is registered")
    saved, done = _saved([path]), False
    try:
        _write_readme(problem)
        c = gitio.commit_paths(repo(), [rel(path)], f"champions/{problem}: the README written from the records under {decision}") if commit else ""
        done = True
    finally:
        if not done:
            _put_back(saved)
    return {"readme": rel(path), "commit": c}


def _facts(problem: str, exp_id: str, arm: str, card: Dict[str, Any], decision: str, how: str) -> Dict[str, Any]:
    seeds = {}
    for s in card["seeds"]:
        rid = f"{exp_id}.{arm}_s{s}"
        rec = records.where(problem, rid)
        try:
            run, res, cfg = (read_json(os.path.join(rec, f)) for f in ("run.json", "result.json", "config.json"))
            ident = res["identity"]
            seeds[str(s)] = {"run": rid, "config": cfg, "weights": {"run_dir": f"{{runs}}/{rid}", "checkpoint": ident.get("checkpoint"),
                                                                    "sha256_16": ident.get("checkpoint_hash") or ident.get("sha1")},     # bev names it sha1
                             "split": res["split"], "frames": res["frames"], "scenes": res["scenes"],
                             "numbers": spec.key_numbers(load_problem(problem), res["numbers"]), "result": rel(os.path.join(record_dir(problem, rid), "result.json")),
                             "per_scene": res["per_scene"], "cost": res.get("cost"), "identity": ident, "commit": run["commit"]}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise ResearchError(f"{rid}: its records cannot be read ({type(e).__name__}: {e}); only a finished, evaluated run becomes a champion") from None
    prefix = load_problem(problem)["tag_prefix"]
    return {"name": f"{exp_id}.{arm}", "problem": problem, "experiment": exp_id, "arm": arm, "tag": f"{prefix}/{exp_id}",
            "decision": decision, "how": how, "date": time.strftime("%Y-%m-%d %H:%M"), "seeds": seeds}


def _record(problem: str, facts: Dict[str, Any], role: str) -> List[str]:
    """write champions/<problem>/<name>/network.json and update champions.json; -> the paths written"""
    base = champions_dir(problem)
    folder = os.path.join(base, facts["name"])
    write_json(os.path.join(folder, "network.json"), facts)
    drawing = os.path.join(problem_dir(problem), "training", "architecture.svg")
    if os.path.isfile(drawing):
        shutil.copyfile(drawing, os.path.join(folder, "architecture.svg"))
    idx_path = os.path.join(base, "champions.json")
    idx = _index(problem)
    if role == "champion":
        if idx.get("champion") and idx["champion"] != facts["name"]:
            idx["comparison"] = [idx["champion"]] + [c for c in idx["comparison"] if c != idx["champion"]]
        idx["champion"] = facts["name"]
    elif facts["name"] not in idx["comparison"]:
        idx["comparison"].append(facts["name"])
    idx["history"].append({"name": facts["name"], "role": role, "decision": facts["decision"], "date": facts["date"]})
    write_json(idx_path, idx)
    return [folder, idx_path, _write_readme(problem)]


def _run_folders(problem: str, rids: List[str]) -> None:
    """the seeds' run folders must exist: the facts name their weights, and the anchor test evaluates them"""
    gone = [r for r in rids if not os.path.isdir(run_dir(problem, r))]
    if gone:
        raise ResearchError(f"the run folders of {', '.join(gone)} are gone (in {runs_root(problem)}): their weights cannot be a champion")


Saved = Dict[str, Optional[Tuple[bytes, int]]]                      # a file's bytes and mode, None: absent


def _saved(paths: List[str]) -> Saved:
    """these files as they are, to put them back"""
    out: Saved = {}
    for path in paths:
        try:
            with open(path, "rb") as f:
                out[path] = (f.read(), os.fstat(f.fileno()).st_mode)
        except FileNotFoundError:
            out[path] = None
    return out


def _put_back(saved: Saved) -> None:
    for path, was in saved.items():
        if was is not None:
            with open(path, "wb") as f:
                f.write(was[0])
            try:
                os.chmod(path, stat.S_IMODE(was[1]))                        # write_json made a new file: git sees a changed mode
            except OSError:
                pass                                                        # a file system that keeps no modes
        elif os.path.exists(path):
            os.remove(path)
    for folder in sorted({os.path.dirname(p) for p in saved}, key=len, reverse=True):
        try:
            os.rmdir(folder)                                                    # a folder the attempt made, empty again
        except OSError:
            pass


def _champion_files(problem: str, name: str) -> List[str]:
    """what _record writes"""
    return [os.path.join(champions_dir(problem), f) for f in ("champions.json", "README.md")] + \
        [os.path.join(champions_dir(problem), name, f) for f in ("network.json", "architecture.svg")]


def _anchor(problem: str, rids: List[str], tolerance: float) -> str:
    """the anchor test of every seed -> what it checked, as the evaluation step did it: the network ran again (it predicted), or the stored
    predictions were scored again (a problem that predicts in a step of its own)"""
    from research import upkeep
    ran = []
    for rid in rids:
        res = upkeep.anchor(problem, rid, tolerance)
        if not res["agree"]:
            raise ResearchError(f"the anchor test of {rid} failed (its evaluation step repeated with the working tree's code): "
                                f"{json.dumps(res['differ'], default=str)[:1500]}")
        ran.append(f"{rid}: {'the stored weights predicted again and were scored' if res.get('predicted') else 'its stored predictions scored again (the network did not run)'}")
    return f"anchor test with the working tree's evaluation, tolerance {tolerance}, the numbers of the records came out ({'; '.join(ran)})"


def _judged_again(problem: str, exp_id: str, arm: str, stored: Dict[str, Any]) -> None:
    """verdict.json is a file like any other: before a KEEP is acted on, the verdict is computed again from the snapshot's rule and the records,
    and the arm's verdict and gain must come out as verdict.json says"""
    from research import judge
    accepted = stored.get("rule_changed") or {}                 # a rule accepted by hand: under its decision, which must still be a decided one
    now = judge.judge(problem, exp_id, accepted.get("reason", ""), accepted.get("decision", ""))
    was, new = (v.get("arms", {}).get(arm, {}) for v in (stored, now))
    gains = (was.get("gain"), new.get("gain"))
    same_gain = gains == (None, None) or (all(isinstance(g, (int, float)) for g in gains) and abs(gains[0] - gains[1]) <= 1e-9)
    if now["verdict"] != "DONE" or was.get("verdict") != new.get("verdict") or not same_gain:
        raise ResearchError(f"the verdict.json of {exp_id} does not come out of the records: it says {arm} {was.get('verdict')} (gain {gains[0]}), "
                            f"judged again: {new.get('verdict') or now['verdict']} (gain {gains[1]}). Write it again with "
                            f"`research judge {problem} {exp_id} --write`")


def adopt(problem: str, exp_id: str, arm: str, decision: str, by_hand: str = "", tolerance: Optional[float] = None, commit: bool = True,
          recipe: Optional[str] = None) -> Dict[str, Any]:
    if decision not in gates.decided(problem):
        raise ResearchError(f"{decision} is not a decided decision of {problem}: adopting a champion is the owner's decision")
    root = repo()
    p = load_problem(problem)
    tag = f"{p['tag_prefix']}/{exp_id}"
    snap = gitio.tag_commit(root, tag)
    if not snap:
        raise ResearchError(f"{exp_id} has no snapshot {tag}")
    card = dict(load_card(problem, exp_id, at=snap), seeds=load_card(problem, exp_id)["seeds"])
    verdict = read_json(os.path.join(experiment_dir(problem, exp_id), "verdict.json"))
    v = verdict.get("arms", {}).get(arm, {}).get("verdict")
    if v != "KEEP" and not by_hand:
        raise ResearchError(f"the verdict of {exp_id}.{arm} is {v}: only a KEEP is adopted (or by hand, with a reason)")
    cfg_path = _config_path(problem)
    _committed(cfg_path)
    base = read_json(cfg_path)
    settings, more = _adopted_settings(card["arms"][arm], base, recipe)
    rids = [f"{exp_id}.{arm}_s{s}" for s in card["seeds"]]
    _run_folders(problem, rids)
    differ = _differ_from_runs(spec.merged(base, settings), [spec.merged(_run_config(problem, r), more) for r in rids], _named(base))
    if differ:
        raise ResearchError(f"the base config after this adoption would not be what the runs of {exp_id}.{arm} ran ({'; '.join(differ)}): name "
                            "in --recipe each setting in which the new base config is right, or run the arm on today's base config")
    if not by_hand:                                              # an adoption by hand rests on its reason, not on the verdict
        _judged_again(problem, exp_id, arm, verdict)
    tol = p["evaluate"].get("anchor_tolerance", 0.0) if tolerance is None else tolerance
    saved, done = _saved([cfg_path] + _champion_files(problem, f"{exp_id}.{arm}")), False
    _index(problem)                                              # an unreadable champions.json refuses before the anchor test, not after it
    try:
        checked = _anchor(problem, rids, tol) + "; the new defaults themselves were not run (a run of the base config shows them)"
        accepted = verdict.get("rule_changed")
        how = f"by hand: {by_hand}" if by_hand else "verdict KEEP"
        if accepted and not by_hand:
            how += f", judged by today's rule under {accepted.get('decision')}: {accepted.get('reason')}"
        facts = _facts(problem, exp_id, arm, card, decision, how)
        new_base = spec.merged(read_json(cfg_path), settings)    # the code is committed (start checks it): these settings become the defaults
        facts["recipe"] = _as_recipe(new_base)
        write_json(cfg_path, new_base)                           # only now, so the base config is not changed while the anchor test runs
        written = _record(problem, facts, "champion")
        paths_c = sorted({rel(cfg_path)} | {rel(x) for x in written})
        c = gitio.commit_paths(root, paths_c, f"adopt {exp_id}.{arm} ({problem}) as champion under {decision}\n\n{facts['how']}; the settings of {tag} "
                                              f"written as the defaults of the base config: {json.dumps(settings)}\n{checked}") if commit else ""
        done = True
    finally:
        if not done:                                                            # whatever stopped it before the commit: the working tree as it was
            _put_back(saved)
    return {"champion": facts["name"], "settings": settings, "commit": c}


def register(problem: str, exp_id: str, arm: str, decision: str, role: str, commit: bool = True) -> Dict[str, Any]:
    """the facts of a measured network (an experiment of kind measure) as champion or comparison network, on the owner's decision"""
    if role not in ("champion", "comparison"):
        raise ResearchError("role: champion or comparison")
    if decision not in gates.decided(problem):
        raise ResearchError(f"{decision} is not a decided decision of {problem}")
    p = load_problem(problem)
    snap = gitio.tag_commit(repo(), f"{p['tag_prefix']}/{exp_id}")
    if not snap:
        raise ResearchError(f"{exp_id} has no snapshot {p['tag_prefix']}/{exp_id}: only a started measurement is registered")
    card = dict(load_card(problem, exp_id, at=snap), seeds=load_card(problem, exp_id)["seeds"])     # the seeds the verdict covers, as judge takes them
    if card.get("kind") != "measure":
        raise ResearchError(f"{exp_id} is not a measurement: a compared arm becomes champion through adopt")
    try:
        verdict = read_json(os.path.join(experiment_dir(problem, exp_id), "verdict.json"))
    except (OSError, ValueError):
        verdict = {}
    if verdict.get("verdict") != "DONE" or arm not in verdict.get("arms", {}):
        raise ResearchError(f"{exp_id} has no DONE verdict with the arm {arm}: `research judge {problem} {exp_id} --write` first")
    _run_folders(problem, [f"{exp_id}.{arm}_s{s}" for s in card["seeds"]])
    cfg_path = _config_path(problem)
    if role == "champion":
        _committed(cfg_path)
    elif _index(problem).get("champion") == f"{exp_id}.{arm}":
        raise ResearchError(f"{exp_id}.{arm} is the champion: registered as a comparison network it would lose its recipe")
    saved, done = _saved(_champion_files(problem, f"{exp_id}.{arm}")), False
    try:
        facts = _facts(problem, exp_id, arm, card, decision, f"registered as {role}")
        if role == "champion":                                   # the base config is the champion's recipe: it must say what these runs ran
            base = read_json(cfg_path)
            facts["recipe"] = _as_recipe(base)
            differ = _differ_from_runs(facts["recipe"], [s["config"] for s in facts["seeds"].values()], _named(base))
            if differ:
                raise ResearchError(f"the base config of {problem} is not what the runs of {exp_id}.{arm} ran ({'; '.join(differ)}): commit the "
                                    "champion's settings to it first, then register")
        written = _record(problem, facts, role)
        c = gitio.commit_paths(repo(), [rel(x) for x in written], f"register {exp_id}.{arm} ({problem}) as {role} under {decision}") if commit else ""
        done = True
    finally:
        if not done:
            _put_back(saved)
    return {"name": facts["name"], "role": role, "commit": c}
