"""champions/<problem>/: the champion and the comparison networks of a problem, their facts and the README written from them, and the
champion's recipe - the settings of the base config that give it, compared by `research tests` (`checks`).

index        champions.json (the champion, the comparison networks, the history); one that cannot be read refuses
facts_of     a network's facts from its runs' records (config, weights, numbers, identity, commit)
record       network.json and champions.json written, the old champion kept as a comparison network, the README written again
recipe       what an adoption writes into the base config (`adopted_settings`, `base_settings`: never a setting that takes weights from
             a stored run, `_weights_from`) and what differs between a config and a recipe (`recipe_differences`); where the base config
             cannot say what ran, the champion's recipe stays open (`open_recipe`)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

from research import gitio, records, spec
from research.launch import load_problem
from research.paths import ResearchError, experiment_dir, problem_dir, read_json, record_dir, rel, repo, write_json


# top-level keys that say nothing about the network: text, the run, memory
NOT_RECIPE = ("_about", "_weights_from", "name", "seed", "out_root", "gpu_mb")


MACHINE_KNOBS = ("workers",)                                                        # at any depth: how a run uses the machine


def champions_dir(problem: str) -> str:
    return os.path.join(repo(), "champions", problem)


def config_path(problem: str) -> str:
    return os.path.join(problem_dir(problem), load_problem(problem)["config"])


def index(problem: str) -> Dict[str, Any]:
    """champions.json; a problem with none has nothing registered. One that cannot be read (a merge conflict, a cut write) refuses: started
    afresh, the comparison networks and the history would be lost in the next commit"""
    path = os.path.join(champions_dir(problem), "champions.json")
    try:
        return read_json(path)
    except FileNotFoundError:
        return {"champion": None, "comparison": [], "history": []}
    except (OSError, ValueError) as e:
        raise ResearchError(f"{rel(path)} cannot be read ({type(e).__name__}: {e}): repair it from git first") from None


def weights_from(config: Dict[str, Any]) -> Tuple[str, ...]:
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


def differ_from_runs(config: Dict[str, Any], ran: List[Dict[str, Any]], named: Tuple[str, ...]) -> List[str]:
    return list(dict.fromkeys(d for r in ran for d in recipe_differences(config, r, "the runs", named)))


def as_recipe(config: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in config.items() if k not in ("_about", "_weights_from")}


def _dirty(path: str) -> bool:
    """has the file changes that are not committed? An adoption or a registration neither takes such a change along nor calls it a recipe"""
    return bool(gitio.git(repo(), "status", "--porcelain", "--", rel(path)))


def committed_base(problem: str) -> Tuple[Dict[str, Any], bool]:
    """-> (the base config as committed, whether the file has changes that are not): an open change may be half written, and it is no
    recipe"""
    path = config_path(problem)
    if not _dirty(path):
        return read_json(path), False
    try:
        return json.loads(gitio.show(repo(), "HEAD", rel(path))), True
    except ValueError as e:
        raise ResearchError(f"{rel(path)} as committed cannot be read ({e})") from None


def current(problem: str) -> Tuple[str, str]:
    """-> (the champion's name, a hash of its facts), ('', '') when none is registered; records that cannot be read refuse"""
    try:
        name = index(problem).get("champion") or ""
        if not name:
            return "", ""
        with open(os.path.join(champions_dir(problem), name, "network.json"), "rb") as f:
            return name, hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()[:16]
    except (OSError, AttributeError, TypeError) as e:
        raise ResearchError(f"champions/{problem} cannot be read ({type(e).__name__}: {e})") from None


def _run_config(problem: str, rid: str) -> Dict[str, Any]:
    try:
        return read_json(records.path(problem, rid, "config.json"))
    except (OSError, ValueError) as e:
        raise ResearchError(f"{rid}: its config.json cannot be read ({type(e).__name__}: {e})") from None


def adopted_settings(arm: Dict[str, Any], base: Dict[str, Any], recipe: Optional[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """-> (what an adoption writes into the base config: the arm's settings without those that take weights from a run, then those of
    --recipe; the settings of --recipe, json text)"""
    given, named = arm.get("set", {}), weights_from(base)
    took = _weight_settings(given, named)
    if recipe is None and took:
        raise ResearchError(f"the arm takes weights from a run ({', '.join(took)}): the base config gets settings, never that import. "
                            "Say with --recipe '<json>' which settings a run of the base config needs to give this network ('{}' when "
                            "the arm's other settings say it all)")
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
        raise ResearchError(f"--recipe takes weights from a run ({', '.join(_weight_settings(more, named))}): "
                            "the base config gets settings, never an import")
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
    text = lambda v: "-" if v is None else f"{v:.4g}" if isinstance(v, float) else \
        " ".join(str(v).split()).replace("|", "\\|")   # noqa: E731
    return "| " + " | ".join(text(c) for c in cells) + " |"


def readme(problem: str) -> str:
    """champions/<problem>/README.md as champions.json, the network.json files and the runs' records give it"""
    idx, nets = _registered(problem)
    top = champions_dir(problem)
    named = weights_from(committed_base(problem)[0])
    lines = [f"# {problem} champions", "",
             "Written by the research system (`research adopt` and `register`) from `champions.json`, the `network.json` files and "
             "the runs'",
             "records. Not edited by hand.",
             f"The code of a network is `../../problems/{problem}/` as its snapshot tag holds it; its weights are in the runs root of "
             "the machine file.",
             "Its settings are in `<network>/network.json`; `research tests` compares the base config with the champion's. "
             "Weights \"imported\":",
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
    champion = idx.get("champion")
    if champion and nets[champion].get("recipe_open"):
        lines += ["", "## Open recipe", "",
                  f"The base config does not give `{champion}` yet: {' '.join(str(nets[champion]['recipe_open']).split())}"]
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
        if name and nets[name].get("recipe_open"):               # declared without a recipe: said, not failed (nothing to compare with)
            out.append((f"champion recipe: open for {name} (the base config does not give it yet: "
                        f"{' '.join(str(nets[name]['recipe_open']).split())[:200]})", ""))
        elif name:
            champ = nets[name]
            config = read_json(config_path(problem))
            named = weights_from(config)
            # of before the recipe was kept
            recipes = [champ["recipe"]] if champ.get("recipe") else [s["config"] for s in champ["seeds"].values()]
            differ = list(dict.fromkeys(d for r in recipes for d in recipe_differences(config, r, "the champion", named)))
            more = f"; and {len(differ) - 3} more" if len(differ) > 3 else ""
            took = _imported(champ, named)
            said = f" (weights imported through {', '.join(took)}: no run shows that the base config trains them)" if took else ""
            out.append((f"champion recipe: the base config against {name}{said}", "" if not differ else
                        "; ".join(differ[:3]) + more + ". A change of the recipe is measured and registered (`research register`)"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ResearchError) as e:
        out.append(("champion records", f"champions/{problem} cannot be read ({type(e).__name__}: {e})"))
    return out


def facts_of(problem: str, exp_id: str, arm: str, card: Dict[str, Any], decision: str, how: str) -> Dict[str, Any]:
    seeds = {}
    for s in card["seeds"]:
        rid = f"{exp_id}.{arm}_s{s}"
        rec = records.where(problem, rid)
        try:
            run, res, cfg = (read_json(os.path.join(rec, f)) for f in ("run.json", "result.json", "config.json"))
            ident = res["identity"]
            seeds[str(s)] = {"run": rid, "config": cfg,
                             "weights": {"run_dir": f"{{runs}}/{rid}", "checkpoint": ident.get("checkpoint"),
                                         "sha256_16": ident.get("checkpoint_hash") or ident.get("sha1")},     # bev names it sha1
                             "split": res["split"], "frames": res["frames"], "scenes": res["scenes"],
                             "numbers": spec.key_numbers(load_problem(problem), res["numbers"]),
                             "result": rel(os.path.join(record_dir(problem, rid), "result.json")),
                             "per_scene": res["per_scene"], "cost": res.get("cost"), "identity": ident, "commit": run["commit"]}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise ResearchError(f"{rid}: its records cannot be read ({type(e).__name__}: {e}); "
                                "only a finished, evaluated run becomes a champion") from None
    prefix = load_problem(problem)["tag_prefix"]
    return {"name": f"{exp_id}.{arm}", "problem": problem, "experiment": exp_id, "arm": arm, "tag": f"{prefix}/{exp_id}",
            "decision": decision, "how": how, "date": time.strftime("%Y-%m-%d %H:%M"), "seeds": seeds}


def record(problem: str, facts: Dict[str, Any], role: str) -> List[str]:
    """write champions/<problem>/<name>/network.json and update champions.json; -> the paths written"""
    base = champions_dir(problem)
    folder = os.path.join(base, facts["name"])
    write_json(os.path.join(folder, "network.json"), facts)
    drawing = os.path.join(problem_dir(problem), "training", "architecture.svg")
    if os.path.isfile(drawing):
        shutil.copyfile(drawing, os.path.join(folder, "architecture.svg"))
    idx_path = os.path.join(base, "champions.json")
    idx = index(problem)
    if role == "champion":
        if idx.get("champion") and idx["champion"] != facts["name"]:
            idx["comparison"] = [idx["champion"]] + [c for c in idx["comparison"] if c != idx["champion"]]
        idx["champion"] = facts["name"]
    elif facts["name"] not in idx["comparison"]:
        idx["comparison"].append(facts["name"])
    idx["history"].append({"name": facts["name"], "role": role, "decision": facts["decision"], "date": facts["date"]})
    write_json(idx_path, idx)
    return [folder, idx_path, _write_readme(problem)]


def files_of(problem: str, name: str) -> List[str]:
    """what record writes"""
    return [os.path.join(champions_dir(problem), f) for f in ("champions.json", "README.md")] + \
        [os.path.join(champions_dir(problem), name, f) for f in ("network.json", "architecture.svg")]


def open_recipe(problem: str) -> str:
    """why the registered champion's recipe is open, '' when it is not (or nothing readable is registered)"""
    try:
        idx, nets = _registered(problem)
        return str(nets[idx["champion"]].get("recipe_open") or "") if idx.get("champion") else ""
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return ""


def base_settings(problem: str, arm: Dict[str, Any], recipe: Optional[str], rids: List[str]) -> Tuple[Dict[str, Any], str]:
    """-> (what the adoption writes into the base config, why the base config stays as it is, '' when it takes the settings). A wrong
    --recipe is refused; the state of the files is not"""
    cfg_path = config_path(problem)
    base, dirty = committed_base(problem)
    took = _weight_settings(arm.get("set", {}), weights_from(base))
    if recipe is None and took:
        return {}, f"the arm takes weights from a run ({', '.join(took)}) and no --recipe says what a run of the base config needs instead"
    settings, more = adopted_settings(arm, base, recipe)
    if dirty:
        return {}, f"{rel(cfg_path)} had changes that are not committed"
    differ = differ_from_runs(spec.merged(base, settings), [spec.merged(_run_config(problem, r), more) for r in rids], weights_from(base))
    if differ:
        return {}, f"the base config with the arm's settings is not what its runs ran: {'; '.join(differ[:5])}"
    return settings, ""
