"""new, check, start, test: from a card to running workers.

check = the card and problem.json against their schemas, the references, the card against its snapshot; before the first start also the
code: committed, and in the package style (pkgcheck.py).
start = check -> the snapshot (one commit + tag <prefix>/E<n> per experiment; a later start of the same experiment reuses it and refuses a
card that changed since) -> per run config.json and run.json in the records (in the run root until `judge --write`: records.py) -> one
worker process per run. Runs that exist are not started again (a stopped or failed run is continued with `resume`)."""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from research import fence, gates, gitio, records, spec
from research.paths import (CORE, ResearchError, child_env, core_step, exp_number, experiment_dir, module_path, problem_dir, read_json,
                            rel, repo, run_dir, run_id, write_json)

SNAPSHOT_PATHS = ("autoresearch", "GtGenerator", "datasets")       # besides the problem's own folder: the code a run may import


def load_problem(problem: str, root: Optional[str] = None, at: Optional[str] = None) -> Dict[str, Any]:
    """problem.json of the working tree, or of commit `at`; checked"""
    path = os.path.join(problem_dir(problem, root), "problem.json")
    try:
        p = json.loads(gitio.show(root or repo(), at, rel(path, root)) if at else open(path, encoding="utf-8").read())
    except ValueError as e:
        raise ResearchError(f"{path}: not json ({e})") from None
    errs = spec.problem_errors(p, problem)
    if errs:
        raise ResearchError("\n".join(errs))
    return p


def load_card(problem: str, exp_id: str, root: Optional[str] = None, at: Optional[str] = None) -> Dict[str, Any]:
    path = os.path.join(experiment_dir(problem, exp_id, root), "experiment.md")
    if at:
        text = gitio.show(root or repo(), at, rel(path, root))
    elif os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            text = f.read()
    else:
        raise ResearchError(f"{rel(path, root)} is missing: the experiment's card (`research new` writes it from the template)")
    card = spec.parse_card(text, rel(path, root))
    if card.get("id") != exp_id:
        raise ResearchError(f"{rel(path, root)}: the card's id is {card.get('id')!r}, name the experiment by it (not {exp_id!r})")
    return card


def base_config(problem: str, p: Dict[str, Any], root: Optional[str] = None, at: Optional[str] = None) -> Dict[str, Any]:
    path = os.path.join(problem_dir(problem, root), p["config"])
    try:
        cfg = json.loads(gitio.show(root or repo(), at, rel(path, root)) if at else open(path, encoding="utf-8").read())
    except (OSError, ResearchError) as e:
        raise ResearchError(f"the base config {p['config']}: {e}") from None
    missing = [k for k in spec.CONFIG_KEYS if k not in cfg]
    if missing:
        raise ResearchError(f"the base config {p['config']} lacks {missing}")
    return cfg


# ------------------------------------------------------------------------------------------------ new
TEMPLATE = os.path.join(CORE, "templates", "experiment.md")


def _numbers(base: str) -> List[int]:
    """the experiment numbers the folders of `base` carry"""
    return [exp_number(m.group(1)) for d in os.listdir(base) for m in [re.match(r"^(E\d+)(_|$)", d)] if m]


def _worktree_path(path: str) -> str:
    """a worktree path as git wrote it, usable here: one written by Windows git (C:/x) is /mnt/c/x under WSL"""
    m = re.match(r"^([A-Za-z]):/(.*)$", path)
    return f"/mnt/{m.group(1).lower()}/{m.group(2)}" if m and os.sep == "/" else path


def _numbers_elsewhere(base: str, tag_prefix: str) -> List[int]:
    """the experiment numbers taken beyond this checkout: the folders of `base` on every local and remote-tracking branch, in every other
    worktree (a card not committed yet) and the snapshot tags <tag_prefix>/E<n>; [] outside a git repository"""
    root = repo()
    folder = rel(base, root).replace(os.sep, "/")
    refs = gitio.git(root, "for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes", check=False).splitlines()
    names = [n for r in refs if not r.endswith("/HEAD")
             for n in gitio.git(root, "ls-tree", "--name-only", r, "--", folder + "/", check=False).splitlines()]
    names += [t[len(tag_prefix) + 1:] for t in gitio.git(root, "tag", "--list", f"{tag_prefix}/E*", check=False).splitlines()]
    trees = [_worktree_path(line[len("worktree "):])
             for line in gitio.git(root, "worktree", "list", "--porcelain", check=False).splitlines() if line.startswith("worktree ")]
    names += [d for t in trees for there in [os.path.join(t, folder)] if os.path.isdir(there) for d in os.listdir(there)]
    return [exp_number(m.group(1)) for n in names for m in [re.match(r"^(?:.*/)?(E\d+)(_|$)", n)] if m]


def _new_folder(base: str, n: int, slug: str) -> str:
    """the folder E<n>_<slug> made, '' when the number n is not free. The number must be unique, not the folder name, so its claim (a folder
    .E<n>.claim, which one caller only can make) is held while the folders are looked at and the new one is made"""
    claim = os.path.join(base, f".E{n}.claim")
    try:
        os.mkdir(claim)
    except FileExistsError:                                      # another caller is taking n (or died doing it: n is skipped)
        return ""
    try:
        if n in _numbers(base):
            return ""
        path = os.path.join(base, f"E{n:03d}_{slug}")
        os.mkdir(path)
        return path
    finally:
        os.rmdir(claim)


def new_problem(name: str, decision: str) -> Dict[str, Any]:
    """a new problem from the toy under a decided decision of the root DECISIONS.md (it writes the new problem's protected files): the toy's
    code and texts without its records, the package renamed (`toy.`, `"toy"`, `research py toy` -> the new name; `toy` in its texts), its
    name, tag prefix and data root set, an empty TEST log, PROBLEM.md from the template and a DESIGN.md to fill. -> the folder and what
    is left to do"""
    if not re.match(r"^[a-z][a-z0-9_]*$", name):
        raise ResearchError(f"problem name {name!r}: lower-case letters, digits and _, a letter first")
    if decision not in gates.decided():
        raise ResearchError(f"{decision} is not a decided decision of the root DECISIONS.md: a new problem adds protected files")
    dest = os.path.join(repo(), "problems", name)
    if os.path.exists(dest):
        raise ResearchError(f"{rel(dest)} exists")
    shutil.copytree(problem_dir("toy"), dest,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "experiments", "ledger.csv", "reports", "temp"))
    for path in glob.glob(os.path.join(dest, "**", "*.*"), recursive=True):
        ext = os.path.splitext(path)[1]
        if ext not in (".py", ".json", ".md"):
            continue
        text = open(path, encoding="utf-8").read()
        if ext == ".md":
            new_text = re.sub(r"\btoy\b", name, text)
        else:
            new_text = re.sub(r"\btoy\.", f"{name}.", text).replace('"toy"', f'"{name}"').replace("research py toy", f"research py {name}")
        if new_text != text:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(new_text)
    p = read_json(os.path.join(dest, "problem.json"))                     # PROBLEM.md is the owner's: protected
    write_json(os.path.join(dest, "problem.json"), dict(p, name=name, tag_prefix=name, protected=p.get("protected", []) + ["PROBLEM.md"]))
    cfg = os.path.join(dest, p["config"])
    write_json(cfg, dict(read_json(cfg), name=name, data_root=f"{{data}}/{name}"))
    problem_md = open(os.path.join(CORE, "templates", "problem.md"), encoding="utf-8").read().replace("<name>", name)
    texts = {"TEST_LOG.md": f"# TEST log of {name}\n\nA TEST evaluation is `research test {name} <run>` for a run named below under a "
                            "decided decision.\n\n## Runs\n| date | run | decision | note |\n|---|---|---|---|\n",
             "PROBLEM.md": problem_md, "DESIGN.md": DESIGN.format(name=name)}
    for file, text in texts.items():
        with open(os.path.join(dest, file), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return {"folder": rel(dest), "decision": decision,
            "next": ["PROBLEM.md with the owner (goal, chain, metrics, gaps), DESIGN.md (the modules and their rules), README.md",
                     "the data, ground truth, network, loss, metric and their tests in place of the disc (REFERENCE.md, 'Extending')",
                     f"research tests {name}, then research commit problems/{name} -m ..."]}


DESIGN = """# DESIGN - {name}

The modules of the product and the rules they obey. A card names the rows it changes (its Design delta); a verdict updates them.

## The chain
| module | job | code |
|---|---|---|

## Rules
| rule | why | open to attack when |
|---|---|---|
"""


def new(problem: str, title: str, slug: str) -> str:
    """the next experiment folder with the card template; -> its path. Callers in one checkout never get the same number; numbers taken on
    another branch (another chat's worktree) or by a snapshot tag are skipped as well"""
    if not re.match(r"^[a-z0-9][a-z0-9_]*$", slug):
        raise ResearchError(f"slug {slug!r}: lower-case letters, digits and _")
    p = load_problem(problem)
    try:
        left = fence.waiting(problem)
    except ResearchError:                                            # no machine file: nothing of this machine waits
        left = []
    if left:
        raise ResearchError("an experiment that has its verdict still has scratch: " + "; ".join(left) + ". Settle it before the next "
                            "experiment (D233): what matters becomes a tracked file of its experiment, the rest goes with "
                            "`research rm <folder> --why \"...\"` (while the introduction lasts: after ar-critic's cross-check, with "
                            "--reviewed-by ar-critic)")
    base = os.path.join(problem_dir(problem), "experiments")
    os.makedirs(base, exist_ok=True)
    n = max(_numbers(base) + _numbers_elsewhere(base, p["tag_prefix"]) + [p.get("first_experiment", 1) - 1])
    with open(TEMPLATE, encoding="utf-8") as f:
        text = f.read()
    path = ""
    while not path:
        n += 1
        path = _new_folder(base, n, slug)
    with open(os.path.join(path, "experiment.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("E000", f"E{n}").replace('"<title>"', json.dumps(title)).replace("<title>", title))
    return path


def scratch_of(problem: str, folder: str) -> str:
    """the scratch folder of the experiment in `folder` (fence.scratch_dir), made; '' on a machine without a machine file"""
    try:
        path = fence.scratch_dir(problem, os.path.basename(folder).split("_")[0])
        os.makedirs(path, exist_ok=True)
    except (ResearchError, OSError):
        return ""
    return path


# ------------------------------------------------------------------------------------------------ check
def runs_of(card: Dict[str, Any], arms: Optional[Sequence[str]] = None,
            seeds: Optional[Sequence[int]] = None) -> List[Tuple[str, str, int]]:
    """(run id, arm, seed) of the runs this experiment makes (arms with 'from' reuse stored runs and make none)"""
    arms = list(arms or card["arms"])
    seeds = list(seeds if seeds is not None else card["seeds"])
    bad = [a for a in arms if a not in card["arms"]] + [str(s) for s in seeds if s not in card["seeds"]]
    if bad:
        raise ResearchError(f"not in the card: {', '.join(bad)}")
    return [(run_id(card["id"], a, s), a, s) for s in seeds for a in arms if "from" not in card["arms"][a]]


def check(problem: str, exp_id: str) -> Dict[str, Any]:
    """everything start would refuse, without starting anything: -> {errors, runs, tag}"""
    errors: List[str] = []
    p = load_problem(problem)
    card = load_card(problem, exp_id)
    cfg = base_config(problem, p)
    errors += spec.card_errors(card, p, cfg)
    for name, arm in card["arms"].items():
        if arm.get("from"):
            try:
                experiment_dir(problem, arm["from"].split(".")[0])
            except ResearchError as e:
                errors.append(f"arm {name}: {e}")
    tag = f"{p['tag_prefix']}/{exp_id}"
    commit = gitio.tag_commit(repo(), tag)
    if commit:
        try:
            if not spec.same_rule(load_card(problem, exp_id, at=commit), card):
                errors.append(f"the card changed since its snapshot {tag}: the rule is what the tag holds (only seeds may be added); "
                              "a changed experiment is a new experiment")
        except ResearchError as e:
            errors.append(f"the snapshot {tag}: {e}")
    else:
        dirty = uncommitted_code(problem)
        if dirty:
            errors.append("the code is not committed (a run executes a commit, and an experiment's code is committed default-off "
                          "before its start): " + ", ".join(dirty[:8]) + (f" and {len(dirty) - 8} more" if len(dirty) > 8 else ""))
        errors += style_errors(problem, p)
    return {"errors": errors, "runs": [r for r, _, _ in runs_of(card)] if not errors else [], "tag": tag, "snapshot": commit[:12]}


def style_errors(problem: str, p: Dict[str, Any]) -> List[str]:
    """the breaks of the package style in the problem's code (research/pkgcheck.py, static), checked by the problem's interpreter: the
    python that runs the code parses it"""
    r = subprocess.run(core_step(p["python"], "research.pkgcheck", problem_dir(problem)), cwd=problem_dir(problem),
                       env=child_env(PYTHONPATH=module_path(repo(), problem)), capture_output=True, text=True)
    try:
        found = json.loads(r.stdout)
    except ValueError:
        return [f"the package style could not be checked (research/pkgcheck.py): {r.stderr.strip()[-500:]}"]
    return [f"package style (research/pkgcheck.py): {e}" for e in found]


def code_paths(problem: str) -> List[str]:
    """what a run imports: the core and the data-set services, and the problem's folder without its records and its literature"""
    root = repo()
    pdir = rel(problem_dir(problem))
    outside = ("experiments", "ledger.csv", "literature")
    return [x for x in SNAPSHOT_PATHS if os.path.isdir(os.path.join(root, x))] + [pdir] + [f":(exclude){pdir}/{x}" for x in outside]


def uncommitted_code(problem: str) -> List[str]:
    """files of the code that differ from HEAD or are new (ignored files aside): another chat's half-done edit never becomes a run's code"""
    out = gitio.git(repo(), "status", "--porcelain", "--untracked-files=all", "--", *code_paths(problem))
    # git() strips: the first line may have lost its leading blank
    return [ln.split(maxsplit=1)[1] for ln in out.splitlines() if ln.strip()]


# ------------------------------------------------------------------------------------------------ start
def start(problem: str, exp_id: str, arms: Optional[Sequence[str]] = None, seeds: Optional[Sequence[int]] = None,
          spawn: bool = True) -> Dict[str, Any]:
    c = check(problem, exp_id)
    if c["errors"]:
        raise ResearchError("refused:\n  " + "\n  ".join(c["errors"]))
    root = repo()
    card = load_card(problem, exp_id)
    todo = runs_of(card, arms, seeds)
    commit = gitio.tag_commit(root, c["tag"])
    if not commit:                                               # HEAD (the code is committed: check) plus the experiment's own folder
        commit = gitio.snapshot(root, [rel(experiment_dir(problem, exp_id))],
                                f"{exp_id} ({problem}): {card['title']}\n\nsnapshot of research start; the runs execute this commit",
                                c["tag"])
    p = load_problem(problem, at=commit)                         # from here on everything is read from the snapshot
    seeds_now = card["seeds"]
    # the rule of the snapshot; only added seeds come from the working card
    card = dict(load_card(problem, exp_id, at=commit), seeds=seeds_now)
    cfg = base_config(problem, p, at=commit)
    started, skipped = [], []
    for rid, arm, seed in todo:
        if records.exists(problem, rid, "run.json"):
            skipped.append(f"{rid} ({read_json(records.path(problem, rid, 'run.json')).get('status')})")
            continue
        rec = records.live(problem, rid)                         # in the run root until `judge --write` copies it into git
        write_json(os.path.join(rec, "config.json"), spec.compose(cfg, card, arm, seed, rid))
        write_json(os.path.join(rec, "run.json"), {"run": rid, "problem": problem, "experiment": exp_id, "arm": arm, "seed": seed,
                                                    "commit": commit, "tag": c["tag"],
                                                    "steps": {s: {"status": "pending"} for s in spec.steps_of(card, p)},
                                                    "status": "queued", "created": time.strftime("%Y-%m-%d %H:%M:%S")})
        started.append(rid)
    for rid in started if spawn else []:                         # every record first, then the workers
        spawn_worker(problem, rid)
    return {"tag": c["tag"], "commit": commit[:12], "started": started, "skipped": skipped}


def spawn_worker(problem: str, rid: str, extra: Sequence[str] = ()) -> None:
    """one detached worker process for one run (this interpreter: the worker needs only the standard library)"""
    out = run_dir(problem, rid)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, RESEARCH_REPO=repo(), PYTHONPATH=CORE)
    with open(os.path.join(out, "worker.log"), "ab") as log:
        subprocess.Popen([sys.executable, "-m", "research", "worker", problem, rid, *extra], cwd=CORE, env=env, stdout=log,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)


# ------------------------------------------------------------------------------------------------ TEST
def test(problem: str, rid: str, spawn: bool = True) -> Dict[str, Any]:
    """evaluate a finished run once on the holdout split: only under a row of the TEST log with a decided decision"""
    why = gates.test_refusal(problem, rid)
    if why:
        raise ResearchError(f"TEST refused: {why}")
    run = read_json(records.path(problem, rid, "run.json"))
    if run.get("status") != "ok":
        raise ResearchError(f"{rid} is {run.get('status')}: only a finished run is evaluated on TEST")
    if records.exists(problem, rid, "test.json"):
        raise ResearchError(f"{rid} has a TEST result already: a TEST use is once")
    if spawn:
        spawn_worker(problem, rid, ["--test"])
    return {"run": rid, "started": spawn}

