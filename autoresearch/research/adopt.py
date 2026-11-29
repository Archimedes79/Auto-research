"""adopt and register: an arm becomes the problem's champion on the numbers and a review of them (review.py). One command makes the whole
change.

What declares a champion (D171): the evaluation's numbers and a review of them, quantitative and qualitative. An accept of unchanged records
is enough for an adoption of a KEEP (or the registration of a measured network). Every case of doubt is the owner's: no accept (a doubt or a
reject stands), another verdict, other records or another champion since the review, for `adopt` a verdict that is no KEEP; then
`--decision D<n>` names the owner's decided answer (`review.warrant`).

adopt:
1. the arm's verdict comes out again when judged once more from the records (not for an adoption by hand, with a reason);
2. the anchor test: the arm's runs (their folders must still exist) are evaluated again with the working tree's code, into a fresh folder,
   and must give the numbers of their records (within problem.json evaluate.anchor_tolerance). It repeats what the evaluation step does (the
   stored weights predict again, or - a problem that predicts in a step of its own - the stored predictions are scored again; the commit
   message says which): the new defaults of the base config are not run, a run of them is a new experiment;
3. the arm's settings become the defaults of the base config (its code is committed already: `start` refuses uncommitted code, and a new
   option enters the code default-off). A setting that takes weights from a stored run is never written; `--recipe` names the settings a
   run of the base config needs instead (champions.py: the recipe). Where the base config cannot take them truthfully, the champion is
   declared all the same, the base config stays as it is and the champion's facts say why (`recipe_open`): the files do not hold up a
   champion, they say what is still to do;
4. champions/<problem>/ records the champion (champions.record); one commit of base config and champion files.
Unless it gets through to that commit (a failed anchor test, an error, an interrupt), the base config and the champion files are put back
as they were.

register: the same facts for a network measured by an experiment of kind `measure` (an imported or re-measured network), without a code
change; its verdict must be DONE (`research judge --write`) and its run folders must exist. As champion, the committed base config is its
recipe when it says what the measured runs ran, else the recipe is open."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from research import champions, gates, gitio, judge, review, spec, upkeep
from research.launch import load_problem
from research.paths import ResearchError, read_json, rel, repo, run_dir, runs_root, write_json


def _run_folders(problem: str, rids: List[str]) -> None:
    """the seeds' run folders must exist: the facts name their weights, and the anchor test evaluates them"""
    gone = [r for r in rids if not os.path.isdir(run_dir(problem, r))]
    if gone:
        raise ResearchError(f"the run folders of {', '.join(gone)} are gone (in {runs_root(problem)}): their weights cannot be a champion")


def _anchor(problem: str, rids: List[str], tolerance: float) -> str:
    """the anchor test of every seed -> what it checked, as the evaluation step did it: the network ran again (it predicted), or the stored
    predictions were scored again (a problem that predicts in a step of its own)"""
    ran = []
    for rid in rids:
        res = upkeep.anchor(problem, rid, tolerance)
        if not res["agree"]:
            raise ResearchError(f"the anchor test of {rid} failed (its evaluation step repeated with the working tree's code): "
                                f"{json.dumps(res['differ'], default=str)[:1500]}")
        ran.append(f"""{rid}: {'the stored weights predicted again and were scored' if res.get('predicted')
                               else 'its stored predictions scored again (the network did not run)'}""")
    return f"anchor test with the working tree's evaluation, tolerance {tolerance}, the numbers of the records came out ({'; '.join(ran)})"


def _judged_again(problem: str, exp_id: str, arm: str, stored: Dict[str, Any]) -> None:
    """verdict.json is a file like any other: before a KEEP is acted on, the verdict is computed again from the snapshot's rule and the
    records, and the arm's verdict and gain must come out as verdict.json says"""
    # a rule accepted by hand: under its decision, which must still be a decided one
    accepted = stored.get("rule_changed") or {}
    now = judge.judge(problem, exp_id, accepted.get("reason", ""), accepted.get("decision", ""))
    was, new = (v.get("arms", {}).get(arm, {}) for v in (stored, now))
    gains = (was.get("gain"), new.get("gain"))
    same_gain = gains == (None, None) or (all(isinstance(g, (int, float)) for g in gains) and abs(gains[0] - gains[1]) <= 1e-9)
    if now["verdict"] != "DONE" or was.get("verdict") != new.get("verdict") or not same_gain:
        raise ResearchError(f"the verdict.json of {exp_id} does not come out of the records: it says {arm} {was.get('verdict')} "
                            f"(gain {gains[0]}), judged again: {new.get('verdict') or now['verdict']} (gain {gains[1]}). "
                            f"Write it again with `research judge {problem} {exp_id} --write`")


def adopt(problem: str, exp_id: str, arm: str, decision: str = "", by_hand: str = "", tolerance: Optional[float] = None,
          commit: bool = True, recipe: Optional[str] = None) -> Dict[str, Any]:
    if decision and decision not in gates.decided(problem):
        raise ResearchError(f"{decision} is not a decided decision of {problem}")
    p = load_problem(problem)
    card = review.snapshot_card(problem, exp_id)
    if arm not in card["arms"]:
        raise ResearchError(f"{exp_id} has no arm {arm}")
    if by_hand and not decision:
        raise ResearchError("an adoption by hand is a case of doubt: the owner's, with --decision D<n>")
    v = review.judged_arm(problem, exp_id, arm, card)["verdict"]     # also by hand: nothing is declared without a verdict over its seeds
    if v != "KEEP" and not by_hand:
        raise ResearchError(f"the verdict of {exp_id}.{arm} is {v}: only a KEEP is adopted on it; anything else is the owner's "
                            "(--decision D<n> --by-hand <reason>)")
    review.warrant(problem, exp_id, arm, card, decision)
    rids = [f"{exp_id}.{arm}_s{s}" for s in card["seeds"]]
    _run_folders(problem, rids)
    verdict = review.verdict_of(problem, exp_id)
    if not by_hand:                                              # an adoption by hand rests on its reason, not on the verdict
        _judged_again(problem, exp_id, arm, verdict)
    cfg_path = champions.config_path(problem)
    settings, recipe_open = champions.base_settings(problem, card["arms"][arm], recipe, rids)
    tol = p["evaluate"].get("anchor_tolerance", 0.0) if tolerance is None else tolerance
    touched = [] if recipe_open else [cfg_path]
    champions.index(problem)                                     # an unreadable champions.json refuses before the anchor test
    with gitio.restored(touched + champions.files_of(problem, f"{exp_id}.{arm}")):     # the working tree as it was, unless committed
        checked = _anchor(problem, rids, tol) + "; the new defaults themselves were not run (a run of the base config shows them)"
        warrant, reviewed = review.warrant(problem, exp_id, arm, card, decision)        # still so after the minutes of the anchor
        accepted = verdict.get("rule_changed")
        how = f"by hand: {by_hand}" if by_hand else "verdict KEEP" + review.said(reviewed)
        if accepted and not by_hand:
            how += f", judged by today's rule under {accepted.get('decision')}: {accepted.get('reason')}"
        facts = champions.facts_of(problem, exp_id, arm, card, warrant, how)
        facts["review"] = reviewed
        if recipe_open:
            facts.update(recipe=None, recipe_open=recipe_open, **({"recipe_given": recipe} if recipe is not None else {}))
        else:
            # the code is committed (start checks it): these settings become the defaults, written only now, so the base config is not
            # changed while the anchor test runs
            new_base = spec.merged(read_json(cfg_path), settings)
            facts["recipe"] = champions.as_recipe(new_base)
            write_json(cfg_path, new_base)
        written = champions.record(problem, facts, "champion")
        said = f"the base config is unchanged, the recipe is open: {recipe_open}" if recipe_open else \
            f"the settings of {facts['tag']} written as the defaults of the base config: {json.dumps(settings)}"
        c = gitio.commit_paths(repo(), sorted({rel(x) for x in touched + written}),
                               f"adopt {exp_id}.{arm} ({problem}) as champion on {warrant}\n\n{how}; {said}\n{checked}") if commit else ""
    return {"champion": facts["name"], "declared_on": warrant, "settings": settings, "recipe_open": recipe_open, "commit": c}


def register(problem: str, exp_id: str, arm: str, decision: str, role: str, commit: bool = True) -> Dict[str, Any]:
    """the facts of a measured network (an experiment of kind measure) as champion or comparison network, on an accepting review
    (decision '') or the owner's decision"""
    if role not in ("champion", "comparison"):
        raise ResearchError("role: champion or comparison")
    card = review.snapshot_card(problem, exp_id)
    if card.get("kind") != "measure":
        raise ResearchError(f"{exp_id} is not a measurement: a compared arm becomes champion through adopt")
    review.judged_arm(problem, exp_id, arm, card)
    warrant, reviewed = review.warrant(problem, exp_id, arm, card, decision)
    _run_folders(problem, [f"{exp_id}.{arm}_s{s}" for s in card["seeds"]])
    if role == "comparison" and champions.index(problem).get("champion") == f"{exp_id}.{arm}":
        raise ResearchError(f"{exp_id}.{arm} is the champion: registered as a comparison network it would lose its recipe")
    with gitio.restored(champions.files_of(problem, f"{exp_id}.{arm}")):
        facts = champions.facts_of(problem, exp_id, arm, card, warrant, f"registered as {role}" + review.said(reviewed))
        facts["review"] = reviewed
        if role == "champion":                                   # the base config is the recipe where it says what these runs ran
            base, dirty = champions.committed_base(problem)
            differ = champions.differ_from_runs(champions.as_recipe(base), [s["config"] for s in facts["seeds"].values()],
                                                champions.weights_from(base))
            recipe_open = f"{rel(champions.config_path(problem))} had changes that are not committed" if dirty else \
                f"the base config is not what these runs ran: {'; '.join(differ[:5])}" if differ else ""
            facts["recipe"] = None if recipe_open else champions.as_recipe(base)
            if recipe_open:
                facts["recipe_open"] = recipe_open
        written = champions.record(problem, facts, role)
        c = gitio.commit_paths(repo(), [rel(x) for x in written],
                               f"register {exp_id}.{arm} ({problem}) as {role} on {warrant}") if commit else ""
    return {"name": facts["name"], "role": role, "declared_on": warrant, "recipe_open": facts.get("recipe_open", ""), "commit": c}
