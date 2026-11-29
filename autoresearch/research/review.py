"""review: the reviewer's report on an arm (sections "## Numbers" and "## Pictures") and its verdict accept, doubt or reject, recorded next
to the experiment with what it looked at: the arm's verdict, the result records of the arm's and the control's runs, the champion of that
time. `warrant` says what may declare an arm: an accept of what is there now, or the owner's decided decision for every case of doubt
(D171)."""
from __future__ import annotations

import hashlib
import os
import re
import time
from typing import Any, Dict, Optional, Tuple

from research import champions, gates, gitio, records, spec
from research.launch import load_card, load_problem
from research.paths import ResearchError, experiment_dir, read_json, rel, repo, write_json


REVIEW_VERDICTS = ("accept", "doubt", "reject")                  # accept declares (`adopt`, `register`); the others are the owner's


REVIEW_PARTS = ("## Numbers", "## Pictures")                       # what a review report holds: the quantitative and the qualitative look


# a review is tied to these
SEEN = {"judged": "the verdict", "champion": "the champion", "champion_facts": "the champion's facts", "runs": "the result records"}


def snapshot_card(problem: str, exp_id: str) -> Dict[str, Any]:
    """the card of the experiment's snapshot, with the seeds the card has now (a card may only gain seeds after its start)"""
    tag = f"{load_problem(problem)['tag_prefix']}/{exp_id}"
    snap = gitio.tag_commit(repo(), tag)
    if not snap:
        raise ResearchError(f"{exp_id} has no snapshot {tag}: only a started experiment gives a champion")
    frozen, now = load_card(problem, exp_id, at=snap), load_card(problem, exp_id)
    if not spec.same_rule(frozen, now):
        raise ResearchError(f"the card of {exp_id} changed since its snapshot {tag} (only seeds may be added)")
    return dict(frozen, seeds=now["seeds"])


def verdict_of(problem: str, exp_id: str) -> Dict[str, Any]:
    try:
        return read_json(os.path.join(experiment_dir(problem, exp_id), "verdict.json"))
    except (OSError, ValueError):
        return {}


def judged_arm(problem: str, exp_id: str, arm: str, card: Dict[str, Any]) -> Dict[str, Any]:
    """what verdict.json says of the arm, from a DONE verdict over exactly the card's seeds: its verdict, gain and seeds"""
    got = verdict_of(problem, exp_id)
    arms = got.get("arms")
    entry = arms.get(arm) if isinstance(arms, dict) else None
    if got.get("verdict") != "DONE" or not isinstance(entry, dict):
        raise ResearchError(f"{exp_id} has no DONE verdict with the arm {arm}: `research judge {problem} {exp_id} --write` first")
    seeds = sorted(str(s) for s in (entry.get("seeds") or got.get("seeds") or []))
    if seeds != sorted(str(s) for s in card["seeds"]):
        raise ResearchError(f"the verdict of {exp_id} is over the seeds {', '.join(seeds) or '(none)'} and the card has "
                            f"{', '.join(map(str, card['seeds']))}: `research judge {problem} {exp_id} --write` again")
    return {"verdict": entry.get("verdict"), "gain": entry.get("gain"), "seeds": seeds}


def looked_at(problem: str, exp_id: str, arm: str, card: Dict[str, Any]) -> Dict[str, str]:
    """what a review of an arm rests on: run -> hash of its result record, for the arm's runs and, in a comparison, the control's (the
    stored runs of another experiment where an arm has `from`)"""
    compared = card.get("kind", "compare") == "compare" and card.get("control") != arm
    out = {}
    for name in [arm] + ([card["control"]] if compared else []):
        of = card["arms"][name].get("from") or f"{exp_id}.{name}"
        for s in card["seeds"]:
            rid = f"{of}_s{s}"
            try:
                with open(records.path(problem, rid, "result.json"), "rb") as f:
                    out[rid] = hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()[:16]
            except (OSError, ResearchError) as e:
                raise ResearchError(f"{rid}: no result record to review ({type(e).__name__}: {e})") from None
    return out


def _review_file(problem: str, exp_id: str, arm: str, kind: str) -> str:
    return os.path.join(experiment_dir(problem, exp_id), f"review_{arm}.{kind}")


def _stored_review(problem: str, exp_id: str, arm: str) -> Optional[Dict[str, Any]]:
    path = _review_file(problem, exp_id, arm, "json")
    if not os.path.exists(path):
        return None
    try:
        got = read_json(path)
    except (OSError, ValueError) as e:
        raise ResearchError(f"{rel(path)} cannot be read ({type(e).__name__}: {e})") from None
    if not isinstance(got, dict):
        raise ResearchError(f"{rel(path)} is no review record")
    return got


def _seen_now(problem: str, exp_id: str, arm: str, card: Dict[str, Any]) -> Dict[str, Any]:
    """what a review is tied to, as it is now: the arm's verdict, gain and seeds, the champion and its facts, the result records"""
    champion, facts = champions.current(problem)
    return {"judged": judged_arm(problem, exp_id, arm, card), "champion": champion, "champion_facts": facts,
            "runs": looked_at(problem, exp_id, arm, card)}


def review(problem: str, exp_id: str, arm: str, verdict: str, report: str, by: str, commit: bool = True) -> Dict[str, Any]:
    """record the reviewer's report on an arm and its verdict next to the experiment, with what it looked at. A doubt or a reject stands:
    no accept replaces it while the arm's verdict, records and champion are those it saw (the owner decides)"""
    if verdict not in REVIEW_VERDICTS:
        raise ResearchError(f"review: the verdict is one of {', '.join(REVIEW_VERDICTS)}")
    card = snapshot_card(problem, exp_id)
    if arm not in card["arms"]:
        raise ResearchError(f"{exp_id} has no arm {arm}")
    if card.get("kind", "compare") == "compare" and arm == card.get("control"):
        raise ResearchError(f"{arm} is the control of {exp_id}: the review is of the arm that would replace something")
    seen = _seen_now(problem, exp_id, arm, card)
    before = _stored_review(problem, exp_id, arm)
    if verdict == "accept" and before and before.get("verdict") != "accept" and all(before.get(k) == v for k, v in seen.items()):
        raise ResearchError(f"the review of {exp_id}.{arm} by {before.get('by')} says {before.get('verdict')} of exactly these numbers "
                            "and this champion, and it stands: the owner decides (an Open row in DECISIONS.md, then --decision D<n>)")
    try:
        with open(report, encoding="utf-8-sig") as f:
            text = f.read().replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError) as e:
        raise ResearchError(f"the report {report} cannot be read ({type(e).__name__}: {e})") from None
    for part in REVIEW_PARTS:
        found = re.search(rf"^{re.escape(part)}[ \t]*$(.*?)(?=^## |\Z)", text, re.M | re.S)
        if not found or not found.group(1).strip():
            raise ResearchError(f"the report needs a section '{part}' that says what was looked at and found")
    entry = {"experiment": exp_id, "arm": arm, "verdict": verdict, "by": by, "date": time.strftime("%Y-%m-%d %H:%M"), **seen,
             "report": f"review_{arm}.md"}
    paths = [_review_file(problem, exp_id, arm, k) for k in ("md", "json")]
    with gitio.restored(paths):
        with open(paths[0], "w", encoding="utf-8", newline="\n") as f:
            f.write(text.rstrip("\n") + "\n")
        write_json(paths[1], entry)
        c = gitio.commit_paths(repo(), [rel(x) for x in paths], f"review {exp_id}.{arm} ({problem}) by {by}: {verdict}") if commit else ""
    return {"verdict": verdict, "report": rel(paths[0]), "commit": c}


def warrant(problem: str, exp_id: str, arm: str, card: Dict[str, Any], decision: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """what declares this arm: the owner's decided decision, or an accepting review of what is there now. -> (the entry for the champion's
    facts, the recorded review or None; under a decision it says whether it is `stale`)"""
    if decision and decision not in gates.decided(problem):
        raise ResearchError(f"{decision} is not a decided decision of {problem}")
    stored = _stored_review(problem, exp_id, arm)
    changed = [k for k, v in _seen_now(problem, exp_id, arm, card).items() if stored.get(k) != v] if stored else []
    if decision:
        return decision, dict(stored, stale=bool(changed)) if stored else None
    ask = "the owner's: put the question into the Open table of DECISIONS.md and, once it is answered, run this with --decision D<n>"
    if stored is None:
        raise ResearchError(f"no review of {exp_id}.{arm}: record the reviewer's report (`research review {problem} {exp_id} {arm} "
                            f"--verdict ... --report <file> --by <who>`); a declaration without a review is {ask}")
    if stored.get("verdict") != "accept":
        raise ResearchError(f"the review of {exp_id}.{arm} says {stored.get('verdict')}: a case of doubt is {ask}")
    if changed:
        raise ResearchError(f"the review of {exp_id}.{arm} is not of what is there now ({', '.join(SEEN[k] for k in changed)} changed): "
                            "review again")
    return f"review ({stored.get('by')})", stored


def said(reviewed: Optional[Dict[str, Any]]) -> str:
    """the part of a champion's `how` that a review of what is declared adds (a stale one adds nothing)"""
    return f", review {reviewed.get('verdict')}" if reviewed and not reviewed.get("stale") else ""
