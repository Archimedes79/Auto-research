# The autoresearch method

Improving a technical system by research: agents do most of the work, a person (the owner) sets the direction and decides. A problem plugs
in through one folder `problems/<name>/` (`research/README.md`: the core and how it is used; `research/REFERENCE.md`: what a problem writes; `EXTENDING.md`: a new one). Code
measures and refuses; the files are the memory; git keeps what ran.

## The loop
| phase | what happens | it ends when |
|---|---|---|
| Problem | `PROBLEM.md` (goal, chain, metrics, gaps) and `DESIGN.md` (the modules and the rules they obey); changes of `PROBLEM.md` are the owner's | the owner's answer is in `DECISIONS.md` |
| Research (on a trigger) | one topic after `literature/README.md`: scans, one deep note per paper with its code (`ar-researcher`), the generated table, a check by a fresh agent, an overview with links | `literature/topic_table.py <topic> --check` passes |
| Cards | `research new <p> <slug> "<title>"`, the card (question, hypothesis, prediction, arms as settings of the base config, seeds, rule, kill rule, Design delta); `ar-critic` (cards) challenges it; `research check` | the critic accepts and check is clean |
| Runs | code behind a default-off setting (`ar-coder`, spec test, `ar-critic` on shared code); `research start` freezes card and code in one snapshot and tag; workers run the steps from it | every run is finished, stopped or killed |
| Verdict | `research judge --write`: the snapshot's rule on the stored counts, one commit of the records; the conclusion into `experiment.md`; a card that rests on a topic's note: `literature/topic_table.py <topic> --set-result` | the verdict is committed |
| Close | a candidate (a KEEP, or a measured network) is reviewed by `ar-critic` (champion): numbers and pictures, recorded with `research review`; on an accept the lead declares it (a KEEP: `research adopt`, with an anchor test; a measured network: `research register`), in doubt the owner is asked; the planner proposes the next round; reports are built from the records (`research report`) | `HANDOVER.md` says where things stand |

Several experiments run at once (the machine's GPU slots decide). An arm of a card can reuse stored runs (`from`) or build on one
(`needs`). INCONCLUSIVE means: add a seed; TIE: take the cheaper variant; INVALID: fix the control or the comparison first.

## Hard rules (the code enforces them; everything else is a default)
1. **TEST** opens only for a run named in the problem's `TEST_LOG.md` under a decided decision (`research test`; the evaluation step and every read through `Evaluation` check the log again, and the evaluation step writes a run's `test.json` once). A design sees TEST once; what was chosen on TEST is in-sample and labelled so.
2. **Protected files** change only under a grant of a decided decision (`research grant`): the Claude settings, the hook and the gate code, `champions/`, every problem's `TEST_LOG.md` and `problem.json`, and what a problem's `protected` list names (the root list: `ROOT_PROTECTED` in `research/gates.py`). The hook `research/hook.py` refuses every other edit of them, and of the machine's state folder where the grants are, through the editing tools.
3. **A number that feeds a verdict** comes from a run of `research start`: it executes its snapshot, and only its worker writes records. A diagnostic is any other call and never a record.
4. **A verdict** comes from the rule the snapshot holds (`research judge`), or is adopted by hand with a written reason under the owner's decision (`research adopt --by-hand`). When today's rule is not the snapshot's, the judge refuses; it judges with today's rule only by hand, with a reason, under a decided decision (`research judge --rule-changed "<why>" --decision D<n>`, both in the verdict). **A champion** is declared on the numbers and a review of them, quantitative and qualitative, that accepts (D171); every case of doubt is the owner's, recorded as a decided row: no accept (a doubt or a reject stands, no second review replaces it), another verdict, other records or another champion since the review, and for `adopt` a verdict that is no KEEP.
5. **Data**: raw data and the weights of champions and comparison networks are never deleted; other checkpoints, caches and run outputs only after a list names them and the owner confirmed that list in a decided decision (D154). For run folders that is `research clean`: the decided row names the list's hash, and `--delete <list> --decision D<n>` deletes only runs of that list that are still not needed (`research/REFERENCE.md`).
6. **Other people**: a decision that changes the system, what counts or what is kept is acted on once it is a decided row; a permission for one action (a push, a mail, a shutdown, a download, an install) is the owner's answer in the chat, and the commit or report it leads to names it; another chat's jobs, running scripts and uncommitted files are not touched.

The limits of rules 1 and 2: the hook does not see a shell that writes (`sed -i`, `cp`, PowerShell), and any dated `D<n>:` row above
`## Open` in a `DECISIONS.md` counts as decided, whoever wrote it. The gates protect against the mistakes of an agent that uses the tools
as meant, not against an agent that goes around them; that a decided row is the owner's word rests on the discipline of the agents.

When a default does not fit, do the sensible thing and say in the record what was done differently and why; keep it away from where a
number comes from, the TEST split, data, other chats' work and the owner's decisions. When a hard rule is in the way, stop and ask.

## Files
| file | in | writer |
|---|---|---|
| `PROBLEM.md`, `DESIGN.md`, `HANDOVER.md` (<= 3 KB, rewritten, not appended) | the problem | the lead; `PROBLEM.md` only with the owner |
| `DECISIONS.md` (decided rows `\| date \| D<n>: ... \|`, open questions) | the problem; the root for what concerns several | agents record, the owner decides |
| `experiments/E###_slug/` (card, run records, verdict) and `ledger.csv` (generated) | the problem | see `research/REFERENCE.md` |
| `champions/<problem>/` | the root | `research adopt` (the whole champion change in one command: base config, facts, README) / `register` (facts and README); where the base config does not say what ran, the champion is recorded with an open recipe; `PROBLEM.md` points there and copies no champion numbers |

## Roles
| role | modes |
|---|---|
| lead (the main chat) | briefs, decisions with the owner, small work itself |
| `ar-planner` | problem, branches (one lens per run), plan, detail, tracking |
| `ar-researcher` | scan, deep, check, summary |
| `ar-coder` | the coding step of a card |
| `ar-critic` | cards, code, numbers, champion - never what it wrote |

A role is spawned when it protects context, gives fresh eyes or runs in parallel. `agents/install.py` copies the roles into `.claude/agents/`.

## Git
`main` holds code and text records, never data, weights, rendered pictures or files over 1 MB (`research push-check`). A chat that changes
code works in a worktree and branch of its own and merges into `main` when its tests pass; in the shared main checkout it commits its own
paths only (`research commit <paths> -m ...`). Push only when the owner says so. A run's code is its experiment's tag; nothing committed is
rewritten.
