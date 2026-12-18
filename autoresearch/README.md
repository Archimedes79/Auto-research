# autoresearch - the research system

Agents plan and run experiments on perception problems, code decides what counts as a result, and a person - the owner - sets the
direction and decides. A problem is one folder `../problems/<name>/`; this folder names no problem and no data set. Code measures and
refuses, the files are the memory, git keeps what ran. Every command and file in detail: [`REFERENCE.md`](REFERENCE.md).

## Use
From `autoresearch/` under WSL; `python3 -m research --help` lists every verb, `<verb> --help` its options:
```
python3 -m research new toy width "does a wider network find the disc better?"   # then fill experiments/E001_width/experiment.md
python3 -m research check toy E1                    # what start would refuse
python3 -m research start toy E1                    # one snapshot (commit + tag), one worker per run
python3 -m research status toy                      # the state of every run
python3 -m research judge toy E1 --write            # the verdict by the snapshot's rule, committed with the records
python3 -m research review toy E1 a --verdict accept --report review.md --by ar-critic
python3 -m research adopt toy E1 a                  # the accepted arm becomes the champion
```
After a change of a problem's code: `research tests <p>` (`--all` with the slow tests, before a merge into `main`). After a reboot:
`research recover`. A new problem: `research new-problem <name> --decision D<n>` (`REFERENCE.md`, "Extending").

## Where work writes (D233)
| what | where | it goes |
|---|---|---|
| a process's temp files | `$TMPDIR`: a folder of its own for every process `research` starts | when the process ends |
| an experiment's scratch: probe outputs, pictures to look at | `<runs>/<problem>/_scratch/E<n>/` (`research new` makes and prints it) | when a command closes a phase of the experiment: `judge --write`, `review`, `adopt`, `register` |
| scratch code | no file: it is piped into WSL (`../CLAUDE.md`); a probe worth keeping is a tracked file of its experiment (`experiments/E###_slug/probe/`) | never |

What `research` starts (a run's steps, `tests`, `py`, the anchor test) runs inside a fence of the kernel: it writes only below the
problem's run root, the data root and its temp folder, and reads everything. A step's log begins with that sentence, and a refused write
is named in the record. `research py <p> --write <folder> ...` adds a folder, for a tool that renders a tracked file. `research rm <path>
--why "..."` is the only deleter: inside `_scratch` and what is left in a checkout's `temp/`, which is retired (nothing new goes there).
While the introduction lasts the scratch of an experiment waits at the end of a phase for `ar-critic` (mode delete) and is deleted with
`--reviewed-by ar-critic`; `research new` refuses while an experiment that has its verdict still has scratch (`REFERENCE.md`, "Scratch
and the fence").

## The loop
| phase | what happens | it ends when |
|---|---|---|
| Problem | `PROBLEM.md` (goal, chain, metrics, gaps; the owner's) and `DESIGN.md` (the modules and the rules they obey) | the owner's answer is in `DECISIONS.md` |
| Research | one topic after `literature/README.md`: scans, a note per paper and its code (`ar-researcher`), the generated table, a check by a fresh agent, an overview | `literature/topic_table.py <topic> --check` passes |
| Cards | `research new`, the card (question, prediction, arms as settings of the base config, seeds, rule, kill rule, Design delta); `ar-critic` challenges it; `research check` | the critic accepts and check is clean |
| Runs | the code behind a default-off setting with its test (`ar-coder`; `ar-critic` on shared code); `research start` freezes card and code; workers run the steps from the snapshot | every run is finished, stopped or killed |
| Verdict | `research judge --write`; the conclusion into `experiment.md`; the experiment's scratch is settled ("Where work writes") | the verdict is committed and no scratch waits |
| Close | a KEEP or a measured network is reviewed by `ar-critic` (numbers and pictures, `research review`); on an accept the lead declares it (`research adopt` / `register`), in doubt the owner; reports from the records (`research report`) | `HANDOVER.md` says where things stand |

An arm can reuse stored runs (`from`) or take weights from one through a setting. INCONCLUSIVE: add a seed; TIE: take the cheaper
variant; INVALID: fix the control or the comparison first. Once a question is settled, an arm that is neither adopted nor kept by the
owner's decision loses its switch: code, config key and tests go in a commit of their own; the records and the tag keep what ran (D176).

Before a long training, do this without asking: time ~20 steps after warm-up on a free GPU, review the training code, and fix
waste without changing results or touching evaluator files (max 0.5 h). Run the tests, time again the same way, commit, start
the training, and report both timings (D189).

## Hard rules (the code enforces them; everything else is a default)
1. **TEST** opens only for a run named in the problem's `TEST_LOG.md` under a decided decision (`research test`; every read checks the
   log again, and a run's `test.json` is written once). A design sees TEST once; what was chosen on TEST is in-sample and labelled so.
2. **Protected files** change only under a grant of a decided decision (`research grant`): the Claude settings, the hook and the gate code,
   `champions/`, every problem's `TEST_LOG.md` and `problem.json`, and what a problem's `protected` list names (`ROOT_PROTECTED` in
   `research/gates.py`). The hook `research/hook.py` refuses every other edit of them, and of the machine's state folder, through the
   editing tools.
3. **A number that feeds a verdict** comes from a run of `research start`: it executes its snapshot, and only its worker writes records.
   Any other call is a diagnostic and never a record.
4. **A verdict** comes from the rule the snapshot holds (`research judge`); with today's rule only by hand, with a reason, under a decided
   decision (`--rule-changed "<why>" --decision D<n>`), or adopted by hand under the owner's decision (`adopt --by-hand`). **A champion**
   is declared on the numbers and a review of them that accepts (D171); every case of doubt is the owner's (`REFERENCE.md`, "The champion").
5. **Data**: raw data and the weights of champions and comparison networks are never deleted; other checkpoints, caches and run outputs
   only from a list the owner confirmed in a decided decision (D154; `research clean`). Scratch is not among them: temp folders and an
   experiment's `_scratch/E<n>/` are deleted by `research` itself, and by hand only with `research rm` (D233).
6. **Other people**: a decision that changes the system, what counts or what is kept is acted on once it is a decided row; a permission
   for one action (a push, a mail, a shutdown, a download, an install) is the owner's answer in the chat, and the commit or report it
   leads to names it; another chat's jobs, running scripts and uncommitted files are not touched.

Their limits: the hook does not see a shell that writes, the fence holds what `research` starts and not an agent's own shell (there the
rules of `../CLAUDE.md` hold, and on Windows the delete guard of `env/REBUILD.md`, once the owner installed it), and any dated `D<n>:` row above `## Open` in a
`DECISIONS.md` counts as decided, whoever wrote it. The gates protect against the mistakes of an agent that uses the tools as meant, not against one that goes around them.
When a default does not fit, do the sensible thing and say in the record what and why, away from where a number comes from, the TEST
split, data, other chats' work and the owner's decisions. When a hard rule is in the way, stop and ask.

## Files and roles
| file | in | writer |
|---|---|---|
| `PROBLEM.md`, `DESIGN.md` (and, where a problem keeps one, `HANDOVER.md` <= 3 KB, rewritten) | the problem | the lead; `PROBLEM.md` only with the owner |
| `DECISIONS.md` (decided rows `\| date \| D<n>: ... \|`, open questions) | the problem; the root for what concerns several | agents record, the owner decides |
| `experiments/E###_slug/`, `ledger.csv` | the problem | `research` (`REFERENCE.md`, "Records") |
| `champions/<problem>/` | the root | `research adopt` / `register`; `PROBLEM.md` points there |

| role (`agents/`, installed by `python3 agents/install.py`) | modes |
|---|---|
| lead (the main chat) | briefs, decisions with the owner, small work itself |
| `ar-planner` | problem, branches, plan, detail, tracking |
| `ar-researcher` | scan, deep, check, summary |
| `ar-coder` | the coding step of a card |
| `ar-critic` | cards, code, numbers, champion, delete - never what it wrote |

## Git
`main` holds code and text records, never data, weights, rendered pictures or files over 1 MB (`research push-check`). A chat that changes
code works in a worktree and branch of its own and merges into `main` when its tests pass; in the shared main checkout it commits its own
paths only (`research commit`). Push only when the owner says so. A run's code is its experiment's tag; nothing committed is rewritten.
`main` also holds the records of every finished experiment, winner or not; a finished branch is retired (`REFERENCE.md`, "Git refs").

## Parts
| folder | what | its page |
|---|---|---|
| `research/` | the core: experiments, snapshots, runs, the worker, the evaluation step, the judge, the review and the champion, gates and the hook, the fence and the delete program | `REFERENCE.md` |
| `trainkit/` | the training engine: fit loop, EMA, schedule, AMP, checkpoints with resume, probes, the stop protocol | `trainkit/README.md` |
| `Evaluation/` | the evaluation engine: one Runner, stored predictions and additive counts, the paired scene bootstrap, pictures, timing | `Evaluation/README.md` |
| `reporter/` | a report from markdown parts and result files, its numbers checked; `archdraw.py` draws a system | `reporter/README.md` |
| `literature/` | research on a topic: the procedure, the table of the notes, skeletons of foreign code | `literature/README.md` |
| `env/` | the python environment `gcar`; how a PC is rebuilt after a reinstall (what GitHub holds and what it does not); the delete guard | `env/README.md`, `env/REBUILD.md` |
| `agents/`, `templates/` | the four roles; the card and the other file templates | `REFERENCE.md` |

Tests, from this folder with the interpreter that has torch: `python -m research.selftest` (the whole chain on the toy, a few minutes;
`--quick`: the parts), `python -m Evaluation.selftest`, `python -m trainkit.selftest`, `python reporter/reporter.py selftest`,
`python reporter/archdraw.py --selftest`, `python literature/topic_table.py --selftest`, `python literature/code_digest.py selftest`.
