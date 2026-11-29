# research - reference

The details behind `README.md`: what each step does, every verb, the files a problem writes, the records, what the code guarantees, the
machine file. How each part does it is in its module's docstring. Exit codes: 0 done, 1 refused or failed (`check` too, when `start` would
refuse), 2 wrong arguments; `--json` before the verb prints json.

## The steps
```
 start   gates -> ONE snapshot commit + tag <prefix>/E<n> -> per run config.json, run.json (records) -> one worker per run
 worker  the tag unpacked once (<runs>/<problem>/_code/<commit>) -> the run's steps in order (train, evaluate, ...) with the machine's GPU
         slots, the card's kill rules on every row of a step's log.jsonl, stop = exit 75 -> outputs in <runs>/<problem>/<run>/, records in
         <runs>/<problem>/_records/E###_slug/runs/<run>/: nothing is written into a checkout while it runs
 judge   card + problem.json read FROM THE TAG -> today's rule the tag's? -> every run ok? comparison valid? arms scored alike? -> paired
         scene bootstrap of the pooled seeds from the stored counts -> KEEP / CUT / TIE / INCONCLUSIVE / INVALID -> with --write the records
         copied into git (problems/<p>/experiments/E###_slug/runs/<run>/), verdict.json, ledger, one commit
 review  the reviewer's report on an arm ("## Numbers", "## Pictures") and its verdict accept | doubt | reject, with the result records
         it looked at and the champion of that time
 adopt   on an accept (else the owner's decision): the KEEP judged once more -> anchor test -> its settings become the base config's
         defaults -> champions/<problem>/, one commit (register: the same for a measured network)
```
The standard rule (gain, band, interval) is in `judge.py`, the review and the steps of an adoption in `adopt.py`.

## Verbs
| verb | what |
|---|---|
| `new-problem <name> --decision D<n>` | a new problem folder from the toy (without its records; package, name, tag prefix and data root renamed; an empty TEST log), under a decided row of the root, since it writes protected files (`../EXTENDING.md`) |
| `new <p> <slug> "<title>"` | the next experiment folder with the card template; a number taken in another worktree, on a local or fetched branch or by a snapshot tag is skipped (another clone's unfetched numbers are not seen) |
| `check <p> E<n>` | the card and `problem.json` against their schemas, the references, a hold; before the first start also the code: committed and in the package style (`pkgcheck.py`) |
| `start <p> E<n> [--arms a,b] [--seeds 0,1]` | check, the snapshot, a worker per new run. A second start reuses the snapshot: more seeds are appended to the card's `seeds` |
| `status <p> [E<n> or run]` | the runs: state, steps, heartbeat, last log row |
| `stop <p> <target>` / `resume <p> <target> [--failed]` | runs stop at their next checkpoint (exit 75) / their workers start again: finished steps are skipped, a training resumes from its checkpoint |
| `recover` | after a reboot: every run of every problem whose record says it runs or waits but whose worker is gone (its `worker.lock` is free; on another host: a stale heartbeat) is resumed; a problem on hold, or with a step that still runs, is named and left |
| `judge <p> E<n> [--write]` | the verdict. When today's rule is not the snapshot's it refuses; `--rule-changed "<why>" --decision D<n>` judges with today's rule by hand, both in the verdict |
| `review <p> E<n> <arm> --verdict accept\|doubt\|reject --report <file> --by <who>` | the reviewer's report (`## Numbers`, `## Pictures`) and verdict, recorded next to the experiment |
| `adopt <p> E<n> <arm> [--decision D<n>] [--recipe json]` | a KEEP arm becomes the champion on an accepting review (in every case of doubt: `--decision`): anchor test, base config, `champions/<p>/`, one commit; a failure leaves them as they were. For an arm that takes weights from a stored run `--recipe` names the settings instead, else the recipe stays open |
| `register <p> E<n> <arm> [--decision D<n>] --role champion\|comparison` | a measured network (kind `measure`, verdict DONE) as champion or comparison network, on the same warrant |
| `champions <p>` | `champions/<p>/README.md` written again from the records |
| `test <p> <run>` | a finished run evaluated once on the holdout split: only for a row of the problem's `TEST_LOG.md` under a decided decision. Its `test.json` reaches git with the next `judge --write` of its experiment |
| `tests <p> [--only text] [--all]` | the problem's fast tests (`problem.json` `tests`), its drawing against the code and, with a champion, the base config against the champion's recipe: after any change of the problem's code. `--all` adds the slow ones (`tests_slow`): before a merge into `main` |
| `anchor <p> <run>` | the run's evaluation step again with the working tree: do its numbers come out (`anchor_tolerance`)? A problem that predicts in a step of its own (`lane_center`) is re-scored only, so a change of its network needs a new run |
| `py <p> [python arguments]` | python as a test gets it (`py toy -m toy.tests.test_toy --quick`): a diagnostic, never a run |
| `compare <p> <run> <run>` | two finished runs side by side: a diagnostic, never a verdict |
| `report <p> <folder> [--strict]` | a report built again from the records and the stored predictions (`../reporter/README.md`) |
| `index <p> [--check]` | `ledger.csv` from the records. After a change of the evaluator or the ground truth older results read `comparable: no`: measure again |
| `clean <p>` / `clean <p> --delete <list> --decision D<n>` | the run folders nothing needs any more, as a list with a hash / that list deleted once a decided row names its hash (hard rule 5) |
| `hold <p> "<why>"` / `release <p>` | no start or resume of the problem until released |
| `grant <path> --decision D<n> --note "..." [--hours h]` | a protected path (a folder ends with `/`) may be edited for some hours |
| `commit <paths> -m "..."` | these paths only, through a temporary index: other chats' changes stay out. When another git command holds the index, nothing is committed; try again |
| `push-check [--no-tags]` | what a push would publish that never belongs into git: data, weights, pictures, logs, files over 1 MB, `temp/`, matches of `.private_patterns` (one regular expression a line, at the top of the checkout, not in git; a match is never printed) |
| `machine [init]` | show or write the machine file |

## The champion (D171)
- **Who declares it**: the evaluation's numbers and a review of them, by numbers and pictures, by the reviewer (`ar-critic`, mode
  champion, never what it wrote). An accept is enough for `adopt` (a KEEP) and `register` (a measured network). Every case of doubt is
  the owner's (`--decision D<n>`): no review; a doubt or a reject, which stands (no second review replaces it); a verdict, result records or champion that changed since
  the review; for `adopt` a verdict that is no KEEP (also `--by-hand`).
- **One source**: `champions/<p>/`; `PROBLEM.md` points there. The base config holds the champion's recipe and `tests` fails when the two
  differ (a setting only one of them has must be off in it; what is not compared: `NOT_RECIPE` and `MACHINE_KNOBS` in `adopt.py`).
- **The files do not hold it up**: where the base config cannot take the recipe truthfully (open changes; weights taken from a run and no
  `--recipe`; not what the runs ran) the champion is declared with an open recipe, the base config stays, `tests` names it without failing
  and `check` warns. It is closed by committing the recipe, measuring it and registering it. What still refuses: no DONE verdict over the
  card's seeds, an anchor test that does not give the records' numbers, missing run folders.
- **Settings that take weights** from a stored run are those the base config lists in `_weights_from` and every value that starts with
  `runs/` or `{runs}/`; a problem lists a new such option in the commit that adds it. They are never written into the base config.

## Files a problem writes
| file | what |
|---|---|
| `problem.json` | name, tag prefix, interpreter, base config, steps, default steps, score, guards, control floor, evaluation split and metrics, holdout, protected files, tests (schema: `spec.py`, `PROBLEM_KEYS`) |
| an empty `__init__.py` in the problem folder and every code folder | the problem is one package named like its folder (`from <p>.net.model.net import DiscNet`); steps and tests are modules started with `-P -m`; nothing edits `sys.path` |
| the base config | every setting an arm may change, with `name`, `seed`, `out_root`. A new option enters with its old behaviour as default. `_weights_from` lists the settings that take weights from a stored run (a value that starts with `runs/` or `{runs}/` is one anyway) |
| `training/train.py` or another step | reads one composed config (its json path as argument), writes `log.jsonl` and checkpoints into the run folder; exit 0 done, 75 stopped (`trainkit` keeps this contract) |
| `evaluation/adapter.py`, `evaluation/evaluation.json` | the `Evaluation` adapter: source, subject, task (metrics as additive counts, views) |
| `experiments/E###_slug/experiment.md` | the card: a fenced `json card` block (`spec.py`, `CARD_KEYS`; template `../templates/experiment.md`), then the text |

## Records (one fact, one file, one writer)
A run's records lie in the run root (`<runs>/<p>/_records/E###_slug/runs/<run>/`, the checkout's layout) until `judge --write` copies them
into git (`experiments/E###_slug/runs/<run>/`); a reader takes the run root's copy when there is one, else git's (`records.py`). `clean`
deletes run folders, never `_records/`.

| file | writer | holds |
|---|---|---|
| `experiment.md` | the agent | question, arms, rule; the conclusion after the verdict |
| `runs/<run>/config.json` | `start` | the composed config of the run |
| `runs/<run>/run.json` | `start`, `resume`, the worker | state, steps with exit codes and times, commit, tag, host |
| `runs/<run>/result.json` (`test.json`: once) | the evaluation step | numbers, per-scene score, identities, where counts and predictions are, what scored them (ground truth signature, evaluator, engine, torch / CUDA, scene list) |
| `verdict.json` | the judge | verdict, effect and interval, control check, guards, the frozen rule, the judge's code, a rule accepted by hand |
| `ledger.csv` | `index` | generated from the above, never edited |
| `review_<arm>.md`, `review_<arm>.json` (in the experiment) | `review` | the reviewer's report; its verdict, who, the champion and the hashes of the result records it looked at |
| `champions/<p>/` | `adopt`, `register`, `champions` | champion and comparison networks with their recipes; the README is generated by these commands only (the folder is protected), and `PROBLEM.md` points there instead of copying numbers |

## What the code guarantees
- **A run executes its snapshot**, never the working tree. `start` refuses uncommitted code of the problem and the core (records and
  `literature/` are not code), only a run's worker writes its records (in the run root, not in a checkout), and the evaluation step
  refuses to score with code from outside its snapshot (`snapcheck.py`; a training that ran with such code gets no number). Code is never
  installed: every process gets the module path of one tree (`paths.module_path`).
- **The rule is the snapshot's**: card and `problem.json` are read from the tag, so later edits do not count.
- **Arms are compared only when scored alike** (split, frames, ground truth signature, evaluator, metrics, engine, torch / CUDA, scene
  list), else INVALID; the score's direction must be the metric's own.
- **A KEEP needs two seeds that agree in sign**, else it is INCONCLUSIVE. A control below the floor, or with seeds further apart than the
  card allows, makes the verdict INVALID; a broken guard turns a KEEP into a TIE.
- **GPU**: a step takes all its GPU slots at once (no deadlock). With a memory need (`gpu_mb` in the run's config or the step) it also
  takes that memory as slots of 512 MiB of its GPU (the GPU less 2,000 MiB for the display; a step alone may use it all) and goes once
  that much is free now, which holds it back behind a job outside the system (`worker.gpu_memory`). Waiting has no order: a large need
  can wait behind small ones.
- **TEST and protected files**: `../METHOD.md`, hard rules 1 and 2, and their limits.

## Machine file (`~/.research/machine.json`, not in git)
```json
{"data": "<data root>", "runs": "<runs root>", "python": {"gcar": "<interpreter>"}, "gpu_slots": 2}
```
`research machine init ...` writes it; `RESEARCH_MACHINE` names another file (the tests use a throw-away one). It is the only place with
absolute paths: records write `{data}` and `{runs}`. GPU slots, holds and grants live next to it (`state/`); only the research commands
write there. With several GPUs a step of one GPU sees the device of its slot.

## After a reboot
A reboot (or a killed WSL) ends the workers; their runs keep the status `running`. `python3 -m research recover` starts them again: a
training resumes from its last checkpoint, finished steps are skipped. To have it done at every logon, a Windows task can run it:
`wsl.exe --cd <checkout>/autoresearch python3 -m research recover` (Task Scheduler, trigger "At log on").

## On a cluster
`research` and the workers stay on the node where it is called (a login node, or a node of an allocation where long processes on login
nodes are not allowed); the data and runs roots lie on the shared file system. What is ready:
- **A scheduler**: `"step_prefix": ["srun", "--gpus={gpus}", "-J", "{run}.{step}"]` in the machine file runs every GPU step behind that
  prefix (`worker.scheduled`; `{gpu_mb}` names the step's GPU-memory need for a cluster that can ask for it, e.g. by a GPU type - not
  `--mem`, which is host memory). `gpu_slots` then caps how many GPU steps run at once; the scheduler gives the device (no binding, no
  `nvidia-smi` check here). The prefix process is the step for the worker: its pid, the stop request (`CONTROL` on the shared file
  system), the kill.
- **A stop by signal**: a trainer on `trainkit/control.py` takes a SIGTERM as a stop request: checkpoint, exit 75, `research resume` goes
  on; a second SIGTERM ends it at once. The worker sends it to the step's own process only.
- **Liveness**: a step dies with its worker, so a run runs while its worker holds `worker.lock`; from another login node, while its
  heartbeat is fresh.

Not done: a scheduler's preemption signals every process of the job, and a trainer with data loader workers then fails instead of
stopping (its workers die; an orderly shutdown of the loader before the exit would be needed); a step behind the prefix that outlived its
worker is not seen (ask the scheduler, `squeue -n <run>.<step>`, before a resume); its `seconds` include the time it waited in the queue;
the GPU model is not part of a run's record (arms on different GPU types are not told apart); the locks (`flock`) are not proved on the
cluster's file system.
