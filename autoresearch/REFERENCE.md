# autoresearch - reference

The details behind [`README.md`](README.md): what each step does, every verb, the champion, the files a problem writes, the records, what
the code guarantees, the machine file, a reboot, a cluster, how the system is extended, the templates and the roles. How a part does it is
in its module's docstring (`research/<module>.py`). Exit codes: 0 done, 1 refused or failed (`check` too, when `start` would refuse), 2
wrong arguments; `--json` before the verb prints json.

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
The standard rule (gain, band, interval) is in `research/judge.py`, the review in `research/review.py`, the champion's files and recipe in
`research/champions.py`, the steps of an adoption in `research/adopt.py`.

## Verbs
| verb | what |
|---|---|
| `new-problem <name> --decision D<n>` | a new problem folder from the toy (without its records; package, name, tag prefix and data root renamed; an empty TEST log, `PROBLEM.md` and `DESIGN.md` to fill), under a decided row of the root, since it writes protected files ("Extending") |
| `new <p> <slug> "<title>"` | the next experiment folder with the card template; a number taken in another worktree, on a local or fetched branch or by a snapshot tag is skipped (another clone's unfetched numbers are not seen) |
| `check <p> E<n>` | the card and `problem.json` against their schemas, the references; before the first start also the code: committed and in the package style (`research/pkgcheck.py`); a warning when the champion's recipe is open |
| `start <p> E<n> [--arms a,b] [--seeds 0,1]` | check, the snapshot, a worker per new run. A second start reuses the snapshot: more seeds are appended to the card's `seeds` |
| `status <p> [E<n> or run]` | the runs: state, steps, heartbeat, last log row |
| `stop <p> <target>` / `resume <p> <target> [--failed]` | runs stop at their next checkpoint (exit 75) / their workers start again: finished steps are skipped, a training resumes from its checkpoint |
| `recover` | after a reboot: every run of every problem whose record says it runs or waits but whose worker is gone (its `worker.lock` is free; on another host: a stale heartbeat) is resumed |
| `judge <p> E<n> [--write]` | the verdict. When today's rule is not the snapshot's it refuses; `--rule-changed "<why>" --decision D<n>` judges with today's rule by hand, both in the verdict |
| `review <p> E<n> <arm> --verdict accept\|doubt\|reject --report <file> --by <who>` | the reviewer's report (`## Numbers`, `## Pictures`) and verdict, recorded next to the experiment |
| `adopt <p> E<n> <arm> [--decision D<n>] [--recipe json]` | a KEEP arm becomes the champion on an accepting review (in every case of doubt: `--decision`): anchor test, base config, `champions/<p>/`, one commit; a failure leaves them as they were. For an arm that takes weights from a stored run `--recipe` names the settings instead, else the recipe stays open |
| `register <p> E<n> <arm> [--decision D<n>] --role champion\|comparison` | a measured network (kind `measure`, verdict DONE) as champion or comparison network, on the same warrant |
| `test <p> <run>` | a finished run evaluated once on the holdout split: only for a row of the problem's `TEST_LOG.md` under a decided decision. Its `test.json` reaches git with the next `judge --write` of its experiment |
| `tests <p> [--only text] [--all]` | the problem's fast tests (`problem.json` `tests`), its drawing against the code and, with a champion, the base config against the champion's recipe: after any change of the problem's code. `--all` adds the slow ones (`tests_slow`): before a merge into `main` |
| `anchor <p> <run>` | the run's evaluation step again with the working tree: do its numbers come out (`anchor_tolerance`)? A problem that predicts in a step of its own (`lane_center`) is re-scored only, so a change of its network needs a new run |
| `py <p> [python arguments]` | python as a test gets it (`py toy -m toy.tests.test_toy --quick`): a diagnostic, never a run |
| `compare <p> <run> <run>` | two finished runs side by side: a diagnostic, never a verdict |
| `report <p> <folder> [--strict]` | a report built again from the records and the stored predictions, pictures included (`reporter/README.md`) |
| `index <p> [--check]` | `ledger.csv` from the records. After a change of the evaluator or the ground truth older results read `comparable: no`: measure again |
| `clean <p>` / `clean <p> --delete <list> --decision D<n>` | the run folders nothing needs any more, as a list with a hash / that list deleted once a decided row names its hash (hard rule 5) |
| `grant <path> --decision D<n> --note "..." [--hours h]` | a protected path (a folder ends with `/`) may be edited for some hours |
| `commit <paths> -m "..."` | these paths only, through a temporary index: other chats' changes stay out. When another git command holds the index, nothing is committed; try again |
| `push-check [--no-tags]` | what a push would publish that never belongs into git: data, weights, pictures, logs, files over 1 MB, `temp/`, matches of `.private_patterns` (one regular expression a line, at the top of the checkout, not in git; a match is never printed) |
| `machine [init\|check]` | show or write the machine file; check: is the machine ready ("Machine file") |

## The champion (D171)
- **Who declares it**: the evaluation's numbers and a review of them, by numbers and pictures, by the reviewer (`ar-critic`, mode
  champion, never what it wrote). An accept is enough for `adopt` (a KEEP) and `register` (a measured network). Every case of doubt is
  the owner's (`--decision D<n>`): no review; a doubt or a reject, which stands (no second review replaces it); a verdict, result records
  or champion that changed since the review; for `adopt` a verdict that is no KEEP (also `--by-hand`).
- **One source**: `champions/<p>/`; `PROBLEM.md` points there. The base config holds the champion's recipe and `tests` fails when the two
  differ (a setting only one of them has must be off in it; what is not compared: `NOT_RECIPE` and `MACHINE_KNOBS` in
  `research/champions.py`).
- **The files do not hold it up**: where the base config cannot take the recipe truthfully (open changes; weights taken from a run and no
  `--recipe`; not what the runs ran) the champion is declared with an open recipe, the base config stays, `tests` names it without failing
  and `check` warns. It is closed by committing the recipe, measuring it and registering it. What still refuses: no DONE verdict over the
  card's seeds, an anchor test that does not give the records' numbers, missing run folders.
- **Settings that take weights** from a stored run are those the base config lists in `_weights_from` and every value that starts with
  `runs/` or `{runs}/`; a problem lists a new such option in the commit that adds it. They are never written into the base config.

## Files a problem writes
| file | what |
|---|---|
| `problem.json` | name, tag prefix, interpreter, base config, steps, default steps, score, guards, control floor, evaluation split and metrics, holdout, protected files, tests (schema: `research/spec.py`, `PROBLEM_KEYS`) |
| an empty `__init__.py` in the problem folder and every code folder | the problem is one package named like its folder (`from <p>.net.model.net import DiscNet`); steps and tests are modules started with `-P -m`; nothing edits `sys.path` |
| the base config | every setting an arm may change, with `name`, `seed`, `out_root`. A new option enters with its old behaviour as default. `_weights_from` lists the settings that take weights from a stored run (a value that starts with `runs/` or `{runs}/` is one anyway) |
| `training/train.py` or another step | reads one composed config (its json path as argument), writes `log.jsonl` and checkpoints into the run folder; exit 0 done, 75 stopped (`trainkit` keeps this contract) |
| `evaluation/adapter.py`, `evaluation/evaluation.json` | the `Evaluation` adapter: source, subject, task (metrics as additive counts, views) |
| `experiments/E###_slug/experiment.md` | the card: a fenced `json card` block (`research/spec.py`, `CARD_KEYS`; template `templates/experiment.md`), then the text |

## Records (one fact, one file, one writer)
A run's records lie in the run root (`<runs>/<p>/_records/E###_slug/runs/<run>/`, the checkout's layout) until `judge --write` copies them
into git (`experiments/E###_slug/runs/<run>/`); a reader takes the run root's copy when there is one, else git's (`research/records.py`).
`clean` deletes run folders, never `_records/`.

| file | writer | holds |
|---|---|---|
| `experiment.md` | the agent | question, arms, rule; the conclusion after the verdict |
| `runs/<run>/config.json` | `start` | the composed config of the run |
| `runs/<run>/run.json` | `start`, `resume`, the worker | state, steps with exit codes, times and the GPU model, commit, tag, host |
| `runs/<run>/result.json` (`test.json`: once) | the evaluation step | numbers, per-scene score, identities, where counts and predictions are, what scored them (ground truth signature, evaluator, engine, torch / CUDA, scene list) |
| `verdict.json` | the judge | verdict, effect and interval, control check, guards, the frozen rule, the judge's code, a rule accepted by hand |
| `ledger.csv` | `index` | generated from the above, never edited |
| `review_<arm>.md`, `review_<arm>.json` (in the experiment) | `review` | the reviewer's report; its verdict, who, the champion and the hashes of the result records it looked at |
| `champions/<p>/` | `adopt`, `register` | champion and comparison networks with their recipes; the README is generated by these commands only (the folder is protected) |

## What the code guarantees
- **A run executes its snapshot**, never the working tree. `start` refuses uncommitted code of the problem and the core (records and
  `literature/` are not code), only a run's worker writes its records (in the run root, not in a checkout), and the evaluation step
  refuses to score with code from outside its snapshot (`research/snapcheck.py`; a training that ran with such code gets no number). Code
  is never installed: every process gets the module path of one tree (`paths.module_path`).
- **The rule is the snapshot's**: card and `problem.json` are read from the tag, so later edits do not count.
- **Arms are compared only when scored alike** (split, frames, ground truth signature, evaluator, metrics, engine, torch / CUDA, scene
  list), else INVALID; the score's direction must be the metric's own.
- **A KEEP needs two seeds that agree in sign**, else it is INCONCLUSIVE. A control below the floor, or with seeds further apart than the
  card allows, makes the verdict INVALID; a broken guard turns a KEEP into a TIE.
- **GPU**: a step takes all its GPU slots at once (no deadlock). With a memory need (`gpu_mb` in the run's config or the step) it also
  takes that memory as slots of 512 MiB of its GPU (the GPU less 2,000 MiB for the display; a step alone may use it all) and goes once
  that much is free now, which holds it back behind a job outside the system (`worker.gpu_memory`). A step waiting for memory gives its
  GPU slot back while it waits (`worker.run_step`), so it never blocks a step that fits. Waiting has no order: a large need can wait
  behind small ones.
- **A run runs while its worker holds `worker.lock`**: its steps die with it (`worker.with_parent`); from another host its heartbeat counts.
- **The core stays in shape**: no line over 140 characters, the imports one way and nothing unused (`research/selftest/units.py`).
- **TEST and protected files**: `README.md`, hard rules 1 and 2, and their limits.

## Git refs
| ref | holds | made and ended by |
|---|---|---|
| `main` | the only long-lived branch: the code in use and the records of every finished experiment | `research commit`, merges |
| `lane/<topic>` | open work only, one chat and one work tree each | the chat that works on it |
| `<prefix>/E<n>` (tag) | the code of an experiment's runs; `judge` and `resume` need it | `research start`; never moved or deleted |
| `autogt/<version>` (tag) | a version of the ground truth (`GtGenerator/README.md`) | the GT tool's rules |
| `archive/<name>` (tag) | a retired branch or an old state | whoever retires it |

A branch ends when its work does. First its experiment records come to `main`, winner or not (`git checkout <branch> -- <experiment
folder>`, then `research index <problem>`); code that is not used stays behind. A merged branch is deleted; any other is tagged
(`git tag -a archive/<branch> <branch>`) and then deleted. `git switch -c <branch> archive/<branch>` brings it back.

Off this machine: a push (the owner's word) sends `main`, the new tags and the open `lane/*` branches. A copy on a second disk is a
bundle of all refs (`git bundle create <file> --all`); `git clone <file> <folder>` restores it.

## Machine file (`~/.research/machine.json`, not in git)
```json
{"data": "<data root>", "runs": "<runs root>", "python": {"gcar": "<interpreter>"}, "gpu_slots": 2}
```
`research machine init ...` writes it, `research machine check` says whether the machine is ready (the file, each interpreter with torch
and CUDA, the roots writable, the GPU model, git's identity, push credentials; exit 1 on a FAIL, a warning does not fail);
`RESEARCH_MACHINE` names another file (the tests use a throw-away one). It is the only place with
absolute paths: records write `{data}` and `{runs}`. GPU slots and grants live next to it (`state/`); only the research commands write
there. With several GPUs a step of one GPU sees the device of its slot. Optional: `step_prefix` (a scheduler, "On a cluster").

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
- **Preemption**: a trainer on `trainkit/control.py` takes a SIGTERM as a stop request: checkpoint, exit 75, `research resume` goes on;
  a second SIGTERM ends it at once. A scheduler signals every process of the job: the data loader's workers outlive it when they start
  with `worker_init_fn=control.loader_worker_init` (`fit` starts them with the SIGTERM held back and ends them in order).
- **Liveness**: a step dies with its worker, so a run runs while its worker holds `worker.lock`; from another login node, while its
  heartbeat is fresh.

Not done: a step behind the prefix that outlived its worker is not seen (ask the scheduler, `squeue -n <run>.<step>`, before a resume);
its `seconds` include the time it waited in the queue; its GPU model is not recorded (a local GPU step's is, and `judge` warns when the
runs of a comparison ran on different models); the locks (`flock`) are not proved on the cluster's file system.

## Extending
**A new problem.** The toy (`../problems/toy/`) is the template. A new problem adds protected files (`problem.json`, `TEST_LOG.md`) and a
TEST gate, so it starts with a decided row `D<n>` of the owner in the root `DECISIONS.md`; then one command makes the folder and a grant
opens its protected files for the work:
```
python3 -m research new-problem <name> --decision D<n>     # the toy without its records; package, name, tag prefix, data root renamed
python3 -m research grant problems/<name>/ --decision D<n> --note "new problem <name>"
```
The name is lower-case letters, digits and `_`, a letter first, and is the name of the problem's package (`../problems/README.md`;
`check` and `start` refuse a break of its style). A nuScenes problem with a rig of its own: `../GtGenerator/README.md`, "Extending it".
Then change: `problem.json` (steps, score, guards, control floor, splits, `protected`, `tests`), the base config (your settings),
`dataset/` and `gt/` (the data recipe and its manifest: `python3 -m research py <name> -m <name>.dataset.make_data manifest`; the dataset
name in `evaluation/adapter.py`), `net/`, `training/`, `evaluation/`, `tests/` (a new code folder gets an empty `__init__.py`; a renamed
test also in `tests`), `training/architecture.json` (then `python3 reporter/archdraw.py render ../problems/<name>/training/architecture.json`),
`README.md`, and fill `PROBLEM.md` (with the owner) and `DESIGN.md`, which the command wrote. The first commands: `research tests <name>`, `research commit
problems/<name> DECISIONS.md -m "new problem <name>"`, then `new`, `check` and `start` as in `README.md`.

**A new metric.** Counts per frame that add up and numbers reduced from the summed counts (`Evaluation/EXTENSIONS.md`, section 3). In the
adapter: return it from `task` (only the metrics asked for, so a stored run's anchor still agrees), name it in `METRICS`, add its file to
the evaluator hash. For runs: `problem.json` `evaluate.metrics`; a score or guard is `<metric>.<number>`; `score.better` must be the
metric's own direction. The evaluator hash changes with any edit of its files: the judge calls arms scored by different evaluators
INVALID, so run the control again instead of reusing it (`from`). A new file needs a box (or a `not_drawn` row) in the drawing.

**A new picture.** A `View` of the adapter's task, and taps to look inside a network (`Evaluation/EXTENSIONS.md`, sections 4 and 5). In
a report: `"draw": [{"run", "frame", "view", "as"}]` in `report.json`, drawn from the stored predictions (no network runs).

**A new run step.** An entry in `problem.json` `steps`, e.g.
`"stats": {"run": ["{python}", "-P", "-m", "<name>.training.stats", "{config}"], "gpus": 1, "dir": "stats"}`. Its words may name
`{python} {config} {run_dir} {data} {runs} {seed} {split}`; `gpus` above 0 waits for that many GPU slots; `gpu_mb` (with `gpus`) is the
MiB of GPU memory it needs (where it depends on the arm, the base config lists `"gpu_mb": {"<step>": <MiB or null>}`; give what
`nvidia-smi` shows the step to take, or its log's peak reserved memory plus about 400); `dir` is its own folder in the run folder; `"run": "evaluate"` is the core's
evaluation step. It runs when `default_steps` or a card's `steps` name it (a TEST evaluation: `test_steps`), from the snapshot, with the
problem folder as working folder: exit 0 done, 75 stopped, anything else failed. A long step stops when `CONTROL` appears in its folder
and logs `{"step": n, ...}` rows to `log.jsonl` there for the kill rules (`trainkit` does both). A setting it reads enters the base config
first, default off; a trainer on `trainkit` also needs the field in its config class.

**A new report.** A folder in git (`problems/<name>/reports/<report>/`, or an experiment's `report/`); `python3 reporter/reporter.py new
<folder>` writes its chapters; parts are markdown files with `{{name}}` numbers filled from `values`; the problem's drawing is
`"svg": "../../../training/architecture.svg"`. Build: `python3 -m research report <name> <folder>` (`reporter/README.md`).

**Ground truth or a dataset.** nuScenes: `../GtGenerator/README.md`, "Extending it". A problem's own follows the toy (`gt/generate.py`):
a store named by a signature of the code, its options and the data manifest; `Source.describe()` reports `gt_signature`. A new dataset:
its manifest (hashes) in git, its bytes under the data root, a holdout split in `problem.json` `holdout` (a reader asks the holdout gate,
`Evaluation/EXTENSIONS.md`, section 1); one that several problems share gets a folder under `../datasets/`.

**A literature topic.** `literature/README.md`; the folder is `../problems/<name>/literature/topics/<slug>/`.

## Templates and roles
| template (`templates/`) | for | read by |
|---|---|---|
| `experiment.md` | one experiment: the `json card` block, the Design delta, the plan, the conclusion | `research` (`research/spec.py` checks the card) |
| `problem.md` | `PROBLEM.md` of a new problem (goal, chain, metrics, current best, gaps) | the owner, the planner |
| `paper_note.md` | one note per paper; its eight header lines become the topic table | the researcher (mode deep), `literature/topic_table.py` |
| `group_summary.md` | the overview of a topic or a problem group | the researcher (mode summary), for the planner |

The roles are `agents/ar-*.md`: a frontmatter (`name`, `description` = when to spawn it, `tools`, optionally `model`) and a short role text
without machine paths, dates or run ids. `python3 agents/install.py` lints them and copies them into `.claude/agents/` (`--check`: do the
copies differ?). A new role: its file, a row in `README.md` ("Files and roles"), then the installer.
