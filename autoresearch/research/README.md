# research - experiments, runs, verdicts (the core of autoresearch)

`python -m research <verb> <problem> ...` from `autoresearch/` (or with `autoresearch/` on `PYTHONPATH`); `<verb> --help` lists the options.
Standard library only: what loads a problem's metrics (the evaluation step, the judge's numbers, `compare`, `anchor`, report pictures) runs
in a process with the problem's interpreter. Exit 0 done, 1 refused or failed (`check` too, when `start` would refuse), 2 wrong arguments;
`--json` before the verb prints json.

```
 agent writes experiment.md (card)          research new | check | start | status | stop | resume | judge | review | adopt | register | test
        |
 start: gates -> ONE snapshot commit + tag <prefix>/E<n> -> per run: records config.json, run.json -> one worker per run
        |
 worker: code = git archive of the tag (<runs root>/<problem>/_code/<commit>) -> the steps of the run in order (train, evaluate, ...)
        |        GPU slots of the machine, kill rules on every row of a step's log.jsonl, stop = exit 75, resume skips finished steps
        v
 <runs root>/<problem>/<run>/  (not in git)          problems/<p>/experiments/E###_slug/runs/<run>/{config,run,result}.json  (git)
        |
 judge: card + problem.json read FROM THE TAG -> the rule of the tag the same as today's? -> every run ok? -> comparison valid? -> arms
        scored alike? -> paired scene bootstrap over the pooled seeds from the stored counts -> decide (standard rule, seeds, guards) ->
        verdict.json; one commit of the records   (the rule: judge.RULE and spec.RULE_SPEC)
        |
 review: the reviewer's report on an arm (sections "## Numbers" and "## Pictures") and its verdict accept | doubt | reject, recorded
        next to the experiment with the result records it looked at and the champion of that time
        |
 adopt (an accepting review, or the owner's decision): a KEEP must come out again, judged once more from the records (minutes; not by
        hand) -> anchor: the evaluation step of the arm's runs repeated with the working tree's code gives their numbers (the stored
        weights predict again, or - lane_center - the stored predictions are scored again; the new defaults are not run: that needs a new
        run) -> the arm's settings become the defaults of the base config (its code is committed, default off, before the start); a
        setting that takes weights from a stored run is never written, --recipe '<json>' names the settings a run of the base config
        needs instead -> champions/<problem>/ (facts with the recipe and the review; the README written from the records), one commit
        of base config and champion files (a failure before the commit leaves them as they were)
 register (the same warrant): a measured network (kind measure, verdict DONE) as champion or comparison network
        (adopt and register need the seeds' run folders)
```

**Who declares a champion** (D171): the evaluation's numbers and a review of them, quantitative and qualitative, by the reviewer
(`ar-critic`, mode champion, never what it wrote). An accept is enough: `adopt` (a KEEP) or `register` (a measured network) then need
no decision. Every case of doubt is the owner's, `--decision D<n>`: no review; a doubt or a reject, which stands (no accept replaces
it while verdict, records and champion are those it saw); a verdict, result records or a champion that changed since the review; for
`adopt` a verdict that is no KEEP (also `--by-hand`). A review covers the seeds its verdict is over, and a card may only gain seeds.
The review is a record like the verdict: that it is the reviewer's own rests on the discipline of the agents.

**The files do not hold a champion up.** Where the base config cannot take the champion's settings truthfully (it has changes that are
not committed; the arm takes weights from a run and no `--recipe` replaces them; with the arm's settings it is not what the runs ran),
the champion is declared, the base config stays as it is, and the champion's facts and README say why the recipe is open; `tests` names
it and does not fail on it, and `check` warns that a new card's base config is then not the champion's network. Closing it: commit the
recipe to the base config, measure it and register it. What still refuses is about the numbers and the network: no DONE verdict over
the card's seeds, an anchor test that does not give the records' numbers, missing run folders.

**The champion.** Its state has one source, `champions/<problem>/`: a problem's `PROBLEM.md` points there and copies no numbers. The base
config holds its recipe (unless open), and `tests` fails when the two say something else; a change of the recipe is measured and registered. A setting
only one of the two has must be off there (null, 0, false, empty, a section with `enabled` off), so a new option that enters the code
default-off changes nothing. Not compared: `_about`, `_weights_from`, `name`, `seed`, `out_root`, `gpu_mb`, `workers` at any depth, a
section both switch off, and a setting by which a champion's run took weights over while the base config takes none.
**Settings that take weights** from a stored run are the ones the base config lists in `_weights_from` (nested: `"stage2.head_run"`), and
every value that starts with `runs/` or `{runs}/`: a problem adds a new such option to the list in the commit that adds the option. What
they delivered is in the weights only, so the champions `README.md` and the `tests` row say "imported": no run shows that the base config
trains them. A base config that itself names a run (a warm start that belongs to the recipe) changes by hand and a `register`.

## Upkeep
| verb | what |
|---|---|
| `tests <p> [--only text]` | the problem's own tests (`problem.json` `tests`: modules of its package, started with `-P -m`) with its interpreter and module path and, when it has `training/architecture.json`, the drawing against the code; with a registered champion, the base config against its recipe and `champions/<p>/README.md` against the records; after any change of the problem's code |
| `champions <p>` | writes `champions/<p>/README.md` again from the records, when its form changed (`adopt` and `register` write it themselves) |
| `py <p> [python arguments]` | python by hand as a test gets it: the problem's interpreter and the module path of the working tree, from any folder (`py toy -m toy.tests.test_toy --quick`), with `-P`; a diagnostic, never a run |
| `anchor <p> <run>` | a finished run's evaluation step run again with the working tree: do its numbers come out (`anchor_tolerance`)? It covers what that step runs: a problem that predicts in a step of its own (`lane_center`) re-scores the stored predictions, so a change of its network needs a new run |
| `compare <p> <run> <run>` | two finished runs side by side: a diagnostic, never a verdict |
| `clean <p>` | writes the run folders nothing needs any more to a list file in the run root, with a hash. The owner confirms that list with a decided row that names the hash; `clean <p> --delete <list> --decision D<n>` then deletes its runs, each checked again: finished, no live step, a verdict with no arm KEEP, INCONCLUSIVE, TIE or MEASURED, named by no card (`from`, `needs`, a `{runs}/<run>` setting), no champion or comparison seed |
| `index <p> [--check]` | writes `ledger.csv`; `--check` exits 1 when it is not what the records give (a problem without runs needs none). Every row says what scored it (`scored_by`: evaluator / ground truth) and whether it is still `comparable`: after a change of the evaluator or the ground truth, every result of before reads `no: ...` (history, not evidence about today's systems: measure again). Nothing is kept compatible for old results |
| `report <p> <folder> [--strict]` | a report built again from the records and the stored predictions, into the run root (`../reporter/README.md`) |
| `hold <p> "<why>"`, `release <p>` | no start or resume of a problem until released |
| `grant <path> --decision D<n> --note "..." [--hours h]` | a protected file or folder (path ending in `/`) may be edited for some hours |
| `commit <paths> -m "..."` | commit these paths only, through a temporary index (paths as git reads them or from the top) |
| `push-check [--no-tags]` | what a push would publish that never belongs into git, in the unpushed commits and in the commits only the tags carry that the remote lacks (it asks the remote; `--no-tags`: the branch only): forbidden files, and matches of the regular expressions in `.private_patterns` at the top (one a line, not in git; searched in authors, messages, file names, added lines, new tags and the branch name; a match is never printed). Without that file it warns that it did not look; other binary files than UTF-16 text are listed as not scanned |
| `machine [init]` | show or write the machine file |

## Files a problem writes
| file | what |
|---|---|
| `problem.json` | name, tag prefix, python environment, base config, steps (a step that writes into a subfolder of the run folder names it, `dir`: its `log.jsonl` and `CONTROL` are there), default steps, score, guards, control floor, evaluation split and metrics, holdout, protected files, its tests (`tests`). Schema: `spec.py`, `PROBLEM_KEYS` |
| `__init__.py`, empty, in the problem folder and every code folder | the problem is one package named like its folder: `from <problem>.net.model.net import DiscNet`; steps and tests are modules (`{python} -P -m <problem>.<module>`), nothing edits `sys.path`. Checked by `pkgcheck.py`: `check` and `start` refuse a violation (with the problem's interpreter), and the problem's own test calls it. The key `pythonpath` and script paths serve only the snapshots of before the packages (judged and resumed as they were); in a package that key is refused |
| the base config | every setting an arm may change; has `name`, `seed`, `out_root`; lists in `_weights_from` the settings that take weights from a stored run (see "The champion") |
| `training/train.py` (or other steps) | reads one composed config (json path as its argument), writes `log.jsonl` and checkpoints into its run folder; exit 0 done, 75 stopped (`trainkit` keeps this contract) |
| `evaluation/adapter.py` + `evaluation/evaluation.json` | the `Evaluation` adapter: source, subject, task (metrics with additive counts, views); the core gives defaults for the rest (`Evaluation/defaults.py`) |
| `experiments/E###_slug/experiment.md` | the card: a fenced `json card` block (schema: `spec.py`, `CARD_KEYS`; template: `../templates/experiment.md`), then the text |

## Records (one fact, one file, one writer)
| file | writer | holds |
|---|---|---|
| `experiment.md` | the agent | question, arms, rule; the conclusion after the verdict |
| `runs/<run>/config.json` | `start` | the composed config of the run |
| `runs/<run>/run.json` | `start` (queued), `resume` (queued again), the worker | state, steps with exit codes and times, commit, tag, machine |
| `runs/<run>/result.json` (`test.json`, written once) | the evaluation step (of `test`) | numbers, per-scene score, identities, where the counts and predictions are, what scored them (`evaluation`: ground truth and its signature, evaluator, the hash of the engine's files that shape a number `engine` (`evaluate.ENGINE`), torch / CUDA `runtime`, the source's `scenes_hash` when it names one) |
| `verdict.json` | the judge | the verdict, effect and interval, control check, guards, the rule as frozen, the bootstrap draws (`boot`), the judge's own code (`judge_code`, with the hash of the rule), a rule accepted by hand (`rule_changed`: what changed, the reason, the decided decision) |
| `ledger.csv` | `index` | generated from the above, never edited |
| `review_<arm>.md`, `review_<arm>.json` (in the experiment) | `review` | the reviewer's report; its verdict, who, the champion and the hashes of the result records it looked at |
| `champions/<problem>/` | `adopt`, `register` (the README also `champions`) | champion and comparison networks (`../../champions/README.md`) |

## Rules the code enforces
- The rule is what the tag holds: the evaluation step and the judge read card and `problem.json` from the snapshot; later edits do not count.
  The rule - every function and constant from the results to the verdict (`judge.RULE`, `spec.RULE_SPEC`: validity, comparability,
  the standard rule, seeds, guards, the effect, the default draws `BOOT`) - runs from the working tree, so the judge compares it with the
  snapshot's (the text without comments, docstrings and blank lines: the same on every python) and refuses when it differs;
  `judge ... --rule-changed "<why>" --decision D<n>` judges with today's rule by hand under a decided decision, both written into the
  verdict (`rule_changed`; `adopt` acts on it only while that decision is decided). A snapshot from before `decide` holds the rule
  `judge.EQUIVALENT` names for it (checked by judging its stored experiments again: the same verdicts and numbers). The computation and
  the bootstrap run from the snapshot.
- Callers of `new` in one checkout get different experiment numbers; two clones can still pick the same one.
- A run executes its snapshot, never the working tree. A second `start` of the same experiment reuses its tag; more seeds: append them to
  the card's `seeds`, then `start`.
- Code is linked per process, never installed: a step, a test and the judge's computation get the module path `paths.module_path` builds
  from ONE tree (a run: its snapshot): `problems/`, `autoresearch/` and the top of the repository. The core's own steps (the evaluation,
  the judge's computation, `anchor`, `compare`, report pictures) start python with `-P` (`paths.core_step`); a problem's steps start as
  its `problem.json` writes them, which for a package is `-P -m` (`pkgcheck.py` refuses another form), and its tests and `research py`
  get `-P`. The evaluation step refuses when a module of the problem's package, `Evaluation`, `trainkit`,
  `research` or `GtGenerator` was loaded from outside the snapshot: before it predicts, and again before it writes its record (what it
  stored is then removed). A step of the problem is checked before it starts: the worker asks the step's interpreter, with the step's
  environment and folder, where these names resolve (`snapcheck.py`) and fails the step when one lies outside the snapshot (an install,
  a `.pth` file, a second root). Not checked: a step whose first word is not the problem's interpreter, and a step started with `-E`
  or `-I` (it ignores the module path the check used; `pkgcheck.py` refuses both forms in a package). What a step does to its own
  module path while it runs is refused statically (`pkgcheck.py` P3, at `check`); a process the step starts with an environment of
  its own is not seen. `Evaluation` refuses an adapter that was imported from
  outside its project folder. An install of a problem or of the core into the environment would make the working tree importable by
  every process; it is not done.
- Only the worker of a registered run writes records: the evaluation step refuses to run outside a worker. `start` refuses uncommitted code
  of the problem and the core (records and `literature/` are not code).
- Identity = code, config, weights, ground truth, data. Stored predictions are reused only under the same identity.
- Arms are compared only when scored alike (split, frames, ground truth by its content signature, evaluator, metrics, the engine's files
  that shape a number, torch / CUDA, and the scene list when the source names one), else INVALID; records that hold no signature, engine
  or runtime (written before they were kept) are compared without it, with a warning in the verdict. `score.better` must agree with
  the metric's own direction (the evaluation step refuses, the judge says INVALID); a guard has no direction of its own (`better` is
  refused): it is its metric's.
- A control below the floor of `problem.json`, or with seeds further apart than the card allows, makes the verdict INVALID. A broken guard
  makes a winning variant a TIE, with the gain and the guard in the verdict.
- A KEEP of the standard rule needs two seeds that agree in sign: from one seed, or from seeds that disagree, it is INCONCLUSIVE (the
  interval is a bootstrap over the scenes; only a second seed shows what training alone moves). A card's own rule script decides after it.
- A GPU step waits for as many of the machine's slots as its `gpus` (all at once: it never holds some while it waits, so two cannot
  deadlock). Waiting for slots has no order, so a step of several slots can starve while steps of one slot keep taking them.
- A GPU step with a memory need then also waits, holding its slots, until (a) that much is free on its GPU, (b) it and the
  reservations of the running steps together stay 2000 MiB below the GPU's memory (display and driver; a step alone may take all),
  (c) no other such step started in the last 45 s and (d) none has waited longer for memory: a smaller step behind a waiting one does
  not overtake it, even where it would fit. While it runs, its slot holds the need reserved, so memory it takes only later is not
  given to another step with a need. The need is the run's config `gpu_mb.<step>` (the base config lists it, an arm that needs more
  sets it; the steps never see the key), else the step's `gpu_mb` in `problem.json`.
  Not covered: a step without a need reserves nothing and is not held back by reservations (nor is a job outside this system: of both
  only what they hold now counts); a run composed before its problem's base config listed `gpu_mb` has only the need of
  `problem.json`; a worker of a checkout with older code neither reserves nor looks at reservations.
  Its own GPU counts when the worker bound it (a machine with several GPUs) or the caller set `CUDA_DEVICE_ORDER=PCI_BUS_ID`;
  otherwise every GPU of the machine must have the memory, and its reservation counts against every GPU. More than the GPU has at all
  fails the step. When `nvidia-smi` cannot be asked, it does not wait; `run.json` records the need and the free memory the step saw
  (`gpu_need_mb`, `gpu_free_mb`).
- TEST and protected files: `../METHOD.md`, hard rules 1 and 2, and their limits: the hook sees the editing tools only, not a shell that
  writes (`sed -i`, `cp`, PowerShell), and any dated `D<n>:` row above `## Open` counts as decided. The gates protect against the
  mistakes of an agent that uses the tools as meant, not against one that goes around them; that a decided row is the owner's word
  rests on the discipline of the agents. The holdout gate is read by `research test`, in the evaluation step and
  wherever data are read through `Evaluation` (`Evaluation/defaults.py`: `holdout_open`; `guard` for a problem's own reader).

## Machine file (`~/.research/machine.json`, not in git)
```json
{"data": "<data root>", "runs": "<runs root>", "python": {"gcar": "<interpreter>"}, "gpu_slots": 2}
```
`research machine init ...` writes it; `RESEARCH_MACHINE` names another file (the tests use a throw-away one). Slots, holds and grants live
next to it (`state/`); only the research commands write there. With several GPUs, a step of one GPU sees the device of its slot (slot k:
device k modulo their number, from the caller's `CUDA_VISIBLE_DEVICES`, else `nvidia-smi`; callers that show different devices can still
meet on one). A step, the computation of a verdict and an anchor test get the caller's
environment without the variables that could point them at another tree (`paths.child_env`), then their own.
