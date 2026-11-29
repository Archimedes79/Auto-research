# Research repository

AI agents plan and run experiments on perception problems; code decides what counts as a result. Answer the owner in their language (German
or English); documents, plans and code comments in English; pronouns they / them unless stated.

| where | what |
|---|---|
| `README.md` | the folders and a fresh checkout |
| `autoresearch/METHOD.md` | the method, the hard rules, the roles |
| `autoresearch/research/README.md` | the core and how it is used (`research <verb>` below); the details: `REFERENCE.md` next to it |
| `autoresearch/EXTENDING.md` | a new problem, metric, picture, run step, report part, ground truth or agent role |
| `GtGenerator/AGENTS.md` | read first for ground-truth work |
| `DECISIONS.md` | the owner's decisions that concern more than one problem; a problem's own are in its folder |

Code and text are in git; data and run outputs never: they are where the machine file says (`research machine`). `temp/` (scratch) and
`wsl/` (the WSL disk image: never move or delete) are not in git.

## Working here
- Read first: the problem's `HANDOVER.md`, `PROBLEM.md`, `DESIGN.md`, `DECISIONS.md`; then `research status <problem>`.
- Commands run under WSL (Ubuntu, conda env `gcar`) from `autoresearch/`: `python3 -m research <verb>`; a problem's own scripts with
  `~/miniconda3/envs/gcar/bin/python` from the problem folder, with the module path of its `problem.json`.
- An experiment: `research new` -> the card -> `ar-critic` (cards) -> code default-off, committed, with its test -> `research check` ->
  `research start` -> `research judge --write`. A champion is declared on a review of numbers and pictures that accepts (`ar-critic`
  champion, `research review`, then `research adopt` / `register`); in doubt ask the owner (D171).
- After a change of a problem's code: `research tests <problem>` (the fast tests; `--all` with the slow ones before a merge into `main`)
  and `research anchor <problem> <champion run>` (for `lane_center` a change of the network is checked by a new run: the anchor only
  re-scores stored predictions).
- A chat that changes code works in a worktree of its own (D174), made with WSL's git so that both gits read it:
  `git worktree add .claude/worktrees/<name> -b <branch>`. It runs `research` from there, commits there as usual and merges into `main`
  when its tests pass (`git rebase main`, then in the main checkout `git merge --ff-only <branch>`).
- The main checkout is shared: there commit own paths only (`research commit <paths> -m ...`), never `git add -A`. Push only when the owner
  says so in the chat, after `research push-check` (a permission for one push is not a `DECISIONS.md` row).
- Protected files change only under a grant of a decided decision (`research grant`), as far as that decision says; the hook
  `autoresearch/research/hook.py` refuses otherwise. A refusal is a question for the owner, never a reason to go around it.
- An agent does not change the checks themselves, grant or not: the settings and the gate code (`METHOD.md` rule 2), nor loosen the
  `holdout` and `protected` lists of a `problem.json`. It hands the owner the exact edit (file, old text, new text).

## Pitfalls
- PowerShell 5.1 has no `&&`; `wsl bash -c` re-parses `$` and backticks: run scripts from files. Git Bash has no python: use WSL.
- Never edit a script a running job executes; never kill another chat's job (`research status`, `ps`).
- A conversation rollback deletes files its session created: commit what matters.
