# Research repository

AI agents plan and run experiments on perception problems; code decides what counts as a result. Answer the owner in their language (German
or English); documents, plans and code comments in English; pronouns they / them unless stated.

Read first: `autoresearch/README.md` (the system, how it is used, the hard rules; every detail in `autoresearch/REFERENCE.md`), then the
problem's `PROBLEM.md`, `DESIGN.md` (and `HANDOVER.md`, `DECISIONS.md` where it keeps them) and `research status <problem>`. Ground truth:
`GtGenerator/AGENTS.md`. The root `DECISIONS.md` holds the owner's decisions that concern more than one problem.

## Working here
- Commands run under WSL (Ubuntu, conda env `gcar`) from `autoresearch/`: `python3 -m research <verb>`. Data and run outputs are never in
  git: they are where the machine file says (`research machine`). `wsl/` is the WSL disk image: never move or delete.
- Scratch (D233; `autoresearch/README.md`, "Where work writes"): what `research` starts is fenced by the kernel and writes only below the
  problem's run root, the data root and its `$TMPDIR`. An experiment's scratch goes into `<runs>/<problem>/_scratch/E<n>/` (`research new`
  prints it) and is deleted when a phase of the experiment closes. Scratch code is no file: pipe it into WSL (Pitfalls). `temp/` is
  retired: nothing new goes there. Delete only with `python3 -m research rm <path> --why "..."` (scratch) or `research clean` (run
  folders): never `rm`, `Remove-Item` or `rmdir` by hand, never a pattern, never a Windows path given to a Linux command.
- A chat that changes code works in a worktree of its own (D174), made with WSL's git: `git worktree add .claude/worktrees/<name> -b <branch>`;
  it merges into `main` when `research tests <problem>` passes (`--all` before the merge; a change of the core: its selftests,
  `autoresearch/README.md`, "Parts"): `git rebase main`, then in the main checkout
  `git merge --ff-only <branch>`. After a change of a problem's code also `research anchor <problem> <champion run>`.
- The main checkout is shared: commit own paths only (`research commit <paths> -m ...`), never `git add -A`. Push only when the owner says
  so in the chat, after `research push-check`.
- Protected files change only under a grant of a decided decision (`research grant`), as far as that decision says; a refusal of the hook
  is a question for the owner.
  An agent never changes the checks themselves (the settings, the gate code), nor loosens the `holdout` and `protected` lists of a
  `problem.json`, grant or not: it hands the owner the exact edit (file, old text, new text).

## Pitfalls
- PowerShell 5.1 has no `&&`; `wsl bash -c` re-parses `$` and backticks. A script for WSL is piped in, not written to a file: a
  single-quoted here-string `$s`, then `$s | wsl -d Ubuntu-22.04 -- bash -c "tr -d '\r' | bash -s"` (python: `... | python3 -`). Git Bash
  has no python: use WSL.
- Never edit a script a running job executes; never kill another chat's job (`research status`, `ps`).
- A conversation rollback deletes files its session created: commit what matters.
