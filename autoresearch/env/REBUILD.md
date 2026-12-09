# REBUILD - this PC after a reinstall, or after a loss like 2026-12-08

GitHub (`Archimedes79/Auto-research`) holds the code, the records of every experiment, the decisions and the run snapshots (tags). It does
**not** hold data, weights, run outputs, the WSL disk or the owner's private list. This page says where each of them is and in what order a
machine is built again. Measured on 2026-12-09; the parts not tried on a second machine are marked.

## What is where
| what | where | in git |
|---|---|---|
| code, records, decisions, `ledger.csv`, cards, the environment export | this repository; branches and tags on GitHub (a finished branch is the tag `archive/lane/<name>`; a run's code is the tag `<problem>/E###`) | yes |
| raw nuScenes | `D:\Auto-research\NuScenes` (WSL: `/mnt/d/Auto-research/NuScenes`) | no: nuscenes.org, with the owner's account |
| derived data (caches, ground truth, maps) | `D:\Auto-research\data` (`bev_fusion`, `cache`, `groundtruth`, `lane_center`, `nuscenes`, `nuscenes_mini`, `osm`) | no: made again by the prep steps (`GtGenerator/AGENTS.md`, each `PROBLEM.md`); not tried from zero |
| runs: checkpoints, **weights of champions and comparison networks**, logs, the code of every run (`_code/<hash>`) | `D:\Auto-research\runs` | no, and no second copy exists: copy the champions' weights to a drive that is not D: |
| the WSL disk (Ubuntu-22.04, 42 GB) | `C:\Auto-research\wsl\Ubuntu-22.04\ext4.vhdx` (imported there; the folder `wsl/` is never moved or deleted) | no |
| the machine file | WSL `~/.research/machine.json` | no: `research machine init` writes it (step 5) |
| the foundation: clone of GaussianCaR, its rasteriser build, `nuscenes_map.ckpt` | WSL `~/work/gaussiancar`, `~/work/gaussiancar_ckpt` | no: commit, checksum, source and build script are in `problems/lane_center/net/prep/foundation/README.md` |
| `.private_patterns` (names that must never be pushed), at the top of the checkout | the owner | never in git; without it `research push-check` does not scan for private text |
| Claude state: memory notes, the delete guard | `C:\Users\<user>\.claude\` | the guard: `claude/` here; the notes are backed up on D: only (they are private) |

Backups of git itself: `D:\Auto-research\archive\git_backup_*\repo_all_refs.bundle` (every ref; `git clone <bundle>`).

## Order
1. **Windows:** NVIDIA driver (RTX 3060 12 GB, driver 610.88 on 2026-12-09), WSL 2 (2.7.11), Git for Windows (2.45; its credential manager keeps
   the GitHub login), Node (24; for the delete guard).
2. **WSL distro** `Ubuntu-22.04` (`wsl --install -d Ubuntu-22.04`, or `wsl --import` of a copy of the disk). User `ml` (uid 1000). Files:
   `/etc/wsl.conf` = `[user] default=ml` and `[network] generateResolvConf=false`; with that, write `/etc/resolv.conf` by hand
   (`nameserver 1.1.1.1`). No `.wslconfig` exists on this PC (WSL's defaults: 12 processors, 15 GB, 4 GB swap).
3. **The repository.** `C:\Auto-research` is not empty (it holds `wsl\`), so `git clone` refuses it. As on 2026-12-08:
   ```
   cd C:\Auto-research
   git init -b main
   git remote add origin https://github.com/Archimedes79/Auto-research.git
   git config core.longpaths true
   git config core.autocrlf false
   git config user.name Archimedes79
   git config user.email <the address of the earlier commits: git log -1 --format=%ae origin/main>
   git fetch origin --tags
   git checkout -f -B main origin/main
   git branch --set-upstream-to=origin/main main
   ```
   Line endings are LF everywhere (`.gitattributes`). A worktree is made with WSL's git only.
4. **Miniconda and the environment** in WSL (`/home/ml/miniconda3`): `env/README.md` ("A new machine"). Only `gcar` is needed; `bev` and `crn`
   are old. The GaussianCaR clone, its six-header change and the weights: the foundation README above.
5. **The machine file**, from `autoresearch/`:
   `python3 -m research machine init --data /mnt/d/Auto-research/data --runs /mnt/d/Auto-research/runs --python gcar=/home/ml/miniconda3/envs/gcar/bin/python --gpu-slots 2`
6. **Data and runs on D:** untouched by a reinstall of C:. If D: is gone too, they come from a backup of D: or are made again (see the table).
7. **Check it:** `python3 -m research tests lane_center`, and `python3 -m research anchor lane_center E477.forkall_s0` (and `_s1`) must print
   `"differ": {}`: the code reproduces the champion's stored scores exactly (2026-12-08, after the restore).
8. **Experiments that were running:** `python3 -m research recover`. A WSL that shuts down kills its trainings (their records keep
   `running`); `recover` resumes them from the last checkpoint. WSL shuts down when no `wsl.exe` session is attached (2026-12-09 06:09:
   E481 stopped at step 15500 after the last attached session had ended). Keep one attached (`wsl -d Ubuntu-22.04 -- sleep infinity` in a hidden
   window) or run `recover` at logon (`REFERENCE.md`, "After a reboot").
9. **Claude** (settings, hooks, memory): the project's own hook is `.claude/settings.json` (in git; it calls `wsl.exe ... hook.py`, so a Write
   or Edit starts WSL). The delete guard of 2026-12-08 is `claude/guard-delete.mjs`: copy it to `C:\Users\<user>\.claude\hooks\`, run
   `node guard-delete.mjs --install` (adds one `PreToolUse` hook; it reads command text only, not what a script deletes), restart open chats,
   and test it with `node guard_test.mjs` (the cases are strings; nothing is run).

## Know
- Never remove a stray folder named `C:` with a Git Bash command or a glob: `C:/` is the whole drive (`CLAUDE.md`, "Pitfalls").
- A read of D: from WSL can fail with `OSError: [Errno 12]` (kernel: page allocation failure); trainings of the lane tracer retry the read,
  `research resume` takes a stopped one up again.
