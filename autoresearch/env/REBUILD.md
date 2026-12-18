# REBUILD - this PC after a reinstall, or after a loss like 2026-12-08

GitHub (`Archimedes79/Auto-research`) holds the code, the records of every experiment, the decisions and the run snapshots (tags). It does
**not** hold data, weights, run outputs, the WSL disk or the owner's private list. This page says where each of them is and in what order a
machine is built again. It describes the layout of 2026-12-14; the parts not tried on a second machine are marked. Without any of the
owner's files, from nuScenes alone: `../../problems/lane_center/reproduce/README.md`.

**The owner's rule: nothing outside `C:\Linux` is deleted** (Windows, user folders, programs, games, other drives).

## What is where
| what | where | in git |
|---|---|---|
| code, records, decisions, `ledger.csv`, cards, the environment export | `C:\Linux\auto-research` (this repository); branches and tags on GitHub (a finished branch is the tag `archive/lane/<name>`; a run's code is the tag `<problem>/E###`) | yes |
| raw nuScenes | `C:\Linux\auto-research-data\NuScenes` | no: nuscenes.org, with the owner's account |
| derived data (caches, ground truth, maps) | `C:\Linux\auto-research-data\data` | no: made again by the prep steps (`GtGenerator/AGENTS.md`, each `PROBLEM.md`, `reproduce/`); not all tried from zero |
| runs: checkpoints, weights, logs, the code of every run (`_code/<hash>`) | `C:\Linux\auto-research-data\runs`: the champions, the latest work and what they read are real folders, the other old runs are links into `D:\Auto-research\runs` | no |
| old backups (git bundles, folders of earlier losses) | `C:\Linux\auto-research-data\archive`; `git clone <bundle>` restores every ref | no |
| the WSL disk (Ubuntu-22.04) | `C:\Linux\wsl\Ubuntu-22.04\ext4.vhdx` (never moved or deleted) | no |
| the machine file | WSL `~/.research/machine.json` | no: `research machine init` writes it (step 5) |
| the foundation: clone of GaussianCaR, its rasteriser build, `nuscenes_map.ckpt` | WSL `~/work/gaussiancar`, `~/work/gaussiancar_ckpt` | no: commit, checksum, source and build script are in `problems/lane_center/net/prep/foundation/README.md` |
| `.private_patterns` (names that must never be pushed), at the top of the checkout | the owner | never in git; without it `research push-check` does not scan for private text |
| Claude state: memory notes, the delete guard | `C:\Users\<user>\.claude\` | the guard: `claude/` here |

`D:\Auto-research` still holds the originals from before the move; only its `runs` folder is still read.

## Order
1. **Windows:** NVIDIA driver (RTX 3060 12 GB), WSL 2 (3.0.5 on 2026-12-14), Git for Windows (its credential manager keeps the GitHub login),
   Node (for the delete guard).
2. **WSL distro** `Ubuntu-22.04`, its disk in `C:\Linux\wsl` (`wsl --import-in-place Ubuntu-22.04 C:\Linux\wsl\Ubuntu-22.04\ext4.vhdx` for a
   disk that is there). User `ml` (uid 1000). Windows is locked out, so that an `rm` in Linux cannot reach it. `/etc/wsl.conf`:
   ```
   [user]
   default=ml
   [network]
   generateResolvConf=false
   [automount]
   enabled=false
   mountFsTab=true
   [interop]
   enabled=false
   appendWindowsPath=false
   ```
   With `generateResolvConf=false`, write `/etc/resolv.conf` by hand (`nameserver 1.1.1.1`).
3. **The folders Linux sees**, `/etc/fstab`, in this order (a folder before what lies in it). Make every mount point first (`sudo mkdir -p`):
   WSL skips the mount of a missing one. The `/mnt/d/...` and `/mnt/c/Linux/Auto-research-runs` lines are the old names, which records and
   links still use.
   ```
   C:\Linux\auto-research /mnt/c/Linux/auto-research drvfs rw,noatime,uid=1000,gid=1000 0 0
   C:\Linux\auto-research-data /mnt/c/Linux/auto-research-data drvfs ro,noatime,uid=1000,gid=1000 0 0
   C:\Linux\auto-research-data\runs /mnt/c/Linux/auto-research-data/runs drvfs rw,noatime,uid=1000,gid=1000 0 0
   C:\Linux\auto-research-data\data /mnt/c/Linux/auto-research-data/data drvfs rw,noatime,uid=1000,gid=1000 0 0
   D:\Auto-research\runs /mnt/old-runs drvfs ro,noatime,uid=1000,gid=1000 0 0
   C:\Linux\auto-research-data /mnt/d/Auto-research drvfs ro,noatime,uid=1000,gid=1000 0 0
   C:\Linux\auto-research-data\runs /mnt/d/Auto-research/runs drvfs rw,noatime,uid=1000,gid=1000 0 0
   C:\Linux\auto-research-data\data /mnt/d/Auto-research/data drvfs rw,noatime,uid=1000,gid=1000 0 0
   C:\Linux\auto-research-data\NuScenes /mnt/d/NuScenes drvfs ro,noatime,uid=1000,gid=1000 0 0
   C:\Linux\auto-research-data\runs /mnt/c/Linux/Auto-research-runs drvfs rw,noatime,uid=1000,gid=1000 0 0
   ```
4. **The repository** at `C:\Linux\auto-research`, line endings as stored (`.gitattributes`: LF everywhere):
   ```
   git clone -c core.autocrlf=false -c core.longpaths=true https://github.com/Archimedes79/Auto-research.git C:\Linux\auto-research
   ```
   Set `user.name` and `user.email` in it (those of the earlier commits: `git log -1`). A worktree is made with WSL's git only.
5. **Miniconda and the environment** in WSL (`/home/ml/miniconda3`): `env/README.md` ("A new machine"). Only `gcar` is needed. The
   GaussianCaR clone, its six-header change and the weights: the foundation README above.
6. **The machine file**, from `autoresearch/` (an existing one is edited by hand):
   `python3 -m research machine init --data /mnt/c/Linux/auto-research-data/data --runs /mnt/c/Linux/auto-research-data/runs --python gcar=/home/ml/miniconda3/envs/gcar/bin/python --gpu-slots 2`
7. **Check it:** `python3 -m research tests lane_center`, and `python3 -m research anchor lane_center E477.forkall_s0` (and `_s1`) must print
   `"differ": {}`: the code reproduces the champion's stored scores exactly (2026-12-14, on this layout).
8. **Experiments that were running:** `python3 -m research recover`. A WSL that shuts down kills its trainings (their records keep
   `running`); `recover` resumes them from the last checkpoint. WSL shuts down when no `wsl.exe` session is attached. Keep one attached
   (`wsl -d Ubuntu-22.04 -- sleep infinity` in a hidden window) or run `recover` at logon (`REFERENCE.md`, "After a reboot").
9. **Claude** (settings, hooks, memory): the project's own hook is `.claude/settings.json` (in git; it calls `wsl.exe ... hook.py`, so a Write
   or Edit starts WSL, and only a checkout that Linux sees can be edited). The delete guard of 2026-12-08 is `claude/guard-delete.mjs`: copy
   it to `C:\Users\<user>\.claude\hooks\`, run `node guard-delete.mjs --install` (adds one `PreToolUse` hook; it reads command text only, not
   what a script deletes), restart open chats, and test it with `node guard_test.mjs` (the cases are strings; nothing is run). Not installed
   on 2026-12-14.

## Know
- Never remove a stray folder named `C:` with a Git Bash command or a glob: `C:/` is the whole drive (`CLAUDE.md`, "Pitfalls").
- What `research` starts is fenced by the kernel (Landlock of Linux 6.2 or later: `python3 -m research machine check` shows whether
  this kernel has it; the WSL kernel of 2026-12 does), and scratch is deleted with `research rm` only (`REFERENCE.md`, "Scratch and the fence"). `/tmp` inside
  WSL is never cleaned by the system (no systemd): the temp folders of `research` are, by `research` itself.
- A read of a Windows drive from WSL can fail with `OSError: [Errno 12]` (kernel: page allocation failure); trainings of the lane tracer retry
  the read, `research resume` takes a stopped one up again.
