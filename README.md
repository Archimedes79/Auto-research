# Auto-research

A research system in which AI agents plan and run experiments on perception problems, and code decides what counts as a result. The method
is problem-independent.

| folder | what it is |
|---|---|
| [`autoresearch/`](autoresearch/README.md) | the system: experiments, runs and verdicts (`research/`), the training and evaluation engines, reports, the method, agent roles, templates |
| [`GtGenerator/`](GtGenerator/README.md) | the nuScenes ground-truth generator: BEV ground truth (map layers, objects, velocity) and the lane graph, versioned by signature |
| [`NuscenesCompare/`](NuscenesCompare/README.md) | a result on nuScenes under a published protocol, run from its authors' own code, beside the numbers the papers report (so far: CGNet's lane-centre graph); diagnostics, never a record |
| [`H5AutoGt/`](H5AutoGt/README.md) | lane ground truth from centre-line HDF5 files, in the form of the nuScenes lane graphs |
| [`datasets/nuscenes/`](datasets/nuscenes/README.md) | the nuScenes dataset: description, manifest (raw data by hashes), download / check / link tools |
| [`problems/`](problems/README.md) | one folder per research problem: `lane_center` (Spurmitte), `bev_fusion`, and the reference problem `toy` |
| [`champions/`](champions/README.md) | the facts of each problem's best network and its comparison networks |

Git holds code and text. Data and run outputs are where the machine file `~/.research/machine.json` says (on this PC
`C:\Linux\auto-research-data\data` and `runs`, [`autoresearch/env/REBUILD.md`](autoresearch/env/REBUILD.md)). Scratch is not in the checkout:
an experiment's lies in the run root (`_scratch/E<n>/`) and is deleted by `research` (`autoresearch/README.md`, "Where work writes"); the
old `temp/` is retired. The system before the restructure of 2026-11-27, with its experiments and records, is the git tag `v1`.

**Reproduce the lane result from nuScenes alone** (scripts only, no data or weights in git), with a quick check on nuScenes mini:
[`problems/lane_center/reproduce/`](problems/lane_center/reproduce/README.md).

## Start here
- The system, how it is used, its hard rules: [`autoresearch/README.md`](autoresearch/README.md); every command, file and extension
  in detail: [`autoresearch/REFERENCE.md`](autoresearch/REFERENCE.md).
- A problem: its `README.md` first. Rules for agents in this checkout: [`CLAUDE.md`](CLAUDE.md).

## A fresh checkout
`git clone` gives the code and the text records. A machine needs:
- WSL2 Ubuntu (or Linux) with the conda environment `gcar` (torch 2.8; its recipe: [`autoresearch/env/`](autoresearch/env/README.md)), and the
  data ([`datasets/nuscenes/`](datasets/nuscenes/README.md));
- a git identity in the checkout the research system commits in (`git config user.name` / `user.email`, readable by WSL's git);
- a machine file, from `autoresearch/`:
  `python3 -m research machine init --data <dir> --runs <dir> --python gcar=<interpreter> --gpu-slots 2`, then
  `python3 -m research machine check` (what is missing);
- the agent roles, from the top: `python3 autoresearch/agents/install.py` (copies them into `.claude/agents/`).

The edit hook (`.claude/settings.json`) calls `wsl.exe`: on a machine without Windows it guards nothing.
