# reproduce - the lane champion from nuScenes and this repository

Git holds no data and no weights. This page rebuilds both, from nuScenes (your own download), the public GaussianCaR foundation and the
code here, and trains the champion's recipe again (`champions/lane_center/E503.memory`, VAL topo F1 0.828 / 0.825 for seeds 0 / 1;
its weights were trained by E499.carried).

**Expect numbers close to these, not equal.** The features are extracted again and the rasteriser is not deterministic
(`../net/prep/foundation/README.md`). The download steps and the full training from scratch have not been run; see "What was checked".

**Licence.** nuScenes is for non-commercial use under its own terms of use. Download it with your own account and pass none of it on, raw or
processed (features, ground truth, predictions).

## What it needs
Linux or WSL2, an NVIDIA GPU with 10 GB free (RTX 3060 12 GB: about 4 hours of training per seed), Miniconda, and disk for nuScenes plus
about 40 GB of features and token caches.

| file here | what |
|---|---|
| `mini.sh` | the whole chain on nuScenes mini, 300 training steps: does everything run? The score means nothing |
| `make_inputs.py` | the small inputs no other step writes: score ground truth, scene numbers, the VAL rows, feature statistics, a stub lane head |
| `mini_inputs.py` | the features and those inputs for mini (called by `mini.sh`) |

## 1. Set up (once)
1. The repository, with line endings as stored (they are part of the ground truth's signature):
   `git clone -c core.autocrlf=false https://github.com/Archimedes79/Auto-research.git`
2. The environment `gcar`: `../../../autoresearch/env/README.md` ("A new machine").
3. The foundation: clone `https://github.com/santimontiel/gaussiancar` at commit `c0e748b9e95a6a6062579ddebdcd1c1e79500c2e`, build its
   rasteriser with `bash ../net/prep/foundation/build_rasteriser.sh <clone>` (in `gcar`), and download `nuscenes_map.ckpt` (1.13 GB, the
   address and sha256 are in `../net/prep/foundation/README.md`).
4. nuScenes from nuscenes.org: for the quick check `v1.0-mini`; for the champion `v1.0-trainval` (tables, map expansion v1.3, cameras and
   radar of the parts that hold the frames of `../data/splits.json`). Tools that download and check the archives:
   `../../../datasets/nuscenes/README.md`.

## 2. The quick check on mini
From the repository root:
```
bash problems/lane_center/reproduce/mini.sh <nuScenes mini> <new work folder> <gaussiancar clone> <nuscenes_map.ckpt>
```
Everything it makes lies in the work folder, a scratch clone of the repository included (the research system commits and tags there). It ends
with "every step ran".

## 3. The champion
`<data>` and `<runs>` are two folders of your choice. From `autoresearch/`, in `gcar`:

```
python3 -m research machine init --data <data> --runs <runs> --python gcar=$HOME/miniconda3/envs/gcar/bin/python --gpu-slots 1
python3 -m research machine check
ln -s <nuScenes trainval> <data>/nuscenes
export GCAR_REPO=<clone> GCAR_WEIGHTS=<nuscenes_map.ckpt>
```

Lane ground truth (from the repository root), then the features (30 GB, about 0.4 s a frame for 10,120 frames):
```
python -m GtGenerator generate-lane <data>/nuscenes --rig lane_center --set full --workers 4
cd autoresearch
python3 -m research py lane_center -m lane_center.net.prep.foundation.gcar_features --out <data>/lane_center/b123/feats
```

The other inputs, then the token cache of both seeds (`--K 512` is required, the default is another size):
```
python3 -m research py lane_center -m lane_center.reproduce.make_inputs
for s in 0 1; do for split in train val; do
  python3 -m research py lane_center -m lane_center.net.prep.lane_tokcache build --run runs/e292_a_s$s --split $split --K 512
done; done
```

The carried state of every frame (the champion's memory; about 7.4 GB, on the CPU):
```
python3 -m research py lane_center -m lane_center.net.prep.carried build
```

The experiment. The recorded runs are already in git, so make a new one:
```
python3 -m research new lane_center repro "the champion's recipe, trained again"
```
Put this card into the new folder's `experiment.md` (keep the id the command gave):
```json card
{
 "id": "E<n>",
 "title": "the champion's recipe, trained again",
 "question": "does the champion's recipe give the champion's scores on this machine?",
 "hypothesis": "topo F1 within 0.01 of 0.828 / 0.825",
 "kind": "measure",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {"champ": {"set": {}}}
}
```
```
python3 -m research check lane_center E<n>
python3 -m research start lane_center E<n>
python3 -m research status lane_center E<n>
```
`research start` commits and tags the run's code. Each run writes its `result.json`; compare its numbers with
`champions/lane_center/E503.memory/network.json`. `base.json` holds the champion's recipe on the day this page was written; after a later
adoption check out the commit that adopted E503.memory (`git log --grep "adopt E503.memory"`).

## The stub lane head
The champion trains its lane head inside the run. The token cache and the prediction step still open a lane head B' under
`<runs>/lane_center/e292_a_s<seed>/model.pt`: the cache for the order of its frames, the prediction for the architecture, whose weights it
replaces with the run's own. `make_inputs.py` writes an untrained one where none exists.

## What was checked (2026-12-14, RTX 3060)
- `make_inputs.py --check` on the PC of the results: graph ground truth (train and val), scene numbers, VAL rows and feature statistics
  equal the stored files.
- `mini.sh` on the same PC: every step ran (features, ground truth, token cache, 300 training steps, prediction, score); topo F1 0.27 on
  the repeated mini_val frames, a number without meaning.
- Not run: the downloads, the environment on a second machine, the full training from scratch. Section 3 is put together from the code and
  its parts: `make_inputs.py` was only compared, not used for a full training. The page was moved to E503.memory on 2026-12-26 by reading alone.
