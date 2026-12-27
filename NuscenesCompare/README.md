# NuscenesCompare

A result on nuScenes under a **published protocol**, run from its authors' own code, beside the numbers the papers report. One protocol so
far: **CGNet's lane-centre graph** (Han et al., ECCV 2024; also the protocol of LaneDiffusion, ICCV 2025): 30 m x 60 m around the car,
GEO / TOPO / JTOPO / APLS / SDA.

The suite owns no measure of its own. The ground truth is built by the protocol's builder and the score is computed by the protocol's
evaluator, both run unchanged from a clone outside this repository at a pinned commit; the suite converts a graph into their format,
keeps their ground truth, and prints the table. Its numbers are diagnostics beside the papers, never a record of an experiment.

## Use

On Linux (or WSL), from the repository root, with the interpreter of the environment `gcar` (`autoresearch/env/`; `check` names the packages it needs):

```
python -m NuscenesCompare check                                             # is everything there? what is missing comes with its command
python -m NuscenesCompare score graphs.json --name "my net" --frame ego:CAM_FRONT     # -> the row, and <store>/results/my net.json (never written over unasked)
python -m NuscenesCompare table "<store>/results/my net.json"               # the row beside the published ones (markdown)
python -m NuscenesCompare published                                         # the published rows alone
python -m NuscenesCompare close holdout.json --why "my test split"          # sample tokens that are refused from now on (a holdout)
python -m NuscenesCompare selftest
```

The same in Python (`import NuscenesCompare`; its docstring is the whole interface):

```python
from NuscenesCompare import Benchmark

bench = Benchmark()                                                # nuScenes and the store from the machine file
result = bench.score(graphs, "my net", frame="ego:CAM_FRONT", note="6 cameras + 5 radars")
print(bench.table([result]))
```

**What is handed in**: per key frame of nuScenes (its sample token) a graph `dict(lines=[...], links=[...])`.

| | |
|---|---|
| `lines` | polylines in metres, each drawn in the direction of travel: arrays `(n, 2)` or lists of `[x, y]` |
| `links` | pairs `(i, j)`: the end of line `i` goes on at the start of line `j`; a fork is two links from one line. May be left out |
| `frame` | the frame the lines are in: `protocol` (the lidar at the LIDAR_TOP key frame), `ego:<CHANNEL>` (the vehicle, rear axle, at that sensor's key frame: `ego:CAM_FRONT` for a network timed by the front camera) or `global` (the map) |
| `axes` | `right-forward` (x to the right, y ahead; the default) or `forward-left` (x ahead, y to the left: nuScenes' vehicle frame) |

A file of graphs is `{sample token: such a dict}` as `.json` or as a pickle (a pickle can run code when it is read: only a file you made).
For example, one frame with a fork, in the vehicle's frame (`--frame ego:CAM_FRONT`):

```json
{"adce54dcf6404d37bd170ffc4c2a7836": {"lines": [[[0, 0], [0, 10]], [[0, 10], [0, 30]], [[0, 10], [8, 28]]], "links": [[0, 1], [0, 2]]}}
```

An empty frame is `{"lines": []}`; a frame that is asked for with `--tokens` and has no graph is an error, not a zero. Without `--tokens` the
frames of the file are scored, and the row says how many key frames their scenes have ("873 of 881 frames"): a network that left out the frames it
failed on shows there. Whatever is wrong with the input is said before the first slow step. A run that is ended before its last frame leaves no
result; the ground truth it built stays in the store.

**What comes back**: the protocol's ten numbers (0 .. 1) as the mean over the scored frames, on how many frames each is defined, the 95 %
interval of the five headline numbers over scenes drawn with replacement, how the scored scenes lie in nuScenes' official split, and
every frame's numbers. `table` prints the headline five in per cent beside the published rows.

**A holdout stays closed.** A sample token on the closed list is refused before anything of it is read, built or scored (the error
`Closed`, exit 2). The list is what `Benchmark(closed=[sample tokens])` (`--closed FILE`) gives for one call, what `<store>/closed.json`
holds, and what the machine's own store holds, also when another `--store` is named: `bench.close(tokens, why)`, `bench.close_scenes(["scene-0103", ...], why)` or
`python -m NuscenesCompare close LIST.json [--scenes] --why "..."` write into it, and nothing takes a token out again. The command writes
into the machine's own list; a `Benchmark` made with another `store` closes tokens for the uses of that store alone. A closed list
that cannot be read stops every run: it is never read as empty. The command line knows a holdout by this list alone, so a problem
closes its holdout from its own tool, which knows its splits (`problems/lane_center/tools/protocol/compare.py` does).

## Setup (once per machine)

Nothing is downloaded by the suite; `check` names what is missing.

| what | where | how |
|---|---|---|
| nuScenes: the tables of `v1.0-trainval` and the four maps of `maps/expansion/` | `<data root>/nuscenes` (`--dataroot`) | `datasets/nuscenes/` |
| the protocol's code | `~/work/cgnet` (`CGNET_KIT`), outside the repository | `git clone https://github.com/XiaoMi/CGNet ~/work/cgnet`, then `git -C ~/work/cgnet checkout 445038dd409b1ba06a4bba3afb6691ec04828881` (19 MB, Apache-2.0) |
| `rtree` and `utm`, which its files import | `~/work/cgnet_deps` (`CGNET_DEPS`), not the environment | `python -m pip install --target ~/work/cgnet_deps --no-deps rtree utm` (2 MB) |

The eight files of the clone that run are compared with pinned sha256 sums before anything of them runs (`cgnet_kit.py`); none is copied
into this repository or changed. No sensor file of nuScenes is read, no GPU is used. A frame takes 2 to 20 s of CPU, nearly all of it
their APLS step, and a minute or more where the patch holds some thousand ground-truth nodes; the protocol's ground truth of a frame is
built once (a minute for the tables and the maps, then 0.03 s a frame) and kept in `<data root>/nuscenes_compare/` (`--store`), which
like nuScenes itself stays on the machine. A kept record is used only while the commit, the patch, the builder's arguments and the
versions of Shapely and the devkit are those it was made with; otherwise, and where a record cannot be read, it is built again.

Without `rtree` the suite can match with a stand-in (`--stand-in`, `rtree_stand_in.py`): the same pairs, exact ties possibly broken
differently. Such a result is marked (`index: stand-in`, `_standin` in the file name) and is not the protocol's number. On 22 frames
both gave the same numbers to four decimals.

## The protocol, as the pinned code runs it

- **Frame and patch**: the lidar frame of the key frame, x right, y ahead; 30 m x 60 m (|x| <= 15, |y| <= 30).
- **Ground truth**: every `lane` and `lane_connector` of the nuScenes map whose polygon meets the patch: its centreline every 0.5 m, cut
  at the patch. Consecutive points are linked; two lanes are joined only where they share a point exactly.
- **Score**, per frame: nodes are keyed in whole decimetres, every edge is filled to a spacing of 0.25 to 0.5 m, and nodes are matched
  one to one within 0.5 m, nearest first. GEO precision / recall = matched / all nodes. TOPO: from every tenth matched pair the nodes
  within 8 m along the direction are matched the same way. JTOPO: the same from the matched pairs whose true node has two links out.
  APLS: path lengths of the undirected graphs. SDA: nodes with two links in or out, matched within 1 m.
- **Dataset number**: the mean of the per-frame numbers, without the frames where a number is undefined.

## What a number says

Read these before a row of the suite is set beside a published one.

- **The published rows** are camera-only networks trained on the 700 official training scenes and scored on all 150 official validation
  scenes (6019 frames). A row on fewer scenes, with other sensors, with other training data or on training scenes is not the same test;
  `table` says on which scenes a row was measured, and marks training scenes.
- **The frame matters.** The protocol's frame is the lidar at the LIDAR_TOP key frame; a network timed by the front camera delivers in
  the vehicle frame at another instant, a metre or more behind. On 22 validation frames the lane ground truth of this repository scores
  GEO 100 / TOPO 100 / SDA 61 when it is handed in as `ego:CAM_FRONT`, and GEO 80 / TOPO 75 / SDA 9 when the same numbers are read as
  the protocol's frame: the lane ahead still matches at 0.5 m, crossing lanes and forks do not.
- **A graph's own vertices count.** GEO precision and recall count nodes: the same line written with a vertex every 0.2 m instead of
  0.5 m scores GEO precision 0.8 with no point wrong (selftest). A graph is scored with the vertices it has; `spacing` is for a
  sensitivity reading, not for tuning.
- **Undefined frames are left out.** A frame whose graph matches nothing has GEO 0 but no TOPO number; a frame without a fork has no
  JTOPO and no SDA, except that an empty graph gets JTOPO 0 there. So the frames behind a mean depend a little on the network; `defined` says how many
  they are.
- **SDA and JTOPO have an artefact in the ground truth.** As the protocol's builder runs here, about half of the nodes its SDA counts as
  a fork or merge are nodes linked to themselves, made where two arc segments of one map lane meet (the devkit repeats that point, the
  builder joins equal points). No delivered graph can have them. The lane ground truth of this repository, which is the same lanes and
  points inside the patch, scores GEO, TOPO, JTOPO and APLS 1.00 against the protocol's, and **SDA 0.61** (873 validation frames;
  `problems/lane_center/PLAN_nuscenes_protocol.md`). Whether the authors' own environment (Shapely 1.8) makes the same nodes is not yet
  checked against a ground-truth file of their pipeline.
- **APLS of a graph against itself is 0.98 to 1.0**, not exactly 1, by their code, and its last decimal digit (1e-16) can change from run to run:
  their code gives the nodes random names, and the order of a sum follows them. Any error inside their APLS step is turned into APLS 0
  by their code, and that 0 is in the mean, as it is in theirs; `apls_errors` counts those frames and the table names them, so a row
  with such frames is read with that count.
- **The environment is not theirs**: their evaluator runs here on a newer Python and newer packages (Python 3.12 instead of 3.8,
  networkx 3 instead of 2.2, Shapely 2 instead of 1.8, rtree 1.4 instead of 1.0). Every result records the versions it ran on. One
  difference would change numbers and is taken out: for a ground truth of 2000 nodes or more their APLS code samples nodes with
  `random.sample` of a set, which Python 3.11 and later refuse, and their code would write APLS 0 for the frame. Their file is handed
  the behaviour of Python 3.8 for that one call (`cgnet_kit.py`); their files stay unchanged. None of the 873 validation frames scored so far is that
  large (the largest ground truth has 1253 nodes).
- **Not checked against their own number**: the authors' trained network was not run here (its weights would have to be downloaded), so that this setup
  gives the 53.2 of their paper for it is expected, not shown. What is shown: their files are the pinned ones, called with their arguments, and hand-counted
  graphs come out as counted (`selftest`).

## Files

| file | what |
|---|---|
| `__init__.py` | the interface: `Benchmark`, `Closed`, `KitMissing`, `PROTOCOLS`, `PUBLISHED` |
| `api.py` | the class `Benchmark`: `check`, `truth`, `score`, `score_against`, `table`, `close`, `close_scenes`; the summary of a set |
| `cli.py` | the command line: one method per command |
| `graphs.py` | the format handed in, and the same graph as the evaluator reads it (cut at the patch, joined at the links) |
| `frames.py` | the poses of key frames from the nuScenes tables; the change of frame |
| `cgnet_kit.py` | the protocol's code: where it is, the pinned commit and file sums, how its evaluator and its ground-truth builder are loaded |
| `rtree_stand_in.py` | the stand-in index for a machine without the package rtree |
| `published.py` | the published rows with their sources; the table |
| `where.py` | the data root of the machine: nuScenes and the store |
| `selftest.py` | the tests: made-up frames only, hand-counted cases through the protocol's evaluator |

A problem's own part is small: which frames it may score, where its outputs are, and how one of its graphs is read
(`problems/lane_center/tools/protocol/compare.py`). A run of an experiment does not import the suite (the snapshot of a run does not
hold this folder).

**Adding a published row**: a line in `published.py` with its source. **Adding a protocol**: a kit module with the functions `api.py` calls on
`cgnet_kit.py`, its rows, and in `api.py` the choice between the kits, which is not there yet: there is one.
