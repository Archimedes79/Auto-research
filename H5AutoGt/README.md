# H5AutoGt: lane ground truth from centre-line HDF5 files

Converts a file of lane centre lines into the lane graphs of the nuScenes ground truth
([`GtGenerator/AGENTS.md`](../GtGenerator/AGENTS.md), section 3b; rig `lane_center`): one graph per frame, read by the same loader and turned
into training targets by the same functions.

## Setup
The conda environment `gcar` ([`autoresearch/env/`](../autoresearch/env/README.md)) plus `h5py`, which it does not include:

```bash
conda activate gcar && pip install h5py
```

## Use
From the repository root, in WSL:

```bash
python -m H5AutoGt info drive.h5                                  # tables, frames, labelled area
python -m H5AutoGt convert drive.h5 --y right --pictures          # every frame -> drive_autogt/, five of them drawn
python -m H5AutoGt convert drive.h5 --y right --out DIR --frames 10 20 --pictures 10
python -m H5AutoGt selftest
```

**`--y`** is the side the file's +y axis points to. The file does not say, and the wrong value mirrors everything: look at a picture first
(with right-hand traffic the car's own lane runs forward and oncoming lanes are on its left).

In Python:

```python
from H5AutoGt import Recording
graph = Recording("drive.h5", y="right").graph(100)               # the dict GtGenerator.load_lane gives
GtGenerator.load_lane("drive-000100", data="drive_autogt")        # or read a converted store
```

## Input
2D datasets whose attribute `columns` names the columns (`"a; b; c"`); `reader.py` is the only module that knows this layout.

| table | columns used | meaning |
|---|---|---|
| `data` | `frame_idx; line_idx` | which lines a frame has |
| `keypoints` | `line_idx; x; y` | points in driving direction, metres, x forward, car at the origin |
| `connections` | `frame_idx; line_idx_a; point_idx_a; line_idx_b; point_idx_b` | the two points are the same place |
| `roi` (optional, one row) | `x_min; x_max; y_min; y_max` | the labelled area |

Two lines are joined **only** where `connections` says so. Points are resampled every 0.5 m. A connection to a point that does not exist or
of points more than 1.5 m apart is left out, as is a line without points; `convert` counts them and prints a WARNING
(`graph["params"]["skipped"]`). A frame whose lines have no points at all is refused: the file is then laid out differently.

## Output
`<out>/lane/<lane signature>/<file>-<frame>.pkl.gz` (the layout of GtGenerator's stores), `<out>/index.json` (source file, `--y`, tokens),
`<out>/pictures/`. One folder holds one file and one `--y`; a later run adds or replaces frames. It refuses to write into the project's own
ground truth store. Converted graphs carry `signature` `h5autogt-1`.

## For training: what matches and what does not
The keys are those of the nuScenes graphs, and every target function of the lane_center loader runs on them. Measured once (2026-12-31) on
150 stored nuScenes graphs, reduced to what such a file holds, converted back and compared:

| | result |
|---|---|
| lanes, pieces, splits, merges | recovered: all splits and merges found, none extra |
| entries (`stop`) / exits / intersections | **guessed** from the lines, the project's "outline" definition (`GtGenerator.outline_lane`). Against the map definition about 1 in 4 is found, about 4 in 10 are right. To train on both, take the same definition for the nuScenes frames (`gt_intersections: outline`, which only the one-run training has) or leave these losses out |
| neighbours (`left` / `right` / `opposite`), roads | about 9 in 10 neighbour relations found, about 4 in 10 are **extra** (turn lanes in junctions the guess does not fully cover); about 2 in 3 roads keep the same members |
| painted lines, road surface | **absent**: their targets come out all zero, so a training must leave these losses out (`graph["params"]["unlabelled"]`) |
| outside the labelled area | **unknown, not empty**: the targets show nothing there, so a training must leave the loss out outside `graph["params"]["labelled"]` (x0, x1, y0, y1 in the lane frame) |
| `tier` / `vis` / `occ` | absent (consumers read them as tier 0, visible) |

Nothing in the training code reads `unlabelled` or `labelled` yet.

- **Wiring into a training** is not part of this tool. The file has ground truth only, the lane_center loader reads camera features by
  nuScenes token, and it has no option to read another graph store.
- **Speed** (one CPU core): converting takes about 40 ms a frame; loading a converted graph and building its targets about 20 ms, against
  about 38 ms for a nuScenes graph (which has painted lines to draw). The loader also needs the handle scales (about 50 ms a frame), which it
  caches in a file for nuScenes frames only: converted frames would be fitted on every load until that cache covers them.

## Parts
`reader.py` the file layout · `graph.py` lines of a frame -> lane graph · `store.py` a file -> a folder of graphs · `picture.py` · `cli.py` ·
`selftest.py`. `graph.py` uses three functions below GtGenerator's public interface (`lane_graph.build_map_graph`, `lane_graph.crop`,
`road_graph.build_road_graph`), so that converted graphs are built by the same code as the nuScenes ones: run the selftest after a change of
GtGenerator.
