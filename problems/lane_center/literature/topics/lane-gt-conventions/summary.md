# Ground-truth conventions for lane centre lines and intersections

Research of 2026-11-27. Question: where does lane ground truth converge, how do the datasets define centre lines, splits, merges and
intersections, and what code helps to get intersection entry / exit points when only a lane graph is at hand.

Status of each fact: **checked** = a web-fetch agent read the page; **code** = read in this repository's code; **digest** = from a search
result summary, page not opened; **memory** = general knowledge, no page read. No second agent has re-checked these notes.

## Short answer (our judgement from the facts below)

Lane ground truth converges to a directed graph of lane segments: ordered 3D centre line plus successors, increasingly with boundaries,
line types and a per-segment intersection flag. None of the pages read stores intersection entry or exit points as objects on a lane; they
follow from the flag or from lane connectors. Where segments are cut differs or is not stated, so point positions are not comparable across
datasets without a common rule.

## Datasets and map formats

| source | centre line | connectivity | intersection mark | where a segment is cut | status |
|---|---|---|---|---|---|
| Argoverse 2 | not stored: inferred from the left / right 3D boundaries (`get_lane_segment_centerline`); polylines quantised to 1 cm | `successors`, `predecessors`, left / right neighbour ids | `is_intersection` per lane segment | not stated on the pages read | checked [1] [2] [3] |
| OpenLane-V2, centre-line format | stored 3D points, count not fixed; how they were made is not stated | adjacency matrix `topology_lclc` | none | not stated | checked [4] |
| OpenLane-V2, lane-segment format ("Map Element Bucket") | stored 3D centre line and left / right lane lines | adjacency matrix `topology_lsls` | `is_intersection_or_connector` per segment | not stated | checked [4] |
| Waymo Open | stored `LaneCenter.polyline` (x, y, z in metres) | `entry_lanes` / `exit_lanes` (= predecessor / successor lanes), left / right neighbours | no flag or polygon (only a comment that lane centres in intersections have no boundaries) | not stated | checked [5] |
| nuPlan | layer `BASELINE_PATHS`; geometry not defined in the file read | layers `LANE`, `LANE_CONNECTOR` | layer `INTERSECTION` | not stated | checked [6] (type definitions only) |
| nuScenes | arc-line paths per `lane` and `lane_connector` | incoming / outgoing lists | `road_segment.is_intersection` (our generator reads it) | map pieces: lanes and connectors | paths checked [7] (about 71 % of the file read); intersection flag: code (`GtGenerator/lane_graph.py`) |
| Lanelet2 (format) | optional; computed by the library from the boundaries when absent | adjacent lanelets share end points | not mentioned on the page read | a lanelet is a section along which the traffic rules do not change | checked [8] |

Stop lines exist as separate area objects in some maps (nuScenes layer `stop_line`: code, `GtGenerator/layers.py`; nuPlan
`stop_polygons`: digest). They are not entry points on a lane.

Image lane-marking sets (TuSimple, CULane, OpenLane V1) label painted lines, not centre lines: memory.

## Our own rule on nuScenes (code)

`GtGenerator/lane_graph.py`: entry ("stop") = end of a lane whose successor connector lies inside an intersection (at least a share of its
points in a road segment flagged `is_intersection`); exit = the mirror; split / merge / start / end from the connectivity.

## Papers

- SeqGrowGraph [9] (checked): centre lines as quadratic Bezier curves in a directed graph, split at junctions (forks and merges included);
  says the original nuScenes division follows map rules and often lacks visual features; re-splitting at fixed lengths raised its metrics.
- LaneSegNet [10] (checked in part, the rest through a model summary): lane segment = centre line plus boundaries, 10 points per line,
  adjacency only for direct followers.
- TopoMaskV3 [11] (checked in part): rebuilt the OpenLane-V2 ground-truth pipeline from the raw Argoverse 2 maps.

## Methods and code for intersections without labels (digest: search results only, nothing opened or tried)

- Intersection candidates from a skeletonised road centre line, checked by the number of outgoing branches [12].
- Topology reasoning over ordered lane crossings [13], code: https://github.com/ybarancan/TopologicalLaneGraph
- Lane network graph inferred from onboard data, intersection paths fitted by a heuristic [14], code:
  https://github.com/tier4/road_lane_network_graph_open
- CenterLineDet [15]: detects centre-line graphs with a transformer; needs labels.

## Not read / open

- nuScenes map tutorial: unreadable for the fetch tool.
- nuPlan geometry of baseline paths, lane connectors and intersections.
- Split rules of Argoverse 2, OpenLane-V2, Waymo (not on the pages read; the dataset papers were not searched for them).
- OpenLane-V2: how its centre lines were annotated or derived.

## Sources

1. https://argoverse.github.io/user-guide/api/hd_maps.html
2. https://raw.githubusercontent.com/argoverse/av2-api/main/src/av2/map/map_api.py
3. https://raw.githubusercontent.com/argoverse/av2-api/main/src/av2/map/lane_segment.py
4. https://raw.githubusercontent.com/OpenDriveLab/OpenLane-V2/master/data/README.md
5. https://raw.githubusercontent.com/waymo-research/waymo-open-dataset/master/src/waymo_open_dataset/protos/map.proto
6. https://raw.githubusercontent.com/motional/nuplan-devkit/master/nuplan/common/maps/maps_datatypes.py
7. https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/map_expansion/map_api.py
8. https://raw.githubusercontent.com/fzi-forschungszentrum-informatik/Lanelet2/master/lanelet2_core/doc/LaneletPrimitives.md
9. https://arxiv.org/abs/2507.04822
10. https://arxiv.org/html/2312.16108
11. https://arxiv.org/html/2603.01558
12. https://arxiv.org/pdf/2505.00512
13. https://arxiv.org/pdf/2112.10155
14. https://arxiv.org/pdf/2107.01784
15. https://arxiv.org/pdf/2209.07734
