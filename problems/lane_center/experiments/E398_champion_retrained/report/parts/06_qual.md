# 6. Qualitative results: good cases and issues

**Rule for the examples.** The scenes with the best, the median and the worst topo F1 of the retrained run of seed 0 among the {{n_scenes}}
VAL scenes, each at its middle frame; no other choice was made. Seed 0 equals the champion bit for bit, so these are also the champion's
pictures. They are drawn from the stored predictions by `pictures.py` (chapter B), the graph exactly as scored: true lanes grey, the own
lane on a yellow band, delivered lines green up to 1 m from the truth, orange up to 2 m, red beyond, true lanes with nothing delivered within
2 m blue, arrows for the direction of travel.

![Best scene ({{best_scene}}, topo F1 {{best_topo}}), frame {{best_frame}}: two straight lanes are followed over almost the whole window. Look at the upper left, where a lane that leaves the left one is missed (blue), and at the small gaps of the own lane.](media/best.png)

![Median scene ({{median_scene}}, topo F1 {{median_topo}}), frame {{median_frame}}: both lanes of a curve are found in the right direction. Look at the hooks and side steps along the lines.](media/median.png)

![Worst scene ({{worst_scene}}, topo F1 {{worst_topo}}), frame {{worst_frame}}: a large junction. The straight approaches are followed, most turning connectors are missing (blue), and loose pieces appear near the edge of the window.](media/worst.png)

**How often it happens** (all of VAL, seed 0 / seed 1):

- **Missed lanes:** the share of lanes found is {{r0_found}} / {{r1_found}}.
- **Junctions:** precision {{r0_juncp}} / {{r1_juncp}} at recall {{r0_juncr}} / {{r1_juncr}}: most delivered junctions have no partner in the ground truth.
- **Rough geometry:** {{r0_vert}} / {{r1_vert}} vertices per 100 m after Douglas-Peucker; the goal is at most 14.3 (rule R3 of `DESIGN.md`
  notes that the budget has not been checked on this basis for this system).
- **False and double length:** false {{r0_false}} / {{r1_false}} of the delivered length, duplicates {{r0_dup}} / {{r1_dup}}.

## Where the zig-zag comes from

Every node of the delivered graph is the centre of its 2 m cell plus an offset the node head B' has learned, at most 1 m along each axis.
The token head then joins nodes; it never moves them.

![Left: one stretch of the worst scene. Dark green: nodes in a cell the true lane crosses, drawn as an offset from the cell centre (cross); the open circle is the position the head was trained to give. Red: nodes in a cell the lane does not cross. Right: the offset predicted against the offset required, median per bin; on the dotted line the head would be right.](media/mechanism.png)

1. **The offsets are too short.** The head moves a node only part of the way from the cell centre to the lane: over the delivered nodes the
   slope of predicted against required offset is 0.55; where 0.87 m are needed it gives 0.50 m. Neighbouring cells need different
   offsets, so neighbouring nodes end up on different sides: the change of the required offset along a link explains 54.6 % of the variance of
   the sideways steps. On lanes along the grid the median distance of a node is 0.28 / 0.21 m, on diagonal lanes 0.44 to 0.51 m.
2. **Nodes in the wrong cell.** 20.3 % of the delivered nodes lie in a cell the true lane does not cross; they cannot reach it (median
   1.19 m off). 22.3 % of the links hold such a node, and they make 52.5 % of the steps over 0.5 m.
3. **Where it was made.** The offset slope of the confident nodes is 0.69 for the plain head B, 0.59 for B' as stage 1 saw it and 0.58 after
   stage 2: the weakness is older than the token head, and the head B' with the soft Matrix-NMS layer is worse in it than the plain head.

Table: What perfect node positions would give on VAL, seed 0 (the ground truth is used, so this is a ceiling and not a method).

| node positions | F1 at 0.5 m | F1 at 1 m | topo F1 | lanes found | vertices per 100 m |
|---|---|---|---|---|---|
| **as delivered** | **0.6448** | **0.8459** | **0.6682** | **0.7232** | **23.81** |
| exact offsets where the lane crosses the cell | 0.7578 | 0.8728 | 0.6870 | 0.7682 | 24.29 |
| every node moved onto its nearest lane | 0.8282 | 0.9048 | 0.7105 | 0.8106 | 21.70 |

## Skip links: forks that are not there

The head picks, per node, a successor among near nodes and, separately, one among far nodes. Often both fire on the same lane: the far link
jumps ahead to a node the near chain reaches anyway. The result is a fork that does not exist, a second line beside the first and a broken
polyline.

![Two such links in the median frame: the delivered lines green with their nodes as dots, the redundant links in magenta.](media/forks.png)

59.5 % of all forks hold such a link (seed 1: 59.9 %). They are 3.6 % of the links, 73.1 % of them long-class, with a median length of 13.1 m
and a median probability of 0.36 against 0.59 for the chain they repeat.

Table: The same stored predictions with those links removed at the read-out, VAL. This is a rule step, which rule R1 forbids in the system, and it was chosen after seeing these results: it measures what a learned remedy could gain, it is not a result of the system.

| | topo F1 | junction F1 | junction precision | duplicates | F1 at 1 m | lanes found | vertices per 100 m |
|---|---|---|---|---|---|---|---|
| seed 0 as delivered | 0.6682 | 0.2538 | 0.1579 | 0.0628 | 0.8459 | 0.7232 | 23.81 |
| **seed 0 without skip links** | **0.6910** | **0.2966** | **0.2046** | **0.0196** | 0.8416 | 0.7138 | 22.44 |
| seed 1 as delivered | 0.6813 | 0.2481 | 0.1539 | 0.0646 | 0.8476 | 0.7214 | 24.12 |
| **seed 1 without skip links** | **0.7067** | **0.2858** | **0.1974** | **0.0217** | 0.8435 | 0.7133 | 22.61 |

For comparison, the earlier system E324 s reaches a topo F1 of 0.6912 / 0.6948 with its rule steps. Junction recall falls with the removal
(0.6467 to 0.5390 on seed 0): some true branches go with the false ones.

**Fragments.** A frame holds 54.4 delivered polylines against 24.0 in the ground truth (median 6.8 m against 18.9 m). The two ends of every
polyline alone make 16.1 vertices per 100 m, more than the budget of 14.3; without the skip links it would be 13.9.

## Where true lanes are lost

Table: Every ground-truth point (one per metre) in one class; found = a delivered line within 1.5 m. Champion, seed 0.

| part of the lanes | found | no node proposed by B' | node proposed, head says none | nodes kept but not joined | found within 1 m |
|---|---|---|---|---|---|
| **VAL, all** | **89.8 %** | **3.7 %** | **5.6 %** | **0.9 %** | **83.2 %** |
| VAL, outside intersections | 94.8 % | 1.4 % | 3.1 % | 0.7 % | 89.8 % |
| VAL, inside intersections | 83.3 % | 6.6 % | 9.0 % | 1.1 % | 74.5 % |
| VAL, beyond 40 m | 86.0 % | 4.0 % | 7.8 % | 2.1 % | 76.7 % |
| TRAIN sample, all | 92.8 % | 2.4 % | 4.1 % | 0.7 % | 88.6 % |

The wiring loses little. Nearly all losses are places where B' has no confident node (9.6 % of all points are lost with none within 1.5 m):
the head calls weak candidates `none`. Intersections and the far range lose most, and VAL loses more than TRAIN.
