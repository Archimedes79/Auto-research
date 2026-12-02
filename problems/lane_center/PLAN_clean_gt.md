# A clean lane ground truth, step by step (D195)

Status: 2026-12-01. Sections 1 to 5: the findings and the plan as made from scratch scripts on VAL before anything changed. Section 6: what is built
since (D198: G1 and G2, on this branch) and what its checks give. No record, no TEST.

## 1. The ground truths of today

| name | made by | splits / merges | used by |
|---|---|---|---|
| lane GT (l6.2) | the GT tool (`GtGenerator`) from the nuScenes map | at the lane-connector joint | training tables, token labels, the map input |
| parted lane GT | `net/prep/lane_parting.parted` on the lane GT (problem code) | where two branches are 0.5 m apart (D188) | tables of runs with `gt_splits: parting` (E446, stopped) |
| score GT (`graph_gt_val.pkl`) | an old script (tag `v1`; Q-2026-11-28b) | at the joint | the evaluator |
| parted score GT | `lane_parting.write_score_gt` | at the parting points | the evaluator of runs with `score_gt: parting` (E445) |
| training table | `lane_tok_data.TokData` from a lane GT: one node per 2 m cell, links, fitted handle lengths | as its lane GT | every training label |

## 2. What was found

| # | check | result |
|---|---|---|
| F1 | lines: score GT against lane GT, both ways, same direction | nowhere more than 0.5 m apart; parted lines leave the lane GT by more than 0.25 m on 0.5 % of the length, never by 0.4 m |
| F2 | pictures against map and cameras (5 frames) | directions and junction connections fit, except at construction sites: lanes behind barriers and fences (scene 37) |
| F3 | entry / exit against split / merge (**parted** GT, joints of VAL; in the stored GT they are one point, F12) | 18 % of entries and 23 % of exits have two or more branches within 30 m; there the split / merge lies a median 6.6 / 6.2 m from the entry / exit (p90 24 / 27 m), never within 1 m |
| F4 | entry against the map's stop-line areas (layer `stop_line`, all types; areas, not the paint itself) | an area is crossed at 59 % of the entries: its middle a median 1.0 m before the joint, 48 % within 3 m |
| F5 | lanes that begin or end inside the road | 25 starts and 24 ends at different map places (431 / 381 frames, 12 scenes), none with a listed continuation or another lane's end within 1 m; checked one (frame 344): the lane is on the road beside a construction site, the map's connectors end 2.9 m beside it |
| F6 | does the training table redraw the lane GT's lines (every link as its cubic, within 0.5 m)? | no: 1.65 % (joint) / 2.38 % (parted) of the lane length is not redrawn, 68 % of it inside intersections where whole connectors have no link |
| F7 | cause of F6 (1) | one node per 2 m cell: two lanes' events in one cell become one node, the other lane's path ends in none and its link is lost |
| F8 | cause of F6 (2) | `qtargets._groups` merges events of different lanes at the same place (e.g. two lanes leaving the window at one point): one gets the node, the other is lost |
| F9 | F7 and F8 switched off (291 frames, parted GT) | not redrawn 2.33 % -> 1.62 % (events per lane) -> 1.03 % (also events of different lanes apart); length with no link at all 1.19 % -> 0.54 % -> 0.00 %; the rest are links whose cubic is more than 0.5 m off; 4.2 of 189 nodes per frame then sit in an already used cell |
| F10 | paths through intersections with entry and exit inside 48 m (joint table) | 0.2 % of 5652 are not in the training table: the lost links are mostly lanes that leave the window, so they do not explain the champion's losses inside intersections (below) |

| F11 | the rest of F9: handle lengths fitted on a finer grid (13 x 13, 0.05 - 1.25, the head's range; 146 frames, parted GT, both node fixes) | not redrawn within 0.5 m 0.97 % -> 0.27 %, within 0.25 m 6.38 % -> 4.73 %, nothing beyond 1 m |
| F12 | the second GT chat ("High Class", scratch `temp/gt_check_2026-12-01`, map areas of TRAIN and VAL; reported by it, F12 not re-measured here) | stored GT: all 402 forking entries have the split at the same point and all 419 forking exits the merge, so the gap of F3 comes from the parting alone; parted GT: the headings at a node differ by more than 15 degrees at 18 % of the nodes (stored 0 %), one cubic per link with one heading per node is within 0.5 m on 95.1 % (parted) / 94.3 % (stored) of the length |

| F13 | paths through intersections the training table redraws badly (more than a fifth beyond 0.5 m) | joint 0.2 %, parted 2.9 % (2 exits 5.9 %); none beyond 1.0 m: the links are there, the fit is too coarse. The node fixes change nothing; the finer fit grid of F11 brings the parted GT to 0.2 % (2 exits 0.6 %; every 6th frame, 950 paths) |

So G1 is: events of different lanes kept apart (F8), a second node in a cell where needed (F7, open point 2), and the finer fit grid (F11, F13),
with a new table version.

Who does what (agreed 2026-12-01): this branch has G1 and the problem's `qtargets.py`, `lane_tok_data.py`, `lane_parting.py`; the chat "High
Class" owns `GtGenerator/` and the line quality (branch `gt/quality`: lines against the painted markings, flags for lanes through barriers or
cones, the feasibility of G4, every change opt-in with the stored signature unchanged) and takes the parting into the tool (G2, G3) once the
owner has decided the split / entry rule. The road-level chat adds `GtGenerator/road_level.py` on `gt/road-level`. Numbers reported by "High
Class" for that decision (not re-measured here): one cubic per link with one heading per node is within 0.5 m on 94.3 % of the stored GT
(intersections 98.7 %) and 95.1 % of the parted GT (97.7 %).

Beside the GT, the champion on VAL (E445, joint GT paths; scratch): 62 % of the paths through intersections are delivered on the lane (straight 72,
left 36, right 49; entry with 1 / 2 / 3+ exits 74 / 41 / 28); lost: links there but below the threshold 14 %, no link candidate 11 %, candidates
only off the lane 3 %, delivered off the lane 4 %, no kept node at an end 5 %; 33 % of the delivered entry - exit connections are not in the GT.

## 3. What a clean GT must pass (proposed)

1. One source: every line the score uses and every training label comes from one lane GT of the GT tool, made by one code, with one signature.
2. Redraw: the training table redraws its lane GT within 0.5 m everywhere but a named, counted rest (target: under 0.1 % of the length).
3. Splits / merges where the lanes part (D188), in the tool.
4. Entry / exit: one stated rule, checked against the map's stop lines (open, section 5).
5. Dead ends and map gaps: listed per frame and flagged; the lines stay the map's.
6. Each rule has a test with a hand-made map case and a count over all frames.

## 4. Order of work

| step | content | changes | done when |
|---|---|---|---|
| G1 | repair the training table (F7, F8) | problem code (`qtargets`): events of different lanes stay apart; a second node in a cell where the network's one-node-per-cell head allows none is the open point of section 5 | redraw check passes; table version bumped |
| G2 | splits / merges at the parting points move into the GT tool (option, default as today, so the stored GT keeps its signature) | `GtGenerator` | the tool's output equals `lane_parting.parted` bit for bit; new store for the option |
| G3 | entry / exit rule | `GtGenerator` | owner's rule applied and counted |
| G4 | score GT from the tool | evaluator (protected: a decision first) | score GT equals the tool's lines |
| G5 | flags for dead ends and construction sites | `GtGenerator` | listed per frame |
| then | every algorithm step against this GT: pixel maps, nodes, links, read-out | | one report per step |

## 5. Open for the owner

1. Entry / exit against split / merge where a lane forks. Today's options: as D188 (entry at the joint, split where the branches part: two
   points, F3); the split back at the joint (the stored GT: one point, a median 6.6 m before the lanes part, F3); or the entry moved to the parting
   point (one point, past the map's stop area, F4).
2. The node head has one node per 2 m cell. Where two lanes need a node in one cell, either the head gets two, or the nodes move to a free
   neighbouring cell, or the loss is accepted and counted.

## 6. G1 and G2 built (2026-12-01, D198)

- G2, the GT tool: `GtGenerator/lane_parting.py` (public `part_lane`, `part_score_graph`, `load_parted_lane`, `generate_parted_lane`). The point is
  as in D188; new: a branch leaves it in the common direction and is back on its lane within 6 m. After a code review (the first form judged splits by
  the order of the lane pieces and bent short branches): version p4. Store `lane_parted/9ad1d4ce30-p4`: 8414 TRAIN and 873 VAL keyframes, made by
  `python -P -m lane_center.net.prep.lane_parting store`.
- G1, the training table: `net/prep/lane_table.py` r2 (another lane's event moves along its lane to a free cell: window points up to 6 m and one lane
  end on TRAIN, never a split, merge, entry or exit; handle scales on a 13 x 13 grid). Used for the parted GT; `gt_table: refined` gives it to the
  stored GT.
- Score GT: the evaluation reads E445's copy (the parting's first form, bf069d768c99). A copy by p4 lies beside it (`..._p4.pkl`, 39d4d181b2e2; 35 of
  4656 junction points of E445's copy have none within 0.5 m in it); it replaces that file only on the owner's word (D195).

Lane length the training table does not redraw within 0.5 m (within 1 m), links drawn as their cubics:

| | today: stored GT, old table | stored GT, refined table | parted GT, refined table |
|---|---|---|---|
| VAL (873) | 1.65 % (1.12 %) | 0.088 % (0.011 %) | 0.245 % (0.003 %) |
| VAL, frames with nothing missing / worst frame | 61 % / 15.2 % | 88 % / 5.9 % | 89 % / 3.0 % |
| VAL, intersection paths badly redrawn | 0.18 % | 0.09 % | 0.23 % |
| TRAIN (8414) | 2.10 % (1.36 %), every 10th | 0.356 % (0.100 %) | 0.443 % (0.054 %) |
| TRAIN, intersection paths badly redrawn | 1.13 %, every 10th | 1.04 % | 1.12 % |

Against section 3: 1 partly (the score lines are not yet from the tool: G4), 2 not met on TRAIN for either GT (met on VAL by the stored GT with the
refined table), 3 met (the store equals the tool, the same in either piece order, no new bend over 20 degrees at successor joints, the lane GT's
store audit passes; 90 - 92 % of the splits and merges move, the rest stay at the joint, mostly where a branch is too short), 4 unchanged (D188), 5
not built, 6 met. Open point 2 of section 5 is handled by moving the event (about 1020 events stay merged on TRAIN), without a second node in a cell.

## 7. State of 2026-12-02: the evidence that the GT is clean, in one place, and what is open
Asked by the lead chat (D205: the owner is away; the owner's confirmation of the clean GT is what releases the D190 steps under D195). Numbers marked "H" were measured by the chat "High Class" (branch `gt/quality`, scratch `temp/gt_check_2026-12-01/`, report page 2Daq6AUguSan6NS215Nf8D) and are not re-measured here; the others are this chat's, from the tool, the stores and the stored runs. No TEST row is read anywhere.

**Evidence (section 3 of this file, check by check)**

| # | what a clean GT must pass | evidence | state |
|---|---|---|---|
| 1 | one source for labels and score lines | the stored lane GT (l6.2) is reproduced by the tool on 160 of 160 frames (H). The stored score graph `graph_gt_val.pkl` is reproduced bit for bit on all 873 VAL frames by `GtGenerator.score_graphs` (branch `gt/quality`, ba55199d, H; not merged). The parted score copy in use (p2, bf069d768c99) was made by an earlier script, the tool's version is p4 (39d4d181b2e2; 35 of 4656 junction points of p2 have no point within 0.5 m in p4) | partly: the score lines are not yet from the tool for the parted form (G4, section 4); asking the owner (Q-2026-12-02r) |
| 2 | the training table redraws its lane GT within 0.5 m (target under 0.1 % of the length, counted rest) | table of section 6: stored GT with the refined table 0.088 % VAL / 0.356 % TRAIN, parted 0.245 % / 0.443 %; beyond 1 m 0.011 % / 0.100 % (stored), 0.003 % / 0.054 % (parted); what is left is window points (at most 6 m) and one lane end per frame, never a split, merge, entry or exit | met on VAL by the stored GT, not met on TRAIN for either; the rest is counted (Q-2026-12-02r) |
| 3 | splits and merges where the lanes part, in the tool | `GtGenerator/lane_parting.py` p4: the store equals the tool on all 873 VAL and 8414 TRAIN frames, the result is the same in either order of the lane pieces, no successor joint gets a new bend over 20 degrees, the lane GT's store audit passes; the lines stay within 0.5 m of the lane graph on all but 0.014 % (VAL, max 0.56 m) / 0.073 % (TRAIN, max 0.67 m) of their length; VAL: 2086 of 2322 splits and 2445 of 2656 merges move, the rest stay at the joint (branch too short 324, stub 104, never parting within 30 m 16, map gap 3) | met |
| 4 | one stated entry rule | D188: entry and exit at the map's joint, split where the branches part; H: in the stored GT all 402 forking entries have the split at the same point and all 419 forking exits the merge, so the gap the owner saw is the parting alone; one cubic per link within 0.5 m: stored 94.3 % (intersections 98.7), parted 95.1 (97.7), headings at a node over 15 degrees apart at 18 % of the parted nodes (stored 0) | open: which rule is the GT of record (Q-2026-12-02s) |
| 5 | dead ends, construction sites, map gaps listed and flagged | F5: 25 starts and 24 ends inside the road at different map places (431 / 381 frames, 12 scenes); H: construction sites are wrong in the map's lines, barriers or cones lie on lanes on 0.23 % (TRAIN) / 0.10 % (VAL) of the lane length; nothing is flagged yet (G5 not built) | open (Q-2026-12-02r) |
| 6 | each rule has a test and a count over all frames | `test_lane_parting`, `test_lane_table`, `GtGenerator/lane_parting_selftest` (the GT selftest: 39 cases ok on the branch rebased on main), counts over all VAL and TRAIN frames in section 6; code review of the parting and the table by ar-critic ("fix first", fixed in 9c1704dc, not reviewed a second time); the card critic of E452 / E453 read the checks | met; one review round |

**Further evidence**
- The lines are centred between the map's own markings (median 0.09 m, H). The map's lines and the painted markings differ by a median 0.15 m (H, accepted). The ground-plane ("tilt") test (H): the offset is not a road tilt but a fixed car-frame offset per vehicle (paint left of the map: Boston about 0.20 m, one-north about 0.08 m; s(+T) - s(-T) -0.40 / -0.15 m, 86 - 93 % of the stretches the same sign). A first smooth shift field was rejected by ar-critic (the same line driven both ways differs by 0.27 m: a car-frame term in the pose or calibration; the held-out test was an interpolation; the gain on vehicles weak). No shift is applied to any GT.
- The evaluator after this chat's edits of the token cache code (hash e731a6ff80e4) moves no number: E451 re-measured the champion on the parted and the stored score GT, all 43 numbers per run equal E445's.
- Pictures: `temp/p0_gt_2026-12-01/gtv3_vergleich.png`, `gtv3_schlechteste.png`, `gtv3_ganz.png` (stored against refined GT, the worst frames, whole frames) and `temp/p0_gt_2026-12-01/sys_page/e452_pairs.png` (the score GT beside two arms' output at junctions).
- What the GT does to training (E452, stored B', both with the refined table, VAL, 2 seeds): the parted splits make the fork nodes right (split nodes within 3 m 0.19 -> 0.36, junction F1 0.115 -> 0.244) but lose lane length around forks (topo F1 -0.022, CUT, lanes found -0.043); the loss is the network's, not the score copy's (the same against the stored GT and against p4); part of it is the frozen B' (E453 tests that, prepared).

**What is still open (the short list)**
1. The split / entry rule of the GT of record (check 4): Q-2026-12-02s.
2. The paint registration (a fixed car-frame offset of 0.08 - 0.20 m per vehicle): Q-2026-12-02p.
3. The score copy (p2 or p4), the TRAIN redraw rest, the flags for construction sites and dead ends (checks 1, 2, 5): Q-2026-12-02r.
4. The road-level GT (`gt/road-level`, r2) is the road chat's and is not part of this list.
5. Nodes inside intersections (the champion has none: `qtargets.node_table` suppresses them) is a question about the network's labels, not about the GT's lines; the owner has not decided it.
