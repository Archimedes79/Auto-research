# HANDOVER - lane_center (rewritten, not appended; at most 3 KB; kept by the master chat)

**State 2026-12-22.** Champion `champions/lane_center/E477.forkall/` (D231): VAL topo F1 0.784 / 0.781, junction F1
0.515 / 0.524, 21.2 ms. Base v2 (D228, `E479.a`): 0.802 / 0.802, 0.549 / 0.554, 13.3 ms replayed (E488). The tracer's graph
(a diagnostic): about 0.84 / 0.65, 41 ms replayed.

**Who holds what.** One chat per path: its state is in its PLAN file and experiments, its questions are asked there. This file
and the owner's questions: the master chat ("Auto Research Spurmitte Masterchat").
| path | chat | where | now |
|---|---|---|---|
| bottom-up lanes | "Bottom up lane center graph generation" | `lane/open-ends` | E493 judged: steprule TIE, nodestep's junction F1 collapsed (both seeds); E495, E497 closed; E490: open-end cut |
| top-down tracer | "Bottom up top down lane center graph generation" | `lane/top-down`, `lane/tracer-iii` | E492 closed (tok2 TIE, land2 LOST); land2's switch goes after E494; E494 checked |
| road level, map | "Bottom up lane center graph and road graph generation" | `lane/true-road-tokens` | E496 runs |
| nuScenes protocols | "Plan a nuScenes protocol comparison" | `lane/nuscenes-protocol` | tests, then merge and push |

**GPU order (D235, D238: back to back; the chat whose run ends tells the next).** E496 released 12-22, 10:40
(the owner: "Starten"): smokes, then seed 0 (pilot rules). Then the master releases E494; then the quiet test block (`lane/nuscenes-protocol`, 2 h).

**Open with the owner.**
- E493's next step (the card names none)?
- Champion: base v2 with E490's cut (0.802, junction F1 0.598 / 0.604); a record's time replayed (E488)?
- The tracer's graph as a run's prediction (protected `evaluation/adapter.py`; the tracer chat prepares it).
- `problem.json` (protected): 13 test modules in neither test list (Q-2026-12-02u), `test_road_truth` at E496's merge.
- `DECISIONS.md`, Open: three TEST-touch records (a `TEST_LOG.md` row?); six overtaken questions to close.
- `.private_patterns`: the whole list? `temp/from_old_checkout/`: its place.

**Know.**
- VAL: 22 scenes; 669 of 873 frames lie within 10 m of a TRAIN frame. A junction F1 difference below about 0.03 is in the
  scene noise alone.
- One training on the GPU at a time; 15.5 GB RAM. Beside a training, without asking: one light job at a time over all chats
  (at most 3 GB RAM, 0 loader workers, 4 GB GPU, 15 min; start at 7 GB MemAvailable, stop below 4). Heavier jobs ask the master
  chat. Keep a WSL session attached and the PC awake (it sleeps after 15 min with no chat working). Times compare only between quiet runs. TEST is not touched.
- A run starts from its branch after the fast tests, its changed tests and the anchor. The mutants of `test_jlive_train`
  (1.5 - 2 h, by hand), `--all` and the merge follow its verdict, in a quiet window.
- Scratch: `research rm` only (D233); `git worktree` only with WSL git. `main` pushed up to 2026-12-19, the tags since not.
- Older text: `git show ff8d0396:problems/lane_center/HANDOVER.md`.
