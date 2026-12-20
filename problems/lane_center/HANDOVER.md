# HANDOVER - lane_center (rewritten, not appended; at most 3 KB; kept by the master chat)

**State 2026-12-20, evening.** Champion `champions/lane_center/E477.forkall/` (D231): VAL topo F1 0.784 / 0.781, junction F1
0.515 / 0.524, 21.2 ms. Base v2 (D228; `E479.a`; no champion): 0.802 / 0.802, 0.549 / 0.554, 13.3 ms replayed (E488).
The tracer's graph (a diagnostic): about 0.84 / 0.65, 41 ms replayed.

**Who holds what.** One chat per technical path; its state is its PLAN file and its experiments, and its technical questions are
asked there. This file and the owner-level questions are the master chat's ("Auto Research Spurmitte Masterchat").
| path | chat | where | now |
|---|---|---|---|
| bottom-up lane graph: nodes, tokens, close-token step, open ends, missed junctions | "Bottom up lane center graph generation"; E490 / E491: "Experiment III" | `lane/open-ends`, `lane/learned-nms` (E485) | merge probe; E490 judged on the branch: the open-end cut, junction F1 +0.04 - 0.05 at equal topo F1; E493 being written; E491 shelved? |
| top-down tracer | "Bottom up top down lane center graph generation"; E492's runs: "Experiment I" | `lane/tracer-iii`, `PLAN_token_tracer.md`, `PLAN_top_down.md` | E492 `tok2_s0` done, `land2_s0` trains |
| road level, map, confidence | "Bottom up lane center graph and road graph generation"; "Experiment II" | `PLAN_road_tokens.md` (sections 14 - 23) | oracle: true road turns add +0.07 junction F1; whether the road level may change the lanes (R16) is asked there |
| published nuScenes protocols | "Plan a nuScenes protocol comparison" | `lane/nuscenes-protocol` | scoring |

**Open with the owner.**
- Champion: base v2 with E490's cut (topo F1 0.802, junction F1 0.598 / 0.604); a record's time replayed (E488)?
- The tracer's graph as a run's prediction: an edit of the protected `evaluation/adapter.py`, prepared by the tracer chat.
- `problem.json` (protected): 13 test modules are in neither test list (`test_road`, `_road_cells`, `_road_tokens`, `_backward`,
  `_replay`, `_jlive_tracer`, `_calib`, `_lane_parting`, `_lane_table`, `_qfuse`, `test_champion_gpu`, `test_own_lane`, `test_take_over`).
- `DECISIONS.md`, Open: three TEST-touch records want the owner's word on a `TEST_LOG.md` row; six questions overtaken by later
  decisions were put to the owner to close (2026-12-20); the technical ones went to their chats.
- `.private_patterns` (7 patterns): the whole list? `temp/from_old_checkout/` (a copy on D:): its place.

**Know.**
- VAL: 22 scenes; 669 of 873 frames lie within 10 m of a TRAIN frame.
- One training on the GPU at a time; keep a WSL session attached (`tok2_s0` stood still 5 h on 2026-12-20). Times compare only
  between quiet runs. TEST is not touched. The evaluator files are hashed into every result.
- After a `.py` change the mutants of `test_jlive_train` take 1.5 - 2 h: run them by hand before `research tests --all`.
- Scratch: `research rm` only (D233); `git worktree` only with WSL git. `main` pushed up to 2026-12-19, the tags since not.
- The text before this rewrite: `git show ff8d0396:problems/lane_center/HANDOVER.md`.
