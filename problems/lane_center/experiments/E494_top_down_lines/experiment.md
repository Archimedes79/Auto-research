# E494 The top-down path: the tracer's step walks lanes both ways from seeds near the car, and a seed head names the seeds

The card is the json block below: `research check lane_center E494` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

**Start authority:** the owner, typed in the chat "Bottom up top down lane center graph generation" on 2026-12-20, after the agent had
written the concept (`PLAN_top_down.md`, from the owner's drawing of the two paths: "Please understand the concept, select from
literature and previous code how to code it. Consider E2E differentiable solutions only. Make a concept, understand here the difference
between bottom up only and top down where the top down path introduces constraints and connections over longer distances than a 2x2m
node grid.") and shown the planned architecture: "Code it, train, debug, real train, test it". That is the word for the build, the
training and the test of this card. The arm, the control and the reading are the agent's choices; the build order is PLAN_top_down.md's
(steps 0 to 2 of it: the ceilings on the ground truth, the read-out of lines with a trained step, the tail and the seed head).

**Start authority for the runs, 2026-12-20:** asked in the same chat what question was open (the GPU order, E494 last in D235's), the
owner answered: "what question is open? if its about training, train, when free". The master chat read it so, and the owner's order
stands: no jump of the queue; E494 trains at its turn in D235's order without asking again (HANDOVER.md, commit 8cc13b2b). Its turn
comes after the quiet test block (the nuScenes chat's tests, then this card's `research tests lane_center --all`) and the D189 timing.

**Reviews, 2026-12-20:** a critic read the card (verdict REVISE, 14 points) and another the code (revise, small; no blocking finding). Taken
over below: the gradient of the seed loss as a risk and logged apart, the read-out written down in full, the labels of question 2 complete,
the as-built and the forward-only read-outs and the arm's own tracer graph beside, the judge's words and the seeds, the control's snapshot and a
twin check, a kill list set by `tok2`'s own numbers, the design delta, the VAL reads listed, the cost with a number, what a verdict can say.

**The owner's answer D236, 2026-12-20** (to the question put in this chat; recorded in `DECISIONS.md`, main commit 6e84c4a8, which also answers
Q-2026-11-29a of the bottom-up path): events (stop, exit, split, merge, start, end, window in / out) keep a target point along their line, no other
place along a line is a target. The first build of the seed head asked for the lane's point nearest to the car; that is excluded, so the seed head
is taught by lane (a bag of tokens, the place free), and the card, `seed_targets`, `seed_loss` and `probe/seed_eval.py` follow.

```json card
{
 "id": "E494",
 "title": "The top-down path: the tracer's step walks lanes both ways from seeds near the car, and a seed head names the seeds",
 "question": "on VAL, against E492 `tok2` as stored: (1) does the lane graph keep its score when the tracer's step also learns to walk a lane against its travel (half of its training paths, on the turned tokens and maps, told by one input bit) and a seed head on the node tokens learns which of them lie on a lane near the car (D236: no point along the line is its target)? (2) is the graph of lines grown from those seeds both ways (`line_readout`, PLAN_top_down.md T1 - T3) better than `tok2`'s tracer graph with the node head's marks (`LANE_MARKS`), and than the same line read-out on `tok2`'s head, whose step never walked backward? (3) what does a frame of the line graph cost?",
 "hypothesis": "(1) the lane graph KEEPS - a risk, not a given. In E486, E489 and E492 the tracker's loss reached the node head only through the node token (`tok2`'s lane graph 0.7986 topo F1 / 0.5698 junction F1 against E489 `tracer`'s 0.8031 / 0.5604). This arm adds a per-token loss on that token, the seed head, at weight 1.0, and its gradient on the node head may be far larger: in the 300-step run the tracer's loss (seed loss included) gave the node head a gradient of norm 0.05345 at tr_part 0.02 (about 2.7 at full weight; debug_lines/stage2/train.log line 25), `tok2_s0`'s tracker 5.7e-06 at tr_part 1/2000 (about 0.011 at full weight; its train.log line 178): a factor of about 230, not like for like (step 100 of an untrained net against step 6000), the only numbers there are. The run therefore logs the seed loss's part and the rest of the tracer's loss apart (`gn_node_seed`, `gn_node_rest`, every 200 steps from the first tracker step). A second risk, E487: its turned training items broke the junction guard (-0.0175; junction precision 0.425 against base v2's 0.520). Here the lane head's input is not turned: only the tracer reads turned copies of the tokens (headings negated, flags swapped, the content token the same) and of the maps; the node head can feel the turn only through the content token's gradient. Not measured. If question 1 reads LOST, the next arm is the seed head on `tok.detach()` (the tail and the 48 paths stay), which parts the seed loss from the rest. (2) the line graph gains from a step that has learned to walk backward. On `tok2`'s step, which never did, the line read-out (the tokens read of 'Read-outs': rewalk, second pass from the forward walks, join radius 1.5 m; chosen on 211 TRAIN frames, read once on VAL) stands at topo F1 0.8364 / junction F1 0.6205: +0.038 / +0.051 above `tok2`'s lane graph, -0.005 / -0.032 below its tracer graph with the node head's marks (0.8418 / 0.6523). A guess: with the backward walk trained, junction F1 gains +0.02 to +0.04 over the untrained walk (the two read-out fixes were needed because a walk against the travel opens no forks; a trained step says where a lane comes from), which puts it level with the tracer graph, topo F1 within 0.01; BEATS needs a junction gain above +0.042 and is not expected. It can be worse: 24 of the 48 paths a frame take half of the step's training from the forward walk, and the bit and the seed head add what the step has to learn. The read-out settings were tuned on a step that does not walk backward and may be useless or harmful for the arm (61 % of the duplicate points sat on the rewalk traces), which is why the as-built read-out and a forward-only read-out are read beside. The seed head is not what step 1 read (it took every token as a seed, `seeds` tokens): its quality is read on VAL by `probe/seed_eval.py`, and the read-out as designed (`seeds` head) is a diagnostic. D236 (the owner, 2026-12-20: events keep a target point along their line, no other place along a line is a target) took the seed's own point away: the head is taught by lane (the tokens on a lane within 20 m are its bag, at least one of them is a seed, which one is its choice), so it learns little beyond 'this token lies on a lane the car sees', and it may add nothing over every token as a seed (that is what `seed_eval` reads); the 300-step run of the build, whose seed loss fell 4.1 to 0.9, was of the earlier target and is repeated before the start. (3) cost: a frame of the line read-out took 243 ms against 113 ms for the tracer graph (2.2 times, same call, busy machine; 127 against 63 ms in another hour); a training step with twice the tracker rows is expected to cost more than `tok2`'s; neither is timed clean yet.",
 "prediction": 0.0,
 "kind": "compare",
 "control": "base",
 "seeds": [0, 1],
 "steps": ["stage2", "predict", "evaluate"],
 "arms": {
  "base": {"from": "E492.tok2", "note": "the control: base v2 with the tracer whose step reads the node tokens (two reads and the pixel maps), as stored; it walks lanes with their travel only"},
  "lines": {"set": {"stage1": {"fork_loss": "all"}, "stage2": {"fork_loss": "all", "node_d": 128, "head_d": 128, "head_ffn": 256, "ctx_append": "4,8", "deliver_layers": "skipgap", "tracer_weight": 1.0, "tracer_start": 6000, "tracer_ramp": 2000, "tracer_ego": 0.15, "tracer_read": "lines", "compile": 1}, "gpu_mb": {"stage2": 9000, "predict": 2000}},
            "note": "`tok2`'s settings with the top-down path: 48 training paths a frame instead of 24, the 24 of before and 24 walked against the travel (`road_targets.reversed_graph`), the bit of the tail, the seed head and its loss (`loss_road.seed_loss`). The tail, the seed head and the 48 paths are one arm and cannot be parted by this card"}
 },
 "rule": {"max_seed_spread": 0.01},
 "kill": [{"metric": "nll_s", "after_step": 10000, "above": 0.3}, {"metric": "curve", "after_step": 12000, "above": 0.6}, {"metric": "gate_node_prec_2m", "after_step": 8000, "below": 0.85}, {"metric": "gate_node_rec_2m", "after_step": 8000, "below": 0.85}, {"metric": "gt_cov", "after_step": 8000, "below": 0.95}, {"metric": "n_valid", "after_step": 12000, "below": 250}, {"metric": "tr_t_curve", "after_step": 14000, "above": 2.0}, {"metric": "tr_t_seed", "after_step": 12000, "above": 2.0}],
 "note": "READING, written before the numbers (2026-12-20, revised after the critics' reads the same day). READ-OUTS: the tokens read (line_readout.LINES with rewalk true, second_from forward, join_radius 1.5, seeds tokens; the exact command is in the section 'Read-outs') decides every label of question 2; the head read (the same plus seeds head, seed_thr 0.3 fixed and never varied on VAL) is a diagnostic beside. QUESTION 1 is the judge's verdict, `lines` against `base` (E492 `tok2`: lane graph topo F1 / junction F1 0.7986 / 0.5698 in seed 0), seed against seed. The judge's words: TIE or KEEP with no guard broken is KEEPS; CUT, or a guard broken (the judge then writes TIE and names the guard), is LOST; INCONCLUSIVE, INVALID (the two seeds of `base` further apart than 0.01 topo F1) and INCOMPLETE (a run of either arm is missing) are neither. KEEPS then means: no guard broken, topo F1 and junction F1 not more than 0.010 below `base`. A gain of the lane graph is not expected (prediction 0.000). One seed is an indication, two are the answer. WHAT A VERDICT CAN SAY: KEEPS says the lane graph is not harmed against `tok2` (one recipe: tail, seed head and 48 paths together; a LOST says 'this recipe', not 'top-down', and the fallback arm is the seed head on `tok.detach()`); it says nothing about the line graph; it is not 'against base v2 / E489' (`tok2` against E489 is already -0.0045 / +0.0094 and two 0.010 bands chain). The judge's TIE means 'take the cheaper variant' (README), which is `tok2`; KEEPS together with a HELPS of question 2 leads to the owner's decision on a line graph as a run's prediction (an adapter edit, theirs) and to T4 / T5 of PLAN_top_down.md. SEEDS: the card lists [0, 1] and the judge reads both seeds of both arms; `E492.tok2_s1` trains before this card's turn (D235). Seed 0 runs first; a reading of it alone is by hand from its `result.json` and no verdict; seed 1 runs after it unless seed 0 broke a kill rule (then the owner decides). THE CONTROL: `tok2_s0` and the arm start from the same B' state and token-head state and draw the same data in the same order, up to step 6000; the road head's start weights differ (the GRU takes one more input), and its pixel loss trains the pyramid from the first step; from step 6000 the tracker's loss differs. Seed noise is therefore unpaired. At the arm's start: (i) the diff of the code against the tag lane_center/E492 is listed in 'Validity'; (ii) `probe/twin.py` compares the arm's logged rows below step 6000 with `tok2_s0`'s and, where `tok2_s1` exists, `tok2_s0`'s with `tok2_s1`'s: the arm must differ from its control by about what two seeds of the control differ by. QUESTION 2, a diagnostic beside the verdict (the line graph is no record: the adapter delivers the lane graph only), read per seed: the line graph of each `lines` seed under the problem's scorer (`road_eval --lines`, then `road_score --against` the run, which prints the paired scene-bootstrap interval to the run's own lane graph; across two networks there is no paired interval) with the tokens read. References, seed 0, VAL: (a) `tok2`'s step under the same read-out 0.8364 / 0.6205; (b) `tok2`'s tracer graph with LANE_MARKS 0.8418 / 0.6523. For seed 1 the same two from `E492.tok2_s1` (`road_eval --lines`, `road_eval --decode marks`; a task before the arm's first read). A number is UP above its reference plus m, DOWN below it minus m, else SAME, with m = max(0.010, the distance between `tok2`'s two seeds in that number under that read-out). THE TRAINED WALK HELPS = junction F1 UP against (a) and topo F1 not DOWN, on every seed; it HURTS if either number is DOWN against (a) on any seed; else NO CHANGE. AGAINST THE TRACER GRAPH: BEATS = both numbers UP against (b) on every seed; LEVEL = neither UP nor DOWN on every seed; BELOW = a number DOWN on any seed; else MIXED. EXPECTED before the numbers: HELPS (junction F1 above 0.6305) and LEVEL (the guess puts junction F1 at 0.640 to 0.660 against (b)'s band 0.6423 to 0.6623; the low end of the guess would read BELOW); BEATS would need a junction F1 above 0.6623 and is not expected. Beside, no label: (i) the within-network contrast, the arm read with the as-built settings (the empty dict) and with back false, against `tok2`'s 0.8252 / 0.5611 and 0.8256 / 0.4652 (a switch of backward on against off is robust to the differences of the node heads; (a) is not: the marks, tokens and maps differ between two networks); (ii) the arm's own tracer graph (`road_eval --decode marks`) against (b): what half of the paths walked backward cost the forward walk; (iii) dup_frac (the tracer graph 0.0123, `tok2`'s line graph 0.0142, the lane graph 0.0090), heading_err_deg, vert100_dp: a BEATS ignores them; (iv) the head read against the tokens read of the same network, and `probe/seed_eval.py`: on VAL the seeds the head names against the lanes (a seed is on a lane within 1.5 m with the same heading; a lane is named if a seed is on it), the share of the lanes named and the share of the seeds on a lane, at the fixed threshold 0.3 (and 0.1 / 0.2 / 0.5 as a look at the calibration), tokens-as-seeds as the reference; in the log `tr_seeds_found` (of the lanes that have a token on them, the share whose strongest token holds 0.3 or more) and `tr_seeds_reach` (the share of the lanes within 20 m that have a token on them at all) are numbers of a TRAIN batch and say nothing of false seeds. QUESTION 3, the cost: `road_eval`'s timing block in one call (`lines_ms_median` against `roads_ms_median`, the same frames, one session, a quiet machine); expected before the numbers: the lines at least 1.8 times the roads (`tok2`: 2.2 times; the read-out is eager only, `road_eval` asserts no replay for lines); and the seconds a step in the log (`tok2`'s mean 1.50 s over 20000 steps, its late windows 0.5 to 0.77 s) with the D189 timing: no verdict, a number with the state of the machine. WHAT THIS CARD DOES NOT TEST: the tail, the seed head and the 48 paths against each other (one arm), the seed head against another way to name seeds, rounds / along / across / near_marks / radius / seed_thr / the peak rule of the read-out (not tuned), the refinement on the pyramid (T5), self attention among the lines (T4), a line graph as a run's prediction (the owner's decision, an adapter edit). VAL was read often: the 11-frame first look, the four read-outs of step 1, the chosen setting twice (join radius 0.9 and 1.5), the duplicate probes (`probe/dups.py`, `dups_kind.py` on the 24 worst VAL frames, `dups_pic.py`) and the read-outs of `_scratch/E494/step1_try`; the join radius, `rewalk_gap` and `rewalk_keep` follow from those VAL measures, and the TRAIN comparison ran on a network that trained on those frames: a gain is a result on frames read before. TEST is not touched."
}
```

**Where the scratch's files went (2026-12-23, before the scratch is deleted; D233):** what the card and the sections below state a number from is in `probe/`:
`debug_lines/stage2/train.log` (the card cites its line 25) is `debug300_train.log`; `step0/`, `step1/`, `val_best/`, `val_r15/` results are `step0_*`, `step1_*`,
`val_join09_*`, `val_join15_*`, `dups*.json`; the TRAIN tables and side jobs are `choose_*.log`; the step times are `time*_train.log`, `time_on200_peak_mib.txt`,
`seed300_*`.

The walked ties of `probe/tie_head.py` (63 MB, not kept; the walks' logs are `probe/tie_*.log`) were made by these calls, `<S>` the scratch, k = 0 and 1, each
`python -m research py lane_center experiments/E494_top_down_lines/probe/tie_head.py ...`:
- `walk runs/E494.lines_s<k> runs/E494.lines_s<k>/lines_tokens/road_val_lines.pkl <S>/tie_s<k> 7` (the line graph; needs `line_readout`, tag lane_center/E494),
  then `fit` with the same run, graphs and folder.
- `walk runs/E492.tok2_s<k> runs/E492.tok2_s<k>/tracer_marks/road_val.pkl <S>/tie_marks_s<k> 7 marks` (the tracer graph with marks), then `fit` likewise.
- the graph of the step's own points: `walk runs/E492.tok2_s<k> runs/E492.tok2_s<k>/tracer_own/road_val.pkl <S>/tie_own_s<k> 0 marks`, then
  `fit ... <S>/tie_own_s<k> <S>/tie_marks_s<k>` (the head taught on the marks walks).
A walk stops on the clock (7 min), so a remake is not the same set to the row.

## Step 0: the ceilings on the ground truth (VAL, done 2026-12-20)
`probe/step0_ceiling.py`, numbers in PLAN_top_down.md ("Step 0 (a), measured on VAL"). Lines with pointers through Catmull-Rom at 3 m
score what the exact lane GT scores (topo F1 0.975, junction F1 0.998). From seeds within 20 m of the car: walking forward only keeps
44 % of the lane length (topo F1 0.563), forward and backward 84 % (0.900 / 0.796), with a child at every fork and merge met either way
93 % (0.950 / 0.977). The tail is required; the children across directions carry most of the junctions.

## Step 1: the line read-out on `tok2`'s step, no training (VAL, done 2026-12-20)
`probe/walked.py`, `turns.py`, `choose.py`, `dups.py`, `dups_kind.py`, `dups_pic.py`; numbers and tables in PLAN_top_down.md ("Step 1 and the
lost turns"). On `tok2_s0`'s stored network, whose step walked forward only: the line read-out as first built stood at topo F1 0.8252 /
junction F1 0.5611 (the run's lane graph 0.7986 / 0.5698, its tracer graph with marks 0.8418 / 0.6523). Beyond 20 m it lost far turns the
tracer graph finds (0.646 against 0.803; two thirds never walked): a stretch walked against the travel opens no fork. Two read-out fixes (walk
forward again from the far end of each backward walk; the second pass counts only what a walk with the travel passed), chosen on 211 TRAIN
frames, read once on VAL: 0.8366 / 0.6085, with duplicate points (dup_frac 0.0228 against 0.0123, 61 % on the rewalk traces). A join radius of
1.5 m instead of 0.9 m, chosen on the same TRAIN frames by a rule written before (the smallest radius whose dup_frac is not above the tracer
graph's), read once on VAL: **0.8364 / 0.6205** (junction P / R 0.581 / 0.666; dup_frac 0.0142; heading error 8.04 deg; +0.038 / +0.051 over
the run's lane graph, intervals in PLAN_top_down.md). That is the tokens read below and reference (a).

## Read-outs (what `road_eval` is told; the same for both seeds of both arms)
- The tokens read, the one that decides every label of question 2:
  `road_eval --model runs/<run>/model.pt --lines '{"rewalk": true, "second_from": "forward", "join_radius": 1.5}' --workers 0 --bs 8 --out <dir>`,
  then `road_score --against runs/<run> --graphs <dir>/road_val_lines.pkl ...`.
- The head read (diagnostic): the same with `"seeds": "head"` added; `seed_thr` stays 0.3 (never varied on VAL).
- Beside, no label: the as-built read-out (`--lines '{}'`) and `--lines '{"back": false}'` on both networks, and the arm's tracer graph
  (`--decode marks`, no `--lines`) on both; `python -m research py lane_center experiments/E494_top_down_lines/probe/seed_eval.py --model
  runs/E494.lines_s<k>/model.pt --out <x.json>` for the seed head.
- The references of seed 1 come from `E492.tok2_s1` read the same way (tokens read, as-built, `back` false, `--decode marks`); they are a task
  before the first VAL read of the arm's seed 1, and seed 0's are the numbers of the card. **Done 2026-12-22** (`road_eval --lines ... --workers 0 --bs 8`, then
  one `road_score --against runs/E492.tok2_s1` over the three line graphs and the stored tracer graph with marks, which `E492.tok2_s1/tracer_marks` already
  held; VAL, 873 frames, 22 scenes; diagnostics read once, no record; the table is `probe/ref_s1_score.json`, the log `probe/ref_s1_chain.log`):

  | VAL, E492.tok2_s1's network | lane graph (the run's own) | lines, tokens read | lines, as built | lines, `back` false | tracer graph, marks |
  |---|---|---|---|---|---|
  | topo F1 | 0.8004 | **0.8365** | 0.8278 | 0.8258 | 0.8414 |
  | junction F1 | 0.5469 | **0.6382** | 0.5883 | 0.4707 | 0.6561 |
  | junction P / R | 0.503 / 0.599 | 0.603 / 0.678 | 0.619 / 0.561 | 0.376 / 0.630 | 0.639 / 0.674 |
  | lanes found | 0.7783 | 0.8227 | 0.8117 | 0.7940 | 0.8228 |
  | F1@1.0 | 0.8884 | 0.9062 | 0.9024 | 0.9020 | 0.9081 |
  | heading error, deg | 7.90 | 7.60 | 7.63 | 6.92 | 7.23 |
  | dup_frac | 0.0100 | 0.0125 | 0.0115 | 0.0234 | 0.0125 |
  | vert100_dp | 13.31 | 11.07 | 10.49 | 12.98 | 10.85 |

  Against the run's lane graph (paired, scenes bootstrapped): tokens read topo F1 +0.0361 (+0.0247 .. +0.0458), junction F1 +0.0913 (+0.0595 .. +0.1188);
  as built +0.0274 / +0.0414 (+0.0010 .. +0.0822); `back` false +0.0255 / -0.0762 (-0.1266 .. -0.0311); the tracer graph with marks +0.0410 / +0.1091.
  Seed 0 for comparison (tokens read 0.8364 / 0.6205, as built 0.8252 / 0.5611, marks 0.8418 / 0.6523): the two seeds say the same, and the order of the four
  columns is the same (tokens read above as built above `back` false on the junction F1; the tracer graph with marks on top).

## Validity
- New code behind the default-off setting `stage2.tracer_read lines` (`jlive_tracer.READS`, `LINES`): `road.RoadHead` keys `tail` and
  `seed` of its `read` (one more GRU input, the bit; `turned`, `turned_maps`, `both`; the seed head, made after every other tensor, and
  `seed_logits`), `road_targets.reversed_graph`, `seed_targets`, `frame_targets(lines=...)`, `loss_road.seed_loss` (now also its
  `reach`) and the backward rows in `tracker_loss`, `lane_live_data` (the tracer's targets as a dict), `jlive_train` (the loader's
  argument; the log of `gn_node_seed` and `gn_node_rest`), `jlive_tracer.loss` (its `hold`), `road_eval --lines`.
- Without the setting a head is the head of before: no new key in its args (`test_the_top_down_path`), the same tensors drawn in the
  same order (the seed head is made last; the GRU's width changes only with `tail`); the loader draws no further number
  (`test_frame_targets_of_the_top_down_path`: without `lines` the paths of before, number for number). The code reviewer read the default
  path by reading and found it unchanged.
- The control's snapshot: the diff of the code against the tag `lane_center/E492` (2d9abc66) in `net/`, `training/`, `evaluation/`,
  `problem.json` and `autoresearch/` is, at the time of this card, the 11 files of E494 (`road_eval`, `loss_road`, `line_readout`, `road`, `road_readout`, `lane_live_data`,
  `road_targets`, `test_jlive_tracer`, `test_jlive_train`, `jlive_tracer`, `jlive_train`) and nothing else (D236 changed the seed target in
  `road_targets.seed_targets` and `loss_road.seed_loss`, both already among them) (`main` has no code change since the
  tag). The snapshot is taken after the rebase and the merge: at `research start` the diff is listed here again, with whatever other
  branches (E495, nuScenes-protocol) landed before.
- The read-out (`net/model/line_readout.py`, `road_eval --lines`) is a diagnostic; `road_readout.run_tracker` and its stepper take
  `back` (default off: the stepper and the step of before). The CUDA-graph replay of the backward stepper is not covered by a test and
  the first `road_eval --lines` of the arm on a GPU is its first GPU run (`road_eval` runs the lines eager).
- Tests: the CPU tests of 2026-12-20 ran before the last code changes (join radius, the two switches, the logging of the seed loss's
  gradient, `seeds_reach`, the new tests of the tail's frames, of `frame_targets` and of the `marks` base). The list of Plan item (2) runs again
  on the final code: `test_jlive_tracer` (every form of the read with its batch; the rows as the grid with the backward rows; the bit is read;
  the backward paths read frame B + f with the turned tokens and maps, a spy on `head.step`; a head without the tail refuses backward paths and
  the other way round, with the message; the seed loss names the nearest token, reaches the node token and not the places, and its `reach`;
  `frame_targets` with and without `lines`; the read-out on an untrained head in the bases plain, own and marks) and `test_jlive_train` (the run
  with `--tracer-read lines`: the loader's argument, model.pt). The card is not ready until `research tests lane_center --all` has passed.
- `E494.lines_s1` was interrupted and resumed: the owner switched the PC off on 2026-12-22 at 21:17 (a normal shutdown, as the master chat read the Windows event log); the run stood at step
  8900, its last checkpoint (21:13) at step 8500. The master chat resumed it with `research resume`; `train.log`: resumed at step 8500, 2026-12-23 00:06 (WSL clock). Steps 8501 - 8900 were trained
  twice; `log.jsonl` holds both rows of those steps, the later one is the run's. A resumed process draws a new batch order, so from step 8500 on seed 1 does not see the batches in the order of its
  twin `tok2_s1` (the run's own log line); the scoring on VAL is paired by scene as before. Of the spikes of the tracker's gradient norm that the log rows show before the interruption, 8200 (1812;
  the 100-step total 5.78 -> 6.11, 6.12, 6.20) and 8500 (51) are in the checkpoint's weights, 8900 (173) lies in the stretch that was trained again.
- Seed 1 failed once more, at step 10377 (2026-12-23 00:29:45): a data loader worker got `OSError [Errno 12] Cannot allocate memory` reading a GT file from `/mnt/c`; the kernel log shows one order-4 page allocation failure in the
  client of that file system (9p) 11 s earlier; a minute after, the Windows side had 14.8 GB free (read as fragmented kernel memory, not a damaged file; inferred, not tested). The top-down chat resumed it with `research resume ... --failed` at 00:32 from step 10000; steps
  10001 - 10377 were trained twice, with a new batch order again. A file listing and a `git status` on `/mnt/c` ran in the same WSL 3 s before that allocation failure; whether they contributed is not known.

## Design delta
- R1 / R16: the seeds become learned (the seed head), and the entry seeds of the tracer's second pass give way to seeds near the car; the
  second pass itself stays (cover seeds, `second` true in every measured setting; without it junction F1 is 0.462, PLAN_top_down.md). The
  cover (a line that runs onto an accepted one ends there with an edge onto it) is still `road_readout.join`, a rule. The read-out adds rule
  steps: rounds, `near_marks`, `along`, `across`, the radius of 20 m, `seed_thr`, the peak rule within 3 m (`candidates`), `covered`,
  `rewalk`, `second_from`, `join_radius`, `rewalk_gap`, `rewalk_keep`. By R1 a candidate that adds a rule step is no solution: this read-out
  is a diagnostic, not a delivery candidate.
- R5: the seed head is a sigmoid per token with a hard threshold and a peak rule within 3 m, not a softmax with a none slot; T1's
  Matrix-NMS is not built.
- R8: no matching: the seed target is assigned by place and lane, a token lies on a lane (within 1.5 m across it, heading the same way) or it
  does not, and the loss asks for at least one token of each lane's bag (noisy-or), not for a token matched to a lane. R8 records lost
  matching-free designs (E244, E255); this one differs, as far as the card can say, in that the bag is read off the geometry and no set of
  outputs is matched to a set of targets; what it still has to say is which token of a bag, and that is the head's own choice. Whether the
  head learns anything beyond the node head's own existence is the seed head's diagnostic (`probe/seed_eval.py`).
- R14: settled by D236 (the owner, 2026-12-20; Q-2026-11-29a): events keep a target point along their line, no other place along a line is a
  target. The seed is not an event: the first build asked for the lane's point nearest to the car, which D236 excludes, so the target is the
  lane's (a bag of tokens), its place along the line free. The places and headings of the tokens get no gradient from it (detached); the
  content token does.
- R16: "the road output changes nothing of the lanes" does not hold for this arm: the lane head's node token gets a second teacher, the seed
  loss, beside the tracker's loss. That is what question 1 reads.
- R4 (one token set): not yet attacked; the lines are the tracer's traces, read out as lines.

## Training time (D189)
Timed 2026-12-22, 15:54 - 16:07 (WSL clock), the GPU free of any training, from the clean tip 20fbbc90, the arm's settings (4 loader workers, bs 8,
`compile` 1, `tracer_read: lines`; `_scratch/E494/time_on200`, `time_off300`, `time20_on`): the tracker off (the tracer head's pixel loss only, as in steps 1 - 6000 of
the real run) 0.438 s a step over steps 100 - 200; the tracker on 0.691 s a step over steps 100 - 200 (the 20 steps 100 - 120 of an earlier run read 1.07 s,
a noisy window); the first tracker step compiles, about 37 s once. Peak 6.63 GB allocated, 6.95 GB reserved, `nvidia-smi` 7.55 GB for the card (0.76 GB of
it the display): inside `gpu_mb` 9000. Beside it: no training; before and after the runs (15:52, 16:07) no `lane_train`, worker, `road_eval`, `road_score`, pytest or
predict was running, but the road chat's CPU jobs (`e496_gate`, one core, 0.8 GB, and a scoring job of its stored dumps, about 3 GB, no workers) may have run during
the timing runs: not logged, so the times are a little uncertain. Guess for a run of 20000 steps: 6000 x 0.44 + 14000 x 0.69 s = 3.4 h, then predict and evaluate
(`tok2_s0` took 1.50 s a step with other chats' jobs beside; `tok2_s1` 0.60 s). The old guess of 5 to 5.5 h is dropped.

## Plan
- Done: steps 0 and 1 on VAL, the build, the CPU tests of the modules (before the last code changes), a 300-step run (the losses are
  finite, the tracker's loss reaches the node tokens, the seed loss falls 4.1 to 0.9, model.pt reads back; with the earlier seed target,
  the nearest point), a critic's read of the card and one of the code (taken over above), the owner's answer D236 and the seed target
  changed by it. Side jobs beside E492.land2_s0's training, on the branch tip 45e9395d (2026-12-20, 23:45 - 23:57): the whole `test_jlive_tracer` ok (21 s), `test_jlive_train selftests` ok (505 s, no mutants), the fast `research tests lane_center` ok (all passed, `probe/choose_side_fasttests2.log` lists 14; its first run refused on the drawing check, `line_readout.py` was in no box, fixed in `architecture.json`), `research anchor lane_center E477.forkall_s0` agree, differ {} (85 s). The mutants of `test_jlive_train`, `--all`, the rebase and the merge follow E494's verdict, in the master's quiet window; the run is still to do.
- Done 2026-12-22 (the master chat gave the GPU for E494's short checks, 10:48 - 11:09; branch tip 7e55549a, no code changed): the 300-step run again
  with D236's seed target (`_scratch/E494/seed300`, E492.tok2_s0's settings with `tracer_read: lines`, bs 8, 2 loader workers, the tracker from step 100 ramped over 50;
  CPU tests of two other chats ran beside it, so its time is no D189 timing). All 300 steps finish, the losses are finite (`*_start nan` at step 100 is the
  undefined start window, the same in `tok2_s0`'s log), model.pt "holds the head and B', read back and checked". The log keeps three rows (steps 100 / 200 / 300,
  one logged batch each, so noisy): the seed loss `tr_t_seed` 1.777 / 0.163 / 0.260 (it falls); `tr_seeds_reach` (the share of the lanes that have a bag of tokens
  at all) 0.44 / 0.61 / 0.66; `tr_seeds_found` (the share of the lanes whose strongest bag token is at 0.3 or more) 0.00 / 0.40 / 0.21 (the seed head has begun,
  nothing to read from 300 steps); `gn_node_seed` (the seed loss's gradient norm on the node head) 0.064 / 3.35 / 1.07 and `gn_node_rest` (the rest of the tracer's
  loss) 0.0003 / 2.61 / 0.42: the seed loss reaches the node head and is the larger part of the tracer's gradient there at steps 100 and 200 (the log
  keeps these at 100, 200 and 300). `gn_tracer` shows one spike in the three rows (6.7 / 100.7 / 24.2), the roll-out starting; the fit's loss-spike guard (1.5) is
  on and `status.json` says rollbacks 0; to watch in the real run. 0.77 s a step over the last 100 steps, peak 6.63 GB allocated, 6.91 GB reserved (`probe/seed300_log.jsonl`).
- Seen while `E494.lines_s0` trained (2026-12-22, read from its log, one row in 100 steps; the card has no rule for these, no run was stopped for them):
  the tracker's loss starts at step 6000 (weight ramped to step 8000); `tr_t_seed` falls 1.32 -> 0.04 by step 6700 and `tr_seeds_found` rises 0.43 -> 0.9 to 1.0 from step 6900
  (`reach` 0.97 to 1.0). The tracker's gradient norm `gn_tracer` was 1 to 2 until step 6700, 4 to 26 in steps 6800 - 7500 (largest 26.5 at 7000), 1.5 to 9 after, and one
  spike of 11212 at step 10200 (`gn_nodes` 209, `gn_pyr` 2587; the per-group clip took the step's update down to 0.01 and 0.00 of its size, the loss stayed finite, no skipped step, no
  rollback; the master chat found the largest `gn_tracer` in the logged rows of E489 and E492 at 2906, `E492.tok2_s1` step 18300, not checked here). The 100-step mean total read 5.5 - 5.96 in steps 9000 - 10200
  (mean 5.78), 6.05 / 5.97 / 6.02 at 10300 - 10500, then 5.7 - 5.83 at 10600 - 11200 and 5.53 - 5.66 from 11300 to 12000: a bump of about 0.25 for three rows, no lasting step.
  Which part carried the bump cannot be said: the other terms are one batch a row and show no difference (`tr_track` 1.57 / 1.55 / 1.48 in the three stretches, `curve` and `nll_*`
  lower, `tr_t_seed` 0.004 - 0.008). `n_valid` drifts down, 372 (steps 9000 - 10100), 367, 360 (11300 - 12000), 352 at step 12000 (the card's kill rule after step 12000: below 250).
- Seed 0 read, 2026-12-22 (`E494.lines_s0`: stage 2 ended 19:27, 20000 steps, 0.588 s a step over the run, no rollback; two more single-step spikes of `gn_tracer`, 92 at step 16500 and
  4289 at step 19100, both clipped away like the first, the total unmoved; the kill rules never near). VAL, 873 frames, 22 scenes, GPU alone, `road_eval --workers 0 --bs 8`, then one
  `road_score --against runs/E494.lines_s0` (the run's folder holds the graphs, `score_lines.json`; logs `probe/seed0_reads.log`, `probe/seed0_score.log`). Diagnostics, no verdict, one seed:

  | VAL, E494.lines_s0 | lane graph (the run's own) | lines, tokens read | lines, head read | lines, as built | lines, `back` false | tracer graph, marks |
  |---|---|---|---|---|---|---|
  | topo F1 | 0.8072 | **0.8439** | 0.8439 | 0.8349 | 0.8281 | 0.8442 |
  | junction F1 | 0.5760 | **0.6607** | 0.6663 | 0.5922 | 0.4734 | 0.6597 |
  | junction P / R | 0.553 / 0.601 | 0.629 / 0.696 | 0.646 / 0.688 | 0.625 / 0.563 | 0.381 / 0.625 | 0.644 / 0.676 |
  | lanes found | 0.7761 | 0.8268 | 0.8239 | 0.8148 | 0.7891 | 0.8176 |
  | F1@1.0 | 0.8907 | 0.9103 | 0.9100 | 0.9076 | 0.9018 | 0.9086 |
  | heading error, deg | 7.63 | 6.87 | 6.70 | 6.96 | 6.39 | 6.65 |
  | dup_frac | 0.0088 | 0.0089 | 0.0076 | 0.0092 | 0.0193 | 0.0087 |
  | vert100_dp | 12.82 | 10.99 | 10.84 | 10.53 | 12.80 | 10.77 |

  Against the run's own lane graph (paired, scenes bootstrapped): tokens read topo F1 +0.0367 (+0.0294 .. +0.0446), junction F1 +0.0847 (+0.0610 .. +0.1105); head read +0.0367 /
  +0.0903 (+0.0658 .. +0.1154); as built +0.0277 / +0.0162 (-0.0173 .. +0.0501); `back` false +0.0209 / -0.1026 (-0.1492 .. -0.0574); tracer graph with marks +0.0370 / +0.0837.
  Question 1 by hand (`research compare lane_center E492.tok2_s0 E494.lines_s0`, a diagnostic; 22 scenes is narrow): the lane graph 0.8072 / 0.5760 against `tok2_s0`'s 0.7986 / 0.5698
  (topo +0.0086, -0.0011 .. +0.0192); F1@1.0 0.8907 against 0.8881, lanes found 0.7761 against 0.7762, dup_frac 0.00884 against 0.00900, vert100_dp 12.82 against 13.11: no guard worse,
  the lane graph keeps in seed 0 (a verdict needs both seeds). Question 2, seed 0 alone, the card's words: against (a) `tok2`'s step under the same read-out (0.8364 / 0.6205; the margin m
  is 0.010, 0.0177 for the junction number now that `tok2_s1`'s 0.6382 is known) junction F1 0.6607 is UP, topo F1 0.8439 is SAME: THE TRAINED WALK HELPS on this seed. Caveat (the master chat's): the reference of seed 0 is the weaker of `tok2`'s two
  seeds (tokens read, junction F1 0.6205 against 0.6382; as built 0.5611 against 0.5883); against the mean of the two (0.6294) seed 0 gains +0.031, not +0.040, and the contrast is across two
  networks, so it has no paired interval. The bar of seed 1, written before its numbers are read (its reference is `tok2_s1`, m as computed below): junction F1 above 0.6382 + 0.0177 = 0.6559 is UP, topo F1
  below 0.8365 - 0.010 = 0.8265 is DOWN; against (b) of seed 1 (`tok2_s1`'s tracer graph with marks, 0.8414 / 0.6561, m 0.010) UP is above 0.8514 / 0.6661 and DOWN below 0.8314 / 0.6461. Against (b)
  `tok2`'s tracer graph with marks (0.8418 / 0.6523, m 0.010): topo SAME, junction 0.6607 SAME (the UP line is 0.6623): LEVEL on this seed, BEATS not reached. Beside, no label: as built
  0.8349 / 0.5922 against `tok2`'s 0.8252 / 0.5611; `back` false 0.8281 / 0.4734 against 0.8256 / 0.4652; the arm's own tracer graph with marks 0.8442 / 0.6597 against (b)
  0.8418 / 0.6523 (half of the paths walked backward cost the forward walk nothing visible); the head read equals the tokens read in the line graph (topo 0.8439 both, junction 0.6663 against 0.6607), but as seeds on their own the head names fewer lanes than
  every token does (`seed_eval` below: 0.861 against 0.917 of the lanes, with 8.3 against 47 seeds a frame); dup_frac 0.0089 against `tok2`'s line graph 0.0142. Question 3: `road_eval`'s timing block of the tokens read, lines 130.1 ms against roads
  64.6 ms the frame (2.01 times; `tok2`: 2.2; a `research compare` ran beside part of that call); the training 3.3 h, 0.588 s a step. `probe/seed_eval.py` (the seed head on its own, on the CPU, 873 frames, tolerance 1.5 m, same heading; its json went nowhere, `--out` was relative to the wrong folder, the table is
  from the log, `probe/seed0_seed_eval.txt`; 6.92 lanes a frame within 20 m):

  | seeds from | seeds a frame | lane recall (lanes with a seed on them) | precision (seeds on a lane) | seeds on a named lane, per lane |
  |---|---|---|---|---|
  | head, threshold 0.1 / 0.2 / 0.3 / 0.5 | 8.68 / 8.54 / **8.33** / 7.91 | 0.870 / 0.866 / **0.861** / 0.852 | 0.986 / 0.987 / **0.987** / 0.987 | 1.42 / 1.41 / **1.38** / 1.32 |
  | every valid token | 46.93 | 0.917 | 0.991 | 7.33 |

  At the card's fixed threshold 0.3 the head names 86 % of the lanes with 8.3 seeds a frame, 99 % of them on a lane, about 1.4 a lane; the tokens name 92 % of the lanes with 47 seeds
  (the head's seeds have passed the peak rule within 3 m, the tokens' have not). The head thins the seeds to about a sixth at a loss of 5.6 points of lane recall; the calibration
  barely moves between 0.1 and 0.5. So the head does not name the seeds "as well as every token": it names fewer lanes with far fewer seeds, and the line graph from its seeds still reads as good as the one from
  every token in seed 0 (above); why, with 14 % of the lanes without a seed of the head, is not measured (the walks from other seeds probably reach them).
  Margin m for question 2 as computed: from `tok2`'s two seeds under the tokens read (0.8364 / 0.6205 and 0.8365 / 0.6382) the topo F1 distance is 0.0001, so m = 0.010, and
  the junction F1 distance 0.0177, so m = 0.0177: the junction UP line against (a) is 0.6382 (0.6305 with the card's 0.010), seed 0's 0.6607 is above both; the topo DOWN line
  is 0.8264, seed 0's 0.8439 is above it. Against (b) (marks; `tok2_s0` 0.8418 / 0.6523, `tok2_s1` 0.8414 / 0.6561) m = 0.010: the UP lines 0.8518 / 0.6623.
  The twin check (`probe/twin.py --arm runs/E494.lines_s0 --control runs/E492.tok2_s0 --other runs/E492.tok2_s1`, 59 logged steps 100 .. 5900, before the tracker): no key where the arm
  differs from its control by more than 3 times what the control's two seeds differ by and 1 %; most keys differ less (the widest, `gshare` 0.77 against the seeds' 0.51, `ushare` 0.60 against 0.56;
  `total` 0.015 against 0.033): nothing systematic before the tracker, seed 0's early rows lie within what two seeds of `tok2` differ by.
  The three single-step spikes of the tracker's gradient norm in `E494.lines_s0` (the log keeps one row in 100 steps; every step's update went through the per-group clip):

  | step | `gn_tracer` | `gn_nodes` | `gn_pyr` | `clip_nodes` / `clip_pyr` (factor of the update, 1 = not clipped) | the total (100-step mean) around it |
  |---|---|---|---|---|---|
  | 10200 | 11212 | 209 | 2587 | 0.01 / 0.00 | 5.50, 5.63, then 6.05 / 5.97 / 6.02 for three rows, back to 5.8 by step 10600 and 5.5 by 11900 |
  | 16500 | 92 | 6.5 | 27.6 | 0.46 / 0.11 | 4.89, 4.85, 4.72 at 17000: no effect |
  | 19100 | 4289 | 229 | 2369 | 0.01 / 0.00 | 4.63, 4.64, 4.68: no effect |

  `status.json`: rollbacks 0, skipped 0, updates 20000 of 20000. The other rows of `gn_tracer` after step 8000 stay at 34 or below (33.2 at step 9700 and 33.9 at 17700, 27 at most elsewhere; 26.5
  at step 7000 in the ramp). The card has no rule for it; the spikes belong to the verdict as a note.
  Seed 1 started 20:01 on the same snapshot.
- Seed 1 read, 2026-12-23 (`E494.lines_s1`: interrupted twice as above, stage 2 ended about 02:36, `status.json` rollbacks 0, skipped 0, updates 20000; single-step spikes of `gn_tracer` at
  steps 11900 (212), 12200 (1120) and 14000 (257), no effect on the total). VAL, 873 frames, 22 scenes, `road_eval --workers 0 --bs 4` BESIDE the training of E498 (its times are no
  measure), then one `road_score --against runs/E494.lines_s1` (`score_lines.json`; logs `probe/seed1_reads.log`, `probe/seed1_score.log`):

  | VAL, E494.lines_s1 | lane graph (the run's own) | lines, tokens read | lines, head read | lines, as built | lines, `back` false | tracer graph, marks |
  |---|---|---|---|---|---|---|
  | topo F1 | 0.8012 | **0.8403** | 0.8405 | 0.8303 | 0.8220 | 0.8419 |
  | junction F1 | 0.5473 | **0.6330** | 0.6458 | 0.5566 | 0.4644 | 0.6323 |
  | junction P / R | 0.522 / 0.576 | 0.600 / 0.670 | 0.630 / 0.662 | 0.587 / 0.530 | 0.378 / 0.601 | 0.618 / 0.647 |
  | lanes found | 0.7683 | 0.8229 | 0.8196 | 0.8102 | 0.7798 | 0.8209 |
  | F1@1.0 | 0.8860 | 0.9087 | 0.9089 | 0.9054 | 0.8984 | 0.9095 |
  | heading error, deg | 7.59 | 7.21 | 7.00 | 7.22 | 6.73 | 7.04 |
  | dup_frac | 0.0067 | 0.0116 | 0.0099 | 0.0111 | 0.0208 | 0.0130 |
  | vert100_dp | 12.92 | 11.03 | 10.82 | 10.53 | 12.76 | 10.77 |

  Against the run's lane graph (paired): tokens read topo F1 +0.0391 (+0.0314 .. +0.0474), junction F1 +0.0857 (+0.0538 .. +0.1271); head read +0.0393 / +0.0985; as built +0.0291 /
  +0.0094 (-0.0262 .. +0.0514); `back` false +0.0208 / -0.0829; marks +0.0407 / +0.0850.
  **Question 1, `research judge` (dry run, 2026-12-23 03:17):** lane graph TIE, gain +0.0047 (-0.0006 .. +0.0107; seeds +0.0086 / +0.0008), no guard broken (junction F1 0.5616 against
  0.5583, F1@1.0 0.8884 against 0.8883, lanes found 0.7722 against 0.7773, dup_frac 0.0078 against 0.0095, vert100_dp 12.87 against 13.21): KEEPS, the prediction (0.000) held.
  **Question 2, the card's words over both seeds:** against (a) seed 1 reads SAME / SAME (topo +0.0038, junction -0.0052 to `tok2_s1`'s 0.8365 / 0.6382), so the trained walk is
  NO CHANGE (not HURTS); seed 0's UP (+0.040) did not repeat. Against (b) seed 1's junction F1 0.6330 is DOWN from `tok2_s1`'s tracer graph with marks 0.6561 (topo SAME), so the
  line graph is BELOW the tracer graph. Expected were HELPS and LEVEL. Beside: the arm's own marks graph on seed 1 (0.8419 / 0.6323) is as far below `tok2_s1`'s as the lines are.
  The head read is at or above the tokens read on both seeds (junction 0.6663 / 0.6607, 0.6458 / 0.6330). `probe/seed_eval.py` on seed 1 (`probe/seed1_seed_eval.txt`): the head
  at 0.3 names 82.6 % of the lanes with 8.0 seeds a frame, 98.9 % of them on a lane; every token 92.0 % with 46.9 (seed 0: 86.1 % with 8.3).
- To do, in this order (the master chat's shorter path: a run starts from its branch after the fast tests, its changed tests and the anchor,
  all done above; repeat them if the code changes again): (1) the references of seed 1 from `E492.tok2_s1` (done 2026-12-22) and the 300-step run with D236's
  seed target (done 2026-12-22) are done, and so are the timing (above) and `research check` (errors []); the control's twin check needs the arm's
  own logged rows and waits for seed 0; (2) `research start`: seed 0 started 2026-12-22 16:07 (WSL clock; the master chat released E494 on the
  GPU being free, snapshot f39dd1ea413b, expected end about 19:30 - 19:45 and its numbers about 20:00 - 20:15; the card has no rule for the tracker's
  gradient norm, so a spike is reported, no run is stopped for it),
  then seed 1, one training at a time. The GPU order is the owner's (D235: land2_s0, E495, the nuScenes test window, E492's seeds, E493,
  E496, then E494). After the verdict, in the master's quiet window, once: the mutants of `test_jlive_train` by hand (1.5 - 2 h),
  `research tests lane_center --all`, `git rebase main`, `git merge --ff-only` into main, `research anchor`.

## Diagnostic after seed 0: where the lines lose junctions (2026-12-23, VAL, stored graphs of `E494.lines_s0`, CPU; no record)
`probe/ties.py` on the lines of the tokens read (junction F1 0.6607, P 0.629, R 0.696; the scorer's own junction points). Of the 1923 false junctions, 46 % are two long stretches on true lanes tied where no true
junction lies within 10 m, 20 % a true junction 3 - 10 m away, 15 % with an arm off the lanes, 10 % a second one beside a matched one, 8 % bubbles and stubs. Of the 1423 missed ones, 37 % have all their arms drawn
and not tied, 28 % a delivered junction 3 - 10 m away, 34 % lack an arm. So the largest loss is the DECISION of a tie between lines, which the join takes by its cover radius, not the walk's reach. The lane
head's split / merge flags carry that decision: a node with flag 0.5 or more lies within 3 m of 93 % of the matched junctions and of 30 % of the false ties of the first class (ranking the two apart: area under
the curve 0.87; the wiring probabilities do not: 0.56 - 0.65). Keeping a tie only where it is flagged (the cut-off piece trimmed): junction F1 0.6607 -> 0.7150 (+0.054, 95 % +0.037 .. +0.071 over VAL's
scenes), P 0.808, R 0.641, topo F1 0.8439 -> 0.8413 (-0.0026), F1@1.0 and lanes found the same, dup_frac 0.0083. On the arm's tracer graph with marks: junction F1 +0.049, topo F1 -0.010. A rule, not learned;
the threshold is the read-out's own mark threshold; VAL was looked at before the gate was thought of, and both graphs of that check are one network's. A learned tie decision (a small
head on the walk's state, the two pieces' geometry and the flags, or the step saying itself where its line ends) would be a card of its own, after a probe shows it beats the flag.

**Seed 1, the same setting (2026-12-23):** the decomposition holds (1923 -> 2091 false junctions, 44 % two stretches tied, 36 % of the missed drawn and not tied), and the gate reads
junction F1 0.6330 -> 0.6926 (+0.060, 95 % +0.038 .. +0.079), P 0.800, R 0.611, topo F1 0.8403 -> 0.8381 (-0.0021, -0.0046 .. +0.0002), dup_frac 0.0109: the finding repeats on the
second network.

**The learned tie (`probe/tie_head.py`, 2026-12-23, diagnostic, no record):** a head of two layers (64) on each tie's geometry, the node tokens around it, the road head's ON and FORK
maps and the pyramid's feat2; labels: a ground truth junction within 3 m (`truth_graph`, which gives the scorer's junctions, 351 of 351 on 100 VAL frames). Per seed: its own network's
walks of 1573 / 1629 TRAIN frames (12376 / 13142 ties), features, size, epochs and threshold chosen on held-out TRAIN scenes (every fifth), VAL only measured. On TRAIN 86 % of the
ties are true, on VAL 64 / 62 %: the network walks its own training frames much more cleanly, so the head learns from an easier distribution than it is read on.

  | VAL | stored lines | the flag rule | the learned tie |
  |---|---|---|---|
  | seed 0 topo F1 / junction F1 | 0.8439 / 0.6607 | 0.8413 / 0.7150 | 0.8429 / **0.7287** (P 0.810, R 0.662) |
  | seed 1 topo F1 / junction F1 | 0.8403 / 0.6330 | 0.8381 / 0.6926 | 0.8395 / **0.7096** (P 0.806, R 0.634) |

The learned tie against the flag rule (paired): junction F1 +0.0137 (+0.0049 .. +0.0207) and +0.0171 (+0.0094 .. +0.0249), topo F1 +0.0016 / +0.0013. It passes the bar set
beforehand (beats the flag on both seeds, topo F1 not more than 0.010 lower), by little: most of the gain over the stored lines (+0.068 / +0.077 junction F1) is what the flag rule
already gives (+0.054 / +0.060). The held-out TRAIN scenes hardly part the variants (surrogate 0.861 - 0.874), and every variant, geometry and tokens alone included, read above the
flag rule on VAL's surrogate. It costs about 15 min of GPU and 5 min of CPU on a finished run, so it needs no training card of its own. Not done: a tie decision trained with the
network (the walk and the join it sits on are rules).

**The same head on the simpler lines, `tok2`'s tracer graph with marks** (`walk ... marks`, `E492.tok2_s0` / `_s1`; 2537 / 2625 TRAIN frames, 19741 / 20244 ties; the same choice):

  | VAL | graph with marks | the flag rule | the learned tie |
  |---|---|---|---|
  | seed 0 topo F1 / junction F1 | 0.8418 / 0.6523 | 0.8325 / 0.6998 | 0.8349 / **0.7197** (P 0.800, R 0.654) |
  | seed 1 topo F1 / junction F1 | 0.8414 / 0.6561 | 0.8326 / 0.7042 | 0.8339 / **0.7159** (P 0.805, R 0.645) |

Against the graph with marks: junction F1 +0.0673 (+0.0522 .. +0.0827) and +0.0599 (+0.0435 .. +0.0765), topo F1 -0.0069 / -0.0075. Against the flag rule: +0.0199 (+0.0100 ..
+0.0299) and +0.0118 (+0.0058 .. +0.0174). It passes the bar set beforehand on both seeds (junction above the marks graph with the interval above 0, topo not more than 0.010
lower). `tok2`'s graph with the step's OWN fork and merge points (`LANE_OWN`, E492: 0.8427 / 0.6785 and 0.8421 / 0.6765) is the better base without any head. The same head (trained on
the marks walks, applied unchanged) on that graph: 0.8372 / **0.7372** and 0.8359 / **0.7257** (junction F1 +0.0588, +0.0425 .. +0.0757, and +0.0492, +0.0355 .. +0.0635; topo F1
-0.0055 / -0.0062), above the flag rule on it (0.7014 / 0.7003 at topo F1 -0.010) by +0.036 / +0.025. Not asked for; VAL has been read often by now.

**The same rule on the DELIVERED lane graph** (`probe/ties_lane_graph.py`, links only, the run's own decode, which reproduces the record): junction F1 0.5760 -> 0.6419 on seed 0 and
0.5473 -> 0.6158 on seed 1 (P 0.55 / 0.52 -> 0.87 / 0.85, R 0.60 / 0.58 -> 0.51 / 0.48), but topo F1 0.8072 -> 0.7957 / 0.8012 -> 0.7872 and lanes found -0.022 / -0.023: worse than
on the lines, past the guard of 0.010. Not pursued here; a learned decision on that graph is a probe of its own.

## Conclusion
(VAL, 873 frames, 22 scenes, two seeds; `research judge --write` of 2026-12-23.)
- Question 1, the verdict: the lane graph KEEPS (TIE, +0.0047 topo F1, -0.0006 .. +0.0107, no guard broken). Teaching the tracer's step the walk against the travel and a seed head
  costs the delivered lane graph nothing.
- Question 2: the trained walk is NO CHANGE against `tok2`'s untrained one (seed 0 UP by +0.040 junction F1, seed 1 SAME), and the line graph is BELOW the tracer graph with marks
  (seed 1's junction F1). The line graph is well above the delivered lane graph on both seeds (topo F1 +0.037 / +0.039), but so is the tracer graph.
- Question 3: a frame of the lines costs 130 ms against 65 ms for the tracer graph (seed 0).
- Learned: the largest loss of the lines' junctions is the decision to tie two lines, not the walk; the node head's flags carry that decision (+0.054 / +0.060 junction F1 as a rule)
  and a small head on the ties adds +0.014 / +0.017 to the rule. The same holds on `tok2`'s tracer graph, the cheaper base: with the step's own fork and merge points and the head,
  junction F1 0.737 / 0.726 at topo F1 0.837 / 0.836. Diagnostics, no record. The walks' logs: `probe/tie_*.log`.
- A learned pointer on the frozen `tok2` networks builds the tracer's graph without the join radius, `part`, the stub cut and the marks, level with the rules on VAL
  (junction F1 +0.004 on both seeds): PLAN_top_down.md, "Pre-test on frozen features".
- What follows: no further training card for the walked lines as they are. A tie decision inside the network (T3 / T4 of PLAN_top_down.md) is a build of its own.
- The code of this experiment did not go into main (verdict TIE, D176(4): no switches of an arm that was not adopted). The tag lane_center/E494 holds it as the runs ran it; the
  probe scripts that import `line_readout` run on the tag's code with this folder's `probe/` copied in.

**Logs (D247, 2026-12-28).** The `.log` outputs that were below `probe/` are out of git: 38 files, unchanged and under the same names, in
`<runs>/lane_center/_kept/E494/`.
