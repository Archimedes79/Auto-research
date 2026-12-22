# Road tokens as the 4 m context of the lane tokens: detail plan

Status: 2026-12-01, revised after a card critic (verdict REVISE, four blocking points, all taken in: the arms, the prediction and the cost bar, R16 / D199 and the
missing decision row, the zero-initialisation against R1). 2026-12-02: coded on the branch `lane/road-tokens` (default off; tests; 60-step diagnostic runs of every arm on real data) and carded as E458 (`experiments/E458_road_tokens_context`); nothing is trained or started. Asked for by the owner ("Ja, Detailplan") after they drew the network
(`temp/road_dir_2026-12-01/graph/sketch_v2.png`, blocks numbered 1 - 15 below) and decided: block 5 one round, at most two; block 7 yes, with the features of the
road token above the lane token ("Ja, stimmt"); block 11 yes; blocks 12 - 15 yes (D200). Base: the standing champion E441.curves (D182, topo F1 0.7022 / 0.7072 on VAL).

## 0. In short
- **The change.** A coarse **road token set** on the pyramid's 4 m level (625 cells, one token per cell) gives every lane token the context "where do the ways go". The
  road tokens learn the road-level ground truth (D197) as a **cell graph**; the lane tokens read them by cross-attention (block 15) and by the features of the road token
  above them (block 7). The 4 m level gets one round of self-attention (block 5) whose result joins the 2 m node features (block 6). The spline tracer (block 11) is a later,
  separate card.
- **What is new against the champion.** The 4 m decoder level already reaches the node features (`pyramid.py`: `feat2 = cat(d1, pool(d0))`, `d1` takes `up(d)`), but only through
  convolutions. New is the global self-attention over the 625 cells, the road supervision, and the fusion with the road tokens.
- **Start as the champion.** Each new branch ends in one zero-initialised output projection (no extra scalar gate), so the network's lanes equal the champion's at the start.
- **Four arms, same recipe, same steps, one control.** `base` (the champion's stage 2 continued: the control), `ctx` (blocks 5 + 6: more context, no road tokens),
  `roadnosup` (all blocks, road loss weight 0: the architecture without the supervision), `road` (all blocks, road loss, road tokens pre-trained in phase R). The judge compares
  each arm with the control only; `road` against `roadnosup` (supervision), `roadnosup` against `ctx` (road-token architecture) and `ctx` against `base` (context) are
  read from a script beside it, never a verdict.
- **Training** is live stage 2 (`jlive_train`) for 9000 steps per run, about 1 h each (0.36 - 0.39 s per step in E441's stage 2 log); 4 arms x 2 seeds = 8 runs.
- **Before any training:** G0 oracle headroom (no training, first), G2 tests, G1 road-token probe (phase R), a cost gate. Training of the arms waits for the clean-GT
  condition of D195 / D198.
- **What would make it a champion:** KEEP (gain of at least 0.010 topo F1 with an interval above 0, both seeds, no guard broken) at a cost of at most +1.0 ms per frame; a KEEP at
  a higher cost goes to the owner with the numbers. The prediction is lower than that (section 5): the plan expects a TIE.

## 1. What binds this plan
- **D195 / D198, ground truth first:** no further training step of D190 before the lane GT is clean and shown; the parted form of D198 is on `lane/split-spline`, not in main. The arms
  train on the lane and road GT that stand when they start (pinned by signature, section 5), both arms on the same; code, tests, G0 and G1 do not touch the lane GT.
- **D196 / Q-2026-12-01d:** whether E443.e2e becomes champion is open; the base is the standing E441.curves.
- **D199 / R16 (attacked):** R16 says the road output changes nothing of the lanes and D199 keeps the lane output unchanged. This plan changes the lanes: they read the road tokens and
  the 4 m context. The road OUTPUT (pixel layer + tracker, 2 + 4 m) stays as it is and stays the precise road-level graph; the road tokens are context, not a second delivered
  road graph. The card names R16 in its Design delta and D200 is the decided row (the owner's sketch decisions).
- **R1 and its gap.** The new blocks have no hard step; the number of rounds is fixed. The lane loss reaches the road tokens (no stop-gradient in the main arms). **Named gap:**
  the heads of block 12 (exist, direction, flags, offset) and block 14 (the cell wiring) are read by the road loss only; the lane loss reaches blocks 5, the road token embedding,
  block 13 and the keys and values of block 15, not those heads.
- **R3:** cost in ms per frame; **R4 (attacked):** the road tokens are a second token set (the lane wiring stays attention over one lane token set), and R4 records that a
  TIE that is slower than +1.0 ms per round is not adopted. **R5:** softmax wherever a selection can be one (the road successors are a set, so a per-neighbour sigmoid there).
  **R6 (attacked):** the new blocks sit before the cached tokens of stage 1, so they train live in stage 2 only.
- D174: the code goes into a worktree (`lane/road-tokens`), default off with tests, into main after `research tests lane_center`. No TEST, no push, no adoption (D171, D184).

## 2. The sketch on the code
Zero-initialisation rule: the last layer of every new branch that adds to an existing tensor starts at 0; nothing else starts at 0 (a zero gate in series with a zero
layer receives no gradient on either).
| # | block of the sketch | where | new / existing | start value |
|---|---|---|---|---|
| 1 - 4 | pyramid, 1 / 2 / 4 m | `net/model/pyramid.py`: `stem` 1 m, `e1` 2 m, `e2` 4 m; decoder `feat4` (144 ch, 25 x 25), `feat2` (144 ch, 50 x 50) | existing, frozen in stage 2 | as the champion |
| 5 | self-attention on 4 m, one round | new `net/model/context.py::ContextAttn`: 1x1 projection of `feat4` to d = 64, 625 tokens, one pre-norm self-attention layer with a learned relative-position bias, residual | new | random; the layer's residual output is used by 6 and 12 |
| 6 | append + convs | concatenate `feat2` with the upsampled result (50 x 50), two convolutions, a zero-initialised output projection (-> 144) added to `feat2` before the node head's neighbourhood attention | new | projection 0 |
| 7 | lane token + features above | `qnodes.NodeHead` outputs unchanged; the road token of the parent 4 m cell of each 2 m cell (64) is added to the cell token through a zero-initialised Linear at the input of the node head's neighbourhood attention, so existence and TopK see it | new input | Linear 0 |
| 8 - 10 | TopK, lane self-attention (3 layers), connection estimate (wiring softmax, none slot) | `lane_net.py`, `jtoken.JTokenHead` | existing, unchanged | as the champion |
| 11 | spline node tracer up to the uncertain region | not in this plan: its own card after this result (the road tracker `net/model/road.py` is a starting point) | later | - |
| 12 | road tokens | new `context.py::RoadTokens`: per 4 m cell an embedding (64), exist, 16 direction logits (multi-label), flags (fork, merge, crossing), an offset (+-2 m, tanh) | new | random |
| 13 | road self-attention | one layer (d = 64, 4 heads), relative-geometry bias | new | random |
| 14 | road connection estimate | per cell a sigmoid over its 8 neighbour cells (the successor set); delivered nowhere: a training signal and a diagnostic | new | random |
| 15 | cross-attention fusion | new layer in `JTokenHead` before its layer 1: the 512 lane tokens are the queries, the 625 road tokens the keys / values (+ a Fourier code of their position, + a geometry bias of relative position and heading), one layer, a zero-initialised output projection added to the lane tokens | new | projection 0 |

Where the new modules run: `LaneNet.tokens`, `LaneNet.from_checkpoint`, `lane_predict` and the cost path all build them from the checkpoint's args. `lane_cost.py` is in the
evaluator hash (`adapter.py`): it is not touched. Reserved names and layers stay as they are (`from_args` only in `qgraph.py` / `lane_net.py`, `net/prep < net/model < net/loss
< training`, a loss module imports names only).

## 3. The road tokens' targets: a cell graph
Derived per frame from the road-level GT r2 (roads, `conn`, `curves`; store `road/9ad1d4ce30-r2`, 34 149 keyframes): every directed line (roads and the connection curves through
crossings) is walked every 1 m and cut where it leaves the window; the 4 m cells it visits, in order, give the cell graph.
- **exist**: a line passes the cell. **direction bits**: the headings of the lines in the cell in 16 bins, several bits possible. **offset**: from the cell centre to the nearest line
  point (+-2 m). **flags**: *fork* (two or more successor cells), *merge* (two or more predecessor cells), *crossing* (two lines whose headings differ by 45 degrees or more).
  **successors**: a vector of 8 bits per cell, one per neighbour cell that follows along any line through the cell.
- Why a cell graph: a 4 m cell at an intersection holds several roads; multi-label direction bits and a multi-successor vector carry them without slots, and the exact geometry stays
  with the pixel / tracker head.
- Loss (`net/loss/loss_context.py`): focal BCE on exist, BCE on the direction bits and flags at existing cells, L1 on the offset at existing cells, BCE per neighbour for the
  successor vector. A set of successors is not a selection, so no softmax and no none slot (the "any" form of the champion's wiring loss, E437, cannot learn a set).
  Initial weights 1 / 1 / 0.5 / 1 / 1; no tuning on VAL.
- To measure first (G1): the share of cells with a road, with two or more lines, the mean number of successors; the design changes only if crossing cells are so common that the
  8-neighbour vector cannot hold them.

## 4. Training
- **Start.** The E441.curves stage-2 weights (head + node head, `--head-run` and `--b-state-from` work for the existing keys); B' frozen as in the champion. More is needed than "a small
  option": `jlive_train` refuses new head keys other than `amap_*` and loads `b_state` strictly, and `LaneNet.from_checkpoint` is strict too; `params` and `StepHook` have no group for the new
  modules (no clip, no lr multiplier), `RECIPE` lacks their keys (so `check_start` would not catch another recipe), and the `export` check `moved` and the checkpoint keys must list them.
  These are part of WP4, each default off.
- **Phase R (arm `road` only).** The road tokens (blocks 5, 12 - 14) are first trained alone on the frozen pyramid against the cell graph (this is G1, the probe); the arm `road` starts its
  stage 2 from those weights. `roadnosup` starts the same blocks at random, with road weight 0 for the whole run. The difference of the two arms is the supervision: the pre-training and the
  joint road loss. The phase's steps are counted in the card (they are the road tokens' own, not the lane head's).
- **Stage 2.** The champion's live recipe: the token loss with the head's none weight, B''s node loss without its position term, the link curve loss (D182), batch 8, lr 1e-4 for the
  existing modules, one cosine schedule with warm-up, per-group clipping; **9000 steps** for all arms (the champion's stage 2 had 3000; a random-initialised attention module at lr 1e-4 for
  6000 steps against the road head's 18 500 steps at batch 16 is probably under-trained). The new modules form their own parameter group (clip, lr multiplier named in the card, one value for
  all arms, no tuning). The arm `road` adds the road-token loss (weight 1).
- **Data order.** A head seed different from E441's (it is 2: the same seed replays E441's batch order), the same in every arm; the continuation restarts a cosine schedule with warm-up, so
  `base` is not E441 continued without change, which the validity clause (section 5) reads.
- **Data.** The road GT per frame loaded by token name next to the live batch (`RoadData`-style); the frames and their order are those of the E365 cache.
- **Compute.** 0.36 - 0.39 s per step (E441's stage-2 log), 4 - 6 GB (`gpu_mb` set for the new arms); about 1 h per run, 8 runs; two GPU slots allowed.

## 5. The experiment (the card, written with `research new` after this plan's gates)
- **Question** (VAL, through the system's judge): does the road-token context (arm `road`) raise topo F1 against the same stage 2 without it (`base`) without breaking a guard (junction F1, F1@1.0,
  lanes found)?
- **Arms, seeds, control:** `base` (control), `ctx`, `roadnosup`, `road`; seeds 0, 1; an attribution arm `road_stop` (the lane side reads the road tokens detached) only if `road` shows a gain.
- **Prediction** (a number the judge scores): **+0.005 topo F1**, range -0.005 to +0.02; junction F1 +0.01, range -0.01 to +0.05 (guard 0.01 in `problem.json`). The comparable context and input
  cards ended in TIE: E431 -0.004, E432 +0.0012, E439 +0.0009, E437 +0.0026, E392 +0.007 (`ledger.csv`). A KEEP needs a gain of at least 0.010 with an interval above 0.
- **Mechanism not engaged** (read beside the verdict): the output projections of blocks 6, 7, 15 end with a weight norm below 1e-2 of their start-to-end change, or the fusion's contribution
  is under 1 % of the lane token's norm on VAL, or the attention mass on road tokens stays at the uniform value. Such a run is a TIE and is reported as "not engaged", not as a refutation of
  the idea.
- **Kill rules** (as the other stage-2 cards): the head's loss after step 500; finiteness; in arm `road` the road-token loss not below 0.8 of its first-200-step mean by step 1500; gradients at the
  new tensors per section 6 G2(b).
- **Validity:** `base` stays within 0.010 topo F1 of E441.curves (as E444 requires); the card pins the lane signature, the road signature and the code hash; a GT change after the start is a new
  experiment (the road store r2 is derived from lane l6.2, and D198's lane GT would need its own road store first, hours of generation).
- **Diagnostics read beside, no verdict:** topo / junction F1 split by intersection or not; VAL near / far from TRAIN (the frozen perception saw the VAL places); the engagement numbers above;
  the cell-graph F1 of the road tokens; ms per frame; the oracle headroom closed. VAL serves the gates and the verdict; no choice is tuned on it.

## 6. Gates (diagnostics: they decide whether to start, never the verdict)
- **G0, oracle headroom (no training, CPU, first).** On the champion's stored VAL predictions (`E441.curves_s0/token_val_live.pkl`: per frame `pnone`, `ptype`, `cand` = a dict `src, dst, p, long,
  a, b`, and `rec`): `cand` holds only links with p of at least 0.05, and the mass of the stored links plus the none slot averages 0.96 (minimum 0.49 in the first 60 frames), so a re-pick by
  renormalising the allowed links is an approximation, stated with the result; `rec` is already thresholded (the D115 read-out: 0.3 / 0.2 / 0.6). Split the wrong links of the delivered graph (wrong
  way, across unconnected carriageways, wrong turn at an intersection, inside one carriageway where the road level cannot help). Then oracle use: forbid the links that a road-level graph does not allow
  and re-pick, scored by the evaluator, with three road levels: **true exact**, **true coarsened to the 4 m cell graph** (a link is allowed when the cells of its ends are connected in the cell
  graph), and **the existing road head's delivered graph** (turns .759, far .556; R16; seed 0, `road_d199/full/road_val_graphs.pt`), the realistic filter. Go on at +0.02 topo F1 or +0.05 junction F1
  for the coarsened level; report the predicted level beside (it is what a road token can reach). Below the threshold the plan stops here.
- **G2, tests (free):** (a) with every output projection at 0 the lane output equals the champion's bit for bit; (b) with the output projections set to small non-zero values (or after one optimiser
  step) every new tensor except the named gap (section 1) receives a gradient from the lane loss, and the kill rule "no gradient" applies to the output projections from step 1 and to the interior
  tensors from step 50 (the existing `test_e2e_reach.py` asserts the groups `{"head", "b"}` and loads the old `runs/e372_s4_s0`: it is rewritten); (c) the cell-graph target builder on small
  synthetic roads (a straight, a crossing, a fork, a line leaving the window); (d) no GT key reaches the new blocks' inputs; (e) a champion checkpoint loads strictly into a network with the new
  modules switched on, and into one with them off.
- **G1 = phase R, road-token probe:** train blocks 5, 12 - 14 alone on the frozen `feat4` against the cell graph; compare its cell graph (exist F1, successor-set F1 at 0.5) with the cell graph of the
  existing road head's delivered graph (seed 0 only, a by-hand scratch artefact; recreate it from `road_eval` if it is gone), coarsened the same way; go on when it is not worse by more than 0.05. Report
  the variant with the 2 m features pooled into the cell beside it (R16 measured 4 m alone worse at pixel level: .91 / 0.44 m against .94 / 0.33 m for 2 + 4 m); the sketch's own form is 4 m alone.
  Trains the road level only (road GT r2, reviewed under D197), not the lane level.
- **Cost gate:** ms per frame of the champion network and of the arm network in the same session on an idle GPU (E441.curves was recorded 23.5 ms idle in Q-2026-12-01d, E435.champ 21.4 ms quiet): the bar
  is +1.0 ms in total for blocks 5, 6, 12 - 15 (the bar that E392 missed per round); above it only a gain that pays for the cost goes to the owner.

## 7. Work packages and order
1. WP0: worktree `lane/road-tokens` from main (WSL git).
2. **WP2, G0, first** (scripts under `temp/`, numbers into the card), in parallel WP1 (cell-graph targets + their test, `net/prep/road_cells.py`, `ar-coder`). If G0 fails, stop and report; nothing
   shared is changed before G0.
3. WP3: the modules (`context.py`, the `NodeHead` input, the `JTokenHead` fusion layer, `lane_net` option `ctx`, checkpoint keys) with G2's tests, including the rewrite of `test_e2e_reach.py`; it changes
   shared code (`qnodes.py`, `jtoken.py`, `lane_net.py`), so an `ar-critic` code review before anything uses it.
4. WP4: the loss module, the trainer changes of section 4 (default off), the loader extension, the config block `ctx` in `base.json` (off).
5. WP5: G1 (phase R), the cost gate. If G1 fails, stop and report.
6. WP6: the card (`research new`), `ar-critic` on the card, `research check`.
7. WP7: the runs after the clean-GT condition; judge; the report with a numbers critic.
8. Later: the tracer card (block 11); the cheaper comparator "the existing road head's output as context" (E432's reading of the pixel maps was a TIE) if G0's predicted level shows a gain; a decision
   whether the road tokens replace parts of the road head.
Merge: `research tests lane_center` (and `--all` before the merge), `git merge --ff-only`; the new test files need the owner's grant to be listed in `problem.json` (the same open question as for
`test_road`).

## 8. What speaks against it
- The headroom may be small: topology is bounded by the detection (TP08: the true topology on predicted lanes lifted TOP_ll from 7.2 to 7.5), link heads that learn tied the rules (E42 - E56), the
  iterative wiring gained +0.007 (E392), and E431, E432, E437, E439 ended in TIE. G0 exists to catch this before anything is built.
- A TIE that is slower is not adopted (R3, R4): the best outcome the plan predicts cannot become a champion; the cost bar and the champion rule are stated in section 0.
- The 4 m information already reaches the node features through the decoder; the road tokens may add nothing beyond what `feat2` holds.
- R4: a second token set; R16 / D199: the lanes now change with the road side.
- The fusion output may stay near 0 (the lane head ignores the road tokens): the engagement numbers read it.
- Location memorisation: the frozen perception saw the VAL places; the road tokens train on TRAIN places; a gain only near TRAIN would not count (near / far split).
- Stage-2-only training may be too short for a new self-attention even at 9000 steps; a longer run is a new card.
- The 4 m cell graph is coarse at crossings; the targets are checked in G1 before any lane-side change.
- The lane GT may change under D198: the arms train on the same pinned GT, a change after the start makes a new experiment.

## 9. For the owner
1. One road token per cell with multi-direction features (the plan) or several slots per cell.
2. The lane loss reaches the road tokens (the main arms, R1), the detached arm only as an attribution.
3. The base is E441.curves while D196 / Q-2026-12-01d is open.
4. G0 and G1 before the lane GT of D198 is clean: they touch the road level and stored predictions only.
5. The cost bar (+1.0 ms) and the champion rule of section 0.
6. The grant to list the new tests in `problem.json` (with `test_road`, still open).

## 10. As coded (2026-12-02)
- Branch `lane/road-tokens`, card E458, arms `base`, `ctx`, `roadnosup`, `road` (the arm name takes lower-case letters and digits only), seeds 0 / 1, 9000 steps, the new modules' lr x 3 (one value for every arm, not tuned on VAL), phase R 4000 steps inside the step `stage2` of the arm `road` (no new step in `problem.json`).
- Block 7 is realised inside the same zero-initialised map fusion as block 6 (`MapFuse`: the road token of the 4 m cell above is a third input next to feat2 and the context), not as a separate Linear after the node head's input convolution: the same place, the same zero start, one parameter block fewer, `qnodes.py` untouched.
- The loss module is `net/loss/loss_context.py` (the layering test pairs `loss_<x>.py` with a model module `<x>.py`); the targets `net/prep/road_cells.py`. Fork and merge flags: a fork is two visits of a cell that go the same way (headings within 45 degrees) into two or more different cells, not any two successors (that would flag every cell of a two-way road and every crossing); the literal reading is reported beside as `fork_any` / `merge_any`.
- First measurement of the targets (200 TRAIN frames, road store 9ad1d4ce30-r2): 12.9 % of the 625 cells hold a road, 1.12 successor bits per road cell, fork / merge / crossing flags on 4.5 / 4.5 / 4.1 % of the road cells.
- New parameters: 0.234 M (context module, mode road) + 0.018 M (cross-attention); 60-step diagnostic runs on a busy box: base 0.39, ctx 0.56, roadnosup 0.45, road 0.44 s per step, 4.1 - 4.6 GB allocated.
- **Revision after the card review (2026-12-02, `ar-critic`: REVISE, taken in).** The card E458 holds two arms, `base` and `road`, plus the reference `champ` (E450.champ): the owner's question is road against base, a TIE is expected, and a judge needs a finished run in every arm, so the attribution arms `ctx` and `roadnosup` (coded) wait in a second card that reuses `base` through `from` and starts on a gain or a trend: 4 runs, about 4.7 GPU hours. G0 has a pre-registered rule: go only if the road head's delivered graph gains +0.010 topo F1 (seed 0) or the 4 m coarsened true graph +0.030 (both seeds, the same sign), or +0.05 junction F1; the card is otherwise closed with the numbers. `rule.max_seed_spread` 0.01; a claim for the champion needs a gain over E441.curves itself; phase R is a diagnostic, not a gate; the cost is read in a quiet-GPU session after the runs; the engagement numbers are logged (`fuse_ratio`, `fuse_att_max`, `proj_norm_fuse`, `proj_norm_rfuse`) and an ablation copy is made by `tools/diagnose/ctx_ablate.py`.

## 11. G0 result and closing (2026-12-02)
The gate G0 of section 6 failed by a wide margin and the card E458 is closed before its start (`experiments/E458_road_tokens_context/experiment.md`, Conclusion; `g0_result.md`). As specified, a road level used as a link filter loses 0.12 - 0.19 topo F1 (the test "the token lies on the road graph" fails for 27 - 31 % of the kept tokens and removes a quarter to a third of the right links); with tolerant tests the effect is 0.000; the ceiling of deleting every wrong delivered link is +0.009 / +0.011 (0.6 % of the links go the wrong way, 10.9 % lie where the lane GT has nothing); adding right links is held back by the scorer's duplicate guards; a road-gated threshold lowering beats its own no-gate control by 0.000 - 0.002. Not measured, and still open: road tokens as a soft context for node existence, position or type, and for the wiring's features (blocks 6, 7, 15); 4.5 % of the GT length has no stored candidate link and needs nodes the head does not have. The code stays in main, default off (the sigma chain builds on `context.py`). Open question Q-2026-12-02t: start E458 anyway? Recommendation: no.

## 12. On the pyramid of Experiments I: the cards, the measurements, the queue (2026-12-02)
The owner's order of 2026-12-02 ("prepare the experiments here, code them, put as much as possible into a queue, build on the pyramid of the sub-chat of Experiments I"). The pyramid plan (`PLAN_pyramid.md`, version 3, written by the chat that hosts `pyramid.py`; a copy under `temp/p0_gt_2026-12-01/` until they commit it) is the contract this chat builds on: the ports `feat2` / `feat4` keep their channel count 3 w and their names whatever the structure option does (rule 3b); this chat's `Context(c4 = c2 = 3 w)` reads `feat4` (block 5) and adds its fusion to `feat2` before B''s node head; with the pyramid's options off the stored dictionary comes back value for value, so nothing here changes.
- **E463 (carded, queued): the 4 m context, blocks 5 - 7, on the one-run recipe of E456, stored pyramid.** One new arm `ctx1` (`--ctx attn`, one round, no road tokens, no road GT) against E456's own `live15k` (the control is reused, `from`), 2 seeds, about 4 - 5 GPU hours. Code: one refusal relaxed in `jlive_train` (`--head-init random` takes `--ctx attn`; `--ctx road` stays refused), tests, branch `lane/e462`. It answers the part of E458's question that G0 did not touch (the soft use on the node side, without any road data) and is the B side of the hand-off rule of the pyramid plan ("attention in stage 2, trained by the lane loss, against attention inside the pyramid, trained by the pixel losses").
- **E464 (planned, not carded; refined with a gate and a control in section 13): the same on the winner of E461 as the mixed card of the hand-off rule** (arms: the winner's pyramid with a random head `baseP`, `ctxP` = baseP + blocks 5 - 7; if E461's winner carries attention at 4 m inside, `ctxP` is "more of the same" and the card reads whether stage 2 still adds anything). It needs: E456's verdict (the one-run recipe works), E463's result, and the pin of the winner. **Their answer (2026-12-02, the pyramid chat): the code (`pyr_top.py`, the options of `PyramidHead`, `args['pyr']`, `qgraph_train --pyr`, `evaluation/pyramid_review.py`) is on their branch `lane/pyramid`, uncommitted, and goes into main only after `research tests lane_center --all`; their arms in the lab are scratch (WSL disk, not durable, not pinnable); a pinnable pyramid is the `model.pt` of a proper stage-0 run (`args['pyr']` inside, sha256 in the card record) made after the lab picks finalists; the winner is declared by E461's conclusion (arm, pyr options, run folder, sha256, numbers), committed to main, plus one message to this chat; a DECISIONS row only if the owner decides it. Any structure that changes feat2 / feat1 / feat05 / road2 / centre1 (every `no8` and finetuned arm) needs a new node stage: at least phase 3, for a matched base the whole e293 part (phases 3 4 5 6 9, about 19 min by their estimate, unmeasured) with the phase-3 gate (node precision / recall within 2 m, 0.75 / 0.5); they measure whether phase 3 alone restores the node F1. So E464's `b_state_from` is the e293 output of the winning pyramid (its `model.pt` carries `args['pyr']`), not the stored B'; with a random head the node head question disappears only for the node head, not for the perception it reads. Ports: `feat2` / `feat4` keep 3 w channels and key names, the default is the stored dictionary bit for bit.** Until that message nothing is pinned here; nothing of `pyramid.py`, `pyr_top.py`, `qgraph_train.py` is touched. N2 uses their review tool when it is committed (`evaluation/pyramid_review.py` of their branch, options `--run`, `--state` and `--n 300`; named here without the command line because the module is not in main yet).
- **N0 (done, CPU, scratch `temp/b_pyr_2026-12-02/n0.py`, stored lane GT, VAL 873, the table's own `supp` flags, nothing of the evaluator edited).** GT nodes per frame today mean 180 (p90 288, max 346); with one node per cell and the connectors inside intersections (B1) mean 265 (+47 %, p90 428, max 637); with one slot per travel direction in a cell without a node today (B2, an upper bound) 275, that is only +3.5 % over B1. Frames above K: B1 7.4 % above 512, 8.0 % above 480, 13.5 % above 384, 46.6 % above 256 (today 0 / 0 / 0 / 15.8 %; these are GT nodes, not predicted tokens: the earlier "46 % of VAL frames fill 512 tokens" counted the model's TopK). Cells holding connector points inside intersections: mean 106 a frame (about 40 % of the occupied cells), 80 % of them hold no node today (the suppression). Of those cells 8.2 % hold two or more travel directions (30 degrees apart; three: 1.2 %, four or more: under 0.1 %), but 28.3 % hold two or more pieces (overlapping connectors of the same heading, as in E273's 18.5 % / 4 % with the connectors kept). Reading: one node per cell is enough by heading (92 % of the inside cells have one direction), slots by heading (B2) add little; B1 needs K above 512 on about 7 % of the frames (a TopK budget of about 640 covers the max).
- **N1** (the label `amb` against the observed miss) is not done. **N2** is the pyramid chat's U3 review; this chat reads their tool and does not rebuild it.
- **The queue.** `temp/b_pyr_2026-12-02/queue.py` (scratch, the standard library, WSL): it waits until E456's two runs are scored, the file `E463.accepted` exists (the card critic's acceptance, D205), the card is committed in main and `research check lane_center E463` is clean, then calls `research start lane_center E463`; it starts nothing twice, stops nothing, ends at its deadline (40 h) or when E456's control fails (BLOCKED). It is not a launcher of its own: the start is the system's `research start`, the scheduler keeps the memory slots (two GPU slots in all, other chats' cards queue beside it without priority).

## 13. The two designs of the 4 m context, fused (2026-12-02, the owner: "discuss the design and fuse it")
Read against `PLAN_pyramid.md` version 3 (sections 1, 5d, 5e, 7) and the code of their branch `lane/pyramid` (`pyr_top.py`, not in main). Nothing of E463 changes: it is the add-on cell of the table below and stays as carded and queued.
- **One function in two homes.** The pyramid's `Top` (stage 0, the pixel losses and the node phases; the output is added to `feat4`, the decoder carries it down to 2 m) and this chat's `ContextAttn` + `MapFuse` (stage 2, the lane loss; the output is added to `feat2`) are the same block: tokens of width 64 on the 25 x 25 cells, 4 heads, a learned bias per relative offset, a Fourier code of the cell, pre-norm rounds, an output that starts at zero. They differ in two details (`Top`: an optional 3 x 3 token embedding and a Mix-FFN, a depthwise 3 x 3 between the feed-forward's linears; `CellSelf`: a linear embedding and a plain feed-forward) and in what follows: in `no8n144x2` the neck, the two rounds and the decoder's `d1` with its 3 x 3 convs on [4 m context, 2 m skip] are blocks 5 - 7 built in; `MapFuse` is a second top-down path.
- **What each home costs and what it can show.**
| | built in (`no8n144x2`, E461) | add-on (`--ctx attn`, E463) |
|---|---|---|
| trained by | the dense pixel loss, then the node phases (stage 0 / e293) | the lane loss only (stage 2, the pyramid frozen) |
| cost against the stored pyramid | -0.9 % FLOP (9,273 against 9,354 MFLOP), -30 % parameters | +738 MFLOP (+7.9 %: `ContextAttn` 154, `MapFuse` 584), +34 ms a step measured, +9 % |
| result so far | pixel maps within 0.003 F1, node F1 +0.001 (PLAN_pyramid 5d, 5e) | not run |
| what it can show | whether context helps the maps and the node decode (it does not so far) | whether the graph (links, junctions) wants context that the pixel loss never asked for |
| standard of the one-run rule | judged from scratch in the lab; a design claim needs the full chain | rests on a stored, partly trained pyramid: an impression until the chain is repeated from scratch |
- **Rules of the fusion** (agreed with the pyramid chat on 2026-12-02, who agreed to all four; (1) with the change named in it). (1) One implementation: after `lane/pyramid` is in main and E463 is scored, `context.py` takes `RelBias` and the round from `pyr_top.py` (one way: context imports pyr_top, never the reverse; one writer per file stays), for NEW cards only. The pyramid's round always has the Mix-FFN (keys `f1`, `f2`, `dw`); `CellSelf` has a plain feed-forward (keys `ffn.0`, `ffn.2`). No key-compatible layout is built: E463's checkpoints stay readable by E463's own frozen code snapshot, and a card made after the unification is read within itself, never against E463's numbers as "the same module". (2) One budget of rounds: D200's "one round, at most two" counts the rounds at 4 m over both homes, pyramid rounds R plus `ctx_rounds` at most 2; `--ctx attn` on a pyramid with R = 2 (`no8n144x2`) is refused in `parse_args` (its context is built in), on R = 1 it may add one. The cap is D200's default; the owner's word "loop" (Q-2026-12-02t) is still open, so it is not a finding. (3) No second top-down path: the add-on exists to ask whether the lane loss wants context that the pixel loss did not give, on the pyramid that has none; on a pyramid that carries it, `MapFuse` would repeat the decoder for 584 MFLOP. (4) Ports as PLAN_pyramid rule 3b: the context reads `feat4`, writes `feat2`, widths `3 w` from the pyramid's args, the pyramid's signature is pinned in the card.
- **E464, refined (a card only after the gate).** Gate: E463 is scored and its verdict is KEEP (see the last bullet); E461's pixel review and node gate of the winner are in main; the winner and the reference have both run the node phases of e293 (3 4 5 6 9) from scratch at the lab's length. Lab pyramids are about one F1 point behind the stored B' (PLAN_pyramid 5e), so E456 is not their control; the control is the lab reference. Arms on E456's one-run recipe, random head, two seeds each: `P0` the lab reference pyramid; `P4` the winner; and `P0ctx` = `P0` + `--ctx attn` one round. At equal rounds the reading is `P1` = `no8n144x1` (no 8 m, neck 144, ONE round at 4 m; the pyramid chat queued its full lab chain at seed 0, ready about 17:30) against `P0ctx`; `no8n144x2` has two rounds and is compared with `P0` only. Every E464 number is read "under the lab recipe" (3000 TRAIN frames, 11000 steps at batch 4 with the dense loss from scratch, then the real phases 3 4 5 6 9 with the node head initialised from the stored B'), never against the stored B' or E456. Sources, seed 0, not pinnable until E461's conclusion (no sha, scratch recipe): `runs/lane_center/pyrlab/ref_scratch_s0_s0_e293/model.pt` and `.../no8n144x2_scratch_s0_s0_e293/model.pt` (state + `args['pyr']`, built with `qgraph.from_args`; node gate within 2 m: no8n144x2 0.918 / 0.899, ref 0.920 / 0.897); seed 1 of both about 16:00 - 16:30. Until `lane/pyramid` is in main (it waits behind `lane/sigma-chain`; the owner and the lead decide that merge, after E453 / E459), `pyr_top.py` and `pyramid.py` are readable on `lane/pyramid-on-sigma`. Cost: `P0`, `P4`, `P1` with two seeds are 6 runs, with `P0ctx` 8, about 12 - 20 GPU hours (2 - 2.5 h a run on a quiet box), plus the node phases of the arms.
- **If E463 is a TIE or a CUT**: the add-on home is closed for the lane score, as G0 closed the link filter; E464 is not carded; block 5 in the pyramid is then chosen by simplicity (`no8n144x2`: -30 % parameters, FLOP-neutral) and by Experiments I's own card (E460), not by a lane gain, and `context.py` stays default-off. **If E463 is a KEEP**: the question is the home; E464 as above, and the cheaper home wins at equal score (built in: no 738 MFLOP).
- **Corrected 2026-12-02 evening, before E463's seed 1 was known:** the text named two gates (a `P0ctx` arm from +0.005, but no E464 at all on a TIE). The stricter one holds: E464 only on a KEEP. Seed 0 alone (+0.0077 topo F1) lies between the two, so the choice was made with that number seen. **One more blocker, not in the text above:** stage 2 refuses a B' other than the one its token cache was made from (`lane_live_data.check_run_sha`), so a lab pyramid needs a token cache of its own per seed, or a trainer option that takes only the frame order from the stored cache (recommended; written on top of `lane/pyramid` once it is in main).
- **Result (2026-12-02 evening):** E463 is a TIE, +0.0050 topo F1 [+0.0023, +0.0079] on VAL (its card's Conclusion). So E464 is not carded and the add-on home is closed for the lane score. The earlier second wording would have admitted `P0ctx` (lower end above 0, module engaged); the owner may overrule.
- **Overruled the same evening (D208):** the owner: pursue E464. The earlier wording holds: E464 has `P0`, `P4`, `P1` and `P0ctx`; the stricter gate and "not carded" above no longer hold. The card is written once the pyramid code is in main; the other gate items (E461's winner in main, the node phases of reference and winner) stand. **The data-path blocker needs no code** (correction of the recommendation above): the trainer option would not be enough, because the predict step also finds B' through the cache's ident (`lane_dump.check_b`) and would refuse the run after training. The route is a real token cache per lab body, made by the existing `tokens` step (about 5 GPU minutes a run): the body as `runs/<name>_s<seed>/model.pt`, `stage1.ident` = `<name>`, `tokens.enabled` 1. Checked on CPU: main loads the lab reference body.
- **The route executed (2026-12-02, after D209; scratch `temp/b_pyr_2026-12-02/e464_route.py`, `e464_mem.py`; 4 TRAIN and 4 VAL frames, nothing trained, nothing written to the run root).** The `tokens` step's own build from the lab reference body (code of main) and from the lab `no8n144x2` body (code of `lane/pyramid-on-sigma` at 8332167b) writes caches whose `meta.json` leads stage 2 and the predict step to that body (`b_run`, the sha check, `base_b`). The reference body's tokens by main's code and by the branch's code are bit-equal (44 arrays per split). Peak GPU memory of the step on 16 VAL frames: 0.47 GB reserved for either body, so the card sets `gpu_mb.tokens` 1200 (`problem.json` names none). **To check after the merge:** `lane/sigma-chain` and `lane/pyramid-on-sigma` are 35 commits behind main (merge base 5117ce14) and their `jlive_train` has neither `--head-init random` (E456) nor, on it, `--ctx attn` (E463), which every arm of E464 needs.
- **E464 carded, not started (2026-12-03, the owner: "prepare the experiments so that they only need to be executed").** Card, code and checks are on the branch `lane/e464` (main plus `lane/pyramid`; nothing merged into main): `experiments/E464_pyramid_context/experiment.md` there. The card's question is the structure as a whole, not the attention alone (the no-8-m bodies differ in more than the attention, and the node phases of e293 freeze the pyramid: the built-in blocks see the lab pixel loss only). It does not follow the gate above in two points (no wait for the merge, no E461 conclusion): a start needs the owner's explicit decision on these and on the scratch, partly trained bodies, as a row in `DECISIONS.md`. Execution: `temp/b_pyr_2026-12-02/run_e464.sh` (missing lab bodies, copies, gates and sha256 into the card, check, start).

## 14. After E473: where the road level stands, and the road output measured again on base v2 (prepared 2026-12-18, run in the night to 2026-12-19; the lane score read near / far on 2026-12-19)
Written by the chat "Experiment II Road and lane level", which follows the chat of sections 0 - 13 (that chat ended with the repository loss of 2026-12-08; its notes are
`D:\Auto-research\archive\repo_loss_2026-12-08\notes\chat_II.md`, the map check's `...\notes\experimentalsystem.md`). The owner, 2026-12-18: "Prepare it".
- **Closed since section 13.** E464 was dropped (D213). E473 (a road graph beside the lane graph with joint attention; tag `archive/lane/road-joint`, not in main): the lanes tie
  the champion (+0.0070 blocked, +0.0060 open), the exchange earns nothing, the road graph has F1 0.93, path score 0.80 - 0.82. OpenStreetMap as a filter or link chooser on
  the lane output (by hand, 2026-12-08, E477.forkall's stored links): -0.0025 / -0.0024 topo F1, it allows about 95 % of the wrong links. So the road level as help for the
  lanes is closed three times (G0 of section 11, E473, the map filter). As an output it stands (R16), and the map agrees with the road-level GT on VAL (98.2 % of the road
  length has an arc driving the same way, 95.6 % of the connections are a legal way). The predicted road graph against OpenStreetMap: the owner, 2026-12-07, "Nicht jetzt".
- **Why measure again.** Every road number is of 2026-12-01 / 12-06: the road head on E441.curves_s0 (one seed, by hand, a champion since replaced, its files lost) and E473's
  road nodes. Both were read with a `turn_pairs` that counted pairs of places with no way between them (fixed in `road_eval` since): their `turns_found` (.759, far from TRAIN
  .556; E473 0.79 - 0.81) are too low and were never measured again. Since then the read-out was rebuilt for the lane tracer (the join, the second pass, the speed; the road
  settings `DECODE` hold the values of 2026-12-01, `covered` 2.5 was a constant then, and the keys added for the lane tracer are off) and base v2 exists (D228).
- **What is prepared.** `road_train` with the block `road` of `base.json` as it is (levels 2 and 4 m, 6000 / 7000 / 5500 steps, batch 16, road GT `9ad1d4ce30-r2`) on the
  stored `E479.a_s0` and `E479.a_s1`, the lanes untouched; `road_eval` on all 873 VAL frames; the same graphs measured again in parts: near and far from the TRAIN places (far:
  the car at least 10 m from every TRAIN frame's position in the same city; 204 frames, the split of commit 87743102, made again from the pose files and counted again), by
  city, and by city and side. Runs `road_v2_s0`, `road_v2_s1`. Scripts, scratch and not in git: `temp/road_level_2026-12-18/` (`run_road_v2.sh`, `near_far.py`, `road_split.py`). By hand on stored
  networks (README, "Road output"): a diagnostic, no card, no verdict, no record, no TEST.
- **Checked on 2026-12-18 (nothing trained).** A CPU run of 6 steps a phase on `E479.a_s0` and the real data: base v2 loads, the head has 1.297 M parameters (pyramid width 48),
  the three phases run, the written network keeps the base's lanes (the trainer's own assertion), `road_eval` reads it against the road GT. `road_split.py` on a stored read-out
  of the lane tracer probe (`runs/lane_tracer_s0`, read only, one seed): its row `all` gives that run's `road_val.json` again (f1 0.9523, path_f 0.9128, turns found 0.7931
  of 7200). A by-product, the tracer chat's to read, seen after the limits below were written: far from TRAIN that probe finds 0.584 of the turns against 0.844 near, in
  city 1 alone 0.500 against 0.787 (167 of the 204 far frames lie there), and on the car's part 0.397 against 0.879 of the turns and 0.668 against 0.959 of the ways.
- **Cost.** The run of 2026-12-01 took 1 h 38 min beside another training; the lane tracer's phases held 0.8 - 1.5 GB of the GPU. Timed in the night's runs: "The runs"
  below (the log holds the seconds a step and not the GPU memory). One seed after the other, not beside another training or the full tests (memory of the loader's workers).
- **How it is read (fixed before the numbers; the limits are this chat's).** (1) A measure, not a comparison: both seeds, all / near / far, go into R16's row as the first
  run's did, the numbers of 2026-12-01 stay beside them as history (another pyramid, the old turn count). (2) F1 or path_f below 2026-12-01's (.931, .916) by more than 0.02 in
  both seeds is named a loss against the E441 pyramid and looked into before anything is built on these graphs. (3) Turns found far from TRAIN lower than near by more than
  0.10 in both seeds is named place-bound: a caveat of every later use of the graph, and not a reason to train the head in the one run (E486: the tracer's own graph gained
  +0.014 / +0.017 junction F1 over the frozen probe when its loss reached the pyramid, under that card's bar). (4) The stored graphs (`road_val.pkl`, by token) are what a
  comparison with OpenStreetMap would read, should the owner open that step.
- **Not covered.** Time: `road_eval`'s look at both outputs, not the quiet protocol. One base (base v2), not the champion E477.forkall. The road GT r2 follows the map's
  connection ways; the outline form (D221) is not looked at. The lane graph reduced to roads by the GT's rules (the row .896 / .808 / .446 of 2026-12-01) is not made again:
  its script is lost.
- **Start.** After `lane/tracer-iii` is in main (it changes `road_readout.py`, `road_eval.py`, `road_targets.py`; the log's first line names the commit the run used), when no
  training holds the GPU, on the owner's word: `wsl bash /mnt/c/Linux/auto-research/temp/road_level_2026-12-18/run_road_v2.sh`.
- **The owner's word (2026-12-18).** In the morning (D234): "then ok", read by this chat as: start as recommended, after E489. Not started then: `lane/tracer-iii` was not
  in main, E489 was not started, and other chats' tests held the memory (the script refuses below 8 GB). The files of the wiring check are deleted (D234); the four files the
  start needs are kept in `temp/road_level_2026-12-18/`. In the evening, about 21:30, to this chat's question "Shall the road runs wait for the next day, or run tonight
  after E489?" (choices "Next day", this chat's recommendation, and "Tonight, then shut down"): "Tonight, then shut down".
- **The night's order (2026-12-18, about 21:45; agreed between the three chats that each hold a word of the owner for this night).** (1) The lane-tracer chat's quiet
  read-out after E489's last run. (2) On its note that the GPU is free: the two road runs, on main as it is (c3ca786f: `lane/tracer-iii` is in, the fence of D233 is not).
  (3) The tests of the chat "Experimental system" (branch `core/clean-system`; the owner's "After E489" in that chat), which need the GPU and most of the memory, then its
  merge. (4) The shutdown, by the lane-tracer chat on that chat's note and not by this chat: the owner's "then shut down" is met later than it was said here, so that no
  chat's job is cut off (hard rule 6).
- **Changed in the script before the start (no number depends on it).** The log lies in the run's own folder (`road_v2_s<seed>/run.log`; D233: nothing new in `temp/`). A
  trainer that ends with an error other than a stop is started again, up to 4 tries (the lane-tracer probe's reads that failed with ENOMEM): a finished phase is kept, a
  started one resumes from its checkpoint, and the log names every try. The run names stay in the run root: by the clean-system chat's note, what `research` starts under
  the fence writes below `<runs>/<problem>/`, the data root and its own TMPDIR, not into a checkout (the earlier sentence here said `_scratch` alone).
- **The runs (2026-12-18 22:30 to 2026-12-19 00:49, alone on the machine; the owner's "Tonight, then shut down").** `road_v2_s0` on main 31134c85, `road_v2_s1` on 910e2644
  (between them the lane-tracer chat's E489 records: 16 files, none a `.py`, none below `autoresearch/`). Both ended with code 0 at the trainer's first try; 4 and 5 reads of
  a ground-truth file failed with "out of memory on the read" and passed at the loader's second try. A seed took 70 and 69 min: pixel 18 / 17 min (about 0.2 s a step),
  tracker 27 / 26 min (0.23), joint 23 / 23 min (0.25), read-out and split 3 min. The GPU memory is not in the log; `nvidia-smi` read 1.9 GB in seed 0's pixel phase, 0.9 GB
  of it the desktop's, and was not read later. The first line of seed 1's log repeats the GPU and memory figures of the script's start. Each run folder (81 MB, in the run
  root and not below `_scratch`) holds `model.pt`, `road_val.json`, `road_val.pkl` (the 873 delivered graphs by token), `road_val_split.json`, `run.log` and the phases'
  checkpoints in `road/`.
- **The numbers (VAL, 873 frames, road GT `9ad1d4ce30-r2`, `DECODE` as it stands; seed 0 / seed 1).** The head has 1.297 M parameters. Points right .944 / .938, covered
  .943 / .941, lateral median 0.247 / 0.245 m, kinks above 8 degrees .030 / .030. `road_eval`'s look at the time (one frame per forward, not the quiet protocol): lanes
  25.5 / 25.8 ms, both outputs 49.9 / 48.8 ms, the road graph alone 26.9 / 28.4 ms eager and 32.5 / 32.5 ms replayed. Far: the car at least 10 m from every TRAIN frame's
  position in the same city. The car's part: the part of the true graph the car can drive from where it is (the recall side alone).

  | part | frames | F1 | path_f | turns found (of) | wrong way | car's part: ways found | car's part: turns found (of) |
  |---|---|---|---|---|---|---|---|
  | all | 873 | .943 / .939 | .923 / .918 | .798 / .771 (8140) | .010 / .012 | .840 / .862 | .547 / .575 (666) |
  | near | 669 | .955 / .951 | .942 / .937 | .856 / .820 (6666) | .007 / .009 | .942 / .932 | .831 / .766 (384) |
  | far | 204 | .900 / .895 | .850 / .847 | .536 / .547 (1474) | .022 / .026 | .624 / .713 | .160 / .316 (282) |
  | city 0 | 396 | .973 / .967 | .962 / .954 | .913 / .838 (3797) | .005 / .007 | .957 / .955 | .849 / .849 (119) |
  | city 0 near | 359 | .976 / .970 | .968 / .959 | .919 / .846 (3426) | .003 / .007 | .955 / .953 | .849 / .849 (119) |
  | city 0 far | 37 | .946 / .941 | .910 / .907 | .854 / .763 (371) | .017 / .013 | .982 / .982 | no turns |
  | city 1 | 477 | .920 / .918 | .892 / .890 | .697 / .711 (4343) | .014 / .016 | .794 / .825 | .481 / .516 (547) |
  | city 1 near | 310 | .934 / .933 | .916 / .915 | .789 / .792 (3240) | .011 / .011 | .934 / .920 | .823 / .728 (265) |
  | city 1 far | 167 | .885 / .880 | .833 / .830 | .429 / .475 (1103) | .024 / .030 | .602 / .697 | .160 / .316 (282) |

- **Read by the rule above.** (1) Into R16's row (`DESIGN.md`, the same commit). (2) No loss against the E441 pyramid: F1 .943 / .939 against .931, path_f .923 / .918
  against .916. No gain is claimed either: another base, a rebuilt read-out, one seed then. (3) Place-bound, in both seeds: far from TRAIN the turns found are .536 / .547
  against .856 / .820 near (-0.320 / -0.272; the limit is 0.10). It is not the city: in city 1 alone .429 / .475 against .789 / .792 (167 of the 204 far frames lie there);
  city 0's 37 far frames read -0.065 / -0.083 on 371 turns. On the car's part far from TRAIN (all 282 of its turns lie in city 1): .160 / .316 of the turns and .624 / .713
  of the ways, against .831 / .766 and .942 / .932 near. The points lose less: F1 -0.055 / -0.056, path_f -0.092 / -0.090. The fixed turn count did not change this
  picture (far .556 on 2026-12-01 with the old count). The seeds differ in the turns far more than in the points (all .798 / .771, city 0 .913 / .838, the car's far turns
  .160 / .316; F1 0.004 apart): a turn number of one seed is read with that spread. (4) The stored graphs are the two `road_val.pkl`.
- **What it says (this chat's reading, no verdict).** The road output holds on base v2. Far from the places TRAIN drove it has the roads (9 of 10 points) and about half of
  the connections through junctions, and on the roads the car itself can reach one in six to one in three. The same gap was read on the E441 pyramid (2026-12-01: turns
  .556 far, .803 near, the old count) and on the lane-tracer probe, a head on the lane pieces (.584 far, .844 near, above): two bases and two truth graphs. Common to the
  three are the TRAIN places and the head's design; which of the two it is (section 8: location memorisation) is not separated here. 669 of the 873 VAL frames are near a
  TRAIN place, so a number over all of VAL is mostly a number of known places.
- **The lane score near and far from TRAIN (2026-12-19, the owner: "Yes, go ahead"; a diagnostic, no card, no verdict).** Whether the lane score is place-bound
  as the road graph's turns are. No network ran: each run's evaluation stores the scorer's counts of every frame (`eval/suite/quant/<id>/`, `Evaluation.store.RunStore`),
  and the counts of a part are pooled by the scorer's own reduce (`adapter.LaneGraph.reduce`, as for all of VAL). The split is `val_far.json` above. The row of all
  873 frames gives each run's recorded topo F1 to 1e-9 (0.784089 / 0.780710 / 0.801717 / 0.801727). No rule was fixed before these numbers: they are read as a
  measure. "Same scenes": the 10 scenes that hold near and far frames (272 near, 126 far). VAL holds 3833 true junctions near and 848 far. Champion `E477.forkall`
  / base v2 `E479.a`, seed 0 / seed 1:

  | part | frames | topo F1 champion | topo F1 base v2 | junction F1 champion | junction F1 base v2 |
  |---|---|---|---|---|---|
  | all | 873 | .784 / .781 | .802 / .802 | .515 / .524 | .549 / .554 |
  | near | 669 | .787 / .786 | .807 / .808 | .554 / .558 | .593 / .598 |
  | far | 204 | .770 / .757 | .780 / .776 | .347 / .384 | .367 / .364 |
  | city 0 near | 359 | .808 / .815 | .832 / .836 | .636 / .653 | .702 / .704 |
  | city 0 far | 37 | .742 / .728 | .786 / .770 | .491 / .553 | .566 / .586 |
  | city 1 near | 310 | .763 / .754 | .778 / .775 | .483 / .473 | .494 / .504 |
  | city 1 far | 167 | .785 / .773 | .777 / .779 | .286 / .303 | .278 / .269 |
  | same scenes near | 272 | .778 / .777 | .794 / .795 | .496 / .517 | .514 / .537 |
  | same scenes far | 126 | .724 / .713 | .739 / .734 | .388 / .445 | .427 / .425 |

  Position and lanes, near / far: F1 at 1 m champion .882 / .882 and .866 / .864, base v2 .892 / .891 and .867 / .866; lanes found champion .766 / .767 and
  .715 / .711, base v2 .787 / .784 and .714 / .701.
- **Read (this chat's reading).** (1) The score itself is not clearly place-bound: far minus near is -0.017 / -0.029 (champion) and -0.027 / -0.032 (base v2)
  over all, none inside city 1 (+0.022 / +0.019, -0.001 / +0.004; 167 of the 204 far frames), but -0.054 / -0.064 and -0.055 / -0.061 inside the same scenes. What
  lies far is new places and also other scenes, and this reading does not separate the two. (2) Junctions are place-bound in every cut: junction F1 far minus near
  -0.207 / -0.174 and -0.226 / -0.234; drawn by scenes (2000 draws) the gap lies between 0.07 and 0.38 (5 - 95 %) for all four networks; inside city 1 -0.20 /
  -0.17 and -0.22 / -0.24; inside the same scenes -0.11 / -0.07 and -0.09 / -0.11, lower far in 6 and 7 (champion) and 5 and 7 (base v2) of the 8 such scenes with at
  least 24 true junctions on each side (scene 1, 10 near frames, reads higher far in all four). It is the road graph's pattern (its turns found -0.32 / -0.27 far): what fails
  away from the places TRAIN drove is the connection through the junction, in both outputs. (3) Base v2's gain over the champion lies near TRAIN: junction F1
  +0.039 / +0.040 near and +0.020 / -0.020 far, topo F1 +0.020 / +0.022 near and +0.010 / +0.019 far, F1 at 1 m +0.010 / +0.009 and +0.001 / +0.002, lanes found
  +0.021 / +0.017 and -0.001 / -0.010 (seed 0 against seed 0). The champion's own seeds differ by 0.037 in far junction F1 and 0.013 in far topo F1: far, neither a
  gain nor a loss of base v2 can be told from two seeds. (4) 669 of the 873 VAL frames are near a TRAIN place: the problem's score is mostly a score of known places,
  and a junction gain on all of VAL is mostly a gain there. D228 (base v2 as a take-over) is not touched by this; what follows from it is the owner's.
- **Open, the owner's.** The predicted road graph against OpenStreetMap stays where the owner left it ("Nicht jetzt").
- **Where the scripts are (2026-12-19).** `temp/` is retired (D233) and its old scratch is cleared on the owner's word to the clean-system chat ("Clear old scratch").
  Before that, the four files named above (`run_road_v2.sh`, `near_far.py`, `road_split.py`, and `val_far.json`, the near / far split by token) were copied unchanged
  (sha256 checked) into `road_v2_s0/scripts/` and `road_v2_s1/scripts/` of the run root, beside the numbers they made; the paths in `temp/` above are where they ran.

## 15. The lanes the car can drive, and what is visible (2026-12-19; a diagnostic, no card, no verdict)
The owner, 2026-12-19, after section 14's near / far reading: "Hmm, I think i am more interested in all roads that could be driven by the host and what is visible"
(this chat's reading: the lane output measured on the part of the truth the car can drive from where it is, split by what the cameras see; it is D201's region, "the
own lane and the regions that are more visible", wider than D202's own-lane reading of 15 and 30 m). By hand on the stored dumps of `E477.forkall` and `E479.a`
(the run's decode, `adapter.LaneSubject`, read as the scorer reads it, `own_lane.delivered_raw`), CPU, nothing written; the code was piped in and is not kept.
- **Defined (this chat's choices, before the numbers).** The truth is the lane GT of the frame (`GtGenerator.load_lane`, its pieces every 0.5 m, connectors included,
  inside 48 m). **Drivable**: every point reached from the GT lane under the car (points within 2.5 m of the car whose tangent has cosine >= 0.7 with forward) along
  the pieces, to their successors, and by a lane change to a left or right neighbour (the GT's `left` / `right`, the same direction, within 6 m); no distance
  limit, no traffic rule (a change across a solid line counts). **Visible**: the GT's own `vis` (a camera sees the ground point and no annotated vehicle, pedestrian
  or two-wheeler box hides it); **hidden**: its `occ` (in view, behind a box); **at the car**: in no view and within 5 m (the cameras' blind ring); **out of view**:
  the rest. Buildings are no boxes in this GT: a point behind a house counts as visible. **Found**: a delivered point within 1 m whose direction has cosine >= 0.5 with
  the GT's (no 1:1 matching). **Precision**: a delivered point is right when a GT point of any lane within 1 m runs its way; "on the drivable part" = within 2.5 m of a
  drivable GT point. **Fork**: a piece end with two or more successors on the drivable part; complete when every branch has a delivered point within 1 m 3 m into it;
  "visible" when the fork and those branch points are all visible. Cross-check: on all lanes this recall is 0.837 / 0.838 / 0.849 / 0.847 against the scorer's
  R@1.0 of 0.865 / 0.865 / 0.874 / 0.873 (another truth form, the direction check, no 1:1 matching): the numbers compare inside this reading only.
- **The truth alone.** The drivable part is 23 % of the lane length inside the square (107 km of 474 km over 873 frames, 123 m a frame). Of it 65.5 % is visible,
  23.1 % hidden by a box, 9.5 % at the car, 1.9 % out of view. Near TRAIN 62.7 % visible and 26.3 % hidden; far 78.2 % and 8.7 %: the places far from TRAIN have
  fewer vehicles in the way. 491 forks lie on the drivable part (376 near, 115 far); fork and branches all visible: 53 % (near 49.5 %, far 64.3 %).
- **The networks, seed 0 / seed 1** (near 669 frames, far 204):

  | measure | champion near | champion far | base v2 near | base v2 far |
  |---|---|---|---|---|
  | recall, all lanes | .841 / .841 | .821 / .824 | .855 / .853 | .824 / .823 |
  | recall, drivable | .855 / .848 | .873 / .878 | .871 / .864 | .880 / .869 |
  | drivable, visible | .883 / .868 | .863 / .871 | .896 / .887 | .875 / .865 |
  | drivable, hidden by a box | .748 / .752 | .826 / .813 | .770 / .772 | .807 / .793 |
  | drivable, at the car | .957 / .967 | .965 / .962 | .975 / .955 | .958 / .940 |
  | precision, on the drivable part | .882 / .882 | .898 / .892 | .891 / .890 | .903 / .893 |
  | precision, off the drivable part | .885 / .884 | .847 / .840 | .892 / .893 | .853 / .852 |
  | forks complete, fork and branches visible (186 near, 74 far) | .812 / .844 | .757 / .770 | .855 / .817 | .797 / .757 |

  Over all 873 frames: recall on the drivable part .858 / .854 (champion) and .873 / .865 (base v2), visible .878 / .869 and .891 / .882, hidden by a box .754 /
  .756 and .772 / .773; precision on it .885 / .884 and .893 / .890; visible forks complete .796 / .823 and .838 / .800 (260 forks). The forks not all visible
  read higher (.84 to .90) because that group holds the forks in the blind ring at the car: the split mixes visibility with distance.
- **Read (this chat's reading).** (1) On the part the car can drive the lane output is not place-bound: far from TRAIN its recall (.869 - .880) and precision
  (.892 - .903) are as high as near (.848 - .871, .882 - .891) or higher. What drops far is the part the car cannot drive: precision off it .840 - .853 against .884
  - .893, and recall on all lanes 0.02 - 0.03 lower. (2) The forks the car can drive into, seen whole, lose 0.04 - 0.07 far (74 forks there, a small number), where
  junction F1 over all junctions lost 0.17 - 0.23 (section 14): most of that gap lies in junctions the car cannot drive into. (3) Visibility costs more than the
  place: lanes hidden by a vehicle are found 0.75 - 0.83 of the time against 0.86 - 0.90 visible, and they are found better far (.79 - .83) than near (.75 - .77):
  no sign that hidden lanes are filled in from a memory of the place. (4) Base v2 against the champion on the drivable part: recall +0.016 / +0.016 near and
  +0.007 / -0.009 far, precision +0.009 / +0.008 near and +0.005 / +0.001 far (seed against seed). (5) The road head's graph is place-bound on the car's part
  (section 14: ways .624 / .713 far against .942 / .932 near, turns .160 / .316); the lane graph from the same pyramid is not, on a wider definition of that part.
  Other measures (the road head's paths and turns, the lanes' points and forks): this chat reads it as a weakness of the road head's read-out, not of the pyramid,
  and has not checked it further.
- **Not covered.** Buildings and the ground's own shape do not hide anything in this GT, so "visible" is too generous around corners, where the side roads of a
  junction lie; a lidar-based visibility would differ. Traffic rules are not in "drivable". One base pair, VAL's 22 scenes, no interval. The road graph is not read
  this way (its visibility would come from the lane GT's points).

## 16. How honest the lane head's own scores are (2026-12-19; a diagnostic, no card, no verdict)
The owner, 2026-12-19: "I am not interested into near far, but into detecting the roads where the vehicle can/will drive and neighboring lanes", then "Can you
instead output a confidence instead? Outputting nothing is better or with lower confidece, than outputting wrong results. but high confidence and correct result
is good?", "More than you do anyway", and to the question whether to read first how honest the existing scores are on stored outputs: "Yes, read the scores".
By hand on the stored VAL dumps of `E477.forkall` (champion) and `E479.a` (base v2), both seeds, all 873 frames, CPU, nothing trained, nothing written into a
run. The script and its raw output are kept: `runs/lane_center/road_v2_s0/scripts/conf_reading.py`, `conf_reading_2026-12-19.txt` (and `..._first_pass.txt`).
- **Defined (this chat's choices; a smoke on 24 frames was seen before the full run, and after the first full run three readings were added: where the missed
  lane length stands, the kinds of wrong links, a wider start of the ways).** The pool: every candidate link of a dump (p >= 0.05, `lane_readout.KEEP_P`) between
  valid tokens; delivered = the run's own decode (`decode_variant`: link 0.3, long 0.2, keep 0.6, no none gate). A link is **right** when both ends lie within 1 m
  of a GT lane point that runs along the link (cosine >= 0.5 with the chord) and the lane GT (`GtGenerator.load_lane`, points every 0.5 m) has a directed way from
  the one to the other along pieces and successors, no longer than 1.3 x chord + 1.5 m; a lane change is no way. A GT point is **found** when the curve of a right
  link passes within 1 m along its direction (stricter than section 15's "a delivered point within 1 m": a link with one end off finds nothing). Scores of a link:
  **A** = the head's p; B = p / (p + p(none)) of its source and class; **C** = B x (1 - p_none) of both ends. The truth in the owner's groups: **will drive** = the
  GT's tier 1 (the path the car really drives, 25 m back to 55 m ahead; known from the future, a label), **neighbours** = tier 2 (the same direction, beside it),
  **can drive** = what else is reached from the lane under the car along pieces, successors and left / right neighbours, **rest**: 96 m, 52 m, 32 m and 364 m a
  frame inside the 48 m square (17.7 %, 9.5 %, 5.9 %, 66.9 %). A link has the group of the GT point nearest its middle (within 2.5 m, else "off the lanes").
  Halves: VAL's 22 scenes in sorted order, alternating (438 / 435 frames); a correction or a bar is fitted on one half and read on the other.
- **The scores, seed 0 / seed 1.**

  | | champion | base v2 |
  |---|---|---|
  | candidate links a frame; share right | 198 / 195; .799 / .798 | 189 / 187; .822 / .822 |
  | delivered links a frame; share right | 167 / 165; .864 / .864 | 164 / 164; .874 / .873 |
  | wrong delivered links a frame | 22.6 / 22.5 | 20.7 / 20.8 |
  | found, all lanes; the three groups | .785 / .780; .851 / .849 | .800 / .798; .866 / .861 |
  | AUROC (0.5 a coin, 1 perfect) of A; of C, all candidates | .832 / .830; .834 / .834 | .826 / .824; .828 / .828 |
  | AUROC of C, the delivered links alone | .813 / .809 | .807 / .804 |
  | links with A in 0.9 - 1.0: mean score, share right | .99, .92 / .99, .92 | .99, .92 / .99, .92 |
  | links with A in 0.05 - 0.1: mean score, share right | .07, .39 / .07, .39 | .07, .42 / .07, .41 |
  | gap between score and share right (ECE) of A, raw; after the correction | .112 / .111; .013 / .007 | .108 / .109; .010 / .011 |
  | share of the delivered links with C >= 0.9 | .790 / .790 | .802 / .788 |

  The correction is two numbers on the logit of the score (slope 0.28 - 0.43, a shift), fitted on the other half of the scenes; after it the links of the top
  bin say .95 - .96 and are right .95 - .96.
- **Today's output thinned at a bar on C** (links a frame, share right, wrong a frame, found on all lanes | on the three groups):

  | bar | champion s0 | champion s1 | base v2 s0 | base v2 s1 |
  |---|---|---|---|---|
  | none (today) | 167, .864, 22.6, .785 \| .851 | 165, .864, 22.5, .780 \| .849 | 164, .874, 20.7, .800 \| .866 | 164, .873, 20.8, .798 \| .861 |
  | 0.5 | 154, .891, 16.8, .738 \| .806 | 153, .890, 16.8, .737 \| .809 | 153, .896, 15.9, .760 \| .829 | 152, .895, 15.9, .755 \| .822 |
  | 0.9 | 131, .927, 9.6, .615 \| .690 | 130, .927, 9.5, .618 \| .695 | 132, .929, 9.4, .640 \| .716 | 129, .928, 9.3, .629 \| .702 |
  | 0.99 | 98, .961, 3.8, .428 \| .495 | 98, .958, 4.1, .430 \| .509 | 102, .960, 4.1, .451 \| .533 | 99, .960, 4.0, .447 \| .516 |
  | 0.999 | 50, .980 | 59, .978 | 70, .978 | 65, .980 |

  Every candidate delivered (A >= 0.05): 198 / 195 and 189 / 187 links a frame, .799 / .798 and .822 / .822 right, 39.9 / 39.4 and 33.6 / 33.3 wrong a frame,
  found .830 / .825 and .836 / .833 on all lanes, .880 / .875 and .888 / .884 on the three groups.
- **Where the lane length of a group stands** (share of its GT points; champion s0 / s1 / base v2 s0 / s1):

  | | will drive | neighbours | can drive | rest |
  |---|---|---|---|---|
  | found by a right delivered link | .893 / .880 / .901 / .888 | .890 / .894 / .898 / .906 | .661 / .681 / .711 / .708 | .752 / .746 / .768 / .767 |
  | a delivered link judged wrong passes within 1 m | .027 / .030 / .027 / .027 | .034 / .031 / .023 / .029 | .070 / .071 / .058 / .061 | .066 / .073 / .062 / .063 |
  | a delivered link passes 1 - 2 m beside, along the lane | .052 / .054 / .047 / .056 | .048 / .048 / .055 / .038 | .134 / .143 / .131 / .127 | .087 / .091 / .087 / .085 |
  | a right candidate below today's cut | .006 / .007 / .009 / .008 | .009 / .009 / .006 / .008 | .027 / .014 / .011 / .009 | .019 / .018 / .014 / .014 |
  | a token within 2 m, no right link | .003 / .004 / .004 / .004 | .004 / .003 / .004 / .004 | .026 / .019 / .018 / .022 | .017 / .016 / .015 / .016 |
  | nothing there | .018 / .025 / .013 / .017 | .015 / .014 / .015 / .016 | .081 / .071 / .070 / .073 | .058 / .056 / .053 / .055 |

  The delivered links of a group, share right (wrong a frame): will drive .925 / .927 / .932 / .926 (2.2 - 2.4 of 32), neighbours .955 / .962 / .963 / .966
  (0.6 - 0.8), can drive .760 / .748 / .789 / .770 (1.9 - 2.3), rest .864 / .863 / .869 / .873 (13.0 - 14.2); 2.5 - 3.0 delivered links a frame lie off the lanes.
- **Why a delivered link is wrong** (share of the wrong ones): an end 1 - 2 m beside a lane .644 / .645 / .667 / .653; an end more than 2 m from every lane .250
  / .252 / .241 / .252; an end on a lane that does not run along the link .061 / .057 / .060 / .059; both ends on lanes, no way between them .035 / .035 / .023 /
  .025; an end 1 - 2 m past an open end of a lane .010 / .011 / .010 / .011. Of the wrong links with C >= 0.9 (9.6 / 9.5 / 9.4 / 9.3 a frame): 1 - 2 m beside
  .813 / .816 / .807 / .792, more than 2 m .132 / .129 / .140 / .150. On the three groups (5.4 / 5.3 / 4.7 / 5.0 a frame): beside .755 / .731 / .761 / .765,
  more than 2 m .146 / .172 / .170 / .160.
- **The score against the position** (delivered links by the larger distance of an end to the nearest GT lane point: share of the links, mean A; champion s0, the
  other three within 0.03): up to 0.25 m 40 %, .967; 0.25 - 0.5 m 30 %, .927; 0.5 - 0.75 m 11.5 %, .902; 0.75 - 1 m 6.4 %, .874; 1 - 1.5 m 6.2 %, .838;
  1.5 - 2 m 2.6 %, .810; more 3.4 %, .716. **Hidden by a vehicle** (the GT's `occ` at the link's zone): the delivered links are right .831 / .826 / .839 / .840
  against .893 / .893 / .900 / .901 where the lane is visible; their mean C is .896 / .900 / .906 / .898 against .916 / .914 / .922 / .916.
- **Between scenes.** Share right of the delivered links: min .690 / .692 / .705 / .696, median .888 / .881 / .889 / .884, max .984 / .988 / .986 / .987. AUROC
  of C inside a scene: min .57 - .61, median .81 - .83, max .93 - .95. A bar for 95 % right on "will drive", chosen on one half of the scenes: in the one half no
  bar reaches it, in the other every candidate does (all four runs); for 90 % the bars are 0.61 - 0.82 and 0.05, read .919 - .928 right with .842 - .885 found.
- **Ways from the car** (to every node the most confident chain of candidate links from a kept node within 5 m of the car and 2 m of its axis; the product of A
  along it; right = the start lies on the GT path of the car and every link is right; 110 - 120 frames have no such start). Product >= 0.9: 7 - 8 nodes a
  frame, right .953 / .969 / .950 / .960 (on "will drive" .969 / .984 / .964 / .974); >= 0.5: 12 a frame, .886 / .924 / .903 / .910; a product of 0.35 is
  right .64 - .75 of the time. With the first pass's start (a kept node within 2.5 m of the car, right when within 1 m of the GT lane under it; 170 - 183
  frames without one): >= 0.9 right .982 / .991 / .978 / .982.
- **Cost on the three groups** (a wrong link costs k right ones; the best bar of the other half of the scenes): k = 2: bars 0.07 - 0.31, the net within 1 % of
  today's cut; k = 5: bars 0.79 - 0.99, wrong links -38 to -44 %, right links -14 to -18 %, found .656 - .678 (today .849 - .866); k = 10: bars 0.96 - 0.99,
  wrong -57 to -60 %, right -24 to -25 %, found .558 - .572.
- **The nodes.** The head's 1 - p_none says "this token is a node of the graph", not "a lane is here" (the type none also holds the duplicate tokens,
  `jtoken.py`): of the dropped tokens 55 - 57 % lie on a GT lane, and 78 - 81 % of those within 1 m of a delivered link; 4.8 - 5.7 a frame lie on a lane the
  output does not have. Below 0.9 the score carries little (every bin is right .50 - .67, the top bin .92). Kept nodes within 0.25 m of a lane have .985,
  at 1 - 1.5 m .92 - .93, beyond 2 m .82 - .85.
- **Read (this chat's reading).** (1) The scores order right above wrong moderately, and their numbers are not honest: a link that says 0.99 is right 92 % of
  the time, one that says 0.07 is right 39 - 42 %. Two numbers fitted on other scenes close the gap (0.11 to 0.01): an honest number needs no training.
  (2) They are not selective enough for "sure means right". Four fifths of today's links stand above 0.9. From 86 - 87 % right to 93 % costs a fifth of the
  links and 0.16 - 0.17 of the found length; to 96 % two fifths of the links and 0.35 of the found length (of 0.78 - 0.80). (3) "More than today" is not in the
  head's list: every candidate delivered adds 0.035 - 0.045 found on all lanes and 0.02 - 0.03 on the three groups for 12.6 - 17.3 more wrong links a frame; on
  the lane the car will drive 0.6 - 0.9 % of the length waits below the cut. (4) What the output gets wrong is the place, not the wiring: 64 - 67 % of the wrong
  links have an end 1 - 2 m beside a lane, 24 - 25 % an end more than 2 m from every lane, 8 - 10 % a wrong direction or connection. On the lane the car will
  drive 7.4 - 8.4 % of the length has output beside it and 1.3 - 2.5 % has nothing. The link score was trained on which token follows and says little about the
  place (.97 within 0.25 m, .84 - .85 at 1 - 1.5 m). (5) The score hardly knows what is hidden: 0.06 less often right behind a vehicle, 0.02 less score.
  (6) Scenes differ more than the score explains (.69 to .99 right): a bar set on some scenes does not hold on others, and 22 scenes make a bar with a
  guarantee (Conformal Risk Control, `literature/OVERVIEW.md` F2) loose. (7) Along a way from the car the product of the raw link scores is close to honest at
  the top and too low below it: a way confidence after the same kind of correction. (8) Champion and base v2 read the same; base v2 is right 0.01 more often
  and finds 0.015 more.
- **What it says for a loss (this chat's reading; nothing is decided).** Three confidences with different needs. (a) The number on today's links: a correction
  after training, fitted on scenes the network did not train on; no loss. (b) Wrong wiring and lanes that are not there, about a third of the wrong links: the
  none weight (0.25 today) and the existence loss act here. (c) The place, two thirds of the wrong links and four fifths of the confident wrong ones: no score
  of the head is trained on it. Candidates: a score trained on "does this node lie within 1 m of a lane centre" (a quality target, Generalized Focal Loss
  2006.04388), or the lateral scale of the sigma chain (`PLAN_sigma_chain.md`; code in main, off). E459 trained that scale: it ranked the misses (Spearman
  0.42), but was 1.5 - 1.7 times too small on VAL while it fitted on TRAIN's batches. The pattern is the same as here: a confidence learned on TRAIN is too
  sure on VAL and needs its correction from other scenes. E459's dumps are not stored, so whether that scale separates right from wrong links better than the
  link score is not read.
- **Not covered.** Whether "1 - 2 m beside" is the network's miss or the GT's (its lane centre, the map's place under the car): no picture was looked at; the
  scenes with .69 - .79 right would show it. The rule for right and wrong is this chat's (1 m as the scorer's tolerance; the connection rule is new), and no
  second reader has checked the script. One base pair, VAL's 22 scenes, no interval. "Will drive" uses the future path. The measure a run would report (per
  group: found at a precision, the cost score) is not built.

## 17. Whose miss the 1 - 2 m is: pictures and counts (2026-12-19; a diagnostic, no card, no verdict)
The owner, 2026-12-19, to the question "Look at pictures of the worst scenes next, to see whose miss the 1 to 2 m is?": "Yes, show pictures". By hand on the
stored VAL dumps of section 16 (the champion's seeds 0 and 1, base v2's seed 0), CPU, nothing trained. Kept: the script and its numbers
`runs/lane_center/road_v2_s0/scripts/conf_pictures.py`, `conf_pictures_2026-12-19.txt`; the pictures `runs/lane_center/road_v2_s0/pictures_conf_2026-12-19/`
(15 frames; `<name>_cam.jpg` = the front camera with the map's road edge and dividers, the GT lane centres and the champion's links drawn on the ground plane,
`<name>_bev.png` = the top view: the champion in the whole box and in front of the car, base v2 in front of the car; `chosen.json`; `00_layout_check_*` is a
smoke picture, not one of the 15).
- **The frames, by a rule written before a picture was seen.** The 22 scenes ranked by the share of right delivered links of the champion's seed 0. The four
  worst (scene-0221, -0269, -0015 in Singapore, -0100 in Boston): the frame with the most "beside" links whose middle lies in the front camera's view (5 - 35 m
  ahead, |x| <= 0.6 y) and the frames at 1/4 and 3/4 of the scene; the median scene (-0038): the first rule and the frame at 1/2; the best (-0102): the first
  rule. Kinds of a delivered link, from section 16's rule: right; **beside** (an end 1 - 2 m from the nearest lane); **far** (an end more than 2 m from every
  lane); **wiring** (the ends on lanes, a wrong direction or no GT way). The script reproduces section 16 (166.5 / 164.8 / 164.1 links a frame, .8645 / .8637 /
  .8739 right). Twelve of the 15 frames were looked at by this chat. The counts by distance, intersection, drivable area and score band were added after the
  pictures, because the pictures pointed there.
- **What the pictures show (by eye).** (1) On a clear road near the car the GT is right and the output lies on it. In seven frames of four Singapore scenes
  with kerbs and painted lines in view (-0221 f25, f28; -0269 f10, f14, f29; -0015 f30; -0038 f36) the map's road edge lies on the kerbs and its divider on the
  painted line within about 0.1 - 0.3 m, the GT lane centre runs in the middle of the lane, and the champion's links lie within a few decimetres of it.
  (2) The wrong links of these frames are elsewhere: on cross roads 30 - 50 m beside or behind the car, parallel to the GT lanes and 1 - 2 m shifted (-0269
  f10, f29); inside junctions, where the output's turn path differs from the curve the map draws by 1 - 2 m (-0015 f30, -0269 f14); and where the GT has no
  lane: links into a side-road stub that the map has as drivable area without a lane (-0015 f10), short lines beside the mapped road (-0221 f28). (3) Two
  frames show a miss of the network in front of the car. -0038 f36: a bay opens left of the lane (a dashed line; the map has the line and no lane in the
  bay), and the champion's lane line drifts 1 - 1.5 m toward it over 30 m; base v2 does the same and draws a line in the bay. -0221 f25: the lane beside a row
  of standing taxis and a bus is drawn 1 - 2 m toward the vehicles. (4) scene-0100 is a case of its own: the car stands at a red light for all 40 frames. The
  output runs through the waiting vehicles (the car in front, a truck beside), the GT centres 0.7 - 1 m to the right, between them. The map's divider lies on
  the visible double yellow line within 0.2 - 0.3 m, and the map's lanes are 4.6 m wide there. Whose miss this is, the picture does not settle.
- **By the distance from the car** (the champion's seed 0, 145 371 delivered links, the middle of a link; the box reaches 68 m in its corners):

  | from the car | links | right | beside | far | wiring | kept nodes: mean distance to their lane; share beyond 1 m |
  |---|---|---|---|---|---|---|
  | 0 - 10 m | 15 397 | .964 | .025 | .004 | .007 | 0.21 m; .021 |
  | 10 - 20 m | 24 930 | .971 | .014 | .008 | .008 | 0.20 m; .010 |
  | 20 - 30 m | 25 974 | .943 | .034 | .011 | .012 | 0.24 m; .027 |
  | 30 - 40 m | 29 548 | .892 | .073 | .021 | .014 | 0.32 m; .060 |
  | beyond 40 m | 49 522 | .722 | .184 | .076 | .017 | 0.55 m; .176 |

  Within 30 m: 66 301 links (76 a frame), .958 right, 3.2 wrong a frame. Beyond 30 m: 79 070 links (91 a frame), .786 right, 19.4 wrong a frame: 86 % of
  all wrong links, 87 % of the "beside" and 89 % of the "far". Inside the front camera's cone (|x| <= 0.6 y) .918 right, outside it .842; inside the cone by
  distance .975, .968, .943, .925, .840.
- **No general shift between the output and the GT.** The kept nodes against the lane they run along (within 2.5 m, left positive): mean +0.02 m, standard
  deviation 0.54 m; Boston +0.01, Singapore +0.03; by scene -0.10 to +0.13. In the car's frame, on lanes that run the car's way, the mean by scene lies within
  0.16 m, except scene-0100: 0.69 m to the left (6552 nodes), and 1.44 m forward on its crossing lanes (563 nodes). scene-0100 (0 m driven) holds 1648 of the
  12 897 "beside" links (13 %); without it .872 of the links are right (.8645 with it). The scenes drive 0 - 208 m in their 39 - 40 frames (scene-0003 29 m,
  -0271 47 m, -0221 49 m): a slow scene counts one place many times.
- **The same places in two networks.** The signed offsets of the delivered curves at the same GT points correlate at 0.66 between the champion's two seeds
  and at 0.67 between the champion and base v2. Where seed 0 is 1 m or more off, the other network is 1 m or more off to the same side at .52 (.52 base v2)
  and within 0.5 m at .19 (.19); of all points the other is 1 m or more off at .08.
- **Junctions, and road without a GT lane.** Links with the middle inside an intersection area: .767 right (17 718 links; beside .128, wiring .061), outside
  .878. Of the "beside" links 15 % have the off end inside an intersection (of the kept nodes 10 % lie in one). The off end lies inside the map's drivable
  area for 97 % of the "beside" links and for 40 % of the "far" ones (1984 links, 10 % of all wrong links: a road surface the GT has no lane on).
- **The score against the distance** (the confidence C of section 16; links, share right):

  | from the car | C below 0.9 | C 0.9 - 0.99 | C 0.99 and more |
  |---|---|---|---|
  | 0 - 10 m | 1842, .897 | 2342, .975 | 11 213, .973 |
  | 10 - 20 m | 3269, .861 | 3883, .955 | 17 778, .994 |
  | 20 - 30 m | 3950, .793 | 4479, .907 | 17 545, .985 |
  | 30 - 40 m | 5275, .698 | 5828, .841 | 18 445, .963 |
  | beyond 40 m | 16 239, .491 | 12 505, .723 | 20 778, .903 |

  Within 30 m the links with C >= 0.99 are 53 a frame (70 % of the links there) and .986 right; with C >= 0.9 66 a frame (86 %) and .977 right.
- **Read (this chat's reading).** (1) The 1 - 2 m is mostly the network's, and it is a matter of range, not a general offset of the GT: near the car the GT
  sits in the lane and the output on it (.96 right within 30 m), the place gets worse with the distance (.72 right beyond 40 m, the nodes 0.55 m from their
  lane instead of 0.2 m), and six of seven wrong links lie beyond 30 m, mostly on roads beside and behind the car. (2) The misses belong to the place, not
  to one training: a second network misses the same spot to the same side every second time (by chance 8 %). A second seed or a retraining will not remove
  them; what the network sees of the place decides. (3) Not clearly the network's: turn paths through a junction (the map's curve is one of many a driver may
  take; a 1 m tolerance on it is strict), road the GT has no lane on (10 % of the wrong links), and scene-0100 (13 % of the "beside"). (4) In front of the car
  the network does miss where the layout is unclear (a bay, a row of standing vehicles): two of the six scenes looked at show it. (5) For the confidence: the
  score does not carry the distance. At the same score a far link is less often right (C >= 0.99: .97 - .99 within 30 m, .90 beyond 40 m; C 0.9 - 0.99: .91
  - .98 against .72). A correction that takes the distance in is the cheap next step, and "sure and right" exists today near the car: within 30 m and with
  C >= 0.99, 98.6 % right at 53 links a frame.
- **Not covered.** The pictures are read by eye by one reader: 12 frames of six scenes; the overlay assumes flat ground; decimetres are estimates.
  scene-0100 is not settled (the lidar or the scene's other frames could). The pull of standing vehicles is seen in two pictures and not counted (the boxes
  were not read). No count by the owner's groups against the distance. The counts are the champion's seed 0. Right and wrong as in section 16; no second
  reader has checked the scripts. VAL's 22 scenes, no interval.

## 18. A confidence from the score and the distance from the car (2026-12-19; a diagnostic, no card, no verdict)
The owner, 2026-12-19, to the question "Fit a confidence that takes the distance from the car in, on the stored outputs?": "Yes, fit it". By hand on the stored
VAL dumps of the champion and base v2, both seeds, the delivered links (164 - 167 a frame), CPU, no network trained, nothing changed in the code. Kept: the
script and its output `runs/lane_center/road_v2_s0/scripts/conf_fit.py`, `conf_fit_2026-12-19.txt`. It reproduces section 16 (right .8645 / .8637 / .8739 /
.8730; found today .785 / .780 / .800 / .798 on all lanes, .851 / .849 / .866 / .861 on the three groups, .893 / .880 / .901 / .888 on "will drive").
- **The confidences** (every input is an output of the network or the place of the link, no GT; each is fitted on the links of the one half of the VAL scenes
  and read on the other, section 16's halves). **C**: the head's own (section 16). **fixed**: 2 numbers on logit C (section 16's correction). **+distance**: 4
  numbers, logit(confidence) = a + b logit C + c d + e d logit C, d = the distance of the link's middle from the car. **+sector**: 9 numbers (also d squared,
  inside the front camera's cone, cone x d, long link, chord length). **trees**: boosted trees on 16 inputs (p, p(none), the two node scores, the place, the
  length, the handles, how many links meet at each end): what these inputs hold at most, not a proposal.
- **The four numbers** (the two halves; champion s0 | s1 | base v2 s0 | s1): a 2.66, 2.30 | 2.55, 2.23 | 2.80, 2.44 | 2.69, 2.80; b 0.27, 0.54 | 0.33, 0.49 |
  0.25, 0.44 | 0.28, 0.35; c per 10 m -0.60, -0.46 | -0.55, -0.47 | -0.59, -0.48 | -0.56, -0.54; e between -0.03 and +0.01 (nothing: three numbers carry
  it). Every 10 m farther from the car takes about 0.5 off the log-odds (the odds times 0.6).
- **Honest at every distance** (the gap between what the links say and how often they are right, ECE; champion s0 / s1 / base v2 s0 / s1):

  | | all delivered links | the worst of the five distance rings |
  |---|---|---|
  | C | .077 / .077 / .076 / .077 | .147 / .146 / .145 / .143 (beyond 40 m) |
  | fixed | .013 / .009 / .010 / .012 | .093 / .090 / .089 / .091 (beyond 40 m; .05 - .07 within 30 m) |
  | +distance | .009 / .010 / .007 / .010 | .027 / .029 / .022 / .026 (beyond 40 m; .003 - .015 within 40 m) |
  | +sector | .011 / .011 / .007 / .010 | .032 / .026 / .024 / .027 |
  | trees | .025 / .024 / .022 / .023 | .053 / .053 / .046 / .048 |

  `fixed` is honest only on the average: it is too unsure near the car and too sure far from it. With the distance in, a link that says 0.95 - 0.98 is right
  .97 - .99 in every ring within 40 m and .91 beyond; one that says 0.7 - 0.9 is right .79 - .86 in every ring (champion s0).
- **What a bar on `+distance` delivers** (champion s0 / s1 / base v2 s0 / s1; today: 167 / 165 / 164 / 164 links a frame, 22.6 / 22.5 / 20.7 / 20.8 wrong):

  | confidence | links a frame | they say; they are right | wrong a frame | found: the three groups | found: will drive |
  |---|---|---|---|---|---|
  | >= 0.90 | 105 / 103 / 106 / 105 | .966; .961 / .958 / .962 / .960 | 4.1 / 4.3 / 4.0 / 4.2 | .641 / .627 / .656 / .658 | .710 / .687 / .719 / .724 |
  | >= 0.95 | 77 / 77 / 79 / 78 | .979; .976 / .974 / .976 / .974 | 1.8 / 2.0 / 1.9 / 2.0 | .483 / .483 / .502 / .499 | .548 / .536 / .561 / .556 |
  | >= 0.98 | 41 / 44 / 45 / 43 | .990; .983 / .984 / .983 / .986 | 0.7 / 0.7 / 0.8 / 0.6 | .263 / .281 / .285 / .267 | .304 / .317 / .328 / .298 |

  `fixed` at >= 0.95: 66 / 65 / 73 / 70 links a frame, right .965 / .962 / .970 / .968, found on "will drive" .367 / .354 / .400 / .369; at >= 0.98 it says
  .988 and is right .960 - .966. By scene, the links with `+distance` >= 0.95 are right min .865 / .881 / .856 / .869, median .990 / .990 / .989 / .986 (C >=
  0.95: min .78 - .79, median .95 - .96).
- **How well it separates** (the ranking alone: the lowest bar at which the kept links are right at the target, the bar read on the same links; the share of
  the links kept, and the found length on the three groups; today .849 - .866):

  | kept links right at | C | +distance | trees |
  |---|---|---|---|
  | 0.93 | .77 - .80 of the links, found .674 - .710 | .81 - .84, found .783 - .819 | .84 - .87, found .795 - .826 |
  | 0.96 | .58 - .63, found .494 - .536 | .61 - .66, found .612 - .674 | .69 - .71, found .664 - .688 |
  | 0.98 | .29 - .39, found .266 - .333 | .36 - .38, found .374 - .405 | .48 - .52, found .469 - .500 (three runs) |

  AUROC of the delivered links: C .804 - .813, +distance .826 - .834, +sector .833 - .840, trees .848 - .860. `trees` at >= 0.98 says .994 - .995 and is
  right .975 - .981 at 77 - 82 links a frame, 1.5 - 2.0 wrong a frame, found on "will drive" .539 - .552.
- **Fitted on TRAIN it is not honest.** The same two fits on the run's own TRAIN dump (873 frames; there .960 / .964 of the links are right, on VAL .8645 /
  .874), read on VAL (champion s0 / base v2 s0): the links with confidence >= 0.95 say .991 and are right .936 / .937; ECE .091 / .086 for `+distance` and
  .087 / .083 for `fixed`, worse than the raw C (.077). The order carries over (AUROC .848 / .844), the level does not.
- **Read (this chat's reading).** (1) Three numbers on top of the head's score make the confidence honest near and far: the score, a level, and 0.5 log-odds
  less every 10 m. No training of the network. (2) It also separates better, because it stops trading near links against far ones: at 96 % right the found
  length on the lanes the car will or can drive is .61 - .67 instead of .49 - .54 (today's output: .85 - .87 at 86 - 87 % right). (3) What "sure and right"
  is today: 77 - 79 links a frame at 97.5 % right, 2 wrong a frame instead of 21 - 23, covering .54 - .56 of the lane the car will drive; the other links stay
  in the output with a lower, honest number. More certainty than that costs length fast (at 98 %: .30 - .33 of "will drive"). (4) The numbers must come from
  scenes the network was not trained on: fitted on TRAIN the confidence is as dishonest as before. This is E459's finding again (a scale that fits TRAIN is
  too small on VAL), and it decides where a shipped confidence gets its numbers. (5) The head's outputs hold more than the four numbers use: at 98 % right the trees keep
  .48 - .52 of the links against .36 - .38. A small learned confidence on these inputs is the next lever before any change of the loss; which inputs carry
  it is not read. (6) What no fit on these inputs can do: know a place the network sees badly. The scenes still differ (min .86 - .88 right at >= 0.95).
- **Not covered.** The fit and the reading share VAL's 22 scenes, 11 a half; the two halves give different numbers (b 0.27 against 0.54), so the numbers
  are not settled, and no interval is given. A shipped confidence needs scenes kept out of training and not used for choosing: where they come from is open
  (VAL is the choosing set). The bars of "how well it separates" are read on the links they are applied to. Right and wrong as in section 16, one tolerance
  (1 m), no second reader. Nothing is written into the output: the decode writes p = 1 on a delivered link today (`lane_readout.py`, an evaluator file).

## 19. What the distance stands for: the kind of lane and the line of sight (2026-12-19; a diagnostic, no card, no verdict)
The owner, 2026-12-19, on section 18: "I am not sure about near and far. Sometimes something can be near but not visible, or not important, e.g. there is the
video where you are on an off street and try to estimate the intersection on the side, which is difficult to observe. In your road, detecting the ego road is
maybe easy and important. So I am wondering whether far and near catches anything", and: "You do not know visibility of lane markings, do you?" By hand on the
stored VAL dumps of the champion and base v2, both seeds, CPU, nothing trained, no code changed. Kept: `runs/lane_center/road_v2_s0/scripts/conf_role.py`,
`conf_role_2026-12-19.txt`. Right, found, the groups and the halves as in sections 16 and 18.
- **What is known about visibility and what is not.** Not known: whether a marking is painted, or can be seen. The lane GT holds where the map draws a
  divider (`lines`), not the paint (no `segment_type` is read anywhere in `GtGenerator/`). Its `vis` / `occ` say that a camera covers the ground point and no
  annotated vehicle or person box hides it; buildings are not in it (`GtGenerator/AGENTS.md`, 3b). Read here instead, all from the GT or the map and none of
  them the marking: the **role** of the lane a link lies on (will drive, neighbours, can drive, rest: the nearest lane point that runs along the link, within
  2.5 m of its middle); the **line of sight** (the metres of the straight line from the car to the place that do not lie on the map's drivable area, on a 1 m
  grid: 0 - 2 m "on the road", more than 10 m "across a block"; a block is not always a building); the **junction** (inside an intersection polygon); the
  **sector** (in front = the front camera's cone, behind, to the side); the **heading** of the link against the car's (with it or against it, oblique,
  across); and, from the network's own output, the **own way** (the delivered links reached from the delivered link under the car, which exists in 843 - 848
  of the 873 frames).
- **The delivered links: the share that is right** (champion s0; the other three runs within .02 except where a range is given):

  | from the car | will drive, sight on the road | will drive, sight off the road | neighbours, on the road | other lanes, on the road | other lanes, off the road | runs with the car's heading | runs across it | inside a junction |
  |---|---|---|---|---|---|---|---|---|
  | 0 - 10 m | .993 | - | .912 (.95 in the others) | .979 | .997 | .974 | - | .909 |
  | 10 - 20 m | .993 | - | .973 | .977 | .986 | .987 | .859 | .897 |
  | 20 - 30 m | .971 | .930 (.93 - .96) | .992 | .953 | .944 | .979 | .852 (.85 - .89) | .827 (.83 - .87) |
  | 30 - 40 m | .944 | .847 (.82 - .88) | .977 | .928 | .880 | .955 | .800 | .753 |
  | beyond 40 m | .965 (.953 - .965) | .534 (.534 - .571) | .980 | .878 (.878 - .899) | .730 | .884 (.884 - .902) | .613 (.611 - .628) | .628 (.63 - .67) |
  | links a frame | 27.5 | 4.1 | 16.3 | 49.8 | 60.4 | 107.4 | 45.0 | 20.3 |

  By the sector: in front .975 .968 .943 .925 .840, behind .985 .981 .959 .917 .827, to the side .947 .964 .916 .807 .615. By the sight line alone: on the road
  .964 .972 .956 .931 .887; across a block (none within 20 m) .829 .769 .586, and that is half of the links beyond 40 m (28.8 of 56.7 a frame). By the GT's own
  visibility: seen .971 .985 .964 .931 .788, hidden by a box .875 .970 .941 .874 .763: the boxes take 3 - 6 points, the fall with the distance stays. The
  network's own way with the sight line on the road: .988 .982 .971 .954 .965 (17 links a frame); off the road beyond 40 m .58 - .65.
- **The GT lanes: the share that is found today** (champion s0; metres a frame in the last row):

  | from the car | will drive | will drive, sight on the road | neighbours | can drive | rest | lane runs with the car's heading | across | oblique | outside a junction | inside a junction |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 0 - 10 m | .956 | .956 | .907 | .779 | .865 | .936 | .627 | .659 | .961 | .796 |
  | 10 - 20 m | .944 | .943 | .909 | .753 | .841 | .924 | .705 | .704 | .945 | .742 |
  | 20 - 30 m | .918 | .917 | .876 | .688 | .785 | .890 | .719 | .641 | .936 | .649 |
  | 30 - 40 m | .846 | .864 | .871 | .653 | .725 | .844 | .660 | .547 | .886 | .554 |
  | beyond 40 m | .725 | .867 | .881 | .623 | .679 | .815 | .620 | .449 | .757 | .531 |
  | metres a frame | 96 | 86 | 52 | 32 | 364 | 331 | 153 | 59 | 342 | 201 |

  The four runs: a lane across the car's heading is found .55 - .72 within 10 m and .62 - .64 beyond 40 m; the inside of a junction .77 - .81 within 10 m and
  .53 - .58 beyond 40 m; the part of "will drive" whose sight line leaves the road, beyond 40 m, .51 - .54 (5.6 m a frame).
- **What each input adds to the head's score** (logistic on logit C plus the inputs, fitted on the one half of the scenes, read on the other; AUROC and
  log-loss of the delivered links; champion s0 / s1 / base v2 s0 / s1; the last column: at the bar where the kept links are right 96 %, the share of the
  links kept and the share of "will drive" found):

  | inputs | AUROC | log-loss | kept; will drive found |
  |---|---|---|---|
  | the score alone | .786 / .784 / .785 / .777 | .333 / .334 / .319 / .325 | .47 - .57; .42 - .51 |
  | + distance (section 18) | .834 / .832 / .832 / .826 | .305 / .307 / .293 / .298 | .61 - .66; .67 - .74 |
  | + metres to the side, ahead, behind (3 inputs in place of the distance) | .847 / .845 / .844 / .842 | .296 / .299 / .286 / .289 | .66 - .70; .74 - .79 |
  | + own way | .799 / .793 / .796 / .792 | .327 / .330 / .315 / .318 | .51 - .60; .60 - .66 |
  | + distance + own way | .832 / .830 / .831 / .826 | .307 / .308 / .294 / .298 | .61 - .66; .70 - .74 |
  | + all without GT (distance, side / ahead / behind, own way, heading across, angle to the sight line, long, chord) | .865 / .865 / .863 / .863 | .283 / .285 / .272 / .273 | .72 - .74; .77 - .81 |
  | + role, box, sight line, junction (GT; the network does not have them) | .849 / .847 / .844 / .844 | .294 / .297 / .285 / .287 | .67 - .70; .68 - .74 |
  | + the same + distance | .853 / .851 / .848 / .848 | .293 / .295 / .283 / .285 | .67 - .70; .70 - .76 |

  The distance takes .026 - .028 off the log-loss of the score; once role, box, sight line and junction are in, it takes .001 - .002 more, and its weight
  falls from -0.46 .. -0.60 to -0.15 .. -0.34 per 10 m. In that fit the sight line weighs -0.56 .. -0.64 per 10 m off the road and the junction -0.34 .. -0.60;
  the weights of the roles change sign between the two halves (will drive -0.4 against +0.6): the role as such does not say whether a link is right.
- **Where the confidence of section 18 (score + distance) is still wrong** (what the links say -> how often they are right; the four runs). Beyond 30 m: sight
  line on the road .84 - .86 -> .91 - .92; across a block .71 - .73 -> .62 - .64; in front .82 - .84 -> .88 - .89; to the side .73 - .75 -> .66 - .68; links
  with the car's heading .85 - .87 -> .92 - .93; across it .74 - .75 -> .66 - .68. Within 30 m: across the heading .91 - .92 -> .85 - .87; oblique
  .90 - .92 -> .84 - .88; inside a junction .90 - .92 -> .87 - .90.
- **Read (this chat's reading).** (1) The owner's doubt holds: the distance is mostly a stand-in. With the kind of lane and the line of sight known it adds 5 - 8 %
  of what it adds to the score alone. (2) On the lane the car will drive, with the sight line on the road, a link is right 94 - 99 % at every
  distance, also beyond 40 m; the neighbours 96 - 99 % from 10 m on. That part is easy, as the owner supposes. (3) Hard at every distance: lanes that run
  across the car's heading (links right .85 - .89 between 10 and 30 m, found .55 - .72 even within 20 m), the inside of a junction (found .77 - .81 within
  10 m), the lanes the car could take but does not ("can drive", found .66 - .71). Hard only far: what lies across a block (.59 - .60 right beyond 40 m),
  which includes the own route after a corner (.53 - .57). (4) The distance worked in section 18 because beyond 40 m half of the links lie across a block
  and half lie to the side. It is wrong in both directions where the two part: too sure of near cross lanes (by .05 - .06) and of near junction links (by
  .02 - .03), too unsure of far links that run with the car's heading (by .06). (5) What the network has without GT says it better than the distance: where
  the link lies (to the side, ahead, behind) and which way it runs against the car. Thirteen inputs of that kind reach AUROC .863 - .865 (distance
  .826 - .834), above the fit that is given role, box and sight line from the GT, and at 96 % right they keep .77 - .81 of the lane the car will drive
  (distance .67 - .74). (6) The network's own way from the car does not help as an input: it runs on around corners, where it is as wrong as everything
  else there.
- **Not covered.** The markings: not in the GT (above); the nuScenes map may carry a paint type per divider segment, which the lane GT does not read
  (unchecked). Buildings: the sight line over the drivable area is a stand-in, never compared with a picture. The junction: section 17 found turn paths that
  differ from the map's curve without being wrong, so "hard" there is partly the GT's. Heading, sector and sight line overlap (a cross lane lies to the side
  and behind a block): the tables do not separate them, the fits do only as far as a logistic can. Role "will drive" is the path the car really drives (not
  causal). The fits share VAL's 22 scenes, 11 a half, no interval; "all without GT" has 13 inputs and is less settled than the 3 of section 18. The says / is
  lines by class are the cross-fitted score + distance. No second reader has checked the script.

## 20. Can the road graph complete the junctions the lane graph misses? (2026-12-20; a diagnostic, no card, no verdict)
The owner, 2026-12-20, asked for ideas to connect the road and the lane level for more performance; this chat named as the cheapest open lead a completion of
the lane connectors at junctions from the road graph's turns (on 2026-12-01 the road head found .76 of the turns, the lanes reduced to roads .45; DESIGN R16),
and the owner said "Yes, check it". By hand on stored VAL outputs: the lane dumps of base v2 `E479.a_s0` / `_s1` and the road graphs `road_val.pkl` of
`road_v2_s0` / `_s1` (the road head trained on those frozen networks, section 14). CPU, nothing trained, no code changed, not the problem's score. Kept:
`runs/lane_center/road_v2_s0/scripts/junction_check.py`, `junction_check_2026-12-20.txt`.
- **The unit and the tests.** A GT lane connector inside an intersection (a lane GT segment of kind "connector" with `in_intersection`), both ends inside the
  scorer's box: 6.5 a frame, 24.3 m long on the mean. Lane ends there: a delivered node within 3 m of its first (last) point heading within 40 degrees of the
  lane. Lane way: the delivered lane graph has a directed way between such nodes of at most 1.3 x length + 8 m. Road way: the road graph has one between road
  nodes within 6 m of the two ends (heading within 40 degrees), at most 1.3 x length + 12 m (`road_eval`'s turn test with a wider radius: a road line is the
  carriageway's). The same test on the road-level GT finds .999 of the connectors: the matching sees the connections.
- **What is missing, and what the road graph knows of it** (seed 0 / seed 1; connectors a frame):

  | | lane way | road way | lane ends there |
  |---|---|---|---|
  | all connectors (6.5) | .821 / .820 | .941 / .928 | .942 / .939 |
  | will drive (1.1) | .889 / .874 | .983 / .944 | .951 / .959 |
  | can drive (0.3) | .760 / .774 | .868 / .878 | .913 / .951 |
  | turns 30 - 120 degrees (2.2) | .769 / .759 | .900 / .879 | .944 / .934 |

  The lane graph has no way for 1.16 / 1.17 connectors a frame (18 %). The road graph has the way for 0.90 / 0.91 of them (77 - 78 %; where the lane graph
  has the way, 96 - 98 %); for 0.64 / 0.65 a frame (10 % of all connectors) it has the way AND both lane ends are delivered: the room a completer could use.
  Of that room 0.06 / 0.09 a frame lie on the lane the car will drive, 0.03 / 0.04 on the lanes it can drive, 0.53 / 0.49 elsewhere; 0.34 / 0.33 are straight,
  0.30 / 0.31 turns. The entry node is a dead end for 0.08 / 0.10 of them, the exit node a start for 0.18 / 0.21: the lane graph mostly continues from those
  nodes, just not into this exit.
- **Completers read on their own proposals** (a proposal is right when both ends lie within 1 m of GT lane points that run with the nodes and the GT has a
  directed way between them of at most 1.3 x chord + 3 m; "recovered": a missed connector with both lane ends whose entry and exit nodes a proposal joins):

  | rule | proposals a frame | right | wrong a frame | missed connectors recovered a frame |
  |---|---|---|---|---|
  | dead end -> start 4 - 40 m ahead, geometry only | 1.54 / 1.58 | .154 / .169 | 1.30 / 1.31 | 0.02 / 0.02 |
  | the same, with a road way | 0.82 / 0.85 | .275 / .295 | 0.60 / 0.60 | 0.02 / 0.01 |
  | a turn (30 - 135 degrees) the lane graph does not make, 8 - 40 m, from a node that leaves by a link of 6 m or more (or a dead end) to one reached by such a link (or a start), geometry only | 13.16 / 13.59 | .070 / .075 | 12.24 / 12.57 | 0.23 / 0.23 |
  | the same, with a road way | 5.80 / 6.19 | .138 / .145 | 5.00 / 5.29 | 0.21 / 0.21 |
  | the same, the nearest target per entry node and side of the turn | 3.62 / 3.59 | .168 / .184 | 3.01 / 2.93 | 0.20 / 0.20 |

  Today the delivered graph has 164 links a frame, 20.7 / 20.8 of them wrong.
- **Read (this chat's reading).** (1) The room is real: the road graph holds three quarters of the junction connections the lane graph misses, and for more
  than half of the misses both lane ends are delivered. Little of it is on the car's own lanes (0.1 a frame). (2) The road graph cannot fill it: it knows that
  one road turns into another, not which lane into which lane. Its gate doubles the share of right turn proposals over geometry alone (.14 against .07) and
  halves the wrong ones, but even the tightest rule adds 3 wrong links for every 0.2 recovered connectors and 0.6 - 0.7 right links a frame. That costs more
  precision than it gains recall; the scorer was not run on it. (3) A dead-end completer reaches almost nothing: the misses leave from nodes that already go
  somewhere. (4) The choice of the lane pair has to come from the lane level: the lane head's own candidate score for the pair (gated by the road, tried on
  E441 in G0, section 11: +0.000 - 0.002 over its no-gate control), the head's own flags at the node (E491, the Experiment III chat), or the tracer's marks.
  So the completion from the road graph as it is gets no card; the road level adds "there is a turn here", the lane level must say where.
- **Not covered.** The scorer's own junction and topo F1 with the proposals added (not run; the reading above rests on the proposals' own right share).
  Only base v2 (the champion has no road head). Thresholds chosen once, before the numbers (3 m, 6 m, 40 degrees, 1.3 x + 8 / 12 m), not tuned; one
  tolerance for right. VAL's 22 scenes, no interval. A road graph with lane counts per carriageway (the road GT has `lane_count`, the head does not
  predict it) could narrow the pairing; not tried. No second reader has checked the script.

## 21. Does a lane-order rule pair the lanes through a junction, given the road turn? (2026-12-20; a diagnostic on the GT alone, no card, no verdict)
The owner, 2026-12-20: "Hoe to better connect road and lane level?"; this chat answered that the two levels have never been taught how they correspond (which
lane belongs to which road, at which place from the left), that section 20 failed for exactly that, and proposed a ceiling on the GT first; the owner: "Yes,
check it". On the lane GT alone: no network, CPU. VAL (873 frames) and the 873 TRAIN frames of the stored dump `E479.a_s0/token_train_live.pkl`, counted per
frame (a junction seen in 40 frames counts 40 times). Kept: `runs/lane_center/road_v2_s0/scripts/lane_order_check.py`, `lane_order_check_2026-12-20.txt`.
- **The setting.** From the GT connectors inside an intersection (both ends inside the box, as in section 20): lanes in (the connectors' first points, joined
  within 1 m and 20 degrees), grouped into approaches (heading within 25 degrees, abreast within 5 m, side by side chained within 6.5 m) and ordered left to
  right; lanes out and departures the same with the last points. A road turn is an (approach, departure) pair that a GT connector joins: what a road graph
  says. Class by the change of heading: straight (< 30 degrees), left / right (30 - 150), U-turn. The inner side of a turn is the side it turns to (the same
  rule in Boston, right-hand traffic, and Singapore, left-hand). Every rule is given the true approaches, departures and road turns.
- **The rules.** (1) Road turn only: a turn joins the innermost lane in to the innermost lane out; straight: every lane in to the lane out nearest to its
  straight line. (2) Plus how many lanes in take the turn (k from the GT): the k innermost lanes in to the k innermost lanes out in order; straight: the k
  lanes in nearest to a lane out. (3) Plus which lanes in take it: each to the lane out of the same rank from the inner side.
- **What nuScenes junctions look like.** VAL: 6.5 GT lane pairs and 5.4 road turns a frame; 1.3 - 1.6 lanes in and 1.3 - 1.5 lanes out per turn on the mean;
  half the turns (.49; Boston .63, Singapore .36) have more than one lane in or out. A left or right turn is taken by one lane in in 96 - 99 % of the cases,
  and that lane is the innermost one in 99.7 - 100 %. A lane in that fans out to two lanes out: 0 - 7 % (right turns in Boston 7 %).
- **The rules against the GT pairs** (precision / recall; VAL all, then VAL on the turns with more than one lane in or out; TRAIN in brackets, all):

  | rule | all | straight | left | right | more than one lane: all | straight | turns (left, right) |
  |---|---|---|---|---|---|---|---|
  | 1 road turn only | .859 / .962 (.912 / .968) | .799 / .967 | .998 / .975 | 1.000 / .938 | .774 / .935 | .705 / .946 | .995 / .951, 1.000 / .883 |
  | 2 + how many lanes | .984 / .966 (.985 / .972) | .975 / .959 | .998 / .998 | 1.000 / .965 | .971 / .941 | .960 / .933 | .995 / .995, 1.000 / .933 |
  | 3 + which lanes | .989 / .971 (.989 / .976) | .983 / .967 | 1.000 / 1.000 | 1.000 / .965 | .981 / .950 | .972 / .946 | 1.000 / 1.000, 1.000 / .933 |

  Rule 1 proposes 7.3 pairs a frame of which 1.0 are wrong, all of them straight (lanes in that only turn, sent straight as well); rule 2 proposes 6.4 with
  0.1 wrong. By city (rule 2, VAL): Singapore .999 / .986, Boston .969 / .947; TRAIN Boston .991 / .975, Singapore .976 / .967.
- **Read (this chat's reading).** (1) Given which roads join and the lanes in and out in their order, the lane pairs through a nuScenes junction follow almost
  without exception: a turn goes from the innermost lane in to the innermost lane out (right .998 - 1.000 on VAL, .974 - .997 on TRAIN), and a straight way continues the lane in. The
  only number a rule needs beyond the road turn is how many lanes go straight (which lanes in are turn-only): with it 98 % of the proposed pairs are
  right and 97 % of the GT pairs are found. (2) So the pairing that sank the completer of section 20 (right .14 - .18) is not hard in itself; that completer
  had no approaches, no order and no inner side. Lane order plus the road turn carries what the road graph alone could not. (3) nuScenes junctions are small
  (1.3 - 1.6 lanes per approach): half the turns are trivial (one lane in, one out), and the rule's success there says little. On the other half the rule
  still holds (turns .995 - 1.000 / .93 - .995, straight .96 / .93 with the number of lanes).
- **Not covered.** The rule is given the GT's approaches, departures and road turns: its numbers are a ceiling. On the stored outputs the lane graph delivers
  both ends of 94 % of the connectors and the road graph the turn of 77 - 78 % of those the lane graph misses (section 20), and the approaches would have to be
  built from the delivered nodes; that is not measured. The approach grouping is this chat's (5 m, 6.5 m, 25 degrees); connectors cut by the box are left
  out, so an approach can lack a lane. Counted per frame, not per junction; VAL's 22 scenes, no interval. No second reader has checked the script.

## 22. Given the true turns, can a pairing step add the junction connectors the lane graph misses? (2026-12-20; an oracle on stored outputs, no card, no verdict)
The owner, 2026-12-20: "Run the oracle" (to the proposal: pair the delivered lane ends through a crossing by the road level's turns and lane counts, on
stored outputs, before any training). By hand on the stored VAL dumps of base v2 (`E479.a_s0` / `_s1`) and the lane GT; CPU, nothing trained, no code
changed. Scored by the problem's scorer through the adapter's own metric (`adapter.LaneGraph`); the run without additions gives the recorded topo F1 to 1e-6.
Kept: `runs/lane_center/road_v2_s0/scripts/junction_oracle.py`, `junction_oracle_2026-12-20.txt`. The reading rule was written into the script before the
first full run; the rule `tableT` was added after a smoke run of 22 frames, before the full run.
- **The setting.** The unit of section 20. Lane ends: the GT connectors' first (last) points, joined within 1.25 m and 30 degrees. Arms: lane ends of one
  kind side by side (heading within 30 degrees, at most 6 m across and 8 m along, chained), their lanes counted and indexed from the left. A true turn: an
  (entry arm, exit arm) pair a GT connector joins; a lane pair of it is TRUE when a GT connector joins exactly its two lane ends. Rules that choose among
  the lane pairs of the true turns: `all` (the turn alone), `index` (a left turn joins equal indices from the left, a right turn from the right, straight
  either), `table` (the TRUE share per traffic side, turn class, lane counts and indices, counted on the other half of the VAL scenes; chosen at >= 0.5),
  `tableT` (the same counted on every 4th TRAIN keyframe: 2104 frames, 306 keys), `true`. A chosen pair becomes a link between the delivered nodes nearest
  its two lane ends (within 3 m, heading within 40 degrees) unless the lane graph has that way already; the link is a cubic with the head's handle scales
  where the pair is a stored candidate, else 0.36.
- **The GT alone.** 12.7 lane pairs of true turns a frame, 6.5 of them TRUE; 35 % of the TRUE pairs lie in a turn of one lane into one lane. Precision /
  recall: `all` .513 / 1.000, `index` .816 / .959, `table` .928 / .961, `tableT` .929 / .959 (far from TRAIN .969 / .989); on turns with more than one lane
  on a side `tableT` .893 / .937. (Section 21: .984 / .966 with the number of lanes that take the turn given as well.)
- **On the delivered graph** (seed 0 / seed 1). The lane graph has no way for 1.16 / 1.17 of the 6.5 GT connectors a frame; for 0.78 / 0.77 of them both
  lane ends are delivered. Differences against the run without additions:

  | rule | links added a frame | right | wrong a frame | topo F1 | junction F1 | junction P | junction R | far: topo F1 | far: junction F1 | scenes, junction F1 up - down |
  |---|---|---|---|---|---|---|---|---|---|---|
  | the run | | | | .8017 / .8017 | .5491 / .5537 | .520 / .519 | .581 / .594 | .7802 / .7757 | .3673 / .3644 | |
  | all | 5.88 / 5.79 | .114 / .108 | 5.21 / 5.17 | -.0514 / -.0518 | -.0218 / -.0290 | -.125 / -.127 | +.211 / +.200 | -.038 / -.035 | +.122 / +.135 | 12 - 9 / 12 - 10 |
  | index | 1.82 / 1.84 | .328 / .322 | 1.23 / 1.25 | -.0008 / -.0009 | +.0478 / +.0434 | -.027 / -.029 | +.174 / +.171 | +.001 / +.004 | +.131 / +.139 | 14 - 7 / 15 - 7 |
  | table | 1.09 / 1.09 | .548 / .535 | 0.49 / 0.51 | +.0098 / +.0093 | +.0703 / +.0670 | +.010 / +.009 | +.163 / +.160 | +.013 / +.016 | +.139 / +.141 | 17 - 4 / 19 - 3 |
  | tableT | 1.08 / 1.08 | .560 / .549 | 0.48 / 0.49 | +.0109 / +.0103 | +.0705 / +.0679 | +.011 / +.010 | +.161 / +.160 | +.017 / +.021 | +.143 / +.151 | 17 - 4 / 19 - 3 |
  | true | 0.78 / 0.77 | .849 / .812 | 0.12 / 0.14 | +.0161 / +.0154 | +.0995 / +.0882 | +.049 / +.041 | +.172 / +.158 | +.017 / +.022 | +.149 / +.153 | 20 - 1 / 21 - 1 |

  Near TRAIN (669 frames) `tableT` adds +.0095 / +.0078 topo F1 and +.0533 / +.0492 junction F1. Every rule but `all` adds F1@1.0 (+.004 - .011) and lanes
  found (+.02 - .04).
- **By the rule written before.** (1) `true` adds at least 0.04 junction F1 on both seeds (+.0995 / +.0882): a pairing step between delivered lane ends is
  not closed. (2) `table` reaches 71 % / 76 % of `true`'s junction F1 gain with topo F1 up (+.0098 / +.0093), and `tableT` 71 % / 77 %: by the rule's words
  the road level's turns and lane counts are enough to pair, go on to a design.
- **The critic's check** (`ar-critic`, mode code, 2026-12-20: REVISE, the reading, not the code; a full run again not needed). Verified by running: the sign of
  the lane index against the GT's `left` / `right` lists (1674 of 1674) and `lane_index` (477 of 479); the turn class on all 650 turns of 30 - 150 degrees;
  TRAIN, VAL and TEST tokens disjoint; the gate against section 20's lane way (100 of 100); the run's recorded score. Taken into this reading: (a) an added
  link is one cubic between two nodes, so every topo F1 gain above is a lower bound (the true pairs drawn along the GT's own path add +0.029 instead of
  +0.019 topo F1 on 109 frames of seed 0; junction F1 the same). (b) The output file's "recovered" counts a hit by a wrong link too (15 of 100 of `true`'s):
  read the column `right`. (c) Junction F1 counts places where three or more links meet within 3 m, not pairs: `all`, right .18, gets +.122 of `true`'s +.149
  far from TRAIN, and `table`'s wrong links (45 % of what it adds) cost by its estimate about 0.004 topo F1 and 0.012 topo precision. So rule (2)'s "enough to
  pair" overstates it: it licenses a design card, not a claim. (d) The script's "wrong" (1 m at both nodes) is stricter than the scorer: `true`'s wrong
  links still add junction F1. (e) The lanes of an arm are the lane ends that carry a connector; against the GT's `lane_count` of the feeding lane that is
  smaller for 19 and larger for 2 of 192 entry lanes (exits 283 of 287 equal). A road head would learn the road's count.
- **Read (this chat's reading).** Section 20 failed for the lane pair, and section 21 showed on the GT that the turn and the lane order give it. On the
  delivered graph the same holds: given the true turns, a lane-order convention counted on TRAIN adds +0.07 junction F1 and +0.01 topo F1 on both seeds, in 17
  and 19 of the 22 scenes, and far from TRAIN +0.14 - 0.15 junction F1, where the lanes lose most. The turn without the lane order loses 0.05 topo F1. The
  oracle gives away the true crossings, arms and turns, the place and heading of every lane end and the node that belongs to it; the road head finds .54 of
  the turns far from TRAIN (section 14). Whether the road level may change the lane graph is the owner's (R16). Section 23 is the target to discuss; on the owner's word it takes no separate step.
- **Not covered.** No interval (22 scenes; the scene counts are in the output). Thresholds chosen once (1.25 m, 30 degrees, 6 / 8 m, 3 m, 40 degrees). E490's
  open-end cut was not applied first. One base (base v2).

## 23. A target architecture to discuss (2026-12-20; a draft, nothing decided, built or started)
The owner, 2026-12-20: "Build a target architecture goal to discuss changes planned against todays architecture", and on the first draft (a separate pairing
step at the crossings): "Do not go away for this architecture from well established bottom up architectures, maybe use them, add croos information exchange,
e.g. joint self attention". The page, a diagram that switches between today and the target: https://claude.ai/artifact/Pen9fbdcYoik2QVbRyuQcu (private to the
owner until they share it).
- **The form.** Both levels bottom-up: nodes, tokens, self-attention, wiring. The lane chain is today's. The road level gets the same form (E473's road branch,
  tag `archive/lane/road-joint`: road nodes on 4 m cells, the strongest 256, road self-attention, road links and types), in the place of the spline tracker
  and its rule read-out. The two token sets read each other in joint self-attention layers (self, joint, self, joint, self, E473's).
- **What is new against E473, which tied** (+0.006 topo F1; open - blocked 0.000 / -0.002, though the lanes did read the road tokens): the exchange is taught.
  Road nodes learn the lanes per travel direction; each lane token learns its road node and its place from the left, as a loss on the cross pairs (training
  only). Section 22 says what there is to win: true turns plus a lane order add +0.07 junction F1 and +0.01 topo F1 to base v2's outputs; that attention
  learns it is not shown.
- **The changes.** Δ1 the lane delivery on base v2 with E490's open-end cut (measured). Δ2 the road level bottom-up (E473: road F1 .93, path .80 - .82, turns
  .79 - .81; the tracer on base v2: F1 .943 / .939, path .923 / .918, turns .80 / .77, so bottom-up is behind on paths). Δ3 the joint layers. Δ4 the taught
  pairs. Δ5 the map's roads as a third token set in the same layers (R9; R15 is touched, map tokens could move links). Δ6 a confidence on every link.
- **Left out on purpose:** the separate pairing step, the top-down lines and tracers (their chats), a road level as filter or completer on the finished graph.
  The lane graph is still read from the token dump: `evaluation/adapter.py` stays.
- **Build order, cheapest doubt first.** 0 the ceiling of the exchange, carded as E496 (2026-12-20, coded and checked on the branch `lane/true-road-tokens`, two critic passes; the first smoke run on 2026-12-22 stopped at step 50 on its own kill, which asked a gradient of tensors that have none by construction, fixed, tip e5953873; both smoke runs through; `blocked_s0` started 2026-12-22 11:34 on the snapshot a0c8e53c30ee, then `geom_s0`, `full_s0` under the card's pilot rule). **Result, seed 0 only (2026-12-22): gate not met, no evidence of the +0.03 and none of its absence**: junction F1 `blocked` 0.5383, `geom` 0.5335, `full` 0.5399 (topo F1 0.7944 / 0.7955 / 0.7991; base v2 0.5491 / 0.8017); `full` - `geom` +0.0064 (95 % interval -0.0177 .. +0.0428), `full` - `blocked` +0.0016, `geom` - `blocked` -0.0048; near TRAIN +0.0112, far TRAIN -0.0189 (`full` - `geom`); at multi-lane crossings both open arms lose recall against `blocked` (-0.057, -0.046). Seed 1 stopped by the master chat after seed 0 was read (the per-seed +0.015 had failed, so no seed-1 result could meet the gate; the owner may still ask for it); no token holds its own place in the lane order, the open explanation of the oracle's +0.07 (section 22). Card: `experiments/E496_true_road_tokens/experiment.md`, "Conclusion", branch commit 4196f340. Design of the run: the joint layers read TRUE road
  tokens and the token head alone is trained on base v2's frozen B'; all road facts against road tokens that hold only the position, and against the
  pairs blocked; if turns and lane counts add nothing through attention, stop. 1 E473 again on base v2 with the taught pairs,
  open against blocked, two seeds, near / far. 2 map tokens, only if 1 gains. 3 the confidence, beside them.
- **The map (2026-12-22; the owner in the master chat: "Straßenwissen wäre natürlich auch ein Anknüpfungspunkt für OSM Maps"; a remark, not a go for a build, after "Nicht jetzt" of 2026-12-07).**
  If E496's gate is met, one candidate for the next card is the same exchange with road tokens built from OSM in place of the true ones, beside the predicted road level.
  OSM as a network input was never tested, only as an output filter, which gained nothing. What exists: `data/osm/osm_<area>.json` (four areas) and the check of
  2026-12-06 (road length, connections and lane counts against the road-level GT on VAL; `turn:lanes` is rarely tagged, so the turns of a real map are mostly missing).
  R15 and R16 stay the owner's to open before any candidate.
- **What speaks against it.** Both levels read one pyramid (the exchange adds structure, no information; only the map adds information); E463 and E473 tied;
  E473's network was about 15 ms a frame slower than the champion's (read against another session's control); both levels fail far from TRAIN.
- **For the owner.** (1) May the road level change the lane graph (R16)? (2) Is step 0 the next card? (3) Road output: the bottom-up road graph although its
  paths are behind, or the tracer's graph as output and road tokens for the exchange only? (4) May the map move delivered links (R15)? (5) A time budget for
  both levels, and whether a record's time is taken replayed.

## 24. The lane-order completer without the oracle: the road head's turns and the delivered lanes (2026-12-20; a diagnostic on stored outputs, no card, no verdict)
The owner, 2026-12-20: "Yes, try it" (to: try the lane-order completer of section 21 on the stored network outputs). Section 22 gave the pairing step the true
crossings, arms, turns and lane ends; here nothing of the GT makes a proposal (the GT only judges): the turns come from the road head (`road_v2_s0` / `_s1`,
trained on the frozen base v2), the lane ends and their order from the delivered lane graph of base v2 (`E479.a_s0` / `_s1`). By hand on the stored VAL dumps;
CPU, nothing trained, no code changed; scored like section 22 (the run without additions gives the recorded topo F1 to 1e-6). Kept:
`runs/lane_center/road_v2_s0/scripts/junction_order.py`, `junction_order_2026-12-20.txt`. The reading rule was written into the script before the first full
run; after the smoke run (22 frames) the mouth test was put into every rule but the first two (see below), the thresholds of the reading unchanged.
- **The completer.** Candidates among the delivered nodes within 46 m: a turn a -> b (chord 8 - 40 m, b ahead, heading change 30 - 135 degrees, no way a -> b in
  the lane graph), or straight (a dead end to a start 4 - 40 m ahead, heading within 30 degrees, at most 2 m off a's line). Tests: `road` (the road graph has a
  directed way from near a to near b, section 20), `road GT` (the same in the road GT), `inner` (no delivered node 2 - 6.5 m beside a, and none beside b, on
  the side the turn goes to: innermost lane in to innermost lane out), `mouth` (a leaves by a link of 6 m or more or is a dead end, b is reached by one or is
  a start: the lane graph's own cue for a junction mouth). Every rule keeps a pair only when it is the nearest for its entry node and side and for its exit
  node and side. Without the mouth test every delivered node is a lane end: 1088 - 1115 candidates a frame.
- **The numbers** (seed 0 / seed 1; the room: missed GT connectors with both lane ends delivered, 0.78 / 0.77 a frame, 0.42 of them turns):

  | rule | links a frame | right | wrong a frame | room recovered a frame | topo F1 | junction F1 | far: topo F1 | far: junction F1 | scenes, junction F1 up - down |
  |---|---|---|---|---|---|---|---|---|---|
  | the run | | | | | .8017 / .8017 | .5491 / .5537 | .7802 / .7757 | .3673 / .3644 | |
  | turn, road (any node) | 6.18 / 5.86 | .149 / .154 | 5.26 / 4.96 | .20 / .19 | -.0529 / -.0477 | -.1580 / -.1496 | -.037 / -.029 | -.072 / -.058 | 3 - 18 / 2 - 19 |
  | order, road (any node) | 3.27 / 3.02 | .260 / .287 | 2.42 / 2.15 | .15 / .16 | -.0201 / -.0155 | -.0949 / -.0751 | -.012 / -.009 | -.045 / -.031 | 4 - 17 / 4 - 17 |
  | turn, road, mouth | 2.50 / 2.49 | .189 / .213 | 2.03 / 1.96 | .18 / .18 | -.0226 / -.0209 | -.0151 / -.0166 | -.016 / -.011 | +.027 / +.030 | 10 - 11 / 9 - 12 |
  | order, no road, mouth | 2.72 / 2.78 | .164 / .200 | 2.28 / 2.22 | .13 / .16 | -.0224 / -.0222 | -.0267 / -.0207 | -.022 / -.020 | -.005 / +.007 | 10 - 11 / 8 - 13 |
  | order, road, mouth | 0.92 / 1.03 | .491 / .526 | 0.47 / 0.49 | .14 / .16 | -.0007 / -.0010 | +.0149 / +.0183 | +.001 / -.000 | +.019 / +.021 | 15 - 6 / 16 - 5 |
  | order+straight, road, mouth | 1.15 / 1.26 | .503 / .552 | 0.57 / 0.57 | .15 / .17 | +.0011 / +.0014 | +.0135 / +.0167 | +.004 / +.007 | +.019 / +.021 | 15 - 6 / 14 - 7 |
  | order+straight, road GT, mouth | 1.09 / 1.18 | .585 / .650 | 0.45 / 0.41 | .16 / .18 | +.0023 / +.0028 | +.0219 / +.0254 | +.008 / +.012 | +.034 / +.044 | 16 - 5 / 16 - 4 |
  | section 22, `tableT` (oracle) | 1.08 / 1.08 | .560 / .549 | 0.48 / 0.49 | | +.0109 / +.0103 | +.0705 / +.0679 | +.017 / +.021 | +.143 / +.151 | 17 - 4 / 19 - 3 |

- **Where the missed turns are lost** (`order, road, mouth`; 0.42 a frame with both lane ends delivered): a candidate pair joins their lane-end nodes for
  0.36 / 0.36, it passes the mouth test for 0.23 / 0.23, and the inner test for 0.15 / 0.18, and the road gate for 0.14 / 0.16, and is kept by the mutual
  nearest for 0.13 / 0.16. The 0.36 / 0.35 missed straight connectors a frame are not breaks between a dead end and a start: the straight family recovers
  0.01 of them. A right link is not always a recovered connector: 0.58 / 0.70 right links a frame against 0.15 / 0.17 recovered.
- **By the rule written before.** (1) `order, road, mouth` adds +0.0149 / +0.0183 junction F1, below the 0.02 the rule asks on both seeds, at topo F1 -0.0007
  / -0.0010: by its words the delivered lanes lose what the oracle's GT arms gave, and the exchange has to bring the arms too. (2) True road turns with the
  delivered lanes (`road GT`) +0.0219 / +0.0254 junction F1 against the road head's +0.0135 / +0.0167: the road head's errors cost about 0.008 - 0.009;
  against the oracle's `tableT` (+0.0705 / +0.0679) the delivered lanes cost about 0.042 - 0.049, the larger part. (3) The lane order without the road gate
  loses junction F1 (-0.027 / -0.021), and the road turn without the lane order too (-0.015 / -0.017): neither is enough alone.
- **Read (this chat's reading).** Without the oracle a completer keeps about a quarter of the oracle's junction F1 gain (+0.015 - 0.018 against +0.068 -
  0.071) at equal topo F1, in 15 - 16 of 22 scenes; far from TRAIN +0.019 - 0.021 against +0.14 - 0.15. What the oracle gave and the delivered graph lacks is
  on the lane side: which node is a lane end at a junction mouth and its place among the lanes beside it (the mouth and inner tests leave 0.15 - 0.18 of
  0.42 turns a frame), and the missed straight connectors. For section 23 and E496 (the true road knowledge for the token head): the road turn helps only
  together with a lane end's role and place from the left (section 23's taught pairs, Δ4); a turn alone loses here. A completer of this kind is no candidate
  (section 23 leaves it out; E490's open-end cut alone gave +0.04 - 0.05 junction F1 at equal topo F1, and the two were not stacked here).
- **Not covered.** No interval (22 scenes; the scene counts are above). Thresholds chosen once (2 - 6.5 m beside, 8 m along, 30 degrees, a 6 m link, the
  mutual nearest); the mouth test was added to the rules after the smoke run. A link is one cubic between two nodes, so topo F1 gains are lower bounds
  (section 22's (a)). One base (base v2), E490's cut not applied first. No second reader has checked the script.
