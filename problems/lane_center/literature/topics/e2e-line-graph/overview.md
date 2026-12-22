# Overview - e2e-line-graph: differentiable, simple ways to better links, lines and junctions (2026-12-23)

Built from [candidates.md](candidates.md) (four scans), `DESIGN.md`, `PROBLEM.md` and the experiment cards named. The topic has **no deep notes, no table.md and no check.md**: paper facts are the scans' own reading and are not spot-checked. "Transfer", ranking and first tests are judgement. Chain terms and rules: R1 (differentiable up to the output, no new rule step), R3 (simple, cheap), R4 (one token set, wiring is attention), R8 (matching only inside the loss).

**Digest**
1. Read E498 first: both ends of a link choose (source and target softmax); why now: it is written, costs 324 parameters, and aims at the false merges.
2. Next, a learned suppressor for stubs and duplicate tokens in place of rule steps (the close-token step, the open-end layer); why now: two papers match NMS without it, and our two rules are worth a known amount to compare with.
3. No found idea bears on the TRAIN / VAL gap (topology F1 0.86 / 0.78): do not expect a new loss or output layer from this list to close it.

**Two facts of tonight** (diagnostics of 2026-12-23, no record)
- (a) The two-sided softmax is taken up as E498 (branch `lane/mutual-wiring`, checkout `.claude/worktrees/mutual-wiring`, `experiments/E498_mutual_wiring/experiment.md`; no result there yet). It takes from the literature the two-direction rule of QDTrack, LoFTR and LightGlue and Trackastra's per-target side, but with two softmaxes that each allow several links and their minimum, because a lane graph splits and merges. Untrained column normalisation hurts (topology F1 -0.038 / -0.040, junction F1 -0.18 / -0.19): the target side has to be learned.
- (b) A learned second look across the lane was probed on stored features and refuted: a small read of the maps across the lane places nodes no better than they are, although perfect sideways placement would give topology F1 0.841 to 0.868 instead of 0.804 (146 frames). That room is the perception's.

## State of the art (not comparable with each other; scan reading, `checked`)
| method | idea | number | code |
|---|---|---|---|
| Polar R-CNN | graph block over higher-scored near lanes replaces NMS | CULane F1@50 80.81 with and without NMS; 47.11 without the block | yes, licence not stated |
| MDS-DETR | one attention layer: a query sees only higher-scored ones | COCO mAP 47.7 -> 49.8 over plain self-attention | yes |
| LaneGAP (TP04) | lane graph as parallel root-to-leaf paths, joined by a rule | junction / TOPO F1 +6.8 / +6.4 over MapTR (nuScenes) | path extraction in MapTR, MIT (`digest`) |
| UniTopo (TP06) | joined lane pairs as extra queries | TOP_ll 23.9 -> 30.1 on TopoLogic (OpenLane-V2 A) | yes |
| TopoReach | junction lines replaced by entry-to-exit reachability | RTOPll 26.8 -> 32.7 (OpenLane-V2 A) | announced |

## Techniques ranked by expected transfer to our chain
| rank | technique and mechanism | differentiable | cost | evidence (candidate ids) |
|---|---|---|---|---|
| 1 | **Two-sided link softmax.** Each target also chooses its predecessors; the link takes the more doubtful end. | yes; the minimum is a fixed step with a gradient | 324 parameters, one softmax; under 0.1 ms (card's guess); about 3 h a run | qdtrack-bisoftmax, loftr-dual-softmax, lightglue-double-softmax, trackastra-parental, marginal-inference-mot (inference only: IDF1 73.7 -> 74.7) |
| 2 | **Learned suppressor.** Each token or link attends to stronger neighbours and lowers its own existence. | yes; the "higher-scored" mask is a hard order without gradient | one small layer; about 0.33 M parameters in relation-nms; MDS-DETR +9 % memory | polar-rcnn, mds-detr, relation-nms; yolov10-dual loses a little without NMS |
| 3 | **Walk loss with a false-mass term.** Multi-step walks on the successor matrix W against the true k-step targets, or a soft TOPO precision and recall from seed tokens. | yes (max-min forms pass gradient to the bottleneck link only) | a few lines, no inference cost | contrastive-walk, cldice (ratios), supervised-walks, malis, widest-path |
| 4 | **Whole-scene render loss.** All predicted links are drawn additively into one raster, so doubles and gaps are charged (scan's inference, not a paper's). | yes | training only | mapvr (per instance: AP_raster 24.3 -> 31.2), bezier-splatting, gsmap |
| 5 | **Unrolled mean field.** Consecutive links raise each other for 3 rounds; variant: incoming and outgoing messages summed apart. | yes | paper: 1150 -> 1006 sentences/s; ours not estimated | mfvi-second-order (UAS +0.15), mpntrack-flow (split sums: IDF1 67.3 -> 70.0) |
| 6 | **Reachability for junction pairs.** An extra entry-to-exit label per ordered pair from the tokens. | yes as a loss | one pair head | toporeach; delivers no geometry, so only as an auxiliary (judgement) |
| 7 | **Whole lines decoded in parallel.** Path queries, one line each. | the found forms need a merge rule or a sequence read-out (R1) | large | TP04, reftr, algt, GR14 |

## For experiment planning
Gap 1 of `PROBLEM.md` is junction recall and the TRAIN / VAL gap. Ranks as above.

| rank | gap attacked | tried here | first cheap test |
|---|---|---|---|
| 1 | false merges (junction precision) | E274 (dual softmax on long links, old chain): junction F1 +0.003 / +0.000, CUT; E287 TIE (its control used one); E302 Sinkhorn never run; **E498 now** | E498 as written; do not open a second card |
| 2 | stubs beside a chain; rule steps (R1) | registered as K09, a run not checked. The fixed rules: E430 close-token step topo F1 +0.017 KEEP; E490 open-end layer junction F1 +0.049 / +0.050; E429 random thinning TIE | after E498's question 2: fit a one-layer suppressor on stored tokens (CPU, scenes split) and compare with the rule on the same frames; go on only if it reaches the rule |
| 3 | junction F1, lanes found | E431 path loss (soft reach, with a term for unconnected pairs): TIE, lanes found +0.031, duplicates guard broken; E433 with the close-token step TIE. The walk, max-min and ratio forms: not checked | on stored outputs, CPU: where does the gradient of the loss fall, on the false stubs and merges or spread over true links? No training unless it falls on the false ones |
| 4 | duplicates, gaps | K116 named for E120; a run not checked | on stored outputs: does the render error separate frames or links with doubles and gaps better than the token likelihood does? |
| 5 | wiring consistency | E392 (messages along soft links): +0.007 topo F1, TIE, cost bar missed; the mean-field form: not checked | only after 1; one round on the two-sided scores, stored tokens |
| 6 | junction recall (long links through crossings) | not checked | count on VAL how many missed long links a reachability score from stored tokens ranks above the 0.2 threshold |
| 7 | line form, lanes found | the line read-out is under way (tracer; E494 top-down lines, seed 0: lane graph kept, one seed); E31 / E32 matched sparse decoder lost | none from this topic; the found papers add no rule-free decoder |

## The TRAIN / VAL gap (champion topology F1 0.86 / 0.78)
**None of the found ideas bears on it with evidence.** No scan asked about it and no candidate row reports a gain that is larger on unseen scenes. Ranks 1 to 6 change how links are scored, trained or cleaned on the same features; a learned output part could also widen the gap (judgement), so read TRAIN beside VAL in any of them. What the project has (not literature): E487 puts part of the gap on the frozen backbone, which was trained on the TRAIN scenes; its bundle with turned items narrowed the gap to 0.062 by a lower TRAIN score, not a higher VAL score (one seed, parts not apart); training noise on the tokens did not close it (E381 TIE); fact (b) points the same way for node placement.

## Detail links
No table and no topic notes. Candidates: [candidates.md](candidates.md). Notes of ours that the ranking rests on: [MH31](../../papers/MH31_relation-networks-for-duplicate-removal.md), [VS28](../../papers/VS28_polar-r-cnn-local-polar.md), [MH21](../../papers/MH21_yolov10-consistent-dual-assignments.md), [VM32](../../papers/VM32_mapvr.md), [C31](../../papers/C31_lightglue-matchability-scores-instead-of.md), [TP04](../../papers/TP04_lanegap.md), [TP06](../../papers/TP06_unitopo.md), [GR14](../../papers/GR14_rntr.md). Neighbour topic on junction pairs: [junction-connectivity](../junction-connectivity/overview.md).

## Open questions the literature does not answer
- Two-sided against one-sided scores where links fork AND merge: no page measures it.
- A differentiable TOPO or APLS surrogate for a lane or road graph: none found (a short search).
- A learned replacement for gap closing or open-end cutting with a with / without number: none found.
- Whether any of these layers beats self-attention of equal cost on a spatial graph: no page compares it.

## What not to do (tried by us or shown not to work, with ids)
- No recall-only connectivity loss (skeleton-recall): E431's gain came with duplicates (0.068 -> 0.102).
- No untrained column normalisation on the delivered probabilities (fact (a)).
- No second look across the lane on the present features (fact (b)).
- No learned thresholds by a soft-F1 surrogate (R7, E388). A soft hysteresis (diffdp-forward-backward) would have to show why it differs.
- No solver layer to start with (lp-sparsemap, structured-attention): small gains in other tasks, hard solver or about 5x slower training (R3).
- Do not train the fixed soft output layers inside the forward again as they are (E425 CUT, topo F1 -0.019).
