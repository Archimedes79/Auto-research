# 5. Quantitative results

Table: VAL, 873 frames in 22 scenes, at the decode of the champion (link 0.3 / 0.2, node kept below a `none` probability of 0.6). Champion = the stored weights (E396), retrained = this experiment. Higher is better except in the last three rows.

| metric | champion s0 | **retrained s0** | champion s1 | **retrained s1** |
|---|---|---|---|---|
| topo F1 (score) | {{c0_topo}} | **{{r0_topo}}** | {{c1_topo}} | **{{r1_topo}}** |
| junction F1 (3 m) | {{c0_junc}} | **{{r0_junc}}** | {{c1_junc}} | **{{r1_junc}}** |
| junction precision | {{c0_juncp}} | **{{r0_juncp}}** | {{c1_juncp}} | **{{r1_juncp}}** |
| junction recall | {{c0_juncr}} | **{{r0_juncr}}** | {{c1_juncr}} | **{{r1_juncr}}** |
| F1 at 0.5 m | {{c0_f05}} | **{{r0_f05}}** | {{c1_f05}} | **{{r1_f05}}** |
| F1 at 1 m | {{c0_f1}} | **{{r0_f1}}** | {{c1_f1}} | **{{r1_f1}}** |
| share of lanes found | {{c0_found}} | **{{r0_found}}** | {{c1_found}} | **{{r1_found}}** |
| share of false length | {{c0_false}} | **{{r0_false}}** | {{c1_false}} | **{{r1_false}}** |
| share of duplicates | {{c0_dup}} | **{{r0_dup}}** | {{c1_dup}} | **{{r1_dup}}** |
| vertices per 100 m (Douglas-Peucker) | {{c0_vert}} | **{{r0_vert}}** | {{c1_vert}} | **{{r1_vert}}** |

Table: The verdict of the system: topo F1 retrained minus champion, paired bootstrap over the 22 scenes, noise band 0.010.

| | difference | interval |
|---|---|---|
| both seeds pooled | {{pooled_diff}} | {{pooled_lo}} to {{pooled_hi}} |
| seed 0 | {{s0_diff}} | {{s0_lo}} to {{s0_hi}} |
| seed 1 | {{s1_diff}} | {{s1_lo}} to {{s1_hi}} |

Verdict **{{verdict}}**: {{verdict_reason}}.

Table: Is it the same training? The retrained runs against the logs and weights of the original champion runs (diagnostics, recorded in the card).

| check | seed 0 | seed 1 |
|---|---|---|
| stage 1: first loss, as in the original | {{first0}} | {{first1}} |
| stage 1: logged steps with the original's link counts | {{d_logged0}} | {{d_logged1}} |
| stage 1: weight tensors identical to the original | {{d_w1_0}} | {{d_w1_1}} |
| stage 2: logged steps equal to the original | {{d_steps2_0}} | {{d_steps2_1}} |
| stage 2: head tensors identical | {{d_w2_0}} | {{d_w2_1}} |
| stage 2: B' tensors identical | {{d_wb_0}} | {{d_wb_1}} |
| VAL numbers identical to the champion's | {{d_val0}} | {{d_val1}} |

The model files differ in their hash even where every tensor is equal, since a model file also records the name of its run.

**The crash.** Stage 2 of seed 1 failed at step 1684 with `CUDA error: unknown error`; a training chain of another chat had been running on
the same GPU since 22:39. `research resume --failed` continued it from the checkpoint of step 1500. A resumed stage draws a new batch order,
so seed 1 is an exact repeat only up to there; the rest of its difference is the noise of another batch order.

Table: Wall-clock time of the steps in seconds (one RTX 3060, shared). The seeds ran partly side by side, seed 1 started when seed 0 was in stage 2; the original runs are the ones the champion came from.

| step | seed 0 | seed 1 | original seed 0 / 1 (training loop only) |
|---|---|---|---|
| stage 1, 12,000 steps | {{sec_stage1_0}} | {{sec_stage1_1}} | 2506 / 2493 |
| stage 2, 3,000 steps | {{sec_stage2_0}} | 607 to the crash, then {{sec_stage2_1}} | 1472 / 1456 |
| predict (dump on VAL) | {{sec_predict_0}} | {{sec_predict_1}} | |
| evaluate (CPU) | {{sec_evaluate_0}} | {{sec_evaluate_1}} | |

{{d_wall}}

**Time per frame of the network.** {{d_timing}}

Table: Tests of the system before the training (seconds).

| test | result | seconds |
|---|---|---|
| research core self-test (whole chain on a toy) | passed | 133 |
| Evaluation self-test | 37 of 37 | 18 |
| trainkit, reporter and drawing-tool self-tests | passed | 5 |
| lane tests (`research tests`, 9 of 9) | passed | 2032 |
| of these: stage-2 trainer test `test_jlive_train` | passed | 1442 |
| anchor of the champion (stored dump scored again) | no number differs | 79 |
| live tokens on TRAIN against the cache, 40 frames per seed (GPU) | bit for bit | 17 |
| layering of the network code (run by hand) | passed | |
