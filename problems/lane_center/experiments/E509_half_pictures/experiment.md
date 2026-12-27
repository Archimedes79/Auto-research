# E509 The lane network on the front network that reads half pictures

The card is the json block below: `research check <problem> E509` checks it, `research start` freezes it in the snapshot. What the runs do,
how the verdict is made and what counts is the card as the snapshot holds it; a changed experiment is a new experiment.

```json card
{
 "id": "E509",
 "title": "The lane network on the front network that reads half pictures",
 "question": "E505 taught the camera encoder to read pictures of half the side; the whole front network then takes 124 ms a frame in place of 201 (half precision and compiled) or 387 (as published). The untouched lane network reads worse on its maps (`untrained` below: the same chain, features and memory both from this front network). Does the lane network win that back when it is trained on these maps?",
 "hypothesis": "The loss has two parts: maps that look different from what the lane network learned on, which its training can take up, and detail that is gone, which it cannot. Expected: at least half of the untrained loss in F1@0.5 comes back, topology F1 ends about 0.004 lower than the control. AGAINST IT: the maps are 0.45 of a channel's spread off on VAL and, by the teaching loss (0.0935, so at least 0.43), about as far on the frames the encoder was taught on: nothing says that the lane network finds in them what the encoder has not learned to draw.",
 "prediction": -0.004,
 "kind": "compare",
 "control": "memory",
 "seeds": [
  0
 ],
 "steps": [
  "stage2",
  "predict",
  "evaluate"
 ],
 "arms": {
  "memory": {
   "from": "E503.start",
   "note": "E499.carried's weights with the start rule, without the open-end layer: the published front network on full pictures, features in fp32"
  },
  "half": {
   "set": {
    "stage1": {
     "fork_loss": "all"
    },
    "stage2": {
     "fork_loss": "all",
     "node_d": 128,
     "head_d": 128,
     "head_ffn": 256,
     "ctx_append": "4,8",
     "deliver_layers": "skipgap",
     "tracer_weight": 1.0,
     "tracer_start": 6000,
     "tracer_ramp": 2000,
     "tracer_ego": 0.15,
     "compile": 1,
     "carried": 2,
     "output_snap": "map"
    },
    "gpu_mb": {
     "stage2": 8000,
     "predict": 2000
    }
   },
   "note": "E499.carried's settings with one switch, `carried` 2: the 39 features and the carried state come from the front network that reads half pictures (E505's taught encoder, half precision, compiled), in the training, in the gate and in the read-out; TRAIN alone, 20,000 steps, delivered as the control is"
  }
 },
 "rule": {
  "max_seed_spread": 0.01
 },
 "kill": [
  {
   "metric": "nll_s",
   "after_step": 10000,
   "above": 0.5
  },
  {
   "metric": "curve",
   "after_step": 12000,
   "above": 1.0
  },
  {
   "metric": "gate_node_prec_2m",
   "after_step": 8000,
   "below": 0.5
  },
  {
   "metric": "gt_cov",
   "after_step": 8000,
   "below": 0.8
  },
  {
   "metric": "n_valid",
   "after_step": 12000,
   "below": 150
  },
  {
   "metric": "tr_t_curve",
   "after_step": 14000,
   "above": 2.0
  },
  {
   "metric": "b_dir",
   "after_step": 8000,
   "above": 0.3
  }
 ],
 "note": "READING, written before the numbers; `half` against `memory`, seed 0, all 873 VAL frames, E506's `roads.py read` (paired scene bootstrap), as the runs deliver. Seed twins of the control lie 0.003 (topology F1), 0.004 (F1@0.5) and 0.022 (junction F1) apart; the scene interval is about 0.009, 0.012 and 0.030 to either side. Three outcomes on seed 0: HOLDS = topology F1 and F1@0.5 each at most 0.010 lower -> seed 1. OPEN = one of them between 0.010 and 0.015 lower, or the judge says INCONCLUSIVE -> seed 1 as well, and the pooled numbers decide. MISSED = one of them more than 0.015 lower -> no seed 1. POOLED over both seeds: topology F1 and F1@0.5 at most 0.010 lower, junction F1 at most 0.015 lower (one seed cannot say it: it is reported on seed 0 and decides nothing there) -> the whole chain is timed as one program, and the owner is asked whether 139 ms a frame in place of 216 (the free form: half precision, compiled, full pictures; 402 as published; the lane network's 15 ms in all three) is worth what was lost. The problem's guards (junction F1, F1@1.0, lanes_found, dup_frac: 0.010) are stricter than these bars and stand beside them by name, read from `guards_broken` (the judge turns only a KEEP into a TIE for a broken guard, so a TIE says nothing about them); the untouched network breaks lanes_found (-0.012 in E505's try) and comes near on F1@1.0 (-0.007). A broken guard does not stop seed 1, and it goes into the question to the owner. THE HYPOTHESIS' OWN TEST: at least half of the untrained loss in F1@0.5 is back, on the same 873 frames and the same seed (`untrained`); topology F1 cannot resolve it, and the field `prediction` (hit from -0.014 to +0.006) tests nothing here. AFTER MISSED: longer teaching of the SAME encoder comes first (17,000 steps were 2.15 passes over the frames, and the loss flattened only as the lr ran out): a new cosine, with a bar on the distance written before it. More frames for it only if the untrained loss in F1@0.5 and in the miss is clearly smaller on TRAIN than on VAL. Three quarters as the size only when longer teaching no longer brings the distance down. NOT ASKED HERE: E506's additional drives (no features of this front network; 28 GB), the open-end layer of the champion (after seed 1), rain."
}
```

**Start authority:** D243 (the owner, 2026-12-25: "work on 1 and 2"; 2 = the front network, smaller and faster), the owner's question of 2026-12-25 ("Any simplification possible? Looks complicated and seems to be slow?"), D241 (the order of
the trainings is the agents'). E505's card, written before its numbers, asks for this training with one seed.
**Before the start, in this order:**
1. The features and the states are complete; `probe/make_half.py check` reads 0.44 to 0.47 on VAL (E505's `front_speed` read 0.452 on the same frames, there against maps made anew, here against the stored ones).
2. **The untrained read** (`probe/untrained.txt`): the control's weights on this front network's features AND memory. E505's numbers below were taken with the stored memory of the full pictures still in the input
   (`front_speed.py`: "the memory channels are the stored ones in every row"), so the loss of the real chain was not known. **It decides the start**, by E505's own rule on the right input, all 873 VAL frames, mean of the two seeds:
   topology F1 at most 0.020 lower, F1@0.5 at most 0.020, junction F1 at most 0.040 -> this training. Further off -> no lane training on these maps; the encoder is taught longer first. (Written 2026-12-26, 20:08, before the read.)
3. The fast tests, the changed tests (`test_qgraph.state_of_the_readers` without its SKIPPED line) and the anchor pass; the code is committed.
**Review** (`ar-critic`, 2026-12-26, before any run): revise. In are: the untrained read as the condition of the start, three outcomes on one seed in place of a bar inside the noise, the guards by name, the free form in the owner's question,
longer teaching before another size (the first version chose the next step by a ratio of distances that the teaching loss had answered already).

## What is known before it (E505, `../E505_front_parts/probe/student.txt`; the memory still that of the full pictures)
| 110 VAL frames, E499.carried's two seeds, untouched | topology F1 | F1@0.5 | junction F1 | F1@1.0, lanes_found against as published | front network, ms |
|---|---|---|---|---|---|
| as published | 0.8326 | 0.7622 | 0.6121 | | 387 |
| half precision and compiled | 0.8327 | 0.7621 | 0.6080 | | 201 |
| the same on half pictures, encoder taught | 0.8251 | 0.7473 | 0.5995 | -0.007, -0.012 | **124** |
| half pictures, encoder not taught | 0.7901 | 0.6943 | 0.5437 | | 146 (not compiled) |

## Design delta
- None in the lane network. In front of it: the camera encoder reads 224 x 384 in place of 448 x 800, with weights of its own (the same 58 M parameters), in half precision, compiled.
- The input has a name (`net/prep/carried.py`, `half1+carried_v1_g90`): the run's file says which front network it was trained on, and every reader takes the features and the state from there or refuses.

## Plan
Code: `--carried 2` (`carried.FRONTS`, `carried.folder`), 4 new mutants in `test_qgraph`. `probe/make_half.py`: features and states of TRAIN and VAL (GPU about 1.2 h beside a training, 39 GB on the disk; TEST rows are not made). Then the run, about 3.4 h.
The reading: `roads.py score E509.half_s0 <pkl> --only val train` (the additional drives have no features of this front network), then `roads.py read` against `_scratch/E506/score/E503.start_s0.pkl`. Scratch: `_scratch/E509/`.

## The untrained read (2026-12-26, 20:22, `probe/untrained.txt`): the start condition is NOT met, this training does not start
873 VAL frames, 22 scenes, mean of the two seeds; the features and the memory both from the front network on half pictures:
| | control | untrained | difference (scene bootstrap) | allowed |
|---|---|---|---|---|
| topology F1 | 0.8265 | 0.7843 | **-0.042** (-0.060 .. -0.021) | 0.020 |
| F1@0.5 | 0.7538 | 0.6984 | **-0.055** (-0.069 .. -0.036) | 0.020 |
| junction F1 | 0.6078 | 0.5742 | -0.034 (-0.052 .. -0.014) | 0.040 |
| miss, median (m) | 0.164 | 0.196 | +0.032 (+0.019 .. +0.044) | |

- **Four to six times the loss that E505 had read, and most of it is the memory's** (110 VAL frames, both seeds, features / memory from either network; the pipeline gives E505's number back):
| features | memory | topology F1 | F1@0.5 | miss (m) |
|---|---|---|---|---|
| full | full | 0.832 | 0.761 | 0.163 |
| half | full | 0.825 | 0.751 | 0.166 |
| full | half | 0.809 | 0.729 | 0.179 |
| half | half | 0.789 | 0.705 | 0.196 |

  The maps of half pictures are off in the same way frame after frame, so the mean over the past does not take the error out; with the full pictures' memory in the input the lane network had corrected the present frame by it.
- **It is not a different look.** Nothing is shifted (the correlation is highest at no shift, by features and by memory). A linear map of the 39 channels per cell, or per 3 x 3 cells, fitted on 138 TRAIN frames and laid on both, brings nothing
  back (F1@0.5 0.706 / 0.705 against 0.705). So less of it than hoped is what a training of the lane network could take up.
- **The encoder has not learned its task yet, on its own frames too:** the maps are 0.45 of a spread off on VAL and 0.47 on TRAIN (69 to 138 frames), and 0.37 within 20 m of the car, where half pictures still show a marking. That speaks for the
  teaching or for how the pictures reach the ground, not for the size alone. What follows is E505's ("Full splats").
- Features exist for VAL and for the first 2,800 rows of TRAIN (`feats/half1/`, 39 GB on the disk with its empty rows); the making was stopped there.

## Conclusion
Not started: the condition written before the read failed. The card stays open for a better taught encoder (then with its own name in `carried.FRONTS`) and the same condition; else it is closed with E505's half pictures.

**2026-12-27: its code is not on `main`** (the code review before the merge): `--carried 2`, `carried.FRONTS`, `carried.folder` and the front network's name in `carried.build`, which `probe/make_half.py` needs,
are on the branch `lane/more-scenes` (e6637bf0's original be4d7bfe) and come in with a front network that meets the condition. Then also to do: a set whose features are not complete for TRAIN has to be refused
(`feats/half1` holds its first 2,800 TRAIN rows only, the rest are zeros).

## By the distance from the car (2026-12-27, before the second teaching ended)

The owner's question: can smaller pictures carry structures as fine as lane markings? Read on what the first teaching left (`probe/by_range.py`, 110 VAL frames, both seeds, `E503.start` -> the same weights on `half1`):

| metres from the car | 0-10 | 10-20 | 20-30 | 30-40 | 40-51 |
|---|---|---|---|---|---|
| median distance across the lane, seed 0 | 0.111 -> 0.130 | 0.112 -> 0.139 | 0.135 -> 0.161 | 0.161 -> 0.202 | 0.238 -> 0.321 |
| seed 1 | 0.108 -> 0.123 | 0.107 -> 0.136 | 0.132 -> 0.156 | 0.158 -> 0.192 | 0.241 -> 0.319 |
| nodes within 0.5 m of a lane, seed 0 / 1 | -0.012 / -0.027 | -0.034 / -0.023 | -0.044 / -0.034 | -0.046 / -0.024 | -0.080 / -0.079 |
| lane dividers of the full map still there (within a cell) | 0.996 | 0.983 | 0.985 | 0.965 | 0.885 |

The loss is everywhere and about three times as large beyond 40 m as within 30 m. The markings themselves stay in the map up to 40 m; what goes is where exactly they lie, and beyond 40 m also some of them.
This read cannot part the two causes: `half1` had a quarter of the Gaussians as well as a quarter of the pixels. The second teaching (`--splats 1`) has the Gaussians back, so it parts them.
**How it is read, written before that encoder exists:** the start condition above stays as it is; beside it `by_range.py lanes` on both seeds. Within 30 m no worse than 0.010 m but beyond 40 m still worse than 0.040 m in both seeds = the pixels
are what is missing far away: then the next form is not three quarters of the size everywhere but small pictures plus the strip below the horizon at full sharpness (all ground beyond 30 m lies in few rows of the picture). Worse near the car too = not the
pixels alone, the form is not worth a further teaching of that kind.
