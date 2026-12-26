# E505 The front network taken apart: which of its parts do the lanes need?

**Start authority:** D243 (the owner, 2026-12-25: "work on 1 and 2"; 2 = open the front network: time it, let the lane training reach into it, make it smaller and faster); D241.
**State: both gates are read (KEEP ALL; the lane network's gap first); half pictures: a third of the time, 0.015 F1@0.5 lower with the untouched lane network, and 0.055 lower once its memory comes from them too (E509, not started); second teaching with full splats next.** Next: more TRAIN scenes, asked of the owner on 2026-12-25; then the card for the training of the front network's last parts.

## The question
The lane network (2.9 M parameters) reads 39 channels that a frozen network of 95 M, GaussianCaR, makes from six pictures and the radar. That network was trained for another task (a map of drivable
area, dividers, crossings) and works in this order: picture encoder and radar encoder -> each lays its features on the ground (two maps, 128 channels each, 200 x 200 x 0.5 m) -> `fuser` (the two maps
become one) -> `decoder` (draws it again at full resolution) -> `head` (the map classes). Today's 39 channels are the decoder's output cut to 32 directions, and the 7 map classes.
The lane network begins with a pyramid of its own, which mixes and redraws a ground map as well. **Is the work done twice?** If the lanes stand in the two ground maps already, the lane network can read
those through one learned projection, and `fuser`, `decoder`, `head` and the fixed cut to 32 directions go: a shorter chain, less time, and the lane loss acts directly on what the sensors gave.

By count (one frame, six pictures of 448 x 800; `torch` flop counter): picture backbone 588 GFLOP, `fuser` 83, `decoder` 380. Parameters: picture encoder 58 M, radar encoder 10, `fuser` 12, `decoder` 12, `head` 4.

**Why it matters for the lanes** (E504 `probe/sway.py`, `headroom_s0.txt`; E499.carried): its nodes miss the true lane by 0.07 m in the median on TRAIN frames and by 0.16 m on VAL (80 %: 0.15 and 0.46 m).
With the nodes put on the lane, F1@0.5 on VAL would be 0.90 in place of 0.76 and topology F1 0.03 higher: more than any loss or layer of the last weeks brought. The place is lost on NEW roads, so it is a matter of
what the features say there, and those are the front network's, which never saw a lane loss.

## The gate (diagnostics, VAL and TRAIN rows only, no verdict)
`probe/parts.py`: 420 + 150 TRAIN and 220 VAL frames through the frozen network; what each part costs, and the maps between the parts. `probe/levels.py`: the small probe of E499 (four layers: which 2 m
cells hold a lane) fitted on each level. AP on VAL, and the gap between unseen TRAIN scenes and VAL (E499: 0.05 on the full TRAIN set, 0.027 on this subset): the front network knows the TRAIN scenes, the probe knows
neither, so the gap is made in the front network, and the level at which it opens says by which part.
Written before the numbers (the mean of two probe seeds; S = the stored 39 channels, M = the two ground maps, F = the fuser's output, D = the decoder's output):
- **LEAVE OUT**: AP(M) on VAL at least AP(S) - 0.05. The probe sees 20 m around a cell and has 0.1 M parameters; the pyramid sees the whole map and is trained for it, so a small deficit is no reason against it.
  Then the training arm reads M, cut to 48 channels for the disk (`cam pca 32+rad pca 16`, when that cut costs at most 0.02 against M).
- **KEEP THE FUSER**: not LEAVE OUT, and AP(F) at least AP(S) - 0.03: the arm reads F; `decoder` and `head` go.
- **KEEP ALL**: neither: the front network's own last parts are needed as they are; then the arm lets the lane loss train `fuser` and `decoder`, live from the stored ground maps.
- The gap of M at most half of S's: named as a second reason for LEAVE OUT, and the training then reads its TRAIN / VAL gap too. It decides nothing alone.
Time per part: counted only from a run on a quiet machine (GPU at 0 % before the start), 200 frames.

### Read (2026-12-25, `probe/levels.txt`): KEEP ALL
AP on VAL, the mean of two probe seeds: S 0.830, D 0.834, F 0.717, M 0.644 (the pictures' map alone 0.643, the radar's 0.296; M cut to 48 channels 0.663). The kept decoder output is the stored one (correlation 0.999).
M is 0.19 below S (LEAVE OUT allowed 0.05), F 0.11 (KEEP THE FUSER allowed 0.03). So the front network's last parts are needed, and the lane loss has to train them, not replace them. The cut to 39 channels loses nothing (S against D).
The gap between unseen TRAIN scenes and VAL opens on the way: M 0.011, F 0.031, D 0.054. That fits a fuser and decoder that know their training scenes, but the probe reads M worse everywhere, and a weaker reader
shows a smaller gap: no proof. `parts_busy_gpu.json` holds times taken beside another program: not used.

## The second gate: whose gap is it? (`probe/whose_gap.py`; bars written before the numbers)
Two facts from VAL (E499.carried, `_scratch/E505/roads`): 582 of the 873 VAL frames lie within 5 m of a place where a drive of our TRAIN scenes passed, and there the nodes miss the lane by 0.147 m in the median, against
0.07 m on the TRAIN frames themselves; farther away 0.17 to 0.23 m. So most of the gap is not the place, it is the FRAMES a network has learned from. Two networks have learned from them: the front network (700 official
training scenes, all of our 212 TRAIN scenes among them) and the lane network (212). 216 official training scenes with all pictures and radar on this disk are in none of our splits: there the front network is at home
and the lane network is new. The same run on 24 scenes each of `both`, `front` (these) and `none` (VAL; 22), the same two cities, every second frame.
With q = the share of the way from `both` to `none` that `front` has gone, on the median miss of the nodes and on F1@0.5, the mean of the two run seeds:
- **q >= 0.6 on both numbers: the lane network's gap.** More scenes for the lane training come before any training of the front network; the front parts are trained only with them.
- **q <= 0.4 on both: the front network's gap.** The lane loss on fuser and decoder with the frames we have; what helps there is what makes them general (fewer channels, dropout, frozen norms), not more lane scenes.
- between, or the two numbers apart: both have a share, both steps are worth a training, the scenes first (they cost less).
The groups are other roads, so a difference of difficulty is in q: read with the scene bootstrap, and per city.

### Read (2026-12-25, `probe/whose_gap.txt`, `.json`): the lane network's gap by the bars, with a share of the front network's
| E499.carried, seeds 0 / 1 | `both` (24 scenes, 477 frames) | `front` (24, 484) | `none` (22, 437) | q (80 % of the scene bootstrap) |
|---|---|---|---|---|
| median miss of the nodes (m) | 0.066 / 0.067 | 0.135 / 0.134 | 0.165 / 0.164 | 0.69 (0.46 .. 1.02) / 0.69 (0.47 .. 1.03) |
| F1@0.5 | 0.929 / 0.930 | 0.804 / 0.811 | 0.751 / 0.754 | 0.70 (0.47 .. 0.98) / 0.67 (0.48 .. 0.96) |
| topology F1 | 0.912 / 0.912 | 0.809 / 0.809 | 0.826 / 0.826 | 1.20 / 1.20 |
| junction F1 (without the open-end layer) | 0.802 / 0.755 | 0.564 / 0.555 | 0.616 / 0.598 | 1.28 / 1.28 |

q is 0.69 and 0.68, both at least 0.6: **the lane network's gap, more scenes for the lane training come before any training of the front network.**
How sure: the interval reaches below the bar, and the cities differ: q on the miss 0.42 / 0.41 in onenorth, 1.19 / 1.23 in seaport, where the drives of `front` are harder than those of VAL (heading error 11 against 6 deg). So
the size of the share is open. What holds in both cities and on both seeds: on roads that the front network has learned and the lane network has not, the nodes miss the lane about twice as far as on `both`. The lane
network knows its 212 scenes by heart, and there the front network cannot help. A share of the front network's own remains in onenorth.
(A first run of `feats` had died of memory at row 300; its scores are discarded, `score` now refuses incomplete features.)

**Read again (2026-12-25, found by the `ar-critic` of E506's card):** 6 of the 12 Boston scenes of `front` are in rain, which neither TRAIN nor VAL has. Without them (18 scenes) q is 0.63 / 0.63 on the miss (80 %: 0.44 .. 0.94) and
0.51 / 0.47 on F1@0.5. By the bars above that is "both have a share", not "the lane network's"; the order is the same (the scenes first, they cost less), the size is "half to two thirds", not "two thirds".

**What follows:** the 216 official training scenes that lie complete on this disk (about 8,700 frames, lane GT stored, only the features to be made: about 1 h on a quiet GPU, 35 GB) as additional TRAIN scenes: TRAIN about
twice as large, VAL and TEST untouched, the 39 complete official validation scenes left out (the nuScenes comparison needs them). `PROBLEM.md` and `data/splits.json` fix the TRAIN frames, so this is the owner's word.
The training of `fuser` and `decoder` (KEEP ALL) comes after it, with the larger TRAIN.

## Can the training run from the disk? (`probe/kept_maps.py`; bar written before the numbers)
KEEP ALL lets the lane loss train `fuser` and `decoder` live from the two stored ground maps. As they are, the maps take 20 MB a frame, 170 GB for our TRAIN; this disk has 160 GB free. So they are cut to their strongest
directions and stored as one byte a number. Every form goes through the frozen last parts and E499.carried (seeds 0 / 1) on every 8th VAL frame, beside the features made anew without a cut (`again`).
**Bar:** the smallest form that, in the mean of the two runs and against `again`, loses at most 0.005 topology F1, 0.005 F1@0.5 and 0.015 junction F1 and puts the nodes at most 0.005 m farther off. No form passes: the
maps are stored whole for a part of the frames, or the question goes back to where the training begins.

### Read (2026-12-25, `probe/kept_maps.txt`, 110 VAL frames): yes, in 1.9 MB a frame
Against `again` (topology F1 0.8330, junction F1 0.6080, F1@0.5 0.7625, miss 0.1637 m; mean of both runs):
| form (pictures + radar) | MB a frame | topology F1 | junction F1 | F1@0.5 | miss (m) |
|---|---|---|---|---|---|
| 64+32 | 3.84 | -0.0007 | -0.0066 | -0.0007 | -0.0001 |
| 48+16 | 2.56 | -0.0022 | -0.0042 | -0.0011 | +0.0003 |
| 32+16 | 1.92 | -0.0007 | -0.0133 | -0.0020 | -0.0012 |

All three pass; the smallest, **32+16**, is the form by the bar: 18 GB for the present TRAIN and VAL, 35 GB with the 216 scenes. Its junction F1 lies close to the bar (0.013 of 0.015), and on 110 frames the number is
noisy (`64+32`, the finer form, reads 0.007 lower as well). So the training's control reads the same stored maps with `fuser` and `decoder` frozen: what the cut costs is then in both arms.

## What the front network costs, and how fast it can run as it is (`probe/parts.json`, `probe/front_speed.py`)
**Times on a quiet GPU** (2026-12-25, RTX 3060, one frame, fp32, eager, as published; median ms): camera encoder 205, radar encoder 47, the rasteriser 4.5, fuser 43, decoder 48, map head 32, **all 382** (p90 421), peak
1.3 GB. The lane network behind it takes 14.9 (E503): 96 % of a frame is the front network, more than half of it the camera encoder (six pictures of 448 x 800, EfficientViT-L2, 58 M parameters). So the owner's question
of 2026-12-25 ("Any simplification possible? Looks complicated and seems to be slow?") is about the front network where it is about time.

**The question of `front_speed.py`:** the same weights in half precision (`half`) and compiled (`half+compile`): how fast, and do the lanes stay the same? 110 VAL frames (every 8th), E499.carried's two seeds.
**Bar, written before the numbers:** a form is FREE when, in the mean of the two runs and against `as is`, topology F1 and F1@0.5 are at most 0.005 lower, junction F1 at most 0.015 lower (the bar of the stored maps above).
The fastest free form becomes the front network's delivered form in the time we name; the stored features stay as they are. WORTH IT = at least 25 % less time for the whole front network, on a quiet GPU.
`half 0.75` and `half 0.5` (the pictures shrunk before the encoder; the network never saw such) carry no bar: they say how much hangs on the resolution before a smaller camera encoder is trained.
The radar's encoder (its attention does not run in half precision here) and the rasteriser stay in fp32, 52 ms that this probe cannot touch. `half` is fp16, the fuser bf16: on one VAL frame, before
any lane was scored, the fuser alone ran over in fp16 (largest input 9; an attention inside), every other part held with an error of 0.001 to 0.005 of its spread (bf16: 0.004 to 0.04).

**Read** (2026-12-26, 05:35, the GPU free, load 0.3; `probe/front_speed.txt`, `.json`; mean of the two seeds, 110 VAL frames):
| form | whole front network, ms (p90) | camera encoder | topology F1 | F1@0.5 | junction F1 |
|---|---|---|---|---|---|
| `as is` | 375 (389) | 204 | 0.8334 | 0.7632 | 0.6077 |
| `half` | 225 (256) | 112 | 0.8323 | 0.7620 | 0.6107 |
| **`half+compile`** | **189 (237)** | 96 | 0.8334 | 0.7623 | 0.6083 |
| `half 0.75` (no bar) | 173 (217) | 62 | 0.8020 | 0.7125 | 0.5834 |
| `half 0.5` (no bar) | 138 (189) | 29 | 0.7903 | 0.6946 | 0.5421 |

- **`half+compile` is FREE and WORTH IT: half the time (-50 %), nothing lost** (topology F1 0.0000, F1@0.5 -0.0009, junction F1 +0.0006). Its features lie nearer to the stored ones (0.038) than fp32 made anew does (0.059: the
  rasteriser's noise). `half` alone: -40 %, FREE as well.
- A frame would then take about 189 + 15 = 204 ms in place of 390. Said with it: the parts are timed one by one and added, no run of the whole chain has been timed; the memory channels are the stored ones in every
  row, so a state built from half-precision features is not read; a frame every 0.5 s is all the data asks for.
- What is left in it: the camera encoder 96, the radar's encoder 39 (p90 78, it grows with the number of radar points and still runs in fp32), decoder 23, map head 16, fuser 11.
- **Smaller pictures:** the untrained cut costs 0.03 (three quarters) and 0.04 (half) in topology F1 and makes the nodes miss by 0.03 and 0.05 m more. The network never saw such pictures; what training wins back is open. It names the
  next step that needs no download: the same encoder, trained on half pictures to give the ground map that it gives on full ones (the stored maps of TRAIN are the target), before any smaller backbone is looked at.

## Half pictures: the encoder taught by itself (`probe/half_pictures.py`; written 2026-12-26 before any step of it ran)
**Question:** can the same camera encoder read pictures of 224 x 384 (in place of 448 x 800) and still give the ground map it gives on full ones? The encoder alone is trained, from its own weights, on the
stored maps (39 channels, no lane GT): TRAIN and the 183 additional training scenes, 15.8 thousand frames; the rasteriser, the fuser, the decoder and the map head pass the gradient and stay frozen.
No download, no new part in the network, and the lane network stays the one we have. The batch-norm statistics are taken anew first, a line of its own in the log: what that alone brings costs nothing.
**Bar** (`front_speed.py --student`, 110 VAL frames, E499.carried's two seeds as they are, against `as is` of the same session, mean of the two):
- SAME LANES = topology F1 and F1@0.5 at most 0.010 lower, junction F1 at most 0.020 lower (untrained: -0.043, -0.069, -0.066). Wider than FREE, because the lane network has never read the student's maps.
- WORTH IT = the whole front network, half precision and compiled, at least 30 % faster than `half+compile` in the same session (189 ms: at most 132), on a quiet GPU.
- Both: a card of its own follows (the features of all frames from the student, the lane network trained on them, both seeds). SAME LANES missed by less than as much again (-0.020, -0.020, -0.040): the same card
  is worth one seed, because the lane network then learns the student's maps. Further off: half pictures are closed for this encoder, and three quarters is the next size.
**Trial before the run:** 200 steps for the time, the memory and a falling loss; the number of steps is then set so that the run takes at most about 4 hours, and written here before it starts.
**The trial (2026-12-26, 100 steps).** The first one took 5 s a step: the allocator had kept 11.8 GB and Windows moved the rest to the RAM. Held to 9 GB (`--gb`; the peak in use is 7.6) a step takes 0.80 to 0.90 s
beside two other jobs. The loader's processes would each come to hold their own copy of nuScenes' tables in a run of hours, so the inputs are packed once before it (`--pack`: matrices and radar points, the numbers
of the front network's own loader, compared bit for bit). Distance to the stored maps on 78 VAL frames, in units of a channel's spread: small pictures as they are 0.992, statistics taken anew 0.965, after 100
steps 0.741; the loss 0.372 over the first 50 steps, 0.302 over the next. **Steps: 17,000** (3.8 h at 0.80 s), bs 2, lr 1e-4, seed 0, everything else as in the file; not changed after the start.
**The first run ran away (2026-12-26, 16:16 to 16:27).** The loss fell to 0.274 at step 150 (lr 3e-5), then rose with the warm-up: 0.36 at step 250, 0.46 at 500 (lr 1e-4), the gradient 4e5 at 550 and exactly 0 from
600 on, where the frozen parts behind the encoder pass nothing back any more. Stopped at step 800; it says nothing about half pictures. **Second run, the one change: lr 2e-5**, below where the first turned; same seed, steps,
frames and bar. The script now ends itself when the loss over 50 steps is 1.4 times its lowest or the gradient is 0. The trial of 100 steps could not see it: it ended inside the warm-up. If this one runs away too, the
next look is at the batch (2 frames), not at a third step size.

**Read** (2026-12-26, 19:51, the GPU free at the start (4 %), load 0.6; `probe/student.txt`, `.json`; 110 VAL frames, against `as is` of the same session, mean of E499.carried's two seeds). The second run went through (17,000
steps, 3.2 h, the loss 0.39 over the first 50 steps -> 0.094, no turn; the distance to the stored maps fell to the end, more slowly as the lr ran out).
| form | whole front network, ms (p90 in the json) | camera encoder | topology F1 | F1@0.5 | junction F1 | miss (m) |
|---|---|---|---|---|---|---|
| `as is` | 387 | 210 | 0.8326 | 0.7623 | 0.6121 | 0.163 |
| `half+compile` | 201 | 102 | 0.8328 | 0.7622 | 0.6080 | 0.163 |
| `half 0.5`, not taught | 146 | 30 | 0.7901 | 0.6943 | 0.5438 | 0.214 |
| **`student+compile`** | **124** | 27 | 0.8251 (-0.0075) | 0.7474 (**-0.0149**) | 0.5995 (-0.0126) | 0.168 |

- **WORTH IT: yes** (124.5 ms; the bar 132, and 30 % less than `half+compile` of this session = 141). A third of the published network's time.
- **SAME LANES: missed by F1@0.5 alone** (0.0149 lower, the bar 0.010; topology F1 and junction F1 inside theirs), and by less than as much again (0.020): by the rule above the card of its own is worth ONE seed, because the lane
  network then learns the student's maps. That card is E509.
- **What these numbers leave out** (found by E509's review): every row reads the STORED memory of the full pictures behind its own features, so the loss of a chain that runs on half pictures alone is not in them and may be larger; E509 reads
  it before its training. Two of the problem's guards beside the bar: lanes_found -0.012 (the guard allows 0.010), F1@1.0 -0.007.
- What the teaching brought: 78 % of the untrained loss in F1@0.5 and 82 % in topology F1. What is left in the 124 ms: the radar's encoder 42, decoder 24, camera encoder 27, map head 17, fuser 12, rasteriser 3: the pictures are no longer
  the largest part.
- **A mistake in the run's own monitor:** the line "VAL off by" was read on 78 frames of the stored part `val`, every 22nd row, and that part holds the TEST rows too: 40 frames were of VAL, 38 of TEST. No lane GT was read, only how far the
  student's maps lie from the stored ones; nothing was chosen by it (the step size came from the TRAIN loss, the number of steps from the clock, the weights are those of the last step). The numbers of this log (0.992, 0.965, 0.741 in the
  trial; 0.457 at the end) are therefore no VAL numbers. The table above is on VAL frames alone. The script now takes the rows from `data/splits.json`; told to the owner on 2026-12-26.

## Half pictures, second teaching: full splats (written 2026-12-26, 20:40, before any step of it ran)
**Why.** E509's read before its training: on a chain that runs on half pictures alone (features and memory) the untouched lane network loses 0.042 topology F1 and 0.055 F1@0.5, too much to start its training. The taught encoder's maps are as
far off on TRAIN as on VAL (0.47 / 0.45), and 0.37 within 20 m of the car. One reason lies in the network's own rule: it lays ONE Gaussian on the ground per cell of its picture features (stride 8), and the size of a Gaussian comes from its depth
distribution alone. Half pictures give a quarter as many Gaussians of the same size: the ground is thin everywhere, near the car too.
**The change:** `--splats 1`: the encoder's four outputs (features, depth, opacity, offsets) are enlarged to the grid that full pictures give (56 x 100, bilinear) before they become Gaussians. No new weight; the backbone and the neck still run
on half pictures. Untaught it does little (off by 0.946 in place of 0.993, 20 VAL frames; on the encoder that was taught with the thin ground 0.68 in place of 0.47): only a teaching can say what it is worth.
**The run:** the second run's settings to the letter (17,000 steps, bs 2, lr 2e-5, seed 0, the published weights as the start, the same frames in the same order), the one switch beside it. So the losses of the two runs are paired step by step.
**Go on or stop, at step 3,000** (35 min): the mean loss over the steps 2,001 to 3,000 was 0.1844 in the second run. At most 0.166 (10 % less) -> the run goes on to its end (3.2 h in all). More -> it ends there, the number of Gaussians is not
what holds the encoder back, and half pictures are closed for this encoder; the next size is three quarters.
**At the end:** E509's start condition on the new maps (features and memory; topology F1 and F1@0.5 at most 0.020 lower, junction F1 at most 0.040), and the time on a quiet GPU (the bar stays 141 ms, 30 % under `half+compile`).
What it needs, by a rough law of the numbers so far (the loss in F1@0.5 grows with the square of the distance: 0.068 at 0.99, 0.015 at 0.45 with the full memory): 0.055 -> 0.020 asks for a distance of about 0.27. A second teaching that
ends at 0.40 will not pass, and that is said here before it.

**The rule at step 3,000 (2026-12-27, 00:19): GO ON.** The mean loss over the steps 2,001 to 3,000 is 0.1493 against 0.1844 in the second run (-19 %; the bar was 0.166), and it was lower from the start: -14 % over the first
thousand steps, -15 % over the second. On the 40 VAL frames it looks at the maps are 0.554 off against 0.625 at the same step. So the number of Gaussians did hold the encoder back; whether 0.27 is in reach only the end says.
The run stood still from 00:19 to 00:27: the resume could not read its own file (`torch.load` with `weights_only` refuses the lr, a numpy number; never tried before, the second run had no stop). Fixed in the script, the file is
the one of step 3,000, the order of the frames is the planned one, the loss goes on where it was (0.141 at 3,050).

## What the training will be (sketch, not the card)
The memory network (E499.carried) with M or F as its input, one learned projection in front of the pyramid's stem, its memory built from the same channels; the same recipe, 20,000 steps, seeds 0 and 1,
against E499.carried. Read: topology F1 at most 0.010 lower and junction F1 at most 0.010 lower = the shorter chain does it, with the front network's time measured beside. Later steps, each on a yes of the one
before: the lane loss trains the picture encoder's last layers; a smaller picture backbone.
