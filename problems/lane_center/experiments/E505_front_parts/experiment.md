# E505 The front network taken apart: which of its parts do the lanes need?

**Start authority:** D243 (the owner, 2026-12-25: "work on 1 and 2"; 2 = open the front network: time it, let the lane training reach into it, make it smaller and faster); D241.
**State: the first gate is read (KEEP ALL), the second one runs, no training yet.** The card for the training is written after both.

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

## What the training will be (sketch, not the card)
The memory network (E499.carried) with M or F as its input, one learned projection in front of the pyramid's stem, its memory built from the same channels; the same recipe, 20,000 steps, seeds 0 and 1,
against E499.carried. Read: topology F1 at most 0.010 lower and junction F1 at most 0.010 lower = the shorter chain does it, with the front network's time measured beside. Later steps, each on a yes of the one
before: the lane loss trains the picture encoder's last layers; a smaller picture backbone.
