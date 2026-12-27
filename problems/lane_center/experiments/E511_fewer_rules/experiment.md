# E511 Which of the five fixed rules behind the network does the champion still need?

**Start authority:** D241; the owner, 2026-12-27: "what about simplifying the network first?", "many losses, training steps, and rules in between". D245: a tie goes to the simpler system.
**State: closed (2026-12-27), a diagnostic, no verdict: only the map snap can go, and that is E510's question. Each of the other four is needed by the network as it is trained today.** No training, no new weight, no GPU.

## The question
Behind the learned head stand five fixed steps: close tokens (C), skip links (K), gaps (G), open ends (E), map snap (S). They came in one by one over months, each against the network of its day. The network has changed since (one
run, wider, a carried state). Which subset is enough today?

## How it was read
`probe/rules.py`: every combination of C, K, G, E with S, and the two sets "all but S" and "none", on the same 291 VAL frames (every 3rd, 22 scenes), from the same tokens, both seeds of E503.memory. The head runs once per setting of C, the
other layers are applied as functions; `--check`: they equal the head's own layers (largest difference 0.0). The bars were written before the numbers (commit d7298064, the docstring): a set PASSES when topology F1, junction F1,
F1@1.0 and lanes found are each at most 0.005 lower, duplicates at most 0.005 and vertices per 100 m at most 0.5 higher; the passing set with the fewest rules goes to the judge.

## Read (`probe/rules.txt`, `rules.json`; the mean of the two seeds, against all five: topology F1 0.829, junction F1 0.656)
| left out | topology F1 | junction F1 | duplicates | vertices per 100 m | passes |
|---|---|---|---|---|---|
| S (map snap) | **+0.005** (+0.003 .. +0.008) | +0.001 | 0.000 | +0.2 | **yes** |
| E (open ends) | 0.000 | -0.047 | 0.000 | +0.6 | no |
| G (gaps) | -0.008 | +0.001 | +0.001 | +0.2 | no |
| K (skip links) | -0.008 | -0.109 | +0.007 | +1.4 | no |
| C (close tokens) | -0.016 | -0.053 | +0.006 | +1.3 | no |
| C, K, G, E | -0.042 | -0.298 | +0.016 | +7.1 | no |
| all five | -0.036 | -0.296 | +0.016 | +7.4 | no |

- **One set with fewer rules passes: all but the map snap.** It is the arm `nosnap` of E510, whose card stands and waits for a quiet GPU: no second card, no second judge.
- **Two of the four act where the other two do not:** G repairs the topology and leaves the junctions alone, E the junctions and not the topology. K and C do both. Without the four the lanes themselves are as well found (F1@0.5 and F1@1.0
  within 0.004): what the rules repair is the wiring, above all at the junctions, and surplus points.
- **C alone gives back 0.026 of the 0.042 in topology F1 and half of the junctions** (row `CS` of `rules.txt`): the surplus points are the largest single cause.
- Not read here: whether the wiring can be learned. That is E512's, and its probe `without_rules.py` asks first what the rules repair.

## What it cost
Two processes on the CPU for 18 minutes at a loaded PC. The first tries on the GPU took 1.3 GB and were stopped (`rules.py`, `--dev`).

## Conclusion
The map snap is the one rule that can go without a training (E510 decides). For the other four the network has to learn what they do.
