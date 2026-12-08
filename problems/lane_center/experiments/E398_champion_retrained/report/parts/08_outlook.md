# 8. Conclusion and next steps

**What the work shows.** The research system carried a training from the card to the report, and {{verdict_short}}. On this machine a run
that is not interrupted repeats itself exactly, so a later card that changes one setting measures that setting and not the noise of a
rerun of the same seed. The two seeds still differ (topo F1 {{r0_topo}} against {{r1_topo}}), and that spread is what a change has to be
read against.

**What is still hard.** Junctions (precision {{r0_juncp}}), the rough geometry of the delivered lanes and the lanes that are not found.

## Limitations of this experiment

- It repeats one recipe with the same two seeds from the same frozen B' and the same token cache. B' itself and its pixel stage cannot be
  retrained (their code is lost), and GaussianCaR was not run: its features are stored.
- The exact repetition holds on this machine with these library versions; another GPU or version was not tried.
- VAL only, 22 scenes. The thresholds of the read-out were chosen on TRAIN. TEST was not touched.

## What should be improved in the system

Table: What this run showed about the research system itself. "Protected" means the file changes only under a grant of the owner.

| what was seen | proposed change | effort |
|---|---|---|
| the lane tests take 34 minutes, 24 of them one test | a quick tier of the tests for the everyday check, the long test before a landing | small; the test list is protected |
| the system measures no speed: `cost` in a result is the read-out of the stored dump | a timing step of the network in the problem | medium; changes protected files and re-measures the champion |
| {{d_timing_issue}} | one current idle check for the timing tool (it still looks for the old launcher) | small code, but an evaluator file: the champion is measured again |
| the GPU gate counts slots, not memory: seed 1 had to be started by hand once seed 0 was in stage 2 | a memory need per step that the worker respects | small to medium |
| a GPU job started outside the system is invisible to it; one CUDA crash cost seed 1 its exact repeat | all GPU jobs through the system, or a check of the GPU before a step starts | small to medium |
| the system's own picture view is plain lines without direction or error colours, with a header cut off at both sides; this report draws its pictures itself (`pictures.py`) | make that drawing the problem's view | small; `evaluation/adapter.py` is protected |
| the standard verdict cannot say "as good as": a tie hides a broken guard or two seeds that disagree | a second rule for reproductions, or the per-seed condition in the judge | small; the card did it by hand here |
| the layering test of the network code is not in the test list | add it to `problem.json` | one line, protected |
| no TEST evaluation is possible yet | build the TEST path of the token cache before it is wanted | medium |

## Next steps

1. **Skip links.** Make the head choose one successor among near and far nodes together, or penalise in the loss a far link that the near chain already covers. The diagnostic of chapter 6 puts the ceiling near +0.02 topo F1 and fewer false junctions; one training of the head per seed.
2. **Node offsets.** A node head that places its nodes exactly (offsets that do not fall short, nodes only in cells the lane crosses) is the larger lever: up to +0.11 F1 at 0.5 m where only the offsets are exact. A first position head (E395) took a small part of this.
3. **Intersections.** Most missed lanes are places where B' has no confident node; this is a question of the node head and its features, not of the wiring.
4. Speed inside the system (the timing step), because speed is half of the goal and is not recorded now.

**Decisions that wait for the owner:** the changes of protected files above, and whether and when TEST is opened.
