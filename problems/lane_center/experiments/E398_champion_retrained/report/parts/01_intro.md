# 1. Introduction: purpose and status

**The problem.** A planner needs to know where the lanes run, also where no high-definition map exists. Spurmitte builds a graph of lane
centre-lines with forks, merges and the direction of travel from six cameras and one radar scan.

**What was done here.** The champion's two training stages were trained again by the research system, from the frozen lane head B' and its
token cache, with the recipe of the original runs, and the result was compared with the stored champion on the same validation frames. The
purpose is a test of the system from end to end: card, critique, snapshot, training, evaluation, verdict, report.

**Status.** The chain works from end to end, and {{verdict_short}}. The weak points of the network are junctions (many forks that are not there), rough lane geometry and missed lanes in intersections (chapter 6);
TEST was not touched, and the SD map is not an input of the delivered system.

**Headline.** VAL, 873 frames, topo F1: retrained {{r0_topo}} / {{r1_topo}} against the champion's {{c0_topo}} / {{c1_topo}} (seed 0 / 1);
verdict {{verdict}}.

**Map of this report.** 2 the system, 3 the ground truth, 4 the experiments, 5 numbers, times and tests, 6 pictures, 7 the winner,
8 conclusion and what should be improved, A how to repeat it.
