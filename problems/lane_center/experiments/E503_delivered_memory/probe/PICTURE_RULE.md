# Picture rule of the champion review of E503.memory (written 2026-12-25 before any per-frame difference was computed)
d(k) = mean over the two seeds of the frame's own topo F1, memory - champ (same seed). VAL, 873 frames. Panels: champ s0, memory s0, champ s1, memory s1.
A  the scene with the smallest topo F1 gain (seeds pooled): its frame with the lowest d, and its frame with the median d
B  the scene with the largest gain: its frame with the highest d, and its frame with the median d
C  the 3 frames with the lowest d outside A's scene, one a scene
D  the 2 frames with the highest d outside B's scene, one a scene
E  6 frames drawn by numpy default_rng(503).choice(873, 6, replace=False)
F  first frames of a drive (age 0, 22 frames): the lowest d, and one drawn by default_rng(503)
G  junctions: the frame that loses most matched junction points (sum of seeds; ties: lowest d), and the same inside the scene with the largest loss of junction F1
H  the open-end layer (memory - plain): the 2 frames, in different scenes, that lose most GT points covered within 1 m (sum of seeds)
I  own lane (tools/own_lane rule): the 2 frames, in different scenes, with the largest loss of recall at 30 m (mean of seeds)
J  maneuvers (jmaneuver): the frame that loses most realised maneuvers (sum of seeds)
A frame chosen twice is drawn once and named by both letters.
