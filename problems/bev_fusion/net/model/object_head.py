"""Object head, stage 1 (S5a): CenterPoint-style centre points on the BEV grid.

Pixel-based: every cell is classified as an object centre per class group (heatmap); at the centre cell the head
regresses the sub-cell offset, the velocity and, by kind of group, an oriented box (log length, log width, yaw as
sin, cos) or a circle (log radius). Decoding (net/model/extract.py boxes_from_maps, the one box extractor): local maxima of the heatmap (3 x 3 max-pool),
top-K, score threshold.
Training targets: Gaussian peaks around the GT centres with CenterPoint's radius rule (min overlap 0.1, at least 2
cells); losses: focal loss on the heatmap (CenterNet), L1 on the regressions at the GT centre cells.
Basis: CenterNet "Objects as Points" (1904.07850, from memory), CenterPoint 2006.11275 (lit; MIT code
`det3d/models/bbox_heads/center_head.py` - re-implemented here, nothing copied).
Boxes are dicts: cx, cy (m, vehicle frame), length, width (m), yaw (rad), radius (m, circles), vx, vy (m/s), group.
Tests: tests/test_object_head.py
"""
import math

import torch.nn as nn


GROUPS = (("car", "box"), ("truck", "box"), ("pedestrian", "circle"))     # (name, kind); synthetic-world classes


def _branch(cin, hidden, cout, bias=0.0):
    b = nn.Sequential(nn.Conv2d(cin, hidden, 3, padding=1), nn.ReLU(), nn.Conv2d(hidden, cout, 1))
    nn.init.constant_(b[2].bias, bias)
    return b


# direction classes split the heading circle at -45 deg / 135 deg (diagonal: rare on roads): class 1 = the heading lies in [DIR_OFFSET, DIR_OFFSET + pi)
# (mod 2 pi), SECOND's direction target (object_loss.build_targets)
DIR_OFFSET = -math.pi / 4
MOVING_SPEED = 0.5             # m/s: target of the mov logit, = evaluation/metrics.py MOVING_SPEED (the AVE's moving / static split)


class ObjectHead(nn.Module):
    """BEV features (B, C, X, Y) -> dict of maps: hm (B, G, X, Y) logits, off (2), size (2: log l, log w),
    rot (2: sin, cos), rad (1: log r), vel (2). direction=True: also dir (1 logit); the rot
    loss is then sign-free (the box axis) and the front / back half comes from dir, as SECOND (Yan et al. 2018) /
    PointPillars: the plain L1 on (sin, cos) did not learn front vs back on nuScenes in 2000 steps (rot loss stayed at
    the level of random directions while the axis was right). moving=True (a hurdle model): also mov (1 logit,
    moving / static); the velocity is then regressed on moving centres only and the box extractor zeroes it where mov says static:
    the L1 over all centres, 64 % of them static, had its minimiser (the median) at 0 m/s."""

    def __init__(self, cin, groups=GROUPS, hidden=64, direction=False, moving=False):
        super().__init__()
        self.groups = groups
        self.shared = nn.Sequential(nn.Conv2d(cin, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU())
        self.hm = _branch(hidden, hidden, len(groups), bias=-2.19)        # sigmoid(-2.19) = 0.1 (CenterNet init)
        self.off, self.size = _branch(hidden, hidden, 2), _branch(hidden, hidden, 2)
        self.rot, self.rad, self.vel = _branch(hidden, hidden, 2), _branch(hidden, hidden, 1), _branch(hidden, hidden, 2)
        self.names = ("hm", "off", "size", "rot", "rad", "vel") + (("dir",) if direction else ()) + (("mov",) if moving else ())
        if direction:
            self.dir = _branch(hidden, hidden, 1)
        if moving:
            self.mov = _branch(hidden, hidden, 1, bias=-1.39)             # sigmoid(-1.39) = 0.2: prior share of moving centres

    def forward(self, feat):
        x = self.shared(feat)
        return {k: getattr(self, k)(x) for k in self.names}
