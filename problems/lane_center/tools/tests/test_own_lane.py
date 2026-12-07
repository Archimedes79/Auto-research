"""Test of the own-lane reading (`tools/own_lane.py`, D202) on a tiny synthetic graph: the GT lane under the car runs along +y and forks at y = 10 m into a
straight branch and a diagonal one. A perfect prediction reads 1.0 everywhere; a prediction without the diagonal branch has precision 1 but recall below 1, an
incomplete fork and half the branches; a prediction that forks again at y = 25 m has one false fork a frame and lower precision (its fork at 10 m is complete);
an empty prediction finds no start. A frame without a GT lane under the car is not counted, the heading axis is the one with more starts, and the flag
levels fire at "more than" 0.02 / 0.05, not at them. CPU, a second.

    python -P -m lane_center.tools.tests.test_own_lane        (with the module path: README.md; not listed in problem.json: it is protected, the owner adds the line)"""
import numpy as np

from lane_center.tools import own_lane as OL


def line(a, b, n=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = n or int(np.linalg.norm(b - a)) + 1
    return np.linspace(a, b, n)


def graph(pieces, edges):
    return dict(pts=[line(a, b) for a, b in pieces], edges=list(edges))


# GT: 0 = (0,-10) -> (0,10), 1 = (0,10) -> (0,40) straight on, 2 = (0,10) -> (10,30) diagonal; the fork is the end of piece 0
GT = graph([((0, -10), (0, 10)), ((0, 10), (0, 40)), ((0, 10), (10, 30))], [(0, 1), (0, 2)])
NO_DIAGONAL = graph([((0, -10), (0, 10)), ((0, 10), (0, 40))], [(0, 1)])
SECOND_FORK = graph([((0, -10), (0, 10)), ((0, 10), (0, 25)), ((0, 25), (0, 40)), ((0, 10), (10, 30)), ((0, 25), (-8, 38))], [(0, 1), (0, 3), (1, 2), (1, 4)])
EMPTY = dict(pts=[], edges=[])
ELSEWHERE = graph([((20, -10), (20, 40))], [])                                       # a GT lane 20 m to the right of the car: no ego start
ALONG_X = graph([((-10, 0), (40, 0))], [])                                           # a lane through the car along +x


def read(gt_frames, preds):
    gts = OL.gt_points(gt_frames)
    head, start = OL.ego_starts(gts)
    return head, start, OL.reading(gts, start, lambda i: preds[i])


def reading():
    head, start, r = read([GT], [GT])
    assert head == "y" and start == [start[0]] and start[0] >= 0, (head, start)
    assert r["frames"] == 1 and r["forks"] == 1 and r["branches"] == 2, r
    for k in OL.KEYS:
        assert r[k] == (0.0 if k == "false_forks_per_frame" else 1.0), (k, r)          # a perfect prediction: nothing missing, nothing false
    _, _, r = read([GT], [NO_DIAGONAL])
    assert r["precision_30"] == 1.0 and r["precision_15"] == 1.0, r
    assert 0.4 < r["recall_30"] < 0.8 and r["recall_15"] < 1.0, r                       # about 30 of the 50 holes within 30 m
    assert r["forks"] == 1 and r["forks_complete"] == 0.0 and r["branches_found"] == 0.5 and r["false_forks_per_frame"] == 0.0, r
    _, _, r = read([GT], [SECOND_FORK])
    assert r["forks_complete"] == 1.0 and r["branches_found"] == 1.0 and r["recall_30"] > 0.99, r      # the true fork is complete
    assert r["false_forks_per_frame"] == 1.0 and r["precision_30"] < 1.0 and r["precision_15"] == 1.0, r   # the fork at 25 m is false and lies beyond 15 m
    _, _, r = read([GT], [EMPTY])
    assert r["start_found"] == 0.0 and r["recall_30"] == 0.0 and r["precision_30"] == 0.0 and r["forks_complete"] == 0.0, r


def frames():
    # the second and third frame: no lane under the car, a lane through the car along x; they are not counted for the heading y
    gts = OL.gt_points([GT, ELSEWHERE, ALONG_X, GT])
    head, start = OL.ego_starts(gts)
    assert head == "y" and [k >= 0 for k in start] == [True, False, False, True], (head, start)
    calls = []
    r = OL.reading(gts, start, lambda i: calls.append(i) or GT)
    assert calls == [0, 3] and r["frames"] == 2 and r["recall_30"] == 1.0, (calls, r)    # a prediction is asked for only where there is a start
    head, start = OL.ego_starts(OL.gt_points([ALONG_X, ALONG_X, GT]))                    # more starts along x
    assert head == "x" and [k >= 0 for k in start] == [True, True, False], (head, start)
    # per frame the reading is pooled: one perfect and one empty prediction give a start found of 0.5 and half of the holes matched
    _, _, r = read([GT, GT], [GT, EMPTY])
    assert r["frames"] == 2 and r["start_found"] == 0.5 and abs(r["recall_30"] - 0.5) < 1e-9 and r["precision_30"] == 1.0, r


def flags():
    ctl = dict(start_found=1.0, recall_15=0.9, precision_15=0.9, recall_30=0.85, precision_30=0.88, forks_complete=0.8, branches_found=0.85, false_forks_per_frame=0.15,
               frames=800, forks=170, branches=380)
    var = lambda **kw: dict(ctl, **kw)                                                    # noqa: E731
    assert OL.compare(ctl, ctl)["flags"] == []
    c = OL.compare(ctl, var(precision_30=0.82, false_forks_per_frame=0.37))               # E475 `champ` against `rand`: both flags
    assert len(c["flags"]) == 2 and abs(c["diff"]["precision_30"] + 0.06) < 1e-9 and "precision at 30 m" in c["flags"][0] and "false forks" in c["flags"][1], c
    assert OL.compare(ctl, var(precision_30=0.86, false_forks_per_frame=0.20))["flags"] == []     # at the levels: not more than
    assert len(OL.compare(ctl, var(precision_30=0.859))["flags"]) == 1
    assert len(OL.compare(ctl, var(false_forks_per_frame=0.2001))["flags"]) == 1
    assert OL.compare(ctl, var(precision_30=0.80), {"precision_drop": 0.10})["flags"] == []         # the levels are parameters
    assert OL.compare(ctl, var(precision_30=0.95, false_forks_per_frame=0.0))["flags"] == []        # better is never flagged
    m = OL.mean_of([ctl, var(precision_30=0.84, forks=190)])
    assert abs(m["precision_30"] - 0.86) < 1e-9 and m["forks"] == 180
    text = OL.render(ctl, var(precision_30=0.82), OL.compare(ctl, var(precision_30=0.82)), "y", 800, dict(control="a", variant="b"))
    assert "FLAG" in text and "precision 30 m" in text and "-0.060" in text, text


def main():
    for t in (reading, frames, flags):
        t()
    print("test_own_lane ok: a perfect, a thinner, a forking and an empty prediction on a synthetic fork; the ego start and heading; the flag levels")


if __name__ == "__main__":
    main()
