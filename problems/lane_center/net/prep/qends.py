"""The entry / exit clusters of the junction ends of the lane GT (what stays of the junction end table of E284, whose head is in the tag v1).

    reps, ids = cluster(items)     # items = [(point (2,), unit heading (2,))]: ends within 1.5 m and 40 degrees of a cluster's first member are one end; read
                                   # by evaluation/jmaneuver.py

Nothing here uses the image, the map or the network. Run the self-test: python -P -m lane_center.net.prep.qends
"""
import numpy as np


def cluster(items, tol_pos=1.5, tol_ang=40.0):
    """greedy clustering of (position, tangent) items -> (list of representatives, cluster id of every item)"""
    reps, ids = [], []
    for pos, tan in items:
        for j, (rp, rt) in enumerate(reps):
            if np.linalg.norm(pos - rp) <= tol_pos and np.degrees(np.arccos(np.clip(tan @ rt, -1, 1))) <= tol_ang:
                ids.append(j)
                break
        else:
            reps.append((pos, tan))
            ids.append(len(reps) - 1)
    return reps, ids


def _selftest():
    up = np.array([0.0, 1.0])
    reps, ids = cluster([(np.array([0.0, 0.0]), up), (np.array([1.0, 0.0]), up), (np.array([5.0, 0.0]), up), (np.array([0.5, 0.0]), np.array([1.0, 0.0]))])
    assert ids == [0, 0, 1, 2] and len(reps) == 3, (ids, len(reps))        # 1 m apart: one end; 5 m apart or 90 degrees off: its own
    print("qends selftest ok")


if __name__ == "__main__":
    _selftest()
