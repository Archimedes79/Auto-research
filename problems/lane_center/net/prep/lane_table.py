"""The refined training table of the parted lane GT (D195, PLAN_clean_gt G1): what makes `qtargets.node_table` redraw its lane GT.

    g2, stats = events_apart(g, res)     # the lane graph with every lane's events in cells of their own; the input is not changed
    scale = fit_scales(nt)               # the handle scales of the long links on a fine grid

The node head holds ONE node per cell. `node_table` merges events at one place or in one cell into one node, also events of DIFFERENT lanes (they name no
common lane piece): one lane keeps the node and the other loses its link. Here such an event moves along its own lane (into it: back for an event that ends its
piece, forward for one that starts it; an event that names no piece of its own to carry a node stays) to the first place whose cell no other lane's event holds, at most MOVE_MAX = 3 m (a window point, which marks only the
cut of the window, at most WINDOW_MAX = 6 m); where there is none it stays and merges as before (counted). Splits and merges are placed first and so keep their
point, then entries and exits, then ends and window points.
The handle scales of the long links are fitted on 13 x 13 values between 0.05 and 1.25 (the head's range), with the measure of `qtargets.fit_long_scales`.
Both live here and not in `qtargets.py`, which is part of the evaluator. Used by `lane_tok_data.frame_table(g, res, refined=True)` (token cache, stage 1, stage 2) and `lane_gt_data.QData` (stage 0). Test: net/tests/test_lane_table.py"""
import numpy as np
from scipy.spatial import cKDTree

from lane_center.net.prep import qtargets as QT

VERSION = "r2"                          # of the refined table: in the table cache's folder; bump when `events_apart` or `fit_scales` change what a table holds
FINE = tuple(np.linspace(0.05, 1.25, 13))
MOVE_MAX, MOVE_STEP, APART = 3.0, 0.25, 0.35       # m: how far an event may move, in which steps; two lanes' events stay this far apart (`_groups` joins 0.3 m)
WINDOW_MAX = 6.0                                   # m: how far a window point may move
ORDER = dict(split=0, merge=0, cross=0, stop=1, exit=1, start=2, end=2, window=3)


def _ids(e):
    return set(e.get("in", [])) | set(e.get("out", [])) | ({e["on"]} if e.get("on") is not None else set())


def _starts(e):
    """the piece of the event STARTS there (`qtargets.STARTERS`), else it ends there"""
    return e["type"] in ("merge", "cross", "exit", "start") or (e["type"] == "window" and e.get("io") == "in")


def _one_lane_groups(events):
    """the events at one place that share a lane piece -> groups (position of the first, the pieces named, the events), the order of ORDER kept"""
    groups = []
    for e in sorted(events, key=lambda e_: ORDER.get(e_["type"], 3)):
        pos, ids = np.asarray(e["pos"], float)[:2], _ids(e)
        got = next((g for g in groups if np.linalg.norm(g[0] - pos) < 0.3 and g[1] & ids), None)
        if got is None:
            groups.append([pos, ids, [e]])
        else:
            got[1] |= ids
            got[2].append(e)
    return groups


def _cell(p, res):
    return tuple(np.clip(np.floor((p + QT.HALF) / res), 0, round(2 * QT.HALF / res) - 1).astype(int))


def events_apart(g, res):
    """-> (the lane graph with the events of different lanes in cells of their own, dict(moved: the distances in m of the events moved, left: how many groups
    found no free place within reach))"""
    pieces = {p["id"]: np.asarray(p["pts"], float)[:, :2] for p in g["pieces"]}
    placed, events, moved, left = [], [], [], 0
    for pos, ids, evs in _one_lane_groups(g["events"]):
        def clash(q, ids=ids):
            return any((_cell(q, res) == c or np.linalg.norm(q - p) < APART) and not ids & other for p, c, other in placed)

        forward = any(_starts(e) for e in evs)                    # `node_table`'s rule: the piece that starts there, else the one that ends there, else `on`
        side = ([k for e in evs for k in e.get("out" if forward else "in", [])] + [e["on"] for e in evs if e.get("on") is not None])
        line = next((pieces[k] for k in side if k in pieces), None)
        if line is None:      # no piece of its own: `node_table` makes its node only with another event at that place, so it stays there and holds no cell
            events += evs
            continue
        if clash(pos):
            found = None
            if len(line) > 1:
                arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
                s0 = arc[int(np.argmin(np.linalg.norm(line - pos, axis=1)))]
                reach = WINDOW_MAX if all(e["type"] == "window" for e in evs) else MOVE_MAX
                for d in np.arange(MOVE_STEP, reach + 1e-9, MOVE_STEP):
                    s = s0 + d if forward else s0 - d
                    if not 0.0 <= s <= arc[-1]:
                        break
                    q = np.array([np.interp(s, arc, line[:, 0]), np.interp(s, arc, line[:, 1])])
                    if not clash(q):
                        found = q
                        break
            if found is None:
                left += 1
            else:
                moved.append(float(np.linalg.norm(found - pos)))
                evs = [dict(e, pos=found.astype(np.asarray(e["pos"]).dtype)) for e in evs]
                pos = found
        placed.append((pos, _cell(pos, res), ids))
        events += evs
    return dict(g, events=events), dict(moved=moved, left=left)


def fit_scales(nt, scales=FINE):
    """`qtargets.fit_long_scales` with all candidate pairs of a link at once (the same measure and, of equal ones, the same first pair) -> (L, 2), NaN for the
    short links"""
    scales = np.asarray(scales, float)
    a, b = (v.ravel() for v in np.meshgrid(scales, scales, indexing="ij"))
    out = np.full((len(nt["src"]), 2), np.nan)
    for l, (i, j, long_, path) in enumerate(zip(nt["src"], nt["dst"], nt["long"], nt["path"])):
        if not long_:
            continue
        p0, h0, p1, h1 = nt["pos"][i], nt["dirv"][i], nt["pos"][j], nt["dirv"][j]
        target = nt["pts"][path]
        chord = float(np.linalg.norm(p1 - p0))
        s = np.linspace(0, 1, max(int(chord / 0.5) + 2, 3))[None, :, None]
        q1, q2 = p0 + (a * chord)[:, None] * h0, p1 - (b * chord)[:, None] * h1
        curves = (1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * q1[:, None, :] + 3 * (1 - s) * s ** 2 * q2[:, None, :] + s ** 3 * p1        # (pairs, n, 2)
        near = cKDTree(target).query(curves.reshape(-1, 2))[0].reshape(curves.shape[:2]).mean(1)
        gap = np.empty((len(a), len(target)))             # of every point of the path to the nearest point of each curve, in blocks to bound the memory
        for k0 in range(0, len(target), 32):
            part = target[k0:k0 + 32]
            gap[:, k0:k0 + len(part)] = np.sqrt(((curves[:, :, None, :] - part[None, None, :, :]) ** 2).sum(-1)).min(1)
        k = int(np.argmin(near + 0.2 * gap.mean(1)))
        out[l] = a[k], b[k]
    return out
