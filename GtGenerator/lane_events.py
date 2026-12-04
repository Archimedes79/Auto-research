"""The alternative intersection GT: entries, exits and intersection polygons estimated from the lane graph ALONE (no map intersection, no connector label).
It stands beside the lane GT, whose stop / exit events come from the map's intersections and stay as they are (the old form).

    g = GtGenerator.load_lane(token)
    GtGenerator.load_outline_lane(token)           # the lane graph in outline form: the same pieces, intersections and stop / exit from the outlines
    GtGenerator.outline_lane(g)                    # the same from any lane graph
    GtGenerator.load_alt_intersections(token)      # the stored points and polygons (alt_intersections(g): made now)
    GtGenerator.generate_alt_intersections()       # shell: python -m GtGenerator generate-alt-intersections

HOW. Intersections are guessed where centre lines cross at 30 degrees or more (crossing points closer than 14 m are one, the polygon is the hull of 7.5 m
circles around them): the OUTLINE. It is a fixed construction, not an uncertainty region. split / merge / cross / start / end follow from the connections
alone. Entries and exits come in two forms (VERSIONS):
    "2"  (current; the owner's choice, 2026-12-04)  entry / exit exactly where a lane path crosses an outline (a path inside for less than 4 m only grazes it)
    "1"  (old; the rules as written on 2026-11-28)  a crossing is moved onto a split / merge closer than 15 m along the lanes, and a split / merge with a
         branch that turns by 45 degrees or more counts too

AGAINST the lane GT's stop / exit (nuScenes VAL, 873 keyframes, |x|, |y| <= 45 m, a hit is within 3 m and 40 degrees), precision / recall of entry and of
exit; this says how far a form is from the map's, not which one is right:
    "2"  entry 0.29 / 0.17, exit 0.41 / 0.21        "1"  entry 0.65 / 0.37, exit 0.89 / 0.47        split / merge 1.00 / 1.00 in both
The map's entries and exits lie a median 5.7 m OUTSIDE the outlines. Both forms stay put from frame to frame (99.8 % of the points within 1 m again 0.5 s
later; the map's 100 %). A lane that runs past every outline gets no entry or exit. `events(data)` also takes a flag per lane or the map's polygons.

INPUT of `events(data)` (any lane graph; metres, the order of the points is the driving direction): {"lanes": [{"id", "points": [[x, y], ...],
"successors": [ids], "is_intersection": bool}], "intersections": [polygon, ...]} or {"nodes": {name: [x, y]}, "edges": [[a, b], ...]}; "successors",
"is_intersection" and "intersections" are optional (without successors lanes are linked where an end touches a start or the middle of another lane).
OUTPUT: {"mode": "flag" | "polygons" | "proposed", "events": [{"type", "pos", "dir", "lane"}], "intersections": [polygon, ...]}; `type` entry (the lane
GT's "stop") / exit / split / merge / cross / start / end; `lane` is the id in the input (a chain of 1-in-1-out lanes keeps the id of its first).
Start and end points at the border of a cropped map are artefacts of the crop.

Everything here is derived and not hashed: the version names the form, beside the signature of the lane GT it was made from. A change of what a version
gives needs a new version (the selftest pins both on made-up cases and 10 real keyframes: lane_events_selftest.py).
"""
import gzip
import heapq
import json
import multiprocessing as mp
import os
import pickle
import time
import warnings

import numpy as np

ALT_VERSION = "2"                          # the current form
# what a version of the product changes of PARAMS. "2" (the owner's choice, 2026-12-04): every entry / exit ON the guessed outline. "1": the original rules,
# kept as the old form: a point is moved onto a split / merge up to `snap` m away, and a turning split / merge counts too
VERSIONS = {"1": {}, "2": dict(snap=0.0, turns=False)}


# tuned on nuScenes training frames; lengths in metres, angles in degrees
PARAMS = dict(step=0.5,        # spacing of the points along a lane after resampling
              link=0.75,       # how close an end must be to a start to be connected (only without "successors")
              cross_deg=30.0,  # centre lines crossing at a smaller angle do not count as a crossing
              joint=3.0,       # crossings this close to a shared split / merge point are ignored
              cluster=14.0,    # crossing points closer than this belong to one proposed intersection
              radius=7.5,      # margin of a proposed intersection polygon around its crossing points
              snap=15.0,       # an entry (exit) this close along the lanes to a split (merge) is moved onto it
              min_len=4.0,     # a lane that is inside a polygon for less than this only grazes it
              turns=True)      # proposed mode: a split / merge with a turning branch counts as entry / exit even without a crossing

# fixed rules (not tuned)
LINK_DEG = 60.0              # without "successors": largest angle between two lanes that get connected
LINK_MARGIN = 1.5            # without "successors": a lane is cut in its middle only this far from its own ends
TURN_DEG, TURN_REACH = 45.0, 30.0       # a branch "turns" if its direction differs this much, this far after the split (before the merge)
SAME_DIST, SAME_DEG = 1.5, 40.0         # two events of one type this close, with directions this similar, are one event


# ---------------------------------------------------------------------------------------------------------------- geometry
def unit(v):
    """v with length 1 (the x axis for a zero vector)"""
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def arc_length(p):
    """distance along the polyline p (n, 2) from its first point, for every point"""
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def resample(p, step):
    """the polyline with evenly spaced points at most `step` apart (x, y only), or None if it has fewer than 2 distinct points"""
    p = np.asarray(p, float)[:, :2]
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]]
    if len(p) < 2:
        return None
    along = arc_length(p)
    s = np.linspace(0.0, along[-1], max(int(np.ceil(along[-1] / step)), 1) + 1)
    return np.stack([np.interp(s, along, p[:, 0]), np.interp(s, along, p[:, 1])], 1)


def close_pairs(x, r):
    """index arrays (a, b): every pair of points of x (n, 2) closer than r appears once, along with some farther pairs (the caller checks the distance).
    Points are sorted into square cells of size r; each cell is compared with itself and four of its eight neighbours, so no pair appears twice."""
    if len(x) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    cell = np.floor(x / r).astype(np.int64)
    key = cell[:, 0] * 1_000_003 + cell[:, 1]
    order = np.argsort(key, kind="stable")
    sorted_keys = key[order]
    first, second = [], []
    for dx, dy in ((0, 0), (0, 1), (1, -1), (1, 0), (1, 1)):
        other = (cell[:, 0] + dx) * 1_000_003 + cell[:, 1] + dy
        lo = np.searchsorted(sorted_keys, other, "left")
        n = np.searchsorted(sorted_keys, other, "right") - lo
        a = np.repeat(np.arange(len(x)), n)
        b = order[np.repeat(lo, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)]
        if dx == 0 and dy == 0:
            a, b = a[a < b], b[a < b]
        first.append(a)
        second.append(b)
    return np.concatenate(first), np.concatenate(second)


def hull(x):
    """convex hull of the points x (n, 2) as a list of [x, y], rounded to centimetres"""
    x = x[np.lexsort((x[:, 1], x[:, 0]))]

    def half(points):                   # one side of the hull: drop the last point while the path does not turn left
        h = []
        for p in points:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]
    return np.array(half(x) + half(x[::-1])).round(2).tolist()


def in_polygon(x, poly):
    """for every point of x (n, 2): is it inside the polygon (m, 2)? (a ray to the right crosses the border an odd number of times)"""
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    spans = (y0 > x[:, 1:2]) != (y1 > x[:, 1:2])
    cut = x0 + (x[:, 1:2] - y0) * (x1 - x0) / np.where(y1 == y0, 1.0, y1 - y0)
    return (spans & (x[:, :1] < cut)).sum(1) % 2 == 1


def group_root(parent, a):
    """union-find: the representative of a's group (parent: dict or list; unknown keys of a dict start their own group)"""
    if isinstance(parent, dict):
        parent.setdefault(a, a)
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


# ---------------------------------------------------------------------------------------------------------------- the graph
class Graph:
    """The lane graph in a normal form: every lane resampled, connections complete, chains of 1-in-1-out lanes joined.

    points[id]  (n, 2) polyline in driving direction        along[id]  (n,) distance of each point from the start of the lane
    succ[id]    ids of the following lanes                  pred[id]   ids of the preceding lanes
    flag[id]    "is_intersection" of the input (None if not given)
    """

    def __init__(self, data, params=PARAMS):
        self.params = params
        lanes, linked = self._read(data)
        self.points, self.flag, self.succ = {}, {}, {}
        short = {}                                       # lanes without a length: only their successors are kept
        for i, (pts, succ, flag) in lanes.items():
            pts = np.asarray(pts, float)
            if len(pts) and (pts.ndim != 2 or pts.shape[1] < 2 or not np.isfinite(pts[:, :2]).all()):
                raise ValueError(f"lane {i}: the points must be [x, y] pairs of numbers")
            resampled = resample(pts, params["step"]) if len(pts) else None
            if resampled is None:
                short[i] = list(succ)
            else:
                self.points[i], self.flag[i], self.succ[i] = resampled, flag, list(succ)
        if short:
            warnings.warn(f"{len(short)} lane(s) with fewer than 2 distinct points are left out (their connections are kept)")
        if self.points and np.ptp(np.concatenate([p[[0, -1]] for p in self.points.values()]), axis=0).max() < 1:
            warnings.warn("the whole graph is smaller than 1 unit: are the coordinates in metres?")
        if not linked:
            self._link_by_geometry()
        self.succ = {i: list(dict.fromkeys(j for j in self._skip(short, s) if j != i)) for i, s in self.succ.items()}
        self._set_predecessors()
        self._join_chains()
        self.along = {i: arc_length(p) for i, p in self.points.items()}

    @staticmethod
    def _read(data):
        """({id: (points, successor ids, intersection flag)}, True if the input names the successors); ids become strings"""
        if "lanes" in data:
            linked = any("successors" in lane for lane in data["lanes"])
            lanes = {}
            for lane in data["lanes"]:
                i = str(lane["id"])
                if i in lanes:
                    raise ValueError(f"lane id {i} is used twice")
                lanes[i] = (lane["points"], [str(s) for s in lane.get("successors") or []], lane.get("is_intersection"))
            unknown = sorted({s for _, succ, _ in lanes.values() for s in succ if s not in lanes})
            if unknown:
                warnings.warn(f"{len(unknown)} successor id(s) name no lane and are ignored, e.g. {unknown[:3]}")
            return lanes, linked
        # node / edge graph: every edge is a lane of two points, followed by the edges that start where it ends
        nodes = data["nodes"] if isinstance(data["nodes"], dict) else dict(enumerate(data["nodes"]))
        nodes = {str(k): v for k, v in nodes.items()}
        edges = [(str(a), str(b)) for a, b in (e[:2] for e in data["edges"])]
        unknown = sorted({n for e in edges for n in e if n not in nodes})
        if unknown:
            raise ValueError(f"{len(unknown)} edge end(s) name no node, e.g. {unknown[:3]}")
        leaving = {}
        for k, (a, _) in enumerate(edges):
            leaving.setdefault(a, []).append(str(k))
        return {str(k): ([nodes[a], nodes[b]], leaving.get(b, []), None) for k, (a, b) in enumerate(edges)}, True

    def _skip(self, short, successors):
        """successor ids with every lane without a length replaced by what follows it; ids of no lane are dropped"""
        todo, seen, out = list(successors), set(), []
        while todo:
            j = todo.pop(0)
            if j in short and j not in seen:
                seen.add(j)
                todo = short[j] + todo
            elif j in self.points:
                out.append(j)
        return out

    def _end_heading(self, i, at_end):
        """driving direction over the last (first) 2 m of lane i"""
        p = self.points[i]
        return unit(p[-1] - p[max(len(p) - 5, 0)]) if at_end else unit(p[min(4, len(p) - 1)] - p[0])

    def _link_by_geometry(self):
        """for input without successors: cut lanes where another lane starts or ends in their middle, then connect touching ends and starts"""
        tol, cos = self.params["link"], np.cos(np.radians(LINK_DEG))
        margin = int(np.ceil(LINK_MARGIN / self.params["step"]))              # in points
        cells = {}                                                            # grid cell -> (lane, point index) of the points in it
        for j, q in self.points.items():
            for k, c in enumerate(np.floor(q / tol).astype(int)):
                cells.setdefault((c[0], c[1]), []).append((j, k))
        cuts = {i: set() for i in self.points}
        for i in self.points:
            for end in (0, -1):
                x, heading = self.points[i][end], self._end_heading(i, end == -1)
                cx, cy = np.floor(x / tol).astype(int)
                nearest = {}                                                  # other lane -> (distance, index) of its point closest to this end
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for j, k in cells.get((cx + dx, cy + dy), []):
                            d = float(np.linalg.norm(self.points[j][k] - x))
                            if j != i and d <= tol and (j not in nearest or d < nearest[j][0]):
                                nearest[j] = (d, k)
                for j, (_, k) in nearest.items():
                    q = self.points[j]
                    if margin <= k < len(q) - margin and unit(q[k + 2] - q[k - 2]) @ heading >= cos:
                        cuts[j].add(k)
        for i, where in cuts.items():
            if not where:
                continue
            where = [0] + sorted(where) + [len(self.points[i]) - 1]
            p, flag = self.points.pop(i), self.flag.pop(i)
            del self.succ[i]
            for n, (a, b) in enumerate(zip(where[:-1], where[1:])):
                if b > a:
                    piece = f"{i}~{n}"
                    self.points[piece], self.flag[piece], self.succ[piece] = p[a:b + 1], flag, []
        ids = list(self.points)
        starts = np.array([self.points[i][0] for i in ids]).reshape(-1, 2)
        for i in ids:
            near = np.flatnonzero(np.linalg.norm(starts - self.points[i][-1], axis=1) <= tol)
            self.succ[i] = [ids[n] for n in near if ids[n] != i and self._end_heading(i, True) @ self._end_heading(ids[n], False) >= cos]

    def _set_predecessors(self):
        self.pred = {i: [] for i in self.points}
        for i, successors in self.succ.items():
            for j in successors:
                self.pred[j].append(i)

    def _join_chains(self):
        """join a lane with its successor while it has exactly one, that one has no other predecessor and both have the same flag
        (so that a graph of many short edges behaves like one of long lanes)"""
        for i in list(self.points):
            while i in self.points and len(self.succ[i]) == 1:
                j = self.succ[i][0]
                if j == i or len(self.pred[j]) != 1 or self.flag[i] != self.flag[j] or i in self.succ[j]:
                    break
                gap = np.linalg.norm(self.points[j][0] - self.points[i][-1])
                self.points[i] = np.concatenate([self.points[i], self.points[j][1 if gap < 1e-3 else 0:]])    # the shared point once
                self.succ[i] = self.succ.pop(j)
                del self.points[j], self.flag[j], self.pred[j]
                for k in self.succ[i]:
                    self.pred[k] = [i if q == j else q for q in self.pred[k]]

    def point_heading(self, i, k):
        """position and driving direction at point k of lane i (k may be negative, as in a list index)"""
        p = self.points[i]
        k = k % len(p)
        return p[k], unit(p[min(k + 3, len(p) - 1)] - p[max(k - 3, 0)])

    def event(self, kind, i, k):
        """the output entry for an event of type `kind` at point k of lane i"""
        pos, heading = self.point_heading(i, k)
        return dict(type=kind, pos=[round(float(v), 3) for v in pos], dir=[round(float(v), 4) for v in heading], lane=i)

    # ------------------------------------------------------------------------------------------------ from the connections and the flags
    def topology(self):
        """split / merge / cross / start / end: one event per joint, a joint being the lane ends and lane starts connected with each other"""
        parent = {}
        for i, successors in self.succ.items():
            for j in successors:
                parent[group_root(parent, ("end", i))] = group_root(parent, ("start", j))
        joints = {}
        for i in self.points:
            for key in (("end", i), ("start", i)):
                joints.setdefault(group_root(parent, key), []).append(key)
        out = []
        for keys in joints.values():
            ending = [i for side, i in keys if side == "end"]
            starting = [i for side, i in keys if side == "start"]
            kind = self._joint_kind(len(ending), len(starting))
            if kind in ("start", "merge"):                    # placed where the outgoing lane begins
                out.append(self.event(kind, starting[0], 0))
            elif kind:                                        # end, split, cross: where the (first) incoming lane ends
                out.append(self.event(kind, ending[0], -1))
        return out

    @staticmethod
    def _joint_kind(n_in, n_out):
        """the event type of a joint with n_in incoming and n_out outgoing lanes (None: one lane simply continues)"""
        if n_in == 0:
            return "start"
        if n_out == 0:
            return "end"
        if n_out >= 2:
            return "cross" if n_in >= 2 else "split"
        return "merge" if n_in >= 2 else None

    def from_flags(self):
        """entry / exit at every connection that goes into / out of the lanes flagged as intersection"""
        out = []
        for i, successors in self.succ.items():
            for j in successors:
                if not self.flag[i] and self.flag[j]:
                    out.append(self.event("entry", i, -1))
                if self.flag[i] and not self.flag[j]:
                    out.append(self.event("exit", j, 0))
        return out

    # ------------------------------------------------------------------------------------------------ guessed intersections
    def crossings(self):
        """(m, 2) points where two centre lines cross at an angle of at least cross_deg, away from a split / merge the two lanes share"""
        ids = list(self.points)
        begin = np.concatenate([self.points[i][:-1] for i in ids])                       # all segments of all lanes
        end = np.concatenate([self.points[i][1:] for i in ids])
        owner = np.concatenate([np.full(len(self.points[i]) - 1, n) for n, i in enumerate(ids)])
        a, b = close_pairs((begin + end) / 2, 2 * self.params["step"])
        keep = owner[a] != owner[b]
        a, b = a[keep], b[keep]
        # segment a is begin[a] + t * u, segment b is begin[b] + s * v, with t and s in 0 .. 1
        u, v, w = end[a] - begin[a], end[b] - begin[b], begin[b] - begin[a]
        denom = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        steep = np.abs(denom) >= np.sin(np.radians(self.params["cross_deg"])) * np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        a, b, u, v, w, denom = a[steep], b[steep], u[steep], v[steep], w[steep], denom[steep]
        t = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / denom
        s = (w[:, 0] * u[:, 1] - w[:, 1] * u[:, 0]) / denom
        hit = (t >= 0) & (t <= 1) & (s >= 0) & (s <= 1)
        out = []
        for x, m, n in zip(begin[a[hit]] + t[hit, None] * u[hit], owner[a[hit]], owner[b[hit]]):
            i, j = ids[m], ids[n]
            shared = []                                           # joints the two lanes share: a "crossing" there is only the fork itself
            if j in self.succ[i] or set(self.succ[i]) & set(self.succ[j]):
                shared.append(self.points[i][-1])
            if i in self.succ[j] or set(self.pred[i]) & set(self.pred[j]):
                shared.append(self.points[i][0])
            if not any(np.linalg.norm(x - c) < self.params["joint"] for c in shared):
                out.append(x)
        return np.array(out).reshape(-1, 2)

    def propose_polygons(self, crossing_points=None):
        """guessed intersections: crossing points closer than `cluster` form a group; its polygon is the hull of circles of `radius` around them"""
        x = self.crossings() if crossing_points is None else crossing_points
        if not len(x):
            return []
        parent = list(range(len(x)))
        a, b = close_pairs(x, self.params["cluster"])
        for i, j in zip(a, b):
            if np.linalg.norm(x[i] - x[j]) <= self.params["cluster"]:
                parent[group_root(parent, i)] = group_root(parent, j)
        groups = {}
        for i in range(len(x)):
            groups.setdefault(group_root(parent, i), []).append(i)
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        circle = self.params["radius"] * np.stack([np.cos(angles), np.sin(angles)], 1)
        return [hull((x[g][:, None] + circle).reshape(-1, 2)) for g in groups.values()]

    # ------------------------------------------------------------------------------------------------ polygons -> entries / exits
    # The three searches along the lanes (stays_inside, nearest_joint, headings) do not enter a lane again unless the new way adds
    # something: listing every path would blow up on dense graphs.
    def from_polygons(self, polygons):
        """entry / exit where the lane paths cross the intersection polygons (lists of [x, y])"""
        inside = {i: np.zeros(len(p), bool) for i, p in self.points.items()}
        box = {i: (p.min(0), p.max(0)) for i, p in self.points.items()}
        for poly in polygons:
            poly = np.asarray(poly, float)
            if poly.ndim != 2 or len(poly) < 3 or poly.shape[1] < 2 or not np.isfinite(poly[:, :2]).all():
                warnings.warn("a polygon that is not a list of at least 3 [x, y] points is ignored")
                continue
            poly = poly[:, :2]
            lo, hi = poly.min(0), poly.max(0)
            for i, p in self.points.items():
                if (box[i][0] <= hi).all() and (box[i][1] >= lo).all():
                    inside[i] |= in_polygon(p, poly)
        return self.from_inside(inside)

    def from_inside(self, inside):
        """entry / exit where the lane paths change between outside and inside; inside: lane id -> one bool per point of the lane.
        A change counts only if the path then stays on its new side long enough (min_len); the event moves onto a split (entry) or
        merge (exit) closer than `snap` along the lanes."""
        out = []

        def add(i, k, entry, inner):
            # (i, k): the first point on the new side; inner: the point on the inside next to the change
            if not self.stays_inside(*inner, inside, entry, self.params["min_len"]):
                return
            near = self.nearest_joint(i, k, not entry, self.params["snap"])
            out.append(self.event("entry" if entry else "exit", *((near[1], near[2]) if near else (i, k))))
        for i, m in inside.items():
            for k in map(int, np.flatnonzero(m[1:] != m[:-1]) + 1):                   # changes within the lane
                add(i, k, bool(m[k]), (i, k) if m[k] else (i, k - 1))
            for j in self.succ[i]:                                                    # changes from a lane to its successor
                if m[-1] != inside[j][0]:
                    add(j, 0, bool(inside[j][0]), (j, 0) if inside[j][0] else (i, len(m) - 1))
        return out

    def stays_inside(self, i, k, inside, forward, need):
        """does a path from point k of lane i (against the driving direction if not forward) stay inside for `need` metres,
        or up to where the graph ends?"""
        todo, longest = [(i, k, 0.0)], {}                 # longest: lane -> longest way on which it was entered
        while todo:
            i, k, done = todo.pop()
            m, s = inside[i], self.along[i]
            for n in (range(k, len(m)) if forward else range(k, -1, -1)):
                d = done + abs(s[n] - s[k])
                if d >= need:
                    return True
                if not m[n]:
                    break
            else:                                         # inside up to the end of this lane: go on
                following = self.succ[i] if forward else self.pred[i]
                if not following:
                    return True
                for j in following:
                    if d > longest.get(j, -1.0) + 1e-3:
                        longest[j] = d
                        todo.append((j, 0 if forward else len(inside[j]) - 1, d))
        return False

    def nearest_joint(self, i, k, merge, limit):
        """the closest split (merge=False) or merge (merge=True) within `limit` metres along the lanes from point k of lane i, searched
        in both directions: (distance, lane, point index 0 or -1), or None"""
        found = []
        for forward in (True, False):
            start = self.along[i][-1] - self.along[i][k] if forward else self.along[i][k]
            todo, seen = [(start, i)], set()
            while todo:
                d, j = heapq.heappop(todo)                # d: distance to the end (forward) or back to the start of lane j
                if d > limit:
                    break
                if j in seen:
                    continue
                seen.add(j)
                following = self.succ[j] if forward else self.pred[j]
                if merge == forward:                      # merge ahead / split behind: a lane beyond this joint has several ways in / out
                    others = self.pred if forward else self.succ
                    found.extend((d, n, 0 if forward else -1) for n in following if len(others[n]) >= 2)
                elif len(following) >= 2:                 # split ahead / merge behind: this lane has several ways out / in
                    found.append((d, j, -1 if forward else 0))
                for n in following:
                    heapq.heappush(todo, (d + self.along[n][-1], n))
        return min(found, key=lambda f: f[0]) if found else None

    def headings(self, lanes, forward, reach=TURN_REACH):
        """yields the driving direction `reach` metres further on (back, if not forward) along the branches that start with `lanes`,
        or where the graph ends"""
        todo, seen = [(j, 0.0) for j in lanes], set()
        while todo:
            i, d = todo.pop()
            if (i, round(d / self.params["step"])) in seen:       # a lane entered after about the same distance gives the same headings
                continue
            seen.add((i, round(d / self.params["step"])))
            s, left = self.along[i], reach - d
            following = self.succ[i] if forward else self.pred[i]
            if s[-1] >= left:
                k = int(np.searchsorted(s, left if forward else s[-1] - left))
                yield self.point_heading(i, min(k, len(s) - 1))[1]
            elif not following or left < 1:
                yield self.point_heading(i, -1 if forward else 0)[1]
            else:
                todo.extend((j, d + max(s[-1], 1.0)) for j in following)

    def turning(self):
        """entry at every split and exit at every merge with a branch that turns by TURN_DEG or more within TURN_REACH"""
        out, cos = [], np.cos(np.radians(TURN_DEG))
        for i in self.points:
            if len(self.succ[i]) >= 2 and any(self.point_heading(i, -1)[1] @ h <= cos for h in self.headings(self.succ[i], True)):
                out.append(self.event("entry", i, -1))
            if len(self.pred[i]) >= 2 and any(self.point_heading(i, 0)[1] @ h <= cos for h in self.headings(self.pred[i], False)):
                out.append(self.event("exit", i, 0))
        return out


# ---------------------------------------------------------------------------------------------------------------- the whole way
def dedup(events, dist=SAME_DIST, deg=SAME_DEG):
    """events without repeats: of two of one type within `dist` and with directions within `deg`, the first stays"""
    out, cos = [], np.cos(np.radians(deg))
    for e in events:
        if not any(e["type"] == f["type"] and np.hypot(e["pos"][0] - f["pos"][0], e["pos"][1] - f["pos"][1]) <= dist
                   and np.dot(e["dir"], f["dir"]) >= cos for f in out):
            out.append(e)
    return out


def events(data, polygons=None, mode=None, params=PARAMS):
    """the output dictionary for an input dictionary (see the top of this file).
    polygons: intersection polygons, used instead of data["intersections"]; mode: force "flag", "polygons" or "proposed"."""
    graph = Graph(data, params)
    if polygons is None:
        polygons = data.get("intersections")
    if mode is None:
        mode = "polygons" if polygons is not None else "flag" if any(f is not None for f in graph.flag.values()) else "proposed"
    if not graph.points:
        return dict(mode=mode, events=[], intersections=[])
    found = graph.topology()
    if mode == "flag":
        found += graph.from_flags()
        polygons = []
    elif mode == "polygons":
        found += graph.from_polygons(polygons)
    else:
        polygons = graph.propose_polygons()
        found += graph.from_polygons(polygons) + (graph.turning() if params["turns"] else [])
    return dict(mode=mode, events=dedup(found), intersections=polygons)


# ------------------------------------------------------------------------------------------------------------------------------ a lane graph
def graph_input(g):
    """a lane graph (`lane_gt.load`) -> the input of `events` from geometry and connections alone: no intersection flag, no map polygon"""
    return {"lanes": [{"id": p["id"], "points": np.asarray(p["pts"], float).tolist(), "successors": list(p.get("succ", []))}
                      for p in g["pieces"] if len(p["pts"]) >= 2]}


def build(g, version=ALT_VERSION):
    """a lane graph (`lane_gt.load`, `LaneGT.graph`; any rig) -> its alternative intersection GT, in the graph's frame: sample, frame, half, lane_signature,
    `events` [{type, pos (2,) float32, dir (2,) float32, lane: a piece id}] and `intersections` [(n, 2) float32 polygon]. version: a key of VERSIONS"""
    out = events(graph_input(g), mode="proposed", params=dict(PARAMS, **VERSIONS[version]))
    return dict(sample=g.get("sample"), frame=g.get("frame"), half=g.get("half"), lane_signature=g.get("signature"),
                events=[dict(e, pos=np.asarray(e["pos"], np.float32), dir=np.asarray(e["dir"], np.float32)) for e in out["events"]],
                intersections=[np.asarray(p, np.float32) for p in out["intersections"]])


# ------------------------------------------------------------------------------------------------------------------------------ the lane graph in outline form

def _runs(keys):
    """[(key, first index, last index)] of the runs of equal keys"""
    out = []
    for k, key in enumerate(keys):
        if out and out[-1][0] == key:
            out[-1][2] = k
        else:
            out.append([key, k, k])
    return out


def _heading(p, k):
    return unit(p[min(k + 2, len(p) - 1)] - p[max(k - 2, 0)])


def outline_lane(g):
    """a lane graph (`lane_gt.load`) -> the same graph with the OUTLINE form of its intersections (version "2"): a `stop` where a lane path enters a guessed
    outline and an `exit` where it leaves one (on the piece that carries it, `s` metres along it), `areas["intersection"]` = the outlines, and a segment is
    inside an intersection exactly where it lies in an outline (it is then a connector). Pieces, points, links, the split / merge / cross / start / end /
    window events and the painted lines are the lane graph's; the input is not changed. So `sparse_map`, `pixel_maps` and the road level read it as any graph.
    The pieces' points lie 0.5 m apart, as the lane graph has them: a change of side is found to that spacing"""
    assert not g.get("intersections_from") == "outline", "this lane graph is in the outline form already"
    pts = {p["id"]: np.asarray(p["pts"], float)[:, :2] for p in g["pieces"] if len(p["pts"]) >= 2}
    tool = Graph(graph_input(g), dict(PARAMS, **VERSIONS["2"]))
    polys = [np.asarray(q, float) for q in (tool.propose_polygons() if tool.points else [])]
    inside = {i: np.zeros(len(q), bool) for i, q in pts.items()}
    for poly in polys:
        for i, q in pts.items():
            inside[i] |= in_polygon(q, poly)
    # the walk of `from_inside`, on the lane graph's own pieces (their ids and points are kept: nothing is resampled or joined)
    walk = Graph.__new__(Graph)
    walk.points, walk.params = pts, tool.params
    walk.succ = {p["id"]: [j for j in p["succ"] if j in pts] for p in g["pieces"] if p["id"] in pts}
    walk._set_predecessors()
    walk.along = {i: arc_length(q) for i, q in pts.items()}
    found = []                                  # (type, piece that carries it, point index, incoming pieces, outgoing pieces)
    for i, m in inside.items():
        for k in map(int, np.flatnonzero(m[1:] != m[:-1]) + 1):
            entry = bool(m[k])
            if walk.stays_inside(i, k if entry else k - 1, inside, entry, tool.params["min_len"]):
                found.append(("stop" if entry else "exit", i, k, [i], [i]))
        for j in walk.succ[i]:
            if m[-1] != inside[j][0]:
                entry = bool(inside[j][0])
                if walk.stays_inside(*((j, 0) if entry else (i, len(m) - 1)), inside, entry, tool.params["min_len"]):
                    found.append(("stop", i, len(m) - 1, [i], [j]) if entry else ("exit", j, 0, [i], [j]))
    merged = []                                 # one event per place: the rule of `dedup` (branches and lanes side by side cross an outline together)
    for kind, on, k, ins, outs in found:
        for e in merged:
            if e[0] == kind and np.linalg.norm(pts[on][k] - pts[e[1]][e[2]]) <= SAME_DIST and _heading(pts[on], k) @ _heading(pts[e[1]], e[2]) >= np.cos(np.radians(SAME_DEG)):
                e[3].extend(x for x in ins if x not in e[3])
                e[4].extend(x for x in outs if x not in e[4])
                break
        else:
            merged.append([kind, on, k, list(ins), list(outs)])
    by_id = {p["id"]: p for p in g["pieces"]}
    events = [dict(e) for e in g["events"] if e["type"] not in ("stop", "exit")]
    for kind, on, k, ins, outs in merged:
        pos, s = pts[on][k], float(walk.along[on][k])
        at_joint = k == (len(pts[on]) - 1 if kind == "stop" else 0)
        extra = {"n_succ": max(len(walk.succ[on]), 1) if at_joint else 1} if kind == "stop" else {"n_pred": max(len(walk.pred[on]), 1) if at_joint else 1}
        dirs = lambda ids, first: np.array([_heading(pts[x], k if x == on else int(np.linalg.norm(pts[x] - pos, axis=1).argmin())) for x in ids], np.float32).reshape(-1, 2)  # noqa: E731
        e = dict(type=kind, pos=pos.astype(np.float32), on=on, s=s, **extra, **{"in": ins, "out": outs}, dirs_in=dirs(ins, False), dirs_out=dirs(outs, True),
                 partial=False)
        if "tier" in by_id[on]:                 # the labels of an event: the best of the pieces it names, within 3 m (as `lane_tiers` gives them)
            best = (3, False)
            for x in dict.fromkeys(ins + outs):
                gap = np.linalg.norm(pts[x] - pos, axis=1)
                j = int(gap.argmin())
                if gap[j] <= 3.0 and (int(by_id[x]["tier"][j]), not bool(by_id[x]["vis"][j])) < (best[0], not best[1]):
                    best = (int(by_id[x]["tier"][j]), bool(by_id[x]["vis"][j]))
            e["tier"], e["vis"] = best
        events.append(e)
    pieces = []
    for p in g["pieces"]:
        q = dict(p)
        if p["id"] in pts and "segments" in p:
            own = np.zeros(len(p["pts"]), int)
            for n, seg in enumerate(p["segments"]):
                own[seg["i0"]: seg["i1"] + 1] = n
            keys = [(p["segments"][n]["token"], "connector" if v else p["segments"][n]["kind"], bool(v)) for n, v in zip(own, inside[p["id"]])]
            q["segments"] = [dict(token=key[0], kind=key[1], in_intersection=key[2], i0=i0, i1=i1) for key, i0, i1 in _runs(keys)]
        pieces.append(q)
    areas = [dict(id=None, exterior=np.asarray(q, np.float32), holes=[],
                  area=float(0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))))) for q in polys]
    return dict(g, pieces=pieces, events=events, areas=dict(g.get("areas") or {}, intersection=areas), intersections_from="outline",
                lane_signature=g.get("signature"))


def outline_signature(rig="lane_center"):
    """what a record that carries the outline form names: "<lane signature>-x2" (the form of version "2"; made on demand, not stored)"""
    return signature(rig, "2")


def load_outline(token, rig="lane_center", data=None):
    """the outline form of a stored lane graph, made now (about 15 ms on top of the read) -> the dict of `outline_lane` with `signature`"""
    from . import lane_gt
    return dict(outline_lane(lane_gt.load(token, data=None if data is None else os.path.join(os.path.expanduser(data), "lane"), rig=rig)),
                signature=outline_signature(rig))


# ------------------------------------------------------------------------------------------------------------------------------ the store
def signature(rig="lane_center", version=ALT_VERSION):
    """"<lane signature>-x<version>": the name of the store and what a record carries"""
    from . import lane_gt
    assert version in VERSIONS, f"alternative intersection GT version {version!r}: one of {sorted(VERSIONS)}"
    return f"{lane_gt.signature(rig=rig)}-x{version}"


def store_dir(rig="lane_center", data=None, version=ALT_VERSION):
    """<store root>/lane_alt_intersections/<signature>"""
    from . import where
    return os.path.join(os.path.expanduser(data) if data else where.root(), "lane_alt_intersections", signature(rig, version))


def load(token, rig="lane_center", data=None, version=ALT_VERSION):
    """the stored alternative intersection GT of a keyframe -> the dict of `build` with `signature` (this store). FileNotFoundError names the command that
    makes it"""
    path = os.path.join(store_dir(rig, data, version), token + ".pkl.gz")
    try:
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"no alternative intersection GT {path}: make it with `python -m GtGenerator generate-alt-intersections --rig {rig} "
                                f"--version {version}` (from the stored lane GT)") from None


def held(rig="lane_center", data=None, version=ALT_VERSION):
    """the tokens with a stored alternative intersection GT: a set, by file name"""
    from . import store
    return store.names(store_dir(rig, data, version), ".pkl.gz")


def _one(job):
    token, lane_root, rig, folder, version = job
    from . import lane_gt
    out = dict(build(lane_gt.load(token, data=lane_root, rig=rig), version), signature=signature(rig, version))
    tmp = os.path.join(folder, f"{token}.pkl.gz.{os.getpid()}.tmp")
    with gzip.open(tmp, "wb", compresslevel=3) as f:
        pickle.dump(out, f, protocol=4)
    os.replace(tmp, os.path.join(folder, token + ".pkl.gz"))
    kinds = [e["type"] for e in out["events"]]
    return dict(entry=kinds.count("entry"), exit=kinds.count("exit"), intersections=len(out["intersections"]))


def generate(rig="lane_center", data=None, tokens=None, workers=1, force=False, verbose=True, version=ALT_VERSION):
    """the alternative intersection GT of every stored lane graph of `rig` (or of `tokens`) below <data>/lane_alt_intersections; keyframes already there are
    kept unless `force` -> dict(out, signature, keyframes, made, complete: every stored lane graph has it, counts: the sums over the keyframes made now)"""
    from . import lane_gt, store, where
    root = os.path.expanduser(data) if data else where.root()
    lane_root = os.path.join(root, "lane")
    stored = lane_gt.held(os.path.join(lane_root, lane_gt.signature(rig=rig)))
    if not stored:
        raise ValueError(f"no stored lane GT of the rig {rig} below {lane_root}: make it first with `generate-lane --rig {rig}`")
    want = set(stored) if tokens is None else set(tokens)
    if want - set(stored):
        raise ValueError(f"{len(want - set(stored))} of the asked keyframes have no stored lane GT, e.g. {sorted(want - set(stored))[:3]}")
    folder = store_dir(rig, root, version)
    os.makedirs(folder, exist_ok=True)
    todo = sorted(want if force else want - store.names(folder, ".pkl.gz", nonempty=True))
    jobs = [(t, lane_root, rig, folder, version) for t in todo]
    t0, counts = time.time(), dict(entry=0, exit=0, intersections=0)
    pool = mp.get_context("spawn").Pool(workers) if workers > 1 and len(jobs) > 1 else None
    try:
        for k, st in enumerate(pool.imap_unordered(_one, jobs, chunksize=8) if pool else map(_one, jobs)):
            for name in counts:
                counts[name] += st[name]
            if verbose and (k + 1) % 2000 == 0:
                print(f"  alternative intersection GT: {k + 1} of {len(jobs)} keyframes, {time.time() - t0:.0f} s", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    have = store.names(folder, ".pkl.gz", nonempty=True)
    index = dict(rig=rig, alt_version=version, lane_signature=lane_gt.signature(rig=rig), params=dict(PARAMS, **VERSIONS[version]), keyframes=len(have),
                 complete=set(stored) <= have)
    with open(os.path.join(folder, "index.json.tmp"), "w") as f:
        json.dump(index, f, indent=1)
    os.replace(os.path.join(folder, "index.json.tmp"), os.path.join(folder, "index.json"))
    return dict(out=folder, signature=signature(rig, version), keyframes=len(have), made=len(jobs), complete=index["complete"], counts=counts)
