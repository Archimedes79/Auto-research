"""From the centre lines of one frame to a lane graph in the form of `GtGenerator.load_lane` (GtGenerator/AGENTS.md section 3b), rig lane_center:
frame "lane" (x right, y forward), the window |x|, |y| <= 50 m, pieces sampled at most 0.5 m apart, events split / merge / cross / stop / exit / start /
end / window, roads and neighbours.

The graph is made by the code that makes the nuScenes lane GT: the lines of a frame are handed to it as the lanes of a small map. That needs three functions below
GtGenerator's interface (`lane_graph.build_map_graph`, `road_graph.build_road_graph`, `lane_graph.crop`); this module is the only one that reaches them.

A nuScenes map tells lanes from the lane connectors inside intersections (only lanes have neighbours and form roads); a line file does not. So the graph is made
twice: from the bare lines, to guess the intersections (`GtGenerator.outline_lane`), then again with what lies inside them as connectors. Neighbours and roads
in and around intersections are therefore only as good as that guess.

WHAT A LINE FILE DOES NOT HAVE, and the graph therefore does not either: painted lines, road surface, the labels `tier` / `vis` / `occ`, the driven path.
Intersections are GUESSED from the centre lines (`GtGenerator.outline_lane`).
"""
import collections
import hashlib

import numpy as np
import shapely

import GtGenerator
from GtGenerator import lane_graph, road_graph

VERSION = "1"
HALF = 50.0           # m: the window of the lane frame
STEP = 0.5            # m: the spacing of the points of a lane graph (the road code counts on it)
MIN_LEN = 2.0         # m: a fragment cut at both ends and shorter than this is dropped (the lane GT's value)
MIN_PIECE = 0.01      # m: shorter pieces of a cut line are dropped
ROI_BORDER = 1.0      # m: a start / end this close to the border of the labelled area is only where the labels stop
MIN_STRETCH = 2.0     # m: a shorter stretch inside (or outside) an intersection does not cut a line
CONNECTOR_SHARE = 0.5 # a part (from one split / merge to the next) this much inside an intersection is a connector as a whole
MAX_GAP = 1.5         # m: connected points farther apart than this are not one place: the connection is not used
MAX_JUMP = 20.0       # m: two neighbouring points of a line farther apart than this are reported (lines mixed up?)
SIGNATURE = "h5autogt-" + VERSION


def usable(lines, connections):
    """-> (the connections whose two points exist and lie together, {what is wrong with the rest of the frame: how often}). ValueError when the frame has
    lines and none of them has a point: that is another layout, not an empty road"""
    if lines and not any(len(p) for p in lines.values()):
        raise ValueError(f"none of the {len(lines)} lines of a frame has points in 'keypoints': is the file laid out as H5AutoGt/README.md says?")
    good, wrong = [], collections.Counter()
    for a, b in connections:
        if not all(line in lines and 0 <= k < len(lines[line]) for line, k in (a, b)):
            wrong["connections to a point that does not exist"] += 1
        elif np.linalg.norm(lines[a[0]][a[1]] - lines[b[0]][b[1]]) > MAX_GAP:
            wrong[f"connections of points more than {MAX_GAP:g} m apart"] += 1
        else:
            good.append((a, b))
    for p in lines.values():
        wrong["lines without points"] += len(p) == 0
        wrong[f"lines with a jump of more than {MAX_JUMP:g} m"] += bool(len(p) > 1 and np.linalg.norm(np.diff(p, axis=0), axis=1).max() > MAX_JUMP)
    return good, dict(+wrong)                                 # (+ drops the zeros)


def cut_lines(lines, connections):
    """the lines of a frame cut at their connected points -> [(line, first point, points (m, 2), successor numbers)]. A part is followed by every part
    that starts at the place where it ends"""
    parent = {}

    def find(key):                    # union-find over (line, point): connected points are one node
        while parent.setdefault(key, key) != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    for a, b in connections:
        parent[find(a)] = find(b)
    lines_at = {}                     # node -> the lines that meet there
    for key in list(parent):
        lines_at.setdefault(find(key), set()).add(key[0])
    kept, empty = [], []             # (line, first, last) of the parts
    for line, points in sorted(lines.items()):
        n = len(points)
        cuts = [0] + [k for k in range(1, n - 1) if (line, k) in parent and len(lines_at[find((line, k))]) > 1] + [n - 1]
        for a, b in zip(cuts[:-1], cuts[1:]):
            long = b > a and np.linalg.norm(np.diff(points[a:b + 1], axis=0), axis=1).sum() > MIN_PIECE
            (kept if long else empty).append((line, a, b))
    for line, a, b in empty:          # a part without length is dropped, and its two ends are one place (two lines join the same spot)
        if b > a >= 0:
            parent[find((line, a))] = find((line, b))
    starting_at = {}
    for n, (line, a, _) in enumerate(kept):
        starting_at.setdefault(find((line, a)), []).append(n)
    return [(line, a, lines[line][a:b + 1], [m for m in starting_at.get(find((line, b)), []) if m != n]) for n, (line, a, b) in enumerate(kept)]


def resample(p):
    """the polyline (n, 2) with points evenly every STEP metres (or a little less), its two ends kept: how densely the file has its points does not matter"""
    if len(p) < 2:
        return p
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) >= 1e-3]]
    if len(p) < 2:
        return p
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = np.linspace(0.0, along[-1], int(np.ceil(along[-1] / STEP - 1e-9)) + 1)
    return np.c_[np.interp(at, along, p[:, 0]), np.interp(at, along, p[:, 1])]


class _Map:
    """what `lane_graph.build_map_graph` asks a nuScenes map: lanes, lane connectors, their points and successors, and the intersection polygons"""

    def __init__(self, points, successors, connectors, polygons):
        self.lane = [{"token": t} for t in points if t not in connectors]
        self.lane_connector = [{"token": t} for t in points if t in connectors]
        self.road_segment = [{"polygon_token": k, "is_intersection": True} for k in range(len(polygons))]
        self.connectivity = {t: {"outgoing": successors[t], "incoming": []} for t in points}
        self._points, self._polygons = points, polygons

    def discretize_lanes(self, tokens, step):
        return {t: self._points[t] for t in tokens}

    def extract_polygon(self, number):
        return self._polygons[number]


def _token(line, first, stretch=0):
    """the id of a stretch: 8 hex characters (its id in the graph, as a map piece's) followed by where it comes from: "<hex>-<line>-<first point>", and
    ".<k>" for the k-th stretch of a part that an intersection cuts"""
    origin = f"{line}-{first}" + (f".{stretch}" if stretch else "")
    return f"{hashlib.sha1(origin.encode()).hexdigest()[:8]}-{origin}"


def stretches(p, polygons):
    """a part of a line as [(points, inside an intersection)]: the whole part inside when CONNECTOR_SHARE of it is (the guessed outlines are tight, the ends
    of a turn lane stick out of them); else cut where it goes into or out of one of the polygons, two neighbours sharing the point where they meet"""
    inside = np.zeros(len(p), bool)
    for polygon in polygons:
        inside |= shapely.contains_xy(polygon, p[:, 0], p[:, 1])
    if inside.mean() >= CONNECTOR_SHARE:
        return [(p, True)]
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    while True:
        starts = np.r_[0, np.flatnonzero(inside[1:] != inside[:-1]) + 1]
        ends = np.r_[starts[1:], len(p) - 1]                  # a stretch runs to the first point of the next one
        length = along[ends] - along[starts]
        if len(starts) == 1 or length.min() >= MIN_STRETCH:
            return [(p[a:b + 1], bool(inside[a])) for a, b in zip(starts, ends)]
        k = int(length.argmin())                              # the shortest stretch joins its neighbours
        stop = starts[k + 1] if k + 1 < len(starts) else len(p)
        inside[starts[k]:stop] = not inside[starts[k]]


def _map_graph(parts, points, polygons):
    """the map graph of the parts of the lines (`points`: {part number: its points}); a stretch inside one of the polygons is a connector, the rest lanes"""
    cut = {n: stretches(p, polygons) for n, p in points.items()}
    names = {n: [_token(parts[n][0], parts[n][1], k) for k in range(len(cut[n]))] for n in points}
    pts, successors, connectors = {}, {}, set()
    for n in points:
        for k, (p, inside) in enumerate(cut[n]):
            token = names[n][k]
            pts[token] = p
            successors[token] = [names[n][k + 1]] if k + 1 < len(cut[n]) else [names[m][0] for m in parts[n][3] if m in points]
            if inside:
                connectors.add(token)
    if len(connectors) == len(pts):
        connectors = set()                                    # a connector joins lanes: a frame without any lane has none (the road graph needs one)
    return lane_graph.build_map_graph(_Map(pts, successors, connectors, polygons), step=STEP, stop_rule="none")


def _window(mg, rg=None):
    """the map graph cut to the window, as the lane GT of a keyframe (the car is the origin and looks forward already: no pose)"""
    graph = lane_graph.crop(mg, np.eye(4), half=HALF, min_len=MIN_LEN, frame="lane", rg=rg)
    for piece in graph["pieces"]:
        del piece["src"]                                      # as the lane GT: an inner index of the crop
    graph.setdefault("roads", [])
    graph.update(lines={name: [] for name in GtGenerator.PIXEL_LINES}, areas={"road": [], "intersection": []})
    return graph


def _intersections(parts, points):
    """the intersections guessed from the bare lines, as polygons in the coordinates of the parts (x forward, y left)"""
    areas = GtGenerator.outline_lane(_window(_map_graph(parts, points, [])))["areas"]["intersection"]
    return [shapely.Polygon(np.asarray(a["exterior"], float)[:, ::-1] * [1.0, -1.0]).buffer(0) for a in areas]


def _in_lane_frame(roi, y_left):
    """the labelled area (x_min, x_max, y_min, y_max of the file) as (x0, x1, y0, y1) of the lane frame"""
    x_min, x_max, y_min, y_max = roi
    return (-y_max, -y_min, x_min, x_max) if y_left else (y_min, y_max, x_min, x_max)


def _mark_labelled_border(graph, area):
    """a start / end at the border of the labelled area is where the labels stop, not where a lane does: it becomes a window event, the part is open there"""
    by_id = {p["id"]: p for p in graph["pieces"]}
    x0, x1, y0, y1 = area
    for e in graph["events"]:
        if e["type"] not in ("start", "end"):
            continue
        x, y = e["pos"]
        if min(x - x0, x1 - x, y - y0, y1 - y) >= ROI_BORDER:
            continue
        start = e["type"] == "start"
        by_id[(e["out"] if start else e["in"])[0]]["start_open" if start else "end_open"] = True
        e.update(type="window", io="in" if start else "out")


def lane_graph_of(lines, connections, roi=None, *, y, sample=""):
    """the lane graph of one frame.  lines: {line index: (n, 2) x forward, y sideways}; connections: [((line, point), (line, point))]; roi: (x_min, x_max,
    y_min, y_max) or None; y: "right" or "left", the side the file's +y points to (a wrong value mirrors the graph)"""
    if y not in ("right", "left"):
        raise ValueError(f'y must be "right" or "left", not {y!r}')
    sign = 1.0 if y == "left" else -1.0                       # to x forward, y left, the ego frame that `crop` takes
    connections, wrong = usable(lines, connections)
    parts = cut_lines(lines, connections)
    points = {n: resample(part[2] * [1.0, sign]) for n, part in enumerate(parts)}
    points = {n: p for n, p in points.items() if len(p) >= 2}
    mg = _map_graph(parts, points, _intersections(parts, points))
    graph = _window(mg, road_graph.build_road_graph(mg) if mg["pieces"] else None)      # (it cannot take a frame without any lane)
    labelled = None if roi is None else _in_lane_frame(roi, y == "left")
    if labelled:
        _mark_labelled_border(graph, labelled)
    graph.update(location="", sample=sample, signature=SIGNATURE)
    # for a training: `labelled` (x0, x1, y0, y1 of the lane frame, None: not said) is all the file says anything about; `unlabelled` is what it never has
    graph["params"].update(step=STEP, source="h5", y=y, labelled=labelled, unlabelled=["lines", "road", "tier", "vis"], skipped=wrong, intersections="outline")
    out = GtGenerator.outline_lane(graph)
    del out["intersections_from"]                             # with it `GtGenerator.load_outline_lane` refuses the graph; without, it makes the same again
    out["signature"] = SIGNATURE
    return out
