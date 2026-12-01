"""The pixel maps of the lane GT: the dense rasters of a lane graph (`lane_gt.py`), made on the 0.5 / 1 / 2 m grids of the Spurmitte window.

    import GtGenerator
    t = GtGenerator.pixel_maps(graph)               # dict of numpy arrays, see below; deterministic, about 20 ms a keyframe on one core
    t = GtGenerator.load_pixel_maps(token)          # the same from the stored lane graph of a keyframe
    t = GtGenerator.pixel_maps(graph, only=("centre",), box=50.0)      # only some of the groups

Frame of every map: the lane frame of the graph (x right, y forward), window |x|, |y| <= 50 m, row = x, column = y; cell (i, j) of an n x n map of cell
size res has its centre at -n res / 2 + res (i + 0.5). The groups and their keys (`PIXEL_GROUPS`; `only` names groups):
    lines    lines_mask (3, 200, 200) float32 0.5 m: the cells a polyline passes through (a segment is cut at every grid line it crosses, each piece belongs to
             the cell of its midpoint; a cell met only in a corner or along an edge is not counted), per class of `PIXEL_LINES` (lane divider, road divider,
             boundary); lines_dist (3, 200, 200) float32: metres from the cell centre to the nearest line point (the lines sampled every 0.1 m), truncated at
             2 m; a class without lines: mask 0, dist 2
    centre   g05 (G, 2) and t05 (G, 2) float32: every point of every piece with |x|, |y| < `box` (default 48 m; pieces are sampled every 0.5 m, a join
             counts twice) and its unit travel tangent (central differences)
    events   events1 (6, 100, 100) float32 1 m: the Gaussian heat (sigma 1.5 m, peak 1; overlapping events of a channel: the maximum) of the events of
             `PIXEL_EVENTS` (split, merge, stop, exit, start, end; a cross is a split and a merge; window events are not drawn)
    areas    road2 (2, 50, 50) float32 2 m: channel 0 the road (the cell is covered >= 0.5 by the drivable polygons, 4 x 4 sub-cells), channel 1 the
             intersection (any part of the cell is covered, 1 cm counts; a polygon edge on a cell edge does not mark the neighbour). `dilate` (m) grows the
             INTERSECTION polygons, `dilate_road` the road polygons (both default 0: the GT is not dilated; the loader of the Spurmitte network grows the
             intersections by 2 m)
and `ms` (the time of the groups made, ms) and `ms_parts` (per group). Empty lists, polylines of one point and degenerate polygons give zeros (the distance:
its truncation), no error. A graph of another frame or window (the rig bev_fusion) is refused.

The pixel maps are DERIVED from the lane graph and not stored: the lane signature stays, `PIXEL_VERSION` names this product and `signature()` is
"<lane signature>-x<PIXEL_VERSION>", what a record that carries pixel maps names. Bump the version when `pixel_maps` gives other output (the selftest pins a
digest of its made-up cases to it: pixel_map_selftest.py). The sparse counterpart of these maps, the lane graph itself with nodes and links, is `load_lane`
(section 3b of AGENTS.md); the road level is `load_road`.

    python -m GtGenerator selftest --only pixel_map
"""
import time

import numpy as np
import shapely
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

PIXEL_VERSION = "1"
PIXEL_LINES = ("lane_divider", "road_divider", "boundary")
PIXEL_EVENTS = ("split", "merge", "stop", "exit", "start", "end")
PIXEL_GROUPS = ("lines", "centre", "events", "areas")
_EVENT_OF = {t: (i,) for i, t in enumerate(PIXEL_EVENTS)}
_EVENT_OF["cross"] = (0, 1)                                        # a node that is both a split and a merge
HALF = 50.0                                                         # the window of the lane frame


# ------------------------------------------------------------------------------------------------------------------------------------------ lines
def _polylines(items):
    """-> list of (n, 2) float arrays, n >= 2"""
    out = [np.asarray(it["pts"], float).reshape(-1, 2) for it in items]
    return [p for p in out if len(p) >= 2]


def _cells_on(polys, n, res):
    """bool (n, n): the cells that the polylines pass through. Exact: a segment is cut at every grid line it crosses and each piece belongs to the cell of its
    midpoint (a cell met only in a corner or along an edge of its own is not counted)"""
    u = np.concatenate([p[:-1] for p in polys]) / res + n / 2              # segment ends in cell units
    v = np.concatenate([p[1:] for p in polys]) / res + n / 2
    d = v - u
    S = len(u)
    sid, tt = [np.arange(S), np.arange(S)], [np.zeros(S), np.ones(S)]
    for ax in (0, 1):                                                      # the crossings with the grid lines k = lo .. hi of this axis
        lo = np.floor(np.minimum(u[:, ax], v[:, ax])).astype(int) + 1
        cnt = np.maximum(np.floor(np.maximum(u[:, ax], v[:, ax])).astype(int) - lo + 1, 0)
        s = np.repeat(np.arange(S), cnt)
        k = lo[s] + np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        sid.append(s)
        tt.append((k - u[s, ax]) / d[s, ax])
    sid, tt = np.concatenate(sid), np.concatenate(tt)
    o = np.lexsort((tt, sid))
    sid, tt = sid[o], tt[o]
    # consecutive crossings of one segment; zero-length pieces (a corner crossing) drop out
    ok = (sid[1:] == sid[:-1]) & (tt[1:] - tt[:-1] > 1e-9)
    s, t = sid[:-1][ok], 0.5 * (tt[1:] + tt[:-1])[ok]
    c = np.floor(u[s] + t[:, None] * d[s]).astype(int)
    c = c[((c >= 0) & (c < n)).all(1)]
    m = np.zeros((n, n), bool)
    m[c[:, 0], c[:, 1]] = True
    return m


def _samples(polys, step):
    """points every `step` m along the polylines (every vertex and every end included)"""
    a, b = np.concatenate([p[:-1] for p in polys]), np.concatenate([p[1:] for p in polys])
    k = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / step).astype(int), 1)
    s = np.repeat(np.arange(len(a)), k)
    f = (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)) / k[s]
    return np.concatenate([a[s] + f[:, None] * (b - a)[s], [p[-1] for p in polys]])


def _distance(pts, n, res, trunc):
    """(n, n) float32: distance from each cell centre to the nearest of `pts`, truncated at `trunc`. Only the cells that can hold less than trunc are queried
    (the dilated cells of the points: a centre within trunc of a point lies at most ceil(trunc / res) cells from the point's cell)"""
    c = -n * res / 2 + res * (np.arange(n) + 0.5)
    near = np.zeros((n, n), bool)
    cell = np.clip(np.floor(pts / res + n / 2).astype(int), 0, n - 1)
    near[cell[:, 0], cell[:, 1]] = True
    i, j = np.nonzero(maximum_filter(near, size=2 * int(np.ceil(trunc / res)) + 1, mode="constant"))
    d = cKDTree(pts).query(np.stack([c[i], c[j]], 1), distance_upper_bound=trunc)[0]       # inf where nothing lies within trunc
    out = np.full((n, n), trunc, np.float32)
    out[i, j] = np.minimum(d, trunc)
    return out


def _lines(g, n=200, res=0.5, trunc=2.0, step=0.1):
    """-> mask (3, n, n) float32, dist (3, n, n) float32 (classes `PIXEL_LINES`; nearest point of the polylines sampled every `step` m; a class without
    lines: mask 0, dist = trunc)"""
    mask = np.zeros((len(PIXEL_LINES), n, n), np.float32)
    dist = np.full((len(PIXEL_LINES), n, n), trunc, np.float32)
    for c, name in enumerate(PIXEL_LINES):
        polys = _polylines(g.get("lines", {}).get(name, []))
        if polys:
            mask[c] = _cells_on(polys, n, res)
            dist[c] = _distance(_samples(polys, step), n, res, trunc)
    return mask, dist


# ------------------------------------------------------------------------------------------------------------------------------------------ centre
def _tangents(p):
    if len(p) < 2:
        return np.tile([0.0, 1.0], (len(p), 1))
    d = np.gradient(p, axis=0)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def _centre(g, box=48.0):
    """-> g05 (G, 2), t05 (G, 2) float32: all points of all pieces (every 0.5 m, joins twice) with |x|, |y| < box and their unit travel tangents (central
    differences)"""
    P, T = [], []
    for p in g.get("pieces", []):
        q = np.asarray(p["pts"], float).reshape(-1, 2)
        if len(q) >= 2:
            P.append(q)
            T.append(_tangents(q))
    if not P:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    P, T = np.concatenate(P), np.concatenate(T)
    k = (np.abs(P) < box).all(1)
    return P[k].astype(np.float32), T[k].astype(np.float32)


# ------------------------------------------------------------------------------------------------------------------------------------------ events
def _events(g, n=100, res=1.0, sigma=1.5):
    """-> (6, n, n) float32 Gaussian heat maps exp(-d^2 / 2 sigma^2) of the event positions per type (overlapping events of one channel: the maximum, so the
    peak stays 1)"""
    pos = [[] for _ in PIXEL_EVENTS]
    for e in g.get("events", []):
        for c in _EVENT_OF.get(e["type"], ()):                             # window events: not in _EVENT_OF
            pos[c].append(e["pos"])
    c = -n * res / 2 + res * (np.arange(n) + 0.5)
    out = np.zeros((len(PIXEL_EVENTS), n, n), np.float32)
    for k, p in enumerate(pos):
        if p:
            p = np.asarray(p, float).reshape(-1, 2)
            d2 = ((c[:, None, None] - p[None, None, :, 0]) ** 2 + (c[None, :, None] - p[None, None, :, 1]) ** 2).min(2)
            out[k] = np.exp(-d2 / (2 * sigma ** 2))
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------ areas
def _polygons(areas, dilate):
    """shapely polygons (exterior minus holes, optionally grown by `dilate` m) of a list of GT area dicts; broken or empty ones are left out"""
    out = []
    for a in areas:
        ext = np.asarray(a["exterior"], float).reshape(-1, 2)
        if len(ext) < 3:
            continue
        poly = shapely.Polygon(ext, [h for h in (np.asarray(h, float).reshape(-1, 2) for h in a.get("holes", [])) if len(h) >= 3])
        if not poly.is_valid:
            poly = shapely.make_valid(poly)
        if dilate > 0:
            poly = poly.buffer(dilate)
        out += [q for q in shapely.get_parts(poly) if q.geom_type == "Polygon" and q.area > 0]
    return out


def _coverage(polys, n, res, ss):
    """(n, n) share of each cell that lies inside the polygons, from ss x ss sub-cell centres (shapely.contains_xy)"""
    s = -n * res / 2 + (np.arange(n * ss) + 0.5) * (res / ss)
    inside = np.zeros((n * ss, n * ss), bool)
    for p in polys:
        x0, y0, x1, y1 = p.bounds
        i0, i1, j0, j1 = np.searchsorted(s, x0), np.searchsorted(s, x1), np.searchsorted(s, y0), np.searchsorted(s, y1)
        if i1 > i0 and j1 > j0:
            shapely.prepare(p)                                              # 15 x faster than the unprepared test
            X, Y = np.meshgrid(s[i0:i1], s[j0:j1], indexing="ij")
            inside[i0:i1, j0:j1] |= shapely.contains_xy(p, X, Y)
    return inside.reshape(n, ss, n, ss).mean((1, 3))


def _touched(polys, n, res):
    """(n, n) bool: the cell shares area with a polygon (even 1 cm of it); a cell met only along an edge or in a corner does not count"""
    m = np.zeros((n, n), bool)
    for p in polys:
        lo =np.floor((np.array(p.bounds[:2]) + n * res / 2) / res).astype(int).clip(0, n - 1)
        hi = np.floor((np.array(p.bounds[2:]) + n * res / 2) / res).astype(int).clip(0, n - 1)
        i, j = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
        i, j = i.ravel(), j.ravel()
        x, y = -n * res / 2 + res * i, -n * res / 2 + res * j
        box = shapely.box(x, y, x + res, y + res)
        shapely.prepare(p)
        hit = shapely.intersects(p, box)
        hit[hit] = shapely.relate_pattern(p, box[hit], "T********")        # the interiors meet
        m[i[hit], j[hit]] = True
    return m


def _areas(g, n=50, res=2.0, dilate=0.0, ss=4, dilate_road=0.0):
    """-> (2, n, n) float32: channel 0 road (cell covered >= 0.5 by the drivable polygons, ss x ss sub-cells), channel 1 intersection (any part of the cell
    covered); `dilate` grows the INTERSECTION polygons only, `dilate_road` the road polygons"""
    a = g.get("areas", {})
    out = np.zeros((2, n, n), np.float32)
    road, inter = _polygons(a.get("road", []), dilate_road), _polygons(a.get("intersection", []), dilate)
    if road:
        out[0] = _coverage(road, n, res, ss) >= 0.5
    if inter:
        out[1] = _touched(inter, n, res)
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------ public
def build(graph, only=None, dilate=0.0, dilate_road=0.0, box=48.0):
    """the pixel maps of a lane graph (module docstring) -> dict of the keys of the groups asked for (`only`: names of `PIXEL_GROUPS`; None = all) plus `ms`
    and `ms_parts`. ValueError for a graph of another frame or window than the Spurmitte rig's, or an unknown group"""
    groups = PIXEL_GROUPS if only is None else (only,) if isinstance(only, str) else tuple(only)
    unknown = [x for x in groups if x not in PIXEL_GROUPS]
    if unknown:
        raise ValueError(f"unknown pixel-map group {unknown}: the groups are {PIXEL_GROUPS}")
    half = graph.get("half")
    if graph.get("frame", "lane") != "lane" or (half is not None and float(half) != HALF):
        raise ValueError(f"pixel maps are made for the lane frame and the window |x|, |y| <= {HALF:g} m (the rig lane_center), not for frame "
                         f"{graph.get('frame')!r} with half {half}")
    parts, out = {}, {}

    def timed(name, f, *a, **k):
        t0 = time.perf_counter()
        r = f(*a, **k)
        parts[name] = 1e3 * (time.perf_counter() - t0)
        return r

    if "lines" in groups:
        out["lines_mask"], out["lines_dist"] = timed("lines", _lines, graph)
    if "centre" in groups:
        out["g05"], out["t05"] = timed("centre", _centre, graph, box=box)
    if "events" in groups:
        out["events1"] = timed("events", _events, graph)
    if "areas" in groups:
        out["road2"] = timed("areas", _areas, graph, dilate=dilate, dilate_road=dilate_road)
    out.update(ms=sum(parts.values()), ms_parts=parts)
    return out


def signature(rig="lane_center"):
    """"<lane signature>-x<PIXEL_VERSION>": what a record that carries pixel maps names (nothing is stored below this name). The maps are made for the rig
    lane_center only: ValueError for another"""
    from . import lane_gt
    if rig != "lane_center":
        raise ValueError(f"pixel maps are made for the rig lane_center, not {rig!r}")
    return f"{lane_gt.signature(rig=rig)}-x{PIXEL_VERSION}"


def load(token, rig="lane_center", data=None, **options):
    """the pixel maps of the stored lane graph of a keyframe (`build` with the same options; `data` = another store root, as `load_lane`). FileNotFoundError
    names the command that makes the lane GT"""
    from . import gt_api
    signature(rig)                                                  # the rig is checked before a file is read
    return build(gt_api.load_lane(token, rig=rig, data=data), **options)
