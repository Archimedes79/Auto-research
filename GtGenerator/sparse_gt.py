"""The sparse map GT: the node and link table of a lane graph, the sparse counterpart of the pixel maps (`pixel_map.py`), derived from a stored lane graph (`lane_gt.py`).

    import GtGenerator
    nt = GtGenerator.sparse_map(graph)              # dict, see below; deterministic, about 20 ms a keyframe
    nt = GtGenerator.load_sparse_map(token)         # the same from the stored lane graph of a keyframe
    maps = GtGenerator.sparse_grid_maps(nt)         # the 50 x 50 maps of a node head made from the table
    curves = GtGenerator.sparse_link_curves(nt)     # the Hermite curve of every link (the oracle of what nodes + links can say)

The rules (the card of E273, section 3.3), all by LOCATION, no matching, on a lattice of square cells over the window |x|, |y| <= 50 m of the lane frame (cell size
`res`, default 2 m: 50 x 50 cells; row = x, column = y, cell (i, j) has its centre at -50 + res (i + 0.5)):
  node of a cell      per piece and cell the point nearest to the cell centre; event points win their cell; at most one node per cell
  suppression         points of connector segments inside an intersection give no node (unless a painted divider lies within `marker_dist`, default 0: never);
                      event points (stop, exit, split, merge, start, end, window) are always nodes
  flags               stop, exit, split, merge, start, end, win_in, win_out (`SPARSE_FLAGS`; events at the same place are one node with several flags)
  piece of a node     the piece that ENDS at the event for stop / split / end / win_out, the piece that STARTS there for merge / exit / start / win_in
  links               a node to every node reached next along the points of the pieces (through suppressed points and over the joins of succ); a link longer than
                      `short` metres is a long link
  section start       the first node (smallest point index) of a piece: sstart = True (the ids change only at splits and merges, so a piece is a section)

The table `sparse_map` returns: nodes (M): cell (M, 2) int, pos (M, 2), dirv (M, 2), flags (M, 8) bool, piece (M,) index into graph["pieces"], j (M,) point index in the
piece, ev (M,) bool, sstart (M,) bool, tier (M,) uint8 (1 / 2 / 3 of the node's point, 0 = the graph has no tier labels), vis (M,) bool = DEMANDED (a camera sees it, or
it lies within `NEAR_BLIND` m of the ego and no box hides it; True without labels); links: src (L,), dst (L,) node indices, long (L,) bool, dist (L,) metres, path (L,)
lists of global point ids; points: pts (P, 2), tan (P, 2), pid (P,), pj (P,), supp (P,) bool, off (n pieces + 1), ptier (P,), pvis (P,), gid (M,) global point id of each
node; stats. `sparse_grid_maps` makes from it: exists (n, n), flags (8, n, n), offset (2, n, n) metres from the cell centre, dirv (2, n, n), sstart (n, n), piece
(n, n) int (-1 = none), uout / uin (n, n): the node starts / ends a long link. `sparse_link_curves` gives the Hermite curve of every link (handles chord / 3; long links:
two handle scales fitted to the GT path between the nodes, `sparse_link_scales`).

The sparse map is DERIVED from the lane graph and not stored. It is part of what the lane problem's scorer computes at scoring time, so its code is part of the evaluator
of that problem: `SPARSE_VERSION` names it, `signature()` is "<lane signature>-s<SPARSE_VERSION>", and a change of its output bumps the version (the selftest pins a
digest of its made-up cases to the version: sparse_gt_selftest.py). A graph of another frame or window (the rig bev_fusion) is refused.

    python -m GtGenerator selftest --only sparse_gt
"""
import numpy as np
from scipy.spatial import cKDTree

SPARSE_VERSION = "1"
SPARSE_FLAGS = ("stop", "exit", "split", "merge", "start", "end", "win_in", "win_out")
_FI = {f: i for i, f in enumerate(SPARSE_FLAGS)}
NEAR_BLIND = 8.0          # the cameras do not see the ground within about 5 m of the car; a point this close to the ego that no box hides counts as demanded (E276)
_STARTERS = ("merge", "exit", "start", "win_in")                   # the piece STARTS at the event
HALF = 50.0               # the window of the lane frame


def _lattice(res):
    """(n, res): the cells per side of the window for a cell size; ValueError for a size that does not divide the window"""
    n = 2 * HALF / res
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"cell size {res} m does not divide the {2 * HALF} m window")
    return int(round(n)), float(res)


def _check_window(graph):
    half = graph.get("half")
    if graph.get("frame", "lane") != "lane" or (half is not None and float(half) != HALF):
        raise ValueError(f"the sparse map is made for the lane frame and the window |x|, |y| <= {HALF:g} m (the rig lane_center), not for frame "
                         f"{graph.get('frame')!r} with half {half}")


def _cell_of(xy, n, res):
    return np.clip(np.floor((np.asarray(xy, float) + HALF) / res).astype(int), 0, n - 1)


def _centre_of(cell, res):
    return -HALF + (np.asarray(cell, float) + 0.5) * res


def _tangents(p):
    """unit travel tangents (central differences); the same rule as the centre points of `pixel_map.py`, kept here so that the sparse map has no file but its own"""
    if len(p) < 2:
        return np.tile([0.0, 1.0], (len(p), 1))
    d = np.gradient(p, axis=0)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def _groups(events, tol=0.3):
    """events at the same place (a stop is also a split, an exit a merge, ...) -> one group each"""
    groups = []
    for e in events:
        pos = np.asarray(e["pos"], float)
        gr = next((g for g in groups if np.linalg.norm(g["pos"] - pos) < tol), None)
        if gr is None:
            gr = dict(pos=pos, types=set(), ins=[], outs=[], on=None)
            groups.append(gr)
        t = e["type"]
        if t == "window":
            gr["types"].add("win_in" if e.get("io") == "in" else "win_out")
        elif t == "cross":
            gr["types"].update(("split", "merge"))
        else:
            gr["types"].add(t)
        for k in e.get("in", []):
            if k not in gr["ins"]:
                gr["ins"].append(k)
        for k in e.get("out", []):
            if k not in gr["outs"]:
                gr["outs"].append(k)
        if e.get("on") is not None:
            gr["on"] = e["on"]
    return groups


def build(graph, res=2.0, marker_dist=0.0, short=8.0):
    """the node and link table of a lane graph (module docstring) on a lattice of cell size `res` m; links longer than `short` m are long. ValueError for a graph of
    another frame or window than the Spurmitte rig's, or a cell size that does not divide the window"""
    _check_window(graph)
    n, res = _lattice(res)
    g = graph
    pieces = g["pieces"]
    idx = {p["id"]: i for i, p in enumerate(pieces)}
    off = np.zeros(len(pieces) + 1, int)
    for i, p in enumerate(pieces):
        off[i + 1] = off[i] + len(p["pts"])
    P = off[-1]
    pts = np.zeros((P, 2))
    tan = np.zeros((P, 2))
    pid = np.zeros(P, int)
    pj = np.zeros(P, int)
    supp = np.zeros(P, bool)
    div = None
    if marker_dist > 0:
        lines = [l["pts"] for k in ("lane_divider", "road_divider") for l in g["lines"].get(k, []) if len(l["pts"])]
        div = cKDTree(np.concatenate(lines)) if lines else None
    ptier, pvis, pocc = np.zeros(P, np.uint8), np.ones(P, bool), np.zeros(P, bool)             # tier labels of the points (0 / True / False when the graph has none)
    for i, p in enumerate(pieces):
        q = np.asarray(p["pts"], float)
        a, b = off[i], off[i + 1]
        pts[a:b], tan[a:b], pid[a:b], pj[a:b] = q, _tangents(q), i, np.arange(len(q))
        if "tier" in p:
            ptier[a:b], pvis[a:b] = p["tier"], p["vis"]
            if "occ" in p:
                pocc[a:b] = p["occ"]
        for s in p["segments"]:
            if s["kind"] == "connector" and s["in_intersection"]:
                supp[a + s["i0"]: a + s["i1"] + 1] = True
        if div is not None and supp[a:b].any():
            near = div.query(q)[0] <= marker_dist
            supp[a:b] &= ~near
    # `vis` of the targets and of the scorer = DEMANDED: seen by a camera, or inside the blind zone right at the car (within NEAR_BLIND m of the ego, no camera sees the
    # ground there) unless a box hides it: the own lane at the car is not "unseen", the car stands on it
    pvis = pvis | ((np.linalg.norm(pts, axis=1) <= NEAR_BLIND) & ~pocc)
    # successors of every point: the next point of the piece; the last point -> the first point of every succ part
    succ = [[] for _ in range(P)]
    for i, p in enumerate(pieces):
        for k in range(off[i], off[i + 1] - 1):
            succ[k].append(k + 1)
        for q in p["succ"]:
            if q in idx:
                succ[off[i + 1] - 1].append(off[idx[q]])
    # event nodes
    nodes = {}            # gid -> dict
    cell_event = {}
    n_ev_merged = 0
    for gr in _groups(g["events"]):
        types = gr["types"]
        cand = (gr["outs"] or ([gr["on"]] if gr["on"] else [])) if types & set(_STARTERS) else (gr["ins"] or ([gr["on"]] if gr["on"] else []))
        cand = [c for c in cand if c in idx]
        if not cand:
            continue
        pi = idx[cand[0]]
        a, b = off[pi], off[pi + 1]
        gid = a + int(np.argmin(np.linalg.norm(pts[a:b] - gr["pos"], axis=1)))
        c = tuple(_cell_of(gr["pos"], n, res))
        if c in cell_event:                                         # two event places in one cell: one node, the flags add up
            nodes[cell_event[c]]["flags"] |= set(types)
            n_ev_merged += 1
            continue
        cell_event[c] = gid
        nodes[gid] = dict(flags=set(types), pos=gr["pos"].copy(), ev=True)
    # normal nodes: per piece and cell the free point nearest to the cell centre
    best = {}
    for i in range(len(pieces)):
        a, b = off[i], off[i + 1]
        cells = _cell_of(pts[a:b], n, res)
        for k in range(b - a):
            gid = a + k
            if supp[gid] or gid in nodes:
                continue
            c = (int(cells[k][0]), int(cells[k][1]))
            d = float(np.linalg.norm(pts[gid] - _centre_of(c, res)))
            key = (i, c)
            if key not in best or d < best[key][0]:
                best[key] = (d, gid)
    per_cell = {}
    for (i, c), (d, gid) in best.items():
        if c in cell_event:
            continue
        if c not in per_cell or d < per_cell[c][0]:
            per_cell[c] = (d, gid)
    n_cand = len(best)
    for c, (d, gid) in per_cell.items():
        nodes[gid] = dict(flags=set(), pos=pts[gid].copy(), ev=False)
    n_dropped = n_cand - len(per_cell) - sum(1 for (i, c) in best if c in cell_event)
    gids = sorted(nodes)
    M = len(gids)
    node_of = {gid: m for m, gid in enumerate(gids)}
    cell = _cell_of(np.array([nodes[gd]["pos"] for gd in gids]), n, res) if M else np.zeros((0, 2), int)
    flags = np.zeros((M, len(SPARSE_FLAGS)), bool)
    for m, gd in enumerate(gids):
        for f in nodes[gd]["flags"]:
            flags[m, _FI[f]] = True
    piece = pid[gids] if M else np.zeros(0, int)
    j = pj[gids] if M else np.zeros(0, int)
    sstart = np.zeros(M, bool)
    first = {}
    for m in range(M):
        if piece[m] not in first or j[m] < j[first[piece[m]]]:
            first[piece[m]] = m
    for m in first.values():
        sstart[m] = True
    # links by contraction: from every node along the points until the next node
    src, dst, paths = [], [], []
    for m, gd in enumerate(gids):
        parent = {gd: None}
        queue = list(succ[gd])
        for s in queue:
            parent.setdefault(s, gd)
        head = 0
        while head < len(queue):
            s = queue[head]
            head += 1
            if s in node_of and s != gd:
                path = [s]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                src.append(m)
                dst.append(node_of[s])
                paths.append(np.array(path[::-1]))
                continue
            for t in succ[s]:
                if t not in parent:
                    parent[t] = s
                    queue.append(t)
    src, dst = np.array(src, int), np.array(dst, int)
    pos = np.array([nodes[gd]["pos"] for gd in gids]) if M else np.zeros((0, 2))
    dist = np.linalg.norm(pos[src] - pos[dst], axis=1) if len(src) else np.zeros(0)
    return dict(cell=cell, pos=pos, dirv=tan[gids] if M else np.zeros((0, 2)), flags=flags, piece=piece, j=j, ev=np.array([nodes[gd]["ev"] for gd in gids], bool), sstart=sstart,
                tier=ptier[gids] if M else np.zeros(0, np.uint8), vis=pvis[gids] if M else np.zeros(0, bool), ptier=ptier, pvis=pvis,
                src=src, dst=dst, long=dist > short, dist=dist, path=paths, pts=pts, tan=tan, pid=pid, pj=pj, supp=supp, off=off, gid=np.array(gids, int),
                stats=dict(nodes=M, events=int(sum(nodes[gd]["ev"] for gd in gids)), dropped=int(n_dropped), cand=int(n_cand), ev_merged=n_ev_merged, links=len(src),
                           long=int((dist > short).sum())))


def grid_maps(table, n=50, res=2.0):
    """the maps of a node head from a node table: exists (n, n), flags (8, n, n), offset (2, n, n) metres from the cell centre, dirv (2, n, n), sstart (n, n), piece (n, n)
    int (-1 = none), uout / uin (n, n): the node starts / ends a long link. `n` and `res` are those of the table's lattice"""
    t = dict(exists=np.zeros((n, n), np.float32), flags=np.zeros((len(SPARSE_FLAGS), n, n), np.float32), offset=np.zeros((2, n, n), np.float32),
             dirv=np.zeros((2, n, n), np.float32), sstart=np.zeros((n, n), np.float32), piece=-np.ones((n, n), np.int32), uout=np.zeros((n, n), np.float32),
             uin=np.zeros((n, n), np.float32))
    for m in range(len(table["pos"])):
        i, j = table["cell"][m]
        t["exists"][i, j] = 1
        t["flags"][:, i, j] = table["flags"][m]
        t["offset"][:, i, j] = table["pos"][m] - _centre_of((i, j), res)
        t["dirv"][:, i, j] = table["dirv"][m]
        t["sstart"][i, j] = table["sstart"][m]
        t["piece"][i, j] = table["piece"][m]
    for a, b, lg in zip(table["src"], table["dst"], table["long"]):
        if lg:
            t["uout"][tuple(table["cell"][a])] = 1
            t["uin"][tuple(table["cell"][b])] = 1
    return t


def hermite(p0, h0, p1, h1, a=1 / 3, b=1 / 3, step=0.5):
    """the cubic Hermite curve from p0 (unit direction h0) to p1 (unit direction h1), the handles a and b times the chord long, a point every `step` m (at least 3)"""
    c = float(np.linalg.norm(p1 - p0))
    n = max(int(c / step) + 2, 3)
    s = np.linspace(0, 1, n)[:, None]
    q1, q2 = p0 + a * c * h0, p1 - b * c * h1
    return (1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * q1 + 3 * (1 - s) * s ** 2 * q2 + s ** 3 * p1


def link_scales(table, scales=(0.1, 0.25, 0.4, 0.55, 0.7, 0.85)):
    """the two Hermite handle scales (a, b) of every LONG link, fitted to the true path between its two nodes (grid search): (L, 2), NaN for the short links. This is what
    the learned scales of a link head are trained towards"""
    out = np.full((len(table["src"]), 2), np.nan)
    for l, (a, b, lg, path) in enumerate(zip(table["src"], table["dst"], table["long"], table["path"])):
        if not lg:
            continue
        p0, h0, p1, h1 = table["pos"][a], table["dirv"][a], table["pos"][b], table["dirv"][b]
        tgt = table["pts"][path]
        tt = cKDTree(tgt)
        best = 1e9
        for sa in scales:
            for sb in scales:
                cur = hermite(p0, h0, p1, h1, sa, sb)
                m = tt.query(cur)[0].mean() + 0.2 * cKDTree(cur).query(tgt)[0].mean()
                if m < best:
                    best, out[l] = m, (sa, sb)
    return out


def link_curves(table, fit_long=True, fit=None):
    """the Hermite curve of every link -> list of (K, 2) arrays; long links: the handle scales are the fitted ones (`fit` = `link_scales(table)`, computed here if not given), the
    oracle of what the learned scales can reach"""
    if fit is None and fit_long:
        fit = link_scales(table)
    out = []
    for l, (a, b, lg) in enumerate(zip(table["src"], table["dst"], table["long"])):
        p0, h0, p1, h1 = table["pos"][a], table["dirv"][a], table["pos"][b], table["dirv"][b]
        if lg and fit is not None and not np.isnan(fit[l, 0]):
            out.append(hermite(p0, h0, p1, h1, fit[l, 0], fit[l, 1]))
        else:
            out.append(hermite(p0, h0, p1, h1))
    return out


def signature(rig="lane_center"):
    """"<lane signature>-s<SPARSE_VERSION>": what a record that carries sparse-map GT names (nothing is stored below this name). The table is made for the rig lane_center
    only: ValueError for another"""
    from . import lane_gt
    if rig != "lane_center":
        raise ValueError(f"the sparse map is made for the rig lane_center, not {rig!r}")
    return f"{lane_gt.signature(rig=rig)}-s{SPARSE_VERSION}"


def load(token, rig="lane_center", data=None, **options):
    """the sparse map of the stored lane graph of a keyframe (`build` with the same options; `data` = another store root, as `load_lane`). FileNotFoundError names the
    command that makes the lane GT"""
    from . import gt_api
    signature(rig)                                                  # the rig is checked before a file is read
    return build(gt_api.load_lane(token, rig=rig, data=data), **options)
