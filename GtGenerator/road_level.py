"""The road-level GT: one directed line per carriageway and one curve per way through a crossing, derived from a stored lane graph (`lane_gt.py`).

    from GtGenerator import road_level
    r = road_level.build(lane_graph)           # dict, see below; deterministic, about 0.1 s a keyframe
    road_level.generate(rig="lane_center")     # every stored lane graph of the rig -> <store root>/road/<road signature>/<token>.pkl.gz
    r = road_level.load(token)                 # the stored one

A keyframe's road level (frame and window of its lane graph; `sample`, `frame`, `half`, `location` are copied from it):
    roads    list of (n, 2) float32: the lines of the roads, a point about every 1 m, in travel order. One direction of travel each: two directions of a
             street are two roads
    conn     (k, 2) int16: road a leads on to road b
    curves   list of k (m, 2) float32: the way of connection k, from the last point of road a to the first point of road b (two points where they meet)
    signature   the road signature: "<lane signature>-r<ROAD_VERSION>"

HOW IT IS DERIVED. A lane point is ROAD when it lies on a lane segment outside every intersection area, MOVE otherwise (connectors, crossings); straight
movements beside road lanes of the same way and very short stretches are counted with what surrounds them. A way that no road leads into, or that leads
to no road (a leg that is all intersection, a way that begins or ends beyond the window), gets a road of its own at that end: its straight run, else all
of it. ROAD points side by side that drive the same way (a carriageway, gaps up to ABREAST) are moved to its middle and united into one line, which
forks and merges where its lanes part and join. MOVE points are never united point by point: per pair (road that ends, road that begins) the lane
paths between them become ONE curve (their mean, led out of the first road and into the second without a step; of paths more than APART apart, the way
most of them take). So a road forks at the way into a crossing, two turning lanes into the same road are one way, and every way through a crossing
joins two roads. Where a connection runs on along a road it could take, the fork lies where the two part instead. A very short road is dissolved into
the connections around it, which join only the ways a lane path leads through.

NOT IN IT: lanes, their number or width, which lane leads where, traffic rules. A road line is the middle between the outermost lanes of its carriageway,
not a surveyed centre line.

The product is derived and not part of the lane signature: ROAD_VERSION names it, beside the signature of the lane GT it was made from. Bump it when
`build` gives other output (the selftest pins a digest of its made-up cases to the version: road_level_selftest.py). A store records the hash of this
file and is not resumed by other code.
"""
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import time

import numpy as np

ROAD_VERSION = "2"
C10, C20, C25 = np.cos(np.radians(10)), np.cos(np.radians(20)), np.cos(np.radians(25))
ABREAST = 6.0        # m: lanes of one carriageway are at most this far apart
UNITE = 3.0          # m: lane points moved to their carriageway's middle are united when this close sideways
ATTACH = 12.0        # m: ways that leave (reach) a road within this distance of each other leave from one place
APART = 6.0          # m: two lane paths between the same two roads that differ more than this are two connections
BESIDE = 4.0         # m: a connection that stays this close to a way over another road repeats it
SHARED = 10.0        # m: a connection that runs this far along a road it could take forks from that road where the two part
SHARED_BY = 0.3      # m: ... and "along" is this close (further apart the way has begun to turn off, and a fork there would bend it)
ISLAND = 8.0         # m: a shorter piece of lane between two movements belongs to them
STUB = 2.0           # m: a shorter road is dissolved into its connections
LEG = 3.0            # m: a straight run at a way's open end this long is a road, the way into it a movement
EVEN = 80            # rounds of evening out the sideways offsets along the lanes
EDGE = 1.5           # m: a lane point this close to the window's side is at the edge


# ------------------------------------------------------------------------------------------------------------------------------ lines
def _heading(x):
    h = np.gradient(x, axis=0)
    return h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9)


def _arclength(x):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]


def _length(x):
    return float(_arclength(x)[-1]) if len(x) > 1 else 0.0


def _resample(x, n):
    s = _arclength(x)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, x[:, 0]), np.interp(t, s, x[:, 1])], 1)


def _every(x, step=1.0):
    return _resample(x, max(int(round(_arclength(x)[-1] / step)), 1) + 1) if len(x) >= 2 else x


def _distinct(x, apart=1e-3):
    """without points that repeat the one before (the two ends stay)"""
    keep = np.r_[True, np.linalg.norm(np.diff(x, axis=0), axis=1) > apart]
    return x[keep] if keep.sum() >= 2 else x[[0, -1]]


def _fair(x, lam=30.0):
    """penalised third differences; two points at both ends stay"""
    n = len(x)
    if n < 6:
        return x
    d = np.diff(np.eye(n), 3, axis=0)
    a = lam * d.T @ d + np.eye(n)
    free, held = np.arange(2, n - 2), np.array([0, 1, n - 2, n - 1])
    out = x.copy()
    out[free] = np.linalg.solve(a[np.ix_(free, free)], x[free] - a[np.ix_(free, held)] @ x[held])
    return out


def _union(n, pairs):
    """-> find(i): the number of the set of i after uniting the pairs"""
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in pairs:
        parent[find(i)] = find(j)
    return find, parent


# ------------------------------------------------------------------------------------------------------------------------------ lane points
def _lane_points(g):
    """the lane graph as points about every 1 m -> dict(p, h (n, 2), road (n,) bool, nxt, prv [[i]], edges [(i, j)], window)"""
    import shapely
    from scipy.spatial import cKDTree

    half = float(g["half"])
    window = tuple(g.get("window") or (-half, half, -half, half))
    areas = [shapely.Polygon(a["exterior"], a["holes"]) for a in g["areas"]["intersection"]]
    ps, hs, rs, first, last, edges = [], [], [], {}, {}, []
    n = 0
    for pc in g["pieces"]:
        x = np.asarray(pc["pts"], float)
        if len(x) < 2:
            continue
        flag = np.zeros(len(x), bool)
        for s in pc["segments"]:
            if s["kind"] == "lane":
                flag[s["i0"] : s["i1"] + 1] = True
        for area in areas:
            flag &= ~shapely.contains_xy(area, x[:, 0], x[:, 1])
        take = np.unique(np.r_[np.arange(0, len(x), 2), len(x) - 1])
        if len(take) > 2 and np.linalg.norm(x[take[-1]] - x[take[-2]]) < 0.3:
            take = np.delete(take, -2)
        ps.append(x[take])
        hs.append(_heading(x)[take])
        rs.append(flag[take])
        first[pc["id"]], last[pc["id"]] = n, n + len(take) - 1
        edges += [(n + i, n + i + 1) for i in range(len(take) - 1)]
        n += len(take)
    for pc in g["pieces"]:
        edges += [(last[pc["id"]], first[s]) for s in pc["succ"] if pc["id"] in last and s in first]
    if not n:
        return None
    nxt, prv = [[] for _ in range(n)], [[] for _ in range(n)]
    for i, j in edges:
        nxt[i].append(j)
        prv[j].append(i)
    p, road, h = np.concatenate(ps), np.concatenate(rs), np.concatenate(hs)
    at_edge = ((p[:, 0] < window[0] + EDGE) | (p[:, 0] > window[1] - EDGE) | (p[:, 1] < window[2] + EDGE) | (p[:, 1] > window[3] - EDGE))
    # a straight stretch of movement beside road lanes of the same way (a connector or a crossing's edge beside a plain lane) is that road
    straight = np.ones(n, bool)
    for i in np.nonzero(~road)[0]:
        for near in (nxt, prv):
            k = i
            for _ in range(5):
                if not near[k]:
                    break
                k = max(near[k], key=lambda j: h[j] @ h[k])
            straight[i] &= bool(h[k] @ h[i] > C10)
    for _ in range(3):
        idx, cand = np.nonzero(road)[0], np.nonzero(~road & straight)[0]
        if not len(idx) or not len(cand):
            break
        tree = cKDTree(p[idx])
        new = []
        for i, js in zip(cand, tree.query_ball_point(p[cand], ABREAST)):
            j = idx[js]
            d = p[j] - p[i]
            if ((np.abs(d @ h[i]) < 0.75) & (h[j] @ h[i] > C10) & (np.linalg.norm(d, axis=1) > 1.5)).any():
                new.append(i)
        if not new:
            break
        road[new] = True
    # a short piece of lane with movements on both sides (between two connectors), or a sliver of it at the window edge, is part of the movement
    find, _ = _union(n, [(i, j) for i, j in edges if road[i] and road[j]])
    length, before, after, edge = {}, set(), set(), set()
    for i in np.nonzero(road)[0]:
        c = find(i)
        length[c] = length.get(c, 0.0) + sum(np.linalg.norm(p[j] - p[i]) for j in nxt[i] if road[j])
        if any(not road[j] for j in prv[i]):
            before.add(c)
        if any(not road[j] for j in nxt[i]):
            after.add(c)
        if at_edge[i]:
            edge.add(c)
    island = {c for c in length if length[c] < ISLAND and ((c in before and c in after and c not in edge) or (c in edge and (c in before or c in after)))}
    road = np.array([bool(road[i]) and find(i) not in island for i in range(n)])
    # and the other way round: a short end of a movement at the window edge, with road on its one side, is that road
    find, _ = _union(n, [(i, j) for i, j in edges if not road[i] and not road[j]])
    length, sides, edge = {}, {}, set()
    for i in np.nonzero(~road)[0]:
        c = find(i)
        length[c] = length.get(c, 0.0) + sum(np.linalg.norm(p[j] - p[i]) for j in nxt[i])
        sides.setdefault(c, set()).update(["before"] * any(road[j] for j in prv[i]) + ["after"] * any(road[j] for j in nxt[i]))
        if at_edge[i] and (not nxt[i] or not prv[i]):
            edge.add(c)
    stubs = {c for c in edge if length[c] < ISLAND and len(sides[c]) == 1}
    road = np.array([bool(road[i]) or find(i) in stubs for i in range(n)])
    own = _own_roads(p, road, straight, nxt, prv)
    return dict(p=p, h=h, road=road | own, own=own, nxt=nxt, prv=prv, edges=edges, at_edge=at_edge, window=window)


def _own_roads(p, road, straight, nxt, prv):
    """a movement leads from a road to a road. A way that no road leads into, or that leads to no road (a leg that is all intersection, a way that
    begins or ends in the middle of nowhere), needs a road at that end: its straight run from the open end, where that is at least LEG m long, and if
    that leaves a way open still, all of it. So a way through a crossing is a connection, and every such leg is drawn once, forking and merging like
    every road"""
    def open_ways(r):
        return ~r & ~(_reached(r, prv, nxt) & _reached(r, nxt, prv))
    first = open_ways(road)
    own = np.zeros(len(road), bool)
    for ends, onward in ((nxt, prv), (prv, nxt)):                           # back from where a way ends, on from where it begins
        for end in np.nonzero(first & straight)[0]:
            if ends[end]:
                continue
            run, length, stack = set(), 0.0, [(0.0, end)]
            while stack:
                gone, i = stack.pop()
                if i not in run:
                    run.add(i)
                    length = max(length, gone)
                    stack += [(gone + float(np.linalg.norm(p[j] - p[i])), j) for j in onward[i] if first[j] and straight[j]]
            if length >= LEG:
                own[list(run)] = True
    return own | open_ways(road | own)


def _reached(road, behind, onward):
    """the MOVE points that are connected to a ROAD point over MOVE points: begun where a point of `behind` is road, walked along `onward`
    (behind = prv, onward = nxt: a road leads into them; behind = nxt, onward = prv: they lead on to a road)"""
    got = np.zeros(len(road), bool)
    stack = [i for i in np.nonzero(~road)[0] if any(road[j] for j in behind[i])]
    while stack:
        i = stack.pop()
        if not got[i]:
            got[i] = True
            stack += [j for j in onward[i] if not road[j] and not got[j]]
    return got


# ------------------------------------------------------------------------------------------------------------------------------ carriageway lines
def _middles(lp):
    """per ROAD point the offset to the middle of the lanes beside it that drive the same way (+ left), evened out along the lanes; and the
    carriageway (a number) of every ROAD point"""
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    p, h, road, own = lp["p"], lp["h"], lp["road"], lp["own"]
    n = len(p)
    idx = np.nonzero(road)[0]
    mid = np.zeros(n)
    find, parent = _union(n, [(i, j) for i, j in lp["edges"] if road[i] and road[j]])
    if len(idx):
        # a lane cut by the window goes on beyond it (straight on, 8 m): else the lanes of a slanted road stop one after the other at the edge and
        # the last one alone would be its own middle
        xs, xh, who_is = [p[idx]], [h[idx]], [idx]
        for i in idx:
            if lp["at_edge"][i] and (not lp["nxt"][i] or not lp["prv"][i]):
                s = np.arange(1.0, 9.0)[:, None] * (1.0 if not lp["nxt"][i] else -1.0)
                xs.append(p[i] + s * h[i])
                xh.append(np.repeat(h[i][None], len(s), 0))
                who_is.append(np.full(len(s), i))
        xs, xh, who_is = np.concatenate(xs), np.concatenate(xh), np.concatenate(who_is)
        tree = cKDTree(xs)
        for i, js in zip(idx, tree.query_ball_point(p[idx], 18.0)):
            js = np.asarray(js)
            d = xs[js] - p[i]
            near = (np.abs(d @ h[i]) < 0.75) & (xh[js] @ h[i] > C25) & (own[who_is[js]] == own[i])   # a lane road ignores the ways of their own
            lat = d[near] @ np.array([-h[i, 1], h[i, 0]])
            who = who_is[js[near]]
            lo = hi = 0.0
            for q in np.argsort(lat):
                if lat[q] >= 0:                                              # 0: a lane that lies exactly on this one
                    if lat[q] - hi > ABREAST:
                        break
                    hi = lat[q]
                    parent[find(who[q])] = find(i)
            for q in np.argsort(-lat):
                if lat[q] < 0:
                    if lo - lat[q] > ABREAST:
                        break
                    lo = lat[q]
                    parent[find(who[q])] = find(i)
            mid[i] = 0.5 * (lo + hi)
        e = np.array([(i, j) for i, j in lp["edges"] if road[i] and road[j]], int).reshape(-1, 2)
        if len(e):
            a = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
            a = a + a.T
            deg = np.asarray(a.sum(1)).ravel()
            for _ in range(EVEN):
                mid = np.where(deg > 0, 0.5 * mid + 0.5 * (a @ mid) / np.maximum(deg, 1), mid)
    way = np.array([find(i) if road[i] else -1 for i in range(n)])
    return mid, way


def _unite(lp, mid, way):
    """the ROAD points moved to the middle and united -> node positions, headings, links, ROAD point -> node (-1 else)"""
    p, h, road = lp["p"], lp["h"], lp["road"]
    n = len(p)
    q = p + mid[:, None] * np.stack([-h[:, 1], h[:, 0]], 1)
    nxt = [[j for j in lp["nxt"][i] if road[j]] for i in range(n)]
    indeg = np.array([sum(road[i] for i in lp["prv"][j]) for j in range(n)])
    chains, seen = [], np.zeros(n, bool)
    for s in sorted(np.nonzero(road)[0], key=lambda i: (indeg[i] == 1, i)):
        c, i = [], s
        while not seen[i]:
            seen[i] = True
            c.append(i)
            free = [j for j in nxt[i] if not seen[j]]
            if not free:
                break
            i = max(free, key=lambda j: h[j] @ h[i])
        if c:
            chains.append(c)
    chains.sort(key=len, reverse=True)
    pos, head, ways, mine, cells, out = [], [], [], np.full(n, -1), {}, []
    for c in chains:
        before = len(pos)                                                   # a chain unites only with the chains before it
        prev = -1
        for i in c:
            key = tuple(np.floor(q[i] / 4.0).astype(int))
            best = None
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for r in cells.get((key[0] + dx, key[1] + dy), ()):
                        if r >= before or ways[r] != way[i] or head[r] @ h[i] < C20:
                            continue
                        v = pos[r] - q[i]
                        lon, lat = abs(v @ h[i]), abs(v[0] * h[i, 1] - v[1] * h[i, 0])
                        if lon <= 0.9 and lat <= UNITE:
                            cost = lat + 0.3 * lon - (1.0 if prev >= 0 and r in out[prev] else 0.0)
                            if best is None or cost < best[0]:
                                best = (cost, r)
            if best is None:
                r = len(pos)
                pos.append(q[i])
                head.append(h[i])
                ways.append(way[i])
                out.append(set())
                cells.setdefault(key, []).append(r)
            else:
                r = best[1]
            mine[i] = r
            if prev >= 0 and prev != r:
                out[prev].add(r)
            prev = r
    pos, head = np.array(pos).reshape(-1, 2), np.array(head).reshape(-1, 2)
    links = set()
    for i, j in lp["edges"]:
        if road[i] and road[j] and mine[i] != mine[j] and (pos[mine[j]] - pos[mine[i]]) @ (head[mine[i]] + head[mine[j]]) > -1.0:
            links.add((int(mine[i]), int(mine[j])))
    ahead = lambda i, j: float((pos[j] - pos[i]) @ (head[i] + head[j]))  # noqa: E731
    links = {(i, j) for i, j in links if (j, i) not in links or (ahead(i, j), -i) > (ahead(j, i), -j)}    # of two links between a pair: the one ahead
    return pos, head, links, mine


def _without_shortcuts(pos, links):
    """a link that two or three others already make is dropped (the longest first)"""
    n = len(pos)
    out = [set() for _ in range(n)]
    for i, j in links:
        out[i].add(j)
    for i in range(n):
        for j in sorted(out[i], key=lambda j: (-np.linalg.norm(pos[j] - pos[i]), j)):
            others = out[i] - {j}
            two = set().union(*[out[k] - {i} for k in others]) if others else set()                    # a way back through i is no way
            three = set().union(*[out[k] - {i} for k in two - {i}]) if two else set()
            if j in two or j in three:
                out[i].discard(j)
    return {(i, j) for i in range(n) for j in out[i]}


def _without_tails(pos, links):
    """where two lanes of a carriageway stop a metre apart the line seems to fork into two short ends: the shorter end that runs along the other
    one goes (the same for two short beginnings) -> (links, {node that went: the node of the line that stays beside it})"""
    gone = {}
    for turn in (False, True):                                              # ends, then (the links turned round) beginnings
        links = {(j, i) for i, j in links} if turn else links
        out = [[] for _ in range(len(pos))]
        into = [0] * len(pos)
        for i, j in sorted(links):
            out[i].append(j)
            into[j] += 1

        def follow(i, j):
            way, length = [j], float(np.linalg.norm(pos[j] - pos[i]))
            while len(out[j]) == 1 and into[j] == 1 and length < 60.0:
                length += float(np.linalg.norm(pos[out[j][0]] - pos[j]))
                j = out[j][0]
                way.append(j)
            return way, length, not out[j] and into[j] == 1
        for i in range(len(pos)):
            if len(out[i]) < 2:
                continue
            ways = sorted((follow(i, j) for j in out[i]), key=lambda w: w[1])
            for k, (way, length, dead) in enumerate(ways[:-1]):
                if not dead or length >= ISLAND:
                    continue
                other = pos[[i] + ways[-1][0]]
                d = other[-1] - other[-2]
                other = np.concatenate([other, other[-1] + np.arange(1, 9)[:, None] * d / max(np.linalg.norm(d), 1e-9)])
                if all(np.linalg.norm(other - pos[q], axis=1).min() <= UNITE for q in way):
                    links = links - {(a, b) for a, b in links if b in way or a in way}
                    stays = [i] + ways[-1][0]
                    for q in way:
                        gone[q] = stays[int(np.argmin(np.linalg.norm(pos[stays] - pos[q], axis=1)))]
        links = {(j, i) for i, j in links} if turn else links
    return links, gone


def _smooth(pos, links, lam=600.0):
    """all node positions at once: close to where they were, small third differences along every directed path"""
    from scipy.sparse import csr_matrix, identity
    from scipy.sparse.linalg import spsolve

    n = len(pos)
    out = [[] for _ in range(n)]
    for i, j in sorted(links):
        out[i].append(j)
    cols = [(a, b, c, d) for a in range(n) for b in out[a] for c in out[b] for d in out[c]]
    if not cols:
        return pos
    r = len(cols)
    d = csr_matrix((np.tile([-1.0, 3.0, -3.0, 1.0], r), (np.repeat(np.arange(r), 4), np.array(cols).ravel())), shape=(r, n))
    deg = np.asarray(np.abs(d).sign().sum(0)).ravel()
    w = lam * 4.0 / np.maximum(np.asarray(np.abs(d).sign() @ deg).ravel() / 4.0, 4.0)
    a = (identity(n) + d.T @ csr_matrix((w, (range(r), range(r))), shape=(r, r)) @ d).tocsc()
    return np.stack([spsolve(a, pos[:, 0]), spsolve(a, pos[:, 1])], 1)


def _chains(n, links):
    """maximal chains without a fork or a merge inside -> [[node]], node -> (chain, place)"""
    out, inn = [[] for _ in range(n)], [[] for _ in range(n)]
    for i, j in sorted(links):
        out[i].append(j)
        inn[j].append(i)
    through = {i: out[i][0] for i in range(n) if len(out[i]) == 1 and len(inn[out[i][0]]) == 1}
    follows = set(through.values())
    chains, at, done = [], {}, set()
    for s in sorted(range(n), key=lambda i: (i in follows, i)):
        if s in done:
            continue
        c, i = [s], s
        done.add(s)
        while i in through and through[i] not in done:
            i = through[i]
            c.append(i)
            done.add(i)
        for k, node in enumerate(c):
            at[node] = (len(chains), k)
        chains.append(c)
    return chains, at


# ------------------------------------------------------------------------------------------------------------------------------ movements
def _movements(lp, limit=400):
    """every lane path from a ROAD point through MOVE points to a ROAD point: [(from, [MOVE points], to)]"""
    road, nxt = lp["road"], lp["nxt"]
    out = []
    for i, j in [(i, j) for i in np.nonzero(road)[0] for j in nxt[i] if not road[j]]:
        stack, found = [[j]], 0
        while stack and found < limit:
            path = stack.pop()
            k = path[-1]
            for m in nxt[k]:
                if road[m]:
                    out.append((i, path, m))
                    found += 1
                elif m not in path:
                    stack.append(path + [m])
    return out


def _attach(chain_pos, marks, from_end):
    """places on a road where ways leave (from_end) or arrive: places within ATTACH m of each other share one, the one where the first lane turns off
    (the last lane has come in), so that no lane is already turning where its connection starts (ends) -> {place: shared place}"""
    s = _arclength(chain_pos)
    marks = sorted(set(marks), reverse=from_end)
    out, group = {}, []
    for k in marks + [None]:
        if group and (k is None or abs(s[k] - s[group[0]]) > ATTACH):
            for j in group:
                out[j] = group[-1]
            group = []
        if k is not None:
            group.append(k)
    return out


def _led(path, a, b, n, turn=8.0):
    """the curve of a lane path (m, 2) from a = (point, direction) to b = (point, direction): the stretch of the lane between the places beside the two,
    moved sideways so that it starts at the one and ends at the other (the step fading from end to end), its first and last `turn` m turned into the
    two directions. a or b None: that end stays the lane's own"""
    x = _every(path, 0.5)
    i = 0 if a is None else int(np.argmin(np.linalg.norm(x - a[0], axis=1)))
    j = len(x) - 1 if b is None else i + int(np.argmin(np.linalg.norm(x[i:] - b[0], axis=1)))
    if j - i < 1:                                                           # the lane has no stretch between them: the straight way
        start, end = x[i] if a is None else a[0], x[j] if b is None else b[0]
        return start + np.linspace(0, 1, n)[:, None] * (end - start)
    own = _resample(x[i : j + 1], n)
    t = np.linspace(0, 1, n)[:, None]
    w = t * t * (3 - 2 * t)
    y = own.copy()
    if a is not None:
        y = y + (1 - w) * (a[0] - own[0])
    if b is not None:
        y = y + w * (b[0] - own[-1])
    s = _arclength(y)
    reach = max(min(turn, 0.5 * s[-1]), 1e-6)
    out = y.copy()
    for end, gone, near, sign in ((a, s, (0, 1), 1.0), (b, s[-1] - s, (-2, -1), -1.0)):
        if end is None or n < 4:
            continue
        step = y[near[1]] - y[near[0]]
        have = step / max(np.linalg.norm(step), 1e-9)
        u = np.clip(gone / reach, 0, 1)
        out += sign * (reach * u * (1 - u) ** 2)[:, None] * (end[1] - have)    # 0 at both ends of the reach, at the road the slope is its direction
    return out


def _groups(items, curve_of):
    """items whose curves differ by at most APART m everywhere stay together -> [[(item, curve)]]"""
    out = []
    for it in items:
        c = curve_of(it)
        for grp in out:
            if np.linalg.norm(grp[0][1] - c, axis=1).max() <= APART:
                grp.append((it, c))
                break
        else:
            out.append([(it, c)])
    return out


# ------------------------------------------------------------------------------------------------------------------------------ the road graph
def _road_graph(lp):
    """-> (roads [(n, 2)], {(a, b): curve or None (they meet)}, supports(a, b, within): does a lane path lead from road a to road b)"""
    p = lp["p"]
    mid, way = _middles(lp)
    pos, head, links, mine = _unite(lp, mid, way)
    links, gone = _without_tails(pos, _without_shortcuts(pos, links))
    for i in np.nonzero(mine >= 0)[0]:
        for _ in range(len(gone)):
            if int(mine[i]) not in gone:
                break
            mine[i] = gone[int(mine[i])]
    if len(pos):
        pos = _smooth(pos, links)
    chains, at = _chains(len(pos), links)
    moves = _movements(lp)
    leave, arrive = {}, {}                                                  # where movements leave and reach every chain
    for i, _, k in moves:
        if i >= 0:
            c, place = at[mine[i]]
            leave.setdefault(c, []).append(place)
        if k >= 0:
            c, place = at[mine[k]]
            arrive.setdefault(c, []).append(place)
    forks = {(i, j) for i, j in links if not (at[i][0] == at[j][0] and at[j][1] == at[i][1] + 1)}
    forks_on, joins_on = {i for i, _ in forks}, {j for _, j in forks}
    roads, of_start, of_end, conn, first_of, last_of, road_of = [], {}, {}, {}, {}, {}, {}
    for c, nodes in enumerate(chains):
        x = pos[nodes]
        lv = _attach(x, leave[c], True) if c in leave else {}
        ar = _attach(x, arrive[c], False) if c in arrive else {}
        for k in lv:                                                         # a way that arrives before a departure can take it: it leaves after that
            lv[k] = max([lv[k]] + [ar[a] for a in ar if a <= k])
        along = _arclength(x)                                                # no road shorter than STUB is cut off at either end of the chain
        early, late = np.nonzero(along >= STUB)[0], np.nonzero(along <= along[-1] - STUB)[0]
        if len(early) and len(late):
            lv = {k: max(v, int(early[0])) for k, v in lv.items()}
            ar = {k: min(v, int(late[-1])) for k, v in ar.items()}
        cuts = sorted({k + 1 for k in lv.values()} | set(ar.values()))
        bounds = [0] + [k for k in cuts if 0 < k < len(nodes)] + [len(nodes)]
        # what is left of a road past the place its last connections leave (before the place the first ones arrive), when the lanes there are inside
        # those connections and nothing else goes on: no road of its own
        if lv and max(lv) == len(nodes) - 1 and nodes[-1] not in forks_on and len(bounds) > 2 and bounds[-2] == lv[max(lv)] + 1 \
                and _length(x[bounds[-2] - 1 :]) <= ATTACH:
            bounds = bounds[:-1]
        if ar and min(ar) == 0 and nodes[0] not in joins_on and len(bounds) > 2 and bounds[1] == ar[min(ar)] and _length(x[: bounds[1] + 1]) <= ATTACH:
            bounds = bounds[1:]
        parts = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            parts.append(len(roads))
            pts = x[a:b]
            if len(pts) == 1:                                               # one node: a hand's breadth along its heading
                pts = np.stack([pts[0] - 0.1 * head[nodes[a]], pts[0] + 0.1 * head[nodes[a]]])
            roads.append(pts)
        for u, v in zip(parts[:-1], parts[1:]):
            conn[(u, v)] = None
        first_of[c], last_of[c] = parts[0], parts[-1]
        for place, node in enumerate(nodes):
            road_of[node] = parts[min(max(int(np.searchsorted(bounds, place, "right")) - 1, 0), len(parts) - 1)]
        for place, shared in lv.items():
            of_end[(c, place)] = parts[min(max(int(np.searchsorted(bounds, shared, "right")) - 1, 0), len(parts) - 1)]
        for place, shared in ar.items():
            of_start[(c, place)] = parts[min(max(int(np.searchsorted(bounds, shared, "right")) - 1, 0), len(parts) - 1)]
    for i, j in sorted(forks):                                              # the forks and merges between chains
        conn[(last_of[at[i][0]], first_of[at[j][0]])] = None
    # one connection per pair of roads
    pairs = {}
    for i, path, k in moves:
        a, b = of_end.get(at[mine[i]]), of_start.get(at[mine[k]])
        if a is not None and b is not None and a != b:
            ids = _along(lp, i, True) + [i] + path + [k] + _along(lp, k, False)
            pairs.setdefault((a, b), []).append(p[ids])

    def ends(r):
        return roads[r][-1], _heading(roads[r][-4:])[-1]

    def begins(r):
        return roads[r][0], _heading(roads[r][:4])[0]
    for (a, b), paths in sorted(pairs.items()):
        n = max(int(np.ceil(max(_arclength(_led(x, ends(a), begins(b), 64))[-1] for x in paths))) + 1, 4)
        grp = _groups(paths, lambda x: _led(x, ends(a), begins(b), n))
        # lane paths that differ by more than APART: the way most of them take (the shortest of equals) is the connection
        main = min(grp, key=lambda m: (-len(m), np.mean([_length(c) for _, c in m])))
        conn[(a, b)] = _fair(np.mean([c for _, c in main], axis=0))
    return roads, conn, _support(lp, {int(i): road_of[int(mine[i])] for i in np.nonzero(mine >= 0)[0] if int(mine[i]) in road_of})


def _support(lp, road_of_point):
    """-> supports(a, b, within): a lane path of at most `within` m leads from a lane point of road a to one of road b (True where a road has no
    lane point: nothing can be said)"""
    points = {}
    for i, r in road_of_point.items():
        points.setdefault(r, []).append(i)

    def supports(a, b, within):
        if a not in points or b not in points:
            return True
        goal, gone = set(points[b]), {i: 0.0 for i in points[a]}
        todo = list(gone)
        while todo:
            i = todo.pop()
            for j in lp["nxt"][i]:
                s = 0.0 if road_of_point.get(j) == a else gone[i] + float(np.linalg.norm(lp["p"][j] - lp["p"][i]))
                if j in goal:
                    return True
                if s <= within and s < gone.get(j, np.inf):
                    gone[j] = s
                    todo.append(j)
        return False
    return supports


def _along(lp, i, back, length=20.0):
    """the lane points before (back) or after point i, straightest on, about `length` m -> [indices] in travel order"""
    out, cur, s = [], i, 0.0
    while s < length:
        near = lp["prv"][cur] if back else lp["nxt"][cur]
        if not near:
            break
        j = max(near, key=lambda j: lp["h"][j] @ lp["h"][cur])
        s += np.linalg.norm(lp["p"][j] - lp["p"][cur])
        out.append(j)
        cur = j
    return out[::-1] if back else out


def _tidy(roads, conn, window, supports=None):
    """connections get their curves, slivers and very short roads are dissolved into the connections around them (only where a lane path leads
    through: `supports`), a fork is moved to where its ways part, repeated ways go, everything is cut to the window and renumbered
    -> (roads, conn (k, 2), curves)"""
    from scipy.spatial import cKDTree

    for key, c in list(conn.items()):
        if c is None:
            conn[key] = np.stack([roads[key[0]][-1], roads[key[1]][0]])

    def sides(s):
        return [k for k in conn if k[1] == s and k[0] != s], [k for k in conn if k[0] == s and k[1] != s]
    # a stub that only receives (only gives) connections takes over the last (first) metres they have in common
    for s in range(len(roads)):
        if _length(roads[s]) >= STUB:
            continue
        into, outof = sides(s)
        keys = into if into and not outof else outof if outof and not into else []
        take = min(6.0, 0.5 * min([_length(conn[k]) for k in keys] or [0.0]))
        if take < 1.0:
            continue
        parts, rest = [], {}
        for k in keys:
            c = _every(conn[k], 0.5)
            d = _arclength(c)
            cut = int(np.searchsorted(d, d[-1] - take)) if into else int(np.searchsorted(d, take))
            parts.append(_resample(c[cut:] if into else c[: cut + 1], 8))
            rest[k] = c[: cut + 1] if into else c[cut:]
        piece = np.mean(parts, axis=0)
        roads[s] = np.concatenate([piece, roads[s]]) if into else np.concatenate([roads[s], piece])
        for k, c in rest.items():
            mine = (c[0], _heading(c[:3])[0]) if into else (c[-1], _heading(c[-3:])[-1])
            road_end = (piece[0], _heading(piece[:3])[0]) if into else (piece[-1], _heading(piece[-3:])[-1])
            conn[k] = _led(c, mine, road_end, max(len(c) // 2, 4)) if into else _led(c, road_end, mine, max(len(c) // 2, 4))
    dead = set()
    for s in range(len(roads)):                                             # a sliver the window leaves of a lane (road and way to it < STUB)
        into, outof = sides(s)
        if _length(_inside(roads[s], window)) < 1.0 and all(_length(conn[k]) < STUB for k in into + outof) and not (into and outof):
            dead.add(s)
            for k in into + outof:
                del conn[k]
    for s in sorted(set(range(len(roads))) - dead, key=lambda r: (_length(roads[r]), r)):
        length = _length(roads[s])
        into, outof = sides(s)
        parting = into and outof and (len(into) > 1 or len(outof) > 1)      # a short road between ways that part belongs to those ways
        if length >= (ISLAND if parting else STUB):
            continue
        if not into and not outof:
            if length < 0.5:
                dead.add(s)
            continue
        if into and outof:
            for a, _ in into:
                for _, b in outof:
                    through = 1.6 * (_length(conn[(a, s)]) + length + _length(conn[(s, b)])) + 30.0
                    if a != b and (a, b) not in conn and (supports is None or supports(a, b, through)):
                        x = _distinct(_every(np.concatenate([conn[(a, s)], roads[s], conn[(s, b)]])), 0.05)
                        conn[(a, b)] = _fair(x, 120.0) if len(x) >= 6 else x
            dead.add(s)
        elif into and len(into) == 1:                                       # a stub at a road's end belongs to that road
            a = into[0][0]
            if sum(k[0] == a for k in conn) == 1:
                roads[a] = np.concatenate([roads[a], conn[(a, s)][1:], roads[s][1:]])
                dead.add(s)
        elif outof and len(outof) == 1:
            b = outof[0][1]
            if sum(k[1] == b for k in conn) == 1:
                roads[b] = np.concatenate([roads[s][:-1], conn[(s, b)][:-1], roads[b]])
                dead.add(s)
        if s in dead:
            for k in [k for k in conn if s in k]:
                del conn[k]
    _part_later(roads, conn, dead)
    # a connection that only runs beside a way over another road between the same two roads says nothing new
    for a, c in sorted(conn, key=lambda k: (-_length(conn[k]), k)):
        if (a, c) not in conn:
            continue
        mine = _every(conn[(a, c)], 0.5)
        for b in sorted(k[1] for k in conn if k[0] == a and k[1] != c and (k[1], c) in conn):
            other = _every(np.concatenate([conn[(a, b)], roads[b], conn[(b, c)]]), 0.5)
            # each of the two ways lies beside the other and the detour is about as long: a loop between a and c is no repetition
            if (_length(other) <= 1.2 * _length(mine) + 3.0 and cKDTree(other).query(mine)[0].max() <= BESIDE
                    and cKDTree(mine).query(other)[0].max() <= BESIDE):
                del conn[(a, c)]
                break
    new = {r: k for k, r in enumerate(r for r in range(len(roads)) if r not in dead)}
    out = [_every(_distinct(_inside(roads[r], window))).astype(np.float32) for r in new]
    pairs = sorted((new[a], new[b], (a, b)) for a, b in conn if a in new and b in new and new[a] != new[b])
    curves = []
    low, high = np.array(window)[[0, 2]], np.array(window)[[1, 3]]
    for a, b, k in pairs:
        c = np.concatenate([out[a][-1:], np.clip(conn[k][1:-1], low, high), out[b][:1]]) if len(conn[k]) > 2 else np.stack([out[a][-1], out[b][0]])
        curves.append(_every(_distinct(c)).astype(np.float32))
    return out, np.array([(a, b) for a, b, _ in pairs], np.int16).reshape(-1, 2), curves


def _beside_start(curve, road):
    """how far `curve` runs along `road` from their common start, the same way, within SHARED_BY m -> (point of the curve, point of the road)
    where they part, as indices into both resampled every 0.5 m, with the two lines"""
    c, r = _every(curve, 0.5), _every(road, 0.5)
    if len(c) < 2 or len(r) < 2:
        return 0, 0, c, r
    ch, rh = _heading(c), _heading(r)
    last = (0, 0)
    for i in range(len(c)):
        d = np.linalg.norm(r - c[i], axis=1)
        j = int(d.argmin())
        if d[j] > SHARED_BY or ch[i] @ rh[j] < C20:
            break
        last = (i, j)
    return last[0], last[1], c, r


def _part_later(roads, conn, dead):
    """a road leads on to a road b, and its connection to c runs along b before it leaves it: the fork is where the two part, on b (mirrored: a
    connection that joins a predecessor of c and runs along it into c). Only where nothing else gets a new way by it: b has no other way in
    (the predecessor no other way out). Changes `roads` and `conn` in place"""
    for turn in (False, True):                                              # forks, then (everything turned round) merges
        flip = (lambda x: x[::-1]) if turn else (lambda x: x)
        key = (lambda u, v: (v, u)) if turn else (lambda u, v: (u, v))
        for first in sorted(conn):
            a, c = key(*first)
            if first not in conn or a in dead or c in dead:
                continue
            onward = sorted(v for u, v in (key(*k) for k in conn) if u == a and v != c and v not in dead)
            for b in onward:
                if sum(key(*k)[1] == b for k in conn) != 1:
                    continue
                link = conn[key(a, b)]
                if _length(link) > ATTACH:                                  # b has to begin where a ends (turned round: end where a begins)
                    continue
                curve, road = flip(conn[first]), flip(roads[b])
                i, j, cc, rr = _beside_start(curve, np.concatenate([flip(link), road[1:]]))
                if len(cc) < 2:
                    continue
                at = int(np.argmin(np.linalg.norm(road - rr[j], axis=1)))
                head, tail = road[: at + 1], road[at:]
                if _arclength(cc)[i] < SHARED or _length(head) < STUB or _length(tail) < STUB:
                    continue
                new = len(roads)
                roads.append(flip(tail))
                roads[b] = flip(head)
                for k in [k for k in conn if key(*k)[0] == b]:
                    conn[key(new, key(*k)[1])] = conn.pop(k)
                conn[key(b, new)] = flip(np.stack([head[-1], tail[0]]))
                forward = _heading(head[-4:])[-1]                           # the connection goes on from the end of the head, in its direction
                ahead = np.nonzero((cc[i:] - head[-1]) @ forward > 0.5)[0]
                rest = cc[i + int(ahead[0]) :] if len(ahead) else cc[-1:]
                rest = np.concatenate([head[-1:], rest])
                if len(rest) >= 3:
                    rest = _led(rest, (head[-1], forward), None, max(int(np.ceil(_length(rest))) + 1, 4))
                conn[key(b, c)] = flip(rest)
                del conn[first]
                break


def _inside(x, window):
    """a line without what of its two ends lies outside the window (a middle between lanes can fall a little beyond the side that cuts them)"""
    y = _every(x, 0.25)
    ok = (y[:, 0] >= window[0]) & (y[:, 0] <= window[1]) & (y[:, 1] >= window[2]) & (y[:, 1] <= window[3])
    if ok.all():
        return x
    if ok.sum() < 2:
        return np.clip(x, (window[0], window[2]), (window[1], window[3]))
    first, last = int(np.argmax(ok)), len(ok) - int(np.argmax(ok[::-1]))
    return np.clip(y[first:last], (window[0], window[2]), (window[1], window[3]))


def build(g):
    """the road level of a lane graph (`lane_gt.load` / `LaneGT.graph`) -> dict (module docstring)"""
    lp = _lane_points(g)
    roads, conn, curves = [], np.zeros((0, 2), np.int16), []
    if lp is not None:
        drawn, links, supports = _road_graph(lp)
        roads, conn, curves = _tidy(drawn, links, lp["window"], supports)
    out = {k: g[k] for k in ("sample", "frame", "half", "window", "location") if k in g}
    out.update(roads=roads, conn=conn, curves=curves, road_version=ROAD_VERSION, lane_signature=g.get("signature"))
    return out


# ------------------------------------------------------------------------------------------------------------------------------ the store
def signature(rig="lane_center"):
    """"<lane signature>-r<ROAD_VERSION>": the name of the store and what a record carries"""
    from . import lane_gt
    return f"{lane_gt.signature(rig=rig)}-r{ROAD_VERSION}"


def store_dir(rig="lane_center", data=None):
    """<store root>/road/<road signature>"""
    from . import where
    return os.path.join(os.path.expanduser(data) if data else where.root(), "road", signature(rig))


def load(token, rig="lane_center", data=None):
    """the stored road level of a keyframe -> dict (module docstring) with `signature`. FileNotFoundError names the command that makes it"""
    path = os.path.join(store_dir(rig, data), token + ".pkl.gz")
    try:
        with gzip.open(path, "rb") as f:
            out = pickle.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"no road-level GT {path}: make it with `python -m GtGenerator generate-road --rig {rig}` (from the stored lane GT)") from None
    out["signature"] = signature(rig)
    return out


def held(rig="lane_center", data=None):
    """the tokens with a stored road level: a set, by file name"""
    from . import store
    return store.names(store_dir(rig, data), ".pkl.gz")


def _one(job):
    token, lane_root, rig, folder = job
    from . import lane_gt
    out = build(lane_gt.load(token, data=lane_root, rig=rig))
    tmp = os.path.join(folder, f"{token}.pkl.gz.{os.getpid()}.tmp")
    with gzip.open(tmp, "wb", compresslevel=3) as f:
        pickle.dump(out, f, protocol=4)
    os.replace(tmp, os.path.join(folder, token + ".pkl.gz"))
    return token


def code_hash():
    """10 hex chars of this file (line ends aside): what a stored road level was made by"""
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha1(f.read().replace(b"\r\n", b"\n")).hexdigest()[:10]


def _read_index(folder):
    try:
        with open(os.path.join(folder, "index.json"), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def _write_index(folder, **index):
    tmp = os.path.join(folder, f"index.json.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    os.replace(tmp, os.path.join(folder, "index.json"))


def generate(rig="lane_center", data=None, tokens=None, workers=1, force=False, verbose=True):
    """the road level of every stored lane graph of `rig` (or of `tokens`) below <data>/road; keyframes already there are kept unless `force`
    -> dict(out, signature, keyframes, made, complete). `complete`: every stored lane graph has its road level and the lane store is complete.
    ValueError for a folder that holds keyframes of other code of this module which this run would not all make again"""
    from . import lane_gt, store, where
    root = os.path.expanduser(data) if data else where.root()
    lane_root = os.path.join(root, "lane")
    lane_folder = os.path.join(lane_root, lane_gt.signature(rig=rig))
    stored = lane_gt.held(lane_folder)
    if not stored:
        raise ValueError(f"no stored lane GT of the rig {rig} below {lane_root}: make it first with `generate-lane --rig {rig}`")
    want = set(stored) if tokens is None else set(tokens)
    if want - set(stored):
        raise ValueError(f"{len(want - set(stored))} of the asked keyframes have no stored lane GT, e.g. {sorted(want - set(stored))[:3]}")
    folder = store_dir(rig, root)
    os.makedirs(folder, exist_ok=True)
    have, old, code = store.names(folder, ".pkl.gz", nonempty=True), _read_index(folder), code_hash()
    other = bool(have) and (old or {}).get("code") != code
    if other and not (force and have <= want):
        raise ValueError(f"{folder} holds {len(have)} keyframes made by other code of road_level.py (theirs {(old or {}).get('code')}, this {code}): "
                         "bump ROAD_VERSION, or make all of them again with --force")
    todo = sorted(want if force else want - have)
    jobs = [(t, lane_root, rig, folder) for t in todo]
    head = dict(rig=rig, road_version=ROAD_VERSION, lane_signature=lane_gt.signature(rig=rig))
    if jobs:                                        # an interrupted run leaves a store that says so: not complete, and while other code's keyframes
        _write_index(folder, **head, code="remaking" if other else code, keyframes=len(have), complete=False)     # remain, no code's
    t0 = time.time()
    pool = mp.get_context("spawn").Pool(workers) if workers > 1 and len(jobs) > 1 else None
    try:
        for k, _ in enumerate(pool.imap_unordered(_one, jobs, chunksize=8) if pool else map(_one, jobs)):
            if verbose and (k + 1) % 500 == 0:
                print(f"  road level: {k + 1} of {len(jobs)} keyframes, {time.time() - t0:.0f} s", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    have = store.names(folder, ".pkl.gz", nonempty=True)
    lane_index = _read_index(lane_folder)
    complete = set(stored) <= have and (lane_index is None or bool(lane_index.get("complete")))
    _write_index(folder, **head, code=code, keyframes=len(have), complete=complete)
    return dict(out=folder, signature=signature(rig), keyframes=len(have), made=len(jobs), complete=complete)
