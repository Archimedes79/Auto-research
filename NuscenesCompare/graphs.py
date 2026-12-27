"""A lane-centre graph as the suite takes it, and the same graph as the protocol's evaluator reads it.

What is handed in, per key frame: dict(lines=[...], links=[...])
  lines   polylines in metres, each drawn in the direction of travel: arrays (n, 2) or lists of [x, y] (further columns are ignored)
  links   pairs (i, j): the end of line i goes on at the start of line j. A fork is two links from one line, a merge two links into one. May be left out
A file of graphs is {sample token: such a dict}, as .json or as a pickle (`read`). An empty frame is dict(lines=[]).

What the evaluator reads (`to_graph`): a directed networkx graph, a position `pos` in metres per node, in the protocol's frame. The rules, fixed from the
protocol's code before a frame was scored, none fitted to a score:
  box       a line is cut at the protocol's patch with a vertex on the border, as its ground truth is
  vertices  those the lines have. `spacing` rewrites every piece with a vertex every so many metres: the protocol's GEO numbers count nodes, so the
            spacing of the vertices moves them (a line written every 0.2 m instead of 0.5 m loses a fifth of its GEO precision with no point wrong)
  links     a link joins the two ends into one vertex where they are at the same place (the ground truth joins lanes at a shared point), else it is an
            edge between them. A link of a line whose end, or start, was cut off by the box is dropped
  no length a line without two different points has no edge of its own: what is linked into it goes on at what it is linked to"""
import json
import pickle

import networkx as nx
import numpy as np

JOIN = 1e-3                                              # two line ends this near are one vertex (m)


def _line(points):
    try:
        a = np.asarray(points, float)
    except (TypeError, ValueError):
        raise ValueError(f"a line is points (n, 2) in metres, got {str(points)[:60]}") from None
    if a.size == 0:
        return np.zeros((0, 2))
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError(f"a line is points (n, 2), got an array of shape {a.shape}")
    if not np.isfinite(a[:, :2]).all():
        raise ValueError("a line holds a vertex that is not a finite number")
    return a[:, :2]


def _link(link):
    try:
        i, j = link
        if int(i) == i and int(j) == j:
            return int(i), int(j)
    except (TypeError, ValueError):
        pass
    raise ValueError(f"a link is a pair (i, j) of line numbers, got {str(link)[:60]}")


def entry(graph):
    """one frame's graph, checked -> (lines: [array (n, 2)], links: [(i, j)])"""
    if not isinstance(graph, dict) or "lines" not in graph:
        raise ValueError("a frame's graph is dict(lines=[polylines], links=[(i, j)]); got " + (f"a dict with {sorted(graph)}" if isinstance(graph, dict) else type(graph).__name__))
    links = graph.get("links")
    try:
        lines, links = list(graph["lines"]), list(() if links is None else links)
    except TypeError:
        raise ValueError("`lines` is a list of polylines and `links` a list of pairs") from None
    lines, links = [_line(p) for p in lines], [_link(k) for k in links]
    bad = [k for k in links if not (0 <= k[0] < len(lines) and 0 <= k[1] < len(lines))]
    if bad:
        raise ValueError(f"the link {bad[0]} names a line that is not there ({len(lines)} lines)")
    return lines, links


def read(path):
    """a file of graphs, {sample token: dict(lines, links)}: .json, or a pickle (a pickle runs code when it is read: only a file you made)"""
    if str(path).endswith(".json"):
        with open(path, encoding="utf-8") as f:
            graphs = json.load(f)
    else:
        with open(path, "rb") as f:
            try:
                graphs = pickle.load(f)
            except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, IndexError) as e:
                raise ValueError(f"{path} is neither a .json file nor a pickle that can be read here ({type(e).__name__}: {e})") from None
    if not isinstance(graphs, dict):
        raise ValueError(f"{path}: a file of graphs is a dict {{sample token: dict(lines, links)}}, got {type(graphs).__name__}")
    return graphs


def _inside(a, b, hx, hy):
    """the part of the segment a -> b inside the box as (t0, t1) along it, or None (also when it only touches the border)"""
    t0, t1 = 0.0, 1.0
    d = b - a
    for p, q in ((-d[0], a[0] + hx), (d[0], hx - a[0]), (-d[1], a[1] + hy), (d[1], hy - a[1])):
        if p == 0:
            if q < 0:
                return None
        elif p < 0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
    return (t0, t1) if t1 > t0 else None


def clip(line, hx, hy):
    """the parts of a polyline inside |x| <= hx, |y| <= hy, in its direction, with a vertex where it is cut -> [(points (n, 2), starts at the polyline's start,
    ends at its end)]; vertices that repeat the one before are left out"""
    line = np.asarray(line, float).reshape(-1, 2)
    parts, cur, from_start = [], [], False
    for k in range(len(line) - 1):
        a, b = line[k], line[k + 1]
        seg = _inside(a, b, hx, hy)
        if seg is None or seg[0] > 0:
            if len(cur) > 1:
                parts.append((np.array(cur), from_start, False))
            cur = []
        if seg is None:
            continue
        t0, t1 = seg
        if not cur:
            cur, from_start = [a if t0 == 0 else a + t0 * (b - a)], (k == 0 and t0 == 0)
        q = b if t1 == 1 else a + t1 * (b - a)
        if not np.array_equal(q, cur[-1]):
            cur.append(q)
        if t1 < 1:
            if len(cur) > 1:
                parts.append((np.array(cur), from_start, False))
            cur = []
    if len(cur) > 1:
        parts.append((np.array(cur), from_start, True))
    return parts


def resample(pts, spacing):
    """the same polyline with a vertex every `spacing` metres from its start, and its end"""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    at = np.arange(0.0, s[-1], spacing)
    at = np.r_[at[at < s[-1] - 1e-6], s[-1]]
    return np.c_[np.interp(at, s, pts[:, 0]), np.interp(at, s, pts[:, 1])]


def _past_points(lines, links):
    """the links without those of the lines that have no length: a -> point -> b becomes a -> b, so a fork behind such a line stays a fork"""
    for k, line in enumerate(lines):
        if len(line) == 0 or (line == line[0]).all():
            into, out_of = [i for i, j in links if j == k and i != k], [j for i, j in links if i == k and j != k]
            links = list(dict.fromkeys([link for link in links if k not in link] + [(i, j) for i in into for j in out_of]))    # each once: they would multiply
    return links


def to_graph(lines, links, box, place=None, spacing=None):
    """lines and links (`entry`) -> the evaluator's graph. `box`: the half sizes (x, y) of the protocol's patch; `place`: points (n, 2) of the frame the
    lines are in -> the protocol's frame (None: they are in it). The node positions are float32, like those a network's decoder writes"""
    pos, edges, first, last = [], [], {}, {}
    for i, line in enumerate(lines):
        if len(line) < 2:
            continue
        for pts, at_start, at_end in clip(line if place is None else place(line), *box):
            if spacing:
                pts = resample(pts, spacing)
            n = len(pos)
            pos += list(pts)
            edges += [(n + k, n + k + 1) for k in range(len(pts) - 1)]
            if at_start:
                first[i] = n
            if at_end:
                last[i] = n + len(pts) - 1
    same = list(range(len(pos)))                                                 # the vertex a vertex was joined into

    def root(v):
        while same[v] != v:
            same[v] = same[same[v]]
            v = same[v]
        return v
    for i, j in _past_points(lines, links):
        if i in last and j in first:
            a, b = last[i], first[j]
            if np.linalg.norm(pos[a] - pos[b]) <= JOIN:
                same[root(b)] = root(a)
            else:
                edges.append((a, b))
    keep = sorted({root(v) for v in range(len(pos))})
    number = {v: k for k, v in enumerate(keep)}
    G = nx.DiGraph()
    for v in keep:
        G.add_node(number[v], pos=np.asarray(pos[v], np.float32))
    for a, b in edges:
        a, b = number[root(a)], number[root(b)]
        if a != b:
            G.add_edge(a, b)
    return G
