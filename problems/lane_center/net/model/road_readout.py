"""The road head's read-out: its pixel maps and tracker -> the delivered road-level graph of every frame.

    graphs = decode(head, maps, feat)                 # one dict per frame: pts (n, 2) m, a node every 0.5 m, edges (e, 2) directed, lines [control points]
    graphs = decode(head, maps, feat, DECODE)

STEPS (the named rule steps of the road output, DESIGN.md R1): SEEDS at the maxima of the entry heat above `seed` (with `car`, first one under the car where
the maps show a line there); each seed traced step by step while the tracker says it goes on above `on`, a branch opened above `branch` at most every `cool`
steps; with `cover`, a SECOND PASS traces from road cells no trace covers within `covered` m (walked back against their direction to where they start); the
traces JOINED into one graph, a trace that runs onto an earlier one within `radius` merging into it (branches share their points up to the fork), with `loop`
also a trace that comes back onto its own way. Each trace is a Catmull-Rom spline through its control points. DECODE is for the road level, LANE_DECODE for a
head trained on the lane graph.
Self-test: python -P -m lane_center.net.model.road_readout
"""
import itertools

import numpy as np
import torch
from scipy.spatial import cKDTree

from lane_center.net.model import road as RD
from lane_center.net.prep import road_targets as RT

# the decode: named thresholds and radii, chosen on TRAIN (every 80th frame, one value after the other, f1 + path_f + turns_found of road_eval) for the road
# head trained on the champion E441.curves_s0 with the road GT r2 (2026-12-01)
DECODE = dict(seed=0.2, on=0.5, branch=0.25, cool=1, radius=0.9, cover=True, steps=45, seeds=40, traces=64, covered=2.5, loop=False, car=False, part=None, bridge=0.0, stub=0.0)
# the lane graph: neighbouring lanes are about 3 m apart, so a trace covers less around it; lanes can run in circles; the car's own lane comes first; forks and
# merges are placed where the two lanes are `part` m apart (`join`). `part` and REACH chosen on TRAIN (200 frames, the problem's graph scorer against the lane
# pieces; head lane_tracer_s0, 2026-12-09): junction F1 0.55 against 0.27 without; 0.05 to 0.15 m are alike. The other values are NOT tuned yet
LANE_DECODE = dict(DECODE, covered=1.5, loop=True, car=True, part=0.1, stub=12.0)
REACH = 9.0                                           # m a fork may move back, or a merge on, to where the lanes are `part` apart
NODE = 0.5                                            # m between the nodes of the delivered graph
SAME = np.cos(np.radians(40))
OWN_BACK = 20                                         # nodes (10 m): a trace that comes onto its own way this far back closes there
AHEAD = [RD.BINS // 4 + k for k in range(-2, 3)]      # the direction bins within 45 deg of straight ahead (+y)


def place(m, i, j, only=None):
    """a seed from the cell (i, j) of one frame's maps (OUT, 100, 100), numpy: its centre moved onto the line, the strongest travel direction (of the bins
    `only`) -> (x, y, heading)"""
    x, y = i + 0.5 - RT.HALF, j + 0.5 - RT.HALF
    if m[RD.ON, i, j] > -1.0:
        off = np.clip(m[RD.OFF, i, j], -1.5, 1.5)
        x, y = x + off[0], y + off[1]
    around = 1 / (1 + np.exp(-m[RD.DIR, max(i - 1, 0) : i + 2, max(j - 1, 0) : j + 2])).mean((1, 2))
    w = 0.6 / (1 + np.exp(-m[RD.DIR, i, j])) + 0.4 * around
    b = int(np.argmax(w if only is None else np.where(np.isin(np.arange(RD.BINS), only), w, -1.0)))
    near = [(b - 1) % RD.BINS, b, (b + 1) % RD.BINS]
    a = (b + (w[near[2]] - w[near[0]]) / max(w[near].sum(), 1e-6)) / RD.BINS * 2 * np.pi
    return x, y, float(a)


def seeds(maps, d=DECODE):
    """road entries of the pixel layer, per frame [(x, y, heading)]: the maxima of the entry heat, moved onto the line, the strongest travel direction; with
    `car`, before them one under the car heading forward, where one of the four cells around it shows a line"""
    heat = maps[:, RD.ENTRY : RD.ENTRY + 1].sigmoid()
    peak = (heat == torch.nn.functional.max_pool2d(heat, 5, 1, 2)) & (heat > d["seed"])
    m, h, peak = maps.cpu().numpy(), heat[:, 0].cpu().numpy(), peak[:, 0].cpu().numpy()
    out = []
    for f in range(len(m)):
        ij = np.argwhere(peak[f])
        ij = ij[np.argsort(-h[f][ij[:, 0], ij[:, 1]])][: d["seeds"]]
        found = [place(m[f], i, j) for i, j in ij]
        if d["car"]:
            mid = int(RT.HALF)
            i, j = max(((i, j) for i in (mid - 1, mid) for j in (mid - 1, mid)), key=lambda c: m[f, RD.ON, c[0], c[1]])
            if m[f, RD.ON, i, j] > 0:
                found.insert(0, place(m[f], i, j, only=AHEAD))
        out.append(found)
    return out


MIN_ROWS = 8                                          # the fewest rows a step is made for on a GPU (the next power of two above the rows it has)
ROWS = 1024                                           # the rows a stepper holds at least


class Stepper:
    """the device side of the tracker: the rows of the step before stay on the device and the next step gathers its rows from them, so that a step costs one
    copy in (which rows, their intent, frame and slot) and one copy out (the numbers the host decides on). On a GPU a step is replayed as a CUDA graph, one
    per number of rows (a power of two; the rows added are copies of row 0): the step's 100 small kernels cost 0.3 ms that way and 2.6 ms launched one by one"""

    def __init__(self, head, B, rows):
        self.head, self.B, self.rows = head, B, rows
        dev = next(head.parameters()).device
        self.dev, self.graphs, self.cache, self.pm = dev, dev.type == "cuda", {}, None
        self.pts, self.th, self.kappa = torch.zeros(rows, 3, 2, device=dev), torch.zeros(rows, device=dev), torch.zeros(rows, device=dev)
        self.mem = torch.zeros(rows, head.hidden, device=dev)
        self.inp = torch.zeros(4, rows, dtype=torch.long, device=dev)          # idx, intent, frame, slot of the rows of the next step
        self.pack = torch.zeros(rows, 8, device=dev)                           # per row: goes on, left / straight / right, new point, corrected last point
        self.version = None

    def start(self, pm, p, th):
        """the maps of the frames (`RoadHead.sampled`) and the rows to start from: points p (n, 2), headings th (n,), numpy"""
        if self.pm is None:
            self.pm = torch.zeros_like(pm)
        self.pm.copy_(pm)
        n, p, th = len(th), torch.as_tensor(p, dtype=torch.float32, device=self.dev), torch.as_tensor(th, dtype=torch.float32, device=self.dev)
        self.pts[:n] = torch.stack([p - 2 * RD.STEP * RD.unit(th), p - RD.STEP * RD.unit(th), p], 1)
        self.th[:n], self.kappa[:n], self.mem[:n] = th, 0.0, 0.0

    def _run(self, nb):
        """the step of the first nb rows of `inp`: gather their state, step, write the new state and what the host reads"""
        idx, intent, frame, slot = self.inp[0, :nb], self.inp[1, :nb], self.inp[2, :nb], self.inp[3, :nb]
        o = self.head.step(None, None, frame, self.pts[idx], self.th[idx], self.kappa[idx], self.mem[idx], intent, (slot, nb), pm=self.pm)
        self.pts[:nb] = torch.stack([o["prev"], o["last"], o["new"]], 1)
        self.th[:nb], self.kappa[:nb], self.mem[:nb] = o["th"], o["kappa"], o["mem"]
        self.pack[:nb] = torch.cat([o["on"][:, None].sigmoid(), o["branch"].sigmoid(), o["new"], o["last"]], 1)

    def _graph(self, nb):
        version = tuple(p._version for p in self.head.parameters())
        if version != self.version:                                            # the weights changed: the graphs hold their old values
            self.cache, self.version = {}, version
        if nb not in self.cache:
            keep = [t.clone() for t in (self.pts, self.th, self.kappa, self.mem)]
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._run(nb)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._run(nb)
            for t, k in zip((self.pts, self.th, self.kappa, self.mem), keep):  # the warm-up ran the step: its rows are the rows of the step before again
                t.copy_(k)
            self.cache[nb] = graph
        return self.cache[nb]

    def step(self, idx, intent, frame):
        """the next step of the rows `idx` of the step before (numpy), with their `intent` and `frame` -> (n, 8) numpy: on, branch (3), new (2), last (2)"""
        n = len(idx)
        nb = max(MIN_ROWS, 1 << (n - 1).bit_length()) if self.graphs else n
        count = np.bincount(frame, minlength=self.B)
        order = np.argsort(frame, kind="stable")
        slot = np.empty(n, np.int64)
        slot[order] = np.arange(n) - (np.cumsum(count) - count)[frame[order]]
        h = np.zeros((4, nb), np.int64)
        h[0, :n], h[1, :n], h[1, n:], h[2, :n], h[3, :n], h[3, n:] = idx, intent, 1, frame, slot, count[0] + np.arange(nb - n)     # the rows added: copies of row 0
        self.inp[:, :nb].copy_(torch.from_numpy(h))
        if self.graphs:
            self._graph(nb).replay()
        else:
            self._run(nb)
        return self.pack[:n].detach().to("cpu", copy=True).numpy()                 # a copy: the traces keep rows of it


_STEPPERS = {}


def stepper(head, B, rows):
    """the stepper of a head for batches of B frames, able to hold `rows` rows"""
    s = _STEPPERS.get((id(head), B))
    if s is None or s.rows < rows or s.head is not head:
        s = _STEPPERS[(id(head), B)] = Stepper(head, B, max(ROWS, 1 << (rows - 1).bit_length()))
    return s


@torch.no_grad()
def run_tracker(head, maps, feat, starts, d=DECODE):
    """starts per frame [(x, y, heading)] -> per frame the traces [dict(pts [control points], parent, fork, rank)]"""
    frame, p, th, traces, owner = [], [], [], [[] for _ in starts], []
    for f, s in enumerate(starts):
        for rank, (x, y, a) in enumerate(s):
            frame.append(f)
            p.append((x, y))
            th.append(a)
            traces[f].append(dict(pts=[np.array((x, y))], parent=None, fork=0, rank=rank))
            owner.append((f, len(traces[f]) - 1, -10))
    if not frame:
        return traces
    run = stepper(head, maps.shape[0], sum(max(len(s), d["traces"]) for s in starts))     # at most that many traces are alive at once
    run.start(head.sampled(maps, feat), np.array(p), np.array(th))
    idx, intent, frame = np.arange(len(frame)), np.ones(len(frame), np.int64), np.array(frame)
    for k in range(d["steps"]):
        out = run.step(idx, intent, frame)
        on, br, new, last = out[:, 0], out[:, 1:4], out[:, 4:6], out[:, 6:8]
        alive, outside = (on >= d["on"]).tolist(), (np.abs(new) >= RT.HALF).any(1).tolist()
        want = br > d["branch"]
        count, only, intent_of = want.sum(1).tolist(), want.argmax(1).tolist(), intent.tolist()
        keep, clones = [], []
        for n in range(len(owner)):
            if not alive[n]:
                continue
            f, t, forked = owner[n]
            tr = traces[f][t]
            if len(tr["pts"]) > 1 or tr["parent"] is None:
                tr["pts"][-1] = last[n]                                    # the correction of the point before
            tr["pts"].append(new[n])
            if outside[n]:
                continue
            nxt = intent_of[n]
            if count[n] >= 2 and k - forked >= d["cool"] and len(traces[f]) + count[n] - 1 <= d["traces"]:
                ways = np.flatnonzero(want[n])
                nxt = int(ways[np.argmax(br[n][ways])])
                for w in ways.tolist():
                    if w != nxt:
                        traces[f].append(dict(pts=[new[n].copy()], parent=t, fork=len(tr["pts"]) - 1, rank=tr["rank"]))
                        clones.append((n, (f, len(traces[f]) - 1, k), w))
                forked = k
            elif count[n] == 1:
                nxt = only[n]
            keep.append((n, (f, t, forked), nxt))
        rows = keep + clones
        if not rows:
            break
        idx, intent = np.array([r[0] for r in rows]), np.array([r[2] for r in rows], np.int64)
        frame = np.array([owner[r[0]][0] for r in rows])
        owner = [r[1] for r in rows]
    return traces


def spline(control):
    """the Catmull-Rom spline through the control points, about every NODE m"""
    x = np.asarray(control, float)
    if len(x) < 2:
        return x
    q = np.concatenate([2 * x[:1] - x[1:2], x, 2 * x[-1:] - x[-2:-1]])
    t = np.linspace(0, 1, int(round(RD.STEP / NODE)) + 1)[None, :-1, None]
    n = len(x) - 1
    p0, p1, p2, p3 = (q[k : k + n, None] for k in range(4))                      # every segment at once: (n, 1, 2)
    out = 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3)
    return np.concatenate([out.reshape(-1, 2), x[-1:]])


def directions(pts, edges):
    out = np.zeros_like(pts)
    if len(edges):
        e = np.asarray(edges, int)
        v = pts[e[:, 1]] - pts[e[:, 0]]
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        np.add.at(out, e[:, 0], v)
        np.add.at(out, e[:, 1], v)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def nearest_aligned(tree, heads, x, h, radius, dot=0.85):
    """per point of x (n, 2) with heading h (n, 2): the nearest node of `tree` (heading `heads`) within radius whose heading has a dot product above `dot` with
    the point's, else -1 -> (n,) indices"""
    lists = tree.query_ball_point(x, radius)
    size = np.fromiter(map(len, lists), np.int64, len(lists))
    out = np.full(len(x), -1)
    if not size.sum():
        return out
    ii = np.repeat(np.arange(len(x)), size)
    qq = np.fromiter(itertools.chain.from_iterable(lists), np.int64, int(size.sum()))
    ok = (heads[qq] * h[ii]).sum(1) > dot
    ii, qq = ii[ok], qq[ok]
    order = np.lexsort((qq, np.linalg.norm(tree.data[qq] - x[ii], axis=1), ii))     # per point: the nearest, the lower index among equals
    ii, qq = ii[order], qq[order]
    first = np.r_[True, ii[1:] != ii[:-1]] if len(ii) else np.zeros(0, bool)
    out[ii[first]] = qq[first]
    return out


def covered_by(tree, heads, x, u, radius, dot=SAME):
    """per point of x (n, 2) with direction u (n, 2): is a node of `tree` within radius whose heading has a dot product above `dot` with it?"""
    lists = tree.query_ball_point(x, radius)
    size = np.fromiter(map(len, lists), np.int64, len(lists))
    out = np.zeros(len(x), bool)
    if size.sum():
        ii = np.repeat(np.arange(len(x)), size)
        qq = np.fromiter(itertools.chain.from_iterable(lists), np.int64, int(size.sum()))
        out[ii[(heads[qq] * u[ii]).sum(1) > dot]] = True
    return out


def own_return(x, radius):
    """x (n, 2) the nodes of one trace -> (first node that lies on the trace's own way OWN_BACK or more nodes back, heading the same, the node it lies on) or
    None"""
    if len(x) <= OWN_BACK:
        return None
    h = RT.heading(x)
    for m, js in enumerate(cKDTree(x).query_ball_point(x, radius)):
        js = [j for j in js if j <= m - OWN_BACK and h[j] @ h[m] > 0.85]
        if js:
            return m, min(js, key=lambda j: np.linalg.norm(x[j] - x[m]))
    return None


def junction(x, heads, tree, H_, span, radius, part, last):
    """the spline point of a trace (x, with its headings) where it parts from, or meets, an accepted way: of the points `span` (a range of x) the last
    (`last`) or first one within `part` m of an accepted node heading the same, else the one closest to such a node -> (its index in x, that node), or None
    where none is within `radius`"""
    j = np.arange(span.start, span.stop)
    q = nearest_aligned(tree, H_, x[j], heads[j], radius)
    j, q = j[q >= 0], q[q >= 0]
    if not len(j):
        return None
    dist = np.linalg.norm(tree.data[q] - x[j], axis=1)
    close = np.flatnonzero(dist <= part)
    pick = (close[-1] if last else close[0]) if len(close) else int(np.argmin(dist))   # ties: the first, as `min` over the found points was
    return int(j[pick]), int(q[pick])


def join(traces, radius=DECODE["radius"], loop=False, part=None, bridge=0.0, stub=0.0):
    """the traces of one frame -> one graph dict(pts, edges, lines): a trace that runs onto an accepted one shares its nodes (a merge), branches share the
    part before; a loose piece under 5 m is left out. loop: a trace that comes back onto its own way ends there with an edge onto it (a circle closes).
    `radius` says whether two traces are one lane; part: where they part or meet, the fork or merge is put where they are `part` m apart, looking at most
    REACH m back from a fork or on from a merge (None: where they are `radius` apart, at a control point; lanes part slowly, so that is metres past a fork
    and before a merge). bridge / stub: a piece between two accepted ways (it forks and merges) shorter than `bridge` m, or a piece that leaves an
    accepted way and ends free (or comes from nowhere and merges) shorter than `stub` m, is left out: it adds two junctions, or one, for a few metres"""
    pts, edges, n, lines = [], [], 0, []
    P_, H_ = np.zeros((0, 2)), np.zeros((0, 2))
    node_of_fork = {}
    for i in sorted(range(len(traces)), key=lambda i: (traces[i]["rank"], i)):
        tr = traces[i]
        c = np.asarray(tr["pts"], float)
        if len(c) < 2:
            continue
        dirs = RT.heading(c)
        cover = np.full(len(c), -1)
        if len(P_):
            tree = cKDTree(P_)
            cover = nearest_aligned(tree, H_, c, dirs, radius)
        lead = 0
        while lead < len(c) and cover[lead] >= 0:
            lead += 1
        if lead >= len(c):
            continue                                                       # nothing new
        src = int(cover[lead - 1]) if lead else node_of_fork.get((tr["parent"], tr["fork"]))
        end, dst = len(c), None
        for k in range(lead + 1, len(c) - 1):
            if cover[k] >= 0 and cover[k + 1] >= 0:
                end, dst = k, int(cover[k])
                break
        own = c[lead:end]
        control = ([P_[src]] if src is not None else []) + list(own) + ([P_[dst]] if dst is not None else [])
        if len(control) < 2 or (src is None and dst is None and RT.arclength(np.asarray(control))[-1] < 5.0):
            continue
        if part is not None and len(P_) and (lead or dst is not None):
            x, per = spline(c), int(round(RD.STEP / NODE))           # the trace's own spline: `per` points from one control point to the next
            heads = RT.heading(x)
            start, stop, reach = per * lead, len(x) if dst is None else per * (end - 1) + 1, int(round(REACH / NODE))
            fork = junction(x, heads, tree, H_, range(max(start - reach, 0), start), radius, part, True) if lead else None
            if fork is not None:
                start, src = fork[0] + 1, fork[1]
            after = per * (end - 1) + 1
            merge = junction(x, heads, tree, H_, range(after, min(after + reach, len(x))), radius, part, False) if dst is not None else None
            if merge is not None:
                stop, dst = merge
            inner = x[start:stop]
        else:
            x = spline(control)
            inner = x[(1 if src is not None else 0) : (len(x) - 1 if dst is not None else len(x))]
        if len(inner) < 2:
            continue
        inner = RT.resample(inner, NODE)
        back = own_return(inner, radius) if loop else None
        if back is not None:                                       # what follows is the way it has already gone: cut, and no merge of its end
            inner, dst = inner[: back[0]], None
        if back is None and (bridge or stub) and RT.arclength(inner)[-1] < (bridge if src is not None and dst is not None else stub if (src is None) != (dst is None) else 0):
            continue                                               # a short bridge or stub: left out
        first = n
        pts.append(inner)
        edges += [(first + k, first + k + 1) for k in range(len(inner) - 1)]
        n += len(inner)
        if src is not None:
            edges.append((src, first))
        if dst is not None:
            edges.append((n - 1, dst))
        if back is not None:
            edges.append((n - 1, first + back[1]))
        P_ = np.concatenate([P_, inner])
        H_ = np.concatenate([H_, RT.heading(inner)])
        nearest = ((inner[None] - c[lead:end, None]) ** 2).sum(2).argmin(1)         # per control point of its own part: the node nearest to it
        node_of_fork.update({(i, k): first + int(m) for k, m in zip(range(lead, end), nearest)})
        lines.append(own.astype(np.float32))
    return dict(pts=P_.astype(np.float32), edges=np.array(edges, np.int32).reshape(-1, 2), lines=lines)


def cover_seeds(maps, graph, step=1.2, shortest=6.0, radius=DECODE["covered"]):
    """the second pass: a road cell with a travel direction that no trace covers within `radius` m is walked back against the direction to where it starts, to
    the window edge or onto a trace -> seeds there. maps (OUT, 100, 100) of one frame, graph: the first pass joined"""
    m = maps.cpu().numpy()
    on = 1 / (1 + np.exp(-m[RD.ON]))
    bins = 1 / (1 + np.exp(-m[RD.DIR]))
    off = np.clip(m[RD.OFF], -1.5, 1.5)
    ang = np.arange(RD.BINS) / RD.BINS * 2 * np.pi
    U = np.stack([np.cos(ang), np.sin(ang)], 1)
    have = cKDTree(graph["pts"]) if len(graph["pts"]) else None
    heads = directions(graph["pts"], graph["edges"]) if len(graph["pts"]) else None

    def covered(x, u):
        return have is not None and any(heads[q] @ u > SAME for q in have.query_ball_point(x, radius))
    peak = (bins > 0.5) & (bins >= np.roll(bins, 1, 0)) & (bins >= np.roll(bins, -1, 0)) & (on[None] > 0.5)
    k, i, j = np.nonzero(peak)
    order = np.argsort(-(bins[k, i, j] * on[i, j]))
    if have is not None and len(order):                                   # the cells a trace covers are not looked at again: all of them at once
        k, i, j = k[order], i[order], j[order]
        around = np.stack([i + 0.5 - RT.HALF, j + 0.5 - RT.HALF], 1) + off[:, i, j].T
        order = np.flatnonzero(~covered_by(have, heads, around, U[k], radius))
        k, i, j = k[order], i[order], j[order]
        order = np.arange(len(order))
    done_x, done_u, found = np.zeros((0, 2)), np.zeros((0, 2)), []
    handled = lambda x, u: bool(((((done_x - x) ** 2).sum(1) < 4.0) & (done_u @ u > 0.8)).any())  # noqa: E731
    for q in order:
        a = ang[k[q]]
        x = np.array((i[q] + 0.5 - RT.HALF, j[q] + 0.5 - RT.HALF)) + off[:, i[q], j[q]]
        if handled(x, U[k[q]]):
            continue
        path, fresh = [(x, a)], True
        for _ in range(110):
            u = np.array((np.cos(a), np.sin(a)))
            y = x - step * u
            c = np.floor(y + RT.HALF).astype(int)
            if (c < 0).any() or (c >= 100).any() or on[c[0], c[1]] < 0.4:
                break
            w = np.where(U @ u > SAME, bins[:, c[0], c[1]], 0.0)
            if w.max() < 0.4:
                break
            v = (w**2) @ U
            a = float(np.arctan2(v[1], v[0]))
            u = np.array((np.cos(a), np.sin(a)))
            d = c + 0.5 - RT.HALF + off[:, c[0], c[1]] - y
            y = y + 0.6 * (d - (d @ u) * u)
            if handled(y, u):
                fresh = False                                              # an earlier seed already runs through here
                break
            x = y
            path.append((x, a))
            if covered(x, u):
                break                                                      # it starts on a trace: the new one branches off there
        done_x = np.concatenate([done_x, np.array([p[0] for p in path])])
        done_u = np.concatenate([done_u, np.array([(np.cos(p[1]), np.sin(p[1])) for p in path])])
        if fresh and step * len(path) >= shortest:
            found.append((float(path[-1][0][0]), float(path[-1][0][1]), float(path[-1][1])))
    return found


def decode(head, maps, feat, d=DECODE):
    """the delivered road graph of every frame of a batch (module docstring)"""
    assert sorted(d) == sorted(DECODE), f"decode {sorted(d)}: {sorted(DECODE)}"
    first = run_tracker(head, maps, feat, seeds(maps, d), d)
    graphs = [None] * len(first)                                          # a frame without a second pass keeps the graph of the first
    if d["cover"]:
        graphs = [join(t, d["radius"], d["loop"], d["part"], d["bridge"], d["stub"]) for t in first]
        more = [cover_seeds(maps[f], g, radius=d["covered"]) for f, g in enumerate(graphs)]
        if any(more):
            for f, second in enumerate(run_tracker(head, maps, feat, more, d)):
                n = len(first[f])
                for t in second:
                    t["parent"] = None if t["parent"] is None else t["parent"] + n
                    t["rank"] += 1000
                first[f] += second
                graphs[f] = graphs[f] if not second else None
    return [g if g is not None else join(t, d["radius"], d["loop"], d["part"], d["bridge"], d["stub"]) for g, t in zip(graphs, first)]


def _selftest():
    trace = lambda pts, parent=None, fork=0, rank=0: dict(pts=[np.array(p, float) for p in pts], parent=parent, fork=fork, rank=rank)  # noqa: E731
    up = trace([(0, y) for y in range(-48, 13, 3)])                       # goes on past the fork at its point 16, (0, 0)
    turn = trace([(0, 0), (1.5, 2.6), (3.7, 4.6), (6.5, 6.0), (9.5, 6.5)], parent=0, fork=16, rank=0)
    again = trace([(8.0, -30.0), (5.0, -27.0), (2.0, -24.0), (0.2, -21.0), (0.0, -18.0), (0.0, -15.0)], rank=1)      # joins the first from the right
    g = join([up, turn, again])
    out = np.bincount(g["edges"][:, 0], minlength=len(g["pts"]))
    into = np.bincount(g["edges"][:, 1], minlength=len(g["pts"]))
    assert (out >= 2).sum() == 1 and (into >= 2).sum() == 1 and len(g["lines"]) == 3, (int((out >= 2).sum()), int((into >= 2).sum()))
    assert np.linalg.norm(g["pts"][np.argmax(out)] - (0, 0)) < 1.0, "the fork where the branch leaves"
    assert np.abs(np.linalg.norm(np.diff(g["pts"][:20], axis=0), axis=1) - NODE).max() < 0.05
    assert not len(join([trace([(0, 0), (0, 3)])])["pts"]), "a loose piece under 5 m is left out"
    # with `part` the fork and the merge of a lane that leaves slowly lie where it is that far off, not metres on, where it is `radius` off
    main, y = trace([(0, y) for y in range(-48, 49, 3)]), np.arange(-30.0, 31.0, 3.0)
    bulge = trace(list(np.stack([np.clip((18 - np.abs(y)) * 0.2, 0, 2.4), y], 1)), rank=1)   # leaves at y = -18, 0.2 m sideways per m, back at y = 18
    for part, off in ((None, 0.9), (0.3, 0.3)):
        g = join([main, bulge], part=part)
        out, into = (np.bincount(g["edges"][:, k], minlength=len(g["pts"])) for k in (0, 1))
        fork, merge = g["pts"][out >= 2], g["pts"][into >= 2]
        assert len(fork) == 1 and len(merge) == 1, (part, fork, merge)
        lo, hi = (-15.5, -12.5) if part is None else (-18.0, -15.0)
        assert lo <= fork[0][1] <= hi and -hi <= merge[0][1] <= -lo, (part, fork, merge)
    # a piece between two accepted ways shorter than `bridge` (it forks and merges), a piece that leaves one and ends free shorter than `stub`: left out
    forks = lambda g: int((np.bincount(g["edges"][:, 0], minlength=len(g["pts"])) >= 2).sum())  # noqa: E731
    assert forks(join([main, bulge], part=0.3, bridge=1.0)) == 1 and forks(join([main, bulge], part=0.3, bridge=100.0)) == 0
    assert forks(join([up, turn], stub=1.0)) == 1 and forks(join([up, turn], stub=100.0)) == 0 and forks(join([up, turn], bridge=100.0)) == 1
    # two traces of one lane 0.5 m beside each other that then part: the fork moves at most REACH back, never to their start
    side = trace(list(np.stack([0.5 + np.clip(y, 0, None) * 0.3, y], 1)), rank=1)
    g = join([main, side], part=0.1)
    fork = g["pts"][np.bincount(g["edges"][:, 0], minlength=len(g["pts"])) >= 2]
    assert len(fork) == 1 and -REACH <= fork[0][1] <= 3.0, fork
    # the second pass: a straight road north in ideal maps, no trace -> one seed at its start, heading north
    m = torch.full((RD.OUT, 100, 100), -8.0)
    m[RD.OFF] = 0.0
    m[RD.OFF.start, 50, :] = -0.5
    m[RD.ON, 50, :] = 8.0
    m[RD.DIR.start + 4, 50, :] = 8.0
    found = cover_seeds(m, dict(pts=np.zeros((0, 2)), edges=np.zeros((0, 2), int)))
    assert len(found) == 1 and found[0][1] < -45 and abs(found[0][2] - np.pi / 2) < 0.05, found
    head = RD.RoadHead((4.0,), width=16, hidden=24, pyramid_width=8).eval()
    out = decode(head, m[None], torch.zeros(1, 16, 100, 100))
    assert len(out) == 1 and set(out[0]) == {"pts", "edges", "lines"}
    # the car's seed: the same road runs under the car; no entry heat, so it is the only seed, and only when asked for
    assert seeds(m[None]) == [[]] and sorted(LANE_DECODE) == sorted(DECODE)
    (x, y, a), = seeds(m[None], LANE_DECODE)[0]
    assert abs(x) < 1e-3 and abs(y) <= 0.5 and abs(a - np.pi / 2) < 0.05, (x, y, a)
    assert len(decode(head, m[None], torch.zeros(1, 16, 100, 100), LANE_DECODE)) == 1
    # the stepper: a frame in a batch of two gets the traces it gets alone (rows of another frame change nothing; the rows are numbered within their frame)
    start = [[(0.0, -40.0, np.pi / 2), (3.5, -40.0, np.pi / 2), (-3.5, -40.0, np.pi / 2)]]
    one = run_tracker(head, m[None], torch.zeros(1, 16, 100, 100), start, LANE_DECODE)[0]
    two = run_tracker(head, torch.stack([m, m]), torch.zeros(2, 16, 100, 100), start * 2, LANE_DECODE)
    alike = lambda a, b: len(a) == len(b) and all(np.allclose(np.array(s["pts"]), np.array(t["pts"]), atol=1e-5) for s, t in zip(a, b))  # noqa: E731
    assert len(one) == 3 and max(len(t["pts"]) for t in one) > 3 and alike(one, two[0]) and alike(one, two[1]), [len(t["pts"]) for t in one]
    # a circle of 50 m traced for 1.3 rounds closes on itself instead of being laid down twice
    angle = np.arange(0, 1.3 * 2 * np.pi, RD.STEP / 8.0)
    round_ = trace(list(8.0 * np.stack([np.cos(angle), np.sin(angle)], 1)))
    open_, closed = join([round_]), join([round_], loop=True)
    assert len(open_["pts"]) > 120 and len(closed["pts"]) < 110 and len(closed["edges"]) == len(closed["pts"]), (len(open_["pts"]), len(closed["pts"]))
    assert np.bincount(closed["edges"][:, 0], minlength=len(closed["pts"])).min() == 1, "every node of the circle leads on"
    print("road_readout selftest ok")


if __name__ == "__main__":
    _selftest()
