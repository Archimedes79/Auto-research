"""The road head's read-out: its pixel maps and tracker -> the delivered road-level graph of every frame.

    graphs = decode(head, maps, feat)                 # one dict per frame: pts (n, 2) m, a node every 0.5 m, edges (e, 2) directed, lines [control points]
    graphs = decode(head, maps, feat, DECODE)

STEPS (the named rule steps of the road output, DESIGN.md R1): SEEDS at the maxima of the entry heat above `seed` (with `car`, first one under the car where
the maps show a line there); each seed traced step by step while the tracker says it goes on above `on`, a branch opened above `branch` at most every `cool`
steps; with `cover`, a SECOND PASS traces from road cells no trace covers within `covered` m (walked back against their direction to where they start); the
traces JOINED into one graph, a trace that runs onto an earlier one within `radius` merging into it (branches share their points up to the fork), with `loop`
also a trace that comes back onto its own way. Each trace is a Catmull-Rom spline through its control points. DECODE is for the road level, LANE_DECODE for a
head trained on the lane graph, LANE_MARKS the same with the forks and merges put on the lane head's split and merge nodes (`marks`, `token_marks`): the
traces say which lanes there are and how they run, the node head says where two of them part or meet.
Self-test: python -P -m lane_center.net.model.road_readout
"""
import itertools

import numpy as np
import torch
from scipy.spatial import cKDTree

from lane_center.net.model import qthin as QTH
from lane_center.net.model import road as RD
from lane_center.net.prep import road_targets as RT

# the decode: named thresholds and radii, chosen on TRAIN (every 80th frame, one value after the other, f1 + path_f + turns_found of road_eval) for the road
# head trained on the champion E441.curves_s0 with the road GT r2 (2026-12-01)
DECODE = dict(seed=0.2, on=0.5, branch=0.25, cool=1, radius=0.9, cover=True, steps=45, seeds=40, traces=64, covered=2.5, loop=False, car=False, part=None, bridge=0.0, stub=0.0, marks=None)
# the lane graph: neighbouring lanes are about 3 m apart, so a trace covers less around it; lanes can run in circles; the car's own lane comes first; forks and
# merges are placed where the two lanes are `part` m apart (`join`). `part` and REACH chosen on TRAIN (200 frames, the problem's graph scorer against the lane
# pieces; head lane_tracer_s0, 2026-12-09): junction F1 0.55 against 0.27 without; 0.05 to 0.15 m are alike. The other values are NOT tuned yet
LANE_DECODE = dict(DECODE, covered=1.5, loop=True, car=True, part=0.1, stub=12.0)
# the forks and merges on the lane head's nodes. A trace parts from an accepted lane metres after the true fork (two lanes that part slowly stay within `radius`
# for a long way) and meets it metres before the true merge; the node head marks the place itself (its split / merge flag). marks: thr = the flag
# probability of a mark, tol = m between a mark and the trace, reach = m a fork may move back along the trace, or a merge on, to a mark. Chosen on TRAIN
# (300 frames, the traces of E486.tracer_s0 through `join`, the problem's scorer on graph_gt_train.pkl, 2026-12-18): junction F1 0.576 without, 0.783 at
# reach 18, 0.808 at 24, 0.816 at 32 (parallel duplicates 0.006 / 0.012 / 0.016 / 0.020); topo F1 0.917 without, 0.925 at 24. `stub` and `bridge` measure a
# piece as it is without the marks (a 3 m stub that a mark 20 m back made a 20 m piece beside its lane was kept: junction F1 0.804 and duplicates 0.022
# at 24). A mark may place the junctions of several traces: with one junction a mark, or only where the trace ran on one accepted piece from the mark to
# where it leaves, the junction F1 at 24 is 0.762 / 0.765 (precision 0.71 / 0.72 against 0.80): most second forks near a marked one are the same fork.
# What that costs where the node head misses a second fork behind a marked one: the second lane is tied to the first fork and laid beside the first
# for the metres between. VAL: PLAN_lane_tracer.md
LANE_MARKS = dict(LANE_DECODE, marks=dict(thr=0.5, tol=2.5, reach=24.0))
# the same with the forks and merges on the points the tracer itself reports (a head that reads the tokens, `road.READ`): no rule reads the node head for
# them. thr = the probability of "another lane merges here"; tol and reach as LANE_MARKS, NOT tuned for this source yet
LANE_OWN = dict(LANE_DECODE, marks=dict(thr=0.5, tol=2.5, reach=24.0, source="tracer"))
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


def entry_peaks(maps, seed):
    """on the maps' device: the entry heat (B, 100, 100) and its maxima above `seed` (B, 100, 100) bool"""
    heat = maps[:, RD.ENTRY : RD.ENTRY + 1].sigmoid()
    return heat[:, 0], ((heat == torch.nn.functional.max_pool2d(heat, 5, 1, 2)) & (heat > seed))[:, 0]


def host_maps(maps, heat, peak):
    """what the host reads of a batch's maps, copied once: (the maps, the entry heat, its maxima) as numpy"""
    return maps.cpu().numpy(), heat.cpu().numpy(), peak.cpu().numpy()


def seeds(maps, d=DECODE, host=None):
    """road entries of the pixel layer, per frame [(x, y, heading)]: the maxima of the entry heat, moved onto the line, the strongest travel direction; with
    `car`, before them one under the car heading forward, where one of the four cells around it shows a line. host = `host_maps` where made already"""
    m, h, peak = host if host is not None else host_maps(maps, *entry_peaks(maps, d["seed"]))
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
        self.inp = torch.zeros(rows, 4, dtype=torch.long, device=dev)          # idx, intent, frame, slot of the rows of the next step
        self.cols = 8 if head.read is None else 11                             # a head that reads the tokens: + another lane merges here, the fork and the merge along the way (m)
        self.pack = torch.zeros(rows, self.cols, device=dev)                   # per row: goes on, left / straight / right, new point, corrected last point
        self.tok = None                                                        # the node tokens of the frames as such a head's step reads them (`RoadHead.token_cache`)
        # the host's side of the two copies of a step, in page-locked memory on a GPU (a copy from or to pageable memory took 0.1 ms of the step's 0.7)
        self.host_in, self.host_out = torch.zeros(rows, 4, dtype=torch.long), torch.zeros(rows, self.cols)
        if self.graphs:
            self.host_in, self.host_out = self.host_in.pin_memory(), self.host_out.pin_memory()
        self.h, self.o = self.host_in.numpy(), self.host_out.numpy()
        self.version = None

    def start(self, pm, p, th, tok=None):
        """the maps of the frames (`RoadHead.sampled`) and the rows to start from: points p (n, 2), headings th (n,), numpy; tok = `RoadHead.token_cache` of the
        frames for a head that reads the tokens. Both are copied into tensors of the stepper's own: a graph reads the tensors it was captured with"""
        if self.pm is None:
            self.pm = torch.zeros_like(pm)
        self.pm.copy_(pm)
        assert (tok is None) == (self.head.read is None), "the node tokens come with a head that reads them, and only with such a head"
        if tok is not None:
            if self.tok is None:
                self.tok = {k: torch.zeros_like(v) for k, v in tok.items()}
            for k, v in tok.items():
                self.tok[k].copy_(v)
        version = tuple(p._version for p in self.head.parameters())            # read here, once a run of the tracker (a step is no place for it: 100 parameters)
        if version != self.version:                                            # the weights changed: the graphs hold their old values
            self.cache, self.version = {}, version
        n, p, th = len(th), torch.as_tensor(p, dtype=torch.float32, device=self.dev), torch.as_tensor(th, dtype=torch.float32, device=self.dev)
        self.pts[:n] = torch.stack([p - 2 * RD.STEP * RD.unit(th), p - RD.STEP * RD.unit(th), p], 1)
        self.th[:n], self.kappa[:n], self.mem[:n] = th, 0.0, 0.0

    def _run(self, nb):
        """the step of the first nb rows of `inp`: gather their state, step, write the new state and what the host reads"""
        idx, intent, frame, slot = self.inp[:nb, 0], self.inp[:nb, 1], self.inp[:nb, 2], self.inp[:nb, 3]
        if self.tok is None:
            o = self.head.step(None, None, frame, self.pts[idx], self.th[idx], self.kappa[idx], self.mem[idx], intent, (slot, nb), pm=self.pm)
            more = []
        else:
            o = self.head.step(None, None, frame, self.pts[idx], self.th[idx], self.kappa[idx], self.mem[idx], intent, (slot, nb), pm=self.pm, tok=self.tok)
            more = [o["merge"][:, None].sigmoid(), o["fork_at"][:, None], o["merge_at"][:, None]]
        self.pts[:nb] = torch.stack([o["prev"], o["last"], o["new"]], 1)
        self.th[:nb], self.kappa[:nb], self.mem[:nb] = o["th"], o["kappa"], o["mem"]
        self.pack[:nb] = torch.cat([o["on"][:, None].sigmoid(), o["branch"].sigmoid(), o["new"], o["last"]] + more, 1)

    def _graph(self, nb):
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
        """the next step of the rows `idx` of the step before (numpy), with their `intent` and `frame` -> (n, 8) numpy: on, branch (3), new (2), last (2); of a
        head that reads the tokens (n, 11): + merges here (probability), the fork and the merge along the way (m from the new point)"""
        n = len(idx)
        nb = max(MIN_ROWS, 1 << (n - 1).bit_length()) if self.graphs else n
        count = np.bincount(frame, minlength=self.B)
        order = np.argsort(frame, kind="stable")
        slot = np.empty(n, np.int64)
        slot[order] = np.arange(n) - (np.cumsum(count) - count)[frame[order]]
        h = self.h[:nb]
        h[:] = 0
        h[:n, 0], h[:n, 1], h[n:, 1], h[:n, 2], h[:n, 3], h[n:, 3] = idx, intent, 1, frame, slot, count[0] + np.arange(nb - n)     # the rows added: copies of row 0
        self.inp[:nb].copy_(self.host_in[:nb], non_blocking=True)                  # (the copy out below waits for it and for the step)
        if self.graphs:
            self._graph(nb).replay()
        else:
            self._run(nb)
        self.host_out[:n].copy_(self.pack[:n])
        return self.o[:n].copy()                                                   # a copy: the traces keep rows of it


_STEPPERS = {}


def stepper(head, B, rows):
    """the stepper of a head for batches of B frames, able to hold `rows` rows"""
    s = _STEPPERS.get((id(head), B))
    if s is None or s.rows < rows or s.head is not head:
        s = _STEPPERS[(id(head), B)] = Stepper(head, B, max(ROWS, 1 << (rows - 1).bit_length()))
    return s


@torch.no_grad()
def run_tracker(head, maps, feat, starts, d=DECODE, pm=None, tok=None):
    """starts per frame [(x, y, heading)] -> per frame the traces [dict(pts [control points], parent, fork, rank)]; pm = `head.sampled(maps, feat)` where made
    already. A head that reads the tokens (tok = `head.token_cache`) says where its forks and merges lie: its traces also carry `own`, dict(split, merge) of
    lists (point, heading): a split where two or more branches leave, a merge where the step says another lane comes in (the mark threshold of the decode,
    0.5 without one). Of a head that lands (`road.READ` land) these points are the step's new control points themselves (as the step said them: the next
    step may still move a control point across, within BOUND): its step reports no offset (0), and its control points lie 1 to 5 m apart instead of STEP
    (the join counts its reaches in points of the spline, 6 a segment: m only at STEP)"""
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
    run.start(head.sampled(maps, feat) if pm is None else pm, np.array(p), np.array(th), tok)
    idx, intent, frame = np.arange(len(frame)), np.ones(len(frame), np.int64), np.array(frame)
    says = (d["marks"] or {}).get("thr", 0.5)
    for k in range(d["steps"]):
        out = run.step(idx, intent, frame)
        on, br, new, last = out[:, 0], out[:, 1:4], out[:, 4:6], out[:, 6:8]
        alive, outside = (on >= d["on"]).tolist(), (np.abs(new) >= RT.HALF).any(1).tolist()
        want = br > d["branch"]
        count, only, intent_of = want.sum(1).tolist(), want.argmax(1).tolist(), intent.tolist()
        if tok is not None:                                                # where this step's forks and merges lie: on the way through the new point
            u = new - last
            u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
            for n in np.flatnonzero((np.array(alive) & ((want.sum(1) >= 2) | (out[:, 8] >= says)))).tolist():
                own = traces[owner[n][0]][owner[n][1]].setdefault("own", dict(split=[], merge=[]))
                if count[n] >= 2:
                    own["split"].append((new[n] + out[n, 9] * u[n], u[n].copy()))
                if out[n, 8] >= says:
                    own["merge"].append((new[n] + out[n, 10] * u[n], u[n].copy()))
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
    out = np.zeros(len(x), bool)
    if len(x):
        near = tree.sparse_distance_matrix(cKDTree(x), radius, output_type="ndarray")     # the pairs (node, point) within radius, as arrays (no list per point)
        qq, ii = near["i"], near["j"]
        out[ii[(heads[qq] * u[ii]).sum(1) > dot]] = True
    return out


def own_return(x, radius):
    """x (n, 2) the nodes of one trace -> (first node that lies on the trace's own way OWN_BACK or more nodes back, heading the same, the node it lies on) or
    None"""
    if len(x) <= OWN_BACK:
        return None
    pairs = cKDTree(x).query_pairs(radius, output_type="ndarray")         # (p, 2), the earlier node first: nearly all are neighbours along the trace
    j, m = pairs[:, 0], pairs[:, 1]
    far = m - j >= OWN_BACK
    j, m = j[far], m[far]
    if not len(j):
        return None
    h = RT.heading(x)
    same = (h[j] * h[m]).sum(1) > 0.85
    j, m = j[same], m[same]
    if not len(j):
        return None
    first = int(m.min())
    js = np.sort(j[m == first])
    return first, int(js[np.argmin(np.linalg.norm(x[js] - x[first], axis=1))])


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


def token_marks(pos, dirv, e_p, flags_p, valid, thr):
    """the lane head's nodes of one frame (numpy: pos, dirv (K, 2), e_p (K,), flags_p (K, flags), valid (K,)) -> dict(split, merge), each (positions, headings) of
    the valid nodes with existence 0.5 or more whose split / merge flag is `thr` or more"""
    out = {}
    for name, flag in (("split", QTH.SPLIT), ("merge", QTH.MERGE)):
        k = valid & (e_p >= 0.5) & (flags_p[:, flag] >= thr)
        out[name] = (pos[k].astype(float), dirv[k].astype(float))
    return out


def marked(x, heads, span, mark, tol, anchor):
    """the point of a trace's spline x (with its headings), among the points `span`, that a mark lies on: per mark within `tol` m of the span and heading the
    same (dot product above 0.8) its nearest point; of those the one nearest to the point `anchor` -> index into x, or None. A mark may place the junctions
    of several traces (see LANE_MARKS)"""
    pos, dirv = mark
    j = np.arange(max(span.start, 0), min(span.stop, len(x)))
    if not len(pos) or not len(j):
        return None
    d = np.linalg.norm(x[j][:, None] - pos[None], axis=2)
    d[(heads[j] @ dirv.T) < 0.8] = np.inf
    ok = np.flatnonzero(d.min(0) <= tol)
    if not len(ok):
        return None
    at = j[d[:, ok].argmin(0)]
    return int(at[np.argmin(np.abs(at - anchor))])


def join(traces, radius=DECODE["radius"], loop=False, part=None, bridge=0.0, stub=0.0, marks=None, mark=None, keep=None):
    """the traces of one frame -> one graph dict(pts, edges, lines): a trace that runs onto an accepted one shares its nodes (a merge), branches share the
    part before; a loose piece under 5 m is left out. loop: a trace that comes back onto its own way ends there with an edge onto it (a circle closes).
    `radius` says whether two traces are one lane; part: where they part or meet, the fork or merge is put where they are `part` m apart, looking at most
    REACH m back from a fork or on from a merge (None: where they are `radius` apart, at a control point; lanes part slowly, so that is metres past a fork
    and before a merge). bridge / stub: a piece between two accepted ways (it forks and merges) shorter than `bridge` m, or a piece that leaves an
    accepted way and ends free (or comes from nowhere and merges) shorter than `stub` m, is left out: it adds two junctions, or one, for a few metres.
    marks (`token_marks`) with the settings `mark` (tol, reach; needs `part`): a fork is put on the split mark that lies on the trace up to `reach` m before
    it leaves the accepted way, a merge on the merge mark up to `reach` m after it has met one; without such a mark they stay where `part` puts them.
    keep: a dict that takes the join's state. Given again with the same traces and more behind them (the second pass's, which all rank behind: the same
    settings), only the new ones are joined on: the same graph as from all of them, without the first part's work a second time"""
    assert marks is None or (mark is not None and part is not None), "marks come with their settings and with `part`"
    far = 0 if marks is None else int(round(float(mark["reach"]) / NODE))
    s = keep if keep else dict(edges=[], n=0, lines=[], P=np.zeros((0, 2)), H=np.zeros((0, 2)), node_of_fork={}, taken=0, rank=None)
    edges, n, lines, P_, H_, node_of_fork = list(s["edges"]), s["n"], list(s["lines"]), s["P"], s["H"], dict(s["node_of_fork"])
    assert s["taken"] <= len(traces) and all(s["rank"] is None or traces[i]["rank"] >= s["rank"] for i in range(s["taken"], len(traces))), "the new traces rank behind the joined ones"
    tree = None
    for i in sorted(range(s["taken"], len(traces)), key=lambda i: (traces[i]["rank"], i)):
        tr = traces[i]
        c = np.asarray(tr["pts"], float)
        if len(c) < 2:
            continue
        dirs = RT.heading(c)
        cover = np.full(len(c), -1)
        if len(P_):
            tree = tree if tree is not None and tree.n == len(P_) else cKDTree(P_)      # the nodes only grow: the tree of the trace before, where that one added none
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
        plain = None
        if part is not None and len(P_) and (lead or dst is not None):
            x, per = spline(c), int(round(RD.STEP / NODE))           # the trace's own spline: `per` points from one control point to the next
            heads = RT.heading(x)
            start, stop, reach = per * lead, len(x) if dst is None else per * (end - 1) + 1, int(round(REACH / NODE))
            fork = junction(x, heads, tree, H_, range(max(start - reach, 0), start), radius, part, True) if lead else None
            own_start = start if fork is None else fork[0] + 1             # where its own part begins and ends without the marks
            if marks is not None and lead:
                at = marked(x, heads, range(max(start - far, 0), start), marks["split"], mark["tol"], start if fork is None else fork[0])
                onto = -1 if at is None else int(nearest_aligned(tree, H_, x[at : at + 1], heads[at : at + 1], radius)[0])
                if onto >= 0:
                    fork = (at, onto)
            if fork is not None:
                start, src = fork[0] + 1, fork[1]
            after = per * (end - 1) + 1
            merge = junction(x, heads, tree, H_, range(after, min(after + reach, len(x))), radius, part, False) if dst is not None else None
            own_stop = stop if merge is None else merge[0]
            if marks is not None and dst is not None:
                at = marked(x, heads, range(after, min(after + far, len(x))), marks["merge"], mark["tol"], after if merge is None else merge[0])
                onto = -1 if at is None else int(nearest_aligned(tree, H_, x[at : at + 1], heads[at : at + 1], radius)[0])
                if onto >= 0:
                    merge = (at, onto)
            if merge is not None:
                stop, dst = merge
            inner = x[start:stop]
            if (own_start, own_stop) != (start, stop):                     # a mark moved an end: `stub` and `bridge` still measure the part of its own
                plain = x[own_start:own_stop]
        else:
            x = spline(control)
            inner = x[(1 if src is not None else 0) : (len(x) - 1 if dst is not None else len(x))]
        if len(inner) < 2:
            continue
        inner = RT.resample(inner, NODE)
        back = own_return(inner, radius) if loop else None
        if back is not None:                                       # what follows is the way it has already gone: cut, and no merge of its end
            inner, dst = inner[: back[0]], None
        own_part = inner if plain is None else RT.resample(plain, NODE) if len(plain) >= 2 else plain
        if back is None and (bridge or stub) and RT.arclength(own_part)[-1] < (bridge if src is not None and dst is not None else stub if (src is None) != (dst is None) else 0):
            continue                                               # a short bridge or stub: left out
        first = n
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
    if keep is not None:
        keep.update(edges=edges, n=n, lines=lines, P=P_, H=H_, node_of_fork=node_of_fork, taken=len(traces), rank=max([s["rank"] or 0] + [t["rank"] for t in traces]))
    return dict(pts=P_.astype(np.float32), edges=np.array(edges, np.int32).reshape(-1, 2), lines=list(lines))


def cover_seeds(maps, graph, step=1.2, shortest=6.0, radius=DECODE["covered"]):
    """the second pass: a road cell with a travel direction that no trace covers within `radius` m is walked back against the direction to where it starts, to
    the window edge or onto a trace -> seeds there. maps (OUT, 100, 100) of one frame (a tensor, or numpy as `host_maps` gives it), graph: the first pass joined"""
    m = maps if isinstance(maps, np.ndarray) else maps.cpu().numpy()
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
    k, i, j = k[order], i[order], j[order]
    X0, U0 = np.stack([i + 0.5 - RT.HALF, j + 0.5 - RT.HALF], 1) + off[:, i, j].T, U[k]
    dead = np.zeros(len(k), bool)                                         # an earlier seed's way runs through the cell: marked when that way is made, for all cells left
    for q in range(len(k)):
        if dead[q]:
            continue
        a, x = ang[k[q]], X0[q]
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
        new_x, new_u = np.array([p[0] for p in path]), np.array([(np.cos(p[1]), np.sin(p[1])) for p in path])
        done_x, done_u = np.concatenate([done_x, new_x]), np.concatenate([done_u, new_u])
        rx, ru = X0[q + 1 :], U0[q + 1 :]
        dead[q + 1 :] |= ((((new_x[None] - rx[:, None]) ** 2).sum(2) < 4.0) & (ru[:, None, 0] * new_u[None, :, 0] + ru[:, None, 1] * new_u[None, :, 1] > 0.8)).any(1)
        if fresh and step * len(path) >= shortest:
            found.append((float(path[-1][0][0]), float(path[-1][0][1]), float(path[-1][1])))
    return found


def own_source(d):
    """does the decode put the forks and merges on the tracer's own points (`marks` with source "tracer") instead of the lane head's nodes?"""
    return d["marks"] is not None and d["marks"].get("source") == "tracer"


def own_marks(traces):
    """the marks of one frame's traces in the form of `token_marks`: where the tracer itself says its forks and merges lie (`run_tracker`, `own`)"""
    out = {}
    for name in ("split", "merge"):
        found = [m for t in traces for m in t.get("own", {}).get(name, ())]
        out[name] = (np.array([m[0] for m in found], float).reshape(-1, 2), np.array([m[1] for m in found], float).reshape(-1, 2))
    return out


def decode(head, maps, feat, d=DECODE, marks=None, pm=None, host=None, tok=None):
    """the delivered road graph of every frame of a batch (module docstring); marks: per frame the lane head's split and merge nodes (`token_marks`), which
    a decode with `marks` needs, unless its source is "tracer" (LANE_OWN): then the forks and merges are put on the points the tracer itself reports.
    pm = `head.sampled(maps, feat)` and host = `host_maps` where the caller has them (`lane_replay.Roads`); tok = `head.token_cache` of the frames' node
    tokens for a head that reads them"""
    assert sorted(d) == sorted(DECODE), f"decode {sorted(d)}: {sorted(DECODE)}"
    own = own_source(d)
    assert not own or head.read is not None, "the tracer's own fork and merge points are those of a head that reads the tokens"
    assert (d["marks"] is None or own) == (marks is None), "a decode with `marks` reads the lane head's nodes (not with the source `tracer`), and only such a decode"
    marks = [None] * len(maps) if marks is None else marks
    kept = [{} for _ in range(len(maps))]                                 # the first pass's join, which the second pass's goes on from
    joined = lambda f, t: join(t, d["radius"], d["loop"], d["part"], d["bridge"], d["stub"], own_marks(t) if own else marks[f], d["marks"], kept[f])  # noqa: E731
    pm = head.sampled(maps, feat) if pm is None else pm                   # made once for both passes, and the maps copied to the host once
    host = host if host is not None else host_maps(maps, *entry_peaks(maps, d["seed"]))
    first = run_tracker(head, maps, feat, seeds(maps, d, host), d, pm, tok)
    graphs = [None] * len(first)                                          # a frame without a second pass keeps the graph of the first
    if d["cover"]:
        graphs = [joined(f, t) for f, t in enumerate(first)]
        more = [cover_seeds(host[0][f], g, radius=d["covered"]) for f, g in enumerate(graphs)]
        if any(more):
            for f, second in enumerate(run_tracker(head, maps, feat, more, d, pm, tok)):
                n = len(first[f])
                for t in second:
                    t["parent"] = None if t["parent"] is None else t["parent"] + n
                    t["rank"] += 1000
                first[f] += second
                graphs[f] = graphs[f] if not second else None
    return [g if g is not None else joined(f, t) for f, (g, t) in enumerate(zip(graphs, first))]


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
    # marks: the fork of the lane that leaves slowly is put on the split mark 6 m before the place where `part` sees it, the merge on the merge mark after it;
    # a mark off the trace, or one that heads another way, moves nothing
    here = lambda y: (np.array([[0.0, y]]), np.array([[0.0, 1.0]]))  # noqa: E731
    none = (np.zeros((0, 2)), np.zeros((0, 2)))
    place = lambda g: tuple(float(g["pts"][np.bincount(g["edges"][:, k], minlength=len(g["pts"])) >= 2][0][1]) for k in (0, 1))  # noqa: E731
    plain = place(join([main, bulge], part=0.3))
    put = place(join([main, bulge], part=0.3, marks=dict(split=here(-24.0), merge=here(24.0)), mark=dict(tol=2.5, reach=24.0)))
    assert abs(put[0] + 24.0) <= 0.5 and abs(put[1] - 24.0) <= 0.5 and plain[0] > -18.5 and plain[1] < 18.5, (plain, put)
    for other in (dict(split=(np.array([[6.0, -24.0]]), np.array([[0.0, 1.0]])), merge=none), dict(split=(np.array([[0.0, -24.0]]), np.array([[1.0, 0.0]])), merge=none),
                  dict(split=none, merge=none), dict(split=here(-50.0), merge=here(60.0))):
        assert place(join([main, bulge], part=0.3, marks=other, mark=dict(tol=2.5, reach=24.0))) == plain, other
    t = token_marks(np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]), np.array([[0.0, 1.0]] * 3), np.array([0.9, 0.9, 0.2]), np.eye(8)[[QTH.SPLIT, QTH.MERGE, QTH.SPLIT]],
                    np.ones(3, bool), 0.5)
    assert t["split"][0].tolist() == [[0.0, 1.0]] and t["merge"][0].tolist() == [[2.0, 3.0]], t
    # keep: the first traces joined, then the ones that rank behind joined on -> the graph of all of them at once, with every setting; a trace that ranks
    # before a joined one is refused
    late = lambda t: dict(t, rank=t["rank"] + 1000)  # noqa: E731
    both = dict(split=here(-24.0), merge=here(24.0))
    for traces, cut, k in (([up, turn, late(again)], 2, {}), ([main, late(bulge)], 1, dict(part=0.3, loop=True, stub=12.0)),
                           ([main, late(bulge)], 1, dict(part=0.3, marks=both, mark=dict(tol=2.5, reach=24.0))), ([up, turn, late(again)], 3, dict(part=0.1))):
        whole, kept = join(traces, **k), {}
        part1 = join(traces[:cut], keep=kept, **k)
        again2 = join(traces, keep=kept, **k)
        assert len(part1["pts"]) <= len(whole["pts"]) and kept["taken"] == len(traces)
        assert np.array_equal(whole["pts"], again2["pts"]) and np.array_equal(whole["edges"], again2["edges"]) and len(whole["lines"]) == len(again2["lines"]), "the join taken up again is the join of all"
        assert np.array_equal(join(traces, keep=kept, **k)["pts"], whole["pts"]), "nothing new: the same graph"
    kept = {}
    join([late(again)], keep=kept)
    try:
        join([late(again), up], keep=kept)
        raise SystemExit("a trace that ranks before a joined one was taken")
    except AssertionError:
        pass
    # own_return: a trace that comes back onto its own way 10 m or more back, heading the same, closes there; one that crosses it at a right angle does not
    ring = np.stack([10 * np.cos(np.linspace(0, 2.2 * np.pi, 140)), 10 * np.sin(np.linspace(0, 2.2 * np.pi, 140))], 1)
    back = own_return(RT.resample(ring, NODE), 0.9)
    assert back is not None and abs(back[0] * NODE - 2 * np.pi * 10) < 2.0 and back[1] <= 3, back
    eight = np.concatenate([np.stack([np.linspace(-20, 20, 81), np.zeros(81)], 1), np.stack([20 + 5 * np.sin(np.linspace(0, np.pi, 30)), 5 - 5 * np.cos(np.linspace(0, np.pi, 30))], 1),
                            np.stack([np.linspace(20, 0, 41), np.full(41, 10.0)], 1), np.stack([np.zeros(41), np.linspace(10, -10, 41)], 1)])
    assert own_return(RT.resample(eight, NODE), 0.9) is None and own_return(ring[:10], 0.9) is None
    # a stub that the mark makes longer is still measured as it is without the mark: a trace on the main lane for 27 m, 3 m of its own at its end, a split mark
    # 20 m behind -> left out with stub 12 as without the mark (and kept, tied to the mark, without `stub`)
    spur = trace([(0, y) for y in range(-30, 0, 3)] + [(1.3, 0.0), (2.6, 3.0)], rank=1)
    far_mark = dict(split=here(-20.0), merge=none)
    lone = lambda **k: len(join([main, spur], part=0.3, **k)["lines"])  # noqa: E731
    assert lone(stub=12.0) == 1 and lone(stub=12.0, marks=far_mark, mark=dict(tol=2.5, reach=24.0)) == 1, "a short stub stays out, with a mark behind it too"
    assert lone() == 2 and lone(marks=far_mark, mark=dict(tol=2.5, reach=24.0)) == 2
    # the second pass: a straight road north in ideal maps, no trace -> one seed at its start, heading north
    m = torch.full((RD.OUT, 100, 100), -8.0)
    m[RD.OFF] = 0.0
    m[RD.OFF.start, 50, :] = -0.5
    m[RD.ON, 50, :] = 8.0
    m[RD.DIR.start + 4, 50, :] = 8.0
    found = cover_seeds(m, dict(pts=np.zeros((0, 2)), edges=np.zeros((0, 2), int)))
    assert len(found) == 1 and found[0][1] < -45 and abs(found[0][2] - np.pi / 2) < 0.05, found
    torch.manual_seed(0)                                                   # (a head of random weights: unseeded, the traces of the stepper check below differed between runs)
    head = RD.RoadHead((4.0,), width=16, hidden=24, pyramid_width=8).eval()
    out = decode(head, m[None], torch.zeros(1, 16, 100, 100))
    assert len(out) == 1 and set(out[0]) == {"pts", "edges", "lines"}
    # the car's seed: the same road runs under the car; no entry heat, so it is the only seed, and only when asked for
    assert seeds(m[None]) == [[]] and sorted(LANE_DECODE) == sorted(DECODE)
    (x, y, a), = seeds(m[None], LANE_DECODE)[0]
    assert abs(x) < 1e-3 and abs(y) <= 0.5 and abs(a - np.pi / 2) < 0.05, (x, y, a)
    assert len(decode(head, m[None], torch.zeros(1, 16, 100, 100), LANE_DECODE)) == 1
    assert len(decode(head, m[None], torch.zeros(1, 16, 100, 100), LANE_MARKS, [dict(split=none, merge=none)])) == 1 and sorted(LANE_MARKS) == sorted(DECODE)
    # the stepper: a frame in a batch of two gets the traces it gets alone (rows of another frame change nothing; the rows are numbered within their frame)
    start = [[(0.0, -40.0, np.pi / 2), (3.5, -40.0, np.pi / 2), (-3.5, -40.0, np.pi / 2)]]
    one = run_tracker(head, m[None], torch.zeros(1, 16, 100, 100), start, LANE_DECODE)[0]
    two = run_tracker(head, torch.stack([m, m]), torch.zeros(2, 16, 100, 100), start * 2, LANE_DECODE)
    # (the first 8 points: a head of random weights never ends a trace, and over 45 steps the rounding of another batch size grows past any fixed margin;
    # rows mixed up between frames differ from the first step on)
    alike = lambda a, b: len(a) == len(b) and all(len(s["pts"]) == len(t["pts"]) and np.allclose(np.array(s["pts"][:8]), np.array(t["pts"][:8]), atol=1e-4) for s, t in zip(a, b))  # noqa: E731
    assert len(one) == 3 and max(len(t["pts"]) for t in one) > 3 and alike(one, two[0]) and alike(one, two[1]), [len(t["pts"]) for t in one]
    # a head that reads the tokens: its traces carry the forks and merges it reports, and a decode with the source `tracer` puts the junctions on them (no
    # node marks are given); a head that does not read them is refused such a decode, and a reading head its step without the tokens
    torch.manual_seed(0)
    reader = RD.RoadHead((4.0,), width=16, hidden=24, pyramid_width=8, read=dict(tok_d=12, reads=2, maps=True, land=False)).eval()
    with torch.no_grad():
        reader.out[-1].bias[5:9] = 3.0                                     # every step: all three branches leave, and another lane merges
    yk = torch.arange(-48.0, 49.0, 2.0)
    tk = dict(tok=torch.randn(1, len(yk), 12), e=torch.full((1, len(yk)), 3.0), flags=torch.zeros(1, len(yk), 8), pos=torch.stack([torch.zeros_like(yk), yk], 1)[None],
              dirv=torch.tensor([[[0.0, 1.0]]]).repeat(1, len(yk), 1))
    cache = reader.token_cache(tk)
    read = run_tracker(reader, m[None], torch.zeros(1, 16, 100, 100), start, LANE_OWN, tok=cache)[0]
    said = own_marks(read)
    assert len(said["split"][0]) > 3 and len(said["merge"][0]) > 3 and said["split"][1].shape == said["split"][0].shape, {k: v[0].shape for k, v in said.items()}
    first = next(t for t in read if "own" in t)
    assert np.abs(np.linalg.norm(first["own"]["split"][0][1]) - 1.0) < 1e-6 and np.linalg.norm(first["own"]["split"][0][0] - first["pts"][1]) <= RD.JBOUND + 1e-4, first["own"]["split"][0]
    assert own_marks([up, turn])["split"][0].shape == (0, 2) and own_source(LANE_OWN) and not own_source(LANE_MARKS) and not own_source(LANE_DECODE)
    assert len(decode(reader, m[None], torch.zeros(1, 16, 100, 100), LANE_OWN, tok=cache)) == 1 and sorted(LANE_OWN) == sorted(DECODE)
    assert len(decode(reader, m[None], torch.zeros(1, 16, 100, 100), LANE_MARKS, [dict(split=none, merge=none)], tok=cache)) == 1
    # a head that lands: the fork it reports is the control point of that step (which the next step moves across by BOUND[2] at most), and its control
    # points lie as far apart as its step says (here the longest stride, STEP + SBOUND)
    torch.manual_seed(0)
    lander = RD.RoadHead((4.0,), width=16, hidden=24, pyramid_width=8, read=dict(tok_d=12, reads=2, maps=True, land=True)).eval()
    with torch.no_grad():
        lander.out[-1].bias[5:9] = 3.0
        lander.out[-1].bias[9] = 50.0
    landed = run_tracker(lander, m[None], torch.zeros(1, 16, 100, 100), start, LANE_OWN, tok=lander.token_cache(tk))[0]
    first = next(t for t in landed if "own" in t and t["parent"] is None)
    assert np.linalg.norm(first["own"]["split"][0][0] - first["pts"][1]) <= RD.BOUND[2] + 1e-4 and len(first["own"]["split"]) > 3, first["own"]["split"][0]
    apart = np.linalg.norm(np.diff(np.array(first["pts"]), axis=0), axis=1)
    assert apart.min() > RD.STEP + RD.SBOUND - 0.5 and apart.max() < RD.STEP + RD.SBOUND + 1.0, apart
    assert len(decode(lander, m[None], torch.zeros(1, 16, 100, 100), LANE_OWN, tok=lander.token_cache(tk))) == 1
    for call in (lambda: decode(head, m[None], torch.zeros(1, 16, 100, 100), LANE_OWN), lambda: decode(reader, m[None], torch.zeros(1, 16, 100, 100), LANE_OWN),
                 lambda: decode(reader, m[None], torch.zeros(1, 16, 100, 100), LANE_OWN, [dict(split=none, merge=none)], tok=cache)):
        try:
            call()
            raise SystemExit("a decode that does not fit its head was run")
        except AssertionError:
            pass
    # a circle of 50 m traced for 1.3 rounds closes on itself instead of being laid down twice
    angle = np.arange(0, 1.3 * 2 * np.pi, RD.STEP / 8.0)
    round_ = trace(list(8.0 * np.stack([np.cos(angle), np.sin(angle)], 1)))
    open_, closed = join([round_]), join([round_], loop=True)
    assert len(open_["pts"]) > 120 and len(closed["pts"]) < 110 and len(closed["edges"]) == len(closed["pts"]), (len(open_["pts"]), len(closed["pts"]))
    assert np.bincount(closed["edges"][:, 0], minlength=len(closed["pts"])).min() == 1, "every node of the circle leads on"
    print("road_readout selftest ok")


if __name__ == "__main__":
    _selftest()
