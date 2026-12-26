"""What the road head learns from (D199): the road-level ground truth of the GT tool (`GtGenerator.load_road`: roads, one line per direction of travel, and
one curve per pair of roads through a crossing) turned into the 1 m pixel targets and into paths through the road graph for the tracker. The pixel targets are a product of
the GT tool (`GtGenerator.road_pixel_maps`, section 3f of its AGENTS.md); the paths are the loader's own sampling.

    maps = targets(roads, curves)                            # (CHANNELS, 100, 100) float32: ON, off x, off y, ONE_WAY, BINS directions, ENTRY, FORK
    paths = sample_paths(roads, succ, curves, count, rng)    # count training paths with the decisions at their forks
    roads, succ, curves = road_graph(gt)                     # from the dict of `GtGenerator.load_road`, or of `lane_graph`
    roads, succ, curves = truth_graph(token, "lane")         # the graph a head learns of a keyframe: "road" or "lane" (the lane tracer)
    data = RoadData("train")                                 # items: x (the frame's features), maps, paths, row

Frame and axes: the lane frame of the lane graph (x right, y forward), 1 m cells, as the pyramid. Self-test: python -P -m lane_center.net.prep.road_targets
"""
import errno
import time

import numpy as np
import torch

import GtGenerator

HALF = 50.0
BINS = GtGenerator.ROAD_PIXEL_BINS
CHANNELS = len(GtGenerator.ROAD_PIXEL_CHANNELS)               # on, offset (2), one way, the direction bins, entry heat, fork heat
ON_T, OFF_T, ONE_T, DIR_T, ENTRY_T, FORK_T = 0, slice(1, 3), 3, slice(4, 4 + BINS), 4 + BINS, 5 + BINS
POINTS, DECISIONS = 112, 8                                    # points of a training path (1 m), forks per path
PATHS = 24                                                    # paths per frame in training
GRAPHS = ("road", "lane")                                     # what a head can learn: the road level (D199), or the lane pieces (the lane tracer)
JOINED = 0.3                                                  # m: two lane pieces whose end and start are this close touch
READ_TRIES = 8                                                # reads of one ground truth file before ENOMEM ends the run (`stored`)


def heading(x):
    h = np.gradient(x, axis=0)
    return h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9)


def arclength(x):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])


def resample(x, step=1.0):
    s = arclength(x)
    t = np.linspace(0, s[-1], max(int(round(s[-1] / step)), 1) + 1)
    return np.stack([np.interp(t, s, x[:, 0]), np.interp(t, s, x[:, 1])], 1)


def road_graph(gt):
    """the road level of a keyframe (`GtGenerator.load_road`) -> (roads [(n, 2)], succ {a: [b]}, curves {(a, b): (m, 2)}); a road of one point is dropped"""
    roads, new = [], {}
    for k, r in enumerate(gt["roads"]):
        if len(r) >= 2:
            new[k] = len(roads)
            roads.append(np.asarray(r, float))
    succ, curves = {a: [] for a in range(len(roads))}, {}
    for (a, b), c in zip(np.asarray(gt["conn"]).tolist(), gt["curves"]):
        if a in new and b in new and a != b:
            succ[new[a]].append(new[b])
            curves[(new[a], new[b])] = np.asarray(c, float)
    return roads, succ, curves


def lane_graph(gt):
    """the lane pieces of a keyframe (`GtGenerator.load_lane`: a new piece only at a split or a merge) in the form of the road level, dict(roads, conn, curves), a
    connection per successor. Pieces that touch get a way of ONE point, the next piece's start (no line of its own: two equal points would paint an east direction
    into the pixel targets); a gap above JOINED m gets a straight way from the end to the start"""
    pieces = [p for p in gt["pieces"] if len(p["pts"]) >= 2]
    index = {p["id"]: k for k, p in enumerate(pieces)}
    roads = [np.asarray(p["pts"], float) for p in pieces]
    conn, curves = [], []
    for a, p in enumerate(pieces):
        for b in (index[s] for s in p["succ"] if s in index and index[s] != a):
            gap = float(np.linalg.norm(roads[b][0] - roads[a][-1]))
            conn.append((a, b))
            curves.append(roads[b][:1] if gap <= JOINED else np.linspace(roads[a][-1], roads[b][0], int(gap / 0.5) + 2))
    return dict(roads=roads, conn=np.array(conn, int).reshape(-1, 2), curves=curves)


def stored(load, token):
    """`load(token)` (or of the place of an item), read again after a short wait when the read fails with ENOMEM. Under WSL a read from a Windows drive needs 64 KB of kernel memory in one
    piece, which a fragmented kernel does not always have at once (the kernel log: "page allocation failure: order:4"); without this a data worker's one failed
    read ends the training"""
    for k in range(1, READ_TRIES + 1):
        try:
            return load(token)
        except OSError as e:
            if e.errno != errno.ENOMEM or k == READ_TRIES:
                raise
            print(f"{token}: out of memory on the read, try {k + 1} of {READ_TRIES}", flush=True)
            time.sleep(k)


def truth_graph(token, graph="road"):
    """the graph a head learns of a keyframe, as `road_graph` returns it: "road" the road level (`GtGenerator.load_road`), "lane" the lane pieces (`lane_graph`)"""
    assert graph in GRAPHS, f"graph {graph!r}: one of {GRAPHS}"
    return road_graph(stored(GtGenerator.load_road, token) if graph == "road" else lane_graph(stored(GtGenerator.load_lane, token)))


def signature(graph="road"):
    """the key of the ground truth store behind `truth_graph`, what a record carries"""
    assert graph in GRAPHS, f"graph {graph!r}: one of {GRAPHS}"
    return GtGenerator.road_signature() if graph == "road" else GtGenerator.lane_signature()


def car_start(roads, near=2.0, ahead=(0.0, 1.0)):
    """the way under the car (the origin, driving `ahead`, +y unless the frame is turned): (way, arclength of its point nearest to the car) of the way that passes closest within `near` m and drives
    within 45 deg of forward there; None where there is none"""
    best = None
    for k, r in enumerate(roads):
        d = np.where(heading(r) @ np.asarray(ahead, float) > np.cos(np.radians(45)), np.linalg.norm(r, axis=1), np.inf)
        j = int(np.argmin(d))
        if d[j] < near and (best is None or d[j] < best[0]):
            best = (d[j], k, float(arclength(r)[j]))
    return None if best is None else best[1:]


def targets(roads, curves):
    """the 1 m pixel targets (CHANNELS, 100, 100) of a road graph as `road_graph` makes it, made by the GT tool (`GtGenerator.road_pixel_maps`; section 3f of its AGENTS.md has
    the rules of every channel): on a road line (within 1.5 m), the offset to it, one way only, the directions present (16 soft bins), entry and fork heat"""
    return GtGenerator.road_pixel_maps(dict(roads=list(roads), conn=np.array(list(curves), dtype=int).reshape(-1, 2), curves=list(curves.values())))


def turn_classes(a, options, roads, curves):
    """0 left, 1 straight, 2 right for every successor of road a (by where its way is 15 m on), all different when there are at most three"""
    h = heading(roads[a][-5:])[-1]
    ang = []
    for b in options:
        x = np.concatenate([curves[(a, b)], roads[b][1:]])
        s = arclength(x)
        v = x[min(int(np.searchsorted(s, 15.0)), len(x) - 1)] - x[0]
        ang.append(np.arctan2(h[0] * v[1] - h[1] * v[0], h @ v))
    order = np.argsort(ang)[::-1]                                          # leftmost first
    want = [0 if ang[i] > np.radians(14) else 2 if ang[i] < -np.radians(14) else 1 for i in order]
    n = len(order)
    for k in range(n):
        want[k] = min(want[k], 2 - min(n - 1 - k, 2))                      # room for those to the right
        if k:
            want[k] = min(max(want[k], want[k - 1] + 1), 2)
    out = [1] * n
    for k, i in enumerate(order):
        out[i] = int(want[k])
    return out


def sample_paths(roads, succ, curves, count, rng, need=52.0, ego=0.0, ahead=(0.0, 1.0)):
    """`count` paths through the road graph, from a random place (more often at a road's start and just before a fork): pts (count, POINTS, 2) every 1 m,
    n (count,) the points of each, s0 (count,) where the trace begins on it, end (count,) the way truly ends there, dpos / davail / dpick (count, DECISIONS):
    the forks along it (arclength, which of left / straight / right exist, the one taken), mpos (count, DECISIONS) the merges along it (the arclength where
    another road comes in; 1e6 = none), ok (count,) a usable path. A road comes once per path. `ego`: the
    share of the paths that begin under the car instead (`car_start` with `ahead`; 0: none, and no further number is drawn)"""
    out = dict(pts=np.zeros((count, POINTS, 2), np.float32), n=np.full(count, 2, np.int64), s0=np.zeros(count, np.float32), end=np.zeros(count, bool),
               dpos=np.full((count, DECISIONS), 1e6, np.float32), davail=np.zeros((count, DECISIONS, 3), np.float32),
               dpick=np.ones((count, DECISIONS), np.int64), ok=np.zeros(count, bool), mpos=np.full((count, DECISIONS), 1e6, np.float32))
    if not roads:
        return out
    comes = np.bincount(np.array([b for a in succ for b in succ[a]], int), minlength=len(roads))      # per road: the roads that lead into it (two or more: a merge at its start)
    lens = np.array([arclength(r)[-1] for r in roads])
    forky = np.array([len(succ[a]) > 1 for a in range(len(roads))])
    p = lens + 20.0 * forky + 1e-3
    p = p / p.sum()
    car = car_start(roads, ahead=ahead) if ego > 0 else None
    for i in range(count):
        a = int(rng.choice(len(roads), p=p))
        u = rng.random()
        if u < 0.25:
            s0 = 0.0
        elif u < 0.45 and forky[a]:
            s0 = max(lens[a] - rng.uniform(0, 14), 0.0)                    # just before a fork
        else:
            s0 = rng.uniform(0, max(lens[a] - 1.0, 0.0))
        if ego > 0 and rng.random() < ego and car is not None:
            a, s0 = car
        x, cur, dec, seen, mer = roads[a], a, [], {a}, []
        while arclength(x)[-1] < s0 + need and succ[cur]:
            options = succ[cur]
            fresh = [k for k, b in enumerate(options) if b not in seen]       # a road once per path: the graph can hold circles
            if not fresh:
                break
            pick = fresh[int(rng.integers(len(fresh)))]
            seen.add(options[pick])
            if len(options) > 1:
                cls = turn_classes(cur, options, roads, curves)
                avail = np.zeros(3)
                avail[cls] = 1
                dec.append((arclength(x)[-1], avail, cls[pick]))
            b = options[pick]
            x = np.concatenate([x, curves[(cur, b)][1:]])
            if comes[b] > 1:
                mer.append(arclength(x)[-1])                               # the way onto b ends where b starts: there the other ways come in
            x = np.concatenate([x, roads[b][1:]])
            cur = b
        full = arclength(x)[-1]
        true_end = not succ[cur] and full < s0 + need
        x = resample(x)
        s = arclength(x)
        lo = int(max(np.searchsorted(s, s0 - 8.0) - 1, 0))
        x = x[lo : lo + POINTS]
        s_lo = s[lo]
        out["pts"][i, : len(x)] = x
        out["pts"][i, len(x) :] = x[-1]
        out["n"][i] = len(x)
        out["s0"][i] = s0 - s_lo
        out["end"][i] = true_end and lo + POINTS >= len(s)
        for k, (pos, avail, pick) in enumerate([d for d in dec if d[0] - s_lo > -1.0][:DECISIONS]):
            out["dpos"][i, k], out["davail"][i, k], out["dpick"][i, k] = pos - s_lo, avail, pick
        for k, pos in enumerate([m for m in mer if m - s_lo > -1.0][:DECISIONS]):
            out["mpos"][i, k] = pos - s_lo
        out["ok"][i] = len(x) >= 4
    return out


class RoadData(torch.utils.data.Dataset):
    """the frames of a split ("train", "val": the frames of the lane token data, data/splits.json): x the frame's features as the lane head reads them, maps =
    `targets`, the arrays of `sample_paths` (paths=0: none), row. The ground truth is `truth_graph(token, graph)`; `ego` as in `sample_paths`; carried (E499): x with the carried
    state that the network reads (`QGraph.carried`)"""

    def __init__(self, split, paths=PATHS, truth=True, graph="road", ego=0.0, carried=False):
        from lane_center.net.prep import lane_tok_data as LT

        assert graph in GRAPHS, f"graph {graph!r}: one of {GRAPHS}"
        self.td = LT.TokData(split, res=2.0, cache=None, feats=True, tables=False, carried=carried)
        self.split, self.paths, self.truth, self.graph, self.ego = split, paths, truth, graph, ego

    def __len__(self):
        return len(self.td)

    @property
    def tokens(self):
        return self.td.tokens

    def __getitem__(self, i):
        item = self.td[i]
        out = dict(x=item["x"], row=item["row"], i=i)
        if self.truth:
            out.update(frame_targets(item["token"], self.graph, self.ego, self.paths))
        return out


def quarter_graph(roads, succ, curves, k):
    """a graph of `road_graph` turned left by k quarter turns"""
    turn = np.linalg.matrix_power(np.array([[0.0, 1.0], [-1.0, 0.0]]), k % 4)      # rows (x, y) -> (-y, x)
    return [r @ turn for r in roads], succ, {q: c @ turn for q, c in curves.items()}


def car_ahead(quarters=0, backward=False):
    """the car's own direction of travel, +y, in a frame turned as `frame_targets` turns it: a left turn by `quarters`, then y -> -y with the travel reversed"""
    x, y = ((0.0, 1.0), (-1.0, 0.0), (0.0, -1.0), (1.0, 0.0))[quarters % 4]
    return (-x, y) if backward else (x, y)


def backward_graph(roads, succ, curves):
    """a graph of `road_graph` turned back to front (y -> -y) with every way driven the other way: what came in goes out, a fork becomes a merge; right-hand traffic
    stays right-hand traffic (`lane_live_data.backward_table`)"""
    turn = np.array([1.0, -1.0])
    new = [r[::-1] * turn for r in roads]
    back, ways = {a: [] for a in succ}, {}
    for (a, b), c in curves.items():
        back[b].append(a)
        ways[(b, a)] = new[a][:1] if len(c) == 1 else c[::-1] * turn       # a way of one point is the next piece's start (`lane_graph`)
    return new, back, ways


def frame_targets(token, graph="road", ego=0.0, paths=PATHS, backward=False, quarters=0):
    """one frame's targets: `maps` = `targets`, and with paths > 0 the arrays of `sample_paths` (as tensors); quarters: of the frame
    turned left by so many quarter turns (`quarter_graph`), then, with backward, back to front (`backward_graph`)"""
    roads, succ, curves = truth_graph(token, graph)
    if quarters:
        roads, succ, curves = quarter_graph(roads, succ, curves, quarters)
    if backward:
        roads, succ, curves = backward_graph(roads, succ, curves)
    out = dict(maps=torch.from_numpy(targets(roads, curves)))
    if paths:                                                  # drawn from torch's generator: a loader's seed (and worker) gives the same paths again
        rng = np.random.default_rng(int(torch.randint(2**62, (1,))))
        out.update({k: torch.from_numpy(v) for k, v in sample_paths(roads, succ, curves, paths, rng, ego=ego, ahead=car_ahead(quarters, backward)).items()})
    return out


def _selftest():
    line = lambda a, b: np.linspace(a, b, int(np.hypot(*np.subtract(b, a))) + 1)  # noqa: E731
    gt = dict(roads=[line((0, -50), (0, 0)), line((0, 10), (0, 50)), line((10, 10), (50, 10)), np.zeros((1, 2))],
              conn=np.array([(0, 1), (0, 2)]), curves=[line((0, 0), (0, 10)), line((0, 0), (10, 10))])
    roads, succ, curves = road_graph(gt)
    assert len(roads) == 3 and succ == {0: [1, 2], 1: [], 2: []} and set(curves) == {(0, 1), (0, 2)}, (succ, list(curves))
    t = targets(roads, curves)
    cell = lambda x, y: (int(x + HALF), int(y + HALF))                  # noqa: E731
    assert t.shape == (CHANNELS, 100, 100) and t[ON_T][cell(0.5, -30.5)] == 1 and t[ON_T][cell(5.5, -30.5)] == 0
    assert t[DIR_T][(4,) + cell(0.5, -30.5)] > 0.9 and t[DIR_T][(12,) + cell(0.5, -30.5)] == 0, "travel north: bin 4 of 16"
    assert t[ENTRY_T][49:51, 0].max() == 1 and t[FORK_T][cell(0.5, 0.5)] > 0.6 and t[FORK_T][cell(0.5, -30.5)] < 0.01
    assert abs(t[OFF_T][(0,) + cell(0.5, -30.5)] + 0.5) < 1e-3, "the offset goes to the line"
    assert turn_classes(0, [1, 2], roads, curves) == [1, 2], "straight and right"
    p = sample_paths(roads, succ, curves, 200, np.random.default_rng(0))
    assert p["ok"].all() and np.isfinite(p["pts"]).all()
    forked = p["dpos"][:, 0] < 1e5
    assert forked.sum() > 20 and (p["davail"][forked, 0] == [0, 1, 1]).all() and set(p["dpick"][forked, 0]) == {1, 2}
    assert sample_paths([], {}, {}, 3, np.random.default_rng(0))["ok"].sum() == 0
    assert (p["mpos"] > 1e5).all(), "a fork is no merge"
    # two roads that run into a third: every path over the join carries the merge where the third begins (its start, 10 m of way after the first's end)
    join = dict(roads=[line((0, -40), (0, -10)), line((-10, -40), (-10, -10)), line((0, 0), (0, 40))], conn=np.array([(0, 2), (1, 2)]),
                curves=[line((0, -10), (0, 0)), line((-10, -10), (0, 0))])
    jr, js, jc = road_graph(join)
    pj = sample_paths(jr, js, jc, 200, np.random.default_rng(1))
    over = pj["n"] > 60                                                 # a path that reaches the third road
    at = pj["mpos"][:, 0]
    assert over.sum() > 20 and (at[over] < 1e5).all() and (pj["mpos"][:, 1:] > 1e5).all() and (pj["dpos"] > 1e5).all(), "one merge per path over the join, no fork"
    here = np.array([pj["pts"][i, int(round(at[i]))] for i in np.flatnonzero(over)])
    assert np.abs(here - (0.0, 0.0)).max() < 1.0, ("the merge lies where the third road begins", np.abs(here).max())
    # the lane form: touching pieces get a one-point way, a gap a straight one, a successor outside the frame none
    a = dict(id="a", pts=line((0, -20), (0, 0)), succ=["b", "c", "gone"])
    b = dict(id="b", pts=line((0, 0), (0, 20)), succ=[])
    c = dict(id="c", pts=line((2, 1), (20, 1)), succ=[])
    g = lane_graph(dict(pieces=[a, b, c]))
    assert g["conn"].tolist() == [[0, 1], [0, 2]] and len(g["curves"][0]) == 1 and len(g["curves"][1]) >= 3, g
    assert targets(*road_graph(lane_graph(dict(pieces=[a, b])))[::2])[DIR_T][0].max() == 0, "pieces that touch paint no direction of their own"
    lr, ls, lc = road_graph(g)
    way, s = car_start(lr)
    assert way == 0 and abs(s - 20.0) < 1e-6 and car_start([lr[2]]) is None, (way, s)
    for k, back in ((1, False), (2, False), (3, False), (0, True), (1, True), (3, True)):
        q = quarter_graph(lr, ls, lc, k)
        q = backward_graph(*q) if back else q
        found = car_start(q[0], ahead=car_ahead(k, back))
        assert found is not None and found[0] == 0 and abs(found[1] - (0.0 if back else 20.0)) < 1e-6, ("the car keeps its way in a turned frame", k, back, found)
    p = sample_paths(lr, ls, lc, 50, np.random.default_rng(0), ego=1.0)
    starts = np.array([[np.interp(p["s0"][i], arclength(x), x[:, d]) for d in (0, 1)] for i, x in enumerate(p["pts"][k, : p["n"][k]] for k in range(50))])
    assert np.abs(starts).max() < 0.6, ("every path begins under the car (a resampled corner is cut by a few tenths)", np.abs(starts).max())
    print("road_targets selftest ok")


if __name__ == "__main__":
    _selftest()
