"""What the road head learns from (D199): the road-level ground truth of the GT tool (`GtGenerator.load_road`: roads, one line per direction of travel, and
one curve per pair of roads through a crossing) turned into the 1 m pixel targets and into paths through the road graph for the tracker.

    maps = targets(roads, curves)                            # (CHANNELS, 100, 100) float32: ON, off x, off y, ONE_WAY, BINS directions, ENTRY, FORK
    paths = sample_paths(roads, succ, curves, count, rng)    # count training paths with the decisions at their forks
    roads, succ, curves = road_graph(gt)                     # from the dict of `GtGenerator.load_road`
    data = RoadData("train")                                 # items: x (the frame's features), maps, paths, row

Frame and axes: the lane frame of the lane graph (x right, y forward), 1 m cells, as the pyramid. Self-test: python -P -m lane_center.net.prep.road_targets
"""
import numpy as np
import torch
from scipy.spatial import cKDTree

HALF = 50.0
BINS = 16
CHANNELS = 4 + BINS + 2                                       # on, offset (2), one way, the direction bins, entry heat, fork heat
ON_T, OFF_T, ONE_T, DIR_T, ENTRY_T, FORK_T = 0, slice(1, 3), 3, slice(4, 4 + BINS), 4 + BINS, 5 + BINS
POINTS, DECISIONS = 112, 8                                    # points of a training path (1 m), forks per path
PATHS = 24                                                    # paths per frame in training
NEAR = 1.5                                                    # m: a cell this close to a road line is on it
GRID = np.stack(np.meshgrid(np.arange(100) + 0.5 - HALF, np.arange(100) + 0.5 - HALF, indexing="ij"), -1).reshape(-1, 2)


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


def events(roads, curves):
    """-> (entries: the starts of the roads nothing leads into, forks: the ends of the roads two or more lead on from), each (n, 2)"""
    into = {b for _, b in curves}
    outs = {}
    for a, _ in curves:
        outs[a] = outs.get(a, 0) + 1
    entry = [r[0] for i, r in enumerate(roads) if i not in into]
    fork = [roads[a][-1] for a, n in outs.items() if n >= 2]
    return np.array(entry).reshape(-1, 2), np.array(fork).reshape(-1, 2)


def targets(roads, curves):
    """the 1 m pixel targets (CHANNELS, 100, 100): on a road line (within NEAR), the offset to it, one way only (no line through the cell within 40 deg of
    another's direction), the directions present (16 soft bins), entry and fork heat (a Gaussian, 1 at the event's cell)"""
    t = np.zeros((CHANNELS, 100, 100), np.float32)
    flat = t.reshape(CHANNELS, -1)
    lines = [resample(x, 0.5) for x in list(roads) + list(curves.values()) if len(x) >= 2]
    if lines:
        X = np.concatenate(lines)
        H = np.concatenate([heading(x) for x in lines])
        d, j = cKDTree(X).query(GRID, k=32, distance_upper_bound=NEAR + 0.3)
        on = np.nonzero(d[:, 0] < NEAR)[0]
        flat[ON_T, on] = 1
        flat[OFF_T, on] = (X[j[on, 0]] - GRID[on]).T
        dd, jj = d[on], j[on]
        ok = np.isfinite(dd)
        h = H[np.where(ok, jj, 0)]
        flat[ONE_T, on] = ~(ok & ((h * h[:, :1]).sum(-1) < np.cos(np.radians(40)))).any(1)
        ang = np.arctan2(h[..., 1], h[..., 0]) / (2 * np.pi) * BINS          # a fractional bin
        lo = np.floor(ang).astype(int) % BINS
        frac = ang - np.floor(ang)
        hist = np.zeros((len(on), BINS), np.float32)
        rows = np.repeat(np.arange(len(on))[:, None], ang.shape[1], 1)
        for b, w in ((lo, 1 - frac), ((lo + 1) % BINS, frac)):
            np.maximum.at(hist, (rows[ok], b[ok]), np.clip(1.6 * w[ok], 0, 1).astype(np.float32))
        flat[DIR_T, on] = hist.T
    for ch, pts in zip((ENTRY_T, FORK_T), events(roads, curves)):
        for q in pts:
            if np.abs(q).max() > HALF + 1:
                continue
            flat[ch] = np.maximum(flat[ch], np.exp(-((GRID - q) ** 2).sum(1) / (2 * 1.2**2)))
            flat[ch, int(np.argmin(((GRID - np.clip(q, -HALF + 0.5, HALF - 0.5)) ** 2).sum(1)))] = 1.0
    return t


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


def sample_paths(roads, succ, curves, count, rng, need=52.0):
    """`count` paths through the road graph, from a random place (more often at a road's start and just before a fork): pts (count, POINTS, 2) every 1 m,
    n (count,) the points of each, s0 (count,) where the trace begins on it, end (count,) the way truly ends there, dpos / davail / dpick (count, DECISIONS):
    the forks along it (arclength, which of left / straight / right exist, the one taken), ok (count,) a usable path. A road comes once per path"""
    out = dict(pts=np.zeros((count, POINTS, 2), np.float32), n=np.full(count, 2, np.int64), s0=np.zeros(count, np.float32), end=np.zeros(count, bool),
               dpos=np.full((count, DECISIONS), 1e6, np.float32), davail=np.zeros((count, DECISIONS, 3), np.float32),
               dpick=np.ones((count, DECISIONS), np.int64), ok=np.zeros(count, bool))
    if not roads:
        return out
    lens = np.array([arclength(r)[-1] for r in roads])
    forky = np.array([len(succ[a]) > 1 for a in range(len(roads))])
    p = lens + 20.0 * forky + 1e-3
    p = p / p.sum()
    for i in range(count):
        a = int(rng.choice(len(roads), p=p))
        u = rng.random()
        if u < 0.25:
            s0 = 0.0
        elif u < 0.45 and forky[a]:
            s0 = max(lens[a] - rng.uniform(0, 14), 0.0)                    # just before a fork
        else:
            s0 = rng.uniform(0, max(lens[a] - 1.0, 0.0))
        x, cur, dec, seen = roads[a], a, [], {a}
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
            x = np.concatenate([x, curves[(cur, b)][1:], roads[b][1:]])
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
        out["ok"][i] = len(x) >= 4
    return out


class RoadData(torch.utils.data.Dataset):
    """the frames of a split ("train", "val": the frames of the lane token data, data/splits.json): x the frame's features as the lane head reads them, maps =
    `targets`, the arrays of `sample_paths` (paths=0: none), row. The ground truth is the GT tool's stored road level (`GtGenerator.load_road`)"""

    def __init__(self, split, paths=PATHS, truth=True):
        from lane_center.net.prep import lane_tok_data as LT

        self.td = LT.TokData(split, res=2.0, cache=None, feats=True, tables=False)
        self.split, self.paths, self.truth = split, paths, truth

    def __len__(self):
        return len(self.td)

    @property
    def tokens(self):
        return self.td.tokens

    def __getitem__(self, i):
        import GtGenerator

        item = self.td[i]
        out = dict(x=item["x"], row=item["row"], i=i)
        if self.truth:
            roads, succ, curves = road_graph(GtGenerator.load_road(item["token"]))
            out["maps"] = torch.from_numpy(targets(roads, curves))
            if self.paths:                                      # drawn from torch's generator: a loader's seed (and worker) gives the same paths again
                rng = np.random.default_rng(int(torch.randint(2**62, (1,))))
                out.update({k: torch.from_numpy(v) for k, v in sample_paths(roads, succ, curves, self.paths, rng).items()})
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
    print("road_targets selftest ok")


if __name__ == "__main__":
    _selftest()
