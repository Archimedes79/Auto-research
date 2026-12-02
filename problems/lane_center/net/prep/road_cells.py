"""The road tokens' targets (D200, PLAN_road_tokens.md section 3): the road-level ground truth of a frame as a CELL GRAPH on the pyramid's 4 m grid.

    g = cell_graph(roads, succ, curves)      # roads, succ, curves = road_targets.road_graph(GtGenerator.load_road(token)); dict of float32 numpy arrays
    g = cells_of_token(token)                # the same from a sample token
    rt = stack([g, ...])                     # dict of torch tensors with a leading batch axis: the targets of `loss_context`
    s = cell_statistics(200)                 # gate G1, part 1: the numbers of the cell graph over the first TRAIN frames (`train_tokens`)

Frame and axes: the lane frame (x right, y forward), the window |x|, |y| <= 50 m in 25 x 25 cells of 4 m, origin -50 m, arrays indexed [ix, iy] with
ix = floor((x + 50) / 4), as the pyramid; a point on the far edge of the window is in the last cell. The arrays of `cell_graph`:
    exist (25, 25)      1 where a line sample lies in the cell
    dir (16, 25, 25)    the travel headings of the samples in the cell as 16 soft bins, the formula and the bin convention of `road_targets.targets` (DIR_T: the
                        fractional bin of arctan2(hy, hx) / 2 pi * 16, clip(1.6 w, 0, 1), np.maximum): several bits can stand in one cell
    flags (3, 25, 25)   FORK, MERGE, CROSS (below)
    off (2, 25, 25)     m, from the cell centre to the nearest line sample inside the cell (0 where no line), clipped to +-2
    succ (8, 25, 25)    bit k of cell c is 1 when some line goes from c to c + NEIGH[k] (only neighbours inside the window exist)
Lines: every road in its direction of travel and every connection curve (a, b) of `curves`, resampled every 1 m; samples outside the window are dropped and a
line that leaves and comes back is cut there (no edge across the gap). The cells a line visits in order are the edges (consecutive samples are in the same cell or
in 8-neighbours); the last cell of a line and the first of the next line of a connection (road a, its curve, road b) get an edge when they differ and are neighbours.
Flags. A line's VISIT is a run of consecutive samples in one cell, with the cells before and after it. FORK: two visits that go the same way (headings within 45
degrees; one visit with two successors counts too) lead on into two or more different cells; MERGE: the same for the cells they come from; the two directions of a
two-way road go opposite ways, so they are neither (the plain "two successor cells" would flag every cell of a two-way road and every crossing). CROSS: two lines
through the cell whose mean headings in it differ by 45 degrees or more, measured modulo 180 degrees (a two-way road is no crossing). A line without a heading (a
curve of length 0) goes with every other.
`succ` of `cell_graph` is the road graph's own and is not read: the connections are the keys of `curves`.
Self-test (synthetic roads): python -P -m lane_center.net.prep.road_cells
"""
import numpy as np
import torch

from lane_center.net.prep import road_targets as RT

N, CELL, HALF, BINS = 25, 4.0, RT.HALF, RT.BINS                      # cells per side, their side (m), the window |x|, |y| <= HALF, direction bins
NEIGH = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))      # (dix, diy) of the successor bits
FORK, MERGE, CROSS = 0, 1, 2                                         # the rows of `flags`
OFF_MAX = 2.0                                                        # m: the clip of `off`
SAME = float(np.cos(np.radians(45)))                                 # the headings of two lines: dot above SAME = the same way, |dot| below = crossing
MIN_HEAD = 0.5                                                       # a sample whose heading vector is shorter has none (a curve of length 0)


def _step(c, d):
    """the k of NEIGH with cell d = cell c + NEIGH[k] (flat cell indices ix * 25 + iy); None when d is not a neighbour of c"""
    t = (int(d) // N - int(c) // N, int(d) % N - int(c) % N)
    return NEIGH.index(t) if t in NEIGH else None


def _walk(x):
    """one resampled line (n, 2) -> (key (n,): the flat cell index of every sample, -1 outside the window; the visits in order: dict(cell, pred, succ) for each run of
    samples in one cell, pred / succ = the sets of the cell just before / after it on the same cut of the line)"""
    if not len(x):
        return np.zeros(0, int), []
    inside = (np.abs(x) <= HALF).all(1)
    ij = np.minimum(np.floor((x + HALF) / CELL), N - 1).astype(int)
    key = np.where(inside, ij[:, 0] * N + ij[:, 1], -1)
    cut = np.flatnonzero(np.diff(key)) + 1
    visits = []
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(key)]):
        if key[a] < 0:
            continue
        v = dict(cell=int(key[a]), pred=set(), succ=set())
        if a and key[a - 1] >= 0:
            assert _step(key[a - 1], key[a]) is not None, "two samples more than one cell apart"
            v["pred"].add(int(key[a - 1]))
        if b < len(key) and key[b] >= 0:
            assert _step(key[b - 1], key[b]) is not None, "two samples more than one cell apart"
            v["succ"].add(int(key[b]))
        visits.append(v)
    return key, visits


def _build(roads, curves):
    """-> (the cell graph as `cell_graph` returns it, (25, 25) the number of lines with a heading through each cell)"""
    keys = list(curves)
    raw = list(roads) + [curves[k] for k in keys]
    lines = [RT.resample(np.asarray(x, float)) if len(x) >= 2 else np.zeros((0, 2)) for x in raw]
    walks = [_walk(x) for x in lines]
    mine = [[dict(v, line=i) for v in vs] for i, (_, vs) in enumerate(walks)]       # the visits of every line
    visits = [v for vs in mine for v in vs]
    for k, (a, b) in enumerate(keys):                                       # road a -> its curve -> road b: the end of one line to the start of the next
        for i, j in ((a, len(roads) + k), (len(roads) + k, b)):
            (ki, _), (kj, _) = walks[i], walks[j]
            if len(ki) and len(kj) and ki[-1] >= 0 and kj[0] >= 0 and _step(ki[-1], kj[0]) is not None:
                mine[i][-1]["succ"].add(int(kj[0]))
                mine[j][0]["pred"].add(int(ki[-1]))
    empty = np.zeros((0, 2))
    key = np.concatenate([k for k, _ in walks] or [np.zeros(0, int)])
    line = np.repeat(np.arange(len(lines)), np.array([len(x) for x in lines], int))
    pos = np.concatenate(lines or [empty])
    head = np.concatenate([RT.heading(x) if len(x) else empty for x in lines] or [empty])
    on = key >= 0
    key, line, pos, head = key[on], line[on], pos[on], head[on]
    exist, off, flags, succ = np.zeros(N * N), np.zeros((2, N * N)), np.zeros((3, N * N), bool), np.zeros((len(NEIGH), N * N))
    exist[key] = 1
    # off: the sample nearest to the cell centre
    centre = np.stack([key // N, key % N], 1) * CELL + (CELL / 2 - HALF)
    order = np.lexsort((((pos - centre) ** 2).sum(1), key))
    first = order[np.unique(key[order], return_index=True)[1]]
    off[:, key[first]] = np.clip(pos[first] - centre[first], -OFF_MAX, OFF_MAX).T
    # dir: the soft bins of `road_targets.targets`
    good = np.linalg.norm(head, axis=1) > MIN_HEAD
    ang = np.arctan2(head[good, 1], head[good, 0]) / (2 * np.pi) * BINS
    lo = np.floor(ang).astype(int)
    frac = ang - np.floor(ang)
    hist = np.zeros((N * N, BINS))
    for b, w in ((lo % BINS, 1 - frac), ((lo + 1) % BINS, frac)):
        np.maximum.at(hist, (key[good], b), np.clip(1.6 * w, 0, 1))
    # the mean heading of every line in every cell (unit vector; none where the headings cancel)
    pair, inv = np.unique(line[good] * N * N + key[good], return_inverse=True)
    total, count = np.zeros((len(pair), 2)), np.bincount(inv, minlength=len(pair))
    np.add.at(total, inv, head[good])
    length = np.linalg.norm(total, axis=1)
    mean = {int(p): t / n for p, t, n, c in zip(pair, total, length, count) if n >= 0.2 * c}
    # CROSS: two lines through a cell that differ by 45 degrees or more, modulo 180
    through = {}
    for p, u in mean.items():
        through.setdefault(p % (N * N), []).append(u)
    nlines = np.zeros(N * N)
    for c, us in through.items():
        nlines[c] = len(us)
        flags[CROSS, c] = len(us) > 1 and (np.abs(np.array(us) @ np.array(us).T) <= SAME).any()
    # FORK / MERGE: visits of one cell that go the same way
    here = {}
    for v in visits:
        here.setdefault(v["cell"], []).append(v)
    for c, vs in here.items():
        for i, v in enumerate(vs):
            for w in vs[i:]:
                h, g = mean.get(v["line"] * N * N + c), mean.get(w["line"] * N * N + c)
                if h is None or g is None or h @ g > SAME:
                    flags[FORK, c] |= len(v["succ"] | w["succ"]) >= 2
                    flags[MERGE, c] |= len(v["pred"] | w["pred"]) >= 2
    for v in visits:
        for s in v["succ"]:
            succ[_step(v["cell"], s), v["cell"]] = 1
    out = dict(exist=exist.reshape(N, N), dir=hist.T.reshape(BINS, N, N), flags=flags.reshape(3, N, N), off=off.reshape(2, N, N), succ=succ.reshape(len(NEIGH), N, N))
    return {k: a.astype(np.float32) for k, a in out.items()}, nlines.reshape(N, N)


def cell_graph(roads, succ, curves):
    """the cell graph of a frame (module docstring): roads [(n, 2)], succ {a: [b]} (not read), curves {(a, b): (m, 2)} as `road_targets.road_graph` returns them
    -> dict of float32 arrays exist, dir, flags, off, succ"""
    return _build(roads, curves)[0]


def cells_of_token(token):
    """the cell graph of the road-level GT of a sample token"""
    import GtGenerator

    return cell_graph(*RT.road_graph(GtGenerator.load_road(token)))


def stack(items):
    """a list of cell graphs -> dict of torch tensors with a leading batch axis"""
    return {k: torch.from_numpy(np.stack([g[k] for g in items])) for k in items[0]}


def train_tokens(n, every=1):
    """the first `n` of every `every`-th TRAIN keyframe with a stored road level (the order of `lane_tok_data.TokData`, as `road_targets.RoadData("train")` walks them)"""
    import GtGenerator
    from lane_center.net.prep import lane_tok_data as LT

    held = GtGenerator.road_tokens()
    return [t for t in LT.TokData("train", res=2.0, cache=None, feats=False, tables=False).tokens if t in held][::every][:n]


def cell_statistics(n_frames=200, every=1):
    """gate G1, part 1: how full is the cell graph, over the first `n_frames` of every `every`-th TRAIN keyframe with a stored road level (`train_tokens`; consecutive
    frames of a scene look alike, `every` spreads them) -> dict of floats: frames; road_cells = the mean share of the 625 cells with a road; of the cells with a road:
    multi_line (two or more lines through them), succ_mean (successor bits per cell), fork / merge / crossing (the flags), fork_any / merge_any (two or more
    successor / predecessor cells, whatever their direction: the plain reading of FORK / MERGE)"""
    import GtGenerator

    tokens = train_tokens(n_frames, every)
    s = dict(cells=0, multi=0, succ=0, fork=0, merge=0, cross=0, fork_any=0, merge_any=0)
    for t in tokens:
        roads, _, curves = RT.road_graph(GtGenerator.load_road(t))
        g, lines = _build(roads, curves)
        e = g["exist"] > 0
        pred = sum(np.roll(b, d, (0, 1)) for b, d in zip(g["succ"], NEIGH))           # the number of cells that lead into each cell
        s["cells"] += e.sum()
        s["multi"] += (e & (lines >= 2)).sum()
        s["succ"] += g["succ"].sum()
        for k, flag in (("fork", FORK), ("merge", MERGE), ("cross", CROSS)):
            s[k] += (e & (g["flags"][flag] > 0)).sum()
        s["fork_any"] += (e & (g["succ"].sum(0) >= 2)).sum()
        s["merge_any"] += (e & (pred >= 2)).sum()
    n = max(s["cells"], 1)
    return dict(frames=len(tokens), road_cells=float(s["cells"] / max(len(tokens), 1) / (N * N)), multi_line=float(s["multi"] / n), succ_mean=float(s["succ"] / n),
                fork=float(s["fork"] / n), merge=float(s["merge"] / n), crossing=float(s["cross"] / n), fork_any=float(s["fork_any"] / n),
                merge_any=float(s["merge_any"] / n))


def _selftest():
    line = lambda a, b: np.linspace(a, b, int(round(np.hypot(*np.subtract(b, a)))) + 1)  # noqa: E731   straight, a point every 1 m
    cells = lambda g, k: np.argwhere(g[k]).tolist()  # noqa: E731
    north = line((1, -50), (1, 50))
    # a straight road through the window: 25 cells, one direction bit, a successor bit but at the last cell, no flag, the offset to the line
    g = cell_graph([north], {0: []}, {})
    assert {k: v.shape for k, v in g.items()} == dict(exist=(N, N), dir=(BINS, N, N), flags=(3, N, N), off=(2, N, N), succ=(8, N, N))
    assert all(v.dtype == np.float32 for v in g.values())
    assert g["exist"][12].all() and g["exist"].sum() == 25 and not g["flags"].any()
    assert np.allclose(g["dir"][:, 12], np.eye(BINS)[4][:, None], atol=1e-6) and np.allclose(g["dir"].sum(), 25), "travel north: bin 4 of 16"
    assert g["succ"][NEIGH.index((0, 1)), 12, :24].all() and g["succ"].sum() == 24, "a successor everywhere but at the last cell"
    assert np.allclose(g["off"][0, 12], 1.0) and np.allclose(g["off"][1, 12], 0.0) and np.abs(g["off"][:, 0]).sum() == 0, "x is 1 m right of the centre; no road, no offset"
    # the direction bins of the pixel targets: the same road, the pixel and the cell that hold the middle of a diagonal road
    diag = line((-20.2, -30.1), (9.8, 9.9))
    d = cell_graph([diag], {0: []}, {})["dir"][:, 11, 9]
    assert np.allclose(d, RT.targets([diag], {})[RT.DIR_T][:, 44, 39], atol=1e-5) and d[2] == 1 and 0.5 < d[3] < 0.7, "the bins of road_targets.targets"
    # a crossing: the flag at the one cell, no fork or merge (two roads that go different ways), both bits and both successors there
    g = cell_graph([north, line((-50, 1), (50, 1))], {0: [], 1: []}, {})
    assert cells(g, "flags")[0][0] == CROSS and g["flags"].sum() == 1 and cells(g["flags"], CROSS) == [[12, 12]], cells(g, "flags")
    assert g["exist"].sum() == 49 and g["dir"][[0, 4], 12, 12].min() == 1
    assert sorted(np.flatnonzero(g["succ"][:, 12, 12]).tolist()) == sorted([NEIGH.index((0, 1)), NEIGH.index((1, 0))])
    # a fork (a road, two successors by curves) with a point of the road inside every cell clear of the cell edges: the flag at the last cell before the split, none else
    ox, oy = 0.3, 0.1
    roads = [line((ox, oy - 50), (ox, oy)), line((ox, oy + 10), (ox, 49.1)), line((ox + 6, oy + 8), (ox + 30, oy + 40))]
    curves = {(0, 1): line((ox, oy), (ox, oy + 10)), (0, 2): line((ox, oy), (ox + 6, oy + 8))}
    g = cell_graph(roads, {0: [1, 2], 1: [], 2: []}, curves)
    assert cells(g["flags"], FORK) == [[12, 12]] and not g["flags"][MERGE].any() and not g["flags"][CROSS].any(), cells(g, "flags")
    assert sorted(np.flatnonzero(g["succ"][:, 12, 12]).tolist()) == sorted([NEIGH.index((0, 1)), NEIGH.index((1, 1))])
    # the mirrored case: every line the other way round is a merge in the same cell, and the headings are turned by 180 degrees
    m = cell_graph([r[::-1] for r in roads], {}, {(b, a): c[::-1] for (a, b), c in curves.items()})
    assert cells(m["flags"], MERGE) == [[12, 12]] and not m["flags"][FORK].any() and not m["flags"][CROSS].any(), cells(m, "flags")
    assert np.array_equal(m["exist"], g["exist"]) and np.allclose(m["dir"], np.roll(g["dir"], BINS // 2, 0), atol=1e-6)
    # a two-way road: two opposite lines in one cell column are no crossing, no fork, no merge; both directions and both successors stand there
    g = cell_graph([line((1.5, -50), (1.5, 50)), line((-1, 50), (-1, -50))], {0: [], 1: []}, {})
    assert not g["flags"].any() and g["exist"].sum() == 25 and np.allclose(g["dir"][[4, 12], 12], 1.0)
    assert g["succ"][NEIGH.index((0, 1)), 12, :24].all() and g["succ"][NEIGH.index((0, -1)), 12, 1:].all()
    # a line that leaves the window and comes back (two columns that are neighbours): cut, no edge from the first run's last cell to the second run's first
    u = np.concatenate([line((31, 1), (31, 70)), line((31, 70), (35, 70))[1:], line((35, 70), (35, 1))[1:]])
    g = cell_graph([u], {0: []}, {})
    assert g["exist"][20, 12:].all() and g["exist"][21, 12:].all() and g["exist"].sum() == 26
    assert g["succ"][:, 20, 24].sum() == 0 and g["succ"][NEIGH.index((0, 1)), 20, 12:24].all() and g["succ"][NEIGH.index((0, -1)), 21, 13:].all()
    assert g["succ"][NEIGH.index((0, 1)), 21].sum() == 0 and g["succ"].sum() == 12 + 12
    assert cell_graph([line((60, 0), (60, 40))], {0: []}, {})["exist"].sum() == 0, "a road outside the window"
    # a connection: a curve of length 0 at the end of road 0, road 1 starts in the next cell: an edge; two cells apart: none (and no flag in either)
    for start, edge in ((3, 1), (9, 0)):
        a, b = line((1, -50), (1, -1)), line((1, start), (1, 50))
        g = cell_graph([a, b], {0: [1], 1: []}, {(0, 1): np.array([[1.0, -1.0], [1.0, -1.0]])})
        assert g["succ"][NEIGH.index((0, 1)), 12, 12] == edge and not g["flags"].any(), (start, g["succ"][:, 12, 12])
    # a road of one point is dropped by road_graph; an empty frame is zeros
    roads, succ, curves = RT.road_graph(dict(roads=[north, np.zeros((1, 2))], conn=np.zeros((0, 2), int), curves=[]))
    assert len(roads) == 1 and all(np.array_equal(v, cell_graph([north], {0: []}, {})[k]) for k, v in cell_graph(roads, succ, curves).items())
    g = cell_graph([], {}, {})
    assert sorted(g) == ["dir", "exist", "flags", "off", "succ"] and not any(v.any() for v in g.values())
    b = stack([g, cell_graph([north], {0: []}, {})])
    assert b["exist"].shape == (2, N, N) and b["succ"].shape == (2, 8, N, N) and b["exist"].dtype == torch.float32 and b["exist"][1].sum() == 25
    print("road_cells selftest ok")


if __name__ == "__main__":
    _selftest()
