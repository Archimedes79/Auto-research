"""Tests of the road pixel maps (road_pixel.py).  python -m GtGenerator selftest --only road_pixel

Data-free: a made-up road level with known maps (a road that forks into a straight way and a right turn: the cells on the lines, the offset to the line, the direction bin of
travel north, the entry heat at the start of the first road and the fork heat at its end), the ambiguity channel (two antiparallel lines 1 m apart), a road level with a road
of one point and ways that must be dropped (the same maps as the cleaned level), an event beyond the window, empty and degenerate road levels, a graph of another frame
refused, a digest of the made-up cases pinned to ROAD_PIXEL_VERSION, and `load` on a made-up road store.
With nuScenes mini: the road level made from real lane graphs gives maps whose cells, offsets and directions agree with the lines they are made from, and a digest of the maps of 10
real keyframes is pinned to ROAD_PIXEL_VERSION: the digest of the code that made the maps in the lane problem, from the same road levels.
"""
import gzip
import hashlib
import os
import pickle
import tempfile

import numpy as np

from . import road_pixel as RP

ON, OFF, ONE, DIR, ENTRY, FORK = 0, slice(1, 3), 3, slice(4, 20), 20, 21


def _line(a, b):
    return np.linspace(a, b, int(np.hypot(*np.subtract(b, a))) + 1)


def _fork_level():
    return dict(frame="lane", half=50.0, roads=[_line((0, -50), (0, 0)), _line((0, 10), (0, 50)), _line((10, 10), (50, 10)), np.zeros((1, 2))],
                conn=np.array([(0, 1), (0, 2)]), curves=[_line((0, 0), (0, 10)), _line((0, 0), (10, 10))])


def _antiparallel():
    return dict(roads=[_line((0.0, -40), (0.0, 40)), _line((1.0, 40), (1.0, -40))], conn=np.zeros((0, 2), int), curves=[])


def fork():
    t = RP.build(_fork_level())
    cell = lambda x, y: (int(x + 50), int(y + 50))
    assert t.shape == (22, 100, 100) and t.dtype == np.float32 and len(RP.ROAD_PIXEL_CHANNELS) == 22 and RP.ROAD_PIXEL_BINS == 16
    assert t[ON][cell(0.5, -30.5)] == 1 and t[ON][cell(5.5, -30.5)] == 0, "on the line, not beside it"
    assert t[DIR][(4,) + cell(0.5, -30.5)] > 0.9 and t[DIR][(12,) + cell(0.5, -30.5)] == 0, "travel north: bin 4 of 16"
    assert t[ENTRY][49:51, 0].max() == 1 and t[FORK][cell(0.5, 0.5)] > 0.6 and t[FORK][cell(0.5, -30.5)] < 0.01, "entry at the first road's start, fork at its end"
    assert abs(t[OFF][(0,) + cell(0.5, -30.5)] + 0.5) < 1e-3, "the offset goes to the line"
    assert t[ONE][cell(0.5, -30.5)] == 1, "a single line: one way"
    assert (t[ENTRY] > 0.99).sum() >= 1 and set(np.unique(t[ON])) == {0.0, 1.0} and t.min() >= -1.5 and t.max() <= 1.5
    names = RP.ROAD_PIXEL_CHANNELS
    assert names[:4] == ("on", "off_x", "off_y", "one_way") and names[4] == "dir_0" and names[19] == "dir_15" and names[20:] == ("entry", "fork")
    return "on the lines, offset, direction bin, entry and fork heat, channel names"


def ambiguity():
    t = RP.build(_antiparallel())
    cell = lambda x, y: (int(x + 50), int(y + 50))
    assert t[ON][cell(0.5, 0.5)] == 1 and t[ONE][cell(0.5, 0.5)] == 0, "two lines of opposite directions through one cell: not one way"
    assert t[ONE][cell(0.5, 0.5)] == 0 and t[DIR][(4,) + cell(0.5, 0.5)] > 0.9 and t[DIR][(12,) + cell(0.5, 0.5)] > 0.9, "both directions are present"
    lone = RP.build(dict(roads=[_line((0.0, -40), (0.0, 40))], conn=np.zeros((0, 2), int), curves=[]))
    assert lone[ONE][cell(0.5, 0.5)] == 1 and lone[DIR][(12,) + cell(0.5, 0.5)] == 0
    return "the one-way channel and the direction bins see both directions of a cell"


def dropped():
    level = _fork_level()
    cleaned = dict(frame="lane", half=50.0, roads=level["roads"][:3], conn=np.array([(0, 1), (0, 2)]), curves=level["curves"])
    messy = dict(level, roads=level["roads"] + [np.zeros((1, 2))], conn=np.array([(0, 1), (0, 2), (0, 0), (0, 3), (3, 1)]),
                 curves=level["curves"] + [_line((0, 0), (5, 5))] * 3)
    assert np.array_equal(RP.build(level), RP.build(cleaned)), "a road of one point is dropped"
    assert np.array_equal(RP.build(messy), RP.build(cleaned)), "a way from a road to itself and ways that touch a dropped road are dropped"
    far = dict(roads=[_line((0, -60), (0, -20))], conn=np.zeros((0, 2), int), curves=[])
    assert RP.build(far)[ENTRY].max() == 0, "an event beyond the window (51 m) gives no heat"
    near = dict(roads=[_line((0, -50), (0, -20))], conn=np.zeros((0, 2), int), curves=[])
    assert RP.build(near)[ENTRY].max() == 1
    return "dropped roads and ways, an event beyond the window"


def degenerate():
    for road in (dict(roads=[], conn=np.zeros((0, 2), int), curves=[]), dict(roads=[np.zeros((1, 2))], conn=[], curves=[]), dict(roads=[np.zeros((0, 2))], conn=[], curves=[])):
        t = RP.build(road)
        assert t.shape == (22, 100, 100) and not t.any(), road
    for bad in (dict(_fork_level(), frame="ego"), dict(_fork_level(), half=60.0), dict(_fork_level(), half=40.0)):
        try:
            RP.build(bad)
        except ValueError as e:
            assert "lane frame" in str(e), e
        else:
            raise AssertionError("another frame or window")
    assert RP.build(dict(_fork_level(), half=None)).any(), "a road level without a window size is the rig's"
    return "empty and degenerate road levels give zeros, another frame is refused"


def edges():
    """the rules at their edges, each found by a mutant of the code: the 40 degree limit of the one-way channel, the weights of the two direction bins of a heading, an entry
    just inside and just outside the window, a way after a dropped road, a way of one point"""
    cell = lambda x, y: (int(x + 50), int(y + 50))                                          # noqa: E731
    north = _line((0.0, -40), (0.0, 40))

    def crossing(deg):
        a = np.radians(deg)
        return dict(roads=[north, _line((-30 * np.sin(a), -30 * np.cos(a)), (30 * np.sin(a), 30 * np.cos(a)))], conn=np.zeros((0, 2), int), curves=[])
    assert RP.build(crossing(30))[ONE][cell(0.5, 0.5)] == 1 and RP.build(crossing(50))[ONE][cell(0.5, 0.5)] == 0, "two lines 30 degrees apart are one way, 50 degrees are not"

    def heading(bins):
        phi, s = bins * 2 * np.pi / 16, np.linspace(-30, 30, 121)
        return dict(roads=[np.stack([s * np.cos(phi), s * np.sin(phi)], 1)], conn=np.zeros((0, 2), int), curves=[])
    for bins, want in ((4.75, {4: 0.4, 5: 1.0}), (4.25, {4: 1.0, 5: 0.4}), (4.5, {4: 0.8, 5: 0.8}), (-0.25, {15: 0.4, 0: 1.0})):
        got = RP.build(heading(bins))[DIR][(slice(None),) + cell(0.5, 0.5)]
        assert np.allclose(got, [want.get(b, 0.0) for b in range(16)], atol=1e-3), f"a heading {bins} bins on: weights 1.6 (1 - frac), 1.6 frac, at most 1 ({got.round(2)})"
    # an entry at 50.5 m is inside (the window and one metre), at 51.5 m outside
    assert RP.build(dict(roads=[_line((0, -50.5), (0, -20))], conn=np.zeros((0, 2), int), curves=[]))[ENTRY][49:51, 0].max() == 1
    assert RP.build(dict(roads=[_line((0, -51.5), (0, -20))], conn=np.zeros((0, 2), int), curves=[]))[ENTRY].max() == 0
    # a way is kept with the numbers of the roads that are kept: a dropped road in front changes none
    level = _fork_level()
    lead = dict(roads=[np.zeros((1, 2))] + level["roads"][:3], conn=np.array([(1, 2), (1, 3)]), curves=level["curves"], frame="lane", half=50.0)
    assert np.array_equal(RP.build(lead), RP.build(dict(level, roads=level["roads"][:3]))), "a way after a dropped road"
    # a way whose curve has one point draws nothing (but still leads into its road)
    one = dict(roads=[_line((0, -50), (0, 0)), _line((0, 10), (0, 50))], conn=np.array([(0, 1)]), curves=[np.zeros((1, 2))])
    plain = RP.build(dict(one, conn=np.zeros((0, 2), int), curves=[]))
    assert np.array_equal(RP.build(one)[:ENTRY], plain[:ENTRY]) and plain[ENTRY][48:52, 58:62].max() == 1 and RP.build(one)[ENTRY][48:52, 58:62].max() == 0
    return "the one-way limit, the weights of the direction bins, entries at the window's edge, a way after a dropped road, a way of one point"


PINS = {"1": "5dc1f0a474"}         # p1 is the output of `net/prep/road_targets.targets` of the lane problem as it was before the maps moved here (the same digest, 2026-12-02)


def pinned():
    """the made-up cases give the road pixel maps pinned to ROAD_PIXEL_VERSION: other output is another version"""
    h = hashlib.sha1()
    for road in (_fork_level(), _antiparallel(), dict(_fork_level(), conn=np.array([(0, 1), (0, 2)])[:1], curves=_fork_level()["curves"][:1])):
        h.update(np.round(RP.build(road).astype(float) * 1e4).astype(np.int32).tobytes())
    got = h.hexdigest()[:10]
    assert PINS.get(RP.ROAD_PIXEL_VERSION) == got, f"road pixel maps p{RP.ROAD_PIXEL_VERSION}: the made-up cases give {got}, pinned {PINS.get(RP.ROAD_PIXEL_VERSION)}: bump ROAD_PIXEL_VERSION and pin it"
    return f"p{RP.ROAD_PIXEL_VERSION} = {got}"


def deterministic():
    assert np.array_equal(RP.build(_fork_level()), RP.build(_fork_level()))
    return "the same road level, the same maps"


def helpers():
    """the helpers are the road level's (road_level.py): one rule for headings and arc lengths in the tool"""
    from . import road_level as RL
    rng = np.random.RandomState(5)
    for n in (2, 5, 40):
        x = np.cumsum(rng.uniform(-1, 1, (n, 2)), axis=0)
        assert np.allclose(RP._heading(x), RL._heading(x)) and np.allclose(RP._arclength(x), np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]))
    return "the same headings as the road level"


def store():
    """load on a made-up road store: the maps of the stored road level, a missing keyframe names the command, only the rig lane_center"""
    from . import road_level
    with tempfile.TemporaryDirectory() as root:
        folder = road_level.store_dir(data=root)
        os.makedirs(folder)
        token, level = "a" * 32, dict(_fork_level(), sample="a" * 32)
        with gzip.open(os.path.join(folder, token + ".pkl.gz"), "wb") as f:
            pickle.dump(level, f)
        assert np.array_equal(RP.load(token, data=root), RP.build(level))
        try:
            RP.load("b" * 32, data=root)
        except FileNotFoundError as e:
            assert "generate-road" in str(e), e
        else:
            raise AssertionError("a keyframe without a road level")
        assert RP.signature() == road_level.signature() + "-p" + RP.ROAD_PIXEL_VERSION == RP.signature("lane_center")
        for call in (lambda: RP.signature("bev_fusion"), lambda: RP.load(token, rig="bev_fusion", data=root)):
            try:
                call()
            except ValueError as e:
                assert "lane_center" in str(e), e
            else:
                raise AssertionError("the road pixel maps are made for the rig lane_center only")
    return "made from the stored road level; the signature names road level and version; another rig is refused"


def toy():
    return "; ".join(f() for f in (fork, ambiguity, dropped, edges, degenerate, deterministic, helpers, pinned, store))


REAL_PINS = {"1": "a4acfb0199"}   # p1 is the output of `net/prep/road_targets.targets` on the road levels of scene-0061 (every 4th keyframe) before the maps moved here (the same digest, 2026-12-02)


def real_digest(levels, build):
    """sha1 over the maps of every road level: `build` is this module's `RP.build`, or a shim over the old targets code"""
    h = hashlib.sha1()
    for road in levels:
        h.update(np.round(np.asarray(build(road), float) * 1e6).astype(np.int64).tobytes())
    return h.hexdigest()[:10]


def mini(root):
    """the road level of real lane graphs: the maps agree with the lines they are made from, and they are pinned to ROAD_PIXEL_VERSION"""
    from . import lane_gt
    from . import road_level as RL
    from .suite import scene_tokens
    from scipy.spatial import cKDTree
    tokens = scene_tokens("scene-0061", "v1.0-mini", dataroot=root)[::4]
    maker = lane_gt.LaneGT(root, "v1.0-mini", scenes=["scene-0061"])
    levels = [RL.build(maker.graph(t)) for t in tokens]
    got = real_digest(levels, RP.build)
    assert REAL_PINS.get(RP.ROAD_PIXEL_VERSION) == got, f"road pixel maps p{RP.ROAD_PIXEL_VERSION}: the real road levels give {got}, pinned {REAL_PINS.get(RP.ROAD_PIXEL_VERSION)}: bump ROAD_PIXEL_VERSION and pin it"
    cells = 0
    for road in levels:
        m = RP.build(road)
        assert m.shape == (22, 100, 100) and set(np.unique(m[ON])) <= {0.0, 1.0} and m[ENTRY].max() <= 1.0 and m[FORK].max() <= 1.0
        on = m[ON] > 0
        assert not m[OFF][:, ~on].any() and not m[DIR][:, ~on].any() and not m[ONE][~on].any(), "offset, direction and one-way only where on"
        roads_, curves_ = RP._graph(road)
        lines = [RP._resample(x, 0.5) for x in roads_ + list(curves_.values()) if len(x) >= 2]
        if on.any():
            X = np.concatenate(lines)
            ij = np.argwhere(on)
            centre = np.stack([ij[:, 0] + 0.5 - 50, ij[:, 1] + 0.5 - 50], 1)
            d = cKDTree(X).query(centre)[0]
            assert d.max() < RP.NEAR and np.allclose(np.linalg.norm(m[OFF][:, on].T, axis=1), d, atol=1e-4), "an on cell lies within 1.5 m of a line and its offset is the distance"
            cells += int(on.sum())
    assert cells, "the mini frames have road cells"
    return f"{len(tokens)} road levels of real lane graphs: {cells} road cells, offsets are the distances to the lines"
