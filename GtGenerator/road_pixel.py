"""The pixel maps of the road-level GT: the dense 1 m rasters of a road level (`road_level.py`), derived from a stored road level.

    import GtGenerator
    maps = GtGenerator.road_pixel_maps(road)          # (CHANNELS, 100, 100) float32, see below; deterministic, a few ms a keyframe
    maps = GtGenerator.load_road_pixel_maps(token)    # the same from the stored road level of a keyframe

`road` is a road level as `load_road` / `build_road_level` give it (frame and window of the lane graph: x right, y forward, |x|, |y| <= 50 m): lines per direction of
travel and one curve per way through a crossing. A road of fewer than two points is dropped with the ways that touch it, a way from a road to itself is dropped.
The maps (`ROAD_PIXEL_CHANNELS`, 4 + 16 + 2 = 22 channels, row = x, column = y, cell (i, j) of 1 m has its centre at -50 + (i + 0.5), -50 + (j + 0.5)):
    on         1 where a road line or a way lies within 1.5 m of the cell centre (cKDTree over the lines resampled every 0.5 m, 32 nearest points at most)
    off_x, off_y   metres from the cell centre to the nearest point of the line, where "on"
    one_way    1 where no line through the cell (within 1.8 m) runs more than 40 degrees away from the nearest one, where "on": the places where the direction is
               not ambiguous
    dir_0 .. dir_15   the directions of travel present at the cell in 16 soft bins of 22.5 degrees (bin = angle / 2 pi * 16; a fractional bin gives its two
               neighbours the weights 1 - f and f, times 1.6, clipped to 1; the maximum over the lines), where "on"
    entry      a Gaussian heat (sigma 1.2 m, 1 at the event's cell) at the start of every road that no way leads into (an event beyond 51 m is skipped)
    fork       the same at the end of every road from which two or more ways lead on
Empty or degenerate road levels give zeros. A road level of another frame or window (the rig bev_fusion) is refused.

The pixel maps of the road level are DERIVED from the stored road level and not stored: `ROAD_PIXEL_VERSION` names this product and `signature()` is
"<road signature>-p<version>" (the road signature is "<lane signature>-r<road version>"). Bump the version when the output changes (the selftest pins a digest of its
made-up cases to it: road_pixel_selftest.py). The lane-level counterpart is `pixel_map.py`.

    python -m GtGenerator selftest --only road_pixel
"""
import numpy as np
from scipy.spatial import cKDTree

ROAD_PIXEL_VERSION = "1"
ROAD_PIXEL_BINS = 16
ROAD_PIXEL_CHANNELS = ("on", "off_x", "off_y", "one_way") + tuple(f"dir_{i}" for i in range(ROAD_PIXEL_BINS)) + ("entry", "fork")
HALF = 50.0                                                   # the window of the lane frame
NEAR = 1.5                                                    # m: a cell this close to a road line is on it
_ON, _OFF, _ONE, _DIR, _ENTRY, _FORK = 0, slice(1, 3), 3, slice(4, 4 + ROAD_PIXEL_BINS), 4 + ROAD_PIXEL_BINS, 5 + ROAD_PIXEL_BINS
_GRID = np.stack(np.meshgrid(np.arange(100) + 0.5 - HALF, np.arange(100) + 0.5 - HALF, indexing="ij"), -1).reshape(-1, 2)


def _heading(x):
    h = np.gradient(x, axis=0)
    return h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9)


def _arclength(x):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))])


def _resample(x, step=1.0):
    s = _arclength(x)
    t = np.linspace(0, s[-1], max(int(round(s[-1] / step)), 1) + 1)
    return np.stack([np.interp(t, s, x[:, 0]), np.interp(t, s, x[:, 1])], 1)


def _graph(road):
    """a road level -> (roads [(n, 2)], curves {(a, b): (m, 2)}): the roads of two points or more, the ways between two different kept roads"""
    roads, new = [], {}
    for k, r in enumerate(road["roads"]):
        if len(r) >= 2:
            new[k] = len(roads)
            roads.append(np.asarray(r, float))
    curves = {}
    for (a, b), c in zip(np.asarray(road["conn"]).reshape(-1, 2).tolist(), road["curves"]):
        if a in new and b in new and a != b:
            curves[(new[a], new[b])] = np.asarray(c, float)
    return roads, curves


def _events(roads, curves):
    """-> (entries: the starts of the roads nothing leads into, forks: the ends of the roads two or more lead on from), each (n, 2)"""
    into = {b for _, b in curves}
    outs = {}
    for a, _ in curves:
        outs[a] = outs.get(a, 0) + 1
    entry = [r[0] for i, r in enumerate(roads) if i not in into]
    fork = [roads[a][-1] for a, n in outs.items() if n >= 2]
    return np.array(entry).reshape(-1, 2), np.array(fork).reshape(-1, 2)


def build(road):
    """the pixel maps of a road level (module docstring) -> (22, 100, 100) float32. ValueError for a road level of another frame or window than the Spurmitte rig's"""
    half = road.get("half")
    if road.get("frame", "lane") != "lane" or (half is not None and float(half) != HALF):
        raise ValueError(f"the road pixel maps are made for the lane frame and the window |x|, |y| <= {HALF:g} m (the rig lane_center), not for frame "
                         f"{road.get('frame')!r} with half {half}")
    roads, curves = _graph(road)
    n = len(ROAD_PIXEL_CHANNELS)
    t = np.zeros((n, 100, 100), np.float32)
    flat = t.reshape(n, -1)
    lines = [_resample(x, 0.5) for x in list(roads) + list(curves.values()) if len(x) >= 2]
    if lines:
        X = np.concatenate(lines)
        H = np.concatenate([_heading(x) for x in lines])
        d, j = cKDTree(X).query(_GRID, k=32, distance_upper_bound=NEAR + 0.3)
        on = np.nonzero(d[:, 0] < NEAR)[0]
        flat[_ON, on] = 1
        flat[_OFF, on] = (X[j[on, 0]] - _GRID[on]).T
        dd, jj = d[on], j[on]
        ok = np.isfinite(dd)
        h = H[np.where(ok, jj, 0)]
        flat[_ONE, on] = ~(ok & ((h * h[:, :1]).sum(-1) < np.cos(np.radians(40)))).any(1)
        ang = np.arctan2(h[..., 1], h[..., 0]) / (2 * np.pi) * ROAD_PIXEL_BINS          # a fractional bin
        lo = np.floor(ang).astype(int) % ROAD_PIXEL_BINS
        frac = ang - np.floor(ang)
        hist = np.zeros((len(on), ROAD_PIXEL_BINS), np.float32)
        rows = np.repeat(np.arange(len(on))[:, None], ang.shape[1], 1)
        for b, w in ((lo, 1 - frac), ((lo + 1) % ROAD_PIXEL_BINS, frac)):
            np.maximum.at(hist, (rows[ok], b[ok]), np.clip(1.6 * w[ok], 0, 1).astype(np.float32))
        flat[_DIR, on] = hist.T
    for ch, pts in zip((_ENTRY, _FORK), _events(roads, curves)):
        for q in pts:
            if np.abs(q).max() > HALF + 1:
                continue
            flat[ch] = np.maximum(flat[ch], np.exp(-((_GRID - q) ** 2).sum(1) / (2 * 1.2**2)))
            flat[ch, int(np.argmin(((_GRID - np.clip(q, -HALF + 0.5, HALF - 0.5)) ** 2).sum(1)))] = 1.0
    return t


def signature(rig="lane_center"):
    """"<road signature>-p<ROAD_PIXEL_VERSION>": what a record that carries road pixel maps names (nothing is stored below this name). Made for the rig lane_center only:
    ValueError for another"""
    from . import road_level
    if rig != "lane_center":
        raise ValueError(f"the road pixel maps are made for the rig lane_center, not {rig!r}")
    return f"{road_level.signature(rig)}-p{ROAD_PIXEL_VERSION}"


def load(token, rig="lane_center", data=None):
    """the pixel maps of the stored road level of a keyframe (`data` = another store root, as `load_road`). FileNotFoundError names the command that makes the road level"""
    from . import road_level
    signature(rig)                                                  # the rig is checked before a file is read
    return build(road_level.load(token, rig=rig, data=data))
