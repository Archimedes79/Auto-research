"""The targets of the road nodes (E473): the road-level ground truth of a frame as SLOTS, one per cell of the pyramid's 4 m grid and travel sector, the links
between the slots, and the roads themselves as samples.

    t = slot_targets(roads, succ, curves)    # roads, succ, curves = road_targets.road_graph(GtGenerator.load_road(token)) -> dict of CPU tensors
    t = targets_of_token(token)              # the same from a sample token (what `lane_live_data.LiveData(rnodes=True)` makes in the loader's workers)
    rt = stack([t, ...])                     # the batch that the loss reads (`net/loss/loss_road_nodes.py`): the DENSE keys stacked, the others one list per key

Frame and axes as the pyramid: x right, y forward, |x|, |y| <= 50 m, 25 x 25 cells of 4 m, cell = ix * 25 + iy. A slot = cell * 4 + sector, the sector the
travel heading in quarters of a turn: 0 = +x, 1 = +y, 2 = -x, 3 = -y, each +- 45 degrees. Lines: every road and every connection curve, a sample every 0.5 m.
    exist (2500,)       1 where a line sample of that sector lies in that cell
    off (2500, 2)       m, from the cell centre to the mean of the slot's samples
    dirv (2500, 2)      the unit mean of their headings
    type (2500,) long   `lane_tokcache.TYPES`: 0 empty, 1 plain, else from the road graph's events: at a road's END fork (two or more successors), entry (a
                        connection way to a successor), boundary (no successor); at its START merge (two or more predecessors), exit (a connection way from a
                        predecessor), boundary (no predecessor). Several events in one slot: the priority of `lane_tokcache.types_of`. A connection way has more
                        than two points; two points are a meet of the two roads, which is neither an entry nor an exit
    links (L, 2) long   slot -> slot, in the order in which a line visits the slots; a connection leads from its road's last slot through its curve to the next
                        road's first
    links2 (L2, 2)      "two further": a -> c where a -> b -> c and a has no direct link to c
    samples (M, 4)      x, y, hx, hy of every line sample, also those outside the window
A sample without a heading (a curve of length 0: two roads meet in one point) has no sector: it is left out, and such a connection links its roads directly.
Tested by net/tests/test_road_nodes.py.
"""
import numpy as np
import torch

import GtGenerator
from lane_center.net.prep import lane_tokcache as LC
from lane_center.net.prep import road_targets as RT

GRID, CELL, HALF = 25, 4.0, RT.HALF                                  # cells per side, their side (m), the window |x|, |y| <= HALF
SECTORS = 4
SLOTS = GRID * GRID * SECTORS
STEP = 0.5                                                           # m between two samples of a line
DENSE, LISTS = ("exist", "off", "dirv", "type"), ("links", "links2", "samples")


def slot_centres():
    """(SLOTS, 2) float32: the centre of every slot's cell"""
    c = -HALF + (torch.arange(GRID, dtype=torch.float32) + 0.5) * CELL
    return torch.stack([c.repeat_interleave(GRID), c.repeat(GRID)], 1).repeat_interleave(SECTORS, 0)


def _line(x):
    """one road or curve -> (its samples every STEP m (n, 2), their unit headings (n, 2)); a sample without a heading is left out"""
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    x = RT.resample(x, STEP)
    h = RT.heading(x)
    ok = np.linalg.norm(h, axis=1) > 0.5
    return x[ok], h[ok]


def _slot_of(x, h):
    """samples (n, 2) and their headings -> (n,) the slot of each, -1 outside the window"""
    ij = np.clip(np.floor((x + HALF) / CELL), 0, GRID - 1).astype(int)
    sector = np.floor(np.arctan2(h[:, 1], h[:, 0]) / (2 * np.pi) * SECTORS + 0.5).astype(int) % SECTORS
    return np.where((np.abs(x) <= HALF).all(1), (ij[:, 0] * GRID + ij[:, 1]) * SECTORS + sector, -1)


def _event_flags(ends, succ, curves):
    """ends = per road the (first, last) slot of its samples (-1: outside or none) -> (SLOTS, 8) bool in the order of `lane_tokcache.FLAGS`: the road graph's
    events (module docstring). A connection of two points or fewer is a MEET of the two roads (`GtGenerator.road_level`), no way across an intersection: it
    makes neither an entry nor an exit"""
    pred = [[a for a in succ if b in succ[a]] for b in range(len(ends))]
    way = lambda a, b: len(curves.get((a, b), ())) > 2  # noqa: E731
    flags = np.zeros((SLOTS, len(LC.FLAGS)), bool)
    for r, (first, last) in enumerate(ends):
        events = ((last, "split", len(succ[r]) >= 2), (first, "merge", len(pred[r]) >= 2),
                  (last, "stop", any(way(r, b) for b in succ[r])), (first, "exit", any(way(a, r) for a in pred[r])),
                  (last, "end", not succ[r]), (first, "start", not pred[r]))
        for slot, flag, happens in events:
            if happens and slot >= 0:
                flags[slot, LC.FLAGS.index(flag)] = True
    return flags


def two_step(links):
    """a set of (a, b) -> the pairs two links apart that are not linked directly"""
    after = {}
    for a, b in links:
        after.setdefault(a, set()).add(b)
    return {(a, c) for a, b in links for c in after.get(b, ()) if c != a} - set(links)


def slot_targets(roads, succ, curves):
    """the road graph of a frame (`road_targets.road_graph`) -> the dict of the module docstring"""
    keys = list(curves)
    lines = [_line(x) for x in list(roads) + [curves[k] for k in keys]]
    count, pos, head = np.zeros(SLOTS), np.zeros((SLOTS, 2)), np.zeros((SLOTS, 2))
    seqs, ends = [], []                                              # per line: the slots it visits in order (-1: outside); per road: its first and last slot
    for i, (x, h) in enumerate(lines):
        key = _slot_of(x, h)
        on = key >= 0
        np.add.at(count, key[on], 1), np.add.at(pos, key[on], x[on]), np.add.at(head, key[on], h[on])
        seqs.append(key[np.r_[True, np.diff(key) != 0]].tolist() if len(key) else [])
        if i < len(roads):
            ends.append((int(key[0]), int(key[-1])) if len(key) else (-1, -1))
    chains = seqs + [seqs[a][-1:] + seqs[len(roads) + k] + seqs[b][:1] for k, (a, b) in enumerate(keys)]
    links = {(u, v) for c in chains for u, v in zip(c, c[1:]) if u >= 0 and v >= 0 and u != v}
    got = count > 0
    off, dirv = np.zeros((SLOTS, 2), np.float32), np.zeros((SLOTS, 2), np.float32)
    off[got] = pos[got] / count[got, None] - slot_centres().numpy()[got]
    dirv[got] = head[got] / np.maximum(np.linalg.norm(head[got], axis=1, keepdims=True), 1e-9)
    kind = np.where(got, LC.types_of(_event_flags(ends, succ, curves)), 0)
    samples = np.concatenate([np.concatenate(p, 1) for p in lines] or [np.zeros((0, 4))])
    pairs = lambda s: torch.tensor(sorted(s), dtype=torch.long).reshape(-1, 2)  # noqa: E731
    return dict(exist=torch.from_numpy(got.astype(np.float32)), off=torch.from_numpy(off), dirv=torch.from_numpy(dirv), type=torch.from_numpy(kind.astype(np.int64)),
                links=pairs(links), links2=pairs(two_step(links)), samples=torch.from_numpy(samples.astype(np.float32)))


def targets_of_token(token):
    return slot_targets(*RT.road_graph(GtGenerator.load_road(token)))


def stack(items):
    return dict({k: torch.stack([t[k] for t in items]) for k in DENSE}, **{k: [t[k] for t in items] for k in LISTS})
