"""Targets of the lane head (E273) from the lane GT of GtGenerator (frame "lane": x right, y forward, |x|, |y| <= 50 m): nodes on a 2 m grid, the links between them, the section
starts, and the oracle that decodes nodes + links back to curves (the representation check of the card, section 3.4).

The node and link table, the sparse map GT, is a product of the GT tool (`GtGenerator.sparse_map`, `sparse_grid_maps`, `sparse_link_scales`, `sparse_link_curves`,
`hermite_curve`; section 3e of its AGENTS.md has the rules of the table and every key). This module keeps the names the lane code, the scorer and the tests use, each one a
call of the tool bound to THIS module's lattice (N, RES: `lattice()` changes them, E346), so there is one definition of the table. The scorer builds the table when it scores:
the tool's `sparse_gt.py` is in the evaluator hash (`evaluation/adapter.EVALUATOR_FILES`).

    nt = node_table(g)                       # g = one lane GT graph (dict); -> nodes, links, counts
    gt = grid_targets(nt)                    # the 50 x 50 maps of the node head: exists, flags, offset, direction, section start, long-link endpoints
    polys = decode(nt)                       # Hermite curves of all links (short: handles chord / 3; long: two handle scales fitted to the GT path between the nodes)
    cov = coverage(polys, g)                 # GT points within 0.3 m of the decoded curves (lane / connector), decoded points within 0.3 m of the GT

The rules (card E273, section 3.3) are in the docstring of the tool's `sparse_gt.py`: all by LOCATION, no matching.
Frame of the maps: row = x, column = y, cell (i, j) has its centre at -50 + 2 (i + 0.5) / -50 + 2 (j + 0.5), as the feature raster of the project.
Run the self-test: python -P -m lane_center.net.prep.qtargets    (the tool's own tests: `python -m GtGenerator selftest --only sparse_gt`)
"""
import contextlib
import os
import sys

import numpy as np

import GtGenerator

N, RES, HALF = 50, 2.0, 50.0
FLAGS = GtGenerator.SPARSE_FLAGS
FI = {f: i for i, f in enumerate(FLAGS)}
SHORT = 8.0
hermite = GtGenerator.hermite_curve


def cell_of(xy):
    return np.clip(np.floor((np.asarray(xy, float) + HALF) / RES).astype(int), 0, N - 1)


def centre_of(cell):
    return -HALF + (np.asarray(cell, float) + 0.5) * RES


def node_table(g, marker_dist=0.0, short=SHORT):
    """-> dict: the node and link table of the lane graph `g` on this module's lattice (keys: the docstring of the tool's `sparse_gt.py`)"""
    return GtGenerator.sparse_map(g, res=RES, marker_dist=marker_dist, short=short)


def grid_targets(nt, n=N):
    """the maps of the node head from a node table: exists (n, n), flags (8, n, n), offset (2, n, n) metres from the cell centre, dirv (2, n, n), sstart (n, n), piece (n, n) int
    (-1 = none), uout / uin (n, n): the node starts / ends a long link"""
    return GtGenerator.sparse_grid_maps(nt, n=n, res=RES)


def link_array(nt):
    """-> (L, 4) int cells (iu, ju, iv, jv) of the links and (L,) bool long"""
    c = nt["cell"]
    return np.concatenate([c[nt["src"]], c[nt["dst"]]], 1).astype(np.int64) if len(nt["src"]) else np.zeros((0, 4), np.int64), nt["long"].copy()


def fit_long_scales(nt, scales=(0.1, 0.25, 0.4, 0.55, 0.7, 0.85)):
    """the two Hermite handle scales (a, b) of every LONG link, fitted to the true path between its two nodes (grid search): (L, 2), NaN for the short links.
    This is what the learned scales of the link head are trained towards"""
    return GtGenerator.sparse_link_scales(nt, scales=scales)


def decode(nt, fit_long=True, fit=None):
    """Hermite curve of every link -> list of (K, 2) arrays; long links: the handle scales are the fitted ones (`fit` = `fit_long_scales(nt)`, computed here if not given), the oracle of what
    the learned scales can reach"""
    return GtGenerator.sparse_link_curves(nt, fit_long=fit_long, fit=fit)


def coverage(polys, g, tol=0.3):
    """-> dict: share of the GT points (lane / connector / all) within `tol` of the decoded curves, share of the decoded points within `tol` of a GT point; the keys `*_1m` the same at 1 m"""
    from scipy.spatial import cKDTree
    gp, kd = [], []
    for p in g["pieces"]:
        q = np.asarray(p["pts"], float)
        k = np.array(["lane"] * len(q), dtype=object)
        for s in p["segments"]:
            k[s["i0"]: s["i1"] + 1] = s["kind"]
        gp.append(q)
        kd.append(k)
    gp, kd = np.concatenate(gp), np.concatenate(kd)
    if not len(polys):
        return dict(all=0.0, lane=0.0, connector=0.0, prec=1.0, all_1m=0.0, lane_1m=0.0, connector_1m=0.0, prec_1m=1.0)
    dec = np.concatenate(polys)
    dg = cKDTree(dec).query(gp)[0]
    dd = cKDTree(gp).query(dec)[0]
    out = {}
    for suf, t in (("", tol), ("_1m", 1.0)):
        r = dg <= t
        out["all" + suf], out["prec" + suf] = float(r.mean()), float((dd <= t).mean())
        for k in ("lane", "connector"):
            out[k + suf] = float(r[kd == k].mean()) if (kd == k).any() else 1.0
    return out


def _piece(pid, pts, kind="lane", succ=(), pred=(), start_open=False, end_open=False, inter=False):
    pts = np.asarray(pts, float)
    return dict(id=pid, piece=pid, part=0, kind=kind, pts=pts, start_open=start_open, end_open=end_open, length=float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()), tokens=[pid],
                succ=list(succ), pred=list(pred), segments=[dict(token=pid, kind=kind, i0=0, i1=len(pts) - 1, in_intersection=inter)], road="r", roads_along=["r"], left=[], right=[],
                opposite=[], lane_count=1, lane_index=0)


def _selftest():
    ys = lambda a, b: np.stack([np.zeros(int((b - a) / 0.5) + 1), np.arange(a, b + 1e-9, 0.5)], 1)
    A = _piece("A", ys(-40, 0), succ=["B", "C"], start_open=True)
    B = _piece("B", ys(0, 40), end_open=True, pred=["A"])
    ang = np.linspace(0, 1, 61)[:, None]
    Cpts = np.concatenate([np.stack([0 * ang[:, 0] + 0, 0 * ang[:, 0]], 1)[:0], np.stack([20 * ang[:, 0] ** 2, 30 * ang[:, 0]], 1)], 0)
    C = _piece("C", Cpts, kind="connector", pred=["A"], end_open=True, inter=True)
    ev = [dict(type="window", io="in", pos=[0.0, -40.0], **{"in": [], "out": ["A"]}, dirs_in=[], dirs_out=[[0, 1]], partial=False),
          dict(type="split", pos=[0.0, 0.0], **{"in": ["A"], "out": ["B", "C"]}, dirs_in=[[0, 1]], dirs_out=[[0, 1], [0, 1]], partial=False),
          dict(type="stop", pos=[0.0, 0.0], on="A", s=40.0, n_succ=2, **{"in": ["A"], "out": ["B", "C"]}, dirs_in=[[0, 1]], dirs_out=[[0, 1], [0, 1]], partial=False),
          dict(type="window", io="out", pos=[0.0, 40.0], **{"in": ["B"], "out": []}, dirs_in=[[0, 1]], dirs_out=[], partial=False),
          dict(type="window", io="out", pos=[float(Cpts[-1, 0]), float(Cpts[-1, 1])], **{"in": ["C"], "out": []}, dirs_in=[[0, 1]], dirs_out=[], partial=False)]
    g = dict(pieces=[A, B, C], events=ev, lines=dict(lane_divider=[], road_divider=[], boundary=[]))
    nt = node_table(g)
    st = nt["stats"]
    assert st["nodes"] >= 20 and nt["flags"][:, FI["split"]].sum() == 1 and nt["flags"][:, FI["stop"]].sum() == 1, st
    assert nt["flags"][:, FI["win_in"]].sum() == 1 and nt["flags"][:, FI["win_out"]].sum() == 2, "window events"
    # the connector C is inside an intersection: no node of it except its window end
    assert (nt["piece"] == 2).sum() == 1, "a suppressed connector keeps only its window event node"
    # the split node belongs to A (the piece that ends there); it has two out-links (to the next node of B and the window node of C)
    m = int(np.where(nt["flags"][:, FI["split"]])[0][0])
    assert nt["piece"][m] == 0 and (nt["src"] == m).sum() == 2, ((nt["src"] == m).sum(), nt["piece"][m])
    assert nt["long"].sum() == 1, "the link over the suppressed connector is the one long link"
    # sections: the first node of each piece is its start
    assert nt["sstart"].sum() == 3 - 1 or nt["sstart"].sum() == 3, nt["sstart"].sum()
    gt = grid_targets(nt)
    assert gt["exists"].sum() == st["nodes"] and gt["uout"].sum() == 1 and gt["uin"].sum() == 1
    assert np.abs(gt["offset"]).max() <= 1.0 + 1e-6, "an offset leaves its cell"
    cov = coverage(decode(nt), g)
    assert cov["lane"] > 0.999 and cov["prec"] > 0.97, cov
    print("qtargets selftest ok", st, {k: round(v, 4) for k, v in cov.items()})


# ------------------------------------------------------------------------------------------------------------------------------ lattice
def _set_lattice(res):
    global N, RES
    n = 2 * HALF / res
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"cell size {res} m does not divide the {2 * HALF} m window")
    N, RES = int(round(n)), float(res)


@contextlib.contextmanager
def lattice(res):
    """this module on a `res` m lattice inside the block (the mechanism of E346): N and RES are module constants that `cell_of` / `centre_of` read at call time, so every holder of the module sees them (qformat,
    qgraph_eval.LaneRef); a default bound at import does NOT (`grid_targets(n=N)`: pass n). Restored at the end, also after an exception. A data-loader worker enters the block itself (`lane_tok_data.frame_table`)."""
    global N, RES
    old = N, RES
    _set_lattice(res)
    try:
        yield
    finally:
        N, RES = old


def check_lattice(res):
    """AssertionError unless this module is on the `res` m lattice in THIS process and nobody holds a second copy of the module (a copy would keep 2 m silently)"""
    me = sys.modules[__name__]
    n = int(round(2 * HALF / res))
    assert (N, RES) == (n, float(res)), f"qtargets is on N = {N}, RES = {RES}, not on the {res} m lattice"
    mods = [(name, m) for name, m in list(sys.modules.items()) if m is not None]
    stale = [name for name, m in mods if getattr(getattr(m, "QT", None), "__name__", "").rsplit(".", 1)[-1].startswith("qtargets") and m.QT is not me]
    copies = [name for name, m in mods if os.path.basename(getattr(m, "__file__", "") or "") == "qtargets.py" and m is not me]
    assert not stale and not copies, f"a second copy of qtargets: held by {stale}, modules {copies}"
    xy = np.array([[-49.9, -49.9], [0.3, -0.7], [49.9, 49.9]])
    assert np.array_equal(cell_of(xy), np.floor((xy + HALF) / res).astype(int)), "cell_of does not use the lattice"


if __name__ == "__main__":
    _selftest()
