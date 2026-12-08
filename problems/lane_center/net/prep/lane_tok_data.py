"""E357 data: the 39 frozen BEV channels of a frame + its GT node table on a lattice and the GT links; read by the token cache, the live tokens and the map
store.

    ds = TokData("train" | "val", res=2.0)                          # an item: x, token, row and the GT table of the frame

Frames: TRAIN = the train rows of `lane_gt_data.QData` with a stored lane GT; VAL = exactly the rows of data/splits.json['val'] in that order (asserted: 873,
none missing; the val feature files also hold the TEST rows, never read). The features and the token of a row are read here as QData reads them (its item path
builds 2 m targets with sizes bound at import and must not run on another lattice). Table of a frame (`frame_table`, numpy; float64 so that a read-out of the GT
links is the oracle's to the last bit): pos, dirv (M, 2), cell (M, 2), flags (M, 8), piece (M,), sstart (M,) of `qtargets.node_table` on the lattice; links src,
dst (L,), long (L,) (chord > 8 m), scale (L, 2) the fitted handle scales of the long links (NaN for short ones, `qtargets.fit_long_scales`, about 0.1 s per
frame: the reason for the cache), conn (L,) = more than half of the lane GT points on the link's path are connector points (the link classes of E346: junction
link = long and conn). flags / piece / sstart / cell / conn are for the read-out and the tables only: no model input reads them. The refined table
(the parted lane GT, `splits="parting"`, and with `table="refined"` the stored one; D195): `net/prep/lane_table.py`. Cache:
runs/e357_cache/l<lattice>_<lane GT signature>_<TABLE_VERSION>[_parting<parting version><table version> | _joint<table version>]/<split>/<token>.npz (derived data; TABLE_VERSION is
bumped by hand when the table code changes; a file is written whole and renamed; a table missing in the cache is computed and stored by whoever asks, also a
loader worker). Tests: through net/tests/test_lane_tokcache.py, test_lane_net.py, test_lane_parting.py, test_lane_table.py
"""
import json
import os

import numpy as np
import torch

from lane_center.training import bflc_paths as BP  # where code, data and runs are
import GtGenerator  # the ground truth: its public interface only
from lane_center.net.prep import lane_gt_data as LD
from lane_center.net.prep import lane_parting as LPT
from lane_center.net.prep import lane_table as LTB
from lane_center.net.prep import qtargets as QT
from lane_center.net.prep.errors import LaneError

CACHE = os.path.join(BP.RUNS, "e357_cache")
# part of the cache key: bump it BY HAND whenever `frame_table` (or what it reads of qtargets) changes what a table holds
TABLE_VERSION = "t1"
# the version of the GT tool's sparse map the tables were made with (`GtGenerator.sparse_signature()` ends "-s<N>"): net/tests/test_qgraph.py fails when the tool's version moves, as a
# reminder to bump TABLE_VERSION (the key stays by hand: a new key would leave the stored caches and make the next run rebuild them)
TABLE_SPARSE = "1"
TABLE = ("pos", "dirv", "cell", "flags", "piece", "sstart", "src", "dst", "long", "scale", "conn")


def connector_points(g):
    """(P,) bool over the points of all pieces in order (the order of `node_table`'s points): a `connector` segment of the lane GT covers the point"""
    out = []
    for p in g["pieces"]:
        k = np.zeros(len(p["pts"]), bool)
        for s in p["segments"]:
            if s["kind"] == "connector":
                k[s["i0"]: s["i1"] + 1] = True
        out.append(k)
    return np.concatenate(out) if out else np.zeros(0, bool)


INTERSECTIONS = ("map", "outline", "outline_mapnodes", "outline_mapnodes_noinside")


def lane_graph(token, splits="joint", intersections="map"):
    """the lane GT graph of a frame: the stored lane graph, the GT tool's parted one (`splits` "parting", D188, D195), or the stored one in its outline form
    (`intersections` "outline", D221: stop / exit, the intersection areas and in_intersection from the guessed outlines; with the stored splits only).
    "outline_mapnodes" (E476): the outline form with the stored graph's pieces, so the nodes are placed (and links classed) by the map's intersections; stop /
    exit and the areas stay the outlines'. "outline_mapnodes_noinside" (E484): the same graph, only its node table differs (`table_graph`)"""
    if intersections != "map":
        if splits != "joint":
            raise LaneError(f"the outline form of the parted graph was never tried: intersections {intersections} goes with splits joint")
        g = GtGenerator.load_outline_lane(token)
        if intersections != "outline":                                  # the outline form changes nothing of a piece but its `segments`
            g = dict(g, pieces=GtGenerator.load_lane(token)["pieces"])
        return g
    return GtGenerator.load_lane(token) if splits == "joint" else GtGenerator.load_parted_lane(token)


def outside_events(events, areas):
    """the events without the stop / exit ones whose point lies inside one of the `areas` (dicts with "exterior", (N, 2) points)"""
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    polys = [Polygon(a["exterior"]) for a in areas]
    area = unary_union([p for p in polys if p.is_valid and not p.is_empty])
    return [e for e in events if e["type"] not in ("stop", "exit") or not area.contains(Point(float(e["pos"][0]), float(e["pos"][1])))]


def table_graph(token, splits="joint", intersections="map"):
    """the graph a frame's node table is made from: `lane_graph`. "outline_mapnodes_noinside" (E484): without the stop / exit events that lie inside one of the
    MAP's intersection areas, so they make no node there; the pixel targets and the centre lines are made from `lane_graph` and keep them"""
    g = lane_graph(token, splits, intersections)
    if intersections == "outline_mapnodes_noinside":
        g = dict(g, events=outside_events(g["events"], GtGenerator.load_lane(token)["areas"]["intersection"]))
    return g


def frame_table(g, res, refined=False):
    """the table of a lane GT graph on the `res` m lattice (module docstring); the lattice is in force only inside this call and is checked in the calling
    process (main or worker). refined (the parted GT, D195): the events of different lanes get cells of their own (`lane_table.events_apart`) and the handle
    scales are fitted on the fine grid (`lane_table.fit_scales`)"""
    with QT.lattice(res):
        QT.check_lattice(res)
        if refined:
            g = LTB.events_apart(g, res)[0]
        nt = QT.node_table(g)
    gk = connector_points(g)
    scale = LTB.fit_scales(nt) if refined else QT.fit_long_scales(nt)
    return dict(pos=nt["pos"].astype(np.float64), dirv=nt["dirv"].astype(np.float64), cell=nt["cell"].astype(np.int16), flags=nt["flags"].astype(bool),
                piece=nt["piece"].astype(np.int32), sstart=nt["sstart"].astype(bool),
                src=nt["src"].astype(np.int32), dst=nt["dst"].astype(np.int32), long=nt["long"].astype(bool),
                scale=scale.astype(np.float64).reshape(-1, 2),
                conn=np.array([gk[p].mean() > 0.5 for p in nt["path"]], bool))


def _save(path, t):
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez(tmp, **t)
    os.replace(tmp, path)


class TokData(torch.utils.data.Dataset):
    """the frames of a split (module docstring); tables=False: an item is x, token, row alone, and no ground truth is asked for (no table, no GT store, no
    table cache): every frame of the split, VAL still exactly data/splits.json['val'] (the predict step; the rows of TRAIN are still counted on
    graph_gt_train.pkl, `frames.Frames`)"""

    def __init__(self, split="train", res=2.5, cache=CACHE, feats=True, tables=True, splits="joint", table=None, intersections="map"):
        """splits (D188): where the lane GT's splits and merges lie, "joint" (as stored) or "parting" (the GT tool's parted lane graphs: `lane_graph`);
        table: "refined" gives the stored lane GT the refined table too (the parted GT has it always: `frame_table`, `lane_table`)"""
        if splits not in LPT.SPLITS:
            raise LaneError(f"gt splits {splits!r}: one of {LPT.SPLITS}")
        if table not in (None, "refined"):
            raise LaneError(f"gt table {table!r}: None or 'refined'")
        self.splits, self.refined = splits, splits != "joint" or table == "refined"
        if intersections not in INTERSECTIONS or (intersections != "map" and (splits != "joint" or table)):
            raise LaneError(f"intersections {intersections!r}: one of {INTERSECTIONS}, the outline ones with splits joint and no refined table")
        self.intersections = intersections
        if split not in ("train", "val"):
            raise LaneError(f"split {split!r}: the token data are train and val")
        assert (QT.N, QT.RES) == (50, 2.0), "qtargets is not on its 2 m defaults outside a lattice block"
        self.qd = LD.QData("train" if split == "train" else "val_clean", map_mode="error", pixels=False, held=tables)
        self.split, self.res, self.feats, self.tables = split, float(res), feats, tables
        cache = cache if tables else None
        self.rows = [int(self.qd.bd.rows[k]) for k in self.qd.ks]
        self.tokens = [self.qd.tokens[r] for r in self.rows]
        if split == "val":
            want = [int(r) for r in json.load(open(os.path.join(BP.ROOT, "data", "splits.json")))["val"]]
            if not (self.qd.missing == 0 and len(want) == 873 and self.rows == want):
                raise LaneError(f"VAL is not the 873 rows of data/splits.json['val'] ({len(self.rows)} rows, {self.qd.missing} without lane GT)")
        variant = f"_{splits}{LPT.VERSION if splits != 'joint' else ''}{LTB.VERSION}" if self.refined else ""
        if intersections != "map":                                          # D221, E476, E484: tables of their own, named by the GT tool's outline form and ours
            variant = "_outline" + GtGenerator.outline_lane_signature().split("-")[-1] + intersections[len("outline"):]
        self.dir = None if cache is None else os.path.join(cache, f"l{self.res:g}_{GtGenerator.lane_signature()}_{TABLE_VERSION}{variant}", split)
        if self.dir:
            os.makedirs(self.dir, exist_ok=True)

    def __len__(self):
        return len(self.rows)

    def table(self, i):
        path = os.path.join(self.dir, self.tokens[i] + ".npz") if self.dir else None
        if path and os.path.exists(path):
            with np.load(path) as z:
                t = {k: z[k] for k in TABLE}
            if not np.array_equal(t["cell"], np.clip(np.floor((t["pos"] + QT.HALF) / self.res), 0, round(2 * QT.HALF / self.res) - 1)):
                raise LaneError(f"{path} is not a table of the {self.res} m lattice")
            return t
        t = frame_table(table_graph(self.tokens[i], self.splits, self.intersections), self.res, refined=self.refined)
        if path:
            _save(path, t)
        return t

    def __getitem__(self, i):
        out = dict(self.table(i) if self.tables else {}, token=self.tokens[i], row=self.rows[i])
        # as `lane_gt_data.QData.__getitem__`: the 39 channels, normalised, float16
        if self.feats:
            self.qd._open()
            bd = self.qd.bd
            x = np.concatenate([np.asarray(m[self.rows[i]], np.float32) for m in self.qd.mm], 0)
            out["x"] = torch.from_numpy(((x - bd.mean[:39, None, None]) / bd.std[:39, None, None]).astype(np.float16))
        return out


# ------------------------------------------------------------------------------------------------------------------------------ the table of a node subset
def sub_table(t, keep):
    """the table of the kept nodes. Links: a GT link between two kept nodes stays (with its scale and class); a chain of GT links through removed nodes becomes
    ONE link between its kept ends (conn = a link of the chain is on a connector path, no fitted scale), unless the direct link exists"""
    keep = np.asarray(keep, bool)
    new = np.cumsum(keep) - 1
    outs = [[] for _ in keep]
    for l, s in enumerate(t["src"]):
        outs[s].append(l)
    links = {}                                                              # (a, b) -> (conn, scale)
    for l, (a, b) in enumerate(zip(t["src"], t["dst"])):
        if keep[a] and keep[b] and a != b:
            links[(int(a), int(b))] = (bool(t["conn"][l]), t["scale"][l])
    for a in np.flatnonzero(keep):
        stack, seen = [(l, bool(t["conn"][l])) for l in outs[a] if not keep[t["dst"][l]]], set()
        while stack:
            l, conn = stack.pop()
            b = int(t["dst"][l])
            if keep[b]:
                if b != a:
                    links.setdefault((int(a), b), (conn, np.full(2, np.nan)))
            elif b not in seen:
                seen.add(b)
                stack += [(l2, conn or bool(t["conn"][l2])) for l2 in outs[b]]
    src, dst = (np.array([k[i] for k in links], int) for i in (0, 1))
    out = {k: t[k][keep] for k in ("pos", "dirv", "cell", "flags", "piece", "sstart")}
    out.update(src=new[src].astype(np.int32), dst=new[dst].astype(np.int32), long=np.linalg.norm(t["pos"][src] - t["pos"][dst], axis=1) > QT.SHORT,
               scale=np.array([v[1] for v in links.values()], float).reshape(-1, 2), conn=np.array([v[0] for v in links.values()], bool))
    return out
