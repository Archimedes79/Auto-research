"""Data of the lane head (E273): the 39 frozen BEV channels of a frame + everything the heads are trained on, drawn from the lane GT of GtGenerator
(`GtGenerator.load_lane`) in the data loader.

    ds, dl = loader("train" | "val_clean", bs=4, workers=3, map_mode="train" | "error" | "exact")

Frames = the project's splits through `frames.Frames` (TRAIN 8414, VAL 873 via its rows: the stored feature files also hold the TEST rows, which are never
iterated); the sample token of a row is `<data>/lane_center/b123/feats/{train,val}_tokens.json[row]` (`bflc_paths.B123`); the lane GT of the token comes from
the store of the lane GT of this checkout (`GtGenerator.load_lane`). A frame whose graph is not stored (yet) is left out of the dataset (`missing` says how
many; `strict=True` raises instead); `held=False` keeps every frame of the split and does not ask the store (a reader of the frames alone: the predict step). Item (numpy -> torch): x (39, 200, 200) float16 (normalised as `GridData`); node targets `qtargets.grid_targets` on the 50
x 50 grid of 2 m cells: exists, flags (8), offset (m), dirv, sstart, piece (int, index into the GT pieces of the frame, -1 none), uout, uin; links `lk` (L, 4)
int cells (iu, ju, iv, jv) + `lk_long` + `lk_scale` (L, 2) the fitted Hermite handle scales of the long links (NaN for short ones); pixel targets
`qraster.pixel_targets` (lines_mask / lines_dist (3, 200, 200), g05 / t05 for the 1 m centre loss, events1 (6, 100, 100), road2 (2, 50, 50); the intersection
polygons are grown by `dilate` = 2 m (the owner: slightly enlarged; the GT itself is undilated: stop / exit events lie 1-3 m before the polygon edge)); the map
`map_sim.make_map` with its piece targets (`piece_map`: GT piece -> map pieces,
`piece_road`).
`collate` stacks the fixed arrays and pads the variable ones (links with -1, g05 with 1e4, the map to the largest K / T of the batch, with masks `kmask`,
`tmask`); the pixel targets are `pixel_item` (one frame) and `collate_pixels` (a batch), which the live loader's `pixels` (E457) uses too. Run the self-test: python -P -m lane_center.net.prep.lane_gt_data
LABELS OF ITS OWN (D188, D198, PLAN_split_spline P7): `QData(splits="parting")` reads the GT tool's parted lane graphs (`GtGenerator.load_parted_lane`: splits and
merges where two branches are 0.5 m apart), `QData(table="refined")` gives the stored graph the refined node table too (the parted one always has it). The
node table is then made from `lane_table.events_apart` (events of different lanes in cells of their own) and its handle scales fitted on the fine grid
(`lane_table.fit_scales`), exactly as the token cache does it (`lane_tok_data.frame_table`); the pixel targets and the simulated map come from the graph
itself, so `events1` and the node flags can differ by up to `lane_table.MOVE_MAX` (3 m; 6 m for window points); in the stored data the events that move
are window points only (132 of 400 TRAIN frames, 258 events, card review), which `events1` does not draw. The fitted handle scales have a file per
label set (`scales_path(splits, refined)`, `build_scales(..., splits=, refined=)`), the stored GT's is the one of the old table.
"""
import json
import os
import time

import numpy as np
import torch

import GtGenerator  # the ground truth: its public interface only
from lane_center.training import bflc_paths as BP
from lane_center.net.prep import carried as CR
from lane_center.net.prep import map_sim as MS
from lane_center.net.prep import frames as FR
from lane_center.net.prep import lane_table as LTB
from lane_center.net.prep import qtargets as QT
from lane_center.net.prep.errors import LaneError

BOX = 48.0
DILATE = 2.0                                                     # the intersection polygons of the pixel targets grow by this (m)
PIXEL_KEYS = ("lines_mask", "lines_dist", "g05", "t05", "events1", "road2")


def pixel_item(g, dilate=DILATE):
    """the pixel-stage targets of a lane GT graph (`qraster.pixel_targets`) as the tensors of an item (QData and the live loader's `pixels`)"""
    from lane_center.net.prep import qraster as QR
    pix = QR.pixel_targets(g, dilate=dilate)
    return {n: torch.from_numpy(np.asarray(pix[n])) for n in PIXEL_KEYS}


# ------------------------------------------------------------------------------------------------ the fitted handle scales, once per GT
# `qtargets.fit_long_scales` is a grid search (36 curves per long link, KD trees): 70 ms of the 130 ms of an item, a function of the frame's lane GT
# alone. `build_scales` stores it for every frame of TRAIN and VAL with a stored GT in one file named by the GT store, the version of the GT tool's sparse map (the table and
# the fit are its code) and the code of qtargets.py, so another GT or another fit never reads the old numbers; QData reads it, a frame not in it is fitted per item as before
# (the same float32 values). The labels of their own (module docstring) have a file of their own per label set: the refined table's fit (`lane_table.fit_scales` on the table of
# `lane_table.events_apart`, 0.14 s of the 0.3 s an item takes without it) named by the same (and, parted, by the parted store's signature) and the code of qtargets.py and lane_table.py.
def scales_path(splits="joint", refined=False):
    import hashlib
    if splits not in ("joint", "parting"):
        raise LaneError(f"gt splits {splits!r}: 'joint' or 'parting'")
    h = hashlib.sha256(open(QT.__file__, "rb").read())
    sig = GtGenerator.sparse_signature()
    if not refined:
        if splits != "joint":
            raise LaneError("the parted GT has the refined table always")
        return f"{BP.DATA}/cache/long_scales_{sig}_{h.hexdigest()[:12]}.pkl"
    h.update(open(LTB.__file__, "rb").read())
    if splits != "joint":
        sig += f"_{GtGenerator.parted_lane_signature()}"
    return f"{BP.DATA}/cache/long_scales_refined_{sig}_{h.hexdigest()[:12]}.pkl"


def load_scales(splits="joint", refined=False):
    import pickle
    p = scales_path(splits, refined)
    return pickle.load(open(p, "rb")) if os.path.exists(p) else {}


def _scales_of(token, splits="joint", refined=False):
    g = GtGenerator.load_lane(token) if splits == "joint" else GtGenerator.load_parted_lane(token)
    if refined:
        return token, LTB.fit_scales(QT.node_table(LTB.events_apart(g, QT.RES)[0])).astype(np.float32)
    return token, QT.fit_long_scales(QT.node_table(g)).astype(np.float32)


def build_scales(workers=6, log=print, splits="joint", refined=False):
    """the file of `scales_path` for every TRAIN and VAL frame with a stored lane GT (the parted one: a stored parted graph), unless it is there (written
    atomically: two runs that build it at once write the same numbers) -> its path"""
    import functools
    import multiprocessing
    import pickle
    p = scales_path(splits, refined)
    if os.path.exists(p):
        return p
    stored = GtGenerator.lane_tokens() if splits == "joint" else GtGenerator.parted_lane_tokens()

    def tokens_of(part):
        toks = json.load(open(f"{FR.D}/feats/{part}_tokens.json"))
        if refined and part == "val":          # the feature file of VAL also holds the TEST rows: the files of the refined labels have the 873 rows of data/splits.json only
            toks = [toks[int(r)] for r in FR.Frames("val_clean").rows]
        return toks
    tokens = sorted({t for part in ("train", "val") for t in tokens_of(part) if t in stored})
    t0 = time.time()
    with multiprocessing.get_context("fork").Pool(max(1, workers)) as pool:
        out = dict(pool.imap_unordered(functools.partial(_scales_of, splits=splits, refined=refined), tokens, chunksize=16))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{os.getpid()}.tmp"
    pickle.dump(out, open(tmp, "wb"))
    os.replace(tmp, p)
    log(f"fitted handle scales of {len(out)} frames in {time.time() - t0:.0f} s: {p}")
    return p


class QData(torch.utils.data.Dataset):
    def __init__(self, split="train", ks=None, map_mode="train", pixels=True, strict=False, dilate=DILATE, map_seed=None, held=True, splits="joint", table=None, carried=False):
        """carried (E499): x has the packed carried state behind the 39 features (`carried.Carried`).
        map_seed (map_mode train): None = the simulated map of an item from OS entropy; a number = the item is asked as (key, i) and its map is drawn from
        RandomState([map_seed, key, i]) (the stage-0 trainer: map_seed from the seed and the phase, key = the step), so a run and its resume see the same
        maps. splits ("joint" | "parting") and table (None | "refined"): the labels (module docstring)"""
        if splits not in ("joint", "parting"):
            raise LaneError(f"gt splits {splits!r}: 'joint' or 'parting'")
        if table not in (None, "refined"):
            raise LaneError(f"gt table {table!r}: None or 'refined'")
        self.splits, self.refined = splits, splits != "joint" or table == "refined"
        self.bd = FR.Frames(split, ks=ks)
        self.map_mode, self.pixels, self.dilate, self.map_seed = map_mode, pixels, dilate, map_seed
        part = "train" if split == "train" else "val"
        self.tokens = json.load(open(f"{FR.D}/feats/{part}_tokens.json"))
        ks_all = [int(k) for k in self.bd.ks]
        stored = (GtGenerator.lane_tokens() if splits == "joint" else GtGenerator.parted_lane_tokens()) if held else None
        self.ks = ks_all if stored is None else [k for k in ks_all if self.tokens[int(self.bd.rows[k])] in stored]
        self.missing = len(ks_all) - len(self.ks)
        if strict and self.missing:
            raise FileNotFoundError(f"{self.missing} of {len(ks_all)} frames have no stored {'parted ' if splits != 'joint' else ''}lane GT "
                                    f"(store {GtGenerator.lane_signature() if splits == 'joint' else GtGenerator.parted_lane_signature()})")
        self.mm = None
        self.carried = CR.Carried(self.bd.part, carried) if carried else None
        self.folder = self.carried.folder if carried else CR.folder()  # the features come from the front network that the state is made of
        self.scales = load_scales(splits, self.refined)                  # {token: lk_scale} of this label set and these codes (`scales_path`), or {} (computed per item)

    def __len__(self):
        return len(self.ks)

    def _open(self):
        if self.mm is None:
            self.mm = [np.load(os.path.join(self.folder, f"{self.bd.part}_{g}.npy"), mmap_mode="r") for g in ("dec32", "logit7")]

    def __getitem__(self, i):
        self._open()
        key, i = i if isinstance(i, tuple) else (None, i)
        assert (key is None) == (self.map_seed is None), "with map_seed an item is asked as (key, i), without it as i"
        k = self.ks[i]
        row = int(self.bd.rows[k])
        token = self.tokens[row]
        x = np.concatenate([np.asarray(m[row], np.float32) for m in self.mm], 0)
        x = ((x - self.bd.mean[:39, None, None]) / self.bd.std[:39, None, None]).astype(np.float16)
        if self.carried is not None:
            x = self.carried.behind(x, row)
        g = GtGenerator.load_lane(token) if self.splits == "joint" else GtGenerator.load_parted_lane(token)
        nt = QT.node_table(LTB.events_apart(g, QT.RES)[0] if self.refined else g)                      # the same pieces: only events move
        t = QT.grid_targets(nt)
        lk, lk_long = QT.link_array(nt)
        lk_scale = (self.scales[token] if token in self.scales else LTB.fit_scales(nt) if self.refined else QT.fit_long_scales(nt)).astype(np.float32)
        rng = (np.random.RandomState() if self.map_seed is None else np.random.RandomState([self.map_seed, key, i])) if self.map_mode == "train" else None
        mp = MS.make_map(g, self.map_mode, rng=rng, token=token)
        out = dict(x=torch.from_numpy(x), row=row, k=k, token=token, lk=torch.from_numpy(lk), lk_long=torch.from_numpy(lk_long),
                   lk_scale=torch.from_numpy(lk_scale),
                   piece_map=MS.piece_targets(g, mp), piece_road=MS.road_targets(g, mp), mp=mp, n_pieces=len(g["pieces"]))
        out.update({n: torch.from_numpy(v) for n, v in t.items()})
        if self.pixels:
            out.update(pixel_item(g, self.dilate))
        return out


def collate_pixels(b):
    """the pixel targets of the items `b` (`pixel_item`) as the batch holds them: lines_mask, lines_dist, events1, road2 stacked; g05 / t05 padded to the longest frame with 1e4 / 0, m05 = 1 on the real points"""
    B = len(b)
    out = {}
    for n in ("lines_mask", "lines_dist", "events1", "road2"):
        if n in b[0]:
            out[n] = torch.stack([o[n] for o in b])
    if "g05" in b[0]:
        G = max(1, max(len(o["g05"]) for o in b))
        g05, t05, m05 = torch.full((B, G, 2), 1e4), torch.zeros(B, G, 2), torch.zeros(B, G)
        for i, o in enumerate(b):
            n = len(o["g05"])
            g05[i, :n], t05[i, :n], m05[i, :n] = o["g05"], o["t05"], 1.0
        out.update(g05=g05, t05=t05, m05=m05)
    return out


def collate(b):
    B = len(b)
    out = dict(row=torch.tensor([o["row"] for o in b]), k=torch.tensor([o["k"] for o in b]), token=[o["token"] for o in b])
    for n in ("x", "exists", "flags", "offset", "dirv", "sstart", "piece", "uout", "uin"):
        out[n] = torch.stack([o[n] for o in b])
    out.update(collate_pixels(b))
    L =max(1, max(len(o["lk"]) for o in b))
    lk, lkl, lks = -torch.ones(B, L, 4, dtype=torch.long), torch.zeros(B, L, dtype=torch.bool), torch.full((B, L, 2), float("nan"))
    for i, o in enumerate(b):
        n = len(o["lk"])
        lk[i, :n], lkl[i, :n], lks[i, :n] = o["lk"], o["lk_long"], o["lk_scale"]
    out.update(lk=lk, lk_long=lkl, lk_scale=lks)
    K = max(1, max(o["mp"]["K"] for o in b))
    T = max(1, max(len(o["mp"]["pos"]) for o in b))
    P = max(1, max(o["n_pieces"] for o in b))
    pos, tan, frac, pidx = torch.zeros(B, T, 2), torch.zeros(B, T, 2), torch.zeros(B, T), -torch.ones(B, T, dtype=torch.long)
    pfeat, adj, kmask, road = torch.zeros(B, K, 12), torch.zeros(B, 5, K, K, dtype=torch.bool), torch.zeros(B, K, dtype=torch.bool), -torch.ones(B, K, dtype=torch.long)
    piece_map, piece_road = torch.zeros(B, P, K, dtype=torch.bool), -torch.ones(B, P, dtype=torch.long)
    for i, o in enumerate(b):
        m = o["mp"]
        t, k_ = len(m["pos"]), m["K"]
        pos[i, :t], tan[i, :t], frac[i, :t], pidx[i, :t] = torch.from_numpy(m["pos"]), torch.from_numpy(m["tan"]), torch.from_numpy(m["frac"]), torch.from_numpy(m["pidx"])
        pfeat[i, :k_], adj[i, :, :k_, :k_], kmask[i, :k_], road[i, :k_] = torch.from_numpy(m["pfeat"]), torch.from_numpy(m["adj"]), True, torch.from_numpy(m["road"])
        for p, ks in enumerate(o["piece_map"]):
            for kk in ks:
                piece_map[i, p, kk] = True
            piece_road[i, p] = o["piece_road"][p]
    out.update(map_ids=[o["mp"]["ids"] for o in b], map_roads=[o["mp"]["roads"] for o in b], map_pos=pos, map_tan=tan, map_frac=frac, map_pidx=pidx,
               map_pfeat=pfeat, map_adj=adj, kmask=kmask, map_road=road, piece_map=piece_map, piece_road=piece_road,
               tmask=pidx >= 0)
    return out


def loader(split="train", bs=4, workers=3, shuffle=True, ks=None, map_mode="train", pixels=True, strict=False):
    ds = QData(split, ks=ks, map_mode=map_mode, pixels=pixels, strict=strict)
    return ds, torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, collate_fn=collate, drop_last=shuffle,
                                           persistent_workers=workers > 0, prefetch_factor=2 if workers > 0 else None)


def _selftest():
    ds, dl = loader("val_clean", bs=2, workers=0, shuffle=False, pixels=False, map_mode="error")
    print("VAL frames with stored lane GT:", len(ds), "of", len(ds) + ds.missing)
    assert len(ds) > 0, "no stored lane GT frame in the VAL split yet"
    b = next(iter(dl))
    assert b["x"].shape == (2, 39, 200, 200) and b["exists"].shape == (2, 50, 50) and b["flags"].shape == (2, 8, 50, 50)
    assert (b["piece"][b["exists"] > 0] >= 0).all() and (b["piece"][b["exists"] == 0] == -1).all()
    assert b["lk"].shape[0] == 2 and b["piece_map"].shape[0] == 2
    # a node's piece has a map piece in the exact map: every existing node maps to at least one map piece (mode error drops 5 % of the pieces)
    print("batch ok: nodes", int(b["exists"].sum()), "links", int((b["lk"][..., 0] >= 0).sum()), "map pieces", b["kmask"].sum(1).tolist())
    print("lane_gt_data selftest ok")


if __name__ == "__main__":
    _selftest()
