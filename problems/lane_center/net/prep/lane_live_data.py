"""The data of the live token path (stage 2, the predict step): the frames of the token cache with their GT tables (none in the predict step), and the label step that makes the batch of
`lane_ptok_data` from LIVE tokens (the tokens of a lane head B' that runs in the step, `lane_net.LaneNet.tokens`) exactly as `lane_tokcache` stores it for the frozen B'.

    ds, dl = loader("train" | "val", seed=0, bs=8, workers=4)        # the frames of the cache of B' seed `seed`, in its order (asserted); TRAIN shuffled
    b = next(iter(dl))                                               # x (B, 39, 200, 200) f16, table (the GT tables), token, row (B,), targets (the dense maps of B''s node loss)
    batch = live_batch(tk, b["table"], b["token"], b["row"], K, allowed)        # tk = the live tokens; allowed = the pair gate (B, K, K) of the caller or None

Frames: `lane_tok_data.TokData(split, res=2.0, feats=True)`; TEST guard: VAL is exactly `data/splits.json['val']` (`check_rows`; the feature files also hold the TEST
rows, never read). `collate` adds `targets` = `node_targets(table)`: exists (50, 50), flags (8, 50, 50), offset / dirv (2, 50, 50), sstart, uout, uin (50, 50).
The batch: the token inputs of the head (`head_inputs`: tok, pos, dirv, e, e_raw, s, uout, uin, flags + valid) keep the graph of the tokens; valid and every label
(ytype, y, ylong, yscale, gt_out, tokens_np, label) are constants made from the DETACHED tokens on the host (`label_frame_live` + `densify`; ylong on the TOKEN chord), plus
`lab` (the per-frame label dicts: counts) and `label_s` (seconds of the CPU loop). The pair gate only feeds the statistics `ypair_gate` / `n_reach`; it is computed by
the caller (the preprocessing does not import the model). A frame with more target pairs than `lane_tokcache.PMAX` raises `LabelOverflow`.
`LiveData(rcells=True)` (D200, the road-token loss): each item also carries the cell graph of its frame's road-level GT (`road_cells.cells_of_token`), `collate` adds `rcells`.
`LiveData(maps='train')` (D172, the stage-2 option --assign-map): each item also carries a random map of its lane GT and what the assignment labels need
(`map_store.map_item`); `collate` adds maps (the head's map tensors), map_ids and amap (the labels' data).
`LiveData(pixels=True)` (E457, the one-run trainer's --pixel-weight): each item also carries the pixel-stage targets of its lane GT (`lane_gt_data.pixel_item`: the targets `QData` makes for stage 0, dilate 2 m); `collate` adds `pixels`, the dict of
`lane_gt_data.collate_pixels` (lines_mask, lines_dist, g05, t05, m05, events1, road2: what `loss_qgraph.pixel_loss` reads).
`LiveData(back=p)` (E487, the one-run trainer's --backward): an item comes turned back to front, every lane driven the other way, with probability p (`backward`: the features
and every target); `quarter=q`: with probability q it comes turned by one, two or three quarter turns (`quartered`), before that; a share of 0 draws no random number.
Tests: net/tests/test_lane_net.py, net/tests/test_backward.py; the live labels (`label_frame_live`, its label cover, the groups): net/tests/test_jtoken.py"""
import json
import os
import time

import numpy as np
import torch

from lane_center.training import bflc_paths as BP
from lane_center.net.prep import lane_ptok_data as LP
from lane_center.net.prep import lane_tokcache as LC
from lane_center.net.prep.errors import LaneError
from lane_center.net.prep import map_store as MST
from lane_center.net.prep import qtargets as QT
from lane_center.net.prep import road_cells as RC

NODE_KEYS = ("exists", "flags", "offset", "dirv", "sstart", "uout", "uin")                              # the maps `qgraph.node_loss` reads (B''s dense target)
GRAPH_KEYS = tuple(k for k in LP.TOKEN_FIELDS if k != "valid")                                          # the token inputs of the head that carry the graph (valid is a constant)


def node_targets(table):
    """the dense maps of B''s node loss (NODE_KEYS, float32 numpy) from the GT table of a frame on the 2 m lattice: `qtargets.grid_targets` (the node loss reads exists, flags, offset, dirv, sstart, uout, uin)"""
    g = QT.grid_targets(table)
    return {k: g[k] for k in NODE_KEYS}


def check_rows(split, rows):
    """the TEST guard: the rows of VAL are exactly `data/splits.json['val']`, those of TRAIN are distinct (the feature files also hold the TEST rows)"""
    assert len(set(rows)) == len(rows), "a row twice in the cache"
    if split == "val":
        with open(os.path.join(BP.ROOT, "data", "splits.json")) as fh:
            sv = [int(r) for r in json.load(fh)["val"]]
        assert [int(r) for r in rows] == sv, "the rows of the VAL cache are not data/splits.json['val'] (the feature files also hold TEST rows)"


def check_order(cache_dir, rows, tokens):
    """the frames (rows, tokens) are those of the cache directory's frames.json, in its order"""
    with open(os.path.join(cache_dir, "frames.json")) as fh:
        fr = json.load(fh)
    assert [int(r) for r in fr["rows"]] == [int(r) for r in rows] and list(fr["tokens"]) == list(tokens), f"{cache_dir}: its frames are not the frames of this data (rows, tokens), in this order"


def check_run_sha(cache_dir, run):
    """the cache directory was made from this very checkpoint: its meta.json `run_sha` (`lane_tokcache`: the first 16 hex digits of the sha256 of the run's model.pt) is that of `run`/model.pt (a path relative to the project folder) -> the sha"""
    with open(os.path.join(cache_dir, "meta.json")) as fh:
        want = json.load(fh)["run_sha"]
    got = LC._sha(os.path.join(BP.resolve(run), "model.pt"))
    assert got == want, f"{run}/model.pt (sha {got}) is not the checkpoint that the cache {cache_dir} was made from (run_sha {want})"
    return got


SWAPPED = dict(stop="exit", exit="stop", split="merge", merge="split", start="end", end="start", win_in="win_out", win_out="win_in")      # what an event is when the traffic runs the other way
FLAG_ORDER = [QT.FLAGS.index(SWAPPED[f]) for f in QT.FLAGS]


def quarter(v, k):
    """points or directions (..., 2) turned left by k quarter turns: (x, y) -> (-y, x) each (numpy or torch)"""
    for _ in range(k % 4):
        v = (torch if torch.is_tensor(v) else np).stack([-v[..., 1], v[..., 0]], -1)
    return v


def quarter_map(m, k):
    """a map (C, rows = x, columns = y) of a frame turned left by k quarter turns: the cell (i, j) goes to (n - 1 - j, i)"""
    return torch.rot90(m, -k % 4, (2, 1)) if k % 4 else m


def quartered(o, k):
    """an item of `LiveData` turned left by k quarter turns: the features, the GT table, the pixel targets and the centre points; exact on the grids. The traffic keeps
    its side and every event stays what it is. The tracer's targets are made from the turned graph (`road_targets.frame_targets(quarters=k)`)"""
    assert not {"mp", "rcell"} & set(o), "turning knows no map item and no road cells"
    out = dict(o, x=quarter_map(o["x"], k))
    if "table" in o:
        t, cell = o["table"], np.array(o["table"]["cell"])
        for _ in range(k % 4):
            cell = np.stack([QT.N - 1 - cell[:, 1], cell[:, 0]], 1)
        out["table"] = dict(t, pos=quarter(t["pos"], k), dirv=quarter(t["dirv"], k), cell=cell)
    if "pix" in o:
        out["pix"] = {n: quarter(v, k) if n in ("g05", "t05") else quarter_map(v, k) for n, v in o["pix"].items()}
    if "g05" in o:
        out["g05"], out["t05"] = quarter(o["g05"], k), quarter(o["t05"], k)
    return out


def backward_table(t, n=QT.N):
    """the GT table of a frame turned back to front: y -> -y and every lane driven the other way. Right-hand traffic stays right-hand traffic (each of the two steps
    alone would make it left-hand) and the car's own lane still runs forward. Positions, headings and cells turn; a link changes its ends and its two handle
    scales; split and merge, stop and exit, start and end change places; a piece starts where it ended. The cell is the turned cell, not the cell of the turned
    position: a node exactly on a cell border keeps its own cell, so no two nodes meet in one"""
    cell = np.array(t["cell"])
    cell[:, 1] = n - 1 - cell[:, 1]
    src, dst = np.asarray(t["src"]), np.asarray(t["dst"])
    goes_on = np.zeros(len(t["pos"]), bool)                                 # a node with a link to a node of its own piece is not the piece's last
    goes_on[src[t["piece"][src] == t["piece"][dst]]] = True
    return dict(t, pos=t["pos"] * np.array([1.0, -1.0]), dirv=t["dirv"] * np.array([-1.0, 1.0]), cell=cell, flags=np.asarray(t["flags"])[:, FLAG_ORDER], sstart=~goes_on,
                src=dst.copy(), dst=src.copy(), scale=np.asarray(t["scale"])[:, ::-1].copy())


def backward(o):
    """an item of `LiveData` turned back to front (`backward_table`): the features x (columns = y), the GT table, the pixel targets and the centre points; exact on
    the grids, nothing is resampled. The tracer's targets are made from the turned graph instead (`road_targets.frame_targets(backward=True)`); a map or a
    road cell graph is refused"""
    from lane_center.net.prep import qraster as QR
    assert not {"mp", "rcell"} & set(o), "turning knows no map item and no road cells"
    out = dict(o, x=torch.flip(o["x"], (2,)))
    if "table" in o:
        out["table"] = backward_table(o["table"])
    if "pix" in o:
        pos, tan = torch.tensor([1.0, -1.0]), torch.tensor([-1.0, 1.0])
        out["pix"] = {k: v * pos.to(v.dtype) if k == "g05" else v * tan.to(v.dtype) if k == "t05" else torch.flip(v, (2,)) for k, v in o["pix"].items()}
        out["pix"]["events1"] = out["pix"]["events1"][[QR.EVENTS.index(SWAPPED[e]) for e in QR.EVENTS]]
    if "g05" in o:
        out["g05"], out["t05"] = o["g05"] * np.array([1.0, -1.0], o["g05"].dtype), o["t05"] * np.array([-1.0, 1.0], o["t05"].dtype)
    return out


class LiveData(torch.utils.data.Dataset):
    """the frames of `lane_tok_data.TokData(split, res=2.0, feats=True, tables)` in the order of the E365 cache of B' seed `seed` (asserted against its frames.json); the item is x, token, row and, with
    `tables`, the GT table (tables=False: no ground truth is read, the predict step). `td` (and `cache_dir`, the directory whose frames.json is checked instead of the cache of `seed`) are injected by the
    selftest only"""

    tracer, back, quarter = None, 0.0, 0.0                                  # (the class's defaults: an item of a set made without __init__, as a test does, has none)

    def __init__(self, split="train", seed=0, ident="e292_a", td=None, cache_dir=None, tables=True, maps=None, lines=False, rcells=False, splits="joint", table=None, pixels=False,
                 intersections="map", tracer=None, back=0.0, quarter=0.0):
        """back, quarter: the shares of the items that come turned back to front (`backward`) and by quarter turns (`quartered`), drawn from torch's generator; tracer: None, or the lane tracer's targets per item (`road_targets.frame_targets` on the lane pieces) with this share of the paths from under the
        car; rcells (D200): the road-level GT of the frame as a cell graph on the 4 m grid (`road_cells`); splits (D188): the GT's splits and merges at the map's joint
        ("joint") or at the parting point ("parting"): the tables, the centre lines and the pixel targets; intersections (D221): "map" or "outline" (stop /
        exit and intersection areas from the guessed outlines), for the same three, or "nodes" (E493, `lane_tok_data.crossing_nodes`: the tables keep the nodes
        inside intersections; the centre lines and the pixel targets do not read in_intersection, so they are made from the stored GT: net/tests/test_lane_train.py)"""
        injected = td is not None
        if not injected:
            from lane_center.net.prep import lane_tok_data as LT
            td = LT.TokData(split, res=2.0, feats=True, tables=tables, splits=splits, table=table, intersections=intersections)
        self.splits, self.intersections = splits, intersections
        assert maps in (None, "train") and (maps is None or tables), f"maps {maps!r}: None, or 'train' (a random map of the lane GT per item, with the GT tables)"
        assert not lines or tables, "lines (the GT centre lines of the curve loss) come with the GT tables"
        assert not pixels or tables, "pixels (the pixel-stage targets of the lane GT) come with the GT tables"
        self.td, self.split, self.seed, self.tables, self.maps, self.lines, self.rcells, self.pixels = td, split, int(seed), tables, maps, lines, bool(rcells), bool(pixels)
        self.tracer, self.back, self.quarter = tracer, float(back), float(quarter)
        assert 0.0 <= min(self.back, self.quarter) and max(self.back, self.quarter) <= 1.0 and not ((self.back or self.quarter) and (maps or rcells)), \
            f"back {back}, quarter {quarter}: shares, and not with maps or road cells"
        self.rows, self.tokens = td.rows, td.tokens
        check_rows(split, self.rows)                                        # the TEST guard: VAL = data/splits.json['val'] exactly
        if cache_dir or not injected:
            check_order(cache_dir or LP.cache_dir(split, seed, ident), self.rows, self.tokens)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        o = self.td[i]
        turn = self.back > 0 and float(torch.rand(())) < self.back          # E487 (0: no number is drawn)
        k = int(torch.randint(1, 4, ())) if self.quarter > 0 and float(torch.rand(())) < self.quarter else 0
        out = dict(x=o["x"], token=o["token"], row=o["row"])
        if self.tables:
            out["table"] = {k: v for k, v in o.items() if k not in out}
        if self.maps == "train" or self.lines or self.pixels:
            import GtGenerator
            g = GtGenerator.load_lane(o["token"])
            h = g
            if (self.splits != "joint" or self.intersections == "outline") and (self.pixels or self.lines):  # D188, D221: the targets as the tables; the map stays the map (E493 "nodes": the stored GT's)
                from lane_center.net.prep import lane_tok_data as TD
                h = TD.lane_graph(o["token"], self.splits, self.intersections)
            if self.pixels:                                                 # E457: the pixel-stage targets, as `QData` makes them (stage 0's pixel loss)
                from lane_center.net.prep import lane_gt_data as LD
                out["pix"] = LD.pixel_item(h)
            if self.maps == "train":                                        # D172: a random map of the frame's lane GT (`map_sim` 'train' mode) and its labels' data
                from lane_center.net.prep import map_sim as MS
                out.update(MST.map_item(g, MS.make_map(g, "train", rng=np.random.RandomState(int(torch.randint(0, 2 ** 31 - 1, ()))))))
            if self.lines:                                                  # D177: the GT centre lines (points every 0.5 m, travel tangents) of the curve loss
                from lane_center.net.prep import qraster as QR
                out["g05"], out["t05"] = QR.centre_points(h, box=50.0)      # the whole window (48 m, the pixel targets' box, would end lines early)
        if self.rcells:                                                     # D200: the road-level GT of the frame as a cell graph on the 4 m grid
            out["rcell"] = RC.cells_of_token(o["token"])
        if self.tracer is not None:                                         # the lane tracer in the one run (`jlive_tracer`): its pixel maps and paths
            from lane_center.net.prep import road_targets as RT
            out["tracer"] = RT.frame_targets(o["token"], "lane", self.tracer, **({"backward": turn, "quarters": k} if turn or k else {}))
        out = quartered(out, k) if k else out
        return backward(out) if turn else out


def collate(b):
    tg = [node_targets(o["table"]) for o in b]
    out = dict(x=torch.stack([o["x"] for o in b]), table=[o["table"] for o in b], token=[o["token"] for o in b], row=torch.tensor([o["row"] for o in b]),
               targets={k: torch.from_numpy(np.stack([t[k] for t in tg])) for k in NODE_KEYS})
    if "mp" in b[0]:                                                        # D172: the map tensors of the head and the labels' data (`map_store`)
        out["maps"], out["map_ids"] = MST.batch_maps([o["mp"] for o in b])
        out["amap"] = [{k: o[k] for k in ("piece_map", "lane_pts", "lane_piece")} for o in b]
    if "g05" in b[0]:                                                       # D177: per frame the GT centre points and tangents (host arrays)
        out["lines"] = [(o["g05"], o["t05"]) for o in b]
    if "rcell" in b[0]:                                                     # D200: the batched cell graphs (`road_cells.stack`)
        out["rcells"] = RC.stack([o["rcell"] for o in b])
    if "tracer" in b[0]:                                                    # the lane tracer's targets, stacked
        out["tracer"] = {k: torch.stack([o["tracer"][k] for o in b]) for k in b[0]["tracer"]}
    if "pix" in b[0]:                                                       # E457: the pixel targets, padded as `lane_gt_data.collate`
        from lane_center.net.prep import lane_gt_data as LD
        out["pixels"] = LD.collate_pixels([o["pix"] for o in b])
    return out


def loader(split="train", seed=0, bs=8, workers=4, shuffle=None, ident="e292_a", maps=None, lines=False, rcells=False, splits="joint", table=None, pixels=False,
           intersections="map", tracer=None, back=0.0, quarter=0.0):
    shuffle = split == "train" if shuffle is None else shuffle
    ds = LiveData(split, seed, ident, maps=maps, lines=lines, rcells=rcells, splits=splits, table=table, pixels=pixels, intersections=intersections, tracer=tracer, back=back, quarter=quarter)
    return ds, torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, collate_fn=collate, drop_last=shuffle, persistent_workers=workers > 0, prefetch_factor=2 if workers > 0 else None)


class LabelOverflow(RuntimeError):
    """a frame whose live tokens have more target pairs than `lane_tokcache.PMAX` (4096: the cache's own maximum is 646 on TRAIN, 536 on VAL, but tokens that move under the head's loss may grow near-duplicates): `label_frame` raises `PairOverflow`, this names the frame. `.token` = the
    frame, `.pairs` = its pair count. The trainer decides: skip the step and count it, abort after N"""

    def __init__(self, token, pairs):
        super().__init__(f"frame {token}: {pairs} target pairs exceed PMAX {LC.PMAX}")
        self.token, self.pairs = token, pairs


HOST_KEYS = ("cell", "valid", "pos", "dirv", "e_p", "flags_p", "s_p")


def host_tokens(tk):
    """the token fields that the label step and the read-out writer read, as host arrays of the DETACHED tokens (a device sync)"""
    return {k: tk[k].detach().cpu().numpy() for k in HOST_KEYS}


def tokens_np(tn, b):
    """frame b of `host_tokens` as the read-out writer reads it (`lane_ptok_data.to_pred`): float64 pos / dirv / e_p / flags_p / s_p, int cell, bool valid; no GT field"""
    return dict(pos=tn["pos"][b].astype(np.float64), dirv=tn["dirv"][b].astype(np.float64), e_p=tn["e_p"][b].astype(np.float64), flags_p=tn["flags_p"][b].astype(np.float64), s_p=tn["s_p"][b].astype(np.float64),
                cell=tn["cell"][b].astype(np.int64), valid=tn["valid"][b].copy())


COVERS = ("near", "own")                                                        # label_cover (E493): which GT nodes the live labels keep (`contracted`)


def contracted(tk, table, K, cover="near", gt=None, r=LC.R_NEAR, cos=LC.COS_NEAR):
    """the matching of a frame's tokens (pos, dirv, valid in rank order) to its GT nodes and the GT links contracted over the nodes the labels do not keep: what
    `label_frame_live` and `successor_groups` read, made once a frame -> dict(near, d (T, M): `lane_tokcache.near_matrix`; gt, gd (K,): the one-to-one assignment
    of the first K tokens (`assign_greedy`; a given `gt`, the assignment a cache stored: gd None); tok_of (M,): the token assigned to a GT node, -1 none; near_k
    (M,): a valid token among the first K is near the node; covered (M,): the nodes the labels keep; sub: `lane_tok_data.sub_table` of them; kept: their rows;
    cover: the cover it was made under, which `label_frame_live` checks).
    cover "near": a node counts as covered when a token is near it (the labels of the stored caches); "own" (E493): only when a token is assigned to it, so the
    links are contracted over a node near a token but without a token of its own, as over a node no token is near"""
    from lane_center.net.prep.lane_tok_data import sub_table
    if cover not in COVERS:
        raise LaneError(f"label cover {cover!r}: one of {COVERS}")
    M = len(table["pos"])
    near, d = LC.near_matrix(tk["pos"], tk["dirv"], tk["valid"], table["pos"], table["dirv"], r, cos)
    gt, gd = LC.assign_greedy(near, d, K) if gt is None else (np.asarray(gt, int), None)
    got = gt >= 0
    tok_of = -np.ones(M, int)
    tok_of[gt[got]] = np.flatnonzero(got)
    near_k = near[:K].any(0)
    covered = near_k if cover == "near" else tok_of >= 0
    sub = sub_table(table, covered)
    return dict(near=near, d=d, gt=gt, gd=gd, tok_of=tok_of, near_k=near_k, covered=covered, sub=sub, kept=np.flatnonzero(covered), cover=cover)


def label_frame_live(tk, table, r=LC.R_NEAR, cos=LC.COS_NEAR, K=None, allowed=None, ks=LC.KST, cover="near", m=None):
    """the labels of one frame for the live label step: `lane_tokcache.label_frame` (the stored caches' labels; it is in the evaluator hash and stays as it is)
    with a label cover (E493) and the matching `m` of `contracted` handed in (`label_batch`, which gives it to `successor_groups` too; None: made here; one made
    under another cover is refused). Under
    cover "near" every field equals `label_frame`'s bit for bit (net/tests/test_jtoken.py `test_label_cover`, net/tests/test_lane_net.py `fixture`); the copy
    adds n_noown (GT nodes near a valid token without a token of their own: what "own" contracts over). gt_out counts the token coverage (near) under either cover"""
    T = len(tk["pos"])
    K = T if K is None else K
    M = len(table["pos"])
    m = contracted(tk, table, K, cover, r=r, cos=cos) if m is None else m
    assert len(m["gt"]) == K and m["gd"] is not None, f"the matching is of {len(m['gt'])} tokens (the labels: K = {K}) or of a stored assignment (no distances)"
    assert m["cover"] == cover, f"the matching was made under the label cover {m['cover']!r}, the labels ask for {cover!r}"
    near, gt, gd, tok_of, sub, kept = m["near"], m["gt"], m["gd"], m["tok_of"], m["sub"], m["kept"]
    got = gt >= 0
    src, dst = np.asarray(table["src"], int), np.asarray(table["dst"], int)
    long_ = np.asarray(table["long"], bool)
    uout, uin = np.zeros(M, bool), np.zeros(M, bool)
    uout[src[long_]], uin[dst[long_]] = True, True
    gflags, gaux = np.zeros((K, 8), bool), np.zeros((K, 3), bool)
    if got.any():
        gflags[got] = np.asarray(table["flags"], bool)[gt[got]]
        gaux[got] = np.stack([np.asarray(table["sstart"], bool)[gt[got]], uout[gt[got]], uin[gt[got]]], 1)
    gtype = np.zeros(K, np.int8)
    gtype[got] = LC.types_of(gflags[got])
    plong, pscale, pgate, conflict, nosrc, reach = {}, {}, {}, 0, 0, 0
    for l in range(len(sub["src"])):
        a, b = int(kept[sub["src"][l]]), int(kept[sub["dst"][l]])
        i = int(tok_of[a])
        if i < 0:
            nosrc += 1
            continue
        lg, sc, ok = bool(sub["long"][l]), np.asarray(sub["scale"][l], np.float32), False
        for j in np.flatnonzero(near[:K, b]):
            if j == i:
                continue
            g_ = bool(allowed[i, j]) if allowed is not None else False
            ok = ok or g_
            if (i, int(j)) in plong:
                conflict += int(plong[(i, int(j))] != lg)
                if plong[(i, int(j))] or not lg:
                    continue
            plong[(i, int(j))], pscale[(i, int(j))], pgate[(i, int(j))] = lg, sc, g_
        reach += int(ok)
    n = len(plong)
    if n > LC.PMAX:
        raise LC.PairOverflow(n)
    yp = -np.ones((LC.PMAX, 2), np.int16)
    yl, yg = np.zeros(LC.PMAX, bool), np.zeros(LC.PMAX, bool)
    ys = np.full((LC.PMAX, 2), np.nan, np.float32)
    for k, key in enumerate(sorted(plong)):
        yp[k], yl[k], yg[k], ys[k] = key, plong[key], pgate[key], pscale[key]
    both = lambda cov: int((cov[src] & cov[dst]).sum())  # noqa: E731
    valid_k, ep_k = np.asarray(tk["valid"][:K], bool), np.asarray(tk["e_p"][:K])
    deliv = valid_k & (ep_k >= 0.5)
    return dict(gt_id=gt.astype(np.int32), gd=gd.astype(np.float32), gt_type=gtype, gt_flags=gflags, gt_aux=gaux, ypair=yp, ypair_long=yl, ypair_scale=ys, ypair_gate=yg,
                n_gt=np.int32(M), n_gt_assigned=np.int32(got.sum()), n_links=np.int32(len(src)), n_links_c=np.int32(len(sub["src"])), gt_out=np.int32(len(src) - both(m["near_k"])), n_nosrc=np.int32(nosrc),
                n_noown=np.int32((m["near_k"] & (tok_of < 0)).sum()),
                n_reach=np.int32(reach), n_pairs=np.int32(n), n_conflict=np.int32(conflict), n_valid=np.int32(valid_k.sum()), n_deliv=np.int32(deliv.sum()),
                n_deliv_near=np.int32(near[:K][deliv].any(1).sum()), n_gt_deliv_cov=np.int32(near[:K][deliv].any(0).sum()), n_e50_in=np.int32((deliv).sum()),
                cov_nodes_at=np.array([near[:min(k, T)].any(0).sum() for k in ks], np.int32), cov_links_at=np.array([both(near[:min(k, T)].any(0)) for k in ks], np.int32))


def successor_groups(tn, table, gt_id, K, m=None):
    """the target pairs of `label_frame_live` split by the GT successor they stand for (the stage-2 loss `fork='all'`): tn = one frame's tokens (pos,
    dirv, valid; the same as the label step's), table its GT table, gt_id (K,) the labels' one-to-one assignment -> (K, K) uint8, bit g of [i, j] = token j is
    a target of token i for the g-th contracted GT successor of i's node that has one (the 8th bit takes the further ones). The matching and the contraction
    are the label step's own: m, the `contracted` that `label_frame_live` read (`label_batch`; any label cover), else made here from gt_id with the
    cover of the stored caches ('near'), so the result is non-zero exactly at its target pairs"""
    m = contracted(tn, table, K, gt=gt_id) if m is None else m
    near, sub, kept, tok_of = m["near"], m["sub"], m["kept"], m["tok_of"]
    bits, n_succ = np.zeros((K, K), np.uint8), np.zeros(K, int)
    for a, b in zip(sub["src"], sub["dst"]):
        i = int(tok_of[kept[a]])
        if i < 0:
            continue
        js = np.flatnonzero(near[:K, kept[b]])
        js = js[js != i]
        if len(js):                                                             # one bit per successor node with a target token
            bits[i, js] |= np.uint8(1 << min(int(n_succ[i]), 7))
            n_succ[i] += 1
    return bits


def label_batch(tk, tables, token, row, K, allowed=None, groups=False, cover="near"):
    """the label side of a live batch from the DETACHED tokens `tk` (numpy: `label_frame_live`, `densify`) and the GT tables of the frames -> (the dict `lane_ptok_data.collate` makes of the items: valid, ytype, y, ylong, yscale, gt_out, token, row, tokens_np, label;
    the label dicts of `label_frame_live`; the seconds of the per-frame CPU loop). `allowed` = the pair gate (B, K, K) bool of the tokens (`lane_net.pair_gate`) or None; it only feeds statistics (`ypair_gate`, `n_reach` of the label
    dicts: y, ylong, yscale, valid, ytype and the rest are the same without it). groups=True adds ygroup (B, K, K) uint8 (`successor_groups`: the targets per GT successor). cover (E493): the GT nodes
    the labels keep (`contracted`, made once a frame for the labels and the groups). A frame over PMAX target pairs raises `LabelOverflow`"""
    tn = host_tokens(tk)
    items, labs, bits, t0 = [], [], [], time.perf_counter()
    for b in range(len(tables)):
        tb = {k: tn[k][b] for k in ("pos", "dirv", "valid", "e_p")}
        m = contracted(tb, tables[b], K, cover)
        try:
            lab = label_frame_live(tb, cover=cover, m=m, table=tables[b], K=K, allowed=None if allowed is None else allowed[b])
        except LC.PairOverflow as e:
            raise LabelOverflow(token[b], e.pairs) from e
        if groups:
            bits.append(successor_groups(tb, tables[b], lab["gt_id"], K, m=m))
        y, _, ys = LP.densify(lab["ypair"], lab["ypair_long"], lab["ypair_scale"], K)
        if groups:                                                              # the groups are a split of the target pairs, or the loss would train another target
            assert np.array_equal(bits[-1] > 0, y > 0), f"frame {token[b]}: the successor groups are not the label step's target pairs"
        tnp = tokens_np(tn, b)
        items.append(dict(valid=tn["valid"][b], ytype=lab["gt_type"].astype(np.int64), y=y, ylong=LP.chord_long(y, tnp["pos"]), yscale=ys,
                          gt_out=int(lab["gt_out"]), token=token[b], row=int(row[b]), tokens_np=tnp,
                          label=dict(gt_id=lab["gt_id"], gd=lab["gd"], gt_flags=lab["gt_flags"], gt_aux=lab["gt_aux"])))
        labs.append(lab)
    batch = LP.collate(items)
    if groups:
        batch["ygroup"] = torch.from_numpy(np.stack(bits))
    return batch, labs, time.perf_counter() - t0


def head_inputs(tk):
    """the keys the token head reads (`jtoken.INPUTS`: GRAPH_KEYS + valid) of the live tokens `tk`, graph kept: the head's forward reads nothing else, so a trainer can queue `head(head_inputs(tk))` before the label step"""
    return {k: tk[k] for k in GRAPH_KEYS + ("valid",)}


def live_batch(tk, tables, token, row, K, allowed=None, groups=False, cover="near"):
    """the batch of `lane_ptok_data` from the live tokens `tk` of a live B': the token inputs with the graph, the labels as constants (module docstring)"""
    lb, labs, secs = label_batch(tk, tables, token, row, K, allowed, groups, cover)
    batch = head_inputs(tk)
    batch.update({k: v.to(tk["pos"].device) if torch.is_tensor(v) else v for k, v in lb.items()})
    return dict(batch, lab=labs, label_s=secs)
