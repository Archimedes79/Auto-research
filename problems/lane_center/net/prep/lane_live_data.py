"""The data of the live token path (stage 2, the predict step): the frames of the token cache with their GT tables (none in the predict step), and the label step that makes the batch of
`lane_ptok_data` from LIVE tokens (the tokens of a lane head B' that runs in the step, `lane_net.LaneNet.tokens`) exactly as `lane_tokcache` stores it for the frozen B'.

    ds, dl = loader("train" | "val", seed=0, bs=8, workers=4)        # the frames of the cache of B' seed `seed`, in its order (asserted); TRAIN shuffled
    b = next(iter(dl))                                               # x (B, 39, 200, 200) f16, table (the GT tables), token, row (B,), targets (the dense maps of B''s node loss)
    batch = live_batch(tk, b["table"], b["token"], b["row"], K, allowed)        # tk = the live tokens; allowed = the pair gate (B, K, K) of the caller or None

Frames: `lane_tok_data.TokData(split, res=2.0, feats=True)`; TEST guard: VAL is exactly `data/splits.json['val']` (`check_rows`; the feature files also hold the TEST
rows, never read). `collate` adds `targets` = `node_targets(table)`: exists (50, 50), flags (8, 50, 50), offset / dirv (2, 50, 50), sstart, uout, uin (50, 50).
The batch: the token inputs of the head (`head_inputs`: tok, pos, dirv, e, e_raw, s, uout, uin, flags + valid) keep the graph of the tokens; valid and every label
(ytype, y, ylong, yscale, gt_out, tokens_np, label) are constants made from the DETACHED tokens on the host (`label_frame` + `densify`; ylong on the TOKEN chord), plus
`lab` (the per-frame label dicts: counts) and `label_s` (seconds of the CPU loop). The pair gate only feeds the statistics `ypair_gate` / `n_reach`; it is computed by
the caller (the preprocessing does not import the model). A frame with more target pairs than `lane_tokcache.PMAX` raises `LabelOverflow`.
`LiveData(maps='train')` (D172, the stage-2 option --assign-map): each item also carries a random map of its lane GT and what the assignment labels need
(`map_store.map_item`); `collate` adds maps (the head's map tensors), map_ids and amap (the labels' data).
Tests: net/tests/test_lane_net.py"""
import json
import os
import time

import numpy as np
import torch

from lane_center.training import bflc_paths as BP
from lane_center.net.prep import lane_ptok_data as LP
from lane_center.net.prep import lane_tokcache as LC
from lane_center.net.prep import map_store as MST
from lane_center.net.prep import qtargets as QT

MAP_KEYS = ("pix", "pmap")                                                                              # the reads of the pixel maps (`lane_net.LaneNet.tokens`, a head with `pix`)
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


class LiveData(torch.utils.data.Dataset):
    """the frames of `lane_tok_data.TokData(split, res=2.0, feats=True, tables)` in the order of the E365 cache of B' seed `seed` (asserted against its frames.json); the item is x, token, row and, with
    `tables`, the GT table (tables=False: no ground truth is read, the predict step). `td` (and `cache_dir`, the directory whose frames.json is checked instead of the cache of `seed`) are injected by the
    selftest only"""

    def __init__(self, split="train", seed=0, ident="e292_a", td=None, cache_dir=None, tables=True, maps=None, lines=False):
        injected = td is not None
        if not injected:
            from lane_center.net.prep import lane_tok_data as LT
            td = LT.TokData(split, res=2.0, feats=True, tables=tables)
        assert maps in (None, "train") and (maps is None or tables), f"maps {maps!r}: None, or 'train' (a random map of the lane GT per item, with the GT tables)"
        assert not lines or tables, "lines (the GT centre lines of the curve loss) come with the GT tables"
        self.td, self.split, self.seed, self.tables, self.maps, self.lines = td, split, int(seed), tables, maps, lines
        self.rows, self.tokens = td.rows, td.tokens
        check_rows(split, self.rows)                                        # the TEST guard: VAL = data/splits.json['val'] exactly
        if cache_dir or not injected:
            check_order(cache_dir or LP.cache_dir(split, seed, ident), self.rows, self.tokens)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        o = self.td[i]
        out = dict(x=o["x"], token=o["token"], row=o["row"])
        if self.tables:
            out["table"] = {k: v for k, v in o.items() if k not in out}
        if self.maps == "train" or self.lines:
            import GtGenerator
            g = GtGenerator.load_lane(o["token"])
            if self.maps == "train":                                        # D172: a random map of the frame's lane GT (`map_sim` 'train' mode) and its labels' data
                from lane_center.net.prep import map_sim as MS
                out.update(MST.map_item(g, MS.make_map(g, "train", rng=np.random.RandomState(int(torch.randint(0, 2 ** 31 - 1, ()))))))
            if self.lines:                                                  # D177: the GT centre lines (points every 0.5 m, travel tangents) of the curve loss
                from lane_center.net.prep import qraster as QR
                out["g05"], out["t05"] = QR.centre_points(g, box=50.0)      # the whole window (48 m, the pixel targets' box, would end lines early)
        return out


def collate(b):
    tg = [node_targets(o["table"]) for o in b]
    out = dict(x=torch.stack([o["x"] for o in b]), table=[o["table"] for o in b], token=[o["token"] for o in b], row=torch.tensor([o["row"] for o in b]),
               targets={k: torch.from_numpy(np.stack([t[k] for t in tg])) for k in NODE_KEYS})
    if "mp" in b[0]:                                                        # D172: the map tensors of the head and the labels' data (`map_store`)
        out["maps"], out["map_ids"] = MST.batch_maps([o["mp"] for o in b])
        out["amap"] = [{k: o[k] for k in ("piece_map", "lane_pts", "lane_piece")} for o in b]
    if "g05" in b[0]:                                                       # D177: per frame the GT centre points and tangents (host arrays)
        out["lines"] = [(o["g05"], o["t05"]) for o in b]
    return out


def loader(split="train", seed=0, bs=8, workers=4, shuffle=None, ident="e292_a", maps=None, lines=False):
    shuffle = split == "train" if shuffle is None else shuffle
    ds = LiveData(split, seed, ident, maps=maps, lines=lines)
    return ds, torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, collate_fn=collate, drop_last=shuffle, persistent_workers=workers > 0, prefetch_factor=2 if workers > 0 else None)


class LabelOverflow(RuntimeError):
    """a frame whose live tokens have more target pairs than `lane_tokcache.PMAX` (4096: the cache's own maximum is 646 on TRAIN, 536 on VAL, but tokens that move under the head's loss may grow near-duplicates): `label_frame` raises `PairOverflow`, this names the frame. `.token` = the
    frame, `.pairs` = its pair count. The trainer decides: skip the step and count it, abort after N"""

    def __init__(self, token, pairs):
        super().__init__(f"frame {token}: {pairs} target pairs exceed PMAX {LC.PMAX}")
        self.token, self.pairs = token, pairs


def host_tokens(tk):
    """the token fields that the label step and the read-out writer read, as host arrays of the DETACHED tokens (a device sync)"""
    return {k: tk[k].detach().cpu().numpy() for k in ("cell", "valid", "pos", "dirv", "e_p", "flags_p", "s_p")}


def tokens_np(tn, b):
    """frame b of `host_tokens` as the read-out writer reads it (`lane_ptok_data.to_pred`): float64 pos / dirv / e_p / flags_p / s_p, int cell, bool valid; no GT field"""
    return dict(pos=tn["pos"][b].astype(np.float64), dirv=tn["dirv"][b].astype(np.float64), e_p=tn["e_p"][b].astype(np.float64), flags_p=tn["flags_p"][b].astype(np.float64), s_p=tn["s_p"][b].astype(np.float64),
                cell=tn["cell"][b].astype(np.int64), valid=tn["valid"][b].copy())


def assigned_tables(tn, tables, K):
    """for a thinned token set (`jlive_train --thin-max`): every GT table contracted to the nodes that have a token of their own (`lane_tokcache`'s one-to-one
    assignment of the first K tokens), so that a link through any other node goes on to the next one that has one (`lane_tok_data.sub_table`). Without
    this a node within reach of a token assigned elsewhere counts as covered, its link has no source and the token before it learns a false end. tn = the
    host tokens of the batch (`host_tokens`) -> the list of tables"""
    from lane_center.net.prep import lane_tok_data as LT
    out = []
    for b, t in enumerate(tables):
        near, d = LC.near_matrix(tn["pos"][b], tn["dirv"][b], tn["valid"][b], t["pos"], t["dirv"])
        gt, _ = LC.assign_greedy(near[:K], d[:K], K)
        has = np.zeros(len(t["pos"]), bool)
        has[gt[gt >= 0]] = True
        out.append(LT.sub_table(t, has))
    return out


def assigned_graph(tn, t, K):
    """one frame: tn = its `tokens_np` (pos, dirv, valid), t its GT table -> (a (K, K) bool, flags (K, 8) bool): the ground-truth links between the tokens
    that have a node of their own (`lane_tokcache`'s one-to-one assignment; links contracted over the other nodes) and those nodes' flags"""
    from lane_center.net.prep import lane_tok_data as LT
    near, d = LC.near_matrix(tn["pos"], tn["dirv"], tn["valid"], t["pos"], t["dirv"])
    gt, _ = LC.assign_greedy(near[:K], d[:K], K)
    got = gt >= 0
    flags = np.zeros((K, 8), bool)
    flags[got] = np.asarray(t["flags"], bool)[gt[got]]
    has = np.zeros(len(t["pos"]), bool)
    has[gt[got]] = True
    tok = -np.ones(len(t["pos"]), int)
    tok[gt[got]] = np.flatnonzero(got)
    kept, sub = np.flatnonzero(has), LT.sub_table(t, has)
    a = np.zeros((K, K), bool)
    a[tok[kept[sub["src"]]], tok[kept[sub["dst"]]]] = True
    return a, flags


def successor_groups(tn, table, gt_id, K):
    """the target pairs of `lane_tokcache.label_frame` split by the GT successor they stand for (the stage-2 loss `fork='all'`): tn = one frame's tokens (pos,
    dirv, valid; the same as the label step's), table its GT table, gt_id (K,) the labels' one-to-one assignment -> (K, K) uint8, bit g of [i, j] = token j is
    a target of token i for the g-th contracted GT successor of i's node that has one (the 8th bit takes the further ones). The matching and the contraction
    are the label step's own (`near_matrix`, `sub_table` over the covered nodes), so the result is non-zero exactly at its target pairs"""
    from lane_center.net.prep.lane_tok_data import sub_table
    near, _ = LC.near_matrix(tn["pos"], tn["dirv"], tn["valid"], table["pos"], table["dirv"])
    covered = near[:K].any(0)
    sub = sub_table(table, covered)
    kept = np.flatnonzero(covered)
    tok_of = -np.ones(len(table["pos"]), int)
    got = np.asarray(gt_id) >= 0
    tok_of[np.asarray(gt_id)[got]] = np.flatnonzero(got)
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


def label_batch(tk, tables, token, row, K, allowed=None, groups=False):
    """the label side of a live batch from the DETACHED tokens `tk` (numpy: `label_frame`, `densify`) and the GT tables of the frames -> (the dict `lane_ptok_data.collate` makes of the items: valid, ytype, y, ylong, yscale, gt_out, token, row, tokens_np, label;
    the label dicts of `lane_tokcache.label_frame`; the seconds of the per-frame CPU loop). `allowed` = the pair gate (B, K, K) bool of the tokens (`lane_net.pair_gate`) or None; it only feeds statistics (`ypair_gate`, `n_reach` of the label
    dicts: y, ylong, yscale, valid, ytype and the rest are the same without it). groups=True adds ygroup (B, K, K) uint8 (`successor_groups`: the targets per GT successor).
    A frame over PMAX target pairs raises `LabelOverflow`"""
    tn = host_tokens(tk)
    items, labs, bits, t0 = [], [], [], time.perf_counter()
    for b in range(len(tables)):
        try:
            lab = LC.label_frame({k: tn[k][b] for k in ("pos", "dirv", "valid", "e_p")}, tables[b], K=K, allowed=None if allowed is None else allowed[b])
        except LC.PairOverflow as e:
            raise LabelOverflow(token[b], e.pairs) from e
        if groups:
            bits.append(successor_groups({k: tn[k][b] for k in ("pos", "dirv", "valid")}, tables[b], lab["gt_id"], K))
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
    """the keys the token head reads (`jtoken.INPUTS`: GRAPH_KEYS + valid; MAP_KEYS when the network made them, for a head with `pix`) of the live tokens `tk`, graph kept: the head's forward reads nothing else, so a trainer can queue `head(head_inputs(tk))` before the label step"""
    if "pix" in tk:                                                                                    # a head with `pix` also reads the maps
        return dict(head_inputs({k: v for k, v in tk.items() if k not in MAP_KEYS}), **{k: tk[k] for k in MAP_KEYS})
    return {k: tk[k] for k in GRAPH_KEYS + ("valid",)}


def live_batch(tk, tables, token, row, K, allowed=None, groups=False):
    """the batch of `lane_ptok_data` from the live tokens `tk` of a live B': the token inputs with the graph, the labels as constants (module docstring)"""
    lb, labs, secs = label_batch(tk, tables, token, row, K, allowed, groups)
    batch = head_inputs(tk)
    batch.update({k: v.to(tk["pos"].device) if torch.is_tensor(v) else v for k, v in lb.items()})
    return dict(batch, lab=labs, label_s=secs)
