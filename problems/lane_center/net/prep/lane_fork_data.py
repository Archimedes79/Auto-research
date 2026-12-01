"""P2 of PLAN_split_spline: the stage-1 batches with every GT successor of a token's node apart (`ygroup`, the loss `loss_jtoken` fork='all').

    ds, dl = loader("train", seed=0, bs=8, workers=4, ident="e292_a" or "runs/<run>/tokens")      # `lane_ptok_data.loader`'s batches + ygroup (B, K, K)

The frames of a finished token cache (`lane_ptok_data.PTokData`) with their GT tables (`lane_tok_data.TokData` on the cache's own gt_splits; a table that is
not stored is computed). The groups are the live path's of stage 2 (`lane_live_data.successor_groups`: from the cached tokens, their one-to-one GT assignment
and the table) and must split exactly the cached target pairs on every item. The same sampler as `lane_ptok_data.loader`: the same frames in the same order.
Test: net/tests/test_jtoken.py"""
import json
import os

import numpy as np
import torch

import GtGenerator  # the ground truth: its public interface only
from lane_center.net.prep import lane_ptok_data as PT
from lane_center.net.prep import lane_tok_data as TD
from lane_center.net.prep.errors import LaneError
from lane_center.net.prep.lane_live_data import successor_groups


class ForkData(torch.utils.data.Dataset):
    def __init__(self, split="train", seed=0, ident="e292_a", dir=None, tables=None):
        """tables: the GT tables by default those of the cache (`TokData` at 2 m on its gt_splits); a test gives its own: an object with .tokens and .table(i)"""
        self.tok = PT.PTokData(split, seed, ident, dir=dir)
        if tables is None:
            with open(os.path.join(self.tok.dir, "meta.json"), encoding="utf-8") as fh:
                meta = json.load(fh)
            now = dict(table_version=TD.TABLE_VERSION, lane_gt=GtGenerator.lane_signature())
            diff = {k: (meta.get(k), v) for k, v in now.items() if meta.get(k) != v}
            if diff:
                raise LaneError(f"{self.tok.dir} was labelled with other GT tables (stored, now): {diff}")
            tables = TD.TokData(split, res=2.0, feats=False, splits=meta.get("gt_splits", "joint"), table=meta.get("gt_table"))
            folder = os.path.basename(os.path.dirname(tables.dir))
            if tables.refined and meta.get("tables") != folder:                 # D198: another parting or table version labelled the cache
                raise LaneError(f"{self.tok.dir} was labelled with other GT tables (stored, now): {(meta.get('tables'), folder)}")
        self.gt = tables
        self.at = {t: i for i, t in enumerate(tables.tokens)}
        missing = [t for t in self.tok.tokens if t not in self.at]
        if missing:
            raise LaneError(f"{len(missing)} frames of the cache {self.tok.dir} have no GT table, e.g. {missing[0]}")
        self.K = self.tok.K

    def __len__(self):
        return len(self.tok)

    def __getitem__(self, i):
        o = self.tok[i]
        t, table, gt_id = o["tokens_np"], self.gt.table(self.at[o["token"]]), o["label"]["gt_id"]
        other = f"frame {o['token']}: the successor groups of its GT table are not the cached target pairs (another GT than the cache's labels?)"
        if gt_id.max(initial=-1) >= len(table["pos"]):                             # the cache assigns a token to a node the table does not have
            raise LaneError(other)
        o["ygroup"] = successor_groups({k: t[k] for k in ("pos", "dirv", "valid")}, table, gt_id, self.K)
        if not np.array_equal(o["ygroup"] > 0, o["y"] > 0):
            raise LaneError(other)
        return o


def collate(b):
    out = PT.collate(b)
    out["ygroup"] = torch.from_numpy(np.stack([o["ygroup"] for o in b]))
    return out


def loader(split="train", seed=0, bs=8, workers=4, ident="e292_a", shuffle=None, dir=None, tables=None):
    shuffle = split == "train" if shuffle is None else shuffle
    ds = ForkData(split, seed, ident, dir=dir, tables=tables)
    return ds, torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, collate_fn=collate, drop_last=shuffle,
                                           persistent_workers=workers > 0, prefetch_factor=2 if workers > 0 else None)
