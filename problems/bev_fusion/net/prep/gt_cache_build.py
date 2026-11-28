"""Prefill the GT cache (data/cache/gt) with several worker processes.

The dataset writes the GT of a sample (keyframes k-1, k, k+1) into the cache on first use, which costs seconds per sample
(map rasterisation) and stalls training; this tool does the same with `workers` processes before training, using the dataset's
own cache writer (`FrontRadarDataset.ground_truth`), so the files are exactly the ones the trainer reads. The cache key contains the
signature of the generator (`FrontRadarDataset.gt_signature()`: GtGenerator source + flags): after an edit of GtGenerator the cache must be built
again. Resumable (existing files are
skipped by the writer). The workers are forks of one process that has loaded the devkit once (memory is shared).

Usage:  python -P -m bev_fusion.net.prep.gt_cache_build <dataroot> <version> <cache_dir> --split train|val|mini_train|mini_val
            [--scenes scene-0003 ...] [--workers 4] [--limit N]
Tests: tests/test_gt_cache_build.py
"""
import argparse
import os
import time

import torch

from bev_fusion.net.prep.nuscenes_dataset import FrontRadarDataset, available_scenes


class _GTOnly(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds.samples)

    def __getitem__(self, i):
        t = time.time()
        self.ds.ground_truth(self.ds.samples[i])
        return time.time() - t


def memoize_keyframes(gt, keep=4):
    """Neighbouring samples share the keyframes k-1, k, k+1: remember the last `keep` keyframe GTs of this process (a worker
    gets consecutive samples). training_sample writes dt / steps into the meta of the dicts it receives, so every hit is
    returned as a copy of the dict and of its meta."""
    orig, memo = gt.keyframe_gt, {}

    def keyframe_gt(token, *args, **kw):
        key = (token, repr(args), repr(sorted(kw.items())))
        if key not in memo:
            if len(memo) >= keep:
                memo.pop(next(iter(memo)))
            memo[key] = orig(token, *args, **kw)
        r = memo[key]
        return {**r, "meta": dict(r["meta"])}
    gt.keyframe_gt = keyframe_gt


def prefill(ds, workers=4, log_every=200, chunk=16):
    """-> (samples, seconds spent in the workers, wall seconds). The workers get chunks of consecutive samples."""
    memoize_keyframes(ds.gt)                                                                # inherited by the forked workers
    n = len(ds.samples)
    chunks = [list(range(i, min(i + chunk, n))) for i in range(0, n, chunk)]
    loader = torch.utils.data.DataLoader(_GTOnly(ds), batch_sampler=chunks, num_workers=workers)
    t0, busy, done = time.time(), 0.0, 0
    for times in loader:
        busy += float(times.sum())
        done += len(times)
        print(f"{done}/{n} samples, {time.time() - t0:.0f} s, {busy / done:.2f} s per sample in the workers", flush=True)
    return n, busy, time.time() - t0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="prefill the GT cache")
    p.add_argument("dataroot")
    p.add_argument("version")
    p.add_argument("cache_dir")
    p.add_argument("--split", required=True)
    p.add_argument("--scenes", nargs="*", default=None, help="scene names (default: the whole split)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    from nuscenes.nuscenes import NuScenes
    root = os.path.expanduser(a.dataroot)
    nusc = NuScenes(a.version, dataroot=root, verbose=False)
    toks = available_scenes(nusc, a.split)
    if a.scenes:
        toks = [t for t in toks if nusc.get("scene", t)["name"] in set(a.scenes)]
    ds = FrontRadarDataset(root, a.version, toks, with_gt=True, cache_dir=a.cache_dir, nusc=nusc)
    if a.limit:
        ds.samples = ds.samples[:a.limit]
    n, busy, wall = prefill(ds, a.workers)
    print(f"done: {n} samples, {wall:.0f} s wall, {busy / max(n, 1):.2f} s per sample in the workers")
