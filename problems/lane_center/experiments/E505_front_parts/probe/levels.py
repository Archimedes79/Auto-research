"""Where in the front network do the lanes stand, and where does it know its own training scenes better than new ones: the small probe of E499 (`gap_probe.py`: four layers, which 2 m cells
hold a lane) fitted on each level that `parts.py` kept, on the same frames.

    python -P levels.py <folder of parts.py> [--steps 300] [--seeds 2] [--dev cuda] [--levels stored dec fused cam+rad cam]

AP on `other` (TRAIN scenes the probe has not seen, the front network has) and on `val` (nobody has); the gap between the two is the front network's own. `stored`: the 39 channels the lane network
reads today. `pca N`: a level cut to its N strongest directions (fitted on the fit frames): what a stored form for a whole training would have to hold.
The probe looks about 20 m around a cell and nothing has mixed the cells of `cam` and `rad` before: a lower AP there does not say that a whole network reads less, a smaller GAP does say where the gap is made."""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep.foundation import gcar_features as GF


def cells(split, items):
    d, out = LLD.LiveData(split, 0, "e292_a"), []
    stored = []
    for i in items:
        o = d[int(i)]
        y = torch.zeros(50, 50)
        c = torch.as_tensor(np.array(o["table"]["cell"])).long()
        if len(c):
            y[c[:, 0], c[:, 1]] = 1
        out.append(y)
        stored.append(F.avg_pool2d(o["x"][None, :39].float(), 2)[0].half())
    return torch.stack(out), torch.stack(stored)


def ap(net, X, Y, norm):
    with torch.no_grad():
        p = torch.cat([net(norm(X[i:i + 16]))[:, 0] for i in range(0, len(X), 16)]).flatten()
    y = Y.flatten()[p.argsort(descending=True).cpu()]
    return float((y.cumsum(0) / torch.arange(1, len(y) + 1) * y).sum() / y.sum())


def probe(X, Y, steps, seed, dev):
    """X, Y {fit, other, val} -> the AP on each"""
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    m, s = X["fit"].float().mean((0, 2, 3), keepdim=True).to(dev), X["fit"].float().std((0, 2, 3), keepdim=True).to(dev) + 1e-4
    norm = lambda x: (x.to(dev).float() - m) / s  # noqa: E731
    net = nn.Sequential(nn.Conv2d(X["fit"].shape[1], 48, 3, 2, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 2, 2), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 4, 4), nn.GELU(),
                        nn.Conv2d(48, 1, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    for k in range(steps):
        i = g.integers(0, len(X["fit"]), 12)
        x, y = norm(X["fit"][i]), Y["fit"][i].to(dev)
        if k % 2:
            x, y = x.flip(-1), y.flip(-1)
        loss = F.binary_cross_entropy_with_logits(net(x)[:, 0], y, pos_weight=torch.tensor(4.0, device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        for q in opt.param_groups:
            q["lr"] = 3e-3 * (1 - k / steps) + 3e-5
    return {k: round(ap(net, X[k], Y[k], norm), 4) for k in X}


def pca(X, n):
    """the n strongest directions of the fit frames' cells -> the sets in them, and the share of the variance they hold"""
    v = X["fit"][:, :, ::4, ::4].float().transpose(0, 1).flatten(1)
    mean = v.mean(1, keepdim=True)
    lam, U = torch.linalg.eigh(((v - mean) @ (v - mean).T).double() / v.shape[1])
    U = U[:, -n:].float()
    return {k: torch.stack([torch.einsum("chw,ck->khw", x.float() - mean[..., None], U).half() for x in X[k]]) for k in X}, float(lam[-n:].sum() / lam.sum())


def main():
    warnings.filterwarnings("ignore")
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("folder")
    ap_.add_argument("--steps", type=int, default=300)
    ap_.add_argument("--seeds", type=int, default=2)
    ap_.add_argument("--dev", default="cuda")
    ap_.add_argument("--levels", nargs="+", default=["stored", "dec", "fused", "cam+rad", "cam", "rad", "cam pca 32+rad pca 16", "cam pca 48+rad pca 16"])
    a = ap_.parse_args()
    t0 = time.time()
    torch.set_num_threads(3)
    sets = {k: json.load(open(os.path.join(a.folder, k + ".json"))) for k in ("fit", "other", "val")}
    Y, S = {}, {}
    for k, d in sets.items():
        Y[k], S[k] = cells("val" if k == "val" else "train", d["items"])
    print({k: len(v) for k, v in Y.items()}, f"frames, {time.time() - t0:.0f} s", flush=True)

    # the kept maps lie on the same frames and cells as the stored features: the decoder's output through the fixed basis is the stored dec32 (up to its norm), channel by channel
    mean, base = GF.basis()
    d = torch.from_numpy(np.load(os.path.join(a.folder, "val_dec.npy"), mmap_mode="r")[:24].copy()).float()
    d = torch.einsum("nchw,ck->nkhw", d - torch.tensor(mean).view(1, -1, 1, 1), torch.tensor(base))
    corr = [float(torch.corrcoef(torch.stack([d[:, k].flatten(), S["val"][:24, k].float().flatten()]))[0, 1]) for k in range(d.shape[1])]
    print(f"the decoder's output kept here against the stored features: correlation, median {np.median(corr):.4f}, lowest {min(corr):.4f}", flush=True)
    assert np.median(corr) > 0.95, "other frames, another layout or another network than the stored features"

    def level(name):
        if name == "stored":
            return S, {}
        got, held = [], {}
        for part in name.split("+"):
            k, _, n = part.partition(" pca ")
            X = {q: torch.from_numpy(np.load(os.path.join(a.folder, f"{q}_{k}.npy"))) for q in sets}
            if n:
                X, held[k] = pca(X, int(n))
            got.append(X)
        return {q: torch.cat([x[q] for x in got], 1) for q in sets}, held

    res = {}
    for name in a.levels:
        X, held = level(name)
        rows = [probe(X, Y, a.steps, s, a.dev) for s in range(a.seeds)]
        res[name] = dict(rows=rows, held=held)
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        print(f"{name:26s} channels {X['fit'].shape[1]:4d} | fit {mean['fit']:.3f} | other TRAIN {mean['other']:.3f} | VAL {mean['val']:.3f} | gap {mean['other'] - mean['val']:+.3f}   "
              + " ".join(f"s{i} {r['other']:.3f}/{r['val']:.3f}" for i, r in enumerate(rows)) + (f" | held {held}" if held else "") + f" | {time.time() - t0:.0f} s", flush=True)
        del X
    json.dump(res, open(os.path.join(a.folder, "levels.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
