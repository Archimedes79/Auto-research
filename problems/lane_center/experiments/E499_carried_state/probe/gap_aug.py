"""where does the TRAIN / VAL gap sit: a small probe on the frozen BEV features, fitted on some TRAIN scenes, read on OTHER TRAIN scenes (the frozen camera net knows them, the probe does not) and on VAL
(neither knows them). A gap that shows between the two unseen sets is the frozen net's; one between the fitted and the other TRAIN scenes is the probe's own. CPU, a diagnostic."""
import json, os, sys, time, numpy as np, torch, warnings; warnings.filterwarnings("ignore"); torch.set_num_threads(3)
from lane_center.net.prep import lane_live_data as LLD
import torch.nn as nn, torch.nn.functional as F
nA, nB, nV = map(int, sys.argv[1:4]); T0 = time.time(); S = json.load(open("/mnt/c/Linux/auto-research/problems/lane_center/data/splits.json"))["scenes"]
def load(split, idx):
    d = LLD.LiveData(split, 0, "e292_a"); X, Y = [], []
    for i in idx:
        o = d[int(i)]; y = torch.zeros(50, 50, dtype=torch.uint8); c = torch.as_tensor(np.array(o["table"]["cell"])).long()
        if len(c): y[c[:, 0], c[:, 1]] = 1
        X.append(F.avg_pool2d(o["x"][None].float(), 2)[0].half()); Y.append(y)
    return torch.stack(X), torch.stack(Y)
tr = LLD.LiveData("train", 0, "e292_a", tables=False); n = len(tr); cut = int(n * .7); g = np.random.default_rng(0)      # rows run scene by scene: a cut in the row order parts the scenes (a gap of 60 rows between)
A = np.linspace(0, cut - 1, nA).astype(int); B = np.linspace(cut + 60, n - 1, nB).astype(int); Vn = len(LLD.LiveData("val", 0, "e292_a", tables=False)); V = np.linspace(0, Vn - 1, nV).astype(int)
XA, YA = load("train", A); XB, YB = load("train", B); XV, YV = load("val", V); print(n, "TRAIN frames;", nA, nB, nV, "loaded %.0f s" % (time.time() - T0), flush=True)
m, s = XA.float().mean((0, 2, 3), keepdim=True), XA.float().std((0, 2, 3), keepdim=True) + 1e-4
def ap(net, X, Y, z):
    with torch.no_grad(): p = torch.cat([net(z((X[i:i + 16].float() - m) / s))[:, 0] for i in range(0, len(X), 16)]).flatten()
    y = Y.flatten().float()[p.argsort(descending=True)]; c = y.cumsum(0); pr = c / torch.arange(1, len(y) + 1); return float((pr * y).sum() / y.sum())
inorm = lambda x: (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + .1)
def noise(k): return lambda x: x + k * torch.randn_like(x)
def chan(p): return lambda x: x * (torch.rand(x.shape[0], x.shape[1], 1, 1) > p) / (1 - p)
def gain(k): return lambda x: x * torch.exp(k * torch.randn(x.shape[0], x.shape[1], 1, 1)) + k * torch.randn(x.shape[0], x.shape[1], 1, 1)
def blocks(p): return lambda x: x * F.interpolate((torch.rand(x.shape[0], 1, 10, 10) > p).float(), size=x.shape[-2:], mode="nearest")
def smooth(k): return lambda x: x + k * F.interpolate(torch.randn(x.shape[0], x.shape[1], 25, 25), size=x.shape[-2:], mode="bilinear", align_corners=False)
idt = lambda x: x
V_ = {"plain": (idt, idt), "plain, seed 1": (idt, idt), "per-frame norm": (inorm, idt), "noise 0.5": (idt, noise(.5)), "channel drop 0.2": (idt, chan(.2)), "channel gain 0.3": (idt, gain(.3)), "blocks 0.15": (idt, blocks(.15)), "smooth noise 0.7": (idt, smooth(.7))}
print("shift VAL - other TRAIN of the channel means, in std: mean |.| %.3f; the same between fitted and other %.3f; channel std ratio VAL / other %.3f" % tuple(float(v) for v in (((XV.float().mean((0,2,3)) - XB.float().mean((0,2,3))) / s.flatten()).abs().mean(), ((XA.float().mean((0,2,3)) - XB.float().mean((0,2,3))) / s.flatten()).abs().mean(), (XV.float().std((0,2,3)) / XB.float().std((0,2,3))).mean())), flush=True)
steps = int(sys.argv[4])
for name, (z, aug) in V_.items():
    sd = 1 if "seed 1" in name else 0; torch.manual_seed(sd); g = np.random.default_rng(sd)
    net = nn.Sequential(nn.Conv2d(39, 48, 3, 2, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 2, 2), nn.GELU(), nn.Conv2d(48, 1, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    for k in range(steps):
        i = g.integers(0, nA, 12); x = aug(z((XA[i].float() - m) / s)); y = YA[i].float()
        if k % 2: x, y = x.flip(-1), y.flip(-1)
        loss = F.binary_cross_entropy_with_logits(net(x)[:, 0], y, pos_weight=torch.tensor(4.)); opt.zero_grad(); loss.backward(); opt.step()
        for q in opt.param_groups: q["lr"] = 3e-3 * (1 - k / steps) + 3e-5
    print("%-18s AP other TRAIN scenes %.4f | VAL %.4f" % (name, ap(net, XB, YB, z), ap(net, XV, YV, z)), "%.0f s" % (time.time() - T0), flush=True)
