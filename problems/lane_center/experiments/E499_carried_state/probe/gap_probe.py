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
net = nn.Sequential(nn.Conv2d(39, 48, 3, 2, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 2, 2), nn.GELU(), nn.Conv2d(48, 1, 1))
opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2); steps = int(sys.argv[4])
def ap(X, Y):
    with torch.no_grad(): p = torch.cat([net((X[i:i + 16].float() - m) / s)[:, 0] for i in range(0, len(X), 16)]).flatten()
    y = Y.flatten().float()[p.argsort(descending=True)]; c = y.cumsum(0); pr = c / torch.arange(1, len(y) + 1); return float((pr * y).sum() / y.sum())
for k in range(steps):
    i = g.integers(0, nA, 12); x = (XA[i].float() - m) / s; y = YA[i].float()
    if k % 2: x, y = x.flip(-1), y.flip(-1)
    loss = F.binary_cross_entropy_with_logits(net(x)[:, 0], y, pos_weight=torch.tensor(4.)); opt.zero_grad(); loss.backward(); opt.step()
    for q in opt.param_groups: q["lr"] = 3e-3 * (1 - k / steps) + 3e-5
    if (k + 1) % (steps // 4) == 0: print("step", k + 1, "AP fitted %.3f | other TRAIN scenes %.3f | VAL %.3f" % (ap(XA[::3], YA[::3]), ap(XB, YB), ap(XV, YV)), "%.0f s" % (time.time() - T0), flush=True)
print("cells with a lane, share: fitted %.3f other %.3f VAL %.3f" % (YA.float().mean(), YB.float().mean(), YV.float().mean()))
