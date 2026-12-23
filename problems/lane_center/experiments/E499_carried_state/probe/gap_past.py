"""does the past hold what the single frame misses? The probe of gap_probe.py with and without the BEV features of 1.5 s and 3 s ago, moved into the present frame by the car's pose (their mean where they
are known, and the share that is known). CPU, a diagnostic; rule R2 (the past only as a carried state) is not touched by it: it asks for the information, not for a design."""
import json, sys, time, numpy as np, torch, warnings; warnings.filterwarnings("ignore"); torch.set_num_threads(3)
import torch.nn as nn, torch.nn.functional as F, GtGenerator
from lane_center.net.prep import lane_live_data as LLD
nA, nB, nV, steps = map(int, sys.argv[1:5]); T0 = time.time(); S = json.load(open("/mnt/c/Linux/auto-research/problems/lane_center/data/splits.json"))["scenes"]; nu = GtGenerator.light_nuscenes(__import__("GtGenerator.suite", fromlist=["x"]).default_root("v1.0-trainval"), "v1.0-trainval", S["train"] + S["val"], radars=False); print("poses open %.0f s" % (time.time() - T0), flush=True)
def pose(tok): s = nu.get("sample", tok); return GtGenerator.pose_matrix(nu.get("ego_pose", nu.get("sample_data", s["data"]["CAM_FRONT"])["ego_pose_token"])), s["scene_token"]
xs = (torch.arange(100) + .5) - 50; G = torch.stack(torch.meshgrid(xs, xs, indexing="ij"), -1)                                 # the cell (i, j) lies at ego x = j - 49.5, ego y = 49.5 - i (measured: the moved past fits the present with 0.87, no motion 0.71)
def warp(m, Tn, To):
    R = torch.tensor(np.linalg.inv(To) @ Tn).float(); A = torch.tensor([[0., 1.], [-1., 0.]]); p = ((G @ A.T) @ R[:2, :2].T + R[:2, 3]) @ A; g = torch.stack([p[..., 1], p[..., 0]], -1)[None] / 50
    return F.grid_sample(m[None], g, align_corners=False)[0], (p.abs().amax(-1) < 50).float()
def load(split, idx):
    d = LLD.LiveData(split, 0, "e292_a"); X, H, Y = [], [], []; bare = LLD.LiveData(split, 0, "e292_a", tables=False); small = lambda o: F.avg_pool2d(o["x"][None].float(), 2)[0]
    for i in map(int, idx):
        o = d[i]; y = torch.zeros(50, 50, dtype=torch.uint8); c = torch.as_tensor(np.array(o["table"]["cell"])).long()
        if len(c): y[c[:, 0], c[:, 1]] = 1
        Tn, sc = pose(o["token"]); s, w = torch.zeros(39, 100, 100), torch.zeros(100, 100)
        for back in (3, 6):
            if i - back < 0: continue
            q = bare.tokens[i - back]; To, so = pose(q)
            if so == sc: m, v = warp(small(bare[i - back]), Tn, To); s += m * v; w += v
        X.append(small(o).half()); H.append(torch.cat([s / w.clamp_min(1), w[None] / 2]).half()); Y.append(y)
    return torch.stack(X), torch.stack(H), torch.stack(Y)
n = len(LLD.LiveData("train", 0, "e292_a", tables=False)); cut = int(n * .7); Vn = len(LLD.LiveData("val", 0, "e292_a", tables=False))
D = [load("train", np.linspace(6, cut - 1, nA)), load("train", np.linspace(cut + 60, n - 1, nB)), load("val", np.linspace(6, Vn - 1, nV))]; print("loaded %.0f s; share of cells with a past %.2f" % (time.time() - T0, float(D[2][1][:, 39].float().gt(0).float().mean())), flush=True)
m, s = D[0][0].float().mean((0, 2, 3), keepdim=True), D[0][0].float().std((0, 2, 3), keepdim=True) + 1e-4
al = float(np.mean([np.corrcoef(((x[k].float() - m[0]) / s[0]).mean(0).flatten()[h[39].flatten() > 0], ((h[k].float() - m[0, k]) / s[0, k]).flatten()[h[39].flatten() > 0])[0, 1] if False else np.corrcoef(x[k].float().flatten()[h[39].flatten() > 0], h[k].float().flatten()[h[39].flatten() > 0])[0, 1] for x, h in zip(D[2][0][::10], D[2][1][::10]) for k in range(32, 39) if (h[39] > 0).any()])); print("correlation of the moved past with the present, the 7 map channels, VAL: %.2f (a wrong warp would be near 0)" % al, flush=True)
def inp(X, H, way): x = (X.float() - m) / s; h = torch.cat([(H[:, :39].float() - m) / s * (H[:, 39:] > 0), H[:, 39:].float()], 1); return torch.cat([x, h * (way == "past")], 1)
def ap(net, X, H, Y, way):
    with torch.no_grad(): p = torch.cat([net(inp(X[i:i + 16], H[i:i + 16], way))[:, 0] for i in range(0, len(X), 16)]).flatten()
    y = Y.flatten().float()[p.argsort(descending=True)]; c = y.cumsum(0); pr = c / torch.arange(1, len(y) + 1); return float((pr * y).sum() / y.sum())
for way, sd in (("now", 0), ("past", 0), ("now", 1), ("past", 1)):
    torch.manual_seed(sd); g = np.random.default_rng(sd); net = nn.Sequential(nn.Conv2d(79, 48, 3, 2, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 2, 2), nn.GELU(), nn.Conv2d(48, 1, 1)); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2); X, H, Y = D[0]
    for k in range(steps):
        i = g.integers(0, len(X), 12); x, y = inp(X[i], H[i], way), Y[i].float()
        if k % 2: x, y = x.flip(-1), y.flip(-1)
        loss = F.binary_cross_entropy_with_logits(net(x)[:, 0], y, pos_weight=torch.tensor(4.)); opt.zero_grad(); loss.backward(); opt.step()
        for q in opt.param_groups: q["lr"] = 3e-3 * (1 - k / steps) + 3e-5
    print("%-5s seed %d  AP other TRAIN scenes %.4f | VAL %.4f" % (way, sd, ap(net, *D[1], way), ap(net, *D[2], way)), "%.0f s" % (time.time() - T0), flush=True)
