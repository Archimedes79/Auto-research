"""how long must a carried state remember? The probe of gap_past.py with a STATE, as rule R2 allows it: S(t) = g x warp(S(t-1)) + x(t-1 moved into t), W the same for the count; read as S / W and W. It holds the PAST
alone (the present is the probe's first input). `last` = the previous keyframe (0.5 s) alone, g 0.7 and g 0.9 = a memory of about 1.5 s and 5 s. Whole scenes in order; every fourth frame is read. CPU, a diagnostic."""
import json, sys, time, numpy as np, torch, warnings; warnings.filterwarnings("ignore"); torch.set_num_threads(3)
import torch.nn as nn, torch.nn.functional as F, GtGenerator
from GtGenerator.suite import default_root
from lane_center.net.prep import lane_live_data as LLD
nA, nB, steps = map(int, sys.argv[1:4]); T0 = time.time(); S_ = json.load(open("/mnt/c/Linux/auto-research/problems/lane_center/data/splits.json"))["scenes"]
nu = GtGenerator.light_nuscenes(default_root("v1.0-trainval"), "v1.0-trainval", S_["train"] + S_["val"], radars=False); A = torch.tensor([[0., 1.], [-1., 0.]])
def pose(tok): s = nu.get("sample", tok); return GtGenerator.pose_matrix(nu.get("ego_pose", nu.get("sample_data", s["data"]["CAM_FRONT"])["ego_pose_token"])), s["scene_token"]
xs = (torch.arange(100) + .5) - 50; G = torch.stack(torch.meshgrid(xs, xs, indexing="ij"), -1); WAYS = ("last", "g 0.7", "g 0.9"); g_ = torch.tensor([0., .7, .9])[:, None, None, None]
def grid(Tn, To): R = torch.tensor(np.linalg.inv(To) @ Tn).float(); p = ((G @ A.T) @ R[:2, :2].T + R[:2, 3]) @ A; return torch.stack([p[..., 1], p[..., 0]], -1)[None] / 50
def load(split, scenes):
    d, bare = LLD.LiveData(split, 0, "e292_a"), LLD.LiveData(split, 0, "e292_a", tables=False); P = [pose(k) for k in bare.tokens]; order = list(dict.fromkeys(p[1] for p in P)); pick = {order[i] for i in np.linspace(0, len(order) - 1, scenes[0]).astype(int)} if scenes[1] is None else {order[i] for i in scenes[1]}
    X, H, Y, seen, last = [], [], [], None, None
    for i, (Tn, sc) in enumerate(P):
        if sc not in pick: continue
        if sc != seen: st = torch.zeros(3, 40, 100, 100); seen, k, last = sc, 0, None
        read = k % 4 == 2; o = d[i] if read else bare[i]; x = F.avg_pool2d(o["x"][None].float(), 2)[0]
        if last is not None: st = F.grid_sample((g_ * st + torch.cat([last[0], torch.ones(1, 100, 100)])[None]), grid(Tn, last[1]).expand(3, -1, -1, -1), align_corners=False)      # the state of t - 1 and its frame, moved into t
        if read:
            y = torch.zeros(50, 50, dtype=torch.uint8); c = torch.as_tensor(np.array(o["table"]["cell"])).long()
            if len(c): y[c[:, 0], c[:, 1]] = 1
            X.append(x.half()); Y.append(y); w = st[:, 39:]; H.append(torch.cat([st[:, :39] / w.clamp_min(.05) * (w > .05), w / 4], 1).half())
        last, k = (x, Tn), k + 1
    return torch.stack(X), torch.stack(H), torch.stack(Y)
nS = 212; every = list(range(nS)); a = [every[i] for i in np.linspace(0, 147, nA).astype(int)]; b = [every[i] for i in np.linspace(150, nS - 1, nB).astype(int)]
D = [load("train", (0, a)), load("train", (0, b)), load("val", (22, None))]; print([len(z[0]) for z in D], "frames, loaded %.0f s" % (time.time() - T0), flush=True)
m, s = D[0][0].float().mean((0, 2, 3), keepdim=True), D[0][0].float().std((0, 2, 3), keepdim=True) + 1e-4
def inp(X, H, way):
    x = (X.float() - m) / s; h = H[:, max(way, 0)].float(); return torch.cat([x, torch.cat([(h[:, :39] - m) / s * (h[:, 39:] > 0), h[:, 39:]], 1) * (way >= 0)], 1)
def ap(net, X, H, Y, way):
    with torch.no_grad(): p = torch.cat([net(inp(X[i:i + 16], H[i:i + 16], way))[:, 0] for i in range(0, len(X), 16)]).flatten()
    y = Y.flatten().float()[p.argsort(descending=True)]; c = y.cumsum(0); pr = c / torch.arange(1, len(y) + 1); return float((pr * y).sum() / y.sum())
for sd in (0, 1):
    for way in (-1, 0, 1, 2):
        torch.manual_seed(sd); g = np.random.default_rng(sd); net = nn.Sequential(nn.Conv2d(79, 48, 3, 2, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 1), nn.GELU(), nn.Conv2d(48, 48, 3, 1, 2, 2), nn.GELU(), nn.Conv2d(48, 1, 1)); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2); X, H, Y = D[0]
        for k in range(steps):
            i = g.integers(0, len(X), 12); x, y = inp(X[i], H[i], way), Y[i].float()
            if k % 2: x, y = x.flip(-1), y.flip(-1)
            loss = F.binary_cross_entropy_with_logits(net(x)[:, 0], y, pos_weight=torch.tensor(4.)); opt.zero_grad(); loss.backward(); opt.step()
            for q in opt.param_groups: q["lr"] = 3e-3 * (1 - k / steps) + 3e-5
        print("seed %d %-6s AP other TRAIN scenes %.4f | VAL %.4f" % (sd, ("now",) + WAYS and (("now",) + WAYS)[way + 1], ap(net, *D[1], way), ap(net, *D[2], way)), "%.0f s" % (time.time() - T0), flush=True)
