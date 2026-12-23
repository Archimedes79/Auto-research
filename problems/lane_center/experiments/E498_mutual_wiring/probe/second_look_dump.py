import sys, os, json, time, numpy as np, torch, warnings; warnings.filterwarnings("ignore")
from lane_center.net.model import lane_net as LN
from lane_center.evaluation import adapter as AD, lane_predict as LPR
from lane_center.evaluation.sparse_lanes import graph_eval as GE
from lane_center.net.prep import lane_live_data as LLD
from lane_center.training import bflc_paths as BP
torch.set_num_threads(2)
part, parts, step = map(int, sys.argv[1:4]); run = "E479.a_s0"; rd = os.path.join(BP.RUNS, run)
net, ck = LN.LaneNet.from_checkpoint(os.path.join(rd, "model.pt"), "cpu", 512)
data = LPR.live_data("val", 0, ck["args"]["ident"]); fr = {f.token: f for f in AD.frames_of("val", AD.gt_splits(rd))}
hold = {}; net.head.lnw.register_forward_hook(lambda m, i, o: hold.__setitem__("xn", o))
O = torch.arange(-3, 3.01, 0.5); rows = []; t0 = time.time()
def samp(M, xy):
    n = M.shape[-1]; g = xy / 50.0; g = torch.stack([g[..., 1], g[..., 0]], -1)[None]
    return torch.nn.functional.grid_sample(M.float(), g, align_corners=False, padding_mode="border")[0].permute(1, 2, 0)
for i in list(range(0, len(data), step))[part::parts]:
    o = data[i]; gt = fr[o["token"]].gt; gx, gt_ = [], []
    for p in gt["pts"]:
        q = GE.resample(np.asarray(p, float), .25)
        if len(q) > 1: t = np.gradient(q, axis=0); gx.append(q); gt_.append(t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9))
    if not gx: continue
    gx, gt_ = torch.tensor(np.concatenate(gx)).float(), torch.tensor(np.concatenate(gt_)).float()
    with torch.no_grad():
        x = o["x"][None]; P = net.pyramid(x); _, tk = net.tokens(x, P=P); out = net.head(LN.head_batch(tk, None)); d = net.delivered(tk, out)
        keep = tk["valid"][0].bool() & (out["types"][0].softmax(-1)[:, 0] < .4); pos, dv = d["pos"][0][keep], d["dirv"][0][keep]
        if not len(pos): continue
        D = torch.cdist(pos, gx) + 100 * ((dv @ gt_.T) < .5); m, j = D.min(1); ok = (m < 3) & (pos.abs().max(1)[0] < 48)
        nrm = torch.stack([-dv[:, 1], dv[:, 0]], -1); lat = ((gx[j] - pos) * nrm).sum(1)
        xy = pos[:, None] + O[None, :, None] * nrm[:, None]
        f = {k: samp(P[k], xy)[ok].half() for k in ("feat1", "centre1", "feat05") if k in P}
    rows.append(dict(scene=str(getattr(fr[o["token"]], "scene", i)), xn=hold["xn"][0][keep][ok].half(), lat=lat[ok], r=pos[ok].norm(dim=1), **f))
torch.save(rows, "/dev/shm/e499_part%d.pt" % part); print(part, len(rows), "frames", {k: tuple(v.shape) for k, v in rows[0].items() if torch.is_tensor(v)}, "%.0f s" % (time.time() - t0), sorted(P))
