import torch, numpy as np, torch.nn as nn, sys
torch.set_num_threads(4); R = [r for p in range(3) for r in torch.load("/dev/shm/e499_part%d.pt" % p, weights_only=False)]
sc = sorted({r["scene"] for r in R}); print(len(R), "frames", len(sc), "scenes", sum(len(r["lat"]) for r in R), "nodes")
O = torch.arange(-3, 3.01, .5); C = torch.cat([r["centre1"] for r in R]).float()[..., 0].sigmoid().mean(0); print("centre-line probability across the lane", [round(float(v), 2) for v in C])
def stat(e): e = e.abs().numpy(); return "median %.2f  75%% %.2f  90%% %.2f  over 0.5 m %.3f  over 1 m %.3f" % (np.median(e), *np.percentile(e, [75, 90]), (e > .5).mean(), (e > 1).mean())
class M(nn.Module):
    """a softmax over the places across the lane"""
    def __init__(s, use):
        super().__init__(); s.use = use; c = sum(R[0][k].shape[-1] for k in use if k != "xn"); s.q = nn.Linear(128, 64) if "xn" in use else None
        s.k = nn.Sequential(nn.Linear(c, 64), nn.GELU(), nn.Linear(64, 64)) if c else None; s.o = nn.Parameter(torch.zeros(13, 64)); s.b = nn.Linear(64, 1); nn.init.normal_(s.o, std=.02)
    def forward(s, d):
        h = s.o + (s.k(torch.cat([d[k] for k in s.use if k != "xn"], -1)) if s.k else 0); z = s.b(torch.tanh(h))[..., 0] + ((h * s.q(d["xn"])[:, None]).sum(-1) / 8 if s.q else 0)
        return (z.softmax(-1) * O).sum(-1)
def cat(rs): return {k: torch.cat([r[k] for r in rs]).float() for k in ("xn", "feat1", "feat05", "centre1", "lat", "r")}
res = {}
for fold in range(3):
    te = [r for r in R if sc.index(r["scene"]) % 3 == fold]; tr = [r for r in R if sc.index(r["scene"]) % 3 != fold]; A, B = cat(tr), cat(te)
    for use in (("xn",), ("feat1",), ("feat1", "feat05"), ("xn", "feat1", "feat05")):
        torch.manual_seed(0); m = M(use); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.05); n = len(A["lat"])
        for s in range(700):
            i = torch.randint(0, n, (512,)); d = {k: v[i] for k, v in A.items()}; l = (m(d) - d["lat"]).abs().clamp(max=2).mean(); o.zero_grad(); l.backward(); o.step()
        with torch.no_grad(): res.setdefault(use, []).append(B["lat"] - m(B))
    res.setdefault("as delivered", []).append(B["lat"])
for k in ["as delivered"] + [k for k in res if k != "as delivered"]: print("%-32s" % (k if isinstance(k, str) else "+".join(k)), stat(torch.cat(res[k])))
