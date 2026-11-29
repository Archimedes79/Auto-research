"""The layer table of the map head (net/model/layers.py) and the 1 m centre-line row (plan 2026-11-03 section 2, "Head spec by kind"); CPU, seconds.

  STEP A, the table: the default layout, the refused rows, and a model with the option off has the stored state_dict keys and shapes (golden hashes,
     the tiny config of v1's test_slots.py).
  STEP B, centreline_1m (off by default): the pooling has a known answer on a hand-made 4 x 4 example (mask max-pool, direction = the mask-weighted mean,
     truncated distance min-pool); the truncated distance equals scipy's exact transform; the pooled targets of a synthetic frame; the loss is finite, an
     oracle prediction costs ~0 and a reversed direction does not; through the tiny model the output 'sem_1m' has the shape (B, 4, X / 2, Y / 2), the loss is
     finite, and a gradient reaches every new parameter and the trunk; a model / loss disagreement on the flag is refused. check_config refuses an odd grid
     for the 1 m row, and the slot kinds that left the code (lift 's', temporal 'ego_gru', radar 'pillars', lane 'rgb'; in the tag v1) with a message, not an
     ImportError.
Run (from the problem folder, with its module path): python -P -m bev_fusion.tests.test_layers
"""
import hashlib
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bev_fusion.net.model import layers as LY
from bev_fusion.net.loss import losses as L
from bev_fusion.tests.support import synthetic_world as sw
from bev_fusion.net.model.cached_model import CachedBEVFusionModel
from bev_fusion.net.model.lift_pd import Grid
from bev_fusion.net.model.model import ModelConfig, check_config
from bev_fusion.tests.support.synthetic_batch import batch_for

torch.set_num_threads(2)
fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


# ------------------------------------------------------------------------------------------------ the synthetic frame
grid = Grid()
X, Y = grid.nx, grid.ny
scene = sw.demo_scene()
gts = {dt: [sw.synthetic_gt(scene.step(dt) if dt else scene, grid)] for dt in (0.0, 0.5)}


# ------------------------------------------------------------------------------------------------ STEP A
print("STEP A: the layout of the table")
base = [("drivable_area", "area", "drivable_area"), ("ped_crossing", "area", "ped_crossing"), ("walkway", "area", "walkway"),
        ("stop_line", "area", "stop_line"), ("carpark_area", "area", "carpark_area"), ("lane_divider", "line", "lane_divider"),
        ("road_divider", "line", "road_divider"), ("lane_divider_dist", "dist", "lane_divider_dist"), ("road_divider_dist", "dist", "road_divider_dist"),
        ("vehicle", "object", "vehicle"), ("pedestrian", "object", "pedestrian"), ("two_wheeler", "object", "two_wheeler")]
check(L.layer_spec() == base, "default layout = the 12 channels of the first design, in that order (areas, line masks, line distances, objects)")
check(L.layer_spec_1m(False) == [], "the 1 m branch has no channel while the option is off")
check(L.BEVLoss(L.LossConfig(centreline_1m=True)).spec == base, "the option does not touch the 0.5 m layout (the same 12 channels with it on)")
check(all(not k.endswith("@1m") for _, _, k in L.layer_spec(True, True)), "no 0.5 m channel points at a pooled target")
for bad, why in ((dict(name="x", kind="blob"), "kind"), (dict(name="x", kind="area", level="2m"), "level"), (dict(name="x", kind="area", dist=True), "dist on an area")):
    try:
        LY.Layer(**bad)
        check(False, f"a row with a bad {why} is refused")
    except ValueError:
        check(True, f"a row with a bad {why} is refused")

# the network: the state_dict of a model with the option off (golden: key + shape rows, made with the code of commit 479100d)
GRID = {"x_max": 16.0, "y_min": -8.0, "y_max": 8.0}                 # 32 x 32 cells
TINY = dict(pretrained="", trunk_pretrained="", grid_kwargs=GRID, oversample=1, c_cam=16, c_rad=8, c_fuse=24, trunk_width=0.25, p_drop=0.0)
GOLDEN = {"default": ({}, 209, "b7e31c1084af7885"), "centrelines": ({"centrelines": True}, 209, "3c6612bfd4da4774"),
          "no dense objects": ({"dense_objects": False}, 209, "04c62437d5e98199"), "no aux heads": ({"aux_heads": False}, 193, "caf7192e586544e3")}


def sd_rows(m):
    return [f"{k} {tuple(v.shape)}" for k, v in m.state_dict().items()]


for name, (kw, n, sha) in GOLDEN.items():
    rows = sd_rows(CachedBEVFusionModel(ModelConfig(**dict(TINY, **kw))))
    check(len(rows) == n and hashlib.sha256("\n".join(rows).encode()).hexdigest()[:16] == sha, f"state_dict keys + shapes of the {name} model = the golden ones ({len(rows)} tensors)")

# ------------------------------------------------------------------------------------------------ STEP B
print("STEP B: the 1 m centre-line row")
check(not L.LossConfig().centreline_1m and not ModelConfig().centreline_1m, "the option is off by default in LossConfig and ModelConfig")
check(L.layer_spec_1m(True) == [("centreline", "line", "centreline@1m"), ("centreline_dist", "dist", "centreline_dist@1m"),
                                ("centreline_cos", "dir", "centreline_dir@1m"), ("centreline_sin", "dir", "centreline_dir@1m")],
      "the 1 m row gives presence, distance, (cos, sin) with the targets 'centreline@1m', 'centreline_dist@1m', 'centreline_dir@1m'")

# the pooling, a hand-made 4 x 4 example (0.5 m cells)
m4 = torch.zeros(1, 1, 4, 4)
m4[0, 0, 0, 0] = 1
m4[0, 0, 2, 2] = m4[0, 0, 2, 3] = m4[0, 0, 3, 3] = 1
d4 = torch.zeros(1, 2, 4, 4)
d4[:, :, 0, 0] = torch.tensor([0.6, 0.8]).view(1, 2)                         # block (0, 0): one line cell
d4[:, :, 2, 2] = torch.tensor([1.0, 0.0]).view(1, 2)                         # block (1, 1): three line cells, headings x, y, y
d4[:, :, 2, 3] = d4[:, :, 3, 3] = torch.tensor([0.0, 1.0]).view(1, 2)
pm, pd, pu = LY.pool_polyline(m4, d4)
check(pm.shape == (1, 1, 2, 2) and pd.shape == (1, 1, 2, 2) and pu.shape == (1, 2, 2, 2), "pooled shapes (B, 1 / 1 / 2, X / 2, Y / 2)")
check(torch.equal(pm[0, 0], torch.tensor([[1.0, 0.0], [0.0, 1.0]])), "mask: max-pool of the 2 x 2 blocks")
check(torch.allclose(pd[0, 0], torch.tensor([[0.0, 0.5], [0.5, 0.0]])), "distance: the block's nearest line cell (0 / 0.5 / 0.5 / 0 m)")
check(torch.allclose(pu[0, :, 0, 0], torch.tensor([0.6, 0.8])) and torch.allclose(pu[0, :, 1, 1], torch.tensor([1 / 3, 2 / 3]))
      and float(pu[0, :, 0, 1].abs().sum() + pu[0, :, 1, 0].abs().sum()) == 0.0,
      "direction: the mask-weighted mean of the block ((0.6, 0.8) is not diluted by the 3 empty cells; (1/3, 2/3) of three cells); 0 in an empty block")
try:
    LY.pool_polyline(torch.zeros(1, 1, 5, 4))
    check(False, "an odd grid is refused")
except ValueError:
    check(True, "an odd grid is refused")

# the truncated distance field against the exact transform
one_cell = torch.zeros(1, 1, 13, 13)
one_cell[0, 0, 6, 6] = 1
td = LY.truncated_distance(one_cell)[0, 0]
want = {(0, 0): 0.0, (1, 0): 0.5, (1, 1): math.sqrt(2) / 2, (2, 1): math.sqrt(5) / 2, (3, 0): 1.5, (4, 0): 2.0, (3, 4): 2.0, (0, -5): 2.0}
check(all(abs(float(td[6 + dx, 6 + dy]) - v) < 1e-6 for (dx, dy), v in want.items()), "truncated distance of one cell: 0, 0.5, 0.707, 1.118, 1.5 m, capped at 2 m (also at 2.5 m)")
try:
    from scipy.ndimage import distance_transform_edt
    rng = np.random.default_rng(0)
    mm = (rng.random((2, 1, 40, 36)) < 0.03).astype(np.float32)
    ref = np.stack([np.minimum(distance_transform_edt(1 - mm[b, 0]) * LY.GT_RES, LY.DIST_MAX) for b in range(2)])[:, None]
    check(np.abs(LY.truncated_distance(torch.from_numpy(mm)).numpy() - ref).max() < 1e-5, "truncated distance = scipy's exact transform (random masks, 2 m cap)")
except ImportError:
    print("SKIP the exact-transform comparison: scipy is not installed")

# the targets of a synthetic frame
cfg1 = L.LossConfig(centreline_1m=True)
T0, T1 = L.build_layer_targets(gts[0.0], L.LossConfig()), L.build_layer_targets(gts[0.0], cfg1)
check(not any("@1m" in k for k in T0), "option off: no pooled target, no weight 'w_lines@1m'")
pm, pd, pu = LY.pool_polyline(T1["centreline"], T1["centreline_dir"])
check(all(torch.equal(T1[k], v) for k, v in (("centreline@1m", pm), ("centreline_dist@1m", pd), ("centreline_dir@1m", pu)))
      and T1["centreline@1m"].shape == (1, 1, X // 2, Y // 2) and T1["centreline_dir@1m"].shape == (1, 2, X // 2, Y // 2) and float(pm.sum()) > 10,
      f"build_layer_targets: the 1 m targets are the pooled 0.5 m ones ({int(pm.sum())} line cells of {pm.numel()}); the 0.5 m centre-line layers are read without centrelines=True")
check(torch.allclose(T1["w_lines@1m"], torch.nn.functional.avg_pool2d(T1["w_lines"], 2)) and all(torch.equal(T1[k], T0[k]) for k in T0 if torch.is_tensor(T0[k])),
      "the 1 m weight is the mean of the 0.5 m line weight; every 0.5 m target and weight is unchanged by the option")
check(float(pd[pm > 0].max()) == 0.0 and float((pd[pm == 0]).min()) > 0.0, "distance is 0 exactly on the line cells, > 0 elsewhere")

# the loss: an oracle costs ~0, a reversed direction does not
spec1 = L.layer_spec_1m(True)
orc = torch.cat([20.0 * (2 * T1["centreline@1m"] - 1), T1["centreline_dist@1m"], T1["centreline_dir@1m"]], 1)     # logits, metres, (cos, sin)
w1 = {"line": T1["w_lines@1m"]}
t_or, g_or = L.map_terms(orc, T1, spec1, w1, cfg1)
check(list(t_or) == ["line_dice.centreline", "line_huber.centreline_dist", "centreline_dir@1m"] and list(g_or) == ["lines"],
      "terms: Dice + Huber of the presence / distance rows, the direction term; one 'lines' group")
check(float(t_or["line_dice.centreline"]) < 1e-4 and float(t_or["line_huber.centreline_dist"]) < 1e-6 and float(t_or["centreline_dir@1m"]) < 1e-5,
      f"oracle prediction: Dice {float(t_or['line_dice.centreline']):.1e}, Huber {float(t_or['line_huber.centreline_dist']):.1e}, direction {float(t_or['centreline_dir@1m']):.1e}")
rev = orc.clone()
rev[:, 2:] = -rev[:, 2:]
t_rv, _ = L.map_terms(rev, T1, spec1, w1, cfg1)
check(float(t_rv["centreline_dir@1m"]) > 0.9 and abs(float(t_rv["line_dice.centreline"]) - float(t_or["line_dice.centreline"])) < 1e-9,
      f"reversed direction: direction term {float(t_rv['centreline_dir@1m']):.2f}, the presence term does not move")
far = orc.clone()
far[:, 1:2] = far[:, 1:2] + 0.8
hub_far = float(L.map_terms(far, T1, spec1, w1, cfg1)[0]["line_huber.centreline_dist"])
check(hub_far > 0.02, f"a distance field 0.8 m off costs (Huber {hub_far:.3f}; the cells beyond the 2 m cap are free)")

# the tiny model with the option on: output, loss, gradient
TINY1 = dict(TINY, centreline_1m=True)


def seeded(**kw):
    torch.manual_seed(0)
    return CachedBEVFusionModel(ModelConfig(**dict(TINY, **kw)))


off, on = seeded(), seeded(centreline_1m=True)
extra = sorted(set(on.state_dict()) - set(off.state_dict()))
check(extra == [f"head_1m.net.{k}" for k in ("0.weight", "1.bias", "1.num_batches_tracked", "1.running_mean", "1.running_var", "1.weight", "3.bias", "3.weight")]
      and not set(off.state_dict()) - set(on.state_dict()), "option on: exactly one new SemanticHead (conv, BN, conv) in the state_dict, nothing else changes")
# the new head is built last: at one seed every other tensor is the same on / off
for kw in ({}, {"aux_heads": False, "dense_objects": False, "object_direction": True}):
    sa, sb = seeded(**kw).state_dict(), seeded(centreline_1m=True, **kw).state_dict()
    check(list(sb)[:len(sa)] == list(sa) and all(k.startswith("head_1m.") for k in list(sb)[len(sa):]) and all(torch.equal(sa[k], sb[k]) for k in sa),
          f"same seed, option on / off ({kw or 'default'}): all {len(sa)} shared tensors equal in value, key order and shape, the 1 m head's keys come last")
on.train()
with torch.no_grad():
    for q in on.parameters():                                       # zero-start layers cut the gradient at init by design (as v1's test_slots did)
        if q.requires_grad and q.abs().max() == 0:
            q.normal_(0, 1e-2)
batch = batch_for(on.cfg)
res = on(batch, dts=(0.0, 0.5))
gx, gy = on.grid.nx, on.grid.ny
check(all(res["out"][dt]["sem_1m"].shape == (2, 4, gx // 2, gy // 2) for dt in (0.0, 0.5)) and res["out"][0.0]["sem"].shape == (2, 12, gx, gy),
      f"output 'sem_1m' (B, 4, {gx // 2}, {gy // 2}) at every dt next to 'sem' (B, 12, {gx}, {gy})")
check(all("sem_1m" not in r["out"][0.0] for r in (off(batch_for(off.cfg), dts=(0.0,)),)), "option off: no 'sem_1m' output")
tgrid = on.grid
tscene = sw.Scene([sw.Box(9.0, -1.75, 4.5, 1.8, 1.5, 0.0, 8.0, 0.0, "car", 10.0)], lanes=[-5.25, -1.75, 1.75, 5.25], v=8.0, omega=0.05)
tg = {dt: [sw.synthetic_gt(tscene.step(dt) if dt else tscene, tgrid)] * 2 for dt in (0.0, 0.5)}
lm = L.BEVLoss(L.LossConfig(centreline_1m=True), tgrid)
out = lm({dt: {k: v for k, v in p.items() if k in ("sem", "sem_1m", "mass")} for dt, p in res["out"].items()}, tg, 1.0)
t1 = {k: v for k, v in out.items() if k.startswith("sem1m.")}
check(len(t1) == 6 and all(torch.isfinite(v) for v in out.values() if torch.is_tensor(v)), f"BEVLoss with the option on: finite, {len(t1)} sem1m terms ({', '.join(sorted({k.split('@')[0] for k in t1}))})")
on.zero_grad()
sum(t1.values()).backward()                                         # the 1 m terms alone: nothing else reaches the new parameters
new = [(n, q) for n, q in on.named_parameters() if n.startswith("head_1m.")]
check(len(new) == 5 and all(q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0 for _, q in new),
      f"a gradient reaches every new parameter ({len(new)} tensors) of the 1 m branch")
check(all(any(q.grad is not None and q.grad.abs().sum() > 0 for q in mod.parameters()) for mod in (on.trunk, on.sem_head.refine)),
      "... and flows on through the sem head's state into the trunk")
on.eval()                                                           # at dt != 0 the branch reads the MOVED state the sem head decodes, not the trunk state S
with torch.no_grad():
    S, v_, w_ = (lambda r: (r["features"], batch["v"].to(r["features"]), batch["omega"].to(r["features"])))(on(batch, dts=(0.0,)))
    for dt in (0.5, -0.5, 0.0):
        x = on.sem_head(S, dt, v_, w_, return_aux=True)[1]["state"]
        want, wrong = on.head_1m(torch.nn.functional.avg_pool2d(x, 2)), on.head_1m(torch.nn.functional.avg_pool2d(S, 2))
        got = on(batch, dts=(dt,))["out"][dt]["sem_1m"]
        check(torch.allclose(got, want, atol=1e-6) and float((wrong - want).abs().max()) > 1e-3,
              f"dt {dt:+.1f}: sem_1m = head_1m(avg_pool(the sem head's moved state)) (max |diff| {float((got - want).abs().max()):.1e}); reading the unmoved trunk state would differ by {float((wrong - want).abs().max()):.2f}")
for lcfg, mdl, why in ((L.LossConfig(), on, "model has the branch, loss does not"), (L.LossConfig(centreline_1m=True), off, "loss has the row, model does not")):
    try:
        with torch.no_grad():
            L.BEVLoss(lcfg, tgrid)({0.0: {k: v for k, v in mdl(batch_for(mdl.cfg), dts=(0.0,))["out"][0.0].items() if k in ("sem", "sem_1m")}}, {0.0: tg[0.0]}, 1.0)
        check(False, f"a disagreement of the flag is refused ({why})")
    except ValueError:
        check(True, f"a disagreement of the flag is refused ({why})")

check_config(ModelConfig(**TINY1))
try:
    check_config(ModelConfig(**dict(TINY1, grid_kwargs=dict(GRID, x_max=15.5))))                    # 31 x 32 cells
    check(False, "check_config refuses an odd grid for centreline_1m")
except ValueError:
    check(True, "check_config refuses an odd grid for centreline_1m")
for kw in ({"lift": "s"}, {"cam_temporal": "ego_gru"}, {"rad_temporal": "ego_gru"}, {"radar_kind": "pillars"}, {"lane_branch": "rgb"}):
    try:
        check_config(ModelConfig(**dict(TINY, **kw)))
        check(False, f"check_config refuses the removed slot kind {kw}")
    except ValueError as e:
        check("removed in v2" in str(e), f"check_config refuses the removed slot kind {kw} with a message: {str(e)[:70]}")

print("test_layers " + ("FAILED: " + "; ".join(fails) if fails else "passed"))
sys.exit(1 if fails else 0)
