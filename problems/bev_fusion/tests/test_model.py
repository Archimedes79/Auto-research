"""Tests of net/model/model.py on real data: the committed system (training/configs/base.json through net/chain.py at the CPU size of
tests/support/base_system.py) on two nuScenes mini keyframes from the site's caches, and every swappable kind of a slot; CPU, about a minute.

  1  the config rules: modality dropout off when a sensor is off; the lane branch refused with camera_off
  2  the system: the outputs of every dt in the loss's layout, a finite loss of the chain, the gradient reaches every learned slot (both camera lifts and
     their merge, the camera memory, the lane branch, the radar encoder, the fusion, the trunk, the motion block, the map, object and 1 m heads) and not the
     frozen ResNet-50 stage of the lane branch; sequence mode with the returned state; the camera memory is written inside the camera view only; the true
     keyframe gap per sample (the ego path = the scalar path for the same values)
  3  the true gap per sample moves a static mover (the defaults: no motion block): a 0.45 s gap gives 0.9 x the unknown band of 0.5 s
  4  every swappable kind of a slot runs on the same batch, on the defaults of ModelConfig (lift p, no camera memory, a radar memory, the delta slots and no
     radar, camera off, the recurrent buffer)

    python -P -m bev_fusion.tests.test_model      (from the problem folder, with its module path)
"""
import torch

from bev_fusion.net import chain
from bev_fusion.net.model.cached_model import CachedBEVFusionModel
from bev_fusion.net.model.model import BEVFusionModel, ModelConfig
from bev_fusion.net.model.temporal_fusion import read_memory
from bev_fusion.net.prep.feature_cache import collate_cached
from bev_fusion.net.prep.targets import sample_targets
from bev_fusion.tests.support.base_system import SHRINK, base_system, mini_items

torch.set_num_threads(2)


def test_config_rules():
    assert BEVFusionModel(ModelConfig(pretrained="")).fusion.p_drop == 0.2
    for off in (dict(camera_off=True), dict(radar_kind="off")):    # one sensor off: no modality dropout (it would blank the sample)
        assert BEVFusionModel(ModelConfig(pretrained="", **off)).fusion.p_drop == 0.0, off
    try:
        BEVFusionModel(ModelConfig(pretrained="", camera_off=True, lane_branch="res4"))
        raise AssertionError("lane_branch with camera_off was accepted")
    except ValueError:
        pass
    return "config rules"


def test_system(cfg, model, loss, batch):
    torch.manual_seed(0)
    gts = sample_targets(batch["gt"])
    dts = tuple(sorted(gts))
    assert dts == (-0.5, 0.0, 0.5) and all(len(g) == 2 for g in gts.values()), {k: len(g) for k, g in gts.items()}
    model.train()
    out, res, _ = chain.forward_loss(model, loss, batch, 1.0, "cpu", cfg)
    o, X, Y = res["out"][0.0], model.grid.nx, model.grid.ny
    assert o["sem"].shape == (2, len(model.spec), X, Y) and o["obj"]["hm"].shape == (2, 3, X, Y) and o["sem_1m"].shape[-2:] == (X // 2, Y // 2)
    assert set(res["out"]) == set(dts) and "v_hat" in o and "v_levels" in o and "cam_aux" in o and "v_hat" not in res["out"][0.5]
    assert torch.isfinite(out["total"]) and "radar_aux" in out, {k: float(v.detach()) for k, v in out.items() if torch.is_tensor(v) and v.numel() == 1}
    out["total"].backward()
    for name in ("cam_reduce", "cam_reduce2", "cam_merge", "cam_temporal", "lane", "radar", "fusion", "trunk", "motion_block", "sem_head",
                 "obj_head", "head_1m"):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in getattr(model, name).parameters()), f"no gradient: {name}"
    assert all(p.grad is None for p in model.lane.features.parameters()), "the frozen ResNet-50 stage of the lane branch gets no gradient"
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        # a second call with the returned state and the step since (sequence mode)
        res2 = model(batch, state=res["state"], step=(torch.full((2,), 1 / 12), torch.tensor([5.0, 8.0]), torch.tensor([0.0, 0.1])))
        assert res2["out"][0.0]["sem"].shape == o["sem"].shape and "cam_aux" not in res2["out"][0.0]
        # the camera memory writes only where the camera observes (obs_mass = LiftPD.visibility), nothing outside the view
        vis = model.camera_visibility(batch, o["sem"])                                  # (B, 1, X, Y)
        st = model(batch)["state"]["cam"]
        _, conf = read_memory(st["M"], st["W"], st["pose"], model.cam_temporal.ego_pts, X, Y, model.cam_temporal.mem_grid)
        assert 0.05 < float(vis.mean()) < 0.95, f"visibility covers part of the grid ({float(vis.mean()):.2f})"
        assert float(conf[vis < 0.5].max()) < 1e-4 and float(conf[vis > 0.5].mean()) > 0.1, "memory written inside the camera view only"
        # the true keyframe gap per sample: the ego path equals the scalar path for the same values
        vv, ww = batch["v"].float(), batch["omega"].float()
        base = model(batch, dts=(0.5,))["out"][0.5]
        same = model(batch, dts=(0.5,), ego={0.5: (torch.full((2,), 0.5), vv, ww)})["out"][0.5]
        assert torch.allclose(same["sem"], base["sem"], atol=1e-5) and torch.allclose(same["mass"], base["mass"])
    return f"the base config at the CPU size {SHRINK} (outputs, loss, gradients, sequence mode, memory in view, keyframe gap)"


def test_keyframe_gap(batch):
    """the unknown band of a static mover (no motion block) at dt 0.5 s scales with the true gap: a 0.45 s gap moves 0.9 x"""
    torch.manual_seed(0)
    m = CachedBEVFusionModel(ModelConfig(**SHRINK)).eval()
    v10, w0 = torch.full((2,), 10.0), torch.zeros(2)
    with torch.no_grad():
        unk = lambda gaps: (m(batch, dts=(0.5,), ego={0.5: (torch.tensor(gaps), v10, w0)})["out"][0.5]["mass"] < 0.5).float().mean((1, 2, 3))   # noqa: E731
        u_ref, u_gap = unk([0.5, 0.5]), unk([0.5, 0.45])
    assert abs(float(u_gap[0] - u_ref[0])) < 1e-6 and abs(float(u_gap[1] / u_ref[1]) - 0.9) < 0.05, (u_ref, u_gap)
    return f"0.45 s gap: unknown band {float(u_gap[1] / u_ref[1]):.2f} x the 0.5 s band"


def test_swaps(batch):
    swaps = [{"lift": "p"}, {"cam_temporal": "none"}, {"rad_temporal": "window_memory"}, {"radar_kind": "delta_slots", "c_rad": 64}, {"radar_kind": "off"},
             {"camera_off": True}, {"cam_buffer": "recurrent"}]
    tried = []
    for kw in swaps:
        m = CachedBEVFusionModel(ModelConfig(**dict(SHRINK, **kw))).eval()
        with torch.no_grad():
            r = m(batch, dts=(0.0, 0.5))
        assert r["out"][0.5]["sem"].shape == (2, len(m.spec), m.grid.nx, m.grid.ny), kw
        tried.append("=".join(str(x) for x in next(iter(kw.items()))))
    return "swapped kinds run: " + ", ".join(tried)


if __name__ == "__main__":
    cfg_, model_, loss_ = base_system()
    batch_ = collate_cached(mini_items(cfg_, model_.cfg, 2))
    done = [test_config_rules(), test_system(cfg_, model_, loss_, batch_), test_keyframe_gap(batch_), test_swaps(batch_)]
    print("test_model passed: " + "; ".join(done))
