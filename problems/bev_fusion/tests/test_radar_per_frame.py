"""Tests of the radar branch per camera frame, a variant kept on purpose (DESIGN.md R6: the open line of a radar recursion that learns):
ModelConfig.radar_per_frame in net/model/model.py (`_radar_frames`, `_recur` with the residual rad_mix); CPU, synthetic, seconds.

  1  the config: it needs cam_buffer 'recurrent', rad_temporal 'window_memory' and a radar; a value that is not a bool is refused
  2  the residual starts as the identity (known answer): with rad_mix zero-initialised the fused radar BEV is the radar block's output on the newest frame's
     own sweep, bit for bit, and the outputs do not depend on the older sweeps
  3  once rad_mix is not zero the older sweeps reach the outputs; one training step: the outputs of every dt, the gradient reaches rad_mix, the radar
     temporal block and the radar block; the state carries the fused radar BEV (buf["rad_fused"]) and the radar memory

    python -P -m bev_fusion.tests.test_radar_per_frame      (from the problem folder, with its module path)"""
import torch

from bev_fusion.net.model.cached_model import CachedBEVFusionModel
from bev_fusion.net.model.model import ModelConfig, check_config
from bev_fusion.tests.support.synthetic_batch import batch_for

torch.set_num_threads(2)
GRID = {"x_max": 16.0, "y_min": -8.0, "y_max": 8.0}                 # 32 x 32 cells
TINY = dict(pretrained="", trunk_pretrained="", grid_kwargs=GRID, oversample=1, c_cam=16, c_rad=8, c_fuse=24, trunk_width=0.25, p_drop=0.0)
ON = dict(cam_buffer="recurrent", rad_temporal="window_memory", radar_per_frame=True)


def refused(**kw):
    try:
        check_config(ModelConfig(**dict(TINY, **kw)))
    except ValueError as e:
        return "radar_per_frame" in str(e)
    return False


def with_sweeps(batch, g, shift=0.0):
    """the batch with one radar set per camera frame: frame 0 = batch["radar"], the older frames its detections moved by 0.3 m per frame (+ shift) and
    jittered"""
    seq = [batch["radar"]]
    for k in range(1, batch["K"].shape[1]):
        r = dict(batch["radar"])
        r["x"] = r["x"] - (0.3 + shift) * k + 0.05 * torch.randn(r["x"].shape, generator=g)
        seq.append(r)
    return dict(batch, radar_seq=seq)


def fused_radar(model, batch, dts=(0.0,)):
    """the radar BEV that enters the fusion, and the outputs, of one eval forward"""
    seen = {}
    hook = model.fusion.register_forward_hook(lambda m, args, out: seen.update(rad=args[1].detach().clone()))
    try:
        with torch.no_grad():
            res = model(batch, dts=dts)
    finally:
        hook.remove()
    return seen["rad"], res


def main():
    assert not refused(**ON) and all(refused(**dict(ON, **bad)) for bad in ({"cam_buffer": "window"}, {"rad_temporal": "none"}, {"radar_kind": "off"},
                                                                          {"radar_per_frame": 1}))
    torch.manual_seed(0)
    model = CachedBEVFusionModel(ModelConfig(**dict(TINY, **ON))).eval()
    assert not model.rad_mix.weight.any() and not model.rad_mix.bias.any(), "rad_mix starts at zero"
    g = torch.Generator().manual_seed(1)
    batch = batch_for(model.cfg)
    a, b = with_sweeps(batch, g), with_sweeps(batch, g, shift=2.0)
    rad_a, res_a = fused_radar(model, a)
    rad_b, res_b = fused_radar(model, b)
    with torch.no_grad():
        own = model.radar(a["radar_seq"][0], 2)
    assert torch.equal(rad_a, own) and torch.equal(rad_a, rad_b), "the residual starts as the identity: the newest frame's radar BEV"
    assert torch.equal(res_a["out"][0.0]["sem"], res_b["out"][0.0]["sem"]), "the older sweeps do not reach the outputs yet"
    with torch.no_grad():
        model.rad_mix.weight.normal_(0.0, 0.1)
    rad_a, _ = fused_radar(model, a)
    rad_b, _ = fused_radar(model, b)
    assert float((rad_a - rad_b).abs().max()) > 1e-4, "with rad_mix not zero the older sweeps reach the radar BEV"
    model.train()
    res = model(a, dts=(0.0, 0.5))
    X, Y = model.grid.nx, model.grid.ny
    assert all(res["out"][dt]["sem"].shape == (2, len(model.spec), X, Y) for dt in (0.0, 0.5)) and res["out"][0.0]["obj"]["hm"].shape == (2, 3, X, Y)
    assert res["state"]["buf"]["rad_fused"].shape == (2, 8, X, Y) and set(res["state"]["rad"]) >= {"M", "W", "pose"}
    sum(o["sem"].float().pow(2).mean() + o["obj"]["hm"].float().mean() for o in res["out"].values()).backward()
    for name in ("rad_mix", "rad_temporal", "radar"):
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in getattr(model, name).parameters()), f"no gradient reaches {name}"
    print("test_radar_per_frame passed: the config's needs refused one by one; the residual starts as the identity (the newest sweep's radar BEV bit for bit, "
          "the older sweeps without effect); once rad_mix is not zero they reach the radar BEV; one training step: outputs of every dt, the state carries the "
          "fused radar BEV and the memory, gradients reach rad_mix, rad_temporal and the radar block")


if __name__ == "__main__":
    main()
