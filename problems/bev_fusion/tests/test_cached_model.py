"""Tests of net/model/cached_model.py: the cached model is BEVFusionModel reading the frozen heads' outputs from the batch; CPU, synthetic, seconds.

  1  known answer: on the same features (the live model's image heads replaced by the batch's cached tensors) and the same weights, the cached model gives the
     outputs of the live model bit for bit; it holds every weight but the camera heads
  2  the flags of ModelConfig reach the cached model: camera_off gives a zero camera BEV and never reads the features

    python -P -m bev_fusion.tests.test_cached_model      (from the problem folder, with its module path)
"""
import dataclasses

import torch

from bev_fusion.net.model.cached_model import CachedBEVFusionModel
from bev_fusion.net.model.model import BEVFusionModel, ModelConfig
from bev_fusion.net.prep.feature_cache import FEAT_HW, N_CTX, N_PROB
from bev_fusion.tests.support.synthetic_batch import batch_for

torch.set_num_threads(2)
TINY = ModelConfig(pretrained="", trunk_pretrained="", grid_kwargs={"x_max": 16.0, "y_min": -8.0, "y_max": 8.0}, oversample=1, c_cam=16, c_rad=8, c_fuse=24,
                   trunk_width=0.25)


def test_same_as_live():
    torch.manual_seed(0)
    live = BEVFusionModel(TINY).eval()
    torch.manual_seed(0)
    cached = CachedBEVFusionModel(TINY).eval()
    assert not hasattr(cached, "camera") and set(cached.state_dict()) == {k for k in live.state_dict() if not k.startswith("camera.")}
    cached.load_state_dict({k: v for k, v in live.state_dict().items() if not k.startswith("camera.")})
    batch = batch_for(TINY)
    B, Fn = batch["prob"].shape[:2]
    # the cache's tensors stand in for the image heads
    live.camera.image_features = lambda img, cam_vec: (batch["prob"].flatten(0, 1), batch["ctx"].flatten(0, 1))
    live_batch = dict(batch, img=torch.zeros(B, Fn, 3, *batch["hw"]), cam_vec=torch.zeros(B, Fn, 27))
    with torch.no_grad():
        a, b = live(live_batch, dts=(0.0, 0.5)), cached(batch, dts=(0.0, 0.5))
    for dt in (0.0, 0.5):
        pa, pb = a["out"][dt], b["out"][dt]
        assert torch.equal(pa["sem"], pb["sem"]) and all(torch.equal(pa["obj"][k], pb["obj"][k]) for k in pa["obj"]), dt
    return "the live model's outputs on the same features, bit for bit"


def test_camera_off():
    m = CachedBEVFusionModel(dataclasses.replace(ModelConfig(), camera_off=True)).eval()
    batch = {"prob": torch.rand(2, 3, N_PROB, *FEAT_HW), "ctx": torch.rand(2, 3, N_CTX, *FEAT_HW)}
    out = m.camera_bevs(batch)
    assert out.shape == (2, 3, m.cfg.c_cam, m.grid.nx, m.grid.ny) and float(out.abs().sum()) == 0.0, "camera_off ignored by the cached model"
    return "camera_off: a zero camera BEV"


if __name__ == "__main__":
    done = [test() for test in (test_same_as_live, test_camera_off)]
    print("test_cached_model passed: " + ", ".join(done))
