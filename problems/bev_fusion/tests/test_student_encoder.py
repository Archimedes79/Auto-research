"""Tests of the camera student, a variant kept on purpose (DESIGN.md R9: the open line of a trainable image encoder): the encoder
(net/model/student_encoder.py), its loss against the teachers (net/loss/student_loss.py) and its path through the cached model and the chain
(net/model/cached_model.py, ModelConfig.camera_student, chain.forward_loss with the anchor); CPU, synthetic, under a minute.

  1  the encoder (resnet18, random weights): the six outputs at the sizes of the caches (stride 16: 16 x 44, stride 8: 32 x 88), probabilities = the softmax
     of the logits
  2  the loss, known answers: a student that outputs the teachers (logits = log probabilities, the same context) has every term 0; the opposite context has
     cosl = 2 and mse = 4 x the mean square
  3  the chain: a trainable student replaces frame 0 of both feature sources and only frame 0 (the camera BEV of the older frames equals that of the same
     network without a student, built at the same seed: the student is built last); one training step: the total is the task loss + the anchor weight x
     the anchor, and the gradient reaches the student's backbone, FPN and both heads

    python -P -m bev_fusion.tests.test_student_encoder      (from the problem folder, with its module path)"""
import torch

from bev_fusion.net import chain
from bev_fusion.net.loss.student_loss import anchor_weight, distill_terms
from bev_fusion.net.model.student_encoder import N_CTX, N_DEPTH, StudentEncoder
from bev_fusion.net.prep.feature_cache import collate_cached
from bev_fusion.tests.support.synthetic_batch import keyframe

torch.set_num_threads(2)
MODEL = dict(pretrained="", trunk_pretrained="", oversample=1, c_cam=8, c_rad=8, c_fuse=16, trunk_width=0.25, p_drop=0.0, camera_features="dual")
STUDENT = dict(camera_student="resnet18", student_trainable=True)
CONFIG = dict(feature_cache="synthetic", feature_cache2="synthetic", lane_images="synthetic", gt_cache="", student_anchor=1.0)


def test_encoder():
    torch.manual_seed(0)
    enc = StudentEncoder("resnet18", pretrained=False).eval()
    with torch.no_grad():
        out = enc(torch.randint(0, 256, (2, 3, 256, 704), dtype=torch.uint8))
    for k, hw in (("16", (16, 44)), ("8", (32, 88))):
        assert out["prob" + k].shape == out["logit" + k].shape == (2, N_DEPTH, *hw) and out["ctx" + k].shape == (2, N_CTX, *hw), k
        assert torch.allclose(out["prob" + k], out["logit" + k].softmax(1)) and torch.allclose(out["prob" + k].sum(1), torch.ones(2, *hw))
    return "encoder"


def test_loss():
    g = torch.Generator().manual_seed(0)
    tgt, out = {}, {}
    for k, hw in (("16", (4, 6)), ("8", (8, 12))):
        p = torch.rand(2, N_DEPTH, *hw, generator=g)
        tgt["p" + k], tgt["c" + k] = p / p.sum(1, keepdim=True), torch.randn(2, N_CTX, *hw, generator=g)
        out["logit" + k], out["ctx" + k] = tgt["p" + k].log(), tgt["c" + k].clone()
    same = distill_terms(out, tgt)
    assert all(abs(float(v)) < 1e-5 for v in same.values()), {k: float(v) for k, v in same.items()}
    opposite = distill_terms(dict(out, ctx16=-tgt["c16"]), tgt)
    assert abs(float(opposite["cosl16"]) - 2.0) < 1e-5 and abs(float(opposite["mse16"]) - 4 * float(tgt["c16"].pow(2).mean())) < 1e-4
    return "loss"


def test_chain():
    cfg_off = chain.ChainConfig(**dict(CONFIG, student_anchor=0.0, model=MODEL))
    cfg = chain.ChainConfig(**dict(CONFIG, model=dict(MODEL, **STUDENT)))
    torch.manual_seed(0)
    plain, _, _ = chain.build(cfg_off)
    torch.manual_seed(0)
    model, loss, cached = chain.build(cfg)
    assert cached and model.student is not None and all(p.requires_grad for p in model.student.parameters())
    shared = plain.state_dict()
    assert all(torch.equal(v, shared[k]) for k, v in model.state_dict().items() if not k.startswith("student.")), "the student is built last"
    batch = collate_cached([keyframe(model.cfg, 0)])
    assert batch["prob2"].shape[1] == 3 and batch["lane_img"].shape == (1, 3, 256, 704)
    plain.eval()
    model.eval()
    with torch.no_grad():
        with_student, without = model.camera_bevs(batch), plain.camera_bevs(batch)
    assert with_student.shape == without.shape == (1, 3, 8, model.grid.nx, model.grid.ny)
    assert torch.allclose(with_student[:, 1:], without[:, 1:], atol=1e-6, rtol=0), "the older frames keep the cached teacher outputs"
    assert float((with_student[:, 0] - without[:, 0]).abs().max()) > 1e-3, "frame 0 comes from the student"
    model.train()
    out, res, _ = chain.forward_loss(model, loss, batch, 0.25, "cpu", cfg)
    side = res["student_side"]
    assert side["p16"].shape == side["t_p16"].shape == (1, N_DEPTH, 16, 44) and side["c8"].shape == side["t_c8"].shape == (1, N_CTX, 32, 88)
    total, anchor = float(out["total"].detach()), float(out["student_anchor"].detach())
    want = float(out["total_main"]) + anchor_weight(0.25, 1.0, cfg.student_anchor_floor, cfg.student_anchor_until) * anchor
    assert abs(anchor_weight(0.25, 1.0, 0.1, 0.5) - 0.55) < 1e-12 and anchor > 0 and abs(total - want) < 1e-5 * max(1.0, abs(want)), (total, want)
    out["total"].backward()
    for name in ("backbone", "lateral", "smooth", "head8", "head16"):
        mod = getattr(model.student, name)
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in mod.parameters()), f"no gradient reaches the student's {name}"
    return "chain (frame 0 replaced, anchor in the total, gradients)"


if __name__ == "__main__":
    done = [test() for test in (test_encoder, test_loss, test_chain)]
    print("test_student_encoder passed: " + ", ".join(done))
