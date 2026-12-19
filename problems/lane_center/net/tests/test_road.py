"""Spec test of the road output (D199): the road head's modules (their self-tests), the lanes unchanged by it (bit for bit), its checkpoint, the three
training phases on made-up frames (the lane network stays as the base holds it, a finished phase is not run again, changed inputs and the base as
the output are refused, a stop and a resume), the data set and the evaluation on made-up frames, the measures on known graphs and the entry
`lane_train road`. CPU, about a minute, no data, nothing outside a temporary folder.
    python -P -m lane_center.net.tests.test_road
"""
import errno
import json
import os
import pickle
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                  # CPU only
_TMP = tempfile.mkdtemp(prefix="road_test_")
os.environ["RESEARCH_RUNS"] = _TMP                                       # the run root of this test, read when bflc_paths is imported

import numpy as np  # noqa: E402
import torch  # noqa: E402

import GtGenerator  # noqa: E402
from lane_center.evaluation import road_eval as RE  # noqa: E402
from lane_center.net.loss import loss_road as LR  # noqa: E402
from lane_center.net.model import jtoken as JK  # noqa: E402
from lane_center.net.model import lane_net as LN  # noqa: E402
from lane_center.net.model import lane_readout as RO  # noqa: E402
from lane_center.net.model import pyramid as PY  # noqa: E402
from lane_center.net.model import qgraph as QG  # noqa: E402
from lane_center.net.model import road as RD  # noqa: E402
from lane_center.net.model import road_readout as RR  # noqa: E402
from lane_center.net.prep import lane_tok_data as LTD  # noqa: E402
from lane_center.net.prep import road_targets as RT  # noqa: E402
from lane_center.training import bflc_paths as BP  # noqa: E402
from lane_center.training.train import lane_train as LT  # noqa: E402
from lane_center.training.train import road_train as RTR  # noqa: E402
from trainkit import control  # noqa: E402

B_ARGS = dict(width=16, soft_nms=["mnms", 1.75, 0.1])
DECODE = RO.Decode(link_thr=0.05, link_thr_long=0.05, keep_thr=0.9, none_gate=False)


def toy_base():
    """a small lane network with many valid tokens and its stored form (a stage-2 checkpoint)"""
    torch.manual_seed(3)
    b = QG.from_args(B_ARGS)
    with torch.no_grad():
        b.nodes.head1.bias[0] = 3.0
    head = LN.build_head({})
    head.set_step(JK.SWITCH)
    path = os.path.join(_TMP, "base", "model.pt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(state=head.state_dict(), args={}, b_state=b.state_dict(), b_args=B_ARGS), path)
    return b, head, path


def same_lanes(p, q):
    return all(np.array_equal(p[g][k], q[g][k]) for g in ("nodes", "links") for k in p[g] if p[g][k] is not None)


def refuses(call, text):
    try:
        call()
    except (AssertionError, SystemExit) as e:
        assert text in str(e), e
        return
    raise AssertionError(f"not refused: {text}")


def test_network():
    b, head, path = toy_base()
    x = torch.randn(2, 39, 200, 200).half()
    plain = LN.LaneNet(b, head, K=64).eval()
    want = plain.graph(x, DECODE)
    assert sum(len(p["links"]["src"]) for p in want) > 0, "the toy delivers no lanes to compare"
    road = RD.RoadHead((4.0,), width=16, hidden=24, pyramid_width=16)
    both = LN.LaneNet(b, head, K=64, road=road).eval()
    assert not any(p.requires_grad for p in road.parameters()), "frozen in the network"
    assert all(same_lanes(p, q) for p, q in zip(both.graph(x, DECODE), want)), "a road head changes no lane"
    out = both.outputs(x, DECODE)
    assert all(same_lanes(p, q) for p, q in zip(out["lanes"], want)) and len(out["roads"]) == 2 and set(out["roads"][0]) == {"pts", "edges", "lines"}
    refuses(lambda: plain.outputs(x), "no road head")
    ck = LN.load_checkpoint(path)
    ck.update(road_state=road.state_dict(), road_args=road.args)
    stored = os.path.join(_TMP, "both.pt")
    torch.save(ck, stored)
    back = LN.LaneNet.from_checkpoint(stored, K=64)[0]
    assert back.road is not None and all(torch.equal(v, back.road.state_dict()[k]) for k, v in road.state_dict().items())
    assert all(same_lanes(p, q) for p, q in zip(back.graph(x, DECODE), want)), "a checkpoint with a road head gives the same lanes"
    assert LN.LaneNet.from_checkpoint(path, K=64)[0].road is None
    # a road head that reads the node tokens gets them as it was trained on them: before the close-token step of the delivery (the marks are read after it)
    with torch.no_grad():
        d = plain.tokens(x)[1]["tok"].shape[-1]
    reader = RD.RoadHead((4.0,), width=16, hidden=24, pyramid_width=16, read=dict(tok_d=d, reads=2, maps=True, land=False))
    thin = LN.LaneNet(b, head, K=64, road=reader, nms=dict(along=3.0, side=2.0, width=0.1, gamma=12.0, protect=0.0)).eval()
    with torch.no_grad():
        raw, late = thin.tokens(x, nms=False)[1]["e"], thin.tokens(x)[1]["e"]
    assert torch.equal(raw, plain.tokens(x)[1]["e"]) and not torch.equal(raw, late), "the toy's tokens thin at the delivery"
    seen, cache = [], reader.token_cache
    reader.token_cache = lambda tk: seen.append(tk["e"]) or cache(tk)
    for decode in (RR.LANE_OWN, RR.LANE_MARKS):
        assert len(thin.roads(x, decode)) == 2
    assert len(seen) == 2 and all(torch.equal(e, raw) for e in seen), "the tracer's read-out reads the tokens before the close-token step"
    del reader.token_cache


class _Frames(torch.utils.data.Dataset):
    """made-up frames in the shape of `road_targets.RoadData`: random features, the road level of a straight road with a fork"""

    def __init__(self, split, paths=RT.PATHS, truth=True, graph="road", ego=0.0):
        self.paths = paths

    def __len__(self):
        return 4

    def __getitem__(self, i):
        roads, succ, curves = _roads()
        torch.manual_seed(i)
        out = dict(x=torch.randn(39, 200, 200), row=i, i=i, maps=torch.from_numpy(RT.targets(roads, curves)))
        if self.paths:
            out.update({k: torch.from_numpy(v) for k, v in RT.sample_paths(roads, succ, curves, self.paths, np.random.default_rng(i)).items()})
        return out


def _roads():
    line = lambda a, b: np.linspace(a, b, int(np.hypot(*np.subtract(b, a))) + 1)  # noqa: E731
    turn = np.array([(0.0, 0.0), (0.6, 4.0), (2.4, 7.0), (5.5, 9.2), (10.0, 10.0)])
    roads = [line((0, -50), (0, 0)), line((0, 10), (0, 50)), line((10, 10), (50, 10))]
    return roads, {0: [1, 2], 1: [], 2: []}, {(0, 1): line((0, 0), (0, 10)), (0, 2): turn}


def test_training():
    _, _, base = toy_base()
    real = RT.RoadData
    RT.RoadData = _Frames
    try:
        out = os.path.join(_TMP, "run", "model.pt")
        argv = ["--name", "run/road", "--base", base, "--out", out, "--levels", "4", "--steps", "3", "3", "2", "--bs", "2", "--workers", "0", "--width", "16",
                "--hidden", "24"]
        assert RTR.main(argv) == 0
        first = LN.load_checkpoint(out)
        was = LN.load_checkpoint(base)
        assert all(torch.equal(v, first["b_state"][k]) for k, v in was["b_state"].items()) and all(torch.equal(v, first["state"][k])
                                                                                                 for k, v in was["state"].items()), "the lanes are the base's"
        assert first["road_args"]["levels"] == [4.0] and first["road_base"]["sha256"] == BP.file_sha256(base)
        torch.manual_seed(0)
        fresh = RD.RoadHead.of_args(first["road_args"])
        for part in ("fuse", "maps", "gru", "out"):
            assert any(not torch.equal(v, first["road_state"][k]) for k, v in fresh.state_dict().items() if k.startswith(part)), part
        for phase in RTR.PHASES:
            assert os.path.isfile(os.path.join(_TMP, "run", "road", phase, ".done")), phase
        assert RTR.main(argv) == 0
        again = LN.load_checkpoint(out)
        assert all(torch.equal(v, again["road_state"][k]) for k, v in first["road_state"].items()) and again["road_train"]["phases_before"] == list(RTR.PHASES)
        digest = BP.file_sha256(base)
        refuses(lambda: RTR.main(argv[:5] + [base] + argv[6:]), "the base itself")
        refuses(lambda: RTR.main(argv + ["--bs", "3"]), "other inputs (bs)")
        assert BP.file_sha256(base) == digest, "the base is never rewritten"
        # a stop in the middle of the tracker phase, then the same command again: the phase goes on at its step, with its roll-out length
        argv2 = ["--name", "run2/road", "--control-dir", os.path.join(_TMP, "step"), "--out", os.path.join(_TMP, "run2", "model.pt")] + argv[2:4] + argv[6:]
        argv2[argv2.index("--steps") + 1 : argv2.index("--steps") + 4] = ["2", "4", "1"]
        os.makedirs(os.path.join(_TMP, "step"))
        asked, rolled = [], []
        stop, roll = control.stop_requested, RTR.roll
        control.stop_requested = lambda folder: "test" if folder.endswith("step") and asked.append(folder) is None and len(asked) == 5 else None
        RTR.roll = lambda phase, step, steps: (rolled.append((phase, step)), roll(phase, step, steps))[1]
        try:
            try:
                RTR.main(argv2)
            except SystemExit as e:
                assert e.code == control.EXIT_STOPPED, e.code
            else:
                raise AssertionError("the stop request ends the training")
            assert not os.path.exists(os.path.join(_TMP, "run2", "model.pt")) and rolled == [("tracker", 0), ("tracker", 1)], rolled
            del rolled[:]
            assert RTR.main(argv2) == 0 and rolled == [("tracker", 2), ("tracker", 3), ("joint", 0)], rolled
        finally:
            control.stop_requested, RTR.roll = stop, roll
    finally:
        RT.RoadData = real
    assert [RTR.roll("tracker", s, 100) for s in (0, 10, 20, 50)] == [3, 6, 9, 12] and RTR.roll("joint", 0, 100) == 12


class _Tokens:
    """made-up frames in the place of `lane_tok_data.TokData`"""

    def __init__(self, split, **kw):
        self.tokens = ["%032d" % i for i in range(3)]

    def __len__(self):
        return 3

    def __getitem__(self, i):
        torch.manual_seed(100 + i)
        return dict(x=torch.randn(39, 200, 200).half(), token=self.tokens[i], row=i)


def test_data_and_evaluation():
    roads, _, curves = _roads()
    gt = dict(roads=roads, conn=np.array(list(curves)), curves=list(curves.values()))
    real = LTD.TokData, GtGenerator.load_road
    LTD.TokData, GtGenerator.load_road = _Tokens, lambda token: gt
    try:
        data = RT.RoadData("train", paths=6)
        torch.manual_seed(7)
        a = data[1]
        torch.manual_seed(7)
        b = data[1]
        assert set(a) == {"x", "row", "i", "maps", "pts", "n", "s0", "end", "dpos", "davail", "dpick", "mpos", "ok"} and a["maps"].shape == (RT.CHANNELS, 100, 100)
        assert a["pts"].shape == (6, RT.POINTS, 2) and torch.equal(a["pts"], b["pts"]), "the same seed draws the same paths"
        assert "pts" not in RT.RoadData("train", paths=0)[0] and "maps" not in RT.RoadData("val", truth=False)[0]
        model, out = os.path.join(_TMP, "run", "model.pt"), os.path.join(_TMP, "eval")
        assert RE.main(["--model", model, "--split", "val", "--every", "2", "--out", out, "--workers", "0"]) == 0
        with open(os.path.join(out, "road_val.json"), encoding="utf-8") as f:
            result = json.load(f)
        assert result["frames"] == 2 and result["road_signature"] == GtGenerator.road_signature() and "f1" in result["measures"], result
        with open(os.path.join(out, "road_val.pkl"), "rb") as f:
            assert sorted(pickle.load(f)) == ["%032d" % i for i in (0, 2)]
        assert result["graph"] == "road" and result["decode"]["car"] is False and result["car"]["turns"] >= 1, result
        _lane_evaluation(model, roads, curves)
    finally:
        LTD.TokData, GtGenerator.load_road = real


def _lane_evaluation(model, roads, curves):
    """a checkpoint whose head was trained on the lane graph is measured against the lane pieces, with the lane decode"""
    ids = ["p%d" % k for k in range(len(roads))]
    pieces = [dict(id=ids[k], pts=r, succ=[ids[b] for a, b in curves if a == k]) for k, r in enumerate(roads)]
    assert RT.lane_graph(dict(pieces=pieces))["conn"].tolist() == [[0, 1], [0, 2]]
    ck = LN.load_checkpoint(model)
    ck["road_train"] = dict(ck["road_train"], graph="lane")
    stored, out = os.path.join(_TMP, "lane", "model.pt"), os.path.join(_TMP, "lane_eval")
    os.makedirs(os.path.dirname(stored), exist_ok=True)
    torch.save(ck, stored)
    real = GtGenerator.load_lane, GtGenerator.lane_signature
    GtGenerator.load_lane, GtGenerator.lane_signature = lambda token: dict(pieces=pieces), lambda rig="lane_center": "made-up"
    try:
        assert RE.main(["--model", stored, "--split", "val", "--every", "2", "--out", out, "--workers", "0"]) == 0
    finally:
        GtGenerator.load_lane, GtGenerator.lane_signature = real
    with open(os.path.join(out, "road_val.json"), encoding="utf-8") as f:
        result = json.load(f)
    assert result["graph"] == "lane" and result["road_signature"] == "made-up" and result["decode"] == RR.LANE_DECODE, result
    assert set(result["car"]) == {"points_covered", "path_found", "turns_found", "turns"} and result["car"]["turns"] >= 1, result


def test_losses():
    torch.manual_seed(0)
    straight = np.stack([np.zeros(101), np.linspace(-50, 50, 101)], 1)
    right = np.stack([np.linspace(0, 40, 41), np.zeros(41) + 10], 1)
    first = straight[:61]
    roads = [first, straight[60:], right]
    curves = {(0, 1): straight[60:61].repeat(2, 0), (0, 2): np.array([(0.0, 10.0), (0.0, 10.0)])}
    succ = {0: [1, 2], 1: [], 2: []}
    paths = RT.sample_paths(roads, succ, curves, 16, np.random.default_rng(0))
    batch = {k: torch.from_numpy(v)[None] for k, v in paths.items()}
    batch["maps"] = torch.from_numpy(RT.targets(roads, curves))[None]
    head = RD.RoadHead((4.0,), width=16, hidden=24, pyramid_width=8)
    P = dict(feat1=torch.randn(1, 8, 100, 100), feat2=torch.randn(1, 24, 50, 50), feat4=torch.randn(1, 24, 25, 25))
    maps, feat = head(P)
    px, pp = LR.pixel_loss(maps, batch["maps"])
    tr, tp, info = LR.tracker_loss(head, maps, feat, batch, 6)
    # (a head without the token read has none of the read's terms: merge, at, first)
    assert torch.isfinite(px) and torch.isfinite(tr) and set(pp) == set(LR.WEIGHTS) and set(tp) == set(LR.TRACK) - {"pixel", "merge", "at", "first"}, (px, tr, tp.keys())
    (px + tr).backward()
    dead = [n for n, p in head.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert not dead, dead
    # the tracker's loss alone reaches the pixel layer (end to end)
    head.zero_grad()
    maps, feat = head(P)
    LR.tracker_loss(head, maps, feat, batch, 6)[0].backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in head.pixel_params()), "the tracker's loss reaches the whole pixel layer"
    # the ideal maps: a perfect pixel layer costs next to nothing
    ideal = torch.zeros(1, RD.OUT, 100, 100)
    ideal[:, RD.ON] = (batch["maps"][:, RT.ON_T] * 20 - 10)
    ideal[:, RD.OFF] = batch["maps"][:, RT.OFF_T]
    ideal[:, RD.DIR] = (batch["maps"][:, RT.DIR_T] * 20 - 10)
    ideal[:, RD.ENTRY] = torch.logit(batch["maps"][:, RT.ENTRY_T].clamp(1e-4, 1 - 1e-4))
    ideal[:, RD.FORK] = torch.logit(batch["maps"][:, RT.FORK_T].clamp(1e-4, 1 - 1e-4))
    assert LR.pixel_loss(ideal, batch["maps"])[0] < 0.25 * px, (LR.pixel_loss(ideal, batch["maps"])[0], px)
    empty = dict(batch, ok=torch.zeros_like(batch["ok"]))
    assert float(LR.tracker_loss(head, *head(P), empty, 3)[0].detach()) == 0.0


def test_measures():
    roads, _, curves = _roads()
    true = RE.graph_of(roads, curves)
    m = RE.Measures()
    m.add(dict(true, lines=[]), true)
    r = m.result()
    assert r["f1"] == 1.0 and r["path_f"] > 0.999 and r["turns"] >= 1 and r["turns_found"] == 1.0 and r["wrong_way"] == 0.0, r
    m = RE.Measures()
    m.add(dict(pts=np.zeros((0, 2)), edges=np.zeros((0, 2), int), lines=[]), true)
    r = m.result()
    assert r["f1"] == 0.0 and r["turns_found"] == 0.0 and r["path_found"] == 0.0, r
    m = RE.Measures()
    back = dict(pts=true["pts"], edges=true["edges"][:, ::-1], lines=[])
    m.add(back, true)
    assert m.result()["f1"] == 0.0 and m.result()["wrong_way"] == 1.0, m.result()
    assert RE.turn_changes([np.stack([np.zeros(30), np.arange(30.0)], 1)]).max() < 1e-6
    # no way, no turning movement: a westward fork and a northbound road that are not connected (the pair of them was counted)
    west, north = np.arange(41) * 0.5, np.arange(100) * 0.5
    pts = np.concatenate([np.stack([-20 - west, np.zeros(41)], 1), np.stack([-20 - west[1:], 0.05 * west[1:]], 1), np.stack([np.full(100, 10.0), north - 25], 1)])
    edges = [(k, k + 1) for k in range(40)] + [(0, 41)] + [(k, k + 1) for k in range(41, 80)] + [(k, k + 1) for k in range(81, 180)]
    assert RE.turn_pairs(dict(pts=pts, edges=np.array(edges))) == []
    # the car's part: what can be driven from under the car, nothing behind a fork it cannot go back to
    part = RE.car_part(true)
    assert len(part["pts"]) and part["pts"][:, 1].min() > -2.5 and part["pts"][:, 0].max() > 40, (part["pts"].min(0), part["pts"].max(0))
    assert not len(RE.car_part(dict(true, pts=true["pts"] + (20.0, 0.0)))["pts"]), "no lane under the car"


def test_entry():
    base = json.load(open(os.path.join(BP.ROOT, "training", "configs", "base.json"), encoding="utf-8"))
    assert base["road"]["enabled"] == 0, "the road output is off in the base config"
    cfg = dict(base, name="E1.a_s1", seed=1)
    cfg["road"] = dict(base["road"], enabled=1, base="runs/E441.curves_s0/model.pt")
    got = RTR.parse(LT.road_args(cfg, cfg["road"]["base"]))
    assert (got.name, got.seed, got.base, got.out) == ("E1.a_s1/road", 1, "runs/E441.curves_s0/model.pt", "runs/E1.a_s1/model.pt"), got
    assert got.levels == base["road"]["levels"] and got.steps == base["road"]["steps"] and got.mem is None
    assert (got.graph, got.ego) == ("road", 0.0), "null in the config: the road head of before"
    lane = RTR.parse(LT.road_args(dict(cfg, road=dict(cfg["road"], graph="lane", ego=0.15)), cfg["road"]["base"]))
    assert (lane.graph, lane.ego) == ("lane", 0.15), lane
    path = os.path.join(_TMP, "cfg.json")
    for stage, change, text in (("road", dict(enabled=0), "road.enabled"), ("road", dict(base=None), "road.base"), ("stage2", {}, "road.base with stage 2")):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(cfg, out_root=BP.RUNS, road=dict(cfg["road"], **change)), f)
        refuses(lambda: LT.main([stage, path]), text)
    assert RTR.parse(LT.road_args(cfg, "runs/x/model.pt", "/step")).control_dir == "/step" and got.control_dir is None


def test_read_again():
    """a ground truth read that fails with ENOMEM is made again (WSL's file share of a Windows drive); any other error, and ENOMEM every time, still ends it"""
    def failing(code, times):
        calls = []

        def load(token):
            calls.append(token)
            if len(calls) <= times:
                raise OSError(code, os.strerror(code))
            return "read"
        return load, calls
    real, RT.time.sleep = RT.time.sleep, lambda seconds: None
    try:
        load, calls = failing(errno.ENOMEM, 2)
        assert RT.stored(load, "t") == "read" and len(calls) == 3, calls
        for code, times, expected in ((errno.ENOMEM, RT.READ_TRIES, RT.READ_TRIES), (errno.ENOENT, 1, 1)):
            load, calls = failing(code, times)
            try:
                RT.stored(load, "t")
            except OSError as e:
                assert e.errno == code and len(calls) == expected, (e, calls)
            else:
                raise AssertionError("the error must come through")
    finally:
        RT.time.sleep = real


def main():
    for module in (PY, RD, RT, RR):
        module._selftest()
    for t in (test_losses, test_network, test_training, test_data_and_evaluation, test_measures, test_entry, test_read_again):
        t()
        print(t.__name__, "ok", flush=True)
    print("test_road ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
