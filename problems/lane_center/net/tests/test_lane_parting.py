"""Spec test of the parted lane GT in the problem (D188, D195: `net/prep/lane_parting.py`, the moving itself in the GT tool) on synthetic lane GT graphs, by
hand: the parted graphs, their node tables, the config switch, the score GT's copy. Run: python -P -m lane_center.net.tests.test_lane_parting"""
import copy
import os
import pickle
import tempfile

import numpy as np

from lane_center.net.prep import lane_parting as LP
from lane_center.net.prep import qtargets as QT

R = 15.0                                                    # the radius of the turning connector
S_HAND = R * np.arccos(1.0 - 0.5 / R)                       # its arc length where it lies 0.5 m beside the straight branch: 3.89 m
PER_POINT = ("tier", "tier_src", "vis", "occ")


def _arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.asarray(p, float), axis=0), axis=1))]


def _piece(pid, pts, **kw):
    p = QT._piece(pid, pts, **kw)
    n = len(p["pts"])
    p.update(tier=np.full(n, 3, np.uint8), tier_src=np.zeros(n, np.uint8), vis=np.ones(n, bool), occ=np.zeros(n, bool))
    return p


def _arc_pts(sign, length=20.0, step=0.5):
    t = np.arange(0.0, length + 1e-9, step) / R
    return np.stack([sign * R * (1.0 - np.cos(t)), R * np.sin(t)], 1)


def _line(y0, y1, x=0.0, step=0.5):
    y = np.arange(y0, y1 + 1e-9, step)
    return np.stack([np.full(len(y), x), y], 1)


def _graph(pieces, events):
    return dict(pieces=pieces, events=events, lines=dict(lane_divider=[], road_divider=[], boundary=[]))


def split_graph(branches=("S", "R"), length=20.0):
    """a lane that splits at (0, 0) into a straight lane S and connectors turning right R (and left L)"""
    pts = dict(S=_line(0.0, 40.0), R=_arc_pts(1.0, length), L=_arc_pts(-1.0, length))
    pts["T"] = _line(0.0, 40.0)
    A = _piece("A", _line(-40.0, 0.0), succ=list(branches), start_open=True)
    A["tier"][:] = 1
    bs = [_piece(b, pts[b], kind="connector" if b in "RL" else "lane", pred=["A"], end_open=True, inter=b in "RL") for b in branches]
    ev = [dict(type="split", pos=np.array([0.0, 0.0]), **{"in": ["A"], "out": list(branches)}, dirs_in=np.array([[0, 1.0]]), dirs_out=np.zeros((len(branches), 2)), partial=False),
          dict(type="stop", pos=np.array([0.0, 0.0]), on="A", s=40.0, n_succ=len(branches), **{"in": ["A"], "out": list(branches)}, dirs_in=np.array([[0, 1.0]]),
               dirs_out=np.zeros((len(branches), 2)), partial=False)]
    ev += [dict(type="window", io="out", pos=p["pts"][-1].copy(), **{"in": [p["id"]], "out": []}, dirs_in=np.zeros((1, 2)), dirs_out=np.zeros((0, 2)), partial=False)
           for p in bs]                                  # as at the window border: a suppressed connector keeps its end node
    return _graph([A] + bs, ev)


def merge_graph():
    """the mirror image: two lanes that merge at (0, 0) into one going on"""
    g = split_graph()
    flip = lambda p: (p * np.array([1.0, -1.0]))[::-1].copy()   # noqa: E731
    A = _piece("A", flip(g["pieces"][0]["pts"]), pred=["S", "R"], end_open=True)
    bs = [_piece(p["id"], flip(p["pts"]), kind=p["kind"], succ=["A"], start_open=True, inter=p["id"] == "R") for p in g["pieces"][1:]]
    ev = [dict(type="merge", pos=np.array([0.0, 0.0]), **{"in": ["S", "R"], "out": ["A"]}, dirs_in=np.zeros((2, 2)), dirs_out=np.zeros((1, 2)), partial=False),
          dict(type="exit", pos=np.array([0.0, 0.0]), on="A", s=0.0, n_pred=2, **{"in": ["S", "R"], "out": ["A"]}, dirs_in=np.zeros((2, 2)), dirs_out=np.zeros((1, 2)), partial=False)]
    ev += [dict(type="window", io="in", pos=p["pts"][0].copy(), **{"in": [], "out": [p["id"]]}, dirs_in=np.zeros((0, 2)), dirs_out=np.zeros((1, 2)), partial=False) for p in bs]
    return _graph([A] + bs, ev)


def _whole(g):
    for p in g["pieces"]:
        n = len(p["pts"])
        assert all(len(p[k]) == n for k in PER_POINT), p["id"]
        seg = p["segments"]
        assert seg[0]["i0"] == 0 and seg[-1]["i1"] == n - 1 and all(a["i1"] + 1 == b["i0"] for a, b in zip(seg[:-1], seg[1:])), (p["id"], seg)
        d = np.linalg.norm(np.diff(p["pts"], axis=0), axis=1)
        assert d.max() < 0.9 and d.min() > 1e-3, (p["id"], d.min(), d.max())     # beside P: 0.25 sideways, up to 0.75 along


def test_split():
    g = split_graph()
    before = copy.deepcopy(g)
    g2, st = LP.parted(g)
    for a, b in zip(before["pieces"], g["pieces"]):
        assert np.array_equal(a["pts"], b["pts"]) and a["segments"] == b["segments"], "the input is changed"
    assert st["split"] == 1 and st["split_moved"] == 1 and st["merge"] == 0, st
    _whole(g2)
    A, S, C = g2["pieces"]
    split, stop = g2["events"][:2]
    P = split["pos"]
    s = float(_arc(A["pts"])[-1] - 40.0)
    assert abs(s - S_HAND) < 0.3, (s, S_HAND)
    assert np.allclose(A["pts"][-1], P) and np.allclose(S["pts"][0], P) and np.allclose(C["pts"][0], P), "the trunk ends at P, the branches start there"
    assert abs(P[0] - 0.25) < 0.05 and abs(P[1] - S_HAND) < 0.3, P                       # midway between the straight lane and the connector, 0.5 m apart
    assert np.allclose(stop["pos"], [0, 0]) and stop["on"] == "A" and abs(stop["s"] - 40.0) < 1e-6, "the stop keeps its place"
    assert split["dirs_out"].shape == (2, 2) and split["dirs_out"][1, 0] > split["dirs_out"][0, 0] + 0.1, "the connector leaves to the right"
    assert A["segments"][-1]["kind"] == "lane", ("one branch places nodes on the trunk (the straight lane): the trunk does too", A["segments"])
    assert (A["tier"] == 1).sum() >= 81, "the incoming lane keeps its labels"
    nt = QT.node_table(g2)
    at = lambda q: int(np.argmin(np.linalg.norm(nt["pos"] - q, axis=1)))                 # noqa: E731
    i, j = at([0.0, 0.0]), at(P)
    assert i != j and nt["flags"][i, QT.FI["stop"]] and not nt["flags"][i, QT.FI["split"]], "an entry at the joint, no fork"
    assert nt["flags"][j, QT.FI["split"]] and not nt["flags"][j, QT.FI["stop"]], "the fork at the parting point"
    k = i                                                                               # entry -> (nodes of the trunk, one branch being a lane) -> fork
    for _ in range(4):
        assert (nt["src"] == k).sum() == 1, "one way from the entry to the fork"
        k = int(nt["dst"][nt["src"] == k][0])
        if k == j:
            break
    assert k == j and (nt["src"] == j).sum() == 2, "two branches leave the fork"


def test_no_kink():
    """beside P no branch turns more than its lane does plus the return onto it (no back step), and 3 m beyond the cut it lies on its lane again"""
    for g, kind in ((split_graph(("S", "R")), "split"), (merge_graph(), "merge")):
        g2, _ = LP.parted(g)
        for old, new in zip(g["pieces"][1:], g2["pieces"][1:]):
            q = new["pts"]
            d = np.diff(q, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            turn = np.degrees(np.arccos(np.clip((d[:-1] * d[1:]).sum(1), -1.0, 1.0)))
            assert turn.max() < 20.0, (kind, old["id"], turn.max())
            far = q[:-14] if kind == "merge" else q[14:]              # beyond the blend (7 m from the cut)
            gap = np.linalg.norm(far[:, None] - old["pts"][None], axis=2).min(1)
            assert gap.max() < 0.06, (kind, old["id"], gap.max())


def _held(g2):
    """no event node of the table is wired to a point away from it, and no link runs backwards"""
    nt = QT.node_table(g2)
    off = np.cumsum([0] + [len(p["pts"]) for p in g2["pieces"]])
    for m in np.flatnonzero(nt["flags"].any(1)):
        q = nt["pts"][off[nt["piece"][m]] + nt["j"][m]]
        assert np.linalg.norm(q - nt["pos"][m]) < 0.6, (m, nt["flags"][m], q, nt["pos"][m])
    for a, b in zip(nt["src"], nt["dst"]):
        v = nt["pos"][b] - nt["pos"][a]
        assert (v @ nt["dirv"][a]) > -1.0, ("a link runs backwards", nt["pos"][a], nt["pos"][b])


def test_events_stay_wired():
    """a stop or an exit at the joint stays on its lane after the move (found 2026-12-01: with a window event at the same place the entry was wired to a branch
    that starts at P)"""
    g = split_graph(("S", "R"))
    win = dict(type="window", io="in", pos=np.array([0.0, 0.0]), **{"in": [], "out": ["A"]}, dirs_in=np.zeros((0, 2)), dirs_out=np.zeros((1, 2)), partial=False)
    g["events"].insert(2, win)
    g2, _ = LP.parted(g)
    stop = g2["events"][1]
    assert stop["on"] == "A" and stop["in"] == ["A"] and stop["out"] == ["A"] and stop["dirs_out"].shape == (1, 2) and stop["dirs_out"][0, 1] > 0.9, stop
    _held(g2)
    # an exit at the start of a branch of the split: it lies in the part that became the trunk
    g = split_graph(("S", "R"))
    g["events"].append(dict(type="exit", pos=np.array([0.0, 0.0]), on="R", s=0.0, n_pred=1, **{"in": ["A"], "out": ["R"]}, dirs_in=np.zeros((1, 2)),
                            dirs_out=np.zeros((1, 2)), partial=False))
    g2, _ = LP.parted(g)
    ex = g2["events"][-1]
    assert ex["on"] == "A" and ex["in"] == ["A"] and ex["out"] == ["A"] and abs(ex["s"] - 40.0) < 0.3, ex
    _held(g2)
    # a stop at the end of a branch of a merge: it lies in the part that became the trunk of the outgoing piece
    g = merge_graph()
    n = float(_arc(g["pieces"][1]["pts"])[-1])
    g["events"].append(dict(type="stop", pos=np.array([0.0, 0.0]), on="S", s=n, n_succ=1, **{"in": ["S"], "out": ["A"]}, dirs_in=np.zeros((1, 2)),
                            dirs_out=np.zeros((1, 2)), partial=False))
    g2, _ = LP.parted(g)
    stop = g2["events"][-1]
    assert stop["on"] == "A" and stop["in"] == ["A"] and stop["out"] == ["A"] and abs(stop["s"] - S_HAND) < 0.3, stop
    _held(g2)


def test_split_in_an_intersection():
    """both branches connectors inside an intersection: the trunk gives no node, the entry links straight to the fork"""
    g = split_graph(("R", "L"))
    g2, st = LP.parted(g)
    assert st["split_moved"] == 1, st
    _whole(g2)
    A = g2["pieces"][0]
    assert A["segments"][-1]["kind"] == "connector" and A["segments"][-1]["in_intersection"], A["segments"]
    nt = QT.node_table(g2)
    P = g2["events"][0]["pos"]
    at = lambda q: int(np.argmin(np.linalg.norm(nt["pos"] - q, axis=1)))                 # noqa: E731
    i, j = at([0.0, 0.0]), at(P)
    assert i != j and (nt["src"] == i).sum() == 1 and int(nt["dst"][nt["src"] == i][0]) == j and (nt["src"] == j).sum() == 2, "entry -> fork -> two branches"


def test_merge():
    g = merge_graph()
    g2, st = LP.parted(g)
    assert st["merge"] == 1 and st["merge_moved"] == 1, st
    _whole(g2)
    A, S, C = g2["pieces"]
    merge, ex = g2["events"][:2]
    P = merge["pos"]
    s = float(_arc(A["pts"])[-1] - 40.0)
    assert abs(s - S_HAND) < 0.3 and abs(P[1] + S_HAND) < 0.3, (s, P)
    assert np.allclose(A["pts"][0], P) and np.allclose(S["pts"][-1], P) and np.allclose(C["pts"][-1], P)
    assert abs(ex["s"] - s) < 0.3 and np.allclose(ex["pos"], [0, 0]), "the exit keeps its place, further along its piece"
    nt = QT.node_table(g2)
    j = int(np.argmin(np.linalg.norm(nt["pos"] - P, axis=1)))
    assert nt["flags"][j, QT.FI["merge"]] and (nt["dst"] == j).sum() == 2, "the merge at the parting point"


def test_left_alone():
    same = split_graph(("S", "T"))
    g2, st = LP.parted(same)
    assert st["never"] + st["short"] == 1 and st["split_moved"] == 0, st
    assert all(np.array_equal(a["pts"], b["pts"]) for a, b in zip(same["pieces"], g2["pieces"]))
    g3, st = LP.parted(split_graph(("S", "R"), length=3.0))
    assert st["short"] == 1 and st["split_moved"] == 0, st
    gap = merge_graph()                                       # a third lane into A that ends 3 m before the joint (a gap of the map)
    late = _piece("G", _line(-40.0, -3.0), succ=["A"], start_open=True)
    gap["pieces"].append(late)
    gap["pieces"][0]["pred"] = ["S", "R", "G"]
    g4, st = LP.parted(gap)
    assert st["gap"] == 1 and st["merge_moved"] == 0 and all(np.array_equal(a["pts"], b["pts"]) for a, b in zip(gap["pieces"], g4["pieces"])), st
    _held(g4)
    three, st = LP.parted(split_graph(("S", "R", "L")))
    assert st["split_moved"] == 1, st
    P = three["events"][0]["pos"]
    assert abs(P[0]) < 0.05 and 2.5 < P[1] < 4.0, ("three branches: the first parting, between the two turning ones, which part sooner", P)
    _whole(three)


def test_polylines():
    g = split_graph(("S", "R"))
    flat = dict(tokens=["A", "S", "R"], pts=[p["pts"].astype(np.float32) for p in g["pieces"]], edges=[(0, 1), (0, 2)])
    out, st = LP.parted_polylines(flat)
    assert st["split_moved"] == 1 and out["tokens"] == flat["tokens"] and out["edges"] == flat["edges"], st
    P = out["pts"][0][-1]
    assert np.allclose(P, out["pts"][1][0]) and np.allclose(P, out["pts"][2][0]) and abs(P[1] - S_HAND) < 0.3 and out["pts"][0].dtype == np.float32, P
    assert np.array_equal(flat["pts"][0], g["pieces"][0]["pts"].astype(np.float32)), "the input is changed"


def test_config():
    """the config switch reaches the token cache and stage 2; stage 1 refuses it without the run's own cache"""
    from lane_center.training.train import lane_train as LT
    cfg = dict(name="E1.p_s0", seed=0, from_run="", gt_splits="parting", tokens=dict(enabled=1), stage1=dict(ident="e292_a", head_seed_offset=2),
               stage2=dict(head_run=None, steps=1))
    a = LT.stage_args(cfg, "stage2")
    assert a[a.index("--gt-splits") + 1] == "parting", a
    assert "--gt-splits" not in LT.stage_args(cfg, "stage1") and "--gt-splits" not in LT.stage_args(dict(cfg, gt_splits=None), "stage2")
    for stage in ("stage1", "stage2"):
        for change, why in ((dict(tokens=dict(enabled=0)), "tokens.enabled"), (dict(from_run="E0.x_s0"), "another GT"),
                            (dict(stage2=dict(head_run="e373_cb_s0", steps=1)), "another GT")):
            try:
                LT.stage_args(dict(cfg, **change), stage)
            except SystemExit as e:
                assert why in str(e), (stage, change, e)
            else:
                raise AssertionError(f"{stage}: gt_splits parting with {change} is not refused")
    # D198: the refined table for the stored GT reaches the same places, with the same refusals
    r = dict(cfg, gt_splits=None, gt_table="refined")
    a = LT.stage_args(r, "stage2")
    assert a[a.index("--gt-table") + 1] == "refined" and "--gt-splits" not in a, a
    assert "--gt-table" not in LT.stage_args(r, "stage1") and "--gt-table" not in LT.stage_args(cfg, "stage2")
    # PLAN_split_spline P7: a run with its own stage 0 is no longer refused (stage 0 learns the same labels: test_qgraph_train)
    for stage in ("stage1", "stage2"):
        LT.stage_args(dict(cfg, stage0=dict(enabled=1)), stage)
        LT.stage_args(dict(r, stage0=dict(enabled=1)), stage)
    for change, why in ((dict(tokens=dict(enabled=0)), "tokens.enabled"), (dict(from_run="E0.x_s0"), "another GT")):
        try:
            LT.stage_args(dict(r, **change), "stage2")
        except SystemExit as e:
            assert why in str(e) and "gt_table" in str(e), (change, e)
        else:
            raise AssertionError(f"gt_table refined with {change} is not refused")
    try:
        LP.score_gt_path("x", "val", "middle")
    except Exception as e:  # noqa: BLE001
        assert "gt splits" in str(e), e
    else:
        raise AssertionError("an unknown gt splits is not refused")


def test_score_gt_rows():
    """the VAL part holds the TEST rows too: only the named rows are moved, every other row of the copy is None; without rows it is refused"""
    g = split_graph(("S", "R"))
    flat = dict(tokens=["A", "S", "R"], pts=[p["pts"].astype(np.float32) for p in g["pieces"]], edges=[(0, 1), (0, 2)])
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "graph_gt_val.pkl"), "wb") as fh:
            pickle.dump([flat, flat, flat], fh)
        st = LP.write_score_gt(d, "val", rows=[2, 0])
        with open(os.path.join(d, "graph_gt_val_parting.pkl"), "rb") as fh:
            out = pickle.load(fh)
        assert st["frames"] == 2 and st["split_moved"] == 2 and len(out) == 3 and out[1] is None and out[0] is not None and out[2] is not None, st
        try:
            LP.write_score_gt(d, "val")
        except Exception as e:  # noqa: BLE001
            assert "holdout" in str(e), e
        else:
            raise AssertionError("the val part without rows is not refused")


def test_hops():
    """gt_splits reaches every place that reads the GT: the token cache of the step `tokens`, the live batches, the tables, the centre lines, the score GT
    (real VAL frames; the stored lane GT and the parted score GT of the data folder)"""
    import argparse
    import json

    import GtGenerator
    from lane_center.evaluation import adapter as AD
    from lane_center.net.prep import lane_gt_data as LD
    from lane_center.net.prep import lane_live_data as LLD
    from lane_center.net.prep import lane_table as LTB
    from lane_center.net.prep import lane_tok_data as TD
    from lane_center.net.prep import lane_tokcache as LC
    from lane_center.net.prep import qraster as QR
    from lane_center.training import bflc_paths as BP
    from lane_center.training.train import jlive_train as JLT
    from lane_center.training.train import lane_train as LT
    seen = []
    keep = BP.RUNS, LC.build, LLD.loader, LLD.check_run_sha
    with tempfile.TemporaryDirectory() as d:
        try:
            BP.RUNS, LC.build = d, lambda a, load, gate: seen.append(a.gt_splits)
            cfg = dict(name="E1.p_s0", seed=0, out_root=d, from_run="", gt_splits="parting", stage0=dict(enabled=0), stage1=dict(ident="e292_a", head_seed_offset=2),
                       stage2=dict(head_run=None), tokens=dict(enabled=1, K=512, f2=1, workers=0))
            with open(os.path.join(d, "c.json"), "w", encoding="utf-8") as fh:
                json.dump(cfg, fh)
            assert LT.main(["tokens", os.path.join(d, "c.json")]) == 0 and seen == ["parting", "parting"], seen
            LLD.check_run_sha = lambda *a: None
            LLD.loader = lambda *a, **k: (None, k.get("splits"))
            assert JLT.batches(0, 8, 0, "b", "e292_a", splits="parting") == "parting"
        finally:
            BP.RUNS, LC.build, LLD.loader, LLD.check_run_sha = keep
        td = TD.TokData("val", res=2.0, cache=os.path.join(d, "tables"), feats=False, splits="parting")
        for i in range(len(td)):
            g = GtGenerator.load_lane(td.tokens[i])
            if LP.parted(g)[1]["split_moved"] >= 1:
                break
        want = TD.frame_table(LP.parted(g)[0], 2.0, refined=True)
        old = TD.frame_table(g, 2.0)
        got = td.table(i)
        assert f"parting{LP.VERSION}r" in td.dir and all(np.array_equal(got[k], want[k], equal_nan=got[k].dtype.kind == "f") for k in TD.TABLE), "the tables of a parted TokData"
        assert len(old["pos"]) != len(want["pos"]) or not np.array_equal(old["pos"], want["pos"]), "this frame's tables differ between the two GTs"
        stored = TD.TokData("val", res=2.0, cache=os.path.join(d, "tables"), feats=False, table="refined")
        assert os.path.basename(os.path.dirname(stored.dir)).endswith(f"_joint{LTB.VERSION}") and stored.refined and td.refined, stored.dir
        want_r = TD.frame_table(g, 2.0, refined=True)
        got_r = stored.table(i)
        assert all(np.array_equal(got_r[k], want_r[k], equal_nan=got_r[k].dtype.kind == "f") for k in TD.TABLE), "the refined tables of the stored GT"
        assert not TD.TokData("val", res=2.0, cache=None, feats=False).refined
        ds = LLD.LiveData("val", 0, "e292_a", td=TD.TokData("val", res=2.0, cache=os.path.join(d, "tables"), splits="parting"), lines=True, splits="parting")
        assert ds.td.splits == "parting"
        item = ds[i]
        assert np.array_equal(item["g05"], QR.centre_points(LP.parted(g)[0], box=50.0)[0]), "the centre lines of the curve loss"
        # the pixel targets of a one-run training (E457's `pixels`) come from the moved graph too
        got_p = LLD.LiveData("val", 0, "e292_a", td=ds.td, pixels=True, splits="parting")[i]["pix"]
        want_p, old_p = LD.pixel_item(LP.parted(g)[0]), LD.pixel_item(g)
        assert sorted(got_p) == sorted(want_p) and all(np.array_equal(got_p[k].numpy(), want_p[k].numpy()) for k in want_p), "the pixel targets of the parted GT"
        assert any(not np.array_equal(want_p[k].numpy(), old_p[k].numpy()) for k in want_p), "this frame's pixel targets differ between the two GTs"
        run = os.path.join(d, "run")
        os.makedirs(run)
        for conf, name in ((dict(gt_splits="parting"), "graph_gt_val_parting.pkl"), (dict(gt_splits=None), "graph_gt_val.pkl"),
                           (dict(score_gt="parting"), "graph_gt_val_parting.pkl"), (dict(gt_splits="parting", score_gt="joint"), "graph_gt_val.pkl")):
            with open(os.path.join(run, "config.json"), "w", encoding="utf-8") as fh:
                json.dump(conf, fh)
            assert AD.GT_FILES[AD.gt_splits(run)] == name, (conf, name)
        if os.path.isfile(os.path.join(BP.B123, AD.GT_FILES["parting"])):
            a, b = AD.frames_of("val", "joint"), AD.frames_of("val", "parting")
            assert any(len(x.gt["pts"][0]) != len(y.gt["pts"][0]) or not np.array_equal(x.gt["pts"][0], y.gt["pts"][0]) for x, y in zip(a[:50], b[:50])), "the parted score GT is read"
        else:
            print("the parted score GT is not written yet (python -P -m lane_center.net.prep.lane_parting val): its reading is not tested")
        assert AD.source(run, "VAL.val").describe()["gt_version"] == "graph_gt_val.pkl", "the source follows the run's config"


def test_split_eval():
    """`evaluation/split_eval.py` on delivered graphs drawn by hand: splits and merges at nodes and at the parting of the drawn curves, the fork kinds"""
    from lane_center.evaluation import split_eval as SE

    def seg(slope, a, b):
        y = np.arange(a, b + 0.1, 1.0)
        return np.stack([slope * y, y], 1)

    box = (-50, 50, -50, 50)
    trunk, on, off = seg(0.0, -20, 0), seg(0.0, 0, 20), seg(0.25, 0, 20)
    gt = dict(pts=[trunk, on, off], edges=[(0, 1), (0, 2)])
    # the GT as delivered: the node is hit, the drawn curves are 0.5 m apart 2.2 m after it
    r = SE.measure([(gt, gt)], box)
    assert r["split.node.1m"]["recall"] == r["split.node.1m"]["precision"] == 1.0, r["split.node.1m"]
    assert r["split.curve.3m"]["recall"] == 1.0 and r["split.curve.1m"]["recall"] == 0.0, (r["split.curve.3m"], r["split.curve.1m"])
    assert r["forks_all_branches"] == dict(share=1.0, gt=1) and r["forks"] == dict(per_frame=1.0, rejoin=0.0, same=0.0), (r["forks_all_branches"], r["forks"])
    assert r["merge.node.3m"]["gt"] == 0 and r["frames"] == 1
    # one branch alone: no fork, not all branches
    r = SE.measure([(dict(pts=[trunk, on], edges=[(0, 1)]), gt)], box)
    assert r["forks_all_branches"]["share"] == 0.0 and r["split.node.3m"]["recall"] == 0.0 and r["split.curve.3m"]["delivered"] == 0, r
    # a jump link beside two pieces: a delivered fork that rejoins where no road splits
    a, b = seg(0.0, 0, 4), seg(0.0, 4, 20)
    lane = dict(pts=[trunk, a, b], edges=[(0, 1), (1, 2)])
    jumped = dict(pts=[trunk, a, b, np.array([[0.0, 0.0], [0.15, 2.0], [0.0, 4.0]])], edges=[(0, 1), (1, 2), (0, 3), (3, 2)])
    r = SE.measure([(jumped, lane)], box)
    assert r["forks"]["rejoin"] == 1.0 and r["split.node.3m"]["delivered"] == 1 and r["split.curve.3m"]["delivered"] == 0, r["forks"]
    # two copies of one lane: they never part
    r = SE.measure([(dict(pts=[trunk, on, on + [0.1, 0.0]], edges=[(0, 1), (0, 2)]), lane)], box)
    assert r["forks"]["same"] == 1.0, r["forks"]
    # the mirror image, a merge
    flip = lambda p: (p * np.array([1.0, -1.0]))[::-1]          # noqa: E731
    mg = dict(pts=[flip(on), flip(off), flip(trunk)], edges=[(0, 2), (1, 2)])
    r = SE.measure([(mg, mg)], box)
    assert r["merge.node.1m"]["recall"] == 1.0 and r["merge.curve.3m"]["recall"] == 1.0 and r["split.node.3m"]["gt"] == 0, r["merge.curve.3m"]


def main():
    for f in (test_split, test_no_kink, test_events_stay_wired, test_split_in_an_intersection, test_merge, test_left_alone, test_polylines, test_config, test_score_gt_rows,
              test_hops, test_split_eval):
        f()
    print("test_lane_parting ok")


if __name__ == "__main__":
    main()
