"""The tests of the suite: `python -m NuscenesCompare selftest` (CPU, seconds). No frame of nuScenes is read: every frame here is made up.

Without the protocol's code (always):
  frame     the change of frame against the two shapely calls the protocol's builder makes, on a made-up pair of poses (the lidar 0.94 m ahead of the rear
            axle, the car 0.5 m further and turned a little between the two sensor times), for the map frame and for the vehicle frame in both readings
            of its axes; a pose record is read as GtGenerator reads it
  cut       the cut at the protocol's box: a vertex on the border, a line that leaves and comes back, what becomes of its links
  joined    lines and links as a graph: a shared end is one vertex, a fork has two links out, a link over a gap is an edge
  entries   what is accepted as a frame's graph and what is refused; a file of graphs as .json and as a pickle
  numbers   the summary (their mean without the undefined frames, the interval), the official split, the table, a result through its .json
  closed    a sample token of the closed list is refused before anything is read (the places given do not exist)
  store     a record of the store comes back; one of another commit of the kit does not

With the protocol's code (skipped where its clone is not on the machine; with the stand-in index where the package rtree is not installed: the hand counts
hold for both):
  the files are the pinned ones;
  a graph against itself: 1.0 on GEO, TOPO, JTOPO and SDA, APLS above 0.9 with no error of the APLS step (their APLS is not exactly 1 on every graph);
  the half of a line: precision 1, recall 81 / 161 (their evaluator fills each 0.5 m edge with one node: 161 nodes on 40 m, 81 on 20 m);
  a line 0.3 m to the side: still 1.0; 0.6 m to the side: GEO 0 and NO TOPO number: their mean leaves such a frame out;
  the same line written with a vertex every 0.2 m: GEO precision about 0.8, though no point of it is wrong: their GEO counts nodes;
  a fork moved 2 m along the lane: SDA 0; nothing delivered: 0 everywhere;
  `score_against` on three made-up frames in two processes: the mean, the frame without ground truth left out, the result file, its table row; the
  same graph handed in in the vehicle frame of the front camera scores as in the protocol's frame, and read without the change of frame it loses its fork."""
import json
import math
import os
import pickle
import tempfile

import networkx as nx
import numpy as np

from NuscenesCompare import cgnet_kit as K
from NuscenesCompare import frames as F
from NuscenesCompare import graphs as G
from NuscenesCompare import published as P
from NuscenesCompare.api import Benchmark, Closed, load, official, summary


def pose(x, y, yaw, z=0.0):
    T = np.eye(4)
    T[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    T[:3, 3] = x, y, z
    return T


T_EGO = pose(100.0, 50.0, 0.70)                                                  # vehicle -> map at the camera time
T_LIDAR = pose(100.4, 50.3, 0.72) @ pose(0.94, 0.0, -math.pi / 2 + 0.004, 1.84)    # the vehicle at the lidar time, then the lidar on it: its x axis points right
QUIET = lambda *a: None                                                          # noqa: E731


def line(a, b, step=0.5):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.linspace(a, b, int(round(np.linalg.norm(b - a) / step)) + 1)


FORK = dict(lines=[line((0, -20), (0, 0)), line((0, 0), (0, 20)), line((0, 0), (10, 17))], links=[(0, 1), (0, 2)])
LINE = dict(lines=[line((0, -20), (0, 20))])
HALF = dict(lines=[line((0, -20), (0, 0))])


def graph(g, spacing=None):
    return G.to_graph(*G.entry(g), K.BOX, None, spacing)


def in_vehicle(xy):
    """points of the protocol's frame -> the vehicle frame at the camera time, x right and y ahead (the inverse of what `to_protocol` does)"""
    x, y, deg = K.patch_pose(T_LIDAR)[:3]
    a = np.deg2rad(deg)
    xy = np.asarray(xy, float)
    world = np.c_[np.cos(a) * xy[:, 0] - np.sin(a) * xy[:, 1] + x, np.sin(a) * xy[:, 0] + np.cos(a) * xy[:, 1] + y]
    ego = (world - T_EGO[:2, 3]) @ T_EGO[:2, :2]                                 # x ahead, y left
    return np.c_[-ego[:, 1], ego[:, 0]]


def frame():
    from shapely import affinity
    from shapely.geometry import LineString
    world = np.array([[100.0, 50.0], [112.0, 61.0], [95.0, 80.0], [130.5, 44.25]])
    patch = x, y, deg = K.patch_pose(T_LIDAR)[:3]
    want = np.array(affinity.affine_transform(affinity.rotate(LineString(world), -deg, origin=(x, y), use_radians=False), [1.0, 0.0, 0.0, 1.0, -x, -y]).coords)
    assert np.abs(F.to_protocol(world, "global", patch=patch) - want).max() < 1e-9
    ego = (world - T_EGO[:2, 3]) @ T_EGO[:2, :2]                                 # nuScenes' vehicle frame: x ahead, y left
    assert np.abs(F.to_protocol(ego, "ego", "forward-left", T_EGO, patch) - want).max() < 1e-9
    assert np.abs(F.to_protocol(np.c_[-ego[:, 1], ego[:, 0]], "ego", "right-forward", T_EGO, patch) - want).max() < 1e-9
    assert np.abs(F.to_protocol(in_vehicle(want), "ego", "right-forward", T_EGO, patch) - want).max() < 1e-9
    ahead = (T_LIDAR @ [0.0, 10.0, 0.0, 1.0])[:2]                                 # 10 m along the lidar's y axis: ahead of the car
    assert np.abs(F.to_protocol([T_LIDAR[:2, 3], ahead], "global", patch=patch) - [[0, 0], [0, 10]]).max() < 1e-9
    here = F.to_protocol([[0.0, 0.0]], "ego", "right-forward", T_EGO, patch)[0]   # the rear axle at the camera time, in the protocol's frame
    assert 0.3 < np.linalg.norm(here) < 2.0 and here[1] < 0, here                # behind the lidar: about a metre and what the car moved
    assert np.array_equal(F.to_protocol([[3.0, -7.0]], "protocol"), [[3.0, -7.0]])
    assert np.array_equal(F.to_protocol([[5.0, 2.0]], "protocol", "forward-left"), [[-2.0, 5.0]])      # 5 m ahead, 2 m to the left
    assert F.parse("ego:CAM_FRONT") == ("ego", "CAM_FRONT") and F.parse("protocol") == ("protocol", None) and F.parse("global") == ("global", None)
    for bad in ("ego", "lidar", "ego:"):
        try:
            F.parse(bad)
        except ValueError:
            continue
        raise AssertionError(f"the frame {bad!r} was taken")
    rec = dict(translation=[1.0, 2.0, 3.0], rotation=[math.cos(0.35), 0.0, 0.0, math.sin(0.35)])                  # a turn of 0.7 about z
    assert np.abs(F.matrix(rec) - pose(1.0, 2.0, 0.70, 3.0)).max() < 1e-12
    try:
        import GtGenerator                                                       # the ground-truth suite of this repository, where it can be imported
    except ImportError:
        return
    assert np.array_equal(F.matrix(rec), GtGenerator.pose_matrix(rec))            # one reading of a pose record in both suites


def cut():
    parts = G.clip([[0, -40], [0, 40]], 15, 30)
    assert len(parts) == 1 and np.array_equal(parts[0][0], [[0, -30], [0, 30]]) and parts[0][1:] == (False, False), parts
    parts = G.clip([[0, -10], [0, 0], [0, 10]], 15, 30)
    assert len(parts) == 1 and len(parts[0][0]) == 3 and parts[0][1:] == (True, True), parts
    parts = G.clip([[10, 0], [20, 0], [20, 5], [10, 5]], 15, 30)                  # leaves the box on the right and comes back
    assert [p[1:] for p in parts] == [(True, False), (False, True)] and np.array_equal(parts[0][0], [[10, 0], [15, 0]]) and np.array_equal(parts[1][0], [[15, 5], [10, 5]]), parts
    assert G.clip([[20, 0], [20, 5]], 15, 30) == [] and G.clip([[15, 0], [20, 0]], 15, 30) == [] and G.clip([[0, 0], [0, 0]], 15, 30) == []
    assert np.allclose(G.resample(np.array([[0.0, 0.0], [0.0, 1.2]]), 0.5), [[0, 0], [0, 0.5], [0, 1.0], [0, 1.2]])


def joined():
    g = graph(FORK)
    assert g.number_of_nodes() == 41 + 40 + 39 and [n for n in g if g.out_degree(n) > 1] == [40] and g.out_degree(40) == 2, g      # the two branches begin at vertex 40
    assert g.nodes[40]["pos"].dtype == np.float32 and np.array_equal(g.nodes[40]["pos"], [0, 0])
    g = graph(dict(lines=[line((0, -20), (0, 0)), line((0, 0.3), (0, 20))], links=[(0, 1)]))       # the next line begins 0.3 m on: an edge, not one vertex
    assert g.number_of_nodes() == 41 + 40 and g.has_edge(40, 41), g
    g = graph(dict(lines=[line((0, 20), (0, 40)), line((0, 40), (10, 40))], links=[(0, 1)]))       # the link lies outside the box: dropped with the cut end
    assert g.number_of_nodes() == 21 and g.number_of_edges() == 20, g
    assert graph(dict(lines=[])).number_of_nodes() == 0 and graph(dict(lines=[[[0, 0]], []], links=[(0, 1)])).number_of_nodes() == 0
    assert graph(LINE, 0.2).number_of_nodes() == 201
    moved = G.to_graph(*G.entry(LINE), K.BOX, lambda xy: xy + (20.0, 0.0))                          # `place` puts the line outside the box
    assert moved.number_of_nodes() == 0


def entries():
    lines, links = G.entry(dict(lines=[[[0, 0, 5], [0, 1, 5]], np.zeros((0, 2))], links=np.array([[0, 1]])))     # a third column is ignored
    assert lines[0].shape == (2, 2) and lines[1].shape == (0, 2) and links == [(0, 1)] and isinstance(links[0][0], int)
    assert G.entry(dict(lines=[], links=None)) == ([], []) and G.entry(dict(lines=[])) == ([], [])
    nan_line = dict(lines=[[[0.0, float("nan")], [0.0, 1.0]]])
    for bad in (dict(lines=[[[0, 0], [0, 1]]], links=[(0, 1)]), dict(pts=[]), [[0, 0]], dict(lines=[[0.0, 1.0, 2.0]]), dict(lines=[[[0.0], [1.0]]]), nan_line,
                dict(lines=[[[0.0, 0.0], [float("inf"), 1.0]]])):
        try:
            G.entry(bad)
        except ValueError:
            continue
        raise AssertionError(f"taken as a graph: {bad!r}")
    try:                                                                         # a graph that cannot be read is said with its sample, before a frame is scored
        Benchmark(dataroot="/nowhere/nuscenes", store="/nowhere/store").score_against({"s1": dict(scene="s", graph=None)}, {"s1": nan_line}, "n")
    except ValueError as e:
        assert "sample s1" in str(e) and "finite" in str(e), e
    else:
        raise AssertionError("a vertex that is no number was taken")
    with tempfile.TemporaryDirectory() as tmp:
        plain = {"a": dict(lines=[[[0.0, 0.0], [0.0, 1.0]]], links=[])}
        with open(os.path.join(tmp, "g.json"), "w", encoding="utf-8") as f:
            json.dump(plain, f)
        with open(os.path.join(tmp, "g.pkl"), "wb") as f:
            pickle.dump(plain, f)
        with open(os.path.join(tmp, "list.json"), "w", encoding="utf-8") as f:
            json.dump([1, 2], f)
        assert G.read(os.path.join(tmp, "g.json")) == plain and G.read(os.path.join(tmp, "g.pkl")) == plain
        try:
            G.read(os.path.join(tmp, "list.json"))
        except ValueError:
            pass
        else:
            raise AssertionError("a list was taken as a file of graphs")


def numbers():
    from nuscenes.utils import splits
    nan = float("nan")
    one = dict({k: 1.0 for k in K.NUMBERS}, apls_error=None)
    per = dict(a=one, b=dict(one, **{"TOPO F1": nan, "GEO F1": 0.0, "APLS": 0.0, "SDA": nan}, apls_error="x"), c=dict(one, **{"SDA": nan}))
    s = summary(per, dict(a="s0", b="s1", c="s1"), draws=50)
    assert s["numbers"]["TOPO F1"] == 1.0 and s["defined"]["TOPO F1"] == 2 and abs(s["numbers"]["GEO F1"] - 2 / 3) < 1e-12 and s["defined"]["SDA"] == 1, s
    assert s["apls_errors"] == 1 and s["scenes"] == 2 and s["interval"]["GEO F1"][0] <= 2 / 3 <= s["interval"]["GEO F1"][1], s
    s = summary(dict(a=dict(one, **{"SDA": nan})), dict(a="s0"), draws=5)       # a number no frame defines stays undefined
    assert math.isnan(s["numbers"]["SDA"]) and math.isnan(s["interval"]["SDA"][0]) and s["defined"]["SDA"] == 0, s
    assert s["numbers"]["GEO F1"] == 1.0 and math.isnan(s["interval"]["GEO F1"][0]) and s["scenes"] == 1, s        # one scene: a number, no interval
    assert len(splits.val) == 150 and len(splits.train) == 700
    o = official([splits.val[0], splits.val[0], splits.val[1], splits.train[0], "nowhere"])
    assert o == dict(val=2, train=1, other=1, val_total=150), o
    assert len(P.rows()) == 3 and all(len(r["numbers"]) == len(P.HEADLINE) and r["source"] for r in P.rows()) and P.HEADLINE == K.HEADLINE
    res = dict(name="mine", frames=3, scenes=2, official=dict(val=2, train=0, other=0, val_total=150), index="stand-in", note="cameras + radar",
               numbers={"GEO F1": 0.71234, "TOPO F1": None, "JTOPO F1": nan, "APLS": 0.5, "SDA": 0.25}, defined={"GEO F1": 3, "TOPO F1": 0, "SDA": 2},
               interval={"GEO F1": [0.7, 0.72], "APLS": [None, None]}, apls_errors=1, empty_graphs=0)
    text = Benchmark.table([res])
    row = [r for r in text.splitlines() if r.startswith("| mine ")]
    assert len(row) == 1 and "| 2 of the 150 validation scenes, 3 frames | 71.2 [70.0, 72.0] | - | - | 50.0 | 25.0 |" in row[0], text
    assert "cameras + radar" in row[0] and "stand-in index" in row[0] and "SDA on 2" in row[0] and "APLS step failed on 1" in row[0], row
    assert text.count("published |") == 3 and "63.9 | 53.2 | 43.3 | 41.4 | 14.5" in text and "| mine " not in Benchmark.table()
    assert "published" not in Benchmark.table([res], False).split("\n\n")[0]
    assert "TRAINING" in P.scored_on(dict(res, official=dict(val=0, train=4, other=0))) and "training scenes" in P.note(dict(res, official=dict(train=4)))


def closed():
    b = Benchmark(dataroot="/nowhere/nuscenes", store="/nowhere/store", closed=["held"])
    for call in (lambda: b.score({"held": dict(lines=[]), "open": dict(lines=[])}, "n"), lambda: b.truth(["open", "held"]),
                 lambda: b.score_against({"held": dict(scene="s", graph=None)}, {"held": dict(lines=[])}, "n"),
                 lambda: b.score({"open": dict(lines=[])}, "n", tokens=["held"])):
        try:
            call()
        except Closed as e:
            assert "closed list" in str(e)
        else:
            raise AssertionError("a closed sample token was not refused")
    for wrong in (dict(protocol="other"), dict(closed="held"), dict(closed={"held": "why"}), dict(closed=[1, 2])):   # a text would close its letters
        try:
            Benchmark(**wrong)
        except ValueError:
            continue
        raise AssertionError(f"taken: Benchmark({wrong})")
    with tempfile.TemporaryDirectory() as tmp:                                   # the list that is kept: <store>/closed.json
        b = Benchmark(dataroot="/nowhere/nuscenes", store=tmp)
        assert b.closed == frozenset() and b.close(["k1", "k2", "k1"], "a test") == 2 and b.close(["k2"], "again") == 0 and b.closed == {"k1", "k2"}
        later = Benchmark(dataroot="/nowhere/nuscenes", store=tmp, closed=["given"])
        assert later.closed == {"k1", "k2", "given"} and {r[0]: r[1] for r in later.check()}["closed list"] is True
        tables = os.path.join(tmp, "nuscenes", "v1.0-trainval")                  # whole scenes: every key frame of them, from the list of samples
        os.makedirs(tables)
        for name, rows in (("scene", [dict(token="S1", name="scene-0001"), dict(token="S2", name="scene-0002")]),
                           ("sample", [dict(token="a", scene_token="S1"), dict(token="b", scene_token="S2"), dict(token="c", scene_token="S1")])):
            with open(os.path.join(tables, name + ".json"), "w", encoding="utf-8") as f:
                json.dump(rows, f)
        by_scene = Benchmark(dataroot=os.path.join(tmp, "nuscenes"), store=os.path.join(tmp, "other"))
        assert by_scene.close_scenes(["scene-0001"], "a test") == 2 and by_scene.closed == {"a", "c"}
        try:
            by_scene.close_scenes(["scene-0001", "scene-9999"], "a test")
        except ValueError as e:
            assert "scene-9999" in str(e), e
        else:
            raise AssertionError("a scene nuScenes does not have was taken")
        for tokens in (["open", "k1"], ["given"]):
            try:
                later.truth(tokens)
            except Closed:
                continue
            raise AssertionError("a kept token was not refused")
        with open(os.path.join(tmp, "closed.json"), "w", encoding="utf-8") as f:
            f.write("{ damaged")
        try:
            Benchmark(dataroot="/nowhere/nuscenes", store=tmp).truth(["open"])
        except Closed:
            raise AssertionError("a damaged closed list was read as a list") from None
        except ValueError as e:
            assert "cannot be read" in str(e), e                                  # a damaged list closes everything: it never reads as empty
        else:
            raise AssertionError("a damaged closed list was read as empty")


def store():
    with tempfile.TemporaryDirectory() as tmp:
        b = Benchmark(dataroot="/nowhere/nuscenes", store=tmp)
        b._put(dict(token="abc", kit=K.COMMIT, key=K.truth_key(), scene="s", graph=graph(LINE)))
        b._put(dict(token="old", kit=K.COMMIT, key="made under other packages", scene="s", graph=None))
        got = b._get("abc")
        assert got["scene"] == "s" and got["graph"].number_of_nodes() == 81 and b._get("old") is None and b._get("never") is None
        assert os.path.isfile(os.path.join(tmp, f"cgnet_{K.COMMIT[:12]}", "truth", "ab", "abc.pkl"))
        with open(b._path("abc"), "wb") as f:
            f.write(b"not a pickle")
        assert b._get("abc") is None                                              # a damaged record is built again, it does not stop the run
        assert [r[0] for r in b.check()][:3] == ["nuScenes", "store", "closed list"] and b.check()[0][1] is False     # nothing is at /nowhere


def old_python():
    """their APLS file's `random.sample` of a set, as their Python 3.8 has it"""
    import random
    view = nx.path_graph(50).nodes()
    random.seed(3)
    want = random.sample(tuple(view), 7)
    random.seed(3)
    assert K._Random38().sample(view, 7) == want and K._Random38().sample([4, 5, 6], 3) != [] and 0.0 <= K._Random38().random() < 1.0


def theirs():
    """with the protocol's evaluator -> what it ran with, or why it was skipped"""
    from nuscenes.utils import splits
    try:
        K.check()
    except K.KitMissing as e:
        return f"the part with the protocol's code SKIPPED: {e}"
    import random
    import sys
    stand_in = not K.installed()
    ev = K.evaluator(stand_in)
    assert isinstance(sys.modules["cgnet_topo_eval.apls"].random, K._Random38)
    random.seed(5)
    np.random.seed(5)
    after = random.random(), np.random.rand()
    random.seed(5)
    np.random.seed(5)
    r = K.score(graph(FORK), graph(FORK), ev)
    assert (random.random(), np.random.rand()) == after                          # the caller's generators are as they were
    assert all(r[k] == 1.0 for k in ("GEO F1", "TOPO F1", "JTOPO F1", "SDA")) and r["Graph IoU"] > 0.999 and r["APLS"] > 0.9 and r["apls_error"] is None, r
    r = K.score(graph(LINE), graph(HALF), ev)
    assert r["GEO Precision"] == 1.0 and abs(r["GEO Recall"] - 81 / 161) < 1e-12 and r["TOPO Precision"] == 1.0 and r["TOPO Recall"] < r["GEO Recall"], r
    assert math.isnan(r["JTOPO F1"]) and math.isnan(r["SDA"]), r                 # the truth has no fork: both are undefined
    side = lambda d: dict(lines=[line((d, -20), (d, 20))])                       # noqa: E731
    r = K.score(graph(LINE), graph(side(0.3)), ev)
    assert r["GEO F1"] == 1.0 and r["TOPO F1"] == 1.0, r
    r = K.score(graph(LINE), graph(side(0.6)), ev)
    assert r["GEO F1"] == 0.0 and math.isnan(r["TOPO F1"]), r
    r = K.score(graph(LINE), graph(LINE, 0.2), ev)
    assert 0.75 < r["GEO Precision"] < 0.85 and r["GEO Recall"] > 0.95, r
    moved = dict(lines=[line((0, -20), (0, 2)), line((0, 2), (0, 20)), line((0, 2), (10, 19))], links=[(0, 1), (0, 2)])
    r = K.score(graph(FORK), graph(moved), ev)
    assert r["SDA"] == 0.0 and r["GEO F1"] < 1.0, r
    r = K.score(graph(FORK), nx.DiGraph(), ev)                                    # nothing delivered: their code gives 0 everywhere
    assert r["GEO F1"] == 0.0 and r["TOPO F1"] == 0.0 and r["SDA"] == 0.0, r

    b = Benchmark(dataroot="/nowhere/nuscenes", store="/nowhere/store", stand_in=stand_in)
    truth = dict(a=dict(scene=splits.val[0], graph=graph(FORK)), b=dict(scene=splits.val[1], graph=graph(LINE)), c=dict(scene=splits.train[0], graph=None))
    with tempfile.TemporaryDirectory() as tmp:
        res = b.score_against(truth, dict(a=FORK, b=HALF, c=dict(lines=[])), "made up", tokens=["a", "b", "c", "a"], workers=2, out=tmp, note="a test",
                              say=QUIET)                                          # a token named twice is one frame
        f1 = 2 * (81 / 161) / (1 + 81 / 161)
        assert res["frames"] == 2 and res["no_truth"] == 1 and res["scenes"] == 2 and res["official"]["val"] == 2 and res["official"]["train"] == 0, res
        assert abs(res["numbers"]["GEO F1"] - (1 + f1) / 2) < 1e-12 and res["defined"]["SDA"] == 1 and res["numbers"]["SDA"] == 1.0 and res["apls_errors"] == 0, res
        assert res["per_frame"]["a"]["GEO F1"] == 1.0 and math.isnan(res["per_frame"]["b"]["SDA"]) and res["index"] == K.index(), res
        back = load(res["file"])
        assert os.path.basename(res["file"]) == ("made up_standin.json" if stand_in else "made up.json") and back["per_frame"]["b"]["SDA"] is None
        assert back["numbers"]["GEO F1"] == res["numbers"]["GEO F1"] and "| made up | 2 of the 150 validation scenes, 2 frames |" in Benchmark.table([res["file"]])
    there = dict(a=dict(truth["a"], lidar=T_LIDAR, ego={"CAM_FRONT": T_EGO, "LIDAR_TOP": T_EGO}))
    driven = dict(a=dict(lines=[in_vehicle(p) for p in FORK["lines"]], links=FORK["links"]))
    res = b.score_against(there, driven, "vehicle frame", frame="ego:CAM_FRONT", workers=1, say=QUIET)
    assert res["numbers"]["GEO F1"] == 1.0 and res["numbers"]["TOPO F1"] == 1.0 and res["numbers"]["SDA"] == 1.0, res["numbers"]
    res = b.score_against(there, driven, "unplaced", workers=1, say=QUIET)             # the vehicle's numbers read as the protocol's: a metre off along the car
    assert res["numbers"]["SDA"] == 0.0 and 0.3 < res["numbers"]["GEO F1"] < 0.8, res["numbers"]                  # the lane ahead still matches, the fork does not
    try:
        b.score_against(there, driven, "no such sensor", frame="ego:CAM_BACK", workers=1, say=QUIET)
    except ValueError as e:
        assert "CAM_BACK" in str(e)
    else:
        raise AssertionError("a sensor without a key frame was taken")
    return f"the protocol's evaluator at {K.COMMIT[:12]}, index {K.index()}"


def main():
    for part in (frame, cut, joined, entries, numbers, closed, store, old_python):
        part()
    print("NuscenesCompare selftest ok;", theirs())
    return 0
