"""The tests of the suite: `python -m NuscenesCompare selftest` (CPU, seconds). No frame of nuScenes is read: every frame here is made up.

Without the protocol's code (always):
  frame     the change of frame against the two shapely calls the protocol's builder makes, on a made-up pair of poses (the lidar 0.94 m ahead of the rear
            axle, the car 0.5 m further and turned a little between the two sensor times), for the map frame and for the vehicle frame in both readings
            of its axes; a pose record is read as GtGenerator reads it
  cut       the cut at the protocol's box: a vertex on the border, a line that leaves and comes back, what becomes of its links
  joined    lines and links as a graph: a shared end is one vertex, a fork has two links out, a link over a gap is an edge
  entries   what is accepted as a frame's graph and what is refused; a file of graphs as .json and as a pickle; the example of README.md
  early     a wrong name, frame, spacing or graph, or a result that is there already, is said before the first slow step
  lost      a worker that is killed ends the run with a message
  numbers   the summary (their mean without the undefined frames, the interval), the official split, the table, a result through its .json
  closed    a sample token of the closed list is refused before anything is read (the places given do not exist); the machine's list holds with any store
  store     a record of the store comes back; one made under another key, or a damaged one, does not
  tables    poses and key frames from small made-up nuScenes tables, also where a record lies across two blocks of the reader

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
import hashlib
import json
import math
import multiprocessing
import os
import pickle
import re
import signal
import tempfile
from unittest import mock

import networkx as nx
import numpy as np

from NuscenesCompare import cgnet_kit as K
from NuscenesCompare import frames as F
from NuscenesCompare import graphs as G
from NuscenesCompare import published as P
from NuscenesCompare import api
from NuscenesCompare.api import Benchmark, Closed, load, official, summary


def pose(x, y, yaw, z=0.0):
    T = np.eye(4)
    T[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    T[:3, 3] = x, y, z
    return T


T_EGO = pose(100.0, 50.0, 0.70)                                                  # vehicle -> map at the camera time
T_LIDAR = pose(100.4, 50.3, 0.72) @ pose(0.94, 0.0, -math.pi / 2 + 0.004, 1.84)    # the vehicle at the lidar time, then the lidar on it: its x axis points right


def QUIET(*text):
    """`say` of a scoring whose lines are not wanted"""


def tok(name):
    """a made-up sample token: 32 hexadecimal digits, as nuScenes has them"""
    return hashlib.md5(name.encode()).hexdigest()


def refused(call, says, kind=ValueError):
    """`call` raises `kind`, and the message says `says`"""
    try:
        call()
    except kind as e:
        assert says in str(e), (says, str(e))
    else:
        raise AssertionError(f"not refused ({says})")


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
    for bad in ("ego", "lidar", "ego:", "ego:CAM_FRNT"):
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
    point = dict(lines=[FORK["lines"][0], [[0, 0], [0, 0]], *FORK["lines"][1:]], links=[(0, 1), (1, 2), (1, 3)])                # the fork behind a line without length
    for no_length in ([[0, 0], [0, 0]], [[0, 0]], []):
        g, want = graph(dict(point, lines=[point["lines"][0], no_length, *point["lines"][2:]])), graph(FORK)
        assert set(g.edges) == set(want.edges) and all(np.array_equal(g.nodes[v]["pos"], want.nodes[v]["pos"]) for v in want), no_length
    many = range(1, 61)                                                          # 60 lines without length, each linked to all the others, before the two branches
    g = graph(dict(lines=[FORK["lines"][0], *[[[0, 0]]] * 60, *FORK["lines"][1:]],
                   links=[(0, 1), (60, 61), (60, 62), *((i, j) for i in many for j in many if i != j)]))
    assert set(g.edges) == set(graph(FORK).edges)
    assert graph(LINE, 0.2).number_of_nodes() == 201
    moved = G.to_graph(*G.entry(LINE), K.BOX, lambda xy: xy + (20.0, 0.0))                          # `place` puts the line outside the box
    assert moved.number_of_nodes() == 0


def entries():
    lines, links = G.entry(dict(lines=[[[0, 0, 5], [0, 1, 5]], np.zeros((0, 2))], links=np.array([[0, 1]])))     # a third column is ignored
    assert lines[0].shape == (2, 2) and lines[1].shape == (0, 2) and links == [(0, 1)] and isinstance(links[0][0], int)
    assert G.entry(dict(lines=[], links=None)) == ([], []) and G.entry(dict(lines=[])) == ([], [])
    nan_line = dict(lines=[[[0.0, float("nan")], [0.0, 1.0]]])
    two = [[[0, 0], [0, 1]], [[0, 1], [0, 2]]]
    for bad in (dict(lines=two, links=[(0, 2)]), dict(pts=[]), [[0, 0]], dict(lines=[[0.0, 1.0, 2.0]]), dict(lines=[[[0.0], [1.0]]]), nan_line,
                dict(lines=[[[0.0, 0.0], [float("inf"), 1.0]]]), dict(lines=None), dict(lines=[{"x": 1}]), dict(lines=[["a", "b"]]), dict(lines=two, links=5),
                dict(lines=two, links=[5]), dict(lines=two, links=[(0, 1, 1)]), dict(lines=two, links=[(0.7, 1)]), dict(lines=two, links=[("a", 1)])):
        try:
            G.entry(bad)
        except ValueError:
            continue
        raise AssertionError(f"taken as a graph: {bad!r}")
    refused(lambda: Benchmark().score_against({"s1": dict(scene="s", graph=None)}, {"s1": nan_line}, "n", "protocol"), "the graph of sample s1: ")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md"), encoding="utf-8") as f:
        example = json.loads(re.search(r"```json\n(.*?)```", f.read(), re.S).group(1))
    assert all(api.SAMPLE_TOKEN.fullmatch(t) and graph(g).number_of_edges() for t, g in example.items()) and len(example) == 1, example
    with tempfile.TemporaryDirectory() as tmp:
        plain = {"a": dict(lines=[[[0.0, 0.0], [0.0, 1.0]]], links=[])}
        with open(os.path.join(tmp, "g.json"), "w", encoding="utf-8") as f:
            json.dump(plain, f)
        with open(os.path.join(tmp, "g.pkl"), "wb") as f:
            pickle.dump(plain, f)
        with open(os.path.join(tmp, "list.json"), "w", encoding="utf-8") as f:
            json.dump([1, 2], f)
        assert G.read(os.path.join(tmp, "g.json")) == plain and G.read(os.path.join(tmp, "g.pkl")) == plain
        with open(os.path.join(tmp, "notes.txt"), "w", encoding="utf-8") as f:
            f.write("not a pickle\n")
        for wrong in ("list.json", "notes.txt"):
            try:
                G.read(os.path.join(tmp, wrong))
            except ValueError as e:
                assert wrong in str(e), e
            else:
                raise AssertionError(f"{wrong} was taken as a file of graphs")


def early():
    """what is wrong with a call is said before the first slow step: nuScenes, the store and the protocol's code are not touched (the places do not exist)"""
    bench, one = Benchmark(dataroot="/nowhere/nuscenes", store="/nowhere/store"), {"a": LINE}
    with tempfile.TemporaryDirectory() as tmp:
        there = os.path.join(tmp, "there.json")
        with open(there, "w", encoding="utf-8") as f:
            f.write("an earlier result")
        for says, call in (("slash", dict(name="epoch 3/seed 0", out=tmp)), ("slash", dict(name="", out=tmp)), ("spacing", dict(spacing=0)),
                           ("spacing", dict(spacing=-1.0)), ("no frame", dict(graphs={})), ("no frame", dict(tokens=[])), ("no graph", dict(tokens=["a", "b"])),
                           ("axes", dict(axes="up")), ("axes", dict(frame="global", axes="forward-left")), ("CAM_FRONT", dict(frame="ego:CAM_FRNT")),
                           ("note", dict(note={"a", "b"})), ("line number", dict(graphs={"a": dict(lines=[], links=[5])}))):
            refused(lambda: bench.score(**{**dict(graphs=one, name="n", frame="protocol"), **call}), says)
        refused(lambda: bench.score(one, "there", "protocol", out=tmp), "already", FileExistsError)
        refused(lambda: bench.score(one, "n" * 250, "protocol", out=tmp), "too long", OSError)
        refused(lambda: bench.score(one, "n", "protocol", out="/proc/here"), "/proc/here", OSError)                # a folder nobody can write to
        with open(there, encoding="utf-8") as f:
            assert f.read() == "an earlier result"
        assert bench._ready(one, ["a"], "there", "protocol", "right-forward", None, tmp, None, True)[1] == there and os.listdir(tmp) == ["there.json"]


def _kill_me(sig):
    os.kill(os.getpid(), sig)


def lost():
    """a worker that is killed (out of memory) ends the run with a message; it does not wait for ever"""
    assert list(api._each(abs, [-1, 2, -3], 2)) == [1, 2, 3] == list(api._each(abs, [-1, 2, -3], 1))
    refused(lambda: list(api._each(_kill_me, [signal.SIGKILL] * 3, 2)), "fewer workers", ChildProcessError)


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
    assert "| 2 of the 150 validation scenes, 3 of 80 frames |" in Benchmark.table([dict(res, key_frames=80)])            # frames that were left out show
    assert "2 frames without a lane" in P.note(dict(res, no_truth=2))
    assert "cameras + radar" in row[0] and "stand-in index" in row[0] and "SDA on 2" in row[0] and "APLS step failed on 1" in row[0], row
    assert text.count("published |") == 3 and "63.9 | 53.2 | 43.3 | 41.4 | 14.5" in text and "| mine " not in Benchmark.table()
    assert "published" not in Benchmark.table([res], False).split("\n\n")[0]
    assert "TRAINING" in P.scored_on(dict(res, official=dict(val=0, train=4, other=0))) and "training scenes" in P.note(dict(res, official=dict(train=4)))


def _tables(root, samples, poses=()):
    """small nuScenes tables below `root`: samples {token: scene name}; poses [(sample token, channel, ego pose, sensor pose, is a key frame)]"""
    from pyquaternion import Quaternion

    def record(token, T):
        return dict(token=token, translation=list(T[:3, 3]), rotation=list(Quaternion(matrix=T).q))
    names = sorted(set(samples.values()))
    tables = dict(scene=[dict(token="S" + n, name=n, log_token="L" + n) for n in names], log=[dict(token="L" + n, location="map of " + n) for n in names],
                  sample=[dict(token=t, scene_token="S" + n) for t, n in samples.items()],
                  calibrated_sensor=[record(f"C{k}", p[3]) for k, p in enumerate(poses)], ego_pose=[record(f"E{k}", p[2]) for k, p in enumerate(poses)],
                  sample_data=[dict(token=f"D{k}", sample_token=p[0], ego_pose_token=f"E{k}", calibrated_sensor_token=f"C{k}", is_key_frame=p[4],
                                    filename=f"samples/{p[1]}/{k}.bin") for k, p in enumerate(poses)])
    folder = os.path.join(root, "v1.0-trainval")
    os.makedirs(folder)
    for name, rows in tables.items():
        with open(os.path.join(folder, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=0)
    return root


def tables():
    """the poses of a key frame as the tables hold them; a record that is no key frame is not taken; a record across two blocks is read whole"""
    a, b, sensor, late = tok("a"), tok("b"), pose(0.94, 0.0, -1.5, 1.84), pose(9.0, 9.0, 1.0)
    with tempfile.TemporaryDirectory() as tmp:
        root = _tables(tmp, {a: "scene-0001", b: "scene-0002"}, [(a, "CAM_FRONT", T_EGO, sensor, True), (a, "LIDAR_TOP", T_EGO, sensor, True),
                                                               (a, "LIDAR_TOP", late, sensor, False), (b, "CAM_FRONT", T_EGO, sensor, True)])
        got = F.poses([a], root)[a]
        assert got["scene"] == "scene-0001" and got["location"] == "map of scene-0001" and sorted(got["ego"]) == ["CAM_FRONT", "LIDAR_TOP"], got
        assert np.abs(got["ego"]["CAM_FRONT"] - T_EGO).max() < 1e-9 and np.abs(got["lidar"] - T_EGO @ sensor).max() < 1e-9
        refused(lambda: F.poses([b], root), "LIDAR_TOP")
        refused(lambda: F.poses([tok("c")], root), "not in")
        big = os.path.join(root, "v1.0-trainval", "sample_data.json")
        whole = list(F._records(big))
        assert len(whole) == 4 and all(list(F._records(big, block)) == whole for block in (7, 100, 333))


def _close_many(store, names):
    for name in names:
        Benchmark(dataroot="/nowhere/nuscenes", store=store).close([tok(name)], "a test")


def closed():
    held, free, k1, k2 = (tok(name) for name in ("held", "free", "k1", "k2"))
    nowhere = dict(dataroot="/nowhere/nuscenes")
    with tempfile.TemporaryDirectory() as machine, mock.patch.dict(os.environ, RESEARCH_DATA=machine):                      # a machine of its own, with no list yet
        bench = Benchmark(store="/nowhere/store", closed=[held], **nowhere)
        nothing = dict(lines=[])
        for call in (lambda: bench.score({held: nothing, free: nothing}, "n", "protocol"), lambda: bench.truth([free, held]),
                     lambda: bench.score_against({held: dict(scene="s", graph=None)}, {held: nothing}, "n", "protocol"),
                     lambda: bench.score({free: nothing}, "n", "protocol", tokens=[held])):
            refused(call, "closed list", Closed)
        for wrong in (dict(protocol="other"), dict(closed=held), dict(closed={held: "why"}), dict(closed=[1, 2]), dict(closed=["scene-0103"])):
            refused(lambda: Benchmark(**wrong), "")                              # a text would close its letters, a scene's name nothing

        store = os.path.join(machine, "a store")                                 # the list that is kept: <store>/closed.json
        bench = Benchmark(store=store, **nowhere)
        assert bench.closed == frozenset() and bench.close([k1, k2, k1], "a test") == 2 and bench.close([k2], "again") == 0 and bench.closed == {k1, k2}
        refused(lambda: bench.close(["scene-0103"], "a test"), "--scenes")
        later = Benchmark(store=store, closed=[held], **nowhere)
        assert later.closed == {k1, k2, held} and {row[0]: row[1] for row in later.check()}["closed list"] is True
        refused(lambda: later.truth([free, k1]), "closed list", Closed)

        Benchmark(**nowhere).close([free], "the machine's own list")             # it holds whatever store is named, also for a `Benchmark` made before
        assert later.closed == {k1, k2, held, free} and Benchmark(store=os.path.join(machine, "another"), **nowhere).closed == {free}

        nuscenes = _tables(os.path.join(machine, "tables"), {tok("a"): "scene-0001", tok("b"): "scene-0002", tok("c"): "scene-0001"})     # whole scenes
        by_scene = Benchmark(dataroot=nuscenes, store=os.path.join(machine, "scenes"))
        assert by_scene.close_scenes(["scene-0001"], "a test") == 2 and by_scene.closed == {tok("a"), tok("c"), free}
        refused(lambda: by_scene.close_scenes(["scene-0001", "scene-9999"], "a test"), "scene-9999")

        shared = os.path.join(machine, "shared")                                 # two processes that close at once lose nothing
        both = [multiprocessing.get_context("fork").Process(target=_close_many, args=(shared, [f"{who}{k}" for k in range(20)])) for who in "xy"]
        for process in both:
            process.start()
        for process in both:
            process.join()
        assert len(Benchmark(store=shared, **nowhere).closed) == 41              # and the one of the machine's own list

        file = os.path.join(machine, "machine.json")                             # no machine file: no list of the machine. A damaged one: nothing is scored
        with mock.patch.dict(os.environ, RESEARCH_DATA="", RESEARCH_MACHINE=file):
            assert Benchmark(store=shared, **nowhere).closed and Benchmark(store="/nowhere/store", **nowhere).closed == frozenset()
            with open(file, "w", encoding="utf-8") as f:
                f.write("{ damaged")
            refused(lambda: Benchmark(store=shared, **nowhere).truth([held]), "machine file")

        with open(os.path.join(store, "closed.json"), "w", encoding="utf-8") as f:
            f.write("{ damaged")
        for call in (lambda: Benchmark(store=store, **nowhere).truth([free]), lambda: Benchmark(store=store, **nowhere).close([held], "x")):
            refused(call, "cannot be read")                                      # a damaged list closes everything: it never reads as empty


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
        assert [row[0] for row in b.check()] == ["nuScenes", "store", "closed list", "packages", "protocol code", "rtree, utm"] and b.check()[0][1] is False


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
    refused(lambda: K.evaluator(not stand_in), "a process of their own", K.KitMissing)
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
        res = b.score_against(truth, dict(a=FORK, b=HALF, c=dict(lines=[])), "made up", "protocol", tokens=["a", "b", "c", "a"], workers=2, out=tmp,
                              note="a test", say=QUIET)                           # a token named twice is one frame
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
    res = b.score_against(there, driven, "unplaced", "protocol", workers=1, say=QUIET)             # the vehicle's numbers read as the protocol's: a metre off along the car
    assert res["numbers"]["SDA"] == 0.0 and 0.3 < res["numbers"]["GEO F1"] < 0.8, res["numbers"]                  # the lane ahead still matches, the fork does not
    refused(lambda: b.score_against(there, driven, "no such record", "ego:CAM_BACK", workers=1, say=QUIET), "no key frame of CAM_BACK")
    single = nx.DiGraph()                                                        # a ground truth of one point: their code divides by zero, and the frame is named
    single.add_node(0, pos=np.zeros(2, np.float32))
    for workers in (1, 2):
        refused(lambda: b.score_against({"s7": dict(scene=splits.val[0], graph=single)}, {"s7": LINE}, "n", "protocol", workers=workers, say=QUIET), "sample s7")
    return f"the protocol's evaluator at {K.COMMIT[:12]}, index {K.index()}"


def main():
    for part in (frame, cut, joined, entries, early, lost, numbers, closed, store, tables, old_python):
        part()
    print("NuscenesCompare selftest ok;", theirs())
    return 0
