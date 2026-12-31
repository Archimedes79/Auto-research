"""The tests of the tool: `python -m H5AutoGt selftest` (CPU, seconds). Every file here is made up; no nuScenes, no real recording.

  file      the columns are found by their names, also in another order; a missing table or column is said, and a `roi` that is not one area
  split     a line that leaves another is cut there: three pieces, a split, starts and ends, their links
  frame     x forward / y sideways of the file become the lane frame (x right, y forward), for both readings of +y
  lanes     lines joined one to one are one piece; lanes side by side are neighbours
  borders   a line that leaves the window or the labelled area is open there and has a window event, not a start or end; the graph says the area
  input     connections that do not fit and lines without points are left out and counted; a file whose lines have no points at all is refused
  topology  two cut points in one place still make a split; how densely the file has its points changes nothing
  crossing  crossing lines give an intersection with entries and exits; a frame without any lane is an empty graph
  connector what lies inside an intersection is a connector (a part mostly inside as a whole, else cut at the outline), also when the whole frame does
  store     what `convert` writes, GtGenerator.load_lane (and load_outline_lane) reads back; one folder holds one file and one `--y`; the project's own GT
            store is refused
  training  the graph goes through every function that makes training GT from a lane graph
  command   `info` and `convert` with a picture on the command line
The case of a real .h5 runs only where the package h5py is installed; elsewhere it is listed as skipped."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import traceback

import numpy as np
import shapely

import GtGenerator
from H5AutoGt import Recording, convert, graph, reader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def line(number, *corners, step=2.0):
    """rows (line, x, y, z) of a polyline through the corners, a point about every `step` metres"""
    out = [corners[0]]
    for a, b in zip(corners[:-1], corners[1:]):
        n = max(int(round(np.hypot(b[0] - a[0], b[1] - a[1]) / step)), 1)
        out += [tuple(np.add(a, np.subtract(b, a) * t)) for t in np.arange(1, n + 1) / n]
    return [(number, x, y, 0.0) for x, y in out]


def made_up():
    """the tables of a file with four frames (file coordinates: x forward, +y here the driver's right)"""
    points = (line(0, (0, 0), (20, 0)) + line(1, (10, 0), (14, 1), (18, 3))                      # frame 7: line 1 leaves line 0 at its point 5
              + line(2, (0, 0), (10, 0)) + line(3, (10, 0), (30, 0)) + line(4, (0, 3.5), (30, 3.5)) + line(5, (-30, -8), (-10, -8))      # frame 8
              + line(6, (-30, 0), (30, 0)) + line(7, (10, -20), (10, 20)) + line(8, (0, 8), (80, 8))  # frame 9
              + [(9, 1.0, 1.0, 0.0)])                                                             # frame 10: a line of one point
    data = [(7, 0), (7, 1), (8, 2), (8, 3), (8, 4), (8, 5), (9, 6), (9, 7), (9, 8), (10, 9)]
    links = [(7, 0, 5, 1, 0), (8, 2, 5, 3, 0)]
    return {"data": (np.array(data), ("frame_idx", "line_idx")),
            "keypoints": (np.array(points, float), ("line_idx", "x", "y", "z")),
            "connections": (np.array(links), ("frame_idx", "line_idx_a", "point_idx_a", "line_idx_b", "point_idx_b")),
            "roi": (np.array([[-30.0, 90.0, -40.0, 40.0]]), ("x_min", "x_max", "y_min", "y_max"))}


def write_npz(path, tables):
    np.savez(path, **{k: v for k, (v, _) in tables.items()}, **{k + "_columns": np.array(c) for k, (_, c) in tables.items() if c})


def write_h5(path, tables):
    import h5py
    with h5py.File(path, "w") as f:
        for name, (values, columns) in tables.items():
            f.create_dataset(name, data=values).attrs["columns"] = ";".join(columns)


def by_type(graph):
    out = {}
    for e in graph["events"]:
        out.setdefault(e["type"], []).append(e)
    return out


def refuses(do, word):
    try:
        do()
    except (ValueError, KeyError) as e:
        assert word in str(e), f"expected {word!r} in: {e}"
        return
    raise AssertionError(f"no error that says {word!r}")


def case_file(folder, path):
    tables = made_up()
    turned = {k: (v[:, ::-1] if v.ndim == 2 else v, c[::-1]) for k, (v, c) in tables.items()}
    other = os.path.join(folder, "turned.npz")
    write_npz(other, turned)
    a, b = reader.Recording(path), reader.Recording(other)
    assert a.frames == b.frames == [7, 8, 9, 10] and a.roi == b.roi == (-30.0, 90.0, -40.0, 40.0), (a.frames, a.roi, b.roi)
    assert all(np.array_equal(a.lines(8)[i], b.lines(8)[i]) for i in a.lines(8)) and a.connections(8) == b.connections(8) == [((2, 5), (3, 0))]
    write_npz(other, {k: v for k, v in tables.items() if k != "connections"})
    refuses(lambda: reader.Recording(other), "connections")
    write_npz(other, dict(tables, keypoints=(tables["keypoints"][0], ("line_idx", "u", "y", "z"))))
    refuses(lambda: reader.Recording(other), "'x'")
    for roi, word in ((np.repeat(tables["roi"][0], 2, 0), "2 rows"), (tables["roi"][0][:, :3], "columns"), (tables["roi"][0][:, [1, 0, 2, 3]], "no area")):
        write_npz(other, dict(tables, roi=(roi, tables["roi"][1])))
        refuses(lambda: reader.Recording(other), word)
    refuses(lambda: a.lines(11), "no frame 11")


def case_split(folder, path):
    g = Recording(path, "right").graph(7)
    pieces = {p["segments"][0]["token"].split("-", 1)[1]: p for p in g["pieces"]}
    assert sorted(pieces) == ["0-0", "0-5", "1-0"], sorted(pieces)
    head = pieces["0-0"]
    assert sorted(head["succ"]) == sorted([pieces["0-5"]["id"], pieces["1-0"]["id"]]) and pieces["1-0"]["pred"] == [head["id"]]
    assert len(head["id"]) == 8 and head["segments"][0]["token"].startswith(head["id"])
    found = by_type(g)
    assert [len(found.get(t, [])) for t in ("split", "start", "end", "window")] == [1, 1, 2, 0], {k: len(v) for k, v in found.items()}
    assert np.allclose(found["split"][0]["pos"], [0, 10], atol=0.01), found["split"][0]["pos"]
    assert g["frame"] == "lane" and g["half"] == 50.0 and g["sample"] == "made-000007"
    for p in g["pieces"]:
        assert p["pts"].dtype == np.float32 and np.linalg.norm(np.diff(p["pts"], axis=0), axis=1).max() <= 0.501


def case_frame(folder, path):
    for y, x_of_line_4 in (("right", 3.5), ("left", -3.5)):
        g = Recording(path, y).graph(8)
        four = next(p for p in g["pieces"] if p["segments"][0]["token"].split("-")[1] == "4")
        assert np.allclose(four["pts"][:, 0], x_of_line_4) and four["pts"][-1, 1] > four["pts"][0, 1], (y, four["pts"][0], four["pts"][-1])


def case_lanes(folder, path):
    g = Recording(path, "right").graph(8)
    joined = next(p for p in g["pieces"] if len(p["segments"]) == 2)
    assert [s["token"].split("-", 1)[1] for s in joined["segments"]] == ["2-0", "3-0"] and abs(joined["length"] - 30) < 0.01
    beside = next(p for p in g["pieces"] if p["segments"][0]["token"].split("-")[1] == "4")
    assert beside["id"] in joined["right"] and joined["id"] in beside["left"], (joined["right"], beside["left"])
    assert joined["lane_count"] == beside["lane_count"] == 2 and (joined["lane_index"], beside["lane_index"]) == (0, 1)
    assert any(joined["id"] in r["pieces"] and beside["id"] in r["pieces"] for r in g["roads"]), g["roads"]


def case_borders(folder, path):
    rec = Recording(path, "right")
    g = rec.graph(8)                                                  # line 5 begins where the labelled area does (x_min = -30)
    five = next(p for p in g["pieces"] if p["segments"][0]["token"].split("-")[1] == "5")
    here = [e for e in g["events"] if five["id"] in e["in"] + e["out"]]
    assert five["start_open"] and not five["end_open"] and sorted((e["type"], e.get("io")) for e in here) == [("end", None), ("window", "in")], here
    g = rec.graph(9)                                                  # line 8 runs 80 m forward, out of the 50 m window
    eight = next(p for p in g["pieces"] if p["segments"][0]["token"].split("-")[1] == "8")
    assert eight["end_open"] and abs(eight["pts"][-1, 1] - 50) < 1e-4
    assert any(e["type"] == "window" and e["io"] == "out" and e["in"] == [eight["id"]] for e in g["events"])
    # the labelled area (x_min, x_max, y_min, y_max of the file) in the lane frame, for both readings of +y; a lane that leaves it to one side
    assert graph._in_lane_frame((-30, 90, -10, 25), False) == (-10, 25, -30, 90) and graph._in_lane_frame((-30, 90, -10, 25), True) == (-25, 10, -30, 90)
    side = {0: np.c_[np.arange(0, 41, 2.0), np.linspace(0, 10, 21)]}                      # drifts to the file's +y = 10
    for y, x, area in (("right", 10.0, (-30, 10, -10, 60)), ("left", -10.0, (-10, 30, -10, 60))):
        g = graph.lane_graph_of(side, [], (-10, 60, -30, 10), y=y)
        assert g["params"]["labelled"] == area and [(e["type"], e.get("io")) for e in g["events"]][-1] == ("window", "out"), (y, g["params"], g["events"])
        assert abs(g["pieces"][0]["pts"][-1, 0] - x) < 1e-4


def case_input(folder, path):
    straight = lambda x0, x1, y=0.0: np.c_[np.arange(x0, x1 + 0.1, 2.0), np.full(int((x1 - x0) / 2) + 1, y)]
    lines = {0: straight(0, 10), 1: straight(10, 20), 2: straight(14, 30, 6.0), 3: np.zeros((0, 2))}
    links = [((0, 5), (1, 0)), ((1, 5), (2, 0)), ((1, 5), (2, 99)), ((0, 2), (7, 0))]
    g = graph.lane_graph_of(lines, links, y="right")
    assert g["params"]["skipped"] == {"connections to a point that does not exist": 2, "connections of points more than 1.5 m apart": 1,
                                      "lines without points": 1}, g["params"]["skipped"]
    assert sorted(round(p["length"]) for p in g["pieces"]) == [16, 20], [p["length"] for p in g["pieces"]]      # 0 and 1 joined, 2 by itself
    assert graph.lane_graph_of({0: np.array([[0.0, 0], [30, 0], [32, 0]])}, [], y="right")["params"]["skipped"] == {"lines with a jump of more than 20 m": 1}
    refuses(lambda: graph.lane_graph_of({0: np.zeros((0, 2)), 1: np.zeros((0, 2))}, [], y="right"), "has points")


def case_topology(folder, path):
    main = np.array([[0.0, 0], [2, 0], [4, 0], [6, 0], [6, 0], [8, 0], [10, 0]])          # points 3 and 4 are one place
    lines = {0: main, 1: np.array([[6.0, 0], [8, 1], [10, 3]]), 2: np.array([[6.0, 0], [8, -1], [10, -3]])}
    g = graph.lane_graph_of(lines, [((0, 3), (1, 0)), ((0, 4), (2, 0))], y="right")
    found = by_type(g)
    assert len(found.get("split", [])) == 1 and len(found["split"][0]["out"]) == 3 and len(found.get("start", [])) == 1, {k: len(v) for k, v in found.items()}
    links = lambda g: sorted((round(float(p["pts"][0, 0]), 1), len(p["left"]), len(p["right"]), len(p["opposite"])) for p in g["pieces"])
    for offset in (3.5, -3.5):
        got = [links(graph.lane_graph_of({0: np.c_[np.arange(0, 20.01, step), np.zeros(int(20 / step) + 1)],
                                          1: np.c_[np.arange(20, 40.01, step), np.full(int(20 / step) + 1, offset)]}, [], y="right")) for step in (0.1, 0.5, 2.0)]
        assert got[0] == got[1] == got[2], (offset, got)


def case_crossing(folder, path):
    rec = Recording(path, "right")
    g = rec.graph(9)
    found = by_type(g)
    assert g["areas"]["intersection"] and found.get("stop") and found.get("exit"), {k: len(v) for k, v in found.items()}
    assert any(s["in_intersection"] for p in g["pieces"] for s in p["segments"])
    assert any(r["kind"] == "intersection" for r in g["roads"]), g["roads"]                    # only the second pass, with connectors, makes this
    parts = graph.cut_lines(rec.file.lines(9), rec.file.connections(9))
    outlines = graph._intersections(parts, {n: graph.resample(part[2] * [1.0, -1.0]) for n, part in enumerate(parts)})
    for x, y_right in ((10, 0), (10, 8)):                                                       # the crossings, and not their mirror images
        assert any(o.contains(shapely.Point(x, -y_right)) for o in outlines), (x, y_right)
    assert not any(o.contains(shapely.Point(10, 8)) for o in outlines), [o.bounds for o in outlines]
    empty = rec.graph(10)
    assert empty["pieces"] == [] and empty["events"] == [] and empty["roads"] == []
    GtGenerator.sparse_map(empty), GtGenerator.pixel_maps(empty)


def case_connector(folder, path):
    p = np.c_[np.arange(0, 20.01, 0.5), np.zeros(41)]                 # 20 m along x
    box = lambda a, b: [shapely.box(a, -1, b, 1)]
    cut = graph.stretches(p, box(5, 8))
    assert [inside for _, inside in cut] == [False, True, False] and all(np.array_equal(a[0][-1], b[0][0]) for a, b in zip(cut, cut[1:])), cut
    for polygons, inside in ((box(4, 18), True), (box(5.2, 6.1), False), ([], False)):    # mostly inside; a sliver; nothing
        got = graph.stretches(p, polygons)
        assert [flag for _, flag in got] == [inside] and np.array_equal(got[0][0], p), got
    g = Recording(path, "right").graph(9)
    segments = [s for piece in g["pieces"] for s in piece["segments"]]
    assert {s["kind"] for s in segments} == {"lane", "connector"} and all(s["kind"] == "connector" for s in segments if s["in_intersection"])
    real = graph._intersections
    graph._intersections = lambda parts, points: [shapely.box(-200, -200, 200, 200)]      # everything inside: no lane left
    try:
        g = Recording(path, "right").graph(8)
    finally:
        graph._intersections = real
    assert g["pieces"] and all("road" in piece and "left" in piece for piece in g["pieces"])


def same(a, b):
    """two graphs, equal in every key and array"""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b)
    return a == b


def case_store(folder, path):
    out = os.path.join(folder, "out")
    done = convert(path, out, "right")
    assert done == {"made-000007": 7, "made-000008": 8, "made-000009": 9, "made-000010": 10}
    assert GtGenerator.lane_tokens(data=out) == set(done)
    rec = Recording(path, "right")
    for token, frame in done.items():
        assert same(GtGenerator.load_lane(token, data=out), rec.graph(frame)), token
    for token in done:                                                                          # the path of `gt_intersections: outline`
        again = GtGenerator.load_outline_lane(token, data=out)
        assert same(again["events"], rec.graph(done[token])["events"]), token
    with open(os.path.join(out, "index.json"), encoding="utf-8") as f:
        index = json.load(f)
    assert index["y"] == "right" and index["tokens"] == done
    one = os.path.join(folder, "one")
    assert list(convert(path, one, "right", frames=[9])) == ["made-000009"] and list(convert(path, one, "right", frames=[8])) == ["made-000008"]
    with open(os.path.join(one, "index.json"), encoding="utf-8") as f:
        assert json.load(f)["tokens"] == {"made-000009": 9, "made-000008": 8}
    refuses(lambda: convert(path, one, "left"), "another folder")
    os.makedirs(os.path.join(folder, "other"), exist_ok=True)
    write_npz(os.path.join(folder, "other", "made.npz"), made_up())
    refuses(lambda: convert(os.path.join(folder, "other", "made.npz"), one, "right"), "another folder")
    refuses(lambda: convert(path, out, "right", frames=[99]), "no frame")
    refuses(lambda: convert(path, os.path.join(GtGenerator.store_root(), "lane"), "right"), "ground truth store")


def case_training(folder, path):
    rec = Recording(path, "right")
    for frame in rec.frames:
        g = rec.graph(frame)
        table = GtGenerator.sparse_map(g)
        GtGenerator.sparse_grid_maps(table), GtGenerator.sparse_link_scales(table)
        maps = GtGenerator.pixel_maps(g)
        road = GtGenerator.build_road_level(g)
        GtGenerator.road_pixel_maps(road)
        GtGenerator.part_lane(g)
        if frame == 9:
            assert len(table["pos"]) > 20 and len(table["src"]) > 20 and maps["road2"][1].sum() > 0 and maps["events1"].max() > 0.5


def case_command(folder, path):
    def run(*argv):
        p = subprocess.run([sys.executable, "-m", "H5AutoGt", *argv], cwd=ROOT, capture_output=True, text=True, timeout=120)
        return p.returncode, p.stdout + p.stderr
    code, text = run("info", path)
    assert code == 0 and "4 frames, 7 .. 10" in text and "keypoints" in text, text
    out = os.path.join(folder, "cli")
    code, text = run("convert", path, "--y", "right", "--out", out, "--frames", "7", "9", "--pictures", "9")
    assert code == 0 and "2 frames" in text and os.path.getsize(os.path.join(out, "pictures", "made-000009.png")) > 5000, text
    code, text = run("convert", path, "--out", out)
    assert code != 0 and "--y" in text, text
    code, text = run("convert", os.path.join(folder, "none.npz"), "--y", "right")
    assert code != 0 and "error:" in text, text


def case_h5(folder, path):
    other = os.path.join(folder, "made.h5")
    write_h5(other, made_up())
    a, b = Recording(path, "right"), Recording(other, "right")
    assert b.frames == a.frames and all(same(a.graph(f), b.graph(f)) for f in a.frames)


def run():
    cases = [case_file, case_split, case_frame, case_lanes, case_borders, case_input, case_topology, case_crossing, case_connector, case_store, case_training, case_command, case_h5]
    failed = 0
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "made.npz")
        write_npz(path, made_up())
        for case in cases:
            name = case.__name__[5:]
            if case is case_h5 and importlib.util.find_spec("h5py") is None:
                print(f"skip  {name}  (h5py is not installed)")
                continue
            try:
                case(folder, path)
                print(f"ok    {name}")
            except Exception as e:
                failed += 1
                where = traceback.extract_tb(e.__traceback__)[-1]
                print(f"FAIL  {name}: {type(e).__name__}: {e} ({os.path.basename(where.filename)}:{where.lineno})")
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
