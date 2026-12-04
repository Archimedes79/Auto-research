"""Self-test of lane_events.py, the alternative intersection GT (estimated from the lane graph alone). On made-up graphs: what the rules give for a crossing
from the graph, from flags and from polygons, other input forms, the same graph moved / rotated / mirrored, odd and refused input, loops, speed; both forms of the product
(lane_events.VERSIONS): the current one has every entry / exit on a guessed outline; a digest of the made-up cases per version; the store (made from a stored lane graph, read back, resumed). With nuScenes mini: a digest of the product of 10 real
keyframes pinned to ALT_VERSION: the digest of the code as it was written for lane graphs in general (2026-11-28), before it moved here."""
import gzip
import hashlib
import json
import os
import pickle
import tempfile
import time
import warnings

import numpy as np

from . import lane_events as LE

PINS = {"1": "76aa2ca864", "2": "ec8711ac54"}                # version -> digest of the made-up cases
REAL_PINS = {"1": "5961d8d225", "2": "ab333f34db"}           # version -> digest of 10 real keyframes
OUTLINE_PIN = "510a889838"                                      # the outline lane graphs of the same keyframes

# ---------------------------------------------------------------------------------------------------------------- helpers
def lane(i, points, successors=None, **more):
    return dict({"id": i, "points": points}, **({"successors": successors} if successors is not None else {}), **more)


def line(a, b, n=6):
    return np.linspace(a, b, n).round(4).tolist()


def junction():
    """a crossing of two roads: from the west straight on or right (south), from the south straight on or left (west)"""
    return {"lanes": [lane("w", line((-40, -2), (-8, -2)), ["we", "wr"]), lane("we", line((-8, -2), (8, -2)), ["e"]), lane("e", line((8, -2), (40, -2)), []),
                      lane("wr", [[-8, -2], [-4, -2.8], [-2.8, -5], [-2, -8]], ["s"]), lane("s", line((-2, -8), (-2, -40)), []),
                      lane("n", line((2, -40), (2, -8)), ["nn", "nl"]), lane("nn", line((2, -8), (2, 8)), ["nout"]), lane("nout", line((2, 8), (2, 40)), []),
                      lane("nl", [[2, -8], [1, -2], [-2, 1.5], [-8, 2]], ["wout"]), lane("wout", line((-8, 2), (-40, 2)), [])]}


def jittered(graph):
    """a centimetre of noise on the inner points: a drawing with exact ties (crossings on a point) has no single answer"""
    rng = np.random.default_rng(0)
    lanes = []
    for item in graph["lanes"]:
        p = np.asarray(item["points"], float)
        p[1:-1] += rng.normal(0, 0.01, p[1:-1].shape)
        lanes.append(dict(item, points=p.tolist()))
    return {"lanes": lanes}


def moved(graph, angle=0.0, shift=(0.0, 0.0), mirror=False):
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return {"lanes": [dict(item, points=((np.asarray(item["points"], float) * [1, -1 if mirror else 1]) @ R.T + shift).tolist()) for item in graph["lanes"]]}


def counts(result):
    out = {}
    for e in result["events"]:
        out[e["type"]] = out.get(e["type"], 0) + 1
    return out


def same_events(a, b, back, tol):
    """b holds the events of a, after back() has undone the movement of the positions"""
    positions = [(e["type"], back(np.asarray(e["pos"]))) for e in b["events"]]
    missing = [(e["type"], e["pos"]) for e in a["events"] if not any(t == e["type"] and np.linalg.norm(p - e["pos"]) <= tol for t, p in positions)]
    assert len(a["events"]) == len(b["events"]) and not missing, f"{counts(a)} against {counts(b)}, unmatched {missing[:4]}"


def raises(call, *words):
    try:
        call()
    except ValueError as e:
        assert all(w in str(e) for w in words), f"unclear message: {e}"
        return
    raise AssertionError("no ValueError")


def warns(call, word):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    assert any(word in str(w.message) for w in caught), f"no warning with '{word}'"


# ---------------------------------------------------------------------------------------------------------------- what comes out
def test_junction_from_the_graph_alone():
    r = LE.events(junction())
    c = counts(r)
    assert r["mode"] == "proposed" and r["intersections"], r["mode"]
    assert (c.get("split"), c.get("merge"), c.get("entry"), c.get("exit")) == (2, None, 2, 4), c


def test_junction_with_flags():
    flagged = {"lanes": [dict(item, is_intersection=item["id"] in ("we", "wr", "nn", "nl")) for item in junction()["lanes"]]}
    r = LE.events(flagged)
    c = counts(r)
    assert r["mode"] == "flag" and (c.get("entry"), c.get("exit")) == (2, 4), c
    entries = sorted(tuple(round(v) for v in e["pos"]) for e in r["events"] if e["type"] == "entry")
    assert entries == [(-8, -2), (2, -8)], entries


def test_junction_with_polygons():
    square = [[[-8, -8], [8, -8], [8, 8], [-8, 8]]]
    r = LE.events(junction(), polygons=square)
    c = counts(r)
    assert r["mode"] == "polygons" and (c.get("entry"), c.get("exit")) == (2, 4), c


def test_without_successors():
    lanes = [lane(1, [[0, 0], [20, 0]]), lane(2, [[20, 0], [40, 0]]), lane(3, [[10, 0], [16, 1], [20, 5]])]
    c = counts(LE.events({"lanes": lanes}))
    assert c.get("split") == 1 and c.get("start") == 1, c


def test_node_edge_graph():
    graph = {"nodes": {"a": [0, 0, 0], "b": [10, 0, 0], "c": [20, 0, 0], "d": [20, 5, 0]}, "edges": [["a", "b"], ["b", "c"], ["b", "d"]]}
    assert counts(LE.events(graph)).get("split") == 1


def test_heights_and_integer_ids():
    lanes = [lane(1, [[0, 0, 1], [10, 0, 2]], [2, 3]), lane(2, [[10, 0, 2], [20, 0, 2]], []), lane(3, [[10, 0, 2], [20, 5, 2]], [])]
    assert counts(LE.events({"lanes": lanes})).get("split") == 1


# ---------------------------------------------------------------------------------------------------------------- the same graph elsewhere
def test_far_from_the_origin():
    graph, shift = jittered(junction()), np.array([512_345.6, 5_812_345.6])
    same_events(LE.events(graph), LE.events(moved(graph, shift=shift)), lambda p: p - shift, 0.6)        # the lanes are sampled every 0.5 m


def test_rotated():
    graph, angle = jittered(junction()), 0.65
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    same_events(LE.events(graph), LE.events(moved(graph, angle=angle)), lambda p: p @ R, 0.6)


def test_mirrored():
    graph = junction()
    same_events(LE.events(graph), LE.events(moved(graph, mirror=True)), lambda p: p * [1, -1], 0.6)


# ---------------------------------------------------------------------------------------------------------------- odd input
def test_empty():
    assert LE.events({"lanes": []})["events"] == [] and LE.events({"nodes": {}, "edges": []})["events"] == []


def test_lanes_without_a_length():
    graph = {"lanes": [lane(1, [[0, 0]], []), lane(2, [[1, 1], [1, 1]], []), lane(3, [[0, 0], [30, 0]], [])]}
    assert counts(LE.events(graph)).get("start") == 1
    warns(lambda: LE.events(graph), "points")
    assert LE.events({"lanes": [lane(1, [[0, 0]], [])]})["events"] == []


def test_connection_through_a_lane_without_a_length():
    lanes = [lane("a", [[0, 0], [10, 0]], ["z"]), lane("z", [[10, 0], [10, 0]], ["b"]), lane("b", [[10, 0], [20, 0]], [])]
    c = counts(LE.events({"lanes": lanes}))
    assert (c.get("start"), c.get("end")) == (1, 1), c
    graph = {"nodes": {"a": [0, 0], "b": [10, 0], "c": [10, 0], "d": [20, 0]}, "edges": [["a", "b"], ["b", "c"], ["c", "d"]]}
    c = counts(LE.events(graph))
    assert (c.get("start"), c.get("end")) == (1, 1), c


def test_refused_input():
    raises(lambda: LE.events({"lanes": [lane(1, [[0, 0], [9, 0]], []), lane(1, [[0, 3], [9, 3]], [])]}), "id 1", "twice")
    raises(lambda: LE.events({"lanes": [lane(1, [[0, 0], [float("nan"), 0]], [])]}), "lane 1")
    raises(lambda: LE.events({"nodes": {"a": [0, 0]}, "edges": [["a", "z"]]}), "z")


def test_warnings():
    warns(lambda: LE.events({"lanes": [lane(1, [[0, 0], [9, 0]], [99])]}), "successor")
    degrees = {"lanes": [dict(item, points=(np.asarray(item["points"]) * 1e-5 + [11.5, 48.1]).tolist()) for item in junction()["lanes"]]}
    warns(lambda: LE.events(degrees), "metres")
    warns(lambda: LE.events(junction(), polygons=[[[0, 0], [1, 1]]]), "polygon")
    for polygons in ([], [[]]):
        LE.events(junction(), polygons=polygons)


# ---------------------------------------------------------------------------------------------------------------- loops and size
def test_loops_end():
    angle = np.linspace(0, 2 * np.pi, 9)
    ring = [lane(k, np.stack([15 * np.cos(np.linspace(angle[k], angle[k + 1], 8)), 15 * np.sin(np.linspace(angle[k], angle[k + 1], 8))], 1).tolist(), [(k + 1) % 8])
            for k in range(8)]
    ring += [lane("in", line((40, 0), (15, 0)), [0]), lane("out", line((15 * np.cos(angle[2]), 15 * np.sin(angle[2])), (0, 40)), [])]
    ring[1]["successors"] = [2, "out"]
    tiny = [lane(k, [[0.01 * k, 0], [0.01 * k + 0.01, 0]], [(k + 1) % 60, (k + 2) % 60]) for k in range(60)]
    itself = [lane(1, [[0, 0], [9, 0]], [1])]
    there_and_back = [lane(1, [[0, 0], [1, 0]], [2]), lane(2, [[1, 0], [0, 0]], [1])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for lanes in (ring, tiny, itself, there_and_back):
            LE.events({"lanes": lanes})
            LE.events({"lanes": lanes}, polygons=[[[-5, -5], [25, -5], [25, 25], [-5, 25]]])


def test_dense_graph_is_fast():
    rng = np.random.default_rng(0)
    lanes = [lane(f"h{k}", line((-60, 6 * k), (60, 6 * k), 20)) for k in range(-9, 10)]
    lanes += [lane(f"v{k}", line((6 * k, -60), (6 * k, 60), 20)) for k in range(-9, 10)]
    lanes += [lane(f"r{k}", line(rng.uniform(-60, 60, 2), rng.uniform(-60, 60, 2), 10)) for k in range(120)]
    start = time.time()
    LE.events({"lanes": lanes})
    assert time.time() - start < 30


# ---------------------------------------------------------------------------------------------------------------- the product and its store
def toy_graph():
    """the crossing of `junction()` in the layout of a stored lane graph"""
    return dict(pieces=[dict(id=x["id"], pts=np.asarray(x["points"], np.float32), succ=list(x["successors"])) for x in junction()["lanes"]],
                events=[], sample="toy", frame="lane", half=50.0, signature="toy")


def _rounded(x, decimals):
    """x as the store holds it (float32), then rounded: so that lists and arrays of one product give the same digest"""
    return np.round(np.asarray(x, np.float32).astype(float), decimals).tolist()


def digest(products):
    """a digest of products of `build`: the events (type, place and direction to a millimetre) and the polygons to a centimetre, in their order"""
    h = hashlib.sha1()
    for p in products:
        for e in p["events"]:
            h.update(f"{e['type']} {_rounded(e['pos'], 3)} {_rounded(e['dir'], 3)}".encode())
        for polygon in p["intersections"]:
            h.update(str(_rounded(polygon, 2)).encode())
        h.update(b"|")
    return h.hexdigest()[:10]


def off_outline(product):
    """the largest distance (m) of an entry / exit from the nearest edge of a guessed polygon (0 when there is none)"""
    worst = 0.0
    for e in product["events"]:
        if e["type"] not in ("entry", "exit"):
            continue
        p, best = np.asarray(e["pos"], float), np.inf
        for q in product["intersections"]:
            q = np.asarray(q, float)
            d = np.roll(q, -1, 0) - q
            t = np.clip(((p - q) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0.0, 1.0)
            best = min(best, float(np.linalg.norm(q + t[:, None] * d - p, axis=1).min()))
        worst = max(worst, best)
    return worst


def _lane_form(g):
    """`g` in the layout of a stored lane graph (a point every 0.5 m and segments; toy_graph has neither)"""
    pieces = []
    for p in g["pieces"]:
        q = LE.resample(p["pts"], 0.5).astype(np.float32)
        pieces.append(dict(p, kind="lane", pts=q, segments=[dict(token=p["id"], kind="lane", i0=0, i1=len(q) - 1, in_intersection=False)]))
    return dict(g, pieces=pieces)


def lane_digest(graphs):
    """a digest of outline lane graphs: the stop / exit events (place, piece, lists) and the segments"""
    h = hashlib.sha1()
    for g in graphs:
        for e in g["events"]:
            if e["type"] in ("stop", "exit"):
                h.update(f"{e['type']} {e['on']} {_rounded(e['pos'], 2)} {round(float(e['s']), 2)} {e['in']} {e['out']}".encode())
        for p in g["pieces"]:
            h.update(str([(x["token"], x["kind"], x["i0"], x["i1"], x["in_intersection"]) for x in p.get("segments", [])]).encode())
        h.update(b"|")
    return h.hexdigest()[:10]


def check_outline(g, o):
    """the outline form `o` of the lane graph `g` against the stored points of version 2 and against its own outlines -> (events, points)"""
    product = LE.build(g, "2")
    ref = [({"entry": "stop", "exit": "exit"}[e["type"]], np.asarray(e["pos"], float)) for e in product["events"] if e["type"] in ("entry", "exit")]
    got = [(e["type"], np.asarray(e["pos"], float)) for e in o["events"] if e["type"] in ("stop", "exit")]
    for a, b, what in ((ref, got, "a stored point without its event"), (got, ref, "an event without its stored point")):
        lost = [(t, p.round(1).tolist()) for t, p in a if not any(u == t and np.linalg.norm(p - q) <= 2.0 for u, q in b)]
        assert len(lost) <= 0.02 * len(a), (what, lost[:4])
    areas = [np.asarray(x["exterior"], float) for x in o["areas"]["intersection"]]
    assert len(areas) == len(product["intersections"]) and o["intersections_from"] == "outline", len(areas)
    ids = {p["id"] for p in o["pieces"]}
    for e in o["events"]:
        if e["type"] in ("stop", "exit"):
            assert e["on"] in ids and set(e["in"]) <= ids and set(e["out"]) <= ids and len(e["dirs_in"]) == len(e["in"]) and len(e["dirs_out"]) == len(e["out"]), e
    for p, q in zip(g["pieces"], o["pieces"]):
        assert p["id"] == q["id"] and np.array_equal(p["pts"], q["pts"]) and p["succ"] == q["succ"], p["id"]
        if "segments" not in p or len(q["pts"]) < 2:
            continue
        flag = np.zeros(len(q["pts"]), bool)
        seg = q["segments"]
        assert seg[0]["i0"] == 0 and seg[-1]["i1"] == len(q["pts"]) - 1 and all(a["i1"] + 1 == b["i0"] for a, b in zip(seg, seg[1:])), p["id"]
        for x in seg:
            flag[x["i0"]: x["i1"] + 1] = x["in_intersection"]
            assert x["kind"] == "connector" or not x["in_intersection"], (p["id"], x)
        inside = np.zeros(len(q["pts"]), bool)
        for a in areas:
            inside |= LE.in_polygon(np.asarray(q["pts"], float), a)
        assert (flag == inside).mean() > 0.98, (p["id"], "in_intersection is not where the outlines are")
    return len(got), len(ref)


def _outline_toy():
    from . import lane_gt, sparse_map, SPARSE_FLAGS
    g = _lane_form(toy_graph())
    before = lane_digest([g]), [e for e in g["events"]]
    o = LE.outline_lane(g)
    assert (lane_digest([g]), g["events"]) == before and "areas" not in g, "the input is changed"
    n, _ = check_outline(g, o)
    flags = sparse_map(o)["flags"]
    assert n >= 4 and flags[:, SPARSE_FLAGS.index("stop")].sum() >= 1 and flags[:, SPARSE_FLAGS.index("exit")].sum() >= 2, (n, flags.sum(0))
    try:
        LE.outline_lane(o)
    except AssertionError as e:
        assert "outline form already" in str(e), e
    else:
        raise AssertionError("an outline graph was converted again")
    with tempfile.TemporaryDirectory() as d:
        folder = os.path.join(d, "lane", lane_gt.signature(rig="lane_center"))
        os.makedirs(folder)
        with gzip.open(os.path.join(folder, "a.pkl.gz"), "wb") as f:
            pickle.dump(g, f, protocol=4)
        got = LE.load_outline("a", data=d)
        assert lane_digest([got]) == lane_digest([o]) and got["signature"] == LE.outline_signature() and got["signature"].endswith("-x2"), got["signature"]
    return n


def _store():
    from . import lane_gt
    with tempfile.TemporaryDirectory() as d:
        folder = os.path.join(d, "lane", lane_gt.signature(rig="lane_center"))
        os.makedirs(folder)
        for token in ("a", "b"):
            with gzip.open(os.path.join(folder, token + ".pkl.gz"), "wb") as f:
                pickle.dump(toy_graph(), f, protocol=4)
        sig = lane_gt.signature(rig="lane_center")
        one = LE.generate(data=d, tokens=["a"], verbose=False)
        assert one["made"] == 1 and not one["complete"] and one["counts"] == dict(entry=2, exit=4, intersections=1) and LE.held(data=d) == {"a"}, one
        both = LE.generate(data=d, verbose=False)
        assert both["made"] == 1 and both["complete"] and both["keyframes"] == 2 and both["signature"] == sig + "-x" + LE.ALT_VERSION, both
        old = LE.generate(data=d, tokens=["a"], verbose=False, version="1")
        assert old["signature"] == sig + "-x1" and old["out"] != both["out"] and old["counts"] == dict(entry=2, exit=4, intersections=1), old
        assert LE.held(data=d, version="1") == {"a"} and LE.held(data=d) == {"a", "b"}, "the two forms share a store"
        for version in ("1", LE.ALT_VERSION):
            got = LE.load("a", data=d, version=version)
            assert digest([got]) == digest([LE.build(toy_graph(), version)]) and got["lane_signature"] == "toy" and got["signature"] == f"{sig}-x{version}", got["signature"]
        with open(os.path.join(both["out"], "index.json")) as f:
            index = json.load(f)
        assert index["alt_version"] == LE.ALT_VERSION and index["params"]["snap"] == 0.0 and index["params"]["turns"] is False, index
        for bad, why in ((lambda: LE.load("c", data=d), "generate-alt-intersections"), (lambda: LE.generate(data=d, tokens=["c"], verbose=False), "no stored lane GT")):
            try:
                bad()
            except (FileNotFoundError, ValueError) as e:
                assert why in str(e), e
            else:
                raise AssertionError(f"not refused: {why}")


def toy():
    rules = [(name, value) for name, value in globals().items() if name.startswith("test_") and callable(value)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                # the odd input of the cases warns on purpose; warns() looks for itself
        for name, test in rules:
            test()
    assert LE.ALT_VERSION in LE.VERSIONS and "1" in LE.VERSIONS and sorted(PINS) == sorted(REAL_PINS) == sorted(LE.VERSIONS)
    for version in LE.VERSIONS:
        made = [LE.build(toy_graph(), version), LE.build(dict(toy_graph(), pieces=[]), version)]
        assert made[1]["events"] == [] and made[1]["intersections"] == [], made[1]
        got = digest(made)
        assert PINS[version] == got, f"alternative intersections x{version}: the made-up cases give {got}, pinned {PINS[version]}: add a version and pin it"
    now, old = LE.build(toy_graph()), LE.build(toy_graph(), "1")
    assert counts(old) == counts(LE.events(junction())), counts(old)
    assert off_outline(now) < 0.6 < off_outline(old), ("the current form keeps every entry / exit on an outline, the old one moves some away", off_outline(now), off_outline(old))
    _store()
    _outline_toy()
    return f"{len(rules)} rule cases, the toy crossing {counts(now)} (old form {counts(old)}), both forms and their stores"


def mini(root):
    from . import lane_gt
    from .suite import scene_tokens
    tokens = scene_tokens("scene-0061", "v1.0-mini", dataroot=root)[::4]
    maker = lane_gt.LaneGT(root, "v1.0-mini", scenes=["scene-0061"])
    graphs = [maker.graph(t) for t in tokens]
    for version in LE.VERSIONS:
        made = [LE.build(g, version) for g in graphs]
        got = digest(made)
        assert REAL_PINS[version] == got, f"alternative intersections x{version}: the real lane graphs give {got}, pinned {REAL_PINS[version]}: add a version and pin it"
    made = [LE.build(g) for g in graphs]
    worst = max(off_outline(p) for p in made)
    assert worst < 0.6, ("an entry / exit of the current form lies off every outline", worst)
    from . import pixel_maps, sparse_map
    outlines = [LE.outline_lane(g) for g in graphs]
    sizes = [check_outline(g, o) for g, o in zip(graphs, outlines)]
    for o in outlines:
        sparse_map(o)
        pixel_maps(o)
    got = lane_digest(outlines)
    assert OUTLINE_PIN == got, f"the outline lane graphs give {got}, pinned {OUTLINE_PIN}: a new version needs its pin"
    n = {k: sum(counts(p).get(k, 0) for p in made) for k in ("entry", "exit", "split", "merge")}
    return f"{len(tokens)} keyframes of scene-0061: {n}, {sum(len(p['intersections']) for p in made)} intersections, entries / exits at most {worst:.2f} m off an outline; {sum(a for a, _ in sizes)} stop / exit in the outline lane graphs"
