"""Self-test of the score graph (score_graph.py): a made-up map for the cut and the links, nuScenes mini against the lane GT of the same keyframes.

    python -m GtGenerator selftest --only score_graph   (cases score_graph_toy: no data; score_graph: nuScenes mini)
"""
import numpy as np

from . import lane_graph as LG
from . import score_graph as SG


def _pose(x, y):
    """ego at (x, y) driving in +y of the map: frame "lane" then has x = map x - x, y = map y - y"""
    T = np.eye(4)
    T[:2, :2] = np.array([[0.0, -1.0], [1.0, 0.0]])
    T[:2, 3] = x, y
    return T


def toy():
    """the made-up map of the lane graph's self-test: one piece per map piece, the cut, the open flags and the links"""
    from .lane_graph_selftest import _Map
    index = SG.map_index(LG.build_map_graph(_Map(), step=SG.STEP))
    flip = _Map(out={"A": ["B2", "B1"], "B1": ["D"], "B2": ["E"], "E": ["F"], "H": ["D"], "D": [], "F": [], "X": ["Y"], "Y": ["Z"], "Z": []})
    ordered = SG.window_graph(SG.map_index(LG.build_map_graph(flip, step=SG.STEP), flip), _pose(4.0, 40.0))
    own = [ordered["tokens"][j] for i, j in ordered["edges"] if ordered["tokens"][i] == "A"]
    assert own == ["B2", "B1"], own                                                        # the links come in the order of the map's own lists
    g = SG.window_graph(index, _pose(4.0, 40.0))
    at = {t: i for i, t in enumerate(g["tokens"])}
    assert set(at) == {"A", "B1", "B2", "D", "E", "F", "H", "X", "Y", "Z"} and len(g["pts"]) == 10, sorted(at)
    assert all(p.dtype == np.float32 and (np.abs(p) <= SG.HALF).all() for p in g["pts"])
    assert np.allclose(g["pts"][at["A"]][[0, -1]], [(-4, -40), (-4, 0)]), g["pts"][at["A"]][[0, -1]]            # the frame: x right, y forward
    names = sorted((g["tokens"][i], g["tokens"][j]) for i, j in g["edges"])
    assert names == [("A", "B1"), ("A", "B2"), ("B1", "D"), ("B2", "E"), ("E", "F"), ("H", "D"), ("X", "Y"), ("Y", "Z")], names
    assert g["kind"][at["A"]] == "lane" and g["kind"][at["B1"]] == "connector"
    assert not g["end_open"][at["A"]] and g["end_open"][at["F"]], "F leaves the window at x = 50"
    near = SG.window_graph(index, _pose(0.0, 40.0), half=10.0)
    at = {t: i for i, t in enumerate(near["tokens"])}
    assert near["start_open"][at["A"]] and not near["end_open"][at["A"]] and "D" not in at, sorted(at)
    assert near["end_open"][at["B1"]] and ("A", "B1") in [(near["tokens"][i], near["tokens"][j]) for i, j in near["edges"]]
    assert all((np.abs(p) <= 10.0).all() and len(p) >= SG.MIN_POINTS for p in near["pts"])
    assert SG.signature() == SG.signature(50.0) != SG.signature(40.0) and len(SG.signature()) == 10
    return "the cut to the window, the frame, the open flags and the links of the made-up map"


def mini(root):
    """the keyframes of one mini sequence: the score graph and the lane GT of the same keyframe lie on each other"""
    from scipy.spatial import cKDTree

    from . import lane_gt
    from .suite import scene_tokens
    tokens = scene_tokens("scene-0061", "v1.0-mini", root)[::8]
    lanes = lane_gt.LaneGT(root, "v1.0-mini", scenes=["scene-0061"])
    graphs = SG.graphs(root, tokens, version="v1.0-mini", nusc=lanes.nusc)
    own = SG.graphs(root, tokens[:1], version="v1.0-mini")[0]                    # the devkit it loads itself
    assert own["tokens"] == graphs[0]["tokens"] and all(np.array_equal(a, b) for a, b in zip(own["pts"], graphs[0]["pts"]))
    far, total = 0, 0
    for token, g in zip(tokens, graphs):
        a = np.concatenate(g["pts"])
        b = np.concatenate([p["pts"] for p in lanes.graph(token)["pieces"]])
        a_in, b_in = a[(np.abs(a) < 45).all(1)], b[(np.abs(b) < 45).all(1)]
        far += int((cKDTree(b).query(a_in)[0] > 0.3).sum()) + int((cKDTree(a).query(b_in)[0] > 0.3).sum())
        total += len(a_in) + len(b_in)
        assert g["edges"] and all(np.linalg.norm(g["pts"][i][-1] - g["pts"][j][0]) < 10.0 for i, j in g["edges"])
    assert far <= 0.01 * total, (far, total)
    return f"{len(tokens)} mini keyframes: {100 * (1 - far / total):.2f} % of {total} points within 0.3 m of the lane GT, both ways"
