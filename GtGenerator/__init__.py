"""GtGenerator: ground truth for BEV perception from nuScenes (front GT: static layers, objects, masks, velocity / flow; lane GT: the lane graph with tiers and
visibility).

THE INTERFACE. A problem (`problems/`), the research core (`autoresearch/`) and `datasets/` reach the ground truth through `import GtGenerator` and the names
below (they are `GtGenerator.__all__`), across a process boundary through `python -m GtGenerator COMMAND` (each command is one method of the class, `--help` has
the map), and through nothing below them: no module or file of this folder, no folder or file name below the store root, no file format, no version table. A
name that is missing is added to the table here, not imported from below; `check_imports` is the test of the rule (interface_selftest.py). What comes back is
plain data: numpy arrays, dicts, lists, str. On the class and on a key only the members named here are the interface (`_MEMBERS`). Guide for agents: AGENTS.md;
reference: README.md.

where the GT is and which GT it is (cheap: no devkit, no folder listing)
    store_root()                               str: <data root>/groundtruth, resolved at every call (RESEARCH_DATA, else `data` of the machine file)
    current_signature(**options)               str, 10 hex: the STORE key of the front GT of this source (after `same_gt_as`): what a cache name or a record
                                               carries
    rig_names()                                list[str]: the rigs (systems) the suite makes GT for, ["bev_fusion", "lane_center"]: what `rig` and `system` take
    lane_signature(rig="lane_center")          str, 10 hex: the STORE key of the lane GT of a rig (one of rig_names()), likewise
    current_version(**options)                 str: the front GT version of this source, "v13" ("unreleased" without a row)
    version_of_key(key)                        str or None: the front GT version of a cache key that ends in a signature ("0.5_4_a107e0b4e8" -> "v13")
    version_names()                            list[str]: the front GT versions, oldest first ("v1" ... "v16"): what a split or a card may name as its GT
    gt_key(system, dataset="v1.0-trainval", set_name="full", out=None, dataroot=None, scenes=None, deep=True)
                                               GtKey of what is stored for a system (one of rig_names()); nothing is generated
    GtKey                                      frozen dataclass: system, dataset, set_name, id (12 hex: the same GT has the same id), data, release, out (the
                                               store root), parts
                                               (name, signature = code, store, version, commit, dirty, complete, path) and part(name), complete, command (the
                                               shell line that makes what is missing), load(token), lane(token), mask(token, kind, border_m), as_dict()
read stored GT (no nuScenes needed; `data` = another store root)
    load(token, data=None, **options)          dict: 24 float32 layers [ix, iy] of shape (120, 104) (vectors (2, 120, 104)) + "instance" int32 + "meta" dict
                                               (AGENTS.md section 3)
    missing(tokens, data=None, **options)      list[str]: the tokens without a stored front keyframe ([] = the store covers them)
    load_lane(token, rig="lane_center", data=None)     dict: the lane graph of a keyframe (AGENTS.md section 3b)
    lane_tokens(rig="lane_center", data=None)  set[str]: the sample tokens with a stored lane graph
    load_road(token, rig="lane_center", data=None)     dict: the road level of a keyframe, "roads" (n, 2) lines per direction of travel, "conn" (k, 2),
                                               "curves", "signature" (AGENTS.md section 3c)
    road_tokens(rig="lane_center", data=None)  set[str]: the sample tokens with a stored road level
    road_signature(rig="lane_center")          str "<lane signature>-r<version>": the road-level store of this source: what a record carries
    load_pixel_maps(token, rig="lane_center", data=None, only=None, dilate=0.0, dilate_road=0.0, box=48.0)
                                               dict of float32 numpy arrays: the pixel maps of the stored lane graph of a keyframe (AGENTS.md section 3d),
                                               made now, not stored; `only` = some of the groups "lines", "centre", "events", "areas"
    pixel_signature(rig="lane_center")         str "<lane signature>-x<version>": the pixel maps of this source: what a record that carries them names
    load_parted_lane(token, rig="lane_center", data=None)     dict: the parted lane graph of a keyframe: as `load_lane`, every split / merge where its
                                               branches are 0.5 m apart (AGENTS.md section 3h), "signature", "lane_signature", "parting" (the counts)
    parted_lane_tokens(rig="lane_center", data=None)          set[str]: the sample tokens with a stored parted lane graph
    parted_lane_signature(rig="lane_center")   str "<lane signature>-p<version>": the parted store of this source: what a record carries
    load_sparse_map(token, rig="lane_center", data=None, res=2.0, marker_dist=0.0, short=8.0)
                                               dict: the node and link table of the stored lane graph of a keyframe (AGENTS.md section 3e), made now, not stored
    sparse_signature(rig="lane_center")        str "<lane signature>-s<version>": the sparse map of this source: what a record that carries it names
    load_road_pixel_maps(token, rig="lane_center", data=None)
                                               (22, 100, 100) float32 numpy array: the 1 m pixel maps of the stored road level of a keyframe (AGENTS.md section 3f),
                                               made now, not stored
    road_pixel_signature(rig="lane_center")    str "<road signature>-p<version>": the road pixel maps of this source: what a record that carries them names
    scene_tokens(scene, version="v1.0-mini", dataroot=None)     list[str]: the sample tokens of a sequence in time order (json tables only)
make GT
    GtGenerator(dataroot, version, *, grid=None, ss=4, light=False, scenes=None, nusc=None)
                                               the generator object, for a loader (everything after `version` by keyword; `nusc`: an open devkit):
                                               keyframe(token) -> dict as `load`; training_sample(token, grid, ss) -> {"prev", "cur", "next"} of such dicts, or
                                               None; keyframes(scene), scenes() -> list[str]; cam(token)
                                               -> the CAM_FRONT sample_data record; camera_track(token) -> list of them; ego_steps(t0, t1, track) -> (dt, v,
                                               omega) per camera frame; nusc (the devkit); signature() = the code, store_signature() = the store (cache names,
                                               records). As static methods of the class, the same as the names of this table: generate, generate_bev_gt,
                                               generate_lane_gt, generate_road_gt, generate_parted_lane, generate_alt_intersections, gt_key; and have(set_name=None, scenes=None, ...), check_data(dataroot, ...)
                                               -> dict {ok, text, ...}. The other static methods are the command line's, not a problem's
    generate(dataroot, out=None, ...)          dict: the front GT, the lane GT of every rig and the masks of a nuScenes folder, written below the store root;
                                               resumable
    generate_bev_gt(dataroot, set_name=None, scenes=None, ...)     GtKey: BEV Fusion (front GT + lane GT of the rig bev_fusion + area masks); resumable
    generate_lane_gt(dataroot, rig="all", ...) GtKey (a dict rig -> GtKey for "all"): the lane GT of one system or of all; resumable
    generate_road_gt(rig="lane_center", out=None, workers=1, force=False)     dict: the road level of every stored lane graph of a rig (or "all");
                                               resumable, no nuScenes needed
    build_road_level(graph)                    dict as `load_road` (without "signature") made now from a lane graph dict
    pixel_maps(graph, only=None, dilate=0.0, dilate_road=0.0, box=48.0)     dict as `load_pixel_maps`, made now from a lane graph dict of the rig
                                               lane_center (another frame or window: ValueError)
    generate_parted_lane(rig="lane_center", out=None, tokens=None, workers=1, force=False)     dict: the parted form of the stored lane graphs of a rig
                                               (or of `tokens`); resumable, no nuScenes needed
    part_lane(graph)                           (dict, counts): the parted form of a lane graph dict, made now; the input is not changed
    part_score_graph(graph)                    (dict, counts): the same for a graph of polylines "pts" with "edges" [(i, j)] (the layout of a score graph)
    alt_intersections(graph, version="2")      dict: intersection entries / exits and polygons ESTIMATED FROM THE LANE GRAPH ALONE, an alternative to
                                               the map's (section 3i of AGENTS.md), made now from a lane graph dict; version "1" = the old rules
    load_alt_intersections(token, rig="lane_center", data=None, version="2")     the stored one, with "signature" (FileNotFoundError names the command)
    alt_intersection_tokens(rig="lane_center")     set: the sample tokens with a stored alternative intersection GT
    alt_intersection_signature(rig="lane_center")     str: "<lane signature>-x<version>", the name of that store and what a record carries
    generate_alt_intersections(rig="lane_center", out=None, tokens=None, workers=1, force=False)     dict: stored for the lane graphs of a rig
                                               (or of `tokens`); resumable, no nuScenes needed
    outline_lane(graph)                        a lane graph dict -> the same graph with stop / exit, intersection areas and in_intersection taken from
                                               the guessed outlines (version "2"); the input is not changed
    load_outline_lane(token, rig="lane_center")     the outline form of a stored lane graph, made now, with "signature"
    outline_lane_signature(rig="lane_center")     str: "<lane signature>-x2", what a record that carries the outline form names
    sparse_map(graph, res=2.0, marker_dist=0.0, short=8.0)     dict as `load_sparse_map`, made now from a lane graph dict of the rig lane_center (another frame or
                                               window, or a cell size that does not divide 100 m: ValueError)
    sparse_grid_maps(table, n=50, res=2.0)     dict of float32 / int32 arrays: the maps of a node head made from a table (exists, flags, offset, dirv, sstart, piece,
                                               uout, uin; AGENTS.md section 3e)
    sparse_link_scales(table, scales=(0.1, 0.25, 0.4, 0.55, 0.7, 0.85))     (L, 2) float: the Hermite handle scales fitted to the GT path of every long link (NaN
                                               for a short link)
    sparse_link_curves(table, fit_long=True, fit=None)     list of (K, 2) float arrays: the Hermite curve of every link of a table
    hermite_curve(p0, h0, p1, h1, a=1 / 3, b=1 / 3, step=0.5)     (K, 2) float array: the cubic Hermite curve from the pose (p0, h0) to the pose (p1, h1)
    road_pixel_maps(road)                      (22, 100, 100) float32 array as `load_road_pixel_maps`, made now from a road level dict (`load_road`,
                                               `build_road_level`) of the rig lane_center (another frame or window: ValueError)
raw nuScenes as the GT reads it
    light_nuscenes(dataroot, version, scenes=None, cameras=("CAM_FRONT",), radars=True)
                                               a devkit-like object (get, the tables) holding only these sequences and sensors
    pose_matrix(record)                        (4, 4) float64: the transform of a nuScenes ego_pose / calibrated_sensor record
definitions the network and the tests share with the GT (numpy only; the PIXEL_ names and SPARSE_FLAGS also load scipy and shapely, with their module)
    GridSpec                                   frozen dataclass x_min, x_max, y_min, y_max, res (default the front grid, 0.5 m): nx, ny, centres() -> (gx, gy),
                                               both (nx, ny)
    AREAS, LINES, OBJECTS                      tuple[str]: the names of the map-area, line and object layers of a front keyframe
    DIST_MAX                                   float: the truncation of the line distance layers in metres
    PIXEL_LINES, PIXEL_EVENTS                  tuple[str]: the classes of the line maps (lane_divider, road_divider, boundary) and the event channels
                                               (split, merge, stop, exit, start, end) of the pixel maps of a lane graph, in channel order
    SPARSE_FLAGS                               tuple[str]: the node flags of the sparse map (stop, exit, split, merge, start, end, win_in, win_out), in column order
    ROAD_PIXEL_CHANNELS, ROAD_PIXEL_BINS       tuple[str], int: the channel names of the road pixel maps (on, off_x, off_y, one_way, dir_0 .. dir_15, entry, fork), in
                                               channel order, and the number of direction bins (16)
    cell_centres(grid)                         (gx, gy): the cell-centre coordinates of a grid, both float (nx, ny)
    occlusion(gx, gy, cam_xy, footprints)      bool array of gx's shape: cells whose line of sight from the camera crosses a (4, 2) box footprint
    radar_cells(gx, gy, poses)                 bool array of gx's shape: cells inside the fan of one of the radars (poses: 4 x 4 sensor -> ego)
    coverage_for(g, kind)                      bool (nx, ny): where an output type ("map", "objects", "velocity", "camera_aux", "radar_aux") is trained and
                                               scored in the keyframe g
    shares_in(g, corners, height=None, group=None)     dict {"camera", "radar", "fusion"} of float 0 .. 1: the observed shares of a box footprint in the
                                                       keyframe g
    mask_for(project)                          dict of bool arrays "camera", "radar", "fusion": the static coverage of a rig of rig_names(), no boxes:
                                               "bev_fusion" (120, 104), "lane_center" (200, 200)
the ground truth of the lane score (the grey lines)
    score_graphs(dataroot, tokens, version="v1.0-trainval", half=50.0, nusc=None)     list, one dict per keyframe in the order of `tokens`: "tokens",
                                               "kind", "pts" (m, 2), "start_open", "end_open" per piece (one per map lane / connector, cut to |x|, |y| <= half,
                                               frame lane) and "edges" [(i, j)] (the map's links); made from the map, not stored
    score_signature(half=50.0)                 str, 10 hex: the code that makes these graphs, for a record that names its ground truth
pictures
    lane_camera_image(gt, sample, graph, channel, T_e2g_front, scale=0.5)     (H, W, 3) uint8 BGR: the camera image of `channel` with the lane graph projected
    on the ground
the rule
    check_imports(paths)                       list[str] "file:line: the source line  (why)": the uses below this interface in the .py files of folders / files;
                                               [] = none

    import GtGenerator
    key = GtGenerator.gt_key("bev_fusion")                             # the check before a training: key.complete, else key.command makes it
    g = GtGenerator.load(GtGenerator.scene_tokens("scene-0561", "v1.0-trainval")[8])
    graph = GtGenerator.load_lane(token)                               # Spurmitte; rig="bev_fusion": the graph in BEV Fusion's frame and window
    gen = GtGenerator.GtGenerator("~/data/nuscenes", "v1.0-mini")      # in a loader: gen.training_sample(token), cache files named by gen.store_signature()
"""
# Nothing below is imported at `import GtGenerator` (PEP 562): a public name is imported from its owner when it is first asked for, so the package imports
# without numpy and a reader of the lane store never loads the front generator. public name -> (module of this folder, the name there); `__all__` is this table.
_PUBLIC = {
    "store_root": ("where", "root"), "current_signature": ("suite", "current_signature"), "rig_names": ("gt_api", "rig_names"), "lane_signature": ("gt_api", "lane_signature"),
    "current_version": ("suite", "current_version"), "version_of_key": ("versions", "version_of_key"), "version_names": ("versions", "version_names"),
    "gt_key": ("gt_api", "gt_key"), "GtKey": ("gt_api", "GtKey"),
    "load": ("suite", "load"), "missing": ("suite", "missing"), "load_lane": ("gt_api", "load_lane"), "lane_tokens": ("gt_api", "lane_tokens"), "scene_tokens": ("suite", "scene_tokens"),
    "load_road": ("road_level", "load"), "road_tokens": ("road_level", "held"), "road_signature": ("road_level", "signature"), "build_road_level": ("road_level", "build"),
    "generate_road_gt": ("api", "generate_road_gt"),
    "pixel_maps": ("pixel_map", "build"), "load_pixel_maps": ("pixel_map", "load"), "pixel_signature": ("pixel_map", "signature"),
    "PIXEL_LINES": ("pixel_map", "PIXEL_LINES"), "PIXEL_EVENTS": ("pixel_map", "PIXEL_EVENTS"),
    "load_parted_lane": ("lane_parting", "load"), "parted_lane_tokens": ("lane_parting", "held"), "parted_lane_signature": ("lane_parting", "signature"),
    "part_lane": ("lane_parting", "parted"), "part_score_graph": ("lane_parting", "parted_polylines"), "generate_parted_lane": ("api", "generate_parted_lane"),
    "alt_intersections": ("lane_events", "build"), "load_alt_intersections": ("lane_events", "load"), "alt_intersection_tokens": ("lane_events", "held"),
    "alt_intersection_signature": ("lane_events", "signature"), "generate_alt_intersections": ("api", "generate_alt_intersections"),
    "outline_lane": ("lane_events", "outline_lane"), "load_outline_lane": ("lane_events", "load_outline"), "outline_lane_signature": ("lane_events", "outline_signature"),
    "sparse_map": ("sparse_gt", "build"), "load_sparse_map": ("sparse_gt", "load"), "sparse_signature": ("sparse_gt", "signature"),
    "sparse_grid_maps": ("sparse_gt", "grid_maps"), "sparse_link_scales": ("sparse_gt", "link_scales"), "sparse_link_curves": ("sparse_gt", "link_curves"),
    "hermite_curve": ("sparse_gt", "hermite"), "SPARSE_FLAGS": ("sparse_gt", "SPARSE_FLAGS"),
    "road_pixel_maps": ("road_pixel", "build"), "load_road_pixel_maps": ("road_pixel", "load"), "road_pixel_signature": ("road_pixel", "signature"),
    "ROAD_PIXEL_CHANNELS": ("road_pixel", "ROAD_PIXEL_CHANNELS"), "ROAD_PIXEL_BINS": ("road_pixel", "ROAD_PIXEL_BINS"),
    "GtGenerator": ("suite", "GtGenerator"), "generate": ("api", "generate"), "generate_bev_gt": ("gt_api", "generate_bev_gt"), "generate_lane_gt": ("gt_api", "generate_lane_gt"),
    "light_nuscenes": ("light_nusc", "light_nuscenes"), "pose_matrix": ("nuscenes_adapter", "pose_matrix"),
    "GridSpec": ("grid", "GridSpec"), "AREAS": ("layers", "AREAS"), "LINES": ("layers", "LINES"), "OBJECTS": ("layers", "OBJECTS"), "DIST_MAX": ("layers", "DIST_MAX"),
    "cell_centres": ("layers", "cell_centres"), "occlusion": ("layers", "occlusion"), "radar_cells": ("coverage", "radar_cells"), "coverage_for": ("coverage", "coverage_for"),
    "shares_in": ("coverage", "shares_in"), "mask_for": ("rig_masks", "mask_for"),
    "score_graphs": ("score_graph", "graphs"), "score_signature": ("score_graph", "signature"),
    "lane_camera_image": ("lane_graph_view", "camera_image"),
    "check_imports": ("interface_selftest", "check_imports"),
}
__all__ = sorted(_PUBLIC)
# What a problem may take FROM a public class (`GtGenerator.GtGenerator.<member>`, `GtGenerator.GtKey.<member>`): the members the contract lines above name. The
# class `GtGenerator` also carries one static method per command of the command line (`versions(update=True)` writes versions.csv, `clean(delete=True)` deletes
# reports): those are reached through `python -m GtGenerator`, not from a problem's code. check_imports enforces the list where the class is named; it cannot
# follow an object (`gen.clean`).
_MEMBERS = {
    "GtGenerator": ("keyframe", "training_sample", "keyframes", "scenes", "cam", "camera_track", "ego_steps", "signature", "store_signature",
                    "generate", "generate_bev_gt", "generate_lane_gt", "generate_parted_lane", "generate_alt_intersections", "gt_key", "have", "check_data"),
    "GtKey": ("system", "dataset", "set_name", "id", "data", "release", "out", "parts", "part", "complete", "command", "load", "lane", "mask", "as_dict"),
}


def __getattr__(name):
    """a public name, imported from its owner on first use and kept as a plain attribute. A module of this folder answers too (`GtGenerator.lane_gt`): that is
    for the code and the tools of this folder, the interface is `__all__`"""
    import importlib
    import os
    if name in _PUBLIC:
        module, attribute = _PUBLIC[name]
        value = getattr(importlib.import_module(f".{module}", __name__), attribute)
        globals()[name] = value
        return value
    if name.isidentifier() and os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py")):
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'GtGenerator' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_PUBLIC))
