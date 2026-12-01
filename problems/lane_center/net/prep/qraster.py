"""Pixel-stage targets of the lane head (E273, card sections 2.1 and 3.1), drawn from the lane GT. The pixel maps are a product of the GT tool
(`GtGenerator.pixel_maps`, `GtGenerator.load_pixel_maps`; section 3d of its AGENTS.md has the rules of every raster and the version); this module keeps the names
the lane code and its pictures use, each one a call of the tool, so there is one definition of the maps.

    t = pixel_targets(g)               # g = one lane GT graph (dict) -> dict of the targets below + ms (total) and ms_parts (per target)
    mask, dist = lines05(g)            # (3, 200, 200) 0.5 m: lane divider, road divider, boundary (`LINES`); mask = the cells a polyline passes through, dist =
                                       # metres from the cell centre to the nearest line, truncated at 2 m
    g05, t05 = centre_points(g)        # (G, 2) every point of every piece inside |x|, |y| < box and its travel tangent: the format of `data.GridData`, so
                                       # `losses.grid_loss` takes them unchanged
    heat = events1(g)                  # (6, 100, 100) 1 m: Gaussian heat (peak 1) of `EVENTS` (a cross = split + merge; window events are not drawn)
    road2 = areas2(g)                  # (2, 50, 50) 2 m: road = the cell is covered >= 0.5 by the drivable polygons, intersection = any part of the cell is covered

Frame of every map: row = x, column = y, cell (i, j) has its centre at -n res / 2 + res (i + 0.5) (as `qtargets` and the feature raster of the project).
`dilate` (m) grows the intersection polygons: a loader parameter, default 0 (the GT is not dilated). The tests of the rasters are the tool's
(`python -m GtGenerator selftest --only pixel_map`).
"""
import GtGenerator

LINES = GtGenerator.PIXEL_LINES
EVENTS = GtGenerator.PIXEL_EVENTS


def lines05(g):
    t = GtGenerator.pixel_maps(g, only=("lines",))
    return t["lines_mask"], t["lines_dist"]


def centre_points(g, box=48.0):
    t = GtGenerator.pixel_maps(g, only=("centre",), box=box)
    return t["g05"], t["t05"]


def events1(g):
    return GtGenerator.pixel_maps(g, only=("events",))["events1"]


def areas2(g, dilate=0.0, dilate_road=0.0):
    return GtGenerator.pixel_maps(g, only=("areas",), dilate=dilate, dilate_road=dilate_road)["road2"]


def pixel_targets(g, dilate=0.0):
    """all targets of the pixel stage: lines_mask, lines_dist, g05, t05, events1, road2; ms = time in ms (total), ms_parts = per target"""
    return GtGenerator.pixel_maps(g, dilate=dilate)
