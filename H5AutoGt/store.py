"""A recording (one file) and the store of its lane graphs: `<out>/lane/<lane signature>/<token>.pkl.gz`, the layout of GtGenerator's lane stores, so that
GtGenerator.load_lane(token, data=out) and GtGenerator.lane_tokens(data=out) read it. `<out>/index.json` says where the graphs come from."""
import gzip
import json
import os
import pickle
import re

import GtGenerator
from H5AutoGt import graph as G
from H5AutoGt import reader


class Recording:
    """one centre-line file, read once.  frames: its frame indices.  y: "right" or "left", the side the file's +y points to"""

    def __init__(self, path, y):
        if y not in ("right", "left"):
            raise ValueError(f'y must be "right" or "left", not {y!r}')
        self.path, self.y = str(path), y
        self.file = reader.Recording(path)
        self.frames = self.file.frames
        self.name = re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.splitext(os.path.basename(self.path))[0])

    def token(self, frame):
        return f"{self.name}-{int(frame):06d}"

    def graph(self, frame):
        """the lane graph of a frame, as GtGenerator.load_lane gives it (rig lane_center)"""
        return G.lane_graph_of(self.file.lines(frame), self.file.connections(frame), self.file.roi, y=self.y, sample=self.token(frame))


def _refuse_project_store(out):
    """the converted graphs must never land among the lane GT of nuScenes"""
    store = os.path.realpath(GtGenerator.store_root())
    if os.path.commonpath([os.path.realpath(out), store]) == store:
        raise ValueError(f"{out} lies inside the project's ground truth store {store}: choose another folder")


def _write(path, write):
    tmp = f"{path}.{os.getpid()}.tmp"
    write(tmp)
    os.replace(tmp, path)


def _earlier(out, source, y):
    """the tokens a former run left in `out` -> {token: frame}; ValueError when they are of another file, `y` or form: never mixed"""
    path = os.path.join(out, "index.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        old = json.load(f)
    if (old.get("source"), old.get("y"), old.get("form")) != (source, y, G.SIGNATURE):
        raise ValueError(f"{out} already holds graphs of {old.get('source')} (--y {old.get('y')}, {old.get('form')}): choose another folder")
    return old["tokens"]


def convert(source, out, y, frames=None, each=None):
    """the lane graphs of `frames` (default: all) of a file into the store `out` -> {token: frame} of this run. `each(frame, graph)` is called after each
    one. A folder holds the graphs of one file and one `y`; a later run adds frames or replaces them"""
    rec = Recording(source, y)
    chosen = rec.frames if frames is None else [int(f) for f in frames]
    unknown = sorted(set(chosen) - set(rec.frames))
    if unknown:
        raise KeyError(f"no frame {unknown[:5]} in {source} (frames {rec.frames[0]} .. {rec.frames[-1]})")
    _refuse_project_store(out)
    origin = os.path.abspath(rec.path)
    tokens = _earlier(out, origin, y)
    folder = os.path.join(out, "lane", GtGenerator.lane_signature())          # the layout `load_lane(data=out)` looks in
    os.makedirs(folder, exist_ok=True)

    def index(tmp):
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(dict(source=origin, y=y, form=G.SIGNATURE, folder="lane/" + GtGenerator.lane_signature(), tokens=tokens), f, indent=1)
    _write(os.path.join(out, "index.json"), index)        # before the first graph: an interrupted run still says whose graphs these are
    done = {}
    for frame in chosen:
        graph = rec.graph(frame)

        def dump(tmp):
            with gzip.open(tmp, "wb", compresslevel=3) as f:
                pickle.dump(graph, f, protocol=4)
        _write(os.path.join(folder, rec.token(frame) + ".pkl.gz"), dump)
        done[rec.token(frame)] = frame
        if each:
            each(frame, graph)
    tokens.update(done)
    _write(os.path.join(out, "index.json"), index)
    return done
