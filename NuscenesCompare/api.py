"""The class `Benchmark`: everything the suite does is one of its methods, and the command line (cli.py) calls nothing else. How it is used is in
`NuscenesCompare/__init__.py` and README.md.

The way of one scoring: `score` checks what was handed in (`_ready`), fetches the protocol's ground truth (`truth`: from the store, or built and kept),
puts every frame through the protocol's evaluator in worker processes (`_run`, `_score_one`), and writes the result.

A result is a dict (and a .json):
    name, note, frame, axes, spacing     what was handed in
    numbers                              the protocol's ten, 0 .. 1: the mean over the frames where a number is defined, as their code takes it
    defined, interval                    on how many frames each number stands; the 95 % interval of the five headline numbers over scenes
    frames, scenes, key_frames           what was scored, and how many key frames these scenes have (None: nuScenes' tables are not there)
    official                             how the scenes lie in nuScenes' official split
    no_truth, empty_graphs, apls_errors  frames left out for want of a lane in the patch; frames with nothing delivered; frames their APLS step gave up on
    kit, index, environment              the commit, the spatial index and the package versions their code ran with
    per_frame                            every frame's numbers"""
import fcntl
import json
import math
import multiprocessing
import os
import pickle
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from NuscenesCompare import cgnet_kit as cgnet
from NuscenesCompare import frames as nuscenes_frames
from NuscenesCompare import published as papers
from NuscenesCompare import where
from NuscenesCompare.graphs import entry, to_graph

PROTOCOLS = (cgnet.NAME,)
SAMPLE_TOKEN = re.compile(r"[0-9a-f]{32}")
_SHARED = {}                                              # what the worker processes read: filled before they are forked, emptied afterwards


class Closed(ValueError):
    """a sample token of the closed list was asked for"""


# ------------------------------------------------------------------------------------------------------------- what a worker process does with one frame
def _truth_one(token):
    pose = _SHARED["poses"][token]
    try:
        return token, cgnet.gt_graph(_SHARED["builder"], pose["location"], pose["lidar"])
    except Exception as e:
        raise ValueError(f"the protocol's ground-truth builder fails on sample {token} ({type(e).__name__}: {e})") from e


def _placer(record):
    """the change of frame of one key frame: a function from points in the frame the graph was handed in to points in the protocol's frame"""
    kind, axes = _SHARED["kind"], _SHARED["axes"]
    patch = vehicle = None
    if kind != "protocol":
        patch = cgnet.patch_pose(record["lidar"])[:3]
    if kind == "ego":
        vehicle = record["ego"][_SHARED["channel"]]
    return lambda points: nuscenes_frames.to_protocol(points, kind, axes, vehicle, patch)


def _score_one(token):
    record = _SHARED["truth"][token]
    lines, links = _SHARED["entries"][token]
    delivered = to_graph(lines, links, cgnet.BOX, _placer(record), _SHARED["spacing"])
    try:
        numbers = cgnet.score(record["graph"].copy(), delivered, _SHARED["evaluator"])
    except Exception as e:
        raise ValueError(f"the protocol's evaluator fails on sample {token} ({type(e).__name__}: {e})") from e
    return token, delivered.number_of_nodes(), numbers


def _each(work, tokens, workers):
    """`work` over the tokens in their order, in so many forked processes, or in this one with workers <= 1"""
    if workers <= 1:
        yield from map(work, tokens)
        return
    try:
        with ProcessPoolExecutor(workers, multiprocessing.get_context("fork")) as pool:
            yield from pool.map(work, tokens)                                    # one frame at a time: after an error only the frames begun are finished
    except BrokenProcessPool:                             # (a multiprocessing.Pool would wait for the lost worker for ever)
        raise ChildProcessError(f"one of the {workers} worker processes was ended from outside, most often for lack of memory (1 GB each is usual): "
                                "no result was written; try fewer workers") from None


# ------------------------------------------------------------------------------------------------------------------------------ the numbers of a set
def summary(per_frame, scene_of, draws=1000, seed=0):
    """per_frame: {token: the evaluator's dict}, scene_of: {token: scene} -> the set's numbers, on how many frames each is defined, and the 95 % interval of
    the five headline numbers over scenes drawn with replacement (none for a single scene)"""
    tokens = sorted(per_frame)
    table = np.array([[per_frame[t][k] for k in cgnet.NUMBERS] for t in tokens], float).reshape(len(tokens), len(cgnet.NUMBERS))
    scene = np.array([scene_of[t] for t in tokens])
    names = np.unique(scene)
    rows = [np.flatnonzero(scene == name) for name in names]
    picks = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
    interval = {k: [float("nan")] * 2 for k in cgnet.HEADLINE}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                          # a number no frame defines: the mean of nothing is nan, and stays nan
        numbers = {k: float(np.nanmean(table[:, i])) for i, k in enumerate(cgnet.NUMBERS)}
        if len(names) > 1:
            for i, k in enumerate(cgnet.HEADLINE):
                means = [np.nanmean(table[np.concatenate([rows[j] for j in pick]), i]) for pick in picks]
                if np.isfinite(means).any():
                    interval[k] = [float(np.nanpercentile(means, 2.5)), float(np.nanpercentile(means, 97.5))]
    defined = {k: int(np.isfinite(table[:, i]).sum()) for i, k in enumerate(cgnet.NUMBERS)}
    failed = sum(per_frame[t]["apls_error"] is not None for t in tokens)
    return dict(numbers=numbers, defined=defined, interval=interval, scenes=len(names), apls_errors=failed)


def official(scenes):
    """how a set of scene names lies in nuScenes' official split: the number of its scenes in validation, in training, in neither"""
    from nuscenes.utils import splits
    names, val, train = set(scenes), set(splits.val), set(splits.train)
    return dict(val=len(names & val), train=len(names & train), other=len(names - val - train), val_total=len(val))


# ------------------------------------------------------------------------------------------------------------------------------- files and small checks
def _plain(value):
    """for the .json: an undefined number is null, not the NaN only python reads"""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return None if isinstance(value, float) and math.isnan(value) else value


def _unfinished(path):
    return f"{path}.{os.getpid()}.tmp"


def _write(path, value, indent):
    """a .json file that is there whole or not at all"""
    text = json.dumps(value, indent=indent)
    with open(_unfinished(path), "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(_unfinished(path), path)


def _try_to_write(path):
    """an OSError now, and not after the scoring, where `_write` could not make this file: a folder that is not ours, a name that is too long"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(_unfinished(path), "w", encoding="utf-8"):
        pass
    os.remove(_unfinished(path))


def load(result):
    """a result: the dict itself, or the path of the .json `score` wrote"""
    if isinstance(result, dict):
        return result
    with open(result, encoding="utf-8") as f:
        res = json.load(f)
    if not isinstance(res, dict) or res.get("suite") != "NuscenesCompare":
        raise ValueError(f"{result} is not a result of this suite")
    return res


def _texts(values, what):
    """a list of texts, each once, in the order given. A single text or a dict where a list was meant would close, or score, something else"""
    kind = type(values).__name__
    values = None if isinstance(values, (str, bytes, dict)) else list(values)
    if values is None or not all(isinstance(v, str) and v for v in values):
        raise ValueError(f"{what}: a list of texts is meant, got {kind}")
    return list(dict.fromkeys(values))


def _closable(tokens, what):
    """sample tokens for the closed list. Anything else (a scene's name, a row number) would be kept and would close nothing"""
    tokens = _texts(tokens, what)
    wrong = [t for t in tokens if not SAMPLE_TOKEN.fullmatch(t)]
    if wrong:
        raise ValueError(f"{what}: {wrong[0]!r} is no sample token (32 hexadecimal digits). Scenes are closed by name with close_scenes, or close --scenes")
    return tokens


def _read_closed(path):
    """{sample token: why} of a closed list; {} where there is no such file. A file that cannot be read is an error: a damaged file opens no holdout"""
    try:
        with open(path, encoding="utf-8") as f:
            held = json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise ValueError(f"the closed list {path} cannot be read ({type(e).__name__}): nothing is scored until it is repaired") from None
    if not isinstance(held, dict):
        raise ValueError(f"the closed list {path} is not {{sample token: why}}: nothing is scored until it is repaired")
    return held


class Benchmark:
    """a published nuScenes protocol, run from its authors' code.
    dataroot   nuScenes (default <data root>/nuscenes)
    store      where the protocol's ground truth is kept (default <data root>/nuscenes_compare)
    closed     sample tokens that are refused, besides those of the closed lists on this machine
    stand_in   match without the package rtree (the numbers are marked as not the protocol's)"""

    def __init__(self, protocol="cgnet", dataroot=None, version="v1.0-trainval", store=None, closed=(), stand_in=False):
        if protocol not in PROTOCOLS:
            raise ValueError(f"protocol {protocol!r}: the suite has {', '.join(PROTOCOLS)}")
        self.version, self.stand_in = version, bool(stand_in)
        self._dataroot, self._store, self._given = dataroot, store, frozenset(_closable(closed, "closed"))

    @property
    def dataroot(self):
        return os.path.expanduser(self._dataroot) if self._dataroot else where.nuscenes()

    @property
    def store(self):
        return os.path.expanduser(self._store) if self._store else where.store()

    # ------------------------------------------------------------------------------------------------------------------- the closed list
    def _closed_files(self):
        """the closed lists that hold here: this store's and, whatever store was given, the one of the machine's own store"""
        files = [os.path.join(self.store, "closed.json")] if self._store else []
        try:
            files.append(os.path.join(where.store(), "closed.json"))
        except where.NoDataRoot:                                                 # a machine without one has no list; a damaged machine file is an error
            pass
        return files

    @property
    def closed(self):
        """the sample tokens that are refused: those given, and those of the closed lists on this machine as they are now"""
        return self._given.union(*(_read_closed(path) for path in self._closed_files()))

    def close(self, tokens, why):
        """keep sample tokens closed: they go into <store>/closed.json with the reason. In the machine's own store (no `store` was given) every later use on
        this machine refuses them, the command line too; in a store that was named, only the uses of that store do. Nothing is ever taken out here
        -> the number of tokens added"""
        tokens = _closable(tokens, "close")
        path = os.path.join(self.store, "closed.json")
        os.makedirs(self.store, exist_ok=True)
        with open(path + ".lock", "w", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)                                     # two processes that close at once: neither loses the other's tokens
            held = _read_closed(path)
            new = {t: str(why) for t in tokens if t not in held}
            if new:
                _write(path, {**held, **new}, indent=0)
        return len(new)

    def close_scenes(self, scenes, why):
        """`close` for whole scenes given by name ("scene-0103"): every key frame of them, read from nuScenes' list of samples -> the number added"""
        return self.close(nuscenes_frames.samples_of(_texts(scenes, "scenes"), self.dataroot, self.version), why)

    def _refuse_closed(self, tokens):
        hit = self.closed.intersection(tokens)
        if hit:
            raise Closed(f"{len(hit)} of the {len(tokens)} sample tokens are on the closed list (a holdout): nothing of them was read, built or scored")

    # ------------------------------------------------------------------------------------------------------------------- is everything there
    def check(self):
        """-> [(what, ok, text)] for everything the suite needs. Nothing is downloaded or changed; a missing part comes with its command"""
        rows = []
        try:
            lack = nuscenes_frames.lacking(self.dataroot, self.version)
            there = "missing " + ", ".join(lack) if lack else f"the tables of {self.version} and the four maps"
            rows.append(("nuScenes", not lack, f"{self.dataroot}: {there}"))
            rows.append(("store", True, self.store + ("" if os.path.isdir(self.store) else " (made at the first use)")))
        except ValueError as e:
            rows.append(("nuScenes", False, str(e)))
        try:
            rows.append(("closed list", True, f"{len(self.closed)} sample tokens are refused (a holdout)"))
        except ValueError as e:
            rows.append(("closed list", False, str(e)))
        lack = cgnet.lacking_packages()
        rows.append(("packages", not lack, "not in this environment: " + ", ".join(lack) if lack else "all that their code and the suite import"))
        try:
            cgnet.check()
            rows.append(("protocol code", True, f"{cgnet.clone()} at {cgnet.COMMIT[:12]}: {len(cgnet.FILES)} files as pinned"))
        except (cgnet.KitMissing, ValueError, OSError) as e:
            rows.append(("protocol code", False, str(e)))
        there = cgnet.installed()
        rows.append(("rtree, utm", there, f"in the environment or in {cgnet.deps()}" if there else
                     f"not installed: `{cgnet.PIP}` (or --stand-in: numbers marked as not the protocol's)"))
        return rows

    # ------------------------------------------------------------------------------------------------------------------- the protocol's ground truth
    def _path(self, token):
        return os.path.join(self.store, f"{cgnet.NAME}_{cgnet.COMMIT[:12]}", "truth", token[:2], token + ".pkl")

    def _get(self, token):
        """the record of the store, or None where it has to be built: there is none, it cannot be read, or it was made under another key (`truth_key`)"""
        try:
            with open(self._path(token), "rb") as f:
                record = pickle.load(f)
        except FileNotFoundError:
            return None
        except Exception:                                                        # noqa: BLE001  (a damaged pickle can raise nearly anything)
            return None
        fits = isinstance(record, dict) and record.get("key") == cgnet.truth_key() and record.get("token") == token
        return record if fits else None

    def _put(self, record):
        path = self._path(record["token"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(_unfinished(path), "wb") as f:
            pickle.dump(record, f, protocol=4)
        os.replace(_unfinished(path), path)

    def truth(self, tokens, workers=4, say=print):
        """the protocol's ground truth of key frames -> {sample token: dict(token, scene, location, ego, lidar, graph)}; `graph` is None where the patch holds
        no lane. Read from the store; what is missing there is built by the protocol's builder from the nuScenes map and kept (a minute for the tables and
        the maps, then 0.03 s a frame)"""
        tokens = _texts(tokens, "tokens")
        self._refuse_closed(tokens)
        cgnet.check()
        records = {t: self._get(t) for t in tokens}
        missing = [t for t in tokens if records[t] is None]
        if missing:
            lack = nuscenes_frames.lacking(self.dataroot, self.version)
            if lack:
                raise ValueError(f"nuScenes at {self.dataroot} lacks {', '.join(lack)}")
            start = time.time()
            poses = nuscenes_frames.poses(missing, self.dataroot, self.version)
            say(f"poses of {len(missing)} key frames from the nuScenes tables: {time.time() - start:.0f} s")
            start = time.time()
            _SHARED.clear()
            _SHARED.update(poses=poses, builder=cgnet.gt_builder(self.dataroot))
            try:
                for token, graph in _each(_truth_one, missing, workers):
                    records[token] = dict(poses[token], token=token, kit=cgnet.COMMIT, key=cgnet.truth_key(), graph=graph)
                    self._put(records[token])
            finally:
                _SHARED.clear()
            say(f"the protocol's ground truth of {len(missing)} key frames: {time.time() - start:.0f} s, kept in {self.store}")
        return records

    # ------------------------------------------------------------------------------------------------------------------- scoring
    def score(self, graphs, name, frame, *, axes="right-forward", tokens=None, spacing=None, workers=4, out=None, note=None, replace=False, say=print):
        """graphs ({sample token: dict(lines, links)}, graphs.py) against the protocol's ground truth -> the result (module docstring).
        name     what the row is called; with `out` (a folder) the result is also written there as <name>.json
        frame    the frame the lines are in: "ego:<CHANNEL>" (the vehicle at that sensor's key frame, "ego:CAM_FRONT"), "protocol" (the lidar) or "global"
                 (the map); frames.py. It has no default: a graph read in the wrong frame gets a low number and no error
        axes     "right-forward" (x right, y ahead) or "forward-left" (x ahead, y left)
        tokens   the frames to score (default: all of `graphs`); every one must have a graph, an empty one is dict(lines=[])
        spacing  rewrite every line with a vertex every so many metres (default: the vertices it has; the protocol's GEO numbers count nodes)
        note     a text that goes with the row (what the network read, what it was trained on)
        replace  a result of this name in `out` may be written over (default: it is an error, said before anything is scored)"""
        tokens = _texts(list(graphs) if tokens is None else tokens, "tokens")
        self._refuse_closed(tokens)
        entries, path = self._ready(graphs, tokens, name, frame, axes, spacing, out, note, replace)
        cgnet.evaluator(self.stand_in)                                           # a missing package, too, is said before the minutes of the ground truth
        return self._run(self.truth(tokens, workers, say), entries, path, name, frame, axes, spacing, workers, note, say)

    def score_against(self, truth, graphs, name, frame, *, axes="right-forward", tokens=None, spacing=None, workers=4, out=None, note=None, replace=False,
                      say=print):
        """`score` with the ground truth handed in ({token: dict(scene, graph, and for another frame than the protocol's: lidar, ego)}): for made-up frames"""
        tokens = _texts(list(truth) if tokens is None else tokens, "tokens")
        self._refuse_closed(tokens)
        entries, path = self._ready(graphs, tokens, name, frame, axes, spacing, out, note, replace)
        return self._run(truth, entries, path, name, frame, axes, spacing, workers, note, say)

    def _ready(self, graphs, tokens, name, frame, axes, spacing, out, note, replace):
        """whatever can be wrong with what was handed in, said before the first slow step -> ({token: its graph, checked}, the result's path or None)"""
        kind, _ = nuscenes_frames.parse(frame)
        if axes not in nuscenes_frames.AXES:
            raise ValueError(f"axes {axes!r}: one of {', '.join(nuscenes_frames.AXES)}")
        if kind == "global" and axes != "right-forward":
            raise ValueError(f"axes {axes!r}: the map frame is x, y as nuScenes has them; `axes` belongs to the frames protocol and ego")
        if spacing is not None and not 0 < spacing < math.inf:
            raise ValueError(f"spacing {spacing!r}: a length in metres above 0, or none for the lines' own vertices")
        if note is not None and not isinstance(note, str):
            raise ValueError(f"note: a text is meant, got {type(note).__name__}")
        if not tokens:
            raise ValueError("no frame to score: there is no graph, or the list of sample tokens is empty")
        lack = [t for t in tokens if t not in graphs]
        if lack:
            raise ValueError(f"{len(lack)} of the {len(tokens)} frames have no graph (an empty one is dict(lines=[])); the first: {lack[0]}")
        entries = {}
        for t in tokens:
            try:
                entries[t] = entry(graphs[t])
            except ValueError as e:
                raise ValueError(f"the graph of sample {t}: {e}") from None
        if not out:
            return entries, None
        if not name or name != os.path.basename(name):
            raise ValueError(f"name {name!r}: it is the result's file name too, so it is a text without a slash")
        path = os.path.join(out, name + ("_standin" if self.stand_in else "") + ".json")
        if os.path.exists(path) and not replace:
            raise FileExistsError(f"there is a result of this name already: {path}. Take another name, or say that it may be replaced")
        _try_to_write(path)
        return entries, path

    def _run(self, truth, entries, path, name, frame, axes, spacing, workers, note, say):
        """every frame of `entries` through the protocol's evaluator -> the result, written to `path` where one is given"""
        kind, channel = nuscenes_frames.parse(frame)
        if kind == "ego":
            lack = [t for t in entries if channel not in truth[t]["ego"]]
            if lack:
                raise ValueError(f"frame {frame!r}: {len(lack)} of the {len(entries)} samples have no key frame of {channel}; the first: {lack[0]}")
        scored = [t for t in entries if truth[t]["graph"] is not None]
        if not scored:
            raise ValueError("no frame has a lane in the protocol's patch: nothing to score")
        evaluator = cgnet.evaluator(self.stand_in)
        per_frame, empty, start = {}, 0, time.time()
        _SHARED.clear()
        _SHARED.update(truth=truth, entries=entries, kind=kind, channel=channel, axes=axes, spacing=spacing, evaluator=evaluator)
        try:
            for token, nodes, numbers in _each(_score_one, scored, workers):
                per_frame[token] = numbers
                empty += nodes == 0
                if len(per_frame) % 100 == 0:
                    say(f"  {name}: {len(per_frame)} / {len(scored)} frames, {(time.time() - start) / len(per_frame):.2f} s a frame")
        finally:
            _SHARED.clear()
        scene_of = {t: truth[t]["scene"] for t in scored}
        result = dict(suite="NuscenesCompare", protocol=cgnet.TITLE, kit=cgnet.COMMIT, index=cgnet.index(), environment=cgnet.environment(), name=name,
                      frame=frame, axes=axes, spacing=spacing, frames=len(scored), key_frames=self._key_frames({truth[t]["scene"] for t in entries}),
                      no_truth=len(entries) - len(scored), empty_graphs=empty, official=official(scene_of.values()), **summary(per_frame, scene_of),
                      note=note, per_frame=per_frame)
        if path:
            _write(path, _plain(result), indent=1)
            result["file"] = path
        numbers, remarks = "  ".join(f"{k} {100 * result['numbers'][k]:.1f}" for k in cgnet.HEADLINE), papers.note(result)
        say(f"{name}: {numbers}   on {papers.scored_on(result)}; index {result['index']}" + (f"; {remarks}" if remarks else ""))
        return result

    def _key_frames(self, scenes):
        """how many key frames these scenes have in nuScenes: a result on fewer has left some out. None where the tables are not there (made-up frames)"""
        try:
            return len(nuscenes_frames.samples_of(scenes, self.dataroot, self.version))
        except (OSError, ValueError):
            return None

    @staticmethod
    def table(results=(), published=True):
        """results (dicts, or the .json files `score` wrote) beside the published rows of the protocol -> markdown"""
        return papers.table([load(r) for r in results], published)
