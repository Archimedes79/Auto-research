"""The class `Benchmark`: everything the suite does is one of its methods, and the command line (cli.py) calls nothing else.

    check()                         is everything there? nuScenes (tables, maps), the protocol's code at the pinned commit, the two packages it imports
    truth(tokens)                   the protocol's ground truth of key frames, built by the protocol's own builder and kept in the store
    score(graphs, name, frame=...)  graphs {sample token: dict(lines, links)} against it by the protocol's own evaluator -> the result (dict, and a .json)
    table(results)                  the results beside the published rows (markdown)

A result: `numbers` (the protocol's ten, 0 .. 1; the dataset number is the mean over the frames where the frame's number is defined, as their code takes it),
`defined` (on how many frames each is), `interval` (95 % of the five headline numbers, scenes drawn with replacement), `frames`, `scenes`, `official` (how
the scenes lie in nuScenes' official split), `no_truth` (frames whose patch holds no lane: they have no ground truth and are left out), `empty_graphs`,
`apls_errors` (frames where their APLS step raised and their code wrote 0), `index` and `environment` (what their code ran on), and `per_frame`.

A holdout is kept closed by the closed list: sample tokens that are refused before anything of them is read, built or scored. It is what `closed=` gives
and what <store>/closed.json holds; `close(tokens, why)` and `close_scenes(names, why)` write into that file, so that on this machine every later use
refuses them, the command line too."""
import json
import math
import multiprocessing
import os
import pickle
import time
import warnings

import numpy as np

from NuscenesCompare import cgnet_kit as K
from NuscenesCompare import frames as F
from NuscenesCompare import graphs as G
from NuscenesCompare import published as P
from NuscenesCompare import where as W

PROTOCOLS = (K.NAME,)
_W = {}                                                   # what the workers of a pool inherit


class Closed(ValueError):
    """a sample token of the closed list was asked for"""


def _truth_one(token):
    p = _W["poses"][token]
    return token, K.gt_graph(_W["builder"], p["location"], p["lidar"])


def _score_one(token):
    rec = _W["truth"][token]
    lines, links = _W["entries"][token]
    kind = _W["kind"]
    place = None
    if kind != "protocol":
        patch, T = K.patch_pose(rec["lidar"])[:3], rec["ego"][_W["channel"]] if kind == "ego" else None
        place = lambda xy: F.to_protocol(xy, kind, _W["axes"], T, patch)                         # noqa: E731
    elif _W["axes"] != "right-forward":
        place = lambda xy: F.to_protocol(xy, kind, _W["axes"])                                    # noqa: E731
    pred = G.to_graph(lines, links, K.BOX, place, _W["spacing"])
    return token, pred.number_of_nodes(), K.score(rec["graph"].copy(), pred, _W["ev"], _W["stand_in"])


def _each(fn, items, workers):
    """fn over the items in their order, in `workers` forked processes (they inherit `_W`), or here with workers <= 1"""
    if workers <= 1:
        yield from map(fn, items)
        return
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        yield from pool.imap(fn, items, chunksize=4)


def summary(per, scene, draws=1000, seed=0):
    """per: {token: the evaluator's dict}, scene: {token: scene} -> the set's numbers (their mean without the undefined frames), on how many frames each is
    defined, and the 95 % interval of the five headline numbers over scenes drawn with replacement"""
    tokens = sorted(per)
    table = np.array([[per[t][k] for k in K.NUMBERS] for t in tokens], float).reshape(len(tokens), len(K.NUMBERS))
    of = np.array([scene[t] for t in tokens])
    names = np.unique(of)
    rows = [np.flatnonzero(of == s) for s in names]
    pick = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                         # a number no frame defines: the mean of nothing is nan, and is kept as nan
        numbers = {k: float(np.nanmean(table[:, i])) for i, k in enumerate(K.NUMBERS)}
        interval = {}
        for i, k in enumerate(K.HEADLINE):
            d = [np.nanmean(table[np.concatenate([rows[j] for j in p]), i]) for p in pick] if len(names) > 1 else [float("nan")]     # one scene: no interval
            interval[k] = [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))] if np.isfinite(d).any() else [float("nan")] * 2
    defined = {k: int(np.isfinite(table[:, i]).sum()) for i, k in enumerate(K.NUMBERS)}
    return dict(numbers=numbers, defined=defined, interval=interval, scenes=int(len(names)), apls_errors=sum(per[t]["apls_error"] is not None for t in tokens))


def official(scenes):
    """how a set of scene names lies in nuScenes' official split: the number of its scenes in validation, in training, in neither"""
    from nuscenes.utils import splits
    names, val, train = set(scenes), set(splits.val), set(splits.train)
    return dict(val=len(names & val), train=len(names & train), other=len(names - val - train), val_total=len(val))


def _plain(x):
    """for the .json: an undefined number is null, not the NaN only python reads"""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return None if isinstance(x, float) and math.isnan(x) else x


def load(result):
    """a result: the dict itself, or the path of the .json `score` wrote"""
    if isinstance(result, dict):
        return result
    with open(result, encoding="utf-8") as f:
        res = json.load(f)
    if not isinstance(res, dict) or res.get("suite") != "NuscenesCompare":
        raise ValueError(f"{result} is not a result of this suite")
    return res


def _tokens(tokens, what):
    """a list of sample tokens, checked: a text or a dict where a list was meant would close, or score, something else"""
    kind = type(tokens).__name__
    tokens = [] if isinstance(tokens, (str, bytes, dict)) else list(tokens)
    if kind in ("str", "bytes", "dict") or not all(isinstance(t, str) and t for t in tokens):
        raise ValueError(f"{what}: a list of sample tokens (texts) is meant, got {kind}")
    return list(dict.fromkeys(tokens))                                           # each once, in the order given


class Benchmark:
    """a published nuScenes protocol, run from its authors' code (module docstring; README.md). `dataroot`: nuScenes (default <data root>/nuscenes), `store`:
    where the protocol's ground truth is kept (default <data root>/nuscenes_compare), `closed`: sample tokens that are never read or scored (with those of
    <store>/closed.json), `stand_in`: match without the package rtree (numbers marked as not the protocol's)"""

    def __init__(self, protocol="cgnet", dataroot=None, version="v1.0-trainval", store=None, closed=(), stand_in=False):
        if protocol not in PROTOCOLS:
            raise ValueError(f"protocol {protocol!r}: the suite has {', '.join(PROTOCOLS)}")
        self.protocol, self.version, self.stand_in = protocol, version, bool(stand_in)
        self._dataroot, self._store, self._given, self._kept, self._key = dataroot, store, frozenset(_tokens(closed, "closed")), None, None

    @property
    def dataroot(self):
        return os.path.expanduser(self._dataroot) if self._dataroot else W.nuscenes()

    @property
    def store(self):
        return os.path.expanduser(self._store) if self._store else W.store()

    # ------------------------------------------------------------------------------------------------------------------- the closed list
    def _closed_file(self):
        """{sample token: why} of <store>/closed.json; {} where there is no such file or no store. A file that cannot be read is an error, never an empty
        list: a holdout is not opened by a damaged file"""
        try:
            path = os.path.join(self.store, "closed.json")
        except ValueError:                                                       # no data root on this machine and no store given: nothing is kept
            return {}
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

    @property
    def closed(self):
        """the sample tokens that are refused: those given, and those of <store>/closed.json (read once)"""
        if self._kept is None:
            self._kept = frozenset(self._closed_file())
        return self._given | self._kept

    def close(self, tokens, why):
        """keep sample tokens closed on this machine: they go into <store>/closed.json with the reason, and every later `Benchmark` on this store refuses
        them, the command line too. Nothing is ever taken out here -> the number of tokens added"""
        tokens = _tokens(tokens, "close")
        held = self._closed_file()
        new = [t for t in tokens if t not in held]
        if new:
            held.update({t: str(why) for t in new})
            path = os.path.join(self.store, "closed.json")
            os.makedirs(self.store, exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(held, f, indent=0)
            os.replace(tmp, path)
        self._kept = frozenset(held)
        return len(new)

    def close_scenes(self, scenes, why):
        """`close` for whole scenes given by name ("scene-0103"): every key frame of them, read from nuScenes' list of samples -> the number added"""
        return self.close(F.samples_of(_tokens(scenes, "scenes"), self.dataroot, self.version), why)

    # ------------------------------------------------------------------------------------------------------------------- is everything there
    def check(self):
        """-> [(what, ok, text)]: nuScenes, the protocol's code, the two packages. Nothing is downloaded or changed; a missing part comes with its command"""
        rows = []
        try:
            lack = F.lacking(self.dataroot, self.version)
            rows.append(("nuScenes", not lack, self.dataroot + (": missing " + ", ".join(lack) if lack else f": the tables of {self.version} and the four maps")))
            rows.append(("store", True, self.store + ("" if os.path.isdir(self.store) else " (made at the first use)")))
        except ValueError as e:
            rows.append(("nuScenes", False, str(e)))
        try:
            rows.append(("closed list", True, f"{len(self.closed)} sample tokens are refused (a holdout)"))
        except ValueError as e:
            rows.append(("closed list", False, str(e)))
        try:
            K.check()
            rows.append(("protocol code", True, f"{K.kit()} at {K.COMMIT[:12]}: {len(K.FILES)} files as pinned"))
        except (K.KitMissing, ValueError, OSError) as e:
            rows.append(("protocol code", False, str(e)))
        rows.append(("rtree, utm", K.installed(), f"in the environment or in {K.deps()}" if K.installed() else
                     f"not installed: `{K.PIP}` (or --stand-in: numbers marked as not the protocol's)"))
        return rows

    # ------------------------------------------------------------------------------------------------------------------- the protocol's ground truth
    def _refuse(self, tokens):
        hit = self.closed.intersection(tokens)
        if hit:
            raise Closed(f"{len(hit)} of the {len(tokens)} sample tokens are on the closed list (a holdout): nothing of them was read, built or scored")

    def _path(self, token):
        return os.path.join(self.store, f"{K.NAME}_{K.COMMIT[:12]}", "truth", token[:2], token + ".pkl")

    def _stamp(self):
        if self._key is None:
            self._key = K.truth_key()
        return self._key

    def _get(self, token):
        """the record of the store, or None: none there, a damaged one, or one made under another key (`cgnet_kit.truth_key`); such a one is built again"""
        try:
            with open(self._path(token), "rb") as f:
                rec = pickle.load(f)
        except FileNotFoundError:
            return None
        except (EOFError, pickle.UnpicklingError, AttributeError, ImportError, IndexError, ValueError):
            return None
        return rec if isinstance(rec, dict) and rec.get("key") == self._stamp() and rec.get("token") == token else None

    def _put(self, rec):
        path = self._path(rec["token"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(rec, f, protocol=4)
        os.replace(tmp, path)

    def truth(self, tokens, workers=4, say=print):
        """the protocol's ground truth of key frames -> {sample token: dict(token, scene, location, ego, lidar, graph)}; `graph` is None where the patch holds
        no lane. Read from the store; what is missing there is built by the protocol's builder from the nuScenes map and kept (a minute for the tables and
        the maps, then 0.03 s a frame)"""
        tokens = _tokens(tokens, "tokens")
        self._refuse(tokens)
        K.check()
        out = {t: self._get(t) for t in tokens}
        missing = [t for t in tokens if out[t] is None]
        if missing:
            lack = F.lacking(self.dataroot, self.version)
            if lack:
                raise ValueError(f"nuScenes at {self.dataroot} lacks {', '.join(lack)}")
            t0 = time.time()
            poses = F.poses(missing, self.dataroot, self.version)
            say(f"poses of {len(missing)} key frames from the nuScenes tables: {time.time() - t0:.0f} s")
            t0 = time.time()
            _W.clear()
            _W.update(poses=poses, builder=K.gt_builder(self.dataroot))
            try:
                for token, graph in _each(_truth_one, missing, workers):
                    out[token] = dict(poses[token], token=token, kit=K.COMMIT, key=self._stamp(), graph=graph)
                    self._put(out[token])
            finally:
                _W.clear()
            say(f"the protocol's ground truth of {len(missing)} key frames: {time.time() - t0:.0f} s, kept in {self.store}")
        return out

    # ------------------------------------------------------------------------------------------------------------------- scoring
    def score(self, graphs, name, frame="protocol", axes="right-forward", tokens=None, spacing=None, workers=4, out=None, note=None, say=print):
        """graphs ({sample token: dict(lines, links)}, graphs.py) against the protocol's ground truth -> the result (module docstring).
        name     what the row is called; with `out` (a folder) the result is also written there as <name>.json
        frame    the frame the lines are in: "protocol", "ego:<CHANNEL>" (the vehicle at that sensor's key frame, "ego:CAM_FRONT") or "global" (frames.py)
        axes     "right-forward" (x right, y ahead) or "forward-left" (x ahead, y left)
        tokens   the frames to score, in this order (default: all of `graphs`); every one must have a graph, an empty one is dict(lines=[])
        spacing  rewrite every line with a vertex every so many metres (default: the vertices it has; the protocol's GEO numbers count nodes)
        note     a text that goes with the row (what the network read, what it was trained on)"""
        tokens = _tokens(list(graphs) if tokens is None else tokens, "tokens")
        self._refuse(tokens)
        F.parse(frame)
        K.evaluator(self.stand_in)                                               # a missing package is said before the minutes of the ground truth
        return self.score_against(self.truth(tokens, workers, say), graphs, name, frame, axes, tokens, spacing, workers, out, note, say)

    def score_against(self, truth, graphs, name, frame="protocol", axes="right-forward", tokens=None, spacing=None, workers=4, out=None, note=None, say=print):
        """`score` with the ground truth handed in ({token: dict(scene, graph, and for another frame than the protocol's: lidar, ego)}): what `score` runs
        after `truth`, and what a test runs on made-up frames"""
        kind, channel = F.parse(frame)
        if axes not in F.AXES:
            raise ValueError(f"axes {axes!r}: one of {', '.join(F.AXES)}")
        tokens = _tokens(list(truth) if tokens is None else tokens, "tokens")
        self._refuse(tokens)
        lack = [t for t in tokens if t not in graphs]
        if lack:
            raise ValueError(f"{len(lack)} of the {len(tokens)} frames have no graph (an empty one is dict(lines=[])); the first: {lack[0]}")
        entries = {}
        for t in tokens:
            try:
                entries[t] = G.entry(graphs[t])
            except ValueError as e:
                raise ValueError(f"the graph of sample {t}: {e}") from None
        if kind == "ego":
            lack = [t for t in tokens if channel not in truth[t]["ego"]]
            if lack:
                raise ValueError(f"frame {frame!r}: {len(lack)} of the {len(tokens)} samples have no key frame of {channel} (there: {', '.join(truth[lack[0]]['ego'])})")
        ev = K.evaluator(self.stand_in)
        scored = [t for t in tokens if truth[t]["graph"] is not None]
        if not scored:
            raise ValueError("no frame has a lane in the protocol's patch: nothing to score")
        _W.clear()
        _W.update(truth=truth, entries=entries, kind=kind, channel=channel, axes=axes, spacing=spacing, ev=ev, stand_in=self.stand_in)
        t0, per, nodes = time.time(), {}, {}
        try:
            for k, (token, n, numbers) in enumerate(_each(_score_one, scored, workers)):
                per[token], nodes[token] = numbers, n
                if (k + 1) % 200 == 0:
                    say(f"  {name}: {k + 1} / {len(scored)} frames, {(time.time() - t0) / (k + 1):.2f} s a frame")
        finally:
            _W.clear()
        scene = {t: truth[t]["scene"] for t in scored}
        res = dict(suite="NuscenesCompare", protocol=K.TITLE, kit=K.COMMIT, index=K.index(), environment=K.environment(), name=name, frame=frame, axes=axes,
                   spacing=spacing, frames=len(scored), no_truth=len(tokens) - len(scored), empty_graphs=sum(n == 0 for n in nodes.values()),
                   official=official(scene.values()), **summary(per, scene), note=note, per_frame=per)
        if out:
            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, name + ("_standin" if res["index"] == "stand-in" else "") + ".json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(_plain(res), f, indent=1)
            res["file"] = path
        say(f"{name}: " + "  ".join(f"{k} {100 * res['numbers'][k]:.1f}" for k in K.HEADLINE) + f"   on {P.scored_on(res)}; index {res['index']}"
            + (f"; {P.note(res)}" if P.note(res) else ""))
        return res

    @staticmethod
    def table(results=(), published=True):
        """results (dicts, or the .json files `score` wrote) beside the published rows of the protocol -> markdown"""
        return P.table([load(r) for r in results], published)
