"""The carried state (E499, rule R2: the past only as a state of the previous step at feature level): what the camera + radar features of the EARLIER keyframes said about every place of the present
one, moved along with the car. No parameter and no training: the features are frozen, so the state is an input like them; what the network makes of it is learned (`pyramid.PyramidHead(carried=)`).

    S(t), W(t) = move(KEEP x S(t-1) + x(t-1), KEEP x W(t-1) + 1)            x = the 39 normalised features at 1 m; move = the car's motion from t-1 to t, bilinear, 0 outside the window
    read as    M = S / W where W > W_MIN, else 0, and C = W x (1 - KEEP)     C in 0 .. 1: how much past a place has; the present frame is NOT in it (it is the network's other input)
KEEP 0.9 at 2 keyframes a second: a memory of about 5 s. The state starts empty at the first frame of a scene. One step costs one warp and one addition.
The start rule, at the delivery only (`DELIVERED`; a run trains on the plain read, `SIGNATURE`): a place without a past (W <= W_MIN: the first frame of a drive, the strip that came into the window) reads
the PRESENT frame's own features as its first look, M = x and C = 1 - KEEP, as a car that stood still would have them a frame later. No parameter; without it the network is asked about an empty state that
it saw in few training frames.
Another front network (`FRONTS`: E505's, taught to read pictures of half the size) has features and states of its own, below `feats/<its name>/`; the name of the input says so in front of the read
(`half1+carried_v1_g90`), and every data set takes both from there (`folder`): a network never reads one front network's features with the other's past, or a front network it was not trained on.

    carry(state, x1, step)      one step of the recursion, the ONE place that holds the formula (the stored states and a live system)      state (40, 100, 100) or None = S and W before the move
    read(state)                 (39 + 1, 100, 100): M and C
    first_look(r, x1)           the start rule: the read r with the present features x1 where it has no past
    advance(last, x, step)      one frame of a live system: carry, read, the start rule, the packed read behind the frame's features (what the clock of `lane_predict.measure_cost` holds)
    pack / unpack               (.., 40, 100, 100) <-> (.., 10, 200, 200): the same numbers in the layout of the 0.5 m features, so an item stays ONE tensor (49 channels) on every path
    Carried(part, want)[row]    the stored read of a feature row, packed, float16         python -P -m lane_center.net.prep.carried build [<front>] | check
                                .behind(x, row): an item's 39 features with it, by the start rule when `want` is DELIVERED
Axes: rows = right, columns = forward (`pyramid`'s); the ego frame has x forward, y left: ego x = column, ego y = - row.
Never TEST: the states are made for the rows of TRAIN and VAL alone; the file of the part `val` holds no other row (its index says so)."""
import json
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from lane_center.net.prep import frames as FR
from lane_center.net.prep.errors import LaneError

KEEP, W_MIN, VERSION = 0.9, 0.05, 1
SIGNATURE = f"carried_v{VERSION}_g{round(100 * KEEP)}"                     # which state (VERSION: every other number here, W_MIN too): it names the stored folder and travels with a run (its args, `b_args['carried']`)
LOOK = "_look"
DELIVERED = SIGNATURE + LOOK                                                # the same stored state read by the start rule: what a trained run delivers with (`jlive_train.export` writes it into `b_args`)
MADE_BY = dict(version=VERSION, keep=KEEP, w_min=W_MIN)                      # what the index of the stored states says about them
FRONTS = {"half1": "979ad63303dc3b89"}                                       # a front network beside the published one -> the first 16 digits of the sha256 of its camera encoder (E505 `probe/half_pictures.py`)
OPTION = {0: False, 1: SIGNATURE, 2: f"half1+{SIGNATURE}"}                   # the trainer's --carried
C, N, HALF = 39, 100, 50.0
PACKED = (C + 1) // 4                                                        # the channels of the packed read at 0.5 m
_AXES = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])                              # ego (x, y) = _AXES @ (row, column) in metres; a turn: its inverse is its transpose


def grid_of(step):
    """step (4, 4) = the pose of the present ego frame in the previous one -> the sampling grid (1, N, N, 2) of `grid_sample`: where every present cell lay in the previous window"""
    c = (torch.arange(N) + 0.5) * (2 * HALF / N) - HALF
    g = torch.stack(torch.meshgrid(c, c, indexing="ij"), -1)
    R = torch.as_tensor(np.asarray(step), dtype=torch.float32)
    p = ((g @ _AXES.T) @ R[:2, :2].T + R[:2, 3]) @ _AXES
    return torch.stack([p[..., 1], p[..., 0]], -1)[None] / HALF


def carry(state, x1, step):
    """the state of the present frame from the previous frame's state (None = empty), the previous frame's features x1 (39, 100, 100) at 1 m and the car's motion"""
    new = torch.cat([x1, torch.ones_like(x1[:1])])
    if state is not None:
        new = KEEP * state + new
    return F.grid_sample(new[None], grid_of(step).to(new.device), mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def read(state):
    """M and C of the module docstring; an empty state (None) reads as zeros"""
    if state is None:
        return torch.zeros(C + 1, N, N)
    w = state[C:]
    return torch.cat([state[:C] / w.clamp_min(W_MIN) * (w > W_MIN), w * (1.0 - KEEP)])


def first_look(r, x1):
    """the start rule on a read r (40, 100, 100): where it has no past, what `read` gives of a state that has seen the present frame (its features x1 at 1 m) once and unmoved"""
    return torch.where(r[C:] > W_MIN * (1.0 - KEEP), r, torch.cat([x1, torch.full_like(x1[:1], 1.0 - KEEP)]))


def advance(last, x, step):
    """one frame of a live system: x (39, 200, 200) the present features, last None at the start of a drive, else what the frame before gave back (its state, its features at 1 m), step the car's motion
    since then -> (the same pair for the next frame, x with the packed read behind it as `Carried(part, DELIVERED).behind` gives it)"""
    state, own = None if last is None else carry(*last, step), at_1m(x)
    return (state, own), torch.cat([x, pack(first_look(read(state).to(own), own)).to(x)])


pack = lambda s: F.pixel_shuffle(s, 2)  # noqa: E731
unpack = lambda p: F.pixel_unshuffle(p, 2)  # noqa: E731


def at_1m(x):
    """the 39 normalised features (39, 200, 200) at 1 m, float32"""
    return F.avg_pool2d(x[None].float(), 2)[0]


def folder(front=None):
    """where the features of a front network lie (None: the published one)"""
    return os.path.join(FR.D, "feats", front or "")


def delivered(want):
    """the name of the input that a run trained on `want` delivers with: the same front network, the state by the start rule"""
    return want + LOOK


def paths(part, front=None):
    d = os.path.join(folder(front), SIGNATURE)
    return os.path.join(d, f"{part}.npy"), os.path.join(d, f"{part}.json")


class Carried:
    """the stored reads of a part ("train" | "val"), opened at the first item (a loader's worker opens its own); want: True or SIGNATURE = the plain read, DELIVERED = by the start rule, either
    with the name of a front network before it; another state (a run's, trained on another code's) is refused. `.folder`: where the features of the same front network lie"""

    def __init__(self, part, want=True, at=None):
        """at: the two files of a set beside the splits (`more_frames`), else those of the part"""
        self.want = SIGNATURE if want is True else want
        front, _, read = self.want.rpartition("+")
        if read not in (SIGNATURE, DELIVERED) or front and front not in FRONTS:
            raise LaneError(f"the run reads the carried state {want!r}, this code makes {SIGNATURE!r}, also behind {sorted(FRONTS)}")
        self.look, self.folder = read == DELIVERED, folder(front)
        self.path, meta = at or paths(part, front)
        if not os.path.exists(meta):
            raise LaneError(f"no carried states {meta}: python -P -m lane_center.net.prep.carried build")
        with open(meta) as fh:
            have = json.load(fh)
        if any(have.get(k) != v for k, v in MADE_BY.items()):
            raise LaneError(f"{meta} was made with { {k: have.get(k) for k in MADE_BY} }, this code reads {MADE_BY}: a changed number needs a new VERSION")
        if have.get("front") != FRONTS.get(front):
            raise LaneError(f"{meta} was made from the features of the front network {have.get('front')}, the run reads {self.want!r} ({FRONTS.get(front)})")
        self.at = {int(r): i for i, r in enumerate(have["rows"])}
        self.mm = None

    def __getitem__(self, row):
        if self.mm is None:
            self.mm = np.load(self.path, mmap_mode="r")
        return np.asarray(self.mm[self.at[int(row)]])

    def behind(self, x, row):
        """the item's features x (39, 200, 200), float16, with the packed read of its row behind them"""
        r = self[row]
        if self.look:
            r = pack(first_look(unpack(torch.from_numpy(np.array(r)).float()), at_1m(torch.from_numpy(x)))).half().numpy()
        return np.concatenate([x, r], 0)


def _poses(tokens, scenes, tables="v1.0-trainval"):
    """per sample token the pose of the ego frame at its front camera's time (the frame of the features and of the lane GT) and its scene"""
    import GtGenerator
    from lane_center.training import bflc_paths as BP
    nu = GtGenerator.light_nuscenes(BP.NUSC, tables, scenes, radars=False)
    out = []
    for t in tokens:
        s = nu.get("sample", t)
        out.append((GtGenerator.pose_matrix(nu.get("ego_pose", nu.get("sample_data", s["data"]["CAM_FRONT"])["ego_pose_token"])), s["scene_token"], s["timestamp"]))
    return out


def recursion(P, x1):
    """yields (i, the read of frame i) for the frames of P = [(pose, scene, time)], scene by scene in the order of time; x1(i) = frame i's features at 1 m, asked for only AFTER frame i's read is
    out: the present frame cannot be in it"""
    state = last = None
    for i in sorted(range(len(P)), key=lambda i: (P[i][1], P[i][2])):
        T, scene, _ = P[i]
        state = carry(state, last[2], np.linalg.inv(last[0]) @ T) if last is not None and last[1] == scene else None      # a new scene: nothing is known yet
        yield i, read(state)
        last = (T, scene, x1(i))


def _states(split, scenes=None, tables="v1.0-trainval", front=None):
    """yields (the frame's place in the split, its feature row, the split's length, the packed read) of every frame of the split ("train" | "val"); scenes: other names than the split file's (nuScenes mini)"""
    from lane_center.net.prep import lane_tok_data as TD
    from lane_center.training import bflc_paths as BP
    ds = TD.TokData(split, res=2.0, feats=True, tables=False)
    ds.qd.folder = folder(front)
    P = _poses(ds.tokens, scenes or json.load(open(os.path.join(BP.ROOT, "data", "splits.json")))["scenes"][split], tables)
    for i, r in recursion(P, lambda i: at_1m(ds[i]["x"])):
        yield i, ds.rows[i], len(ds), pack(r).half().numpy()


def build(split, scenes=None, tables="v1.0-trainval", front=None):
    path, meta = paths("train" if split == "train" else "val", front)
    if os.path.exists(meta):
        print(meta, "exists: nothing to do")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mm = rows = None
    for n, (i, row, total, p) in enumerate(_states(split, scenes, tables, front)):
        if mm is None:
            mm, rows = np.lib.format.open_memmap(path + ".part", mode="w+", dtype=np.float16, shape=(total, *p.shape)), [None] * total
        mm[i], rows[i] = p, int(row)
        if n % 500 == 0:
            print(split, n, "of", total, flush=True)
    assert None not in rows
    mm.flush()
    del mm
    os.replace(path + ".part", path)
    json.dump(dict(MADE_BY, split=split, rows=rows, **({"front": FRONTS[front]} if front else {})), open(meta, "w"))
    print("written", path)


def _selftest():
    """the recursion by hand, also over a list out of order with two scenes: a car that drives 7 m forward and 3 m left and turns sees a mark of the previous frame where it now lies; two steps weigh the older frame by KEEP; the read is the
    weighted mean and its weight; what left the window is unknown; pack / unpack give the numbers back; the start rule and the live system's step against the stored reads"""
    x = torch.zeros(C, N, N)
    step = np.eye(4)
    step[:2, 3] = (7.0, 3.0)                                                 # the present car stands at ego (7, 3) of the previous frame
    x[0, 60, 80] = 1.0                                                       # row 60 = 10.5 m right, column 80 = 30.5 m ahead
    s = carry(None, x, step)
    at = (s[0] > 0.5).nonzero().tolist()
    assert at == [[63, 73]], at                                              # 3 m farther right, 7 m less ahead
    yaw = np.eye(4)
    yaw[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]                                  # the car turned left by 90 degrees: what was ahead is on its right
    at = (carry(None, x, yaw)[0] > 0.5).nonzero().tolist()
    assert at == [[80, 39]], at                                              # ahead 30.5 m -> right 30.5 m; right 10.5 m -> behind 10.5 m
    a, b, stay = torch.full((C, N, N), 2.0), torch.full((C, N, N), 5.0), np.eye(4)
    s = carry(carry(None, a, stay), b, stay)
    r = read(s)
    assert torch.allclose(s[C], torch.full((N, N), 1.0 + KEEP)) and torch.allclose(r[0], torch.full((N, N), (2.0 * KEEP + 5.0) / (1.0 + KEEP))) and torch.allclose(r[C], torch.full((N, N), (1 + KEEP) * (1 - KEEP)))
    far = np.eye(4)
    far[0, 3] = 60.0
    r = read(carry(None, a, far))
    assert float(r[:, :, 45:].abs().max()) == 0.0 and torch.allclose(r[0, :, 5:35], torch.full((N, 30), 2.0)), "the road beyond the previous window is unknown"
    assert float(read(None).abs().max()) == 0.0
    drive = lambda m: np.array([[1.0, 0, 0, m], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])  # noqa: E731
    P = [(drive(9.0), "b", 5), (drive(4.0), "a", 2), (drive(0.0), "a", 1), (drive(6.0), "a", 3)]      # a list out of order, two scenes; frame i's features are all 10 + i
    out = dict(recursion(P, lambda i: torch.full((C, N, N), 10.0 + i)))
    assert [float(out[i][C].max()) for i in (0, 2)] == [0.0, 0.0], "the first frame of a scene knows nothing"
    assert torch.allclose(out[1][0, :, :95], torch.full((N, 95), 12.0)) and torch.allclose(out[3][0, :, :90], torch.full((N, 90), (KEEP * 12.0 + 11.0) / (1 + KEEP))), "the earlier frames alone, the older one by KEEP"
    g = torch.Generator().manual_seed(0)
    X = [torch.randn(C, 2 * N, 2 * N, generator=g).half() for _ in P]                                  # the start rule: the stored reads of this drive in a folder of their own, a frame's features differ from place to place
    P = [(drive(9.0), "b", 5), (drive(3.97), "a", 2), (drive(0.0), "a", 1), (drive(5.7), "a", 3)]     # no whole metres: the strip that came in holds cells with a part of a look
    reads = dict(recursion(P, lambda i: at_1m(X[i])))
    global paths
    real = paths
    with tempfile.TemporaryDirectory() as tmp:
        paths = lambda part, front=None: (os.path.join(tmp, f"{front or ''}{part}.npy"), os.path.join(tmp, f"{front or ''}{part}.json"))  # noqa: E731
        try:
            np.save(paths("val")[0], np.stack([pack(reads[i]).half().numpy() for i in range(len(P))]))
            with open(paths("val")[1], "w") as fh:
                json.dump(dict(MADE_BY, rows=[70 + i for i in range(len(P))]), fh)
            plain, look = Carried("val", SIGNATURE), Carried("val", DELIVERED)
            for i in range(len(P)):
                x, own = X[i].numpy(), at_1m(X[i])
                a, b = plain.behind(x, 70 + i), look.behind(x, 70 + i)
                assert a.dtype == b.dtype == np.float16 and np.array_equal(a[:C], x) and np.array_equal(b[:C], x) and np.array_equal(a[C:], plain[70 + i]), "the plain read is the stored one"
                r, s = (unpack(torch.from_numpy(v[C:]).float()) for v in (a, b))
                none = reads[i][C] <= W_MIN * (1 - KEEP)
                assert int(none.sum()) == {0: N * N, 2: N * N, 1: 4 * N, 3: N}[i], "a frame's places without a past: all of a first frame, the strip that a drive forward brought in, a sliver of a look too"
                assert not reads[i][:C, none].any(), "what the read calls no past gives no features"
                assert torch.equal(s[:, ~none], r[:, ~none]) and torch.allclose(s[:C, none], own[:, none], atol=2e-3) and torch.allclose(s[C, none], torch.tensor(1 - KEEP), atol=1e-4), "a place without a past reads the present frame"
            last = None
            for i in (2, 1, 3):                                              # the drive "a" as a live system sees it
                last, got = advance(last, X[i].float(), np.linalg.inv(P[{1: 2, 3: 1}[i]][0]) @ P[i][0] if last else None)
                assert torch.allclose(got, torch.from_numpy(look.behind(X[i].numpy(), 70 + i)).float(), atol=4e-3), "a live system reads what the stored states give"
            half = OPTION[2]                                                 # the other front network's: its own folder, its own states, the same two reads
            for name, index, want, what in (("", dict(w_min=2 * W_MIN), SIGNATURE, "states made with another W_MIN"), ("half1", {}, half, "states that do not say which front network's they are"),
                                            ("half1", dict(front="0" * 16), half, "another encoder's states"), ("", dict(front=FRONTS["half1"]), SIGNATURE, "the half pictures' states for the published network's"),
                                            ("half0", {}, f"half0+{SIGNATURE}", "the states of a front network that nobody knows")):
                with open(paths("train", name)[1], "w") as fh:
                    json.dump({**MADE_BY, **index, "rows": []}, fh)
                try:
                    Carried("train", want)
                except LaneError:
                    continue
                raise AssertionError(f"{what} were accepted")
            np.save(paths("val", "half1")[0], np.stack([pack(reads[i]).half().numpy() + 1 for i in range(len(P))]))
            with open(paths("val", "half1")[1], "w") as fh:
                json.dump(dict(MADE_BY, front=FRONTS["half1"], rows=[70 + i for i in range(len(P))]), fh)
            a, b = Carried("val", half), Carried("val", delivered(half))
            assert np.array_equal(a[71], plain[71] + 1) and (a.look, b.look, a.want, b.want) == (False, True, half, half + "_look"), "the other front network's states, by either read"
            assert a.folder == b.folder == os.path.join(FR.D, "feats", "half1") and plain.folder == look.folder == os.path.join(FR.D, "feats", "") and delivered(SIGNATURE) == DELIVERED, "its features lie beside its states"
        finally:
            paths = real
    for bad in ("carried_v0_g90", "present_v1", f"half0+{SIGNATURE}", "half1+carried_v0_g90", "half1"):
        try:
            Carried("val", bad)
            raise SystemExit(f"the state {bad!r} of another code was accepted")
        except LaneError:
            pass
    y = torch.randn(3, C + 1, N, N)
    assert pack(y).shape == (3, PACKED, 2 * N, 2 * N) and torch.equal(unpack(pack(y)), y)
    print("carried selftest ok: the motion's direction and turn, the weights of two steps, the window's edge, the start rule, a live system's step, the packing")


def check(step=4):
    """the axes and the motion on real drives: four VAL scenes with the most driving; the past moved by the car's motion must fit the present features better than the one that is not moved, the one
    moved the other way and the one mirrored left to right; the stored reads of these frames are the recursion's (to the rounding of the chained poses)"""
    from lane_center.net.prep import lane_tok_data as TD
    from lane_center.training import bflc_paths as BP
    ds, st = TD.TokData("val", res=2.0, feats=True, tables=False), Carried("val")
    P = _poses(ds.tokens, json.load(open(os.path.join(BP.ROOT, "data", "splits.json")))["scenes"]["val"])
    of = {}
    for i, p in enumerate(P):
        of.setdefault(p[1], []).append(i)
    way = lambda s: sum(np.linalg.norm(P[a][0][:3, 3] - P[b][0][:3, 3]) for a, b in zip(of[s], of[s][1:]))  # noqa: E731
    M = np.diag([1.0, -1.0, 1.0, 1.0])
    ways = dict(moved=lambda T: T, still=lambda T: np.eye(4), inverse=np.linalg.inv, mirrored=lambda T: M @ T @ M)
    c, same = {k: [] for k in ways}, []
    for s in sorted(of, key=way)[-4:]:
        x = {i: at_1m(ds[i]["x"]) for i in of[s][:12]}
        for k, f in ways.items():
            at, Q = np.eye(4), []
            for a, i in enumerate(of[s][:12]):                               # the scene's poses with every step read this way
                at = at @ f(np.linalg.inv(P[of[s][a - 1]][0]) @ P[i][0]) if a else at
                Q.append((at, 0, a))
            for a, r in recursion(Q, lambda a: x[of[s][a]]):
                i, v = of[s][a], r[C] > 0.15
                if k == "moved" and a % step == 0:
                    same.append(np.allclose(st[ds.rows[i]], pack(r).half().numpy(), atol=2e-2))
                if a >= 4 and a % step == 0:
                    c[k].append(np.mean([np.corrcoef(r[q][v], x[i][q][v])[0, 1] for q in range(32, C)]))
    c = {k: round(float(np.mean(v)), 3) for k, v in c.items()}
    print("the carried past against the present, correlation:", c, "| stored reads as the recursion's:", sum(same), "of", len(same))
    assert all(c["moved"] > c[k] + 0.02 for k in ways if k != "moved") and all(same), "the motion or the axes are wrong, or the stored states are another code's"


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "test"
    if what == "build":
        front, = [v for v in sys.argv[2:] if v in FRONTS] or [None]
        for s_ in ([v for v in sys.argv[2:] if v != front] or ("val", "train")):
            build(s_, front=front)
    elif what == "check":
        check()
    else:
        _selftest()
