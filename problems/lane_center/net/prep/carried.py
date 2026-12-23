"""The carried state (E499, rule R2: the past only as a state of the previous step at feature level): what the camera + radar features of the EARLIER keyframes said about every place of the present
one, moved along with the car. No parameter and no training: the features are frozen, so the state is an input like them; what the network makes of it is learned (`pyramid.PyramidHead(carried=)`).

    S(t), W(t) = move(KEEP x S(t-1) + x(t-1), KEEP x W(t-1) + 1)            x = the 39 normalised features at 1 m; move = the car's motion from t-1 to t, bilinear, 0 outside the window
    read as    M = S / W where W > W_MIN, else 0, and C = W x (1 - KEEP)     C in 0 .. 1: how much past a place has; the present frame is NOT in it (it is the network's other input)
KEEP 0.9 at 2 keyframes a second: a memory of about 5 s. The state starts empty at the first frame of a scene. One step costs one warp and one addition.

    carry(state, x1, step)      one step of the recursion, the ONE place that holds the formula (the stored states and a live system)      state (40, 100, 100) or None = S and W before the move
    read(state)                 (39 + 1, 100, 100): M and C
    pack / unpack               (.., 40, 100, 100) <-> (.., 10, 200, 200): the same numbers in the layout of the 0.5 m features, so an item stays ONE tensor (49 channels) on every path
    Carried(part)[row]          the stored read of a feature row, packed, float16         python -P -m lane_center.net.prep.carried build | check
    Present                     E500's control: the PRESENT frame's own features at 1 m with the weight 1 in the state's place (the same entrance and parameters, no past, no stored file)
    store(part, want)           the one of the two that a run names; both put their channels behind an item's 39 features (`behind`)
Axes: rows = right, columns = forward (`pyramid`'s); the ego frame has x forward, y left: ego x = column, ego y = - row.
Never TEST: the states are made for the rows of TRAIN and VAL alone; the file of the part `val` holds no other row (its index says so)."""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from lane_center.net.prep import frames as FR
from lane_center.net.prep.errors import LaneError

KEEP, W_MIN, VERSION = 0.9, 0.05, 1
SIGNATURE = f"carried_v{VERSION}_g{round(100 * KEEP)}"                     # which state (VERSION: every other number here, W_MIN too): it names the stored folder and travels with a run (its args, `b_args['carried']`)
CONTROL = "present_v1"                                                       # E500's control, the other value of `b_args['carried']`
OPTION = {0: False, 1: SIGNATURE, 2: CONTROL}                                # the trainer's --carried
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


pack = lambda s: F.pixel_shuffle(s, 2)  # noqa: E731
unpack = lambda p: F.pixel_unshuffle(p, 2)  # noqa: E731


def at_1m(x):
    """the 39 normalised features (39, 200, 200) at 1 m, float32"""
    return F.avg_pool2d(x[None].float(), 2)[0]


def paths(part):
    d = os.path.join(FR.D, "feats", SIGNATURE)
    return os.path.join(d, f"{part}.npy"), os.path.join(d, f"{part}.json")


class Carried:
    """the stored reads of a part ("train" | "val"), opened at the first item (a loader's worker opens its own); want: True, or the signature of the state a run was trained with (another one
    is refused)"""

    def __init__(self, part, want=True):
        if want is not True and want != SIGNATURE:
            raise LaneError(f"the run reads the carried state {want!r}, this code makes {SIGNATURE!r}")
        self.path, meta = paths(part)
        if not os.path.exists(meta):
            raise LaneError(f"no carried states {meta}: python -P -m lane_center.net.prep.carried build")
        self.at = {int(r): i for i, r in enumerate(json.load(open(meta))["rows"])}
        self.mm = None

    def __getitem__(self, row):
        if self.mm is None:
            self.mm = np.load(self.path, mmap_mode="r")
        return np.asarray(self.mm[self.at[int(row)]])

    def behind(self, x, row):
        """the item's features x (39, 200, 200), float16, with the packed read of its row behind them"""
        return np.concatenate([x, self[row]], 0)


class Present:
    """the control's read (module docstring): what the recursion would add to its state for this frame, unmoved"""

    def behind(self, x, row):
        at = at_1m(torch.from_numpy(x))
        return np.concatenate([x, pack(torch.cat([at, torch.ones_like(at[:1])])).half().numpy()], 0)


def store(part, want=True):
    return Present() if want == CONTROL else Carried(part, want)


def _poses(tokens, scenes):
    """per sample token the pose of the ego frame at its front camera's time (the frame of the features and of the lane GT) and its scene"""
    import GtGenerator
    from lane_center.training import bflc_paths as BP
    nu = GtGenerator.light_nuscenes(BP.NUSC, "v1.0-trainval", scenes, radars=False)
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


def _states(split):
    """yields (the frame's place in the split, its feature row, the split's length, the packed read) of every frame of the split ("train" | "val")"""
    from lane_center.net.prep import lane_tok_data as TD
    from lane_center.training import bflc_paths as BP
    ds = TD.TokData(split, res=2.0, feats=True, tables=False)
    P = _poses(ds.tokens, json.load(open(os.path.join(BP.ROOT, "data", "splits.json")))["scenes"][split])
    for i, r in recursion(P, lambda i: at_1m(ds[i]["x"])):
        yield i, ds.rows[i], len(ds), pack(r).half().numpy()


def build(split):
    path, meta = paths("train" if split == "train" else "val")
    if os.path.exists(meta):
        print(meta, "exists: nothing to do")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mm = rows = None
    for n, (i, row, total, p) in enumerate(_states(split)):
        if mm is None:
            mm, rows = np.lib.format.open_memmap(path + ".part", mode="w+", dtype=np.float16, shape=(total, *p.shape)), [None] * total
        mm[i], rows[i] = p, int(row)
        if n % 500 == 0:
            print(split, n, "of", total, flush=True)
    assert None not in rows
    mm.flush()
    del mm
    os.replace(path + ".part", path)
    json.dump(dict(version=VERSION, keep=KEEP, w_min=W_MIN, split=split, rows=rows), open(meta, "w"))
    print("written", path)


def _selftest():
    """the recursion by hand, also over a list out of order with two scenes: a car that drives 7 m forward and 3 m left and turns sees a mark of the previous frame where it now lies; two steps weigh the older frame by KEEP; the read is the
    weighted mean and its weight; what left the window is unknown; pack / unpack give the numbers back"""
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
    x = np.random.RandomState(0).randn(C, 2 * N, 2 * N).astype(np.float16)
    got = store("val", CONTROL).behind(x, 7)
    r = unpack(torch.from_numpy(got[C:]).float())
    assert got.dtype == np.float16 and np.array_equal(got[:C], x) and bool((r[C] == 1.0).all()) and torch.allclose(r[:C], torch.from_numpy(x).float().reshape(C, N, 2, N, 2).mean((2, 4)), atol=1e-3), "the control"
    y = torch.randn(3, C + 1, N, N)
    assert pack(y).shape == (3, PACKED, 2 * N, 2 * N) and torch.equal(unpack(pack(y)), y)
    print("carried selftest ok: the motion's direction and turn, the weights of two steps, the window's edge, the packing")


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
        for s_ in (sys.argv[2:] or ("val", "train")):
            build(s_)
    elif what == "check":
        check()
    else:
        _selftest()
