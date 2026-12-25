"""Pre-test of the tie POINTER (PLAN_top_down.md, "The tie decision inside the run"; diagnostic, no record): a small head on a FROZEN network's maps and features
says, point by point along a new line, whether the line goes on there or lies on a line accepted before (and on which point of it), and an ordered read-out builds
the graph from that alone: no join radius, no `part`, no stub or bridge cut, no fork or merge marks. Kept from the join of the rules, and named as such: a loose
piece under 5 m is left out, a line that comes back onto its own way is closed there (`own_return`), and the second pass's seeds (`cover_seeds`).

Labels need no threshold: the training lines are sampled from the ground truth (paths through its lane graph, cut into 1 m atoms that paths share where the graph
shares them), jittered; a point of the new line is "on" a line accepted before exactly where that line covers its atom. A parallel neighbour and a crossing lane
are other atoms: "go on" by construction.

    python3 -m research py lane_center <this> selftest                             CPU: labels and read-out with an oracle pointer (merge, fork, parallel, crossing, order)
    python3 -m research py lane_center <this> train <run> <out dir> <minutes>      GPU: the pointer on TRAIN frames; held-out scenes (every fifth): the cases, the
                                                                                   choice of threshold and run length on walked frames, the order
    python3 -m research py lane_center <this> walks <run> <out dir> <minutes> <sampled pointer dir> <share>
                                                                                   GPU: the pointer taught on, with `share` of the examples from the network's
                                                                                   own walks of the training frames; chosen and compared on held-out TRAIN
    python3 -m research py lane_center <this> read <run> <out dir>                 GPU: VAL once with the chosen setting, against the run's graph of the rules"""
import importlib.util
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import qgraph_eval as QE
from lane_center.evaluation import road_score as RS
from lane_center.evaluation.lane_task import measures as MS
from lane_center.net.model import lane_net as LN
from lane_center.net.model import road as RD
from lane_center.net.model import road_readout as RR
from lane_center.net.prep import road_targets as RT
from lane_center.training import bflc_paths as BP

_here = os.path.dirname(os.path.abspath(__file__))


def _load(name, *path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, *path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TH = _load("th", "tie_head.py")                       # the scorer's junction points of a graph and of a TRAIN frame's truth

K, REACH, NB = 24, 6.0, 96                             # candidates a point, the m they are looked for in, the most points of a training line
OFFS = (-8, -4, -2, 2, 4, 8)                           # points (m) back and on at which the two lines are compared
REL = 7 + 3 * len(OFFS)                                # numbers of a pair's geometry
PM = 36                                                # channels of `RoadHead.sampled`
ON_M, OFF_M = 1.5, 3.0                                 # m of a lane within which a walked point is on it, and beyond which it is off every lane
JUMP, OFF_JUMP = 4.0, 1.0                              # what the matched way pays (m) to change to a lane that does not follow, and to leave or come back to the lanes
NT, T_REACH, STEPS = 12, 6.0, 2700                     # node tokens a point reads, the m they are looked for in; the steps of the comparison with and without them
SETTINGS = [(tau, run) for tau in (0.5, 0.7, 0.85) for run in (2, 3)]
ABLATION = [(0.5, 3, 12.0), (0.7, 3, 12.0)]           # the rules' stub cut put back: not a choice, it says what the pointer does not replace


def normal(h):
    return np.stack([-h[..., 1], h[..., 0]], -1)


# ------------------------------------------------------------------------------------------------ the ground truth as atoms, and lines sampled from it
class Atoms:
    """the lane graph of a frame (`road_targets.truth_graph`) as points every 1 m with their successors: pieces that touch share the atom they touch in"""

    def __init__(self, roads, succ, curves):
        pos, chains, joins = [], [], []

        def chain(x):
            first = len(pos)
            pos.extend(x)
            return list(range(first, len(pos)))

        ids = [chain(RT.resample(r, 1.0)) for r in roads]
        chains += ids
        for (a, b), c in curves.items():
            if len(c) > 1:
                mid = chain(RT.resample(c, 1.0)[1:-1])
                chains.append([ids[a][-1]] + mid + [ids[b][0]])
            else:
                joins.append((ids[a][-1], ids[b][0]))
        root = list(range(len(pos)))

        def find(i):
            while root[i] != i:
                root[i] = root[root[i]]
                i = root[i]
            return i

        for i, j in joins:
            root[find(j)] = find(i)
        new = {r: k for k, r in enumerate(sorted({find(i) for i in range(len(pos))}))}
        self.n = len(new)
        self.pos = np.zeros((self.n, 2))
        for i in range(len(pos) - 1, -1, -1):
            self.pos[new[find(i)]] = pos[i]
        self.succ, self.pred = [[] for _ in range(self.n)], [[] for _ in range(self.n)]
        for c in chains:
            for i, j in zip(c, c[1:]):
                i, j = new[find(i)], new[find(j)]
                if i != j and j not in self.succ[i]:
                    self.succ[i].append(j)
                    self.pred[j].append(i)
        self.sources = [i for i in range(self.n) if not self.pred[i]]
        h = np.zeros((self.n, 2))
        for i in range(self.n):
            for j in self.succ[i]:
                d = self.pos[j] - self.pos[i]
                d = d / max(np.linalg.norm(d), 1e-9)
                h[i] += d
                h[j] += d
        self.h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9)

    def reach(self, i):
        """the atoms a walk at atom i can be on 1 m further: itself and up to 3 on"""
        got, front = {i}, [i]
        for _ in range(3):
            front = [j for x in front for j in self.succ[x] if j not in got]
            got.update(front)
        return got


def some_path(A, rng, near=None):
    """a walk along the travel: from a source or any atom, or (near: atoms (n,) bool) from a little before an atom of `near` -> atom ids"""
    if near is not None and near.any():
        a = int(rng.choice(np.flatnonzero(near)))
        for _ in range(int(rng.integers(0, 30))):
            if not A.pred[a]:
                break
            a = A.pred[a][int(rng.integers(len(A.pred[a])))]
    else:
        a = int(rng.choice(A.sources)) if A.sources and rng.random() < 0.4 else int(rng.integers(A.n))
    ids, seen, most = [a], {a}, int(rng.integers(15, 130))
    while len(ids) < most and A.succ[ids[-1]]:
        b = A.succ[ids[-1]][int(rng.integers(len(A.succ[ids[-1]])))]
        if b in seen:
            break
        ids.append(b)
        seen.add(b)
    return np.array(ids)


def line_of(A, ids, rng, sigma=None):
    """a line along the atoms `ids` as a walk lays it: the spline through control points about 3 m apart (a random phase), each moved across by a smooth noise
    and a little of its own -> (points every 1 m, headings, atom of each)"""
    p = A.pos[ids]
    sigma = rng.uniform(0.05, 0.45) if sigma is None else sigma
    at = np.unique(np.r_[0, np.arange(int(rng.integers(1, 4)), len(p), 3), len(p) - 1])
    knots = np.arange(0, len(at) + 3, 3)
    off = np.interp(np.arange(len(at)), knots, rng.normal(0, sigma, len(knots))) + rng.normal(0, 0.3 * sigma, len(at))
    q = RT.resample(RR.spline(p[at] + normal(RT.heading(p)[at]) * off[:, None]), 1.0)
    return q, RT.heading(q), ids[cKDTree(p).query(q)[1]]


class Lines:
    """the accepted lines as the pointer reads them: every line's points (`full`, its first and last index for each), and which of them are keys (a part no line
    before had)"""

    def __init__(self):
        self.full, self.h, self.start, self.end, self.keys = [], [], [], [], []
        self.n = 0

    def add(self, q, h, new):
        self.keys.extend((self.n + np.flatnonzero(new)).tolist())
        self.full.append(q)
        self.h.append(h)
        self.start += [self.n] * len(q)
        self.end += [self.n + len(q)] * len(q)
        self.n += len(q)

    def arrays(self):
        return (np.concatenate(self.full), np.concatenate(self.h), np.array(self.start), np.array(self.end), np.array(self.keys, int))


def pairs(q, h, full, fh, start, end, keys):
    """the candidates of every point of a line (q, h: (n, 2)) among the keys and the geometry of each pair -> (g (n, K) indices into `full`, mask (n, K),
    rel (n, K, REL) in the frame of the point: the key, its heading, its place along its own line, and both lines compared OFFS points back and on)"""
    n = len(q)
    D = np.linalg.norm(q[:, None] - full[keys][None], axis=2)
    D[((h @ fh[keys].T) < 0.5) | (D > REACH)] = np.inf
    k = min(K, len(keys))
    idx = np.argpartition(D, k - 1, axis=1)[:, :k]
    mask = np.isfinite(np.take_along_axis(D, idx, 1))
    idx, mask = np.pad(idx, ((0, 0), (0, K - k))), np.pad(mask, ((0, 0), (0, K - k)))
    g = keys[idx]
    x, y, i = h[:, None], normal(h)[:, None], np.arange(n)[:, None]
    d = full[g] - q[:, None]
    t = g - start[g]
    rel = [(d * x).sum(-1) / 3, (d * y).sum(-1) / 3, np.linalg.norm(d, axis=-1) / 6, (fh[g] * x).sum(-1), (fh[g] * y).sum(-1),
           np.minimum(t, 20) / 20, np.minimum(end[g] - 1 - g, 20) / 20]
    for s in OFFS:
        gs, qs = g + s, i + s
        ok = (gs >= start[g]) & (gs < end[g]) & (qs >= 0) & (qs < n)
        d = full[np.clip(gs, 0, len(full) - 1)] - q[np.clip(qs, 0, n - 1)]
        rel += [ok * np.clip((d * x).sum(-1) / 3, -8, 8), ok * np.clip((d * y).sum(-1) / 3, -8, 8), ok.astype(float)]
    return g, mask, np.stack(rel, -1).astype(np.float32)


def config(A, rng):
    """one training example: a few lines accepted in turn, then a new one, with the answer per point -> dict or None"""
    covered, L, atoms = np.zeros(A.n, bool), Lines(), []
    for _ in range(int(rng.integers(1, 9))):
        ids = some_path(A, rng, covered if rng.random() < 0.5 else None)
        if len(ids) < 4:
            continue
        q, h, a = line_of(A, ids, rng)
        new = ~covered[a]
        if new.any():
            L.add(q, h, new)
            atoms += a[new].tolist()
            covered[a[new]] = True
    ids = some_path(A, rng, covered if rng.random() < 0.6 else None)
    if not L.n or len(ids) < 4:
        return None
    q, h, a = line_of(A, ids, rng)
    if len(q) > NB:
        s = int(rng.integers(len(q) - NB + 1))
        q, h, a = q[s : s + NB], h[s : s + NB], a[s : s + NB]
    return example(A, L, atoms, q, h, a, covered[a], np.ones(len(a), bool))


def example(A, L, atoms, q, h, a, on, known):
    """the accepted lines L (the atom of each of their keys in `atoms`, below 0: none) and a new line with the atom `a` of every point, the answer `on` and
    whether it is `known` -> the dict the head is taught by"""
    full, fh, start, end, keys = L.arrays()
    g, mask, rel = pairs(q, h, full, fh, start, end, keys)
    atom_of = np.full(L.n, -5)
    atom_of[keys] = np.where(np.asarray(atoms) >= 0, atoms, -5)
    near = np.full((len(a), 1 + 2 * 3), -9)                                     # the atom of every point and its neighbours: any of their keys is a right answer
    for i, x in enumerate(a.tolist()):
        if x >= 0:
            row = [x] + A.pred[x][:3] + A.succ[x][:3]
            near[i, : len(row)] = row[: near.shape[1]]
    right = (atom_of[g][:, :, None] == near[:, None]).any(-1) & mask & on[:, None]
    w = np.ones(len(a), np.float32)
    change = np.flatnonzero(on[1:] != on[:-1]) + 1
    for c in change:
        w[max(c - 6, 0) : c + 6] = 3.0
    return dict(q=q, h=h, full=full, fh=fh, g=g, mask=mask, rel=rel, on=on, right=right, w=w * known)


# ------------------------------------------------------------------------------------------------ the network's own walks as training lines
def match(A, tree, q, h):
    """a walked line on the lane graph AS A WHOLE: the way through the atoms (staying, or up to 3 on; a jump elsewhere costs JUMP) whose summed distance to the
    line is least, with a state "off every lane" beside (OFF_M a point, OFF_JUMP to leave or come back). Point by point the two branches of a fork cannot be told
    apart for some metres; the whole way can -> (atom (n,): -2 where the way's atom is more than ON_M off, -1 off every lane; jump (n,) bool: the atom does not
    follow the atom the way was on before)"""
    n = len(q)
    cand, cost = [], []
    for i, near in enumerate(tree.query_ball_point(q, OFF_M)):
        c = np.array([a for a in near if A.h[a] @ h[i] > 0.7], int)
        d = np.linalg.norm(A.pos[c] - q[i], axis=1) if len(c) else np.zeros(0)
        o = np.argsort(d, kind="stable")[:16]
        cand.append(np.r_[c[o], -1])
        cost.append(np.r_[d[o], OFF_M])
    total, back = cost[0].copy(), []
    for i in range(1, n):
        prev, cur = cand[i - 1].tolist(), cand[i].tolist()
        step = np.full((len(prev), len(cur)), JUMP)
        for k, x in enumerate(prev):
            if x >= 0:
                on = A.reach(x)
                step[k] = [0.0 if y in on else JUMP for y in cur]
                step[k, -1] = OFF_JUMP
        step[-1] = OFF_JUMP
        step[-1, -1] = 0.0
        all_ = total[:, None] + step
        back.append(all_.argmin(0))
        total = all_.min(0) + cost[i]
    atom, away = np.full(n, -1), np.zeros(n)
    k = int(total.argmin())
    for i in range(n - 1, -1, -1):
        atom[i], away[i] = cand[i][k], cost[i][k]
        if i:
            k = int(back[i - 1][k])
    jump, prev = np.zeros(n, bool), -1
    for i in range(n):
        if atom[i] >= 0:
            jump[i] = prev >= 0 and int(atom[i]) not in A.reach(prev)
            prev = int(atom[i])
    atom[(atom >= 0) & (away > ON_M)] = -2
    return atom, jump


def walk_labels(A, tree, q, h, covered):
    """the answers of a walked line, said before any training on them: a point is ON an accepted line where its atom is covered by one, else it goes on; a walk
    that comes onto a covered lane by a JUMP from a lane of its own (a change of lanes, no junction there) goes on for as long as it stays; between 1.5 and 3 m
    of every lane nothing is asked; off every lane it goes on -> (atom, on, known)"""
    atom, jump = match(A, tree, q, h)
    on = (atom >= 0) & covered[np.maximum(atom, 0)]
    foreign, was_on = False, False
    for i in range(len(q)):
        if atom[i] == -2:
            continue
        c = atom[i] >= 0 and covered[atom[i]]
        if not c:
            foreign = False
        elif jump[i] and not was_on:
            foreign = True
        if foreign:
            on[i] = False
        was_on = c and not foreign
    return atom, on, atom != -2


def first_run(x, start, run=2):
    """the first index >= start from which x holds for `run` points (or to the end), else len(x)"""
    for i in range(start, len(x)):
        if x[i : i + run].all():
            return i
    return len(x)


def walked(A, traces, rng):
    """the traces of a frame taken in their rank, as the read-out takes them with the true answers -> one example per trace that has lines before it"""
    tree, covered, L, atoms, out = cKDTree(A.pos), np.zeros(A.n, bool), Lines(), [], []
    for i in sorted(range(len(traces)), key=lambda i: (traces[i]["rank"], i)):
        c = np.asarray(traces[i]["pts"], float)
        if len(c) < 2:
            continue
        q = RT.resample(RR.spline(c), 1.0)
        if len(q) < 3:
            continue
        h = RT.heading(q)
        atom, on, known = walk_labels(A, tree, q, h, covered)
        if L.n:
            s = int(rng.integers(max(len(q) - NB, 0) + 1))
            cut = slice(s, s + NB)
            out.append(example(A, L, atoms, q[cut], h[cut], atom[cut], on[cut], known[cut]))
            out[-1]["foreign"] = int(((atom[cut] >= 0) & covered[np.maximum(atom[cut], 0)] & ~on[cut]).sum())     # on a covered lane, told "go on": a change of lanes
        lead = first_run(~on, 0)
        end = first_run(on, lead + 1)
        if lead < len(q) and end - lead >= 2:
            new = np.zeros(len(q), bool)
            new[lead:end] = True
            L.add(q, h, new)
            atoms += atom[new].tolist()
            cover(A, covered, atom[new])
    return out


def cover(A, covered, atom):
    """the atoms of an accepted walk (`atom`: along it, in order) and those it stepped over between one point and the next"""
    covered[atom[atom >= 0]] = True
    for x, y in zip(atom[:-1].tolist(), atom[1:].tolist()):
        if x >= 0 and y >= 0 and x != y and y not in A.succ[x]:
            for m in A.succ[x]:
                if y in A.succ[m]:
                    covered[m] = True
                for m2 in A.succ[m]:
                    if y in A.succ[m2]:
                        covered[m] = covered[m2] = True


def cases(c):
    """the points of an example by the case they test -> {name: (n,) bool}"""
    on = c["on"]
    d = c["full"][c["g"]] - c["q"][:, None]
    across = np.abs((d * normal(c["h"])[:, None]).sum(-1))
    along = np.abs((d * c["h"][:, None]).sum(-1))
    cos = (c["fh"][c["g"]] * c["h"][:, None]).sum(-1)
    dist = np.linalg.norm(d, axis=-1)
    fork, merge = np.zeros(len(on), bool), np.zeros(len(on), bool)
    for i in np.flatnonzero(on[1:] != on[:-1]) + 1:
        (fork if on[i - 1] else merge)[max(i - 6, 0) : i + 6] = True
    return dict(fork=fork, merge=merge, parallel=~on & (c["mask"] & (across > 2.2) & (across < 4.0) & (along < 1.0) & (cos > 0.95)).any(1),
                crossing=~on & (c["mask"] & (dist < 1.0) & (cos < 0.87)).any(1), own=~on, joined=on)


# ------------------------------------------------------------------------------------------------ the head
def raw_at(pm, f2, xy, th):
    """what a point reads of the frozen network: pm (B, PM, ...) `RoadHead.sampled`, f2 the pyramid's feat2, xy (B, N, 2), th (B, N) headings (rad) ->
    (B, N, PM + C): the road line, its offset in the point's frame, the fork heat, the travel directions turned so that bin 0 is ahead, the features"""
    v = RD.sample(pm, xy)
    d = torch.stack([th.cos(), th.sin()], -1)
    off = v[..., 1:3]
    shift = (th / (2 * math.pi) * RD.BINS)[..., None] + torch.arange(RD.BINS, device=th.device)
    low = shift.floor()
    w = shift - low
    low = low.long() % RD.BINS
    bins = v[..., 4 : 4 + RD.BINS]
    turned = (1 - w) * bins.gather(-1, low) + w * bins.gather(-1, (low + 1) % RD.BINS)
    return torch.cat([v[..., :1], (off * d).sum(-1, keepdim=True), (off * torch.stack([-d[..., 1], d[..., 0]], -1)).sum(-1, keepdim=True), v[..., 3:4],
                      turned, v[..., 4 + RD.BINS :], RD.sample(f2, xy)], -1)


class Pointer(nn.Module):
    """per point of a new line a softmax over {go on, the K candidates}: every pair scored, pooled per point, and read along the line by a 1D convolution"""

    def __init__(self, c2, ct=0):
        super().__init__()
        d = PM + 32 + (32 if ct else 0)
        self.c2, self.ct = c2, ct                                               # ct: the numbers of a node token a point reads (0: no tokens)
        self.p2 = nn.Linear(c2, 32)
        if ct:
            self.tk = nn.Sequential(nn.Linear(ct + 5, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            self.tk_score = nn.Linear(64, 1)
            self.tk_out = nn.Sequential(nn.Linear(128, 32), nn.ReLU())
        self.pair = nn.Sequential(nn.Linear(2 * d + REL, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.score = nn.Linear(64, 1)
        self.seq = nn.Sequential(nn.Conv1d(128 + d, 96, 5, padding=2), nn.ReLU(), nn.Conv1d(96, 96, 5, padding=4, dilation=2), nn.ReLU(),
                                 nn.Conv1d(96, 96, 5, padding=8, dilation=4), nn.ReLU())
        self.own = nn.Sequential(nn.Linear(96 + 128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.join = nn.Sequential(nn.Linear(64 + 96, 64), nn.ReLU(), nn.Linear(64, 1))

    def read_tokens(self, x, mask):
        """the tokens near a point (`tokens_near`): x (P, NT, ct + 5), mask (P, NT) -> (P, 32)"""
        h = self.tk(x)
        a = self.tk_score(h)[..., 0].masked_fill(~mask, -1e4).softmax(-1) * mask
        return self.tk_out(torch.cat([(a[..., None] * h).sum(1), (h * mask[..., None]).amax(1)], -1))

    def point(self, raw):
        return torch.cat([raw[..., :PM], self.p2(raw[..., PM : PM + self.c2]), raw[..., PM + self.c2 :]], -1)

    def forward(self, q, k, rel, mask, pad=None):
        """q (M, n, d) the points, k (M, n, K, d) their candidates, rel (M, n, K, REL), mask (M, n, K), pad (M, n) true where a line has a point (None: all)
        -> logits (M, n, 1 + K), the first "go on" """
        h = self.pair(torch.cat([q[:, :, None].expand(-1, -1, K, -1), k, rel], -1))
        a = self.score(h)[..., 0].masked_fill(~mask, -1e4).softmax(-1) * mask
        pool, top = (a[..., None] * h).sum(2), (h * mask[..., None]).amax(2)
        m = torch.cat([pool, top, q], -1)
        if pad is not None:                                                     # the filled rows are the zeros the convolution pads with at a line's end
            m = m * pad[..., None]
        c = self.seq(m.transpose(1, 2)).transpose(1, 2)
        own = self.own(torch.cat([c, pool, top], -1))
        join = self.join(torch.cat([h, c[:, :, None].expand(-1, -1, K, -1)], -1))[..., 0].masked_fill(~mask, -1e4)
        return torch.cat([own, join], -1)


def heading_angle(h):
    return np.arctan2(h[..., 1], h[..., 0])


def tokens_near(toks, need, xy, th):
    """per point marked in need (B, N): its NT nearest node tokens with existence 0.1 or more within T_REACH m, each its features and where it lies in the
    point's frame -> (x (P, NT, ct + 5), mask (P, NT)), the points in the order of need.nonzero()"""
    xs, ms = [], []
    for f in range(len(need)):
        p, a = xy[f][need[f]], th[f][need[f]]
        d = torch.cdist(p, toks["pos"][f]).masked_fill(toks["e"][f][None] < 0.1, 1e9)
        dist, idx = d.topk(NT, largest=False)
        c, s = a.cos()[:, None], a.sin()[:, None]
        r, v = toks["pos"][f][idx] - p[:, None], toks["dirv"][f][idx]
        rel = torch.stack([(r[..., 0] * c + r[..., 1] * s) / 3, (r[..., 1] * c - r[..., 0] * s) / 3, v[..., 0] * c + v[..., 1] * s, v[..., 1] * c - v[..., 0] * s,
                           dist.clamp_max(T_REACH) / 6], -1)
        xs.append(torch.cat([toks["f"][f][idx], rel], -1))
        ms.append(dist < T_REACH)
    return torch.cat(xs), torch.cat(ms)


def batch_forward(model, pm, f2, toks, examples, frame, dev):
    """the examples (dicts with q, h, full, fh, g, mask, rel) of the frames `frame` -> logits (M, n, 1 + K), the pad mask (M, n)"""
    B, M = len(pm), len(examples)
    sizes, spans = np.zeros(B, int), []
    for e, f in zip(examples, frame):
        spans.append((sizes[f], sizes[f] + len(e["q"])))
        sizes[f] += len(e["q"]) + len(e["full"])
    xy, th = np.zeros((B, sizes.max(), 2), np.float32), np.zeros((B, sizes.max()), np.float32)
    n = max(len(e["q"]) for e in examples)
    qi, ki = np.zeros((M, n), np.int64), np.zeros((M, n, K), np.int64)
    rel, mask, fr = np.zeros((M, n, K, REL), np.float32), np.zeros((M, n, K), bool), np.zeros(M, np.int64)
    pad = np.zeros((M, n), bool)
    for m, (e, f, (a, b)) in enumerate(zip(examples, frame, spans)):
        ln, full = len(e["q"]), len(e["full"])
        xy[f, a : b + full] = np.concatenate([e["q"], e["full"]])
        th[f, a : b + full] = heading_angle(np.concatenate([e["h"], e["fh"]]))
        qi[m, :ln], ki[m, :ln] = np.arange(a, b), b + e["g"]
        rel[m, :ln], mask[m, :ln], pad[m, :ln], fr[m] = e["rel"], e["mask"], True, f
    t = lambda a: torch.from_numpy(a).to(dev, non_blocking=True)  # noqa: E731
    raw = raw_at(pm, f2, t(xy), t(th))
    fr_t = t(fr)
    if model.ct:                                                                # the tokens are read only where a point is used, as a new one or as a candidate
        need = torch.zeros(raw.shape[:2], dtype=torch.bool, device=dev)
        need[fr_t[:, None], t(qi)] = True
        used = t(mask)
        need[fr_t[:, None, None].expand(-1, n, K)[used], t(ki)[used]] = True
        extra = raw.new_zeros(*raw.shape[:2], 32)
        extra[need] = model.read_tokens(*tokens_near(toks, need, t(xy), t(th)))
        raw = torch.cat([raw, extra], -1)
    q = model.point(raw[fr_t[:, None], t(qi)])
    k = model.point(raw[fr_t[:, None, None], t(ki)])
    return model(q, k, t(rel), t(mask), t(pad)), t(pad)


# ------------------------------------------------------------------------------------------------ the ordered read-out
class Joiner:
    """the ordered read-out: the traces of a frame taken in their rank, each joined to the ones before by the pointer's answers alone. point(state, q, h) ->
    (p (n,) the probability that the point lies on an accepted line, j (n,) the key it points at, as an index into `Lines.keys`); tau: it lies on one above
    this; run: a change of the answer counts where it holds that many points"""

    def __init__(self, point, tau=0.5, run=2, stub=0.0, radius=RR.LANE_DECODE["radius"]):
        self.point, self.tau, self.run, self.stub, self.radius = point, tau, run, stub, radius       # stub: an ablation, the rules' stub cut put back

    def new(self, ctx=None):
        return dict(ctx=ctx, L=Lines(), node=[], edges=[], n=0, P=np.zeros((0, 2)), lines=[], node_of_fork={}, taken=0)

    def first_run(self, x, start):
        """the first index >= start from which x holds for `run` points (or to the end), else len(x)"""
        for i in range(start, len(x)):
            if x[i : i + self.run].all():
                return i
        return len(x)

    def join(self, s, traces):
        for i in sorted(range(s["taken"], len(traces)), key=lambda i: (traces[i]["rank"], i)):
            tr = traces[i]
            c = np.asarray(tr["pts"], float)
            if len(c) < 2:
                continue
            q = RT.resample(RR.spline(c), 1.0)
            if len(q) < 3:
                continue
            h = RT.heading(q)
            on, at = np.zeros(len(q), bool), np.zeros(len(q), int)
            if s["node"]:
                p, at = self.point(s, q, h)
                on = p > self.tau
            lead = self.first_run(~on, 0)
            if lead >= len(q):
                continue                                                        # nothing new
            end = self.first_run(on, lead + 1)
            src = s["node"][at[lead - 1]] if lead else s["node_of_fork"].get((tr["parent"], tr["fork"]))
            dst = s["node"][at[end]] if end < len(q) else None
            if end - lead < 2:
                continue
            inner = RT.resample(q[lead:end], RR.NODE)
            if src is None and dst is None and RT.arclength(inner)[-1] < 5.0:
                continue
            if self.stub and (src is None) != (dst is None) and RT.arclength(inner)[-1] < self.stub:
                continue
            back = RR.own_return(inner, self.radius)
            if back is not None:
                inner, dst = inner[: back[0]], None
            if len(inner) < 2:
                continue
            first = s["n"]
            s["edges"] += [(first + k, first + k + 1) for k in range(len(inner) - 1)]
            s["n"] += len(inner)
            if src is not None:
                s["edges"].append((src, first))
            if dst is not None:
                s["edges"].append((s["n"] - 1, dst))
            if back is not None:
                s["edges"].append((s["n"] - 1, first + back[1]))
            s["P"] = np.concatenate([s["P"], inner])
            new = np.zeros(len(q), bool)
            new[lead:end] = True
            s["L"].add(q, h, new)
            tree = cKDTree(inner)
            s["node"] += (first + tree.query(q[lead:end])[1]).tolist()
            dist, k = tree.query(c)
            s["node_of_fork"].update({(i, int(m)): first + int(k[m]) for m in np.flatnonzero(dist < 2.0)})
            s["lines"].append(c.astype(np.float32))
        s["taken"] = len(traces)
        return dict(pts=s["P"].astype(np.float32), edges=np.array(s["edges"], np.int32).reshape(-1, 2), lines=list(s["lines"]))


def learned(model, dev):
    """`Joiner.point` of the trained head; state ctx = (pm (1, PM, ...), f2 (1, C, ...), the tokens) of the frame"""
    @torch.no_grad()
    def point(s, q, h):
        full, fh, start, end, keys = s["L"].arrays()
        g, mask, rel = pairs(q, h, full, fh, start, end, keys)
        logits = batch_forward(model, *s["ctx"], [dict(q=q, h=h, full=full, fh=fh, g=g, mask=mask, rel=rel)], [0], dev)[0][0]
        prob = logits.softmax(-1).cpu().numpy()
        k = prob[:, 1:].argmax(1)
        where = np.full(len(full), -1)
        where[keys] = np.arange(len(keys))
        return np.where(mask.any(1), 1 - prob[:, 0], 0.0), where[g[np.arange(len(q)), k]]
    return point


def oracle(A):
    """`Joiner.point` from the atoms of a synthetic graph (the self-test)"""
    tree = cKDTree(A.pos)

    def point(s, q, h):
        full, _, _, _, keys = s["L"].arrays()
        have = tree.query(full[keys])[1]
        atom = tree.query(q)[1]
        p, j = np.zeros(len(q)), np.zeros(len(q), int)
        for i, a in enumerate(atom.tolist()):
            hit = np.flatnonzero(have == a)
            if not len(hit):
                hit = np.flatnonzero(np.isin(have, A.pred[a] + A.succ[a]) & (np.linalg.norm(full[keys] - q[i], axis=1) < 0.6))
            if len(hit):
                p[i], j[i] = 1.0, hit[np.argmin(np.linalg.norm(full[keys][hit] - q[i], axis=1))]
        return p, j
    return point


def walk_oracle(A):
    """`Joiner.point` from the ground truth on walked lines, with the labels the walks are taught with (`walk_labels`): the most a pointer can get from these walks
    under this read-out. A point names its nearest key, one on a line before the nearest key of its atom"""
    tree, known_lines = cKDTree(A.pos), {}

    def point(s, q, h):
        full, fh, start, end, keys = s["L"].arrays()
        D = np.linalg.norm(q[:, None] - full[keys][None], axis=2)
        D[(h @ fh[keys].T) < 0.5] = 1e9
        j = D.argmin(1)
        atoms, covered = np.full(len(full), -1), np.zeros(A.n, bool)
        for a, b in sorted(set(zip(start.tolist(), end.tolist()))):
            key = full[a:b].tobytes()
            if key not in known_lines:
                known_lines[key] = match(A, tree, full[a:b], fh[a:b])[0]
            atoms[a:b] = known_lines[key]
            cover(A, covered, atoms[keys[(keys >= a) & (keys < b)]])
        atom, on, _ = walk_labels(A, tree, q, h, covered)
        have = atoms[keys]
        for i in np.flatnonzero(on):
            x = int(atom[i])
            hit = np.flatnonzero(np.isin(have, [x] + A.pred[x] + A.succ[x]) & (D[i] < 1e9))
            if len(hit):
                j[i] = hit[D[i, hit].argmin()]
        return on.astype(float), j
    return point


# ------------------------------------------------------------------------------------------------ the frozen network
class Net:
    def __init__(self, run, dev="cuda"):
        self.dev = dev
        self.net = LN.LaneNet.from_checkpoint(BP.resolve(run + "/model.pt"), dev)[0].eval()
        self.head = self.net.road
        assert self.head.read is not None, "a road head that reads the tokens"
        self.d = dict(RR.LANE_OWN)

    @torch.no_grad()
    def frames(self, x):
        P = self.net.pyramid(x)
        maps, feat = self.head(P)
        raw = self.net.tokens(x, P=P, nms=False)[1]
        e = raw["e"].float().sigmoid()
        toks = dict(f=torch.cat([raw["tok"].float(), e[..., None], raw["flags"].float().sigmoid()], -1), pos=raw["pos"].float(), dirv=raw["dirv"].float(), e=e)
        return maps, feat, self.head.sampled(maps, feat), P["feat2"].float(), self.head.token_cache(raw), toks

    @torch.no_grad()
    def walks(self, got):
        """got = `frames` -> per frame its traces: the first pass, and the second pass on what the rules' join of the first leaves uncovered"""
        maps, feat, pm, f2, tok, toks = got
        d = self.d
        host = RR.host_maps(maps, *RR.entry_peaks(maps, d["seed"]))
        out = RR.run_tracker(self.head, maps, feat, RR.seeds(maps, d, host), d, pm, tok)
        graphs = [RR.join(t, d["radius"], d["loop"], d["part"], d["bridge"], d["stub"], RR.own_marks(t), d["marks"]) for t in out]
        more = [RR.cover_seeds(host[0][f], g, radius=d["covered"]) for f, g in enumerate(graphs)]
        if any(more):
            for f, second in enumerate(RR.run_tracker(self.head, maps, feat, more, d, pm, tok)):
                n = len(out[f])
                for t in second:
                    t["parent"] = None if t["parent"] is None else t["parent"] + n
                    t["rank"] += 1000
                out[f] += second
        return out

    @torch.no_grad()
    def decode(self, got, joiners=()):
        """got = `frames` -> per joiner (None: the rules of `LANE_OWN`) the graph of every frame: first pass, second pass on what it leaves uncovered"""
        maps, feat, pm, f2, tok, toks = got
        host = RR.host_maps(maps, *RR.entry_peaks(maps, self.d["seed"]))
        out, first = [], None
        for J in joiners:
            if J is None:
                out.append(RR.decode(self.head, maps, feat, self.d, pm=pm, host=host, tok=tok))
                continue
            if first is None:                                                   # the first pass is every pointer joiner's: a join reads the traces only
                first = RR.run_tracker(self.head, maps, feat, RR.seeds(maps, self.d, host), self.d, pm, tok)
            states = [J.new((pm[f : f + 1], f2[f : f + 1], {k: v[f : f + 1] for k, v in toks.items()})) for f in range(len(first))]
            graphs = [J.join(s, t) for s, t in zip(states, first)]
            more = [RR.cover_seeds(host[0][f], g, radius=self.d["covered"]) for f, g in enumerate(graphs)]
            if any(more):
                for f, second in enumerate(RR.run_tracker(self.head, maps, feat, more, self.d, pm, tok)):
                    if second:
                        n = len(first[f])
                        for t in second:
                            t["parent"] = None if t["parent"] is None else t["parent"] + n
                            t["rank"] += 1000
                        graphs[f] = J.join(states[f], first[f] + second)
            out.append(graphs)
        return out


def junctions_of(g):
    """the scorer's junction points of a delivered road graph"""
    return TH.gt_junctions(RS.chains(g)) if len(g["edges"]) else np.zeros((0, 2))


def score_frame(g, truth, A):
    """-> (junctions matched within 3 m, delivered, true, atoms within 1 m of the graph, atoms, graph nodes within 1 m of an atom, nodes)"""
    mine = junctions_of(g)
    hit = len(MS.match_1to1(mine, truth, 3.0)) if len(mine) and len(truth) else 0
    a = A.pos[(np.abs(A.pos) < 48).all(1)]
    p = g["pts"][(np.abs(g["pts"]) < 48).all(1)] if len(g["pts"]) else np.zeros((0, 2))
    r = int((cKDTree(p).query(a)[0] < 1.0).sum()) if len(p) and len(a) else 0
    q = int((cKDTree(a).query(p)[0] < 1.0).sum()) if len(p) and len(a) else 0
    return np.array([hit, len(mine), len(truth), r, len(a), q, len(p)])


def f1s(v):
    """the sums of `score_frame` -> (junction F1, length F1)"""
    rec, pre = v[3] / max(v[4], 1), v[5] / max(v[6], 1)
    return 2 * v[0] / max(v[1] + v[2], 1), 2 * rec * pre / max(rec + pre, 1e-9)


def told(v):
    j, length = f1s(v)
    return "junction F1 %.4f (P %.3f R %.3f), length F1 %.4f" % (j, v[0] / max(v[1], 1), v[0] / max(v[2], 1), length)


def junctions_agree(a, b):
    """two graphs per frame -> (junctions of the first matched in the second within 3 m, of the first, of the second)"""
    ja, jb = junctions_of(a), junctions_of(b)
    return np.array([len(MS.match_1to1(ja, jb, 3.0)) if len(ja) and len(jb) else 0, len(ja), len(jb)])


# ------------------------------------------------------------------------------------------------ train, choose, read
def train(run, out, minutes, other=None, before=None, share=0.0):
    """other: the folder of a pointer without tokens -> the one trained here reads the tokens, for STEPS steps, and the two are compared on held-out TRAIN frames.
    before: the folder of the pointer taught on sampled lines only -> the one trained here takes `share` of its examples from the network's own walks of the
    frames, and the old one is read beside it"""
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = Net(run)
    dev = net.dev
    data = RT.RoadData("train", truth=False)
    scene = np.load(os.path.join(BP.B123, "poses_train.npz"))["scene"]
    of = np.array([int(scene[data.td.rows[i]]) for i in range(len(data))])
    fit, held = np.flatnonzero(of % 5 != 0), np.flatnonzero(of % 5 == 0)
    cache = {}

    def atoms(i):
        if i not in cache:
            cache[i] = Atoms(*RT.truth_graph(data.tokens[i], "lane"))
        return cache[i]

    def loader(idx, bs):
        return torch.utils.data.DataLoader(torch.utils.data.Subset(data, idx), bs, num_workers=0)

    model, opt = None, None
    steps, seen, losses = 0, 0, []
    tally = np.zeros(5)                                                           # walked points: asked, of them "on", not asked, all, after a change of lanes
    span = 60 * minutes * (0.6 if before else 0.65)                              # the rest: the held-out cases, the choice, the order
    order = rng.permutation(fit).tolist()
    for batch in loader(order, 4):
        maps, feat, pm, f2, tok, toks = net.frames(batch["x"].float().to(dev))
        if model is None:
            model = Pointer(f2.shape[1], toks["f"].shape[-1] if other else 0).to(dev)
            peak = 1.5e-3
            if before:                                                          # it starts from the pointer of the sampled lines: walking leaves fewer steps
                model.load_state_dict(torch.load(os.path.join(before, "pointer.pt"), map_location=dev)["state"])
                peak = 8e-4
            opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0.01)
        seen += len(batch["i"])
        pool = []
        if before:
            traces = net.walks((maps, feat, pm, f2, tok, toks))
            for f, i in enumerate(batch["i"].tolist()):
                A = atoms(i)
                if A.n >= 8:
                    pool += [(c, f) for c in walked(A, traces[f], rng)]
            for c, _ in pool:
                tally += [(c["w"] > 0).sum(), (c["on"] & (c["w"] > 0)).sum(), (c["w"] == 0).sum(), len(c["on"]), c["foreign"]]
        for _ in range(5 if before else 4):
            ex, fr = [], []
            for f, i in enumerate(batch["i"].tolist()):
                A = atoms(i)
                if A.n < 8:
                    continue
                for _ in range(int(round(8 * (1 - (share if before else 0.0))))):
                    c = config(A, rng)
                    if c is not None:
                        ex.append(c)
                        fr.append(f)
            if pool:
                for k in rng.choice(len(pool), min(int(round(32 * share)), len(pool)), replace=False):
                    ex.append(pool[k][0])
                    fr.append(pool[k][1])
            if not ex:
                continue
            lr = peak * 0.5 * (1 + math.cos(math.pi * min(max((time.time() - t0) / span, steps / STEPS if other else 0.0), 1.0))) + 1e-5
            for g in opt.param_groups:
                g["lr"] = lr
            model.train()
            logits, pad = batch_forward(model, pm, f2, toks, ex, fr, dev)
            n = pad.shape[1]
            right, on, w = np.zeros((len(ex), n, 1 + K), bool), np.zeros((len(ex), n), bool), np.zeros((len(ex), n), np.float32)
            for m, e in enumerate(ex):
                ln = len(e["q"])
                right[m, :ln, 0], right[m, :ln, 1:], w[m, :ln], on[m, :ln] = ~e["on"], e["right"], e["w"], e["on"]
            right, w = torch.from_numpy(right).to(dev), torch.from_numpy(w).to(dev)
            w = w * right.any(-1) * pad
            lp = logits.log_softmax(-1).masked_fill(~right, -1e4)
            loss = -(torch.logsumexp(lp, -1) * w).sum() / w.sum().clamp_min(1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            steps += 1
            losses.append(loss.item())
            if steps % 200 == 0:
                print("step %d, %d frames, loss %.4f (last 200), lr %.1e, %.0f s, GPU peak %.2f GB"
                      % (steps, seen, np.mean(losses[-200:]), lr, time.time() - t0, torch.cuda.max_memory_reserved() / 2**30), flush=True)
        if time.time() - t0 > span or (other and steps >= STEPS):
            break
    torch.save(dict(state=model.state_dict(), c2=model.c2, ct=model.ct), os.path.join(out, "pointer.pt"))
    model.eval()
    print("trained: %d steps, %d TRAIN frames, %.0f s" % (steps, seen, time.time() - t0), flush=True)
    if before:
        print("  walked points seen: %d, share %.2f of the examples; of the points asked %.3f are on a line before, %.3f are told \"go on\" after a change of "
              "lanes; %.3f are not asked (1.5 - 3 m from every lane)" % (tally[3], share, tally[1] / max(tally[0], 1), tally[4] / max(tally[0], 1), tally[2] / max(tally[3], 1)))

    # the cases on held-out scenes
    hold = np.random.default_rng(1).permutation(held).tolist()
    er = np.random.default_rng(2)
    hits, total = {}, {}
    for batch in loader(hold[:160], 4):
        maps, feat, pm, f2, tok, toks = net.frames(batch["x"].float().to(dev))
        ex, fr = [], []
        for f, i in enumerate(batch["i"].tolist()):
            A = atoms(i)
            if A.n < 8:
                continue
            for _ in range(8):
                c = config(A, er)
                if c is not None:
                    ex.append(c)
                    fr.append(f)
        if not ex:
            continue
        with torch.no_grad():
            p_on = 1 - batch_forward(model, pm, f2, toks, ex, fr, dev)[0].softmax(-1)[..., 0].cpu().numpy()
        for m, e in enumerate(ex):
            said = (p_on[m, : len(e["q"])] > 0.5) & e["mask"].any(1)
            for name, at in cases(e).items():
                hits[name] = hits.get(name, 0) + int((said[at] == e["on"][at]).sum())
                total[name] = total.get(name, 0) + int(at.sum())
    for name in hits:
        print("  held-out %-9s right %.4f of %d points" % (name, hits[name] / max(total[name], 1), total[name]), flush=True)

    if other:                                                                   # with the tokens against without, on the same walked held-out frames
        old = torch.load(os.path.join(other, "pointer.pt"), map_location=dev)
        without = Pointer(old["c2"]).to(dev).eval()
        without.load_state_dict(old["state"])
        with open(os.path.join(other, "chosen.json")) as f:
            was = json.load(f)
        sets = [(0.5, 3), (0.7, 2), (0.7, 3), (0.85, 3)]
        joiners = [None, Joiner(learned(without, dev), was["tau"], was["run"])] + [Joiner(learned(model, dev), tau, r) for tau, r in sets]
        names = ["the rules (LANE_OWN)", "without tokens, tau %.2f run %d" % (was["tau"], was["run"])] + ["with tokens, tau %.2f run %d" % s for s in sets]
        sums = np.zeros((len(joiners), 7), int)
        for batch in loader(hold[160:288], 4):
            got = net.frames(batch["x"].float().to(dev))
            graphs = net.decode(got, joiners)
            for f, i in enumerate(batch["i"].tolist()):
                truth, A = TH.train_truth(data.tokens[i]), atoms(i)
                for k in range(len(joiners)):
                    sums[k] += score_frame(graphs[k][f], truth, A)
        print("walked held-out frames 128")
        for name, v in zip(names, sums):
            print("  %-38s %s" % (name, told(v)))
        print("done in %.0f s, GPU peak %.2f GB" % (time.time() - t0, torch.cuda.max_memory_reserved() / 2**30), flush=True)
        return

    # the choice of threshold and run length on walked held-out frames, beside the rules on the same frames; with the stub cut put back as an ablation
    point = learned(model, dev)
    joiners = [None] + [Joiner(point, tau, r) for tau, r in SETTINGS] + [Joiner(point, tau, r, stub) for tau, r, stub in ABLATION]
    names = ["the rules (LANE_OWN)"] + ["pointer tau %.2f run %d" % s for s in SETTINGS] + ["pointer tau %.2f run %d + stub cut %.0f m" % s for s in ABLATION]
    if before:
        old = torch.load(os.path.join(before, "pointer.pt"), map_location=dev)
        sampled = Pointer(old["c2"]).to(dev).eval()
        sampled.load_state_dict(old["state"])
        with open(os.path.join(before, "chosen.json")) as f:
            was = json.load(f)
        joiners.append(Joiner(learned(sampled, dev), was["tau"], was["run"]))
        names.append("sampled lines only, tau %.2f run %d" % (was["tau"], was["run"]))
    sums = np.zeros((len(joiners), 7), int)
    scored = 0
    for batch in loader(hold[160 : 288 if before else 400], 4):
        got = net.frames(batch["x"].float().to(dev))
        graphs = net.decode(got, joiners)
        for f, i in enumerate(batch["i"].tolist()):
            truth, A = TH.train_truth(data.tokens[i]), atoms(i)
            for k in range(len(joiners)):
                sums[k] += score_frame(graphs[k][f], truth, A)
            scored += 1
        if not before and time.time() - t0 > 60 * minutes * 0.93:
            break
    print("walked held-out frames %d" % scored)
    for name, v in zip(names, sums):
        print("  %-38s %s" % (name, told(v)))
    rules = f1s(sums[0])
    plain = sums[1 : 1 + len(SETTINGS)]
    ok = [k for k, v in enumerate(plain) if f1s(v)[1] >= rules[1] - 0.01]
    pick = max(ok or range(len(SETTINGS)), key=lambda k: sum(f1s(plain[k])))
    tau, r = SETTINGS[pick]
    print("chosen on held-out TRAIN: tau %.2f, run %d%s" % (tau, r, "" if ok else " (NO setting within 0.01 of the rules' length F1)"), flush=True)
    with open(os.path.join(out, "chosen.json"), "w") as f:
        json.dump(dict(tau=tau, run=r), f)

    # the order of the lines: the same frames with the seeds taken in a shuffled order, for the pointer and for the rules
    J = Joiner(point, tau, r)
    plain_seeds = RR.seeds

    def shuffled_seeds(maps, d=RR.DECODE, host=None):
        rng = np.random.default_rng(3)
        return [[s[i] for i in rng.permutation(len(s))] for s in plain_seeds(maps, d, host)]

    agree, base, other = np.zeros((2, 3), int), np.zeros((2, 7), int), np.zeros((2, 7), int)
    for batch in loader(hold[160:224], 4):
        got = net.frames(batch["x"].float().to(dev))
        a = net.decode(got, [None, J])
        RR.seeds = shuffled_seeds
        b = net.decode(got, [None, J])
        RR.seeds = plain_seeds
        for f, i in enumerate(batch["i"].tolist()):
            truth, A = TH.train_truth(data.tokens[i]), atoms(i)
            for k in range(2):
                agree[k] += junctions_agree(a[k][f], b[k][f])
                base[k] += score_frame(a[k][f], truth, A)
                other[k] += score_frame(b[k][f], truth, A)
    for k, name in enumerate(("the rules", "the pointer")):
        print("seed order shuffled, %-11s: %.3f of the junctions agree (%d against %d); junction F1 %.4f -> %.4f, length F1 %.4f -> %.4f"
              % (name, 2 * agree[k, 0] / max(agree[k, 1] + agree[k, 2], 1), agree[k, 1], agree[k, 2], f1s(base[k])[0], f1s(other[k])[0], f1s(base[k])[1], f1s(other[k])[1]))
    print("done in %.0f s, GPU peak %.2f GB" % (time.time() - t0, torch.cuda.max_memory_reserved() / 2**30), flush=True)

def read(run, out):
    dev = "cuda"
    net = Net(run, dev)
    saved = torch.load(os.path.join(out, "pointer.pt"), map_location=dev)
    model = Pointer(saved["c2"], saved.get("ct", 0)).to(dev).eval()
    model.load_state_dict(saved["state"])
    with open(os.path.join(out, "chosen.json")) as f:
        chosen = json.load(f)
    J = Joiner(learned(model, dev), chosen["tau"], chosen["run"])
    with open(os.path.join(BP.resolve(run), "tracer_own", "road_val.pkl"), "rb") as f:
        rules = pickle.load(f)
    val = RT.RoadData("val", truth=False)
    graphs, live, t0 = {}, {}, time.time()
    for batch in torch.utils.data.DataLoader(val, 4, num_workers=0):
        got = net.frames(batch["x"].float().to(dev))
        same_walks, new = net.decode(got, [None, J])                  # the rules on the very walks the pointer joins (the stored graphs are walked at another batch)
        for f, i in enumerate(batch["i"].tolist()):
            graphs[val.tokens[i]], live[val.tokens[i]] = new[f], same_walks[f]
    differ = sum(abs(len(g["pts"]) - len(rules[t]["pts"])) > 0.02 * len(rules[t]["pts"]) + 4 for t, g in live.items())
    print("VAL: %d frames, %.0f s, GPU peak %.2f GB | tau %.2f run %d | frames whose live rules graph differs from the stored one by over 2 %% of its nodes: %d"
          % (len(graphs), time.time() - t0, torch.cuda.max_memory_reserved() / 2**30, chosen["tau"], chosen["run"], differ))
    with open(os.path.join(out, "road_val_pointer.pkl"), "wb") as f:
        pickle.dump(graphs, f)
    frames = AD.frames_of("val", AD.gt_splits(BP.resolve(run)))
    score = lambda gs: RS.score({fr.token: RS.chains(gs[fr.token]) for fr in frames}, frames)  # noqa: E731
    reads = {"the rules": score(live), "the pointer": score(graphs), "the rules, stored": score(rules)}
    for name, (num, _) in reads.items():
        print("%-18s topo F1 %.4f  junction F1 %.4f (P %.3f R %.3f)  F1@1.0 %.4f  lanes %.4f  dup %.4f"
              % (name, num["topo_F1"], num["junction_F1"], num["junction_P"], num["junction_R"], num["F1@1.0"], num["lanes_found"], num["dup_frac"]))
    a, b = reads["the pointer"], reads["the rules"]
    jd, td = RS.junction_delta(a[1], b[1], frames), QE.paired(a[1], b[1], frames)["topo_F1"]
    print("the pointer minus the rules on the same walks: junction %+.4f (%+.4f .. %+.4f), topo %+.4f (%+.4f .. %+.4f)"
          % (jd["diff"], jd["lo"], jd["hi"], td["diff"], td["lo"], td["hi"]))


def ceiling(run, out):
    """VAL, a ceiling and no choice: the rules, the pointer of `out` and the ground truth's answers (`walk_oracle`) on the same walks"""
    dev = "cuda"
    net = Net(run, dev)
    d = net.d
    saved = torch.load(os.path.join(out, "pointer.pt"), map_location=dev)
    model = Pointer(saved["c2"], saved.get("ct", 0)).to(dev).eval()
    model.load_state_dict(saved["state"])
    with open(os.path.join(out, "chosen.json")) as f:
        chosen = json.load(f)
    J = Joiner(learned(model, dev), chosen["tau"], chosen["run"])
    val = RT.RoadData("val", truth=False)
    graphs, t0 = {n: {} for n in ("the rules", "the pointer", "the oracle")}, time.time()
    for batch in torch.utils.data.DataLoader(val, 4, num_workers=0):
        got = net.frames(batch["x"].float().to(dev))
        maps, feat, pm, _, tok, _ = got
        rules, pointer = net.decode(got, [None, J])
        host = RR.host_maps(maps, *RR.entry_peaks(maps, d["seed"]))
        first = RR.run_tracker(net.head, maps, feat, RR.seeds(maps, d, host), d, pm, tok)
        tokens = [val.tokens[i] for i in batch["i"].tolist()]
        oj = [Joiner(walk_oracle(Atoms(*RT.truth_graph(t, "lane"))), 0.5, 3) for t in tokens]
        states = [o.new() for o in oj]
        out_ = [o.join(s, t) for o, s, t in zip(oj, states, first)]
        more = [RR.cover_seeds(host[0][f], g, radius=d["covered"]) for f, g in enumerate(out_)]
        if any(more):
            for f, second in enumerate(RR.run_tracker(net.head, maps, feat, more, d, pm, tok)):
                if second:
                    n = len(first[f])
                    for t in second:
                        t["parent"] = None if t["parent"] is None else t["parent"] + n
                        t["rank"] += 1000
                    out_[f] = oj[f].join(states[f], first[f] + second)
        for f, t in enumerate(tokens):
            graphs["the rules"][t], graphs["the pointer"][t], graphs["the oracle"][t] = rules[f], pointer[f], out_[f]
    print("VAL: %d frames, %.0f s, GPU peak %.2f GB" % (len(graphs["the rules"]), time.time() - t0, torch.cuda.max_memory_reserved() / 2**30), flush=True)
    frames = AD.frames_of("val", AD.gt_splits(BP.resolve(run)))
    reads = {n: RS.score({fr.token: RS.chains(g[fr.token]) for fr in frames}, frames) for n, g in graphs.items()}
    for name, (num, _) in reads.items():
        print("%-12s topo F1 %.4f  junction F1 %.4f (P %.3f R %.3f)  lanes %.4f  dup %.4f"
              % (name, num["topo_F1"], num["junction_F1"], num["junction_P"], num["junction_R"], num["lanes_found"], num["dup_frac"]))
    for name in ("the pointer", "the oracle"):
        jd, td = RS.junction_delta(reads[name][1], reads["the rules"][1], frames), QE.paired(reads[name][1], reads["the rules"][1], frames)["topo_F1"]
        print("%s minus the rules: junction %+.4f (%+.4f .. %+.4f), topo %+.4f (%+.4f .. %+.4f)"
              % (name, jd["diff"], jd["lo"], jd["hi"], td["diff"], td["lo"], td["hi"]))


# ------------------------------------------------------------------------------------------------ self-test
def selftest():
    line = lambda a, b: np.linspace(a, b, int(np.linalg.norm(np.subtract(b, a))) + 1)  # noqa: E731
    main = line((0, -30), (0, 30))
    def graph(roads, conn):
        return Atoms(roads, None, {(a, b): roads[b][:1] for a, b in conn})

    def trace(pts, rank):
        x = RT.resample(np.asarray(pts, float), 3.0)
        return dict(pts=list(x), parent=None, fork=0, rank=rank)

    def junctions(g):
        out, into = (np.bincount(g["edges"][:, k], minlength=len(g["pts"])) for k in (0, 1))
        return g["pts"][out >= 2], g["pts"][into >= 2]

    cases_ = dict(
        fork=([line((0, -30), (0, 0)), line((0, 0), (0, 30)), line((0, 0), (20, 20))], [(0, 1), (0, 2)], [[0, 1], [0, 2]], (1, 0)),
        merge=([line((0, -30), (0, 0)), line((0, 0), (0, 30)), line((20, -20), (0, 0))], [(0, 1), (2, 1)], [[0, 1], [2, 1]], (0, 1)),
        parallel=([main, main + (3.0, 0.0)], [], [[0], [1]], (0, 0)),
        crossing=([main, line((-30, 0), (30, 0))], [], [[0], [1]], (0, 0)),
    )
    for name, (roads, conn, ways, want) in cases_.items():
        A = graph(roads, conn)
        traces = [np.concatenate([roads[r] if k == 0 else roads[r][1:] for k, r in enumerate(w)]) for w in ways]
        for order in ((0, 1), (1, 0)):
            J = Joiner(oracle(A), 0.5, 2)
            g = J.join(J.new(), [trace(traces[i], k) for k, i in enumerate(order)])
            fork, merge = junctions(g)
            assert (len(fork), len(merge)) == want, (name, order, len(fork), len(merge))
            for p in np.concatenate([fork, merge]):
                assert np.linalg.norm(p) < 2.5, (name, order, p)
            J = Joiner(walk_oracle(A), 0.5, 2)                                   # the oracle of the walked lines' labels, on the same traces
            g = J.join(J.new(), [trace(traces[i], k) for k, i in enumerate(order)])
            fork, merge = junctions(g)
            assert (len(fork), len(merge)) == want, ("walk oracle", name, order, len(fork), len(merge))
        rng = np.random.default_rng(0)
        if name in ("parallel", "crossing"):                                   # the labels: the neighbour and the crossing lane are never "on"
            L, a0 = Lines(), some_path_all(A, 0)
            q, h, a = line_of(A, a0, rng, 0.0)
            L.add(q, h, np.ones(len(q), bool))
            covered = np.zeros(A.n, bool)
            covered[a] = True
            q2, h2, a2 = line_of(A, some_path_all(A, A.n - 1), rng, 0.0)
            assert covered[a2].sum() == 0, name
        for _ in range(50):
            c = config(A, rng)
            assert c is None or (c["right"].any(1) | ~c["on"]).mean() > 0.9, (name, "a covered point without a right candidate")
        print("selftest %-8s ok" % name)
    roads = [line((0, -30), (0, 0)), line((0, 0), (0, 30)), line((20, -20), (0, 0)), line((0, -30), (0, 30)) + (3.0, 0.0)]
    A = Atoms(roads, None, {(0, 1): roads[1][:1], (2, 1): roads[1][:1]})
    tree, covered = cKDTree(A.pos), np.zeros(A.n, bool)
    ql = lambda x: (RT.resample(np.asarray(x, float), 1.0), RT.heading(RT.resample(np.asarray(x, float), 1.0)))  # noqa: E731
    q, h = ql(np.concatenate([roads[0], roads[1][1:]]))
    atom, on, known = walk_labels(A, tree, q, h, covered)
    assert (atom >= 0).all() and not on.any() and known.all(), "the first line goes on"
    covered[atom] = True
    q, h = ql(np.concatenate([roads[2], roads[1][1:]]))
    atom, on, known = walk_labels(A, tree, q, h, covered)
    k = int(np.argmin(np.linalg.norm(q, axis=1)))
    assert not on[: k - 2].any() and on[k + 2 :].all(), "a walk that merges is on the line from the junction"
    q, h = ql([(3, -30), (3, -10), (0, -2), (0, 30)])                           # walks the neighbour, then changes onto the covered lane: no junction there
    atom, on, known = walk_labels(A, tree, q, h, covered)
    assert not on[q[:, 1] > 2].any() and (np.abs(q[q[:, 1] > 2, 0]) < 0.1).all() and covered[atom[q[:, 1] > 2]].all(), "a change of lanes is no tie"
    q, h = ql([(-9, -30), (-9, 30)])
    assert (walk_labels(A, tree, q, h, covered)[0] == -1).all(), "off every lane"
    traces = [dict(pts=list(RT.resample(np.concatenate([roads[0], roads[1][1:]]), 3.0)), rank=0),
              dict(pts=list(RT.resample(np.concatenate([roads[2], roads[1][1:]]), 3.0)), rank=1)]
    ex = walked(A, traces, np.random.default_rng(0))
    assert len(ex) == 1 and ex[0]["on"].any() and not ex[0]["on"].all() and (ex[0]["right"].any(1) | ~ex[0]["on"]).mean() > 0.9
    print("selftest walks    ok")
    m = Pointer(8)
    q, k = torch.randn(2, 5, PM + 32), torch.randn(2, 5, K, PM + 32)
    mask = torch.zeros(2, 5, K, dtype=torch.bool)
    mask[0, :, :3] = True
    logits = m(q, k, torch.randn(2, 5, K, REL), mask)
    assert logits.shape == (2, 5, 1 + K) and torch.isfinite(logits).all() and float(logits.softmax(-1)[1, :, 0].min()) > 0.999, "no candidate: go on"
    pm, f2 = torch.zeros(1, PM, 100, 100), torch.zeros(1, 8, 100, 100)
    pm[:, 4] = 1.0                                                              # travel towards +x
    v = raw_at(pm, f2, torch.zeros(1, 2, 2), torch.tensor([[0.0, math.pi / 2]]))
    assert float(v[0, 0, 4]) == 1.0 and float(v[0, 1, 4 + 3 * RD.BINS // 4]) > 0.99, "the direction bins are turned into the point's frame"
    m = Pointer(8, 5)
    toks = dict(f=torch.randn(1, 20, 5), pos=torch.zeros(1, 20, 2), dirv=torch.tensor([1.0, 0.0]).expand(1, 20, 2), e=torch.cat([torch.ones(1, 1), torch.zeros(1, 19)], 1))
    need = torch.zeros(1, 3, dtype=torch.bool)
    need[0, 1] = True
    x, ok = tokens_near(toks, need, torch.tensor([[[0.0, 0.0], [3.0, 0.0], [0.0, 0.0]]]), torch.full((1, 3), math.pi / 2))
    assert x.shape == (1, NT, 10) and ok.sum() == 1 and abs(float(x[0, 0, 5 + 1]) - 1.0) < 1e-5 and abs(float(x[0, 0, 5 + 3]) + 1.0) < 1e-5, "a token in the point's frame"
    assert m.read_tokens(x, ok).shape == (1, 32)
    print("pointer selftest ok")


def some_path_all(A, atom):
    """the whole way through `atom` of a graph without forks (the self-test)"""
    while A.pred[atom]:
        atom = A.pred[atom][0]
    ids = [atom]
    while A.succ[ids[-1]]:
        ids.append(A.succ[ids[-1]][0])
    return np.array(ids)


def main(argv):
    what = argv[0]
    if what == "selftest":
        selftest()
    elif what == "ceiling":
        ceiling(argv[1], BP.resolve(argv[2]))
    elif what == "walks":
        train(argv[1], BP.resolve(argv[2]), float(argv[3]), before=BP.resolve(argv[4]), share=float(argv[5]))
    elif what == "train":
        train(argv[1], BP.resolve(argv[2]), float(argv[3]), *[BP.resolve(a) for a in argv[4:5]])
    else:
        assert what == "read", argv
        read(argv[1], BP.resolve(argv[2]))


if __name__ == "__main__":
    main(sys.argv[1:])
