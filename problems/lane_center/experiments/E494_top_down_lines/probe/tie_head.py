"""Cheap test of a LEARNED tie decision for the top-down path's lines (E494; diagnostic, no record).

The lines' join ties one line to another by its cover radius; keeping a tie only where the lane head flags a fork or a merge is a rule (`probe/ties.py`). Here a
small head decides the tie instead: per tie the geometry of its arms, the node tokens around it, the road head's ON and FORK maps and the pyramid's feat2 at it.
Its labels are the ground truth junctions on TRAIN frames walked by the same read-out; features, size, epochs and threshold are chosen on held-out TRAIN scenes
(every fifth), VAL is only measured. The bar: it beats the flag rule on VAL, topology F1 not more than 0.010 below the stored lines.

    python3 -m research py lane_center <this> walk <run> <stored VAL graphs> <out dir> <minutes> [marks]   GPU: the VAL ties of the stored graphs, then TRAIN
                                                                                                        frames walked and their ties until the minutes are up
    python3 -m research py lane_center <this> fit <run> <stored VAL graphs> <out dir>                    CPU: the heads, the choice, the scores on VAL

The walks are the lines of the tokens read; with `marks`, the tracer's own graph with the node head's marks (`road_readout.LANE_MARKS`), whose stored VAL graphs
are a run's `tracer_marks/road_val.pkl`."""
import importlib.util
import os
import pickle
import sys
import time

import numpy as np
import torch
from torch import nn

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import qgraph_eval as QE
from lane_center.evaluation import road_eval as RE
from lane_center.evaluation import road_score as RS
from lane_center.evaluation.lane_task import measures as MS
from lane_center.evaluation.lane_task.geometry import LaneGraph
from lane_center.net.model import lane_net as LN
from lane_center.net.model import qthin as QTH
from lane_center.net.model import road as RD
from lane_center.net.model import road_readout as RR
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import qtargets as QT
from lane_center.net.prep import road_targets as RT
from lane_center.training import bflc_paths as BP

_here = os.path.dirname(os.path.abspath(__file__))


def _load(name, *path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, *path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jc = _load("jc", "..", "..", "E490_open_end_layer", "diagnostic", "junction_causes4.py")
TIES = _load("ties", "ties.py")
ALONG, REACH, BS = (2.0, 4.0, 6.0, 8.0, 12.0, 16.0), 40.0, 4
VARIANTS = dict(G=("g",), GM=("g", "m"), GMP=("g", "m", "p"))


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def along(xy, s):
    """the points of the polyline xy at the arc lengths s (held at its end) -> (points, its length)"""
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    s = np.minimum(np.asarray(s, float), d[-1])
    return np.stack([np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])], -1), float(d[-1])


def ties_of(g):
    """the ties of a road graph: per node with two or more outgoing (kind 1, a fork) or incoming (kind 0, a merge) edges its arms (that side) and its trunk (the
    other), each as node ids from the tie on"""
    pts = g["pts"]
    succ, pred = [[] for _ in range(len(pts))], [[] for _ in range(len(pts))]
    for i, j in np.asarray(g["edges"], int):
        succ[i].append(int(j))
        pred[j].append(int(i))

    def follow(j, first, adj):
        ids, length = [j, first], np.linalg.norm(pts[first] - pts[j])
        while len(adj[ids[-1]]) == 1 and length < REACH and len(ids) < 200:
            length += np.linalg.norm(pts[adj[ids[-1]][0]] - pts[ids[-1]])
            ids.append(adj[ids[-1]][0])
        return ids

    out = []
    for j in range(len(pts)):
        for kind, side, other in ((1, succ, pred), (0, pred, succ)):
            if len(side[j]) >= 2:
                arms = [follow(j, a, side) for a in side[j]]
                trunk = follow(j, other[j][0], other) if other[j] else [j]
                out.append(dict(j=j, kind=kind, arms=arms, trunk=trunk, ends=[len(side[a[-1]]) >= 2 or len(other[a[-1]]) >= 2 for a in arms]))
    return out


def features(g, tie, t):
    """one tie in its own frame (x from the trunk into the arms, y to the left) -> (the vector of geometry and tokens, the 8 points the maps are read at, the
    node's position, does the flag rule keep it); t: the frame's tokens (pos, e_p, flags_p, valid)"""
    pts = g["pts"]
    o = pts[tie["j"]]
    arms, trunk = [pts[a] for a in tie["arms"]], pts[tie["trunk"]]
    if len(tie["trunk"]) > 1:
        x = unit(o - along(trunk, 4.0)[0])
    else:
        x = -unit(sum(unit(along(a, 4.0)[0] - o) for a in arms))
    y = np.array([-x[1], x[0]])
    local = lambda p: np.stack([(p - o) @ x, (p - o) @ y], -1)  # noqa: E731
    order = np.argsort([local(along(a, 8.0)[0])[1] for a in arms])[::-1]                # left first
    vec = [tie["kind"], len(arms) - 2, np.linalg.norm(o) / 50, float(len(tie["trunk"]) > 1)]
    two = []
    for k in (order[0], order[-1]):
        p, length = along(arms[k], ALONG)
        loc = local(p)
        vec += list(loc[:, 0] / 16) + list(loc[:, 1] / 4) + [min(length, REACH) / REACH, float(tie["ends"][k])]
        two.append(p)
    a, b = two
    vec += list(np.linalg.norm(a - b, axis=1)[[1, 3, 4, 5]] / 4)                         # apart at 4, 8, 12, 16 m
    vec += [float(np.arccos(np.clip(unit(a[3] - a[1]) @ unit(b[3] - b[1]), -1, 1)))]
    t8, t_len = along(trunk, 8.0)
    vec += [local(t8)[0] / 16, local(t8)[1] / 4, min(t_len, REACH) / REACH]
    ok = t["valid"] & (t["e_p"] >= 0.5)
    pos, flags, e = t["pos"][ok], t["flags_p"][ok], t["e_p"][ok]
    near = lambda p, r: np.linalg.norm(pos - p, axis=1) <= r  # noqa: E731
    for r in (3.0, 6.0):
        k = near(o, r)
        vec += list(flags[k].max(0) if k.any() else np.zeros(flags.shape[1])) + [k.sum() / 4, e[k].max() if k.any() else 0.0]
    t6 = along(trunk, 6.0)[0]
    for p in (a[2], b[2], t6):
        k = near(p, 3.0)
        vec += [flags[k, QTH.SPLIT].max() if k.any() else 0.0, flags[k, QTH.MERGE].max() if k.any() else 0.0, k.sum() / 4]
    k = near(o, 3.0)
    flag = bool(k.any() and flags[k, QTH.SPLIT if tie["kind"] else QTH.MERGE].max() >= TIES.FLAG)
    at = np.stack([o, a[2], b[2], t6, o + (2, 0), o - (2, 0), o + (0, 2), o - (0, 2)])
    return np.asarray(vec, np.float32), at, o, flag


def gt_junctions(gt):
    """the scorer's junction points of a ground truth dict(pts, edges)"""
    with QT.lattice(AD.LATTICE):
        x, e = LaneGraph.of(gt).point_graph(QE.CFG.topo.get("ds", 1.0))
    return x[jc.junction_ids(x, e, QE.CFG.box)]


def train_truth(token):
    """the junction points of a TRAIN frame: the truth the lane tracer learns, in the scorer's form"""
    roads, _, curves = RT.truth_graph(token, "lane")
    with QT.lattice(AD.LATTICE):
        raw = QE.to_raw(RS.chains(RE.graph_of(roads, curves)))
    return gt_junctions(raw)


class Store:
    KEYS = ("g", "m", "p", "xy", "j", "kind", "flag", "fr")

    def __init__(self):
        self.ties = {k: [] for k in self.KEYS}
        self.token, self.scene, self.gt, self.gt_fr = [], [], [], []

    def frame(self, token, scene, gt):
        self.token.append(token)
        self.scene.append(scene)
        self.gt.extend(gt)
        self.gt_fr.extend([len(self.token) - 1] * len(gt))

    def save(self, path):
        out = {k: np.array(v) for k, v in self.ties.items()}
        out.update(token=np.array(self.token), scene=np.array(self.scene), gt=np.array(self.gt, float).reshape(-1, 2), gt_fr=np.array(self.gt_fr, int))
        np.savez(path, **out)


def walk(run, stored, out, minutes, mode="lines"):
    assert mode in ("lines", "marks"), mode
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    dev = "cuda"
    net = LN.LaneNet.from_checkpoint(BP.resolve(run + "/model.pt"), dev)[0].eval()
    head = net.road
    assert head.read is not None, "a road head that reads the tokens"
    if mode == "lines":                                                     # E494's line read-out: its code is the experiment's (tag lane_center/E494), not main's
        from lane_center.net.model import line_readout as LNR
        settings = dict(LNR.LINES, rewalk=True, second_from="forward", join_radius=1.5)     # the tokens read
        thr = LNR.BASES[settings["base"]]["marks"]["thr"]

    def frames(data, idx, graphs):
        """per batch of `idx`: per frame (its index, its graph: the stored one or walked now, its ties with their vectors)"""
        for batch in torch.utils.data.DataLoader(torch.utils.data.Subset(data, idx), BS, num_workers=0):
            x = batch["x"].float().to(dev)
            with torch.no_grad():
                P = net.pyramid(x)
                maps, feat = head(P)
                raw = net.tokens(x, P=P, nms=False)[1]
                tn = LLD.host_tokens(net.mark_tokens(x, P, net.thinned(raw)))
                pm = head.sampled(maps, feat)
                if graphs is not None:
                    got = [graphs[data.tokens[i]] for i in batch["i"].tolist()]
                elif mode == "marks":
                    got = net.roads(x, RR.LANE_MARKS, P=P)
                else:
                    marks = [RR.token_marks(tn["pos"][f], tn["dirv"][f], tn["e_p"][f], tn["flags_p"][f], tn["valid"][f], thr) for f in range(len(x))]
                    got = LNR.decode(head, maps, feat, raw, settings, marks, pm=pm)[0]
            tied = [ties_of(g) for g in got]
            vecs = [[features(g, t, {k: tn[k][f] for k in ("pos", "e_p", "flags_p", "valid")}) for t in tied[f]] for f, g in enumerate(got)]
            n = max(1, max(len(t) for t in tied))
            at, node = np.zeros((len(x), n, 8, 2)), np.zeros((len(x), n, 2))
            for f, v in enumerate(vecs):
                for i, (_, pts8, o, _) in enumerate(v):
                    at[f, i], node[f, i] = pts8, o
            with torch.no_grad():
                m = RD.sample(pm[:, [0, 3]].float(), torch.from_numpy(at).float().to(dev)).cpu().numpy()      # ON, FORK
                p = RD.sample(P["feat2"].float(), torch.from_numpy(node).float().to(dev)).cpu().numpy()
            for f, i in enumerate(batch["i"].tolist()):
                yield i, tied[f], vecs[f], m[f], p[f]

    def put(store, tied, vecs, m, p):
        for k, (t, (g, _, o, flag)) in enumerate(zip(tied, vecs)):
            row = dict(g=g, m=np.concatenate([m[k, :4].reshape(-1), [m[k, [0, 4, 5, 6, 7], 1].max()]]).astype(np.float32), p=p[k].astype(np.float32), xy=o,
                       j=t["j"], kind=t["kind"], flag=flag, fr=len(store.token) - 1)
            for key in Store.KEYS:
                store.ties[key].append(row[key])

    with open(BP.resolve(stored), "rb") as f:
        graphs = pickle.load(f)
    val = RT.RoadData("val", truth=False)
    gts = {fr.token: gt_junctions({"pts": fr.gt["pts"], "edges": fr.gt.get("edges")}) for fr in AD.frames_of("val", AD.gt_splits(BP.resolve(run)))}
    store, same, total = Store(), 0, 0
    for i, tied, vecs, m, p in frames(val, list(range(len(val))), graphs):
        token = val.tokens[i]
        store.frame(token, -1, gts[token])
        put(store, tied, vecs, m, p)
        if len(store.token) <= 100:                                             # is the TRAIN frames' truth the scorer's? checked where both are
            mine = train_truth(token)
            same += len(MS.match_1to1(mine, gts[token], 1.0)) if len(mine) and len(gts[token]) else 0
            total += max(len(mine), len(gts[token]))
    store.save(os.path.join(out, "val.npz"))
    print("VAL: %d frames, %d ties (%.0f s); TRAIN truth against the scorer's on 100 VAL frames: %d of %d junctions within 1 m"
          % (len(store.token), len(store.ties["j"]), time.time() - t0, same, total), flush=True)

    data = RT.RoadData("train", truth=False)
    scene = np.load(os.path.join(BP.B123, "poses_train.npz"))["scene"]
    idx = np.random.default_rng(0).permutation(len(data)).tolist()
    store, path = Store(), os.path.join(out, "train.npz")
    for i, tied, vecs, m, p in frames(data, idx, None):
        store.frame(data.tokens[i], int(scene[data.td.rows[i]]), train_truth(data.tokens[i]))
        put(store, tied, vecs, m, p)
        if len(store.token) % 200 == 0:
            store.save(path)
            print("TRAIN: %d frames, %d ties (%.0f s)" % (len(store.token), len(store.ties["j"]), time.time() - t0), flush=True)
        if time.time() - t0 > 60 * minutes:
            break
    store.save(path)
    print("TRAIN done: %d frames, %d scenes, %d ties (%.0f s), GPU peak %.2f GB" % (len(store.token), len(set(store.scene)), len(store.ties["j"]), time.time() - t0,
                                                                                    torch.cuda.max_memory_reserved() / 2**30))


class Ties:
    def __init__(self, path):
        d = np.load(path)
        for k in d.files:
            setattr(self, k, d[k])
        self.at = [np.flatnonzero(self.fr == f) for f in range(len(self.token))]
        self.truth = [self.gt[self.gt_fr == f] for f in range(len(self.token))]
        u0, u1, v0, v1 = QE.CFG.box
        self.inbox = (self.xy[:, 0] >= u0) & (self.xy[:, 0] <= u1) & (self.xy[:, 1] >= v0) & (self.xy[:, 1] <= v1)
        self.y = np.array([len(self.truth[f]) > 0 and np.linalg.norm(self.truth[f] - o, axis=1).min() <= 3.0 for f, o in zip(self.fr, self.xy)], np.float32)

    def x(self, parts):
        return np.concatenate([getattr(self, k) for k in parts], 1).astype(np.float32)

    def surrogate(self, keep, frames):
        """the junction F1 the kept ties would read over `frames` (1-to-1 within 3 m, as the scorer counts junctions; a tie is a junction)"""
        hit = kept = true = 0
        for f in frames:
            i = self.at[f][keep[self.at[f]] & self.inbox[self.at[f]]] if len(self.at[f]) else self.at[f]
            hit += len(MS.match_1to1(self.xy[i], self.truth[f], 3.0)) if len(i) and len(self.truth[f]) else 0
            kept += len(i)
            true += len(self.truth[f])
        return 2 * hit / max(kept + true, 1)


def auc(p, y):
    order = np.argsort(p, kind="stable")
    rank = np.empty(len(p))
    rank[order] = np.arange(1, len(p) + 1)
    n1 = int(y.sum())
    return (rank[y > 0.5].sum() - n1 * (n1 + 1) / 2) / max(n1 * (len(y) - n1), 1)


def train(tr, parts, hidden, fit, held, held_frames):
    """-> (held-out surrogate F1, epochs, threshold, probability function) of the best epoch and threshold on the held-out TRAIN scenes"""
    torch.manual_seed(0)
    X, y = tr.x(parts), torch.from_numpy(tr.y)
    mean, std = X[fit].mean(0), X[fit].std(0) + 1e-6
    Z = torch.from_numpy((X - mean) / std).clamp(-8, 8)
    layers, d = [], X.shape[1]
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.3)]
        d = h
    model = nn.Sequential(*layers, nn.Linear(d, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3 if hidden else 3e-3, weight_decay=0.05)
    rows = torch.from_numpy(np.flatnonzero(fit))
    best = None
    for epoch in range(1, 41):
        model.train()
        for b in rows[torch.randperm(len(rows))].split(256):
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(model(Z[b])[:, 0], y[b]).backward()
            opt.step()
        if epoch % 4 == 0:
            model.eval()
            with torch.no_grad():
                p = model(Z)[:, 0].sigmoid().numpy()
            for tau in np.arange(0.15, 0.86, 0.05):
                f1 = tr.surrogate(p >= tau, held_frames)
                if best is None or f1 > best[0]:
                    best = (f1, epoch, float(tau), {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[3])
    model.eval()

    def prob(data):
        with torch.no_grad():
            return model(torch.from_numpy((data.x(parts) - mean) / std).clamp(-8, 8))[:, 0].sigmoid().numpy()

    return best[0], best[1], best[2], prob


def fit(run, stored, out, train_dir=None):
    torch.set_num_threads(2)
    tr, va = Ties(os.path.join(train_dir or out, "train.npz")), Ties(os.path.join(out, "val.npz"))         # train_dir: the walks of another read-out, `out` holds the VAL ties
    held_frames = [f for f in range(len(tr.token)) if tr.scene[f] % 5 == 0]
    held = np.isin(tr.fr, held_frames)
    print("TRAIN: %d frames, %d ties (%.2f true), held out %d frames, %d ties | VAL: %d frames, %d ties (%.2f true)"
          % (len(tr.token), len(tr.y), tr.y.mean(), len(held_frames), held.sum(), len(va.token), len(va.y), va.y.mean()))
    print("held-out TRAIN, surrogate junction F1: every tie kept %.4f, the flag rule %.4f" % (tr.surrogate(np.ones(len(tr.y), bool), held_frames),
                                                                                           tr.surrogate(tr.flag.astype(bool), held_frames)))
    every_val = list(range(len(va.token)))
    print("VAL, surrogate junction F1: every tie kept %.4f, the flag rule %.4f (AUC of the flag %.3f)"
          % (va.surrogate(np.ones(len(va.y), bool), every_val), va.surrogate(va.flag.astype(bool), every_val), auc(va.flag.astype(float), va.y)))
    got = {}
    for name, parts in VARIANTS.items():
        for size, hidden in (("linear", ()), ("mlp", (64, 64))):
            f1, epoch, tau, prob = train(tr, parts, hidden, ~held, held, held_frames)
            p = prob(va)
            got[name, size] = (f1, epoch, tau, p)
            print("  %-4s %-6s held %.4f (epoch %2d, threshold %.2f) | VAL surrogate %.4f, AUC %.3f (diagnostic, not the choice)"
                  % (name, size, f1, epoch, tau, va.surrogate(p >= tau, every_val), auc(p, va.y)), flush=True)
    chosen = max(got, key=lambda k: got[k][0])
    f1, epoch, tau, p = got[chosen]
    print("chosen on held-out TRAIN: %s %s, threshold %.2f" % (chosen[0], chosen[1], tau))

    net = BP.resolve(run)
    frames = AD.frames_of("val", AD.gt_splits(net))
    with open(BP.resolve(stored), "rb") as f:
        graphs = pickle.load(f)
    with open(os.path.join(net, "token_val_live.pkl"), "rb") as f:
        dump = {x["token"]: x["tokens_np"] for x in pickle.load(f)["frames"]}
    keep = {}
    for f, token in enumerate(va.token):
        keep[str(token)] = {(int(va.j[i]), int(va.kind[i])): bool(p[i] >= tau) for i in va.at[f]}
    score = lambda gs: RS.score({fr.token: RS.chains(gs[fr.token]) for fr in frames}, frames)  # noqa: E731
    head_graphs = {t: TIES.gate(g, None, keep_tie=lambda j, flag, d=keep[t]: d[(j, 1 if flag == QTH.SPLIT else 0)]) for t, g in graphs.items()}
    reads = {"as stored": score(graphs), "the flag rule": score({t: TIES.gate(g, dump[t]) for t, g in graphs.items()}), "the learned tie": score(head_graphs)}
    for name, (num, _) in reads.items():
        print("%-16s topo F1 %.4f  junction F1 %.4f (P %.3f R %.3f)  F1@1.0 %.4f  lanes %.4f  dup %.4f"
              % (name, num["topo_F1"], num["junction_F1"], num["junction_P"], num["junction_R"], num["F1@1.0"], num["lanes_found"], num["dup_frac"]))
    for a, b in (("the learned tie", "as stored"), ("the learned tie", "the flag rule")):
        jd, td = RS.junction_delta(reads[a][1], reads[b][1], frames), QE.paired(reads[a][1], reads[b][1], frames)["topo_F1"]
        print("%s minus %s: junction %+.4f (%+.4f .. %+.4f), topo %+.4f (%+.4f .. %+.4f)" % (a, b, jd["diff"], jd["lo"], jd["hi"], td["diff"], td["lo"], td["hi"]))
    with open(os.path.join(out, "road_val_tiehead.pkl"), "wb") as f:
        pickle.dump(head_graphs, f)


def main(argv):
    what, run, stored, out = argv[:4]
    out = BP.resolve(out)
    if what == "walk":
        walk(run, stored, out, float(argv[4]), *argv[5:6])
    else:
        assert what == "fit", argv
        fit(run, stored, out, *[BP.resolve(a) for a in argv[4:5]])


if __name__ == "__main__":
    main(sys.argv[1:])
