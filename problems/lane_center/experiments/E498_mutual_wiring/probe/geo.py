import argparse, json, os, sys, pickle, multiprocessing as mp
import numpy as np
from lane_center.evaluation import adapter as AD, lane_dump as DU, qgraph_eval as QE, road_score as RS
from lane_center.evaluation.sparse_lanes import topo_metrics as TM, graph_eval as GE
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP
run, step, road = sys.argv[1], int(sys.argv[2]), (sys.argv[3] if len(sys.argv) > 3 else None)
net = os.path.join(BP.RUNS, run); cfg = json.load(open(net + "/config.json"))
frames = {f.token: f for f in AD.frames_of("val", AD.gt_splits(net))}
r = DU.read_dump(argparse.Namespace(run=run, seed=cfg["seed"], split="val", live=True, every=1), BP.RUNS, 0); D = RO.Decode(**cfg["decode"])
G = pickle.load(open(os.path.join(BP.RUNS, road), "rb")) if road else None
def lines(gt):
    xy, tn = [], []
    for p in gt["pts"]:
        q = GE.resample(np.asarray(p, float), .25)
        if len(q) > 1: t = np.gradient(q, axis=0); xy.append(q); tn.append(t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9))
    return (np.concatenate(xy), np.concatenate(tn)) if xy else (np.zeros((0, 2)), np.zeros((0, 2)))
def shift(pos, dirv, gx, gt_, rad, turn):
    """every node with a true lane of its direction within rad: onto it across the lane (its own place along it is kept); turn: takes its tangent too"""
    pos, dirv, off = pos.copy(), dirv.copy(), []
    for k in range(len(pos)):
        d = np.linalg.norm(gx - pos[k], axis=1); d = np.where(gt_ @ dirv[k] >= .5, d, np.inf); j = int(d.argmin()) if len(d) else -1
        if j >= 0 and d[j] <= rad:
            n = np.array([-gt_[j, 1], gt_[j, 0]]); off.append(abs((gx[j] - pos[k]) @ n)); pos[k] = pos[k] + n * ((gx[j] - pos[k]) @ n)
            if turn: dirv[k] = gt_[j]
    return pos, dirv, off
def one(i):
    f = r["fr"][i]; fr = frames[f["token"]]; tok = r["toks"][i]; gx, gt_ = lines(fr.gt); out = {}; off = []
    if road:
        q = G[f["token"]]; p = np.asarray(q["pts"], float); e = np.asarray(q["edges"], int).reshape(-1, 2); dv = np.zeros_like(p)
        for a, b in e: u = p[b] - p[a]; dv[a] += u; dv[b] += u
        dv /= np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-9); out["as delivered"] = TM.topo_counts(RS.chains(q), fr.gt)
        for rad in (1.5, 3.0): p2, _, off = shift(p, dv, gx, gt_, rad, False); out["onto the true lane, within %.1f m" % rad] = TM.topo_counts(RS.chains(dict(pts=p2.astype(np.float32), edges=q["edges"])), fr.gt)
        return out, off
    dv = RO.decode_variant(f, r["valid"][i], D.link_thr, D.keep_thr, D.none_gate, D.link_thr_long)
    def sc(t, d2):
        with QT.lattice(AD.LATTICE): g, _ = QE.readout(RO.frame_prediction(t, d2, "rec", D.keep_thr), .5, .5)
        return TM.topo_counts(QE.to_raw(g), fr.gt)
    out["as delivered"] = sc(tok, dv); pos = np.asarray(dv.get("pos", tok["pos"]), float); dirv = np.asarray(tok["dirv"], float)
    keep = np.asarray(dv["keep"], bool)
    for rad, turn in ((1.5, False), (1.5, True), (3.0, True)):
        p2, d2, o = shift(pos[keep], dirv[keep], gx, gt_, rad, turn); pa, da = pos.copy(), dirv.copy(); pa[keep], da[keep] = p2, d2; off = o
        dd = dict(dv); dd.pop("pos", None); out["onto the true lane, within %.1f m%s" % (rad, " + true heading" if turn else "")] = sc(dict(tok, pos=pa, dirv=da), dd)
    return out, off
if __name__ == "__main__":
    with mp.get_context("fork").Pool(2) as pool: res = pool.map(one, range(0, len(r["fr"]), step), chunksize=6)
    off = np.concatenate([o for _, o in res]); print((road or run), len(res), "frames; sideways miss of a node with a lane within the last radius: median %.2f m, 75 %% %.2f, 90 %% %.2f, over 0.5 m %.2f, over 1 m %.2f" % (np.median(off), *np.percentile(off, [75, 90]), (off > .5).mean(), (off > 1).mean()))
    for k in res[0][0]: m, a, b = np.sum([o[k] for o, _ in res], 0); print("   %-52s topo F1 %.3f  P %.3f  R %.3f" % (k, 2*m/(a+b), m/a, m/b))
