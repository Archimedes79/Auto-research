"""E491, a probe (no record): the flag-led second link, a read-out of a stored dump (TRAIN or VAL, CPU only) that adds the missing arm of a split or merge
where the node head marks one and the decode of record delivers only one link on that side. No network change, no ground truth in the rule.

    research py lane_center <this file> <out dir> <run> [--split val|train] [--boot B] [--frames N]

At a kept node t whose split flag is at least `flag` (at t or one delivered link away) and that delivers exactly one outgoing link: among t's outgoing candidates
of the dump that are not delivered (both ends kept, p >= `lo`; the dump holds every candidate of p >= 0.05) the most probable one t -> j that
  - DIVERGES: j lies more than `div` m from t's delivered way on (the chain of the most probable delivered successor, up to 30 m, as a polyline of the node
    positions), so a link along the same lane (a skip over the next node) is not taken, and
  - does not make a merge the head does not mark: j has no delivered incoming link, or j's merge flag is at least `flag` (at j or one link away),
is delivered as well. The mirror at a node marked merge with exactly one incoming link (i -> t, i without an outgoing link or marked split). At most one link
is added a side and a node; the added links are the dump's candidates with their own handle scales and class. `div` is a fixed number of metres here: the
champion and base v2 have no position scale per node (the sigma head, `tok_sigma`, is off in both), so the scale-led form (div = k x sqrt(b_t^2 + b_j^2))
needs a network trained with it.

With --grid overlap, at lo 0.05 and div 2 m, a candidate is also passed over (the next best is taken) when its own curve (the read-out's Hermite curve
with the candidate's handle scales), beyond TRIM m from both ends, lies within OV_R m of the delivered graph of record on more than a share `ov` of
its points: a link drawn along a lane already drawn adds a duplicate, not an arm. The forms `_ends` / `_ends2` test against the curves of the
delivered links at the candidate's two ends only (`end_curves`: a split's candidate t -> j against t's outgoing and j's incoming links, `_ends2`
also the links one node further on): what a layer in the head can compute (E491's card). On TRAIN the duplicates that the whole-graph test
finds run, of 71 in 200 frames, along a delivered long link at t (27) or into j (31), as curves, not along the straight polyline of the way on.

Variants: the grid FLAGS x LOS x DIVS (or the overlap grid), each scored per frame with the problem's scorer and paired against the run's own delivery on the same frames (the
scene bootstrap of E490's probe). On VAL the base numbers must equal the run's record and the script stops otherwise. A setting is chosen on TRAIN; a VAL
number of a variant is a diagnostic only (VAL was read for the probe's form: E491's missed-junction diagnostic)."""
import argparse
import glob
import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import jtoken_eval as JE
from lane_center.evaluation import lane_dump as DU
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

KEYS = ("topo_F1", "topo_P", "topo_R", "junction_F1", "junction_P", "junction_R", "F1@1.0", "lanes_found", "dup_frac", "heading_err_deg", "vert100_dp")
RECORD_KEYS = ("topo_F1", "topo_P", "topo_R", "junction_F1", "F1@1.0", "lanes_found", "dup_frac", "vert100_dp")
FLAGS, LOS, DIVS = (0.5,), (0.05, 0.1, 0.15), (0.0, 1.0, 2.0, 3.0)
OVS = (0.7, 0.5, 0.3)          # --grid overlap: lo 0.05, div 2 m and these largest overlap shares (beside no overlap test); `_ends`, `_ends2`: `end_curves`
TRIM, OV_R = 4.0, 1.0          # the overlap test: the candidate's curve beyond TRIM m from both its ends, within OV_R m of the delivered graph
WAY_ON = 30.0


def counts(pred, frame):
    with QT.lattice(AD.LATTICE):
        graph, _ = QE.readout(pred, 0.5, 0.5)
        return QE.graph_counts(graph, frame, lean=True)


def numbers(recs):
    return {k: float(v) for k, v in QE.graph_numbers(recs).items() if k in KEYS}


def paired(a, b, scenes, B, seed=0):
    """a - b per number with a 95 % interval over resampled scenes (the paired scene bootstrap of E490's probe; the judge's own is the system's)"""
    by = {}
    for i, s in enumerate(scenes):
        by.setdefault(s, []).append(i)
    names, rng, draws = sorted(by), np.random.default_rng(seed), []
    na, nb = numbers(a), numbers(b)
    for _ in range(B):
        ids = [i for s in rng.choice(len(names), len(names)) for i in by[names[s]]]
        xa, xb = numbers([a[i] for i in ids]), numbers([b[i] for i in ids])
        draws.append([xa[k] - xb[k] for k in KEYS])
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5], axis=0) if B else (np.full(len(KEYS), np.nan),) * 2
    return {k: dict(a=na[k], b=nb[k], diff=na[k] - nb[k], lo=float(lo[i]), hi=float(hi[i])) for i, k in enumerate(KEYS)}


def record_of(run):
    for path in glob.glob(os.path.join(BP.ROOT, "experiments", "*", "runs", run, "result.json")) + glob.glob(os.path.join(BP.RUNS, "_records", "*", "runs", run, "result.json")):
        nums = json.load(open(path, encoding="utf-8")).get("numbers", {})
        return {k: nums.get("graph." + k) for k in KEYS}
    return None


def seg_dist(p, poly):
    """the distance of point p from a polyline (n, 2); a single point: the distance from it"""
    if len(poly) == 1:
        return float(np.linalg.norm(p - poly[0]))
    a, b = poly[:-1], poly[1:]
    d = b - a
    t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(a + t[:, None] * d - p, axis=1).min())


def way_on(t, nxt, p_of, pos):
    """the polyline of t's way along its most probable delivered link (nxt: node -> its delivered neighbours on that side), up to WAY_ON m"""
    pts, seen, length = [pos[t]], {t}, 0.0
    while length < WAY_ON and nxt[t]:
        u = max(nxt[t], key=lambda v: p_of[(t, v)])
        if u in seen:
            break
        length += float(np.linalg.norm(pos[u] - pos[t]))
        pts.append(pos[u])
        seen.add(u)
        t = u
    return np.array(pts)


def overlap_share(dv, i, tree):
    """the share of candidate i's curve (the read-out's Hermite curve with its handle scales, every 0.5 m), beyond TRIM m from both its ends, that lies
    within OV_R m of the points of `tree` (a KD tree of delivered curves: a curve along a lane already drawn is a duplicate); 0 without such points"""
    c, pos, dirv = dv["cand_all"], dv["pos_all"], dv["dirv_all"]
    a, b = int(c["src"][i]), int(c["dst"][i])
    pts = np.asarray(QT.hermite(pos[a], dirv[a], pos[b], dirv[b], float(c["a"][i]), float(c["b"][i]), 0.5), float)
    far = (np.linalg.norm(pts - pos[a], axis=1) > TRIM) & (np.linalg.norm(pts - pos[b], axis=1) > TRIM)
    if tree is None or not far.any():
        return 0.0
    return float((tree.query(pts[far])[0] <= OV_R).mean())


def end_curves(dv, t, j, side, far_side, hops):
    """the curves (the read-out's Hermite curves, every 0.25 m) of the delivered links at the candidate t -> j's two ends on its own side: t's delivered
    links on `side` and j's on `far_side` (a split: t's outgoing and j's incoming links), with hops 2 also the links one node further on"""
    rec, pos, dirv = dv["rec"], dv["pos_all"], dv["dirv_all"]
    out = []
    for start, nb in ((t, side), (j, far_side)):
        front = [start]
        for _ in range(hops):
            nxt = []
            for u in front:
                for v in nb[u]:
                    a, b = (u, v) if nb is dv["_succ"] else (v, u)
                    l = dv["_lid"][(a, b)]
                    out.append(np.asarray(QT.hermite(pos[a], dirv[a], pos[b], dirv[b], float(rec["a"][l]), float(rec["b"][l]), 0.25)))
                    nxt.append(v)
            front = nxt
    return np.concatenate(out) if out else None


def added_links(dv, tok, flag, lo, div, ov=None, tree=None, ov_way=None):
    """-> the indices into the dump's candidates of the links the rule adds (token index space); ov: a candidate whose curve overlaps the delivered
    graph by more than this share (`overlap_share`) is passed over"""
    keep = np.asarray(dv["keep"], bool)
    rec, c = dv["rec"], dv["cand_all"]
    rs, rd, rp = rec["src"].astype(int), rec["dst"].astype(int), rec["p"].astype(float)
    n = len(keep)
    succ, pred = [[] for _ in range(n)], [[] for _ in range(n)]
    p_of = {}
    for a, b, q in zip(rs, rd, rp):
        succ[a].append(int(b))
        pred[b].append(int(a))
        p_of[(int(a), int(b))] = p_of[(int(b), int(a))] = float(q)
    fl = np.asarray(tok["flags_p"], float)
    pos = np.asarray(dv["pos_all"], float)

    def marked(t, col):
        return max([fl[t, col]] + [fl[u, col] for u in succ[t] + pred[t]]) >= flag

    cs, cd, cp = c["src"].astype(int), c["dst"].astype(int), c["p"].astype(float)
    ok = keep[cs] & keep[cd] & (cp >= lo)
    have = set(zip(rs.tolist(), rd.tolist()))
    dv = dict(dv, _succ=succ, _lid={(int(a), int(b)): l for l, (a, b) in enumerate(zip(rs, rd))})
    out = []
    for split in (True, False):
        col, ocol = (QT.FI["split"], QT.FI["merge"]) if split else (QT.FI["merge"], QT.FI["split"])
        own, other = (cs, cd) if split else (cd, cs)
        side = succ if split else pred
        far_side = pred if split else succ
        for t in np.flatnonzero(keep):
            t = int(t)
            if len(side[t]) != 1 or not marked(t, col):
                continue
            way = way_on(t, side, p_of, pos)
            best = None
            for i in np.flatnonzero(ok & (own == t)):
                j = int(other[i])
                if (cs[i], cd[i]) in have or j == t:
                    continue
                if far_side[j] and not marked(j, ocol):
                    continue
                if div > 0 and seg_dist(pos[j], way) <= div:
                    continue
                if best is not None and cp[i] <= cp[best]:
                    continue
                if ov is not None:
                    if ov_way is None:                                       # the whole delivered graph
                        ref = tree
                    else:                                                    # the delivered links at the candidate's two ends (`end_curves`)
                        ec = end_curves(dv, t, j, side, far_side, 2 if ov_way == "ends2" else 1)
                        ref = None if ec is None else cKDTree(ec)
                    if overlap_share(dv, int(i), ref) > ov:
                        continue
                if best is None or cp[i] > cp[best]:
                    best = int(i)
            if best is not None:
                out.append(best)
                have.add((int(cs[best]), int(cd[best])))
    return sorted(set(out))


def frame_variants(tok, f, v, frame, D, grid):
    dv = RO.decode_variant(f, v, D.link_thr, D.keep_thr, D.none_gate, D.link_thr_long)
    base_pred = RO.frame_prediction(tok, dv, "rec", D.keep_thr)
    idx = np.flatnonzero(dv["keep"])
    pos_all = np.zeros((len(dv["keep"]), 2))
    pos_all[idx] = np.asarray(base_pred["nodes"]["pos"], float).reshape(-1, 2)
    dirv_all = np.zeros((len(dv["keep"]), 2))
    dirv_all[idx] = np.asarray(base_pred["nodes"]["dirv"], float).reshape(-1, 2)
    dv = dict(dv, cand_all=f["cand"], pos_all=pos_all, dirv_all=dirv_all)
    with QT.lattice(AD.LATTICE):
        graph, _ = QE.readout(base_pred, 0.5, 0.5)
        res = dict(base=QE.graph_counts(graph, frame, lean=True))
    dense = graph.dense(0.25).xy
    tree = cKDTree(dense) if len(dense) else None
    for name, (flag, lo, div, ov) in grid.items():
        add = added_links(dv, tok, flag, lo, div, ov, tree, name.rsplit("_", 1)[1] if name.split("_")[-1] in ("ends", "ends2") else None)
        res[name + "_added"] = len(add)
        if not add:
            res[name] = res["base"]
            continue
        c = f["cand"]
        rec = {k: np.concatenate([np.asarray(dv["rec"][k]), np.asarray(c[k])[add]]) for k in RO.LINK_FIELDS}
        res[name] = counts(RO.frame_prediction(tok, dict(dv, rec=rec), "rec", D.keep_thr), frame)
    return res


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("run")
    ap.add_argument("--split", choices=("val", "train"), default="val")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--frames", type=int, default=0, help="only N frames spread over the split: a smoke test")
    ap.add_argument("--grid", choices=("base", "overlap"), default="base", help="base: FLAGS x LOS x DIVS; overlap: lo 0.05, div 2 m, with and without the overlap test")
    ap.add_argument("--only", default=None, help="one variant of the grid by its name (the setting chosen on TRAIN, for the one VAL reading)")
    ap.add_argument("--dump", default=None, help="read the dump from this folder (below the runs root) and the decode and seed from <run>: a TRAIN dump of "
                                                 "a copy of <run>'s network (E490's layered trial networks, whose weights are E490's runs' own)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    net = os.path.join(BP.RUNS, a.run)
    cfg = json.load(open(os.path.join(net, "config.json"), encoding="utf-8"))
    if a.dump:
        imp = json.load(open(os.path.join(BP.RUNS, a.dump, "import.json"), encoding="utf-8"))
        print(f"the dump of {a.dump} (its import.json: source {imp.get('source')}, model sha256 {str(imp.get('model_sha256'))[:12]}), the decode of {a.run}")
    r = DU.read_dump(argparse.Namespace(run=a.dump or a.run, seed=cfg["seed"], split=a.split, live=True, every=1), BP.RUNS, 0)
    RO.check_record(r["fr"], r["valid"])
    D = RO.Decode(**cfg["decode"])
    if a.split == "val":
        frames = {f.token: f for f in AD.frames_of("val", AD.gt_splits(net))}
    else:
        if AD.gt_splits(net) != "joint":
            raise SystemExit(f"{a.run}: the TRAIN ground truth is the joint one only, the run scores {AD.gt_splits(net)}")
        frames = {f.token: f for f in JE.frames_of("train", r["ds"])}
    if a.grid == "base":
        grid = {f"f{fl}_lo{lo}_d{dv}": (fl, lo, dv, None) for fl, lo, dv in itertools.product(FLAGS, LOS, DIVS)}
    else:
        grid = {"f0.5_lo0.05_d2.0": (0.5, 0.05, 2.0, None), **{f"f0.5_lo0.05_d2.0_ov{ov}": (0.5, 0.05, 2.0, ov) for ov in OVS},
                **{f"f0.5_lo0.05_d2.0_ov{ov}_{m}": (0.5, 0.05, 2.0, ov) for ov in OVS[:2] for m in ("ends", "ends2")}}
    if a.only:
        if a.only not in grid:
            raise SystemExit(f"--only {a.only}: not a variant of the grid {sorted(grid)}")
        grid = {a.only: grid[a.only]}
    pick = range(len(r["fr"])) if not a.frames else np.linspace(0, len(r["fr"]) - 1, a.frames).round().astype(int)
    res, t0 = [], time.time()
    for n, i in enumerate(pick):
        f = r["fr"][i]
        fr = frames[f["token"]]
        res.append(frame_variants(r["toks"][i], f, r["valid"][i], fr, D, grid))
        res[-1]["scene"] = fr.scene
        if (n + 1) % 200 == 0:
            print(f"{a.run} {a.split}: {n + 1} frames, {time.time() - t0:.0f} s", flush=True)
    scenes, base, nfr = [x["scene"] for x in res], [x["base"] for x in res], len(res)
    out = dict(run=a.run, split=a.split, frames=nfr, scenes=len(set(scenes)), decode=cfg["decode"], way_on=WAY_ON, scorer=numbers(base), variants={})
    if a.split == "val" and not a.frames:
        rec = record_of(a.run)
        out["record"] = rec
        off = {k: (out["scorer"][k], rec[k]) for k in RECORD_KEYS if rec is None or rec.get(k) is None or abs(out["scorer"][k] - rec[k]) > 1e-9}
        if off:
            raise SystemExit(f"{a.run}: the base numbers are not the record's: {off}")
    for name in grid:
        out["variants"][name] = dict(added_per_frame=sum(x[name + "_added"] for x in res) / nfr, numbers=paired([x[name] for x in res], base, scenes, a.boot))
        d = out["variants"][name]["numbers"]
        print(name, f"added {out['variants'][name]['added_per_frame']:.2f}/frame", json.dumps({k: round(d[k]["diff"], 4) for k in ("topo_F1", "junction_F1", "junction_P", "junction_R", "lanes_found", "dup_frac")}), flush=True)
    tag = f"{a.run}_{a.split}" + ("_overlap" if a.grid == "overlap" else "") + (f"_n{a.frames}" if a.frames else "") + (f"_{a.only}" if a.only else "") + ("_dump_" + os.path.basename(os.path.normpath(a.dump)) if a.dump else "")
    path = os.path.join(a.out, tag + ".json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"written {path}: {nfr} frames, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
