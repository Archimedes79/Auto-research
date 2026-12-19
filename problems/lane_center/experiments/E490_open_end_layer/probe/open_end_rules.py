"""E490, tasks 1 and 3: the card's open-end rules on a stored dump of a network (TRAIN or VAL), CPU only, no record; tasks 5 and 6: a layered
network's dump (`layered.py`) against its source's and against the rule `cut` on the source's dump.

    research py lane_center <this file> <out dir> <run> [--split val|train] [--boot B] [--flag F]
    research py lane_center <this file> <out dir> <run> --layered <folder> [--split val|train] [--boot B] [--flag F]

--layered: <folder> (below the runs root) holds the live dump of the same split of a copy of <run>'s network with the layer in its head (its args
are <run>'s plus `open_ends`, whose flag must be --flag); both dumps must hold the same frames and the same kept nodes. Scored per frame: the
source's delivery (base), the rule `cut` on it (rule), the layered network's delivery (layer); links cut a frame by each; the links at a soft
edge (the card's difference 1: the source's delivered links where the layer's read-out and the rule disagree, or that the layer cuts in part,
0.05 < 1 - p'/p < 0.95), a lower bound: a link whose p' fell below the dump's floor (KEEP_P) is not in the layered dump, is read as a full cut
and is counted apart (floor). --flag: the rule's mark (default 0.5).

The rules act on the delivered graph of the dump (the run's own decode), at nodes with two or more links on a side and no merge (split) flag of at
least 0.5 at the node or one link away (the dump holds the flags' probabilities). An OPEN END is a link from a node without a predecessor (into
the node: incoming side), or to a node without a successor (outgoing side); a chain GOES ON when another link of that side comes from a node that
has a predecessor (goes to one that has a successor). No ground truth enters a rule.
  cut_all   every open end beside a chain cut, both sides, long links too (the diagnostic's pass 2 `stubs_both`: a check of this script)
  cut       the form `cut`: SHORT open ends beside a chain cut (a link of the short class, chord <= 8 m), both sides, nothing led through
  ends      the form `ends`: an open node between the two ends of a short going link (15 to 85 % along it, within 1 m of its line) is led through
            (i -> a -> j in place of i -> j), the other short open ends are cut; both sides (the diagnostic's pass 4 `reroute_stubs_both`)
The functions `stubs`, `reroute`, `counts`, `with_links` and `paired` are those of the diagnostic (`../diagnostic/junction_causes4.py`), unchanged
but for the short-only filter of `stubs`. Every number is a change against the network's own delivery on the same frames. On VAL the base numbers
must equal the run's record and the script stops otherwise; VAL was read for the rules' form, so a VAL number of a rule is a diagnostic only."""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import jtoken_eval as JE
from lane_center.evaluation import lane_dump as DU
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

KEYS = ("topo_F1", "topo_P", "topo_R", "junction_F1", "junction_P", "junction_R", "F1@1.0", "lanes_found", "dup_frac", "heading_err_deg", "vert100_dp")
RECORD_KEYS = ("topo_F1", "topo_P", "topo_R", "junction_F1", "F1@1.0", "lanes_found", "dup_frac", "vert100_dp")
RULES = ("cut_all", "cut", "ends")
FLAG = 0.5                     # a side is marked when its flag is at least this at the node or one link away
LO, HI, SIDE = 0.15, 0.85, 1.0  # `ends`: between = this share along the going link, within this many m of its line


def counts(pred, frame):
    with QT.lattice(AD.LATTICE):
        graph, _ = QE.readout(pred, 0.5, 0.5)
        return QE.graph_counts(graph, frame, lean=True)


def with_links(pred, keep):
    lk, n = pred["links"], len(pred["links"]["src"])
    return dict(pred, links={k: (v[keep] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in lk.items()})


def stubs(src, dst, at_merge, at_split, indeg, outdeg, lg, short_only):
    """mask over the links: at a node of `at_merge` the incoming links from nodes without a predecessor are removed where another incoming link
    comes from a node that has one; the mirror at a node of `at_split`. short_only: only links of the short class are removed"""
    keep = np.ones(len(src), bool)
    for nodes, end, far, deg in ((at_merge, dst, src, indeg), (at_split, src, dst, outdeg)):
        for t in nodes:
            ln = np.flatnonzero(end == t)
            if len(ln) > 1:
                on = deg[far[ln]] >= 1
                if on.any():
                    off = ~on & ~lg[ln] if short_only else ~on
                    keep[ln[off]] = False
    return keep


def reroute(pos, src, dst, lg, at_merge, at_split):
    """the diagnostic's `reroute` with stubs: at a node j of `at_merge` with a short link from a node i' without a predecessor and a link i -> j
    from a node that has one (the nearest such i): when i' lies between i and j and that link is short, i -> j becomes i -> i'; otherwise the link
    i' -> j is removed. The mirror at a node of `at_split` -> (src, dst, keep)"""
    src, dst = src.copy(), dst.copy()
    keep = np.ones(len(src), bool)
    n = len(pos)
    for nodes, merge in ((at_merge, True), (at_split, False)):
        end, far = (dst, src) if merge else (src, dst)
        deg = np.bincount(dst, minlength=n) if merge else np.bincount(src, minlength=n)
        for t in nodes:
            ln = np.flatnonzero((end == t) & keep)
            opens = [x for x in ln if not lg[x] and deg[far[x]] == 0]
            for o in opens:
                goes = [x for x in np.flatnonzero((end == t) & keep) if deg[far[x]] >= 1]
                if not goes:
                    break
                g = goes[int(np.argmin([np.linalg.norm(pos[far[x]] - pos[far[o]]) for x in goes]))]
                a, b, c = pos[far[g]], pos[t], pos[far[o]]
                d = b - a
                length = float(np.linalg.norm(d))
                if length < 1e-6:
                    continue
                d = d / length
                frac, side = float((c - a) @ d) / length, float(abs((c - a) @ np.array([-d[1], d[0]])))
                if LO < frac < HI and side <= SIDE and not lg[g]:
                    end[g] = far[o]
                    deg[far[o]] += 1
                else:
                    keep[o] = False
    return src, dst, keep


def delivered(tok, f, v, D, flag):
    """the delivered graph of one dump frame and what the rules read of it -> (dv, pred, pos, src, dst, lg, indeg, outdeg, um, us): um / us the nodes
    with two or more links on a side and no merge (split) flag of at least `flag` at the node or one link away"""
    dv = RO.decode_variant(f, v, D.link_thr, D.keep_thr, D.none_gate, D.link_thr_long)
    pred = RO.frame_prediction(tok, dv, "rec", D.keep_thr)
    nd, lk = pred["nodes"], pred["links"]
    pos, flags = np.asarray(nd["pos"], float).reshape(-1, 2), np.asarray(nd["flags"], float)
    src, dst = np.asarray(lk["src"]).astype(int), np.asarray(lk["dst"]).astype(int)
    lg = np.asarray(lk["long"]).astype(bool)
    indeg, outdeg = np.bincount(dst, minlength=len(pos)), np.bincount(src, minlength=len(pos))

    def hood(t):
        return np.unique(np.r_[t, src[dst == t], dst[src == t]])

    um = [t for t in np.flatnonzero(indeg >= 2) if flags[hood(t), QT.FI["merge"]].max() < flag]
    us = [t for t in np.flatnonzero(outdeg >= 2) if flags[hood(t), QT.FI["split"]].max() < flag]
    return dv, pred, pos, src, dst, lg, indeg, outdeg, um, us


def frame_rules(tok, f, v, frame, D, flag=FLAG):
    """-> dict(base=counts, <rule>=counts, <rule>_cut, <rule>_led) of one frame"""
    dv, pred, pos, src, dst, lg, indeg, outdeg, um, us = delivered(tok, f, v, D, flag)
    lk = pred["links"]
    base = counts(pred, frame)
    out = dict(base=base, links=len(src))
    for name in RULES:
        if name == "ends":
            s2, d2, keep = reroute(pos, src, dst, lg, um, us)
            led = int((s2 != src).sum() + (d2 != dst).sum())
            p2 = with_links(dict(pred, links=dict(lk, src=s2.astype(lk["src"].dtype), dst=d2.astype(lk["dst"].dtype))), keep)
        else:
            keep, led = stubs(src, dst, um, us, indeg, outdeg, lg, name == "cut"), 0
            p2 = with_links(pred, keep)
        cut = int((~keep).sum())
        out[name] = base if not cut and not led else counts(p2, frame)
        out[name + "_cut"], out[name + "_led"] = cut, led
    return out


def layered_frame(tok, f, v, tok2, f2, v2, frame, D, flag=FLAG):
    """one frame of a layered network's dump (tok2, f2, v2) against its source's (tok, f, v) -> dict(base, rule, layer = counts; links, rule_cut,
    layer_cut = links cut; soft = the links at a soft edge; turned = kept nodes whose delivered heading the layer changed, turn_deg = the
    largest change). The nodes must be the source's bit for bit (the card's validity check 2), but for the heading: the delivered `dirv` is
    blended with the chords of the head's short links (`qsnap.chord_blend`), so a cut link turns its ends' headings; the rule, cutting links
    of the source's graph, keeps the source's headings"""
    dv, pred, pos, src, dst, lg, indeg, outdeg, um, us = delivered(tok, f, v, D, flag)
    dv2 = RO.decode_variant(f2, v2, D.link_thr, D.keep_thr, D.none_gate, D.link_thr_long)
    assert np.array_equal(dv["keep"], dv2["keep"]) and all(np.array_equal(tok[k], tok2[k]) for k in ("cell", "pos", "flags_p", "e_p", "s_p", "valid")) \
        and all(np.array_equal(f[k], f2[k]) for k in ("pnone", "ptype")), f"frame {f['token']}: the layered network's nodes are not its source's"
    kept = np.flatnonzero(dv["keep"])
    h1, h2 = np.asarray(tok["dirv"], np.float64)[kept], np.asarray(tok2["dirv"], np.float64)[kept]
    turn = np.degrees(np.arccos(np.clip((h1 * h2).sum(-1) / np.maximum(np.linalg.norm(h1, axis=-1) * np.linalg.norm(h2, axis=-1), 1e-12), -1.0, 1.0)))
    pred2 = RO.frame_prediction(tok2, dv2, "rec", D.keep_thr)
    keep = stubs(src, dst, um, us, indeg, outdeg, lg, True)
    base = counts(pred, frame)
    L = list(zip(src.tolist(), dst.tolist()))
    Y = set(zip(np.asarray(pred2["links"]["src"]).astype(int).tolist(), np.asarray(pred2["links"]["dst"]).astype(int).tolist()))
    assert Y <= set(L), f"frame {f['token']}: the layered network delivers a link its source does not (the layer only lowers p)"
    R = {e for e, k in zip(L, keep) if k}
    idx = np.flatnonzero(dv["keep"])
    tp = lambda e: (int(idx[e[0]]), int(idx[e[1]]))  # noqa: E731
    pc = {(s, d): p for s, d, p in zip(f["cand"]["src"].tolist(), f["cand"]["dst"].tolist(), f["cand"]["p"].tolist())}
    pc2 = {(s, d): p for s, d, p in zip(f2["cand"]["src"].tolist(), f2["cand"]["dst"].tolist(), f2["cand"]["p"].tolist())}
    floor = {e for e in L if tp(e) not in pc2}                              # p' below the dump's floor (RO.KEEP_P): read as a full cut
    part = {e for e in L if e not in floor and 0.05 < 1.0 - pc2[tp(e)] / pc[tp(e)] < 0.95}
    soft = len({e for e in L if (e in R) != (e in Y)} | part)
    return dict(base=base, rule=base if keep.all() else counts(with_links(pred, keep), frame), layer=counts(pred2, frame), links=len(L),
                rule_cut=int((~keep).sum()), layer_cut=len(set(L) - Y), soft=soft, floor=len(floor),
                turned=int((np.any(h1 != h2, -1)).sum()), turn_deg=float(turn.max()) if len(turn) else 0.0)


def layered_main(a, cfg, D, r, frames):
    """--layered: the layered network's dump against the source's dump `r` and against the rule `cut` on it -> the result dict"""
    r2 = DU.read_dump(argparse.Namespace(run=a.layered, seed=cfg["seed"], split=a.split, live=True, every=1), BP.RUNS, 0)
    layer_cfg = r2["args"].get("open_ends")
    if layer_cfg is None or {k: v for k, v in r2["args"].items() if k != "open_ends"} != r["args"]:
        raise SystemExit(f"{a.layered} is not {a.run}'s network with open_ends in its args")
    if layer_cfg["flag"] != a.flag:
        raise SystemExit(f"{a.layered} carries the layer at flag {layer_cfg['flag']}: give the rule the same (--flag {layer_cfg['flag']}), not {a.flag}")
    RO.check_record(r2["fr"], r2["valid"])
    assert [f["token"] for f in r2["fr"]] == [f["token"] for f in r["fr"]], "the two dumps do not hold the same frames in the same order"
    res, t0 = [], time.time()
    for i, f in enumerate(r["fr"]):
        fr = frames[f["token"]]
        res.append(layered_frame(r["toks"][i], f, r["valid"][i], r2["toks"][i], r2["fr"][i], r2["valid"][i], fr, D, a.flag))
        res[-1]["scene"] = fr.scene
        if (i + 1) % 100 == 0:
            print(f"{a.layered} {a.split}: {i + 1} frames, {time.time() - t0:.0f} s", flush=True)
    scenes, nfr = [x["scene"] for x in res], len(res)
    per = lambda k: sum(x[k] for x in res) / nfr  # noqa: E731
    pick = lambda k: [x[k] for x in res]  # noqa: E731
    return dict(run=a.run, layered=a.layered, split=a.split, frames=nfr, scenes=len(set(scenes)), decode=cfg["decode"], flag=a.flag, open_ends=layer_cfg,
                scorer=numbers(pick("base")), links_per_frame=per("links"), rule_cut_per_frame=per("rule_cut"), layer_cut_per_frame=per("layer_cut"),
                soft_per_frame=per("soft"), soft_total=sum(x["soft"] for x in res), floor_per_frame=per("floor"),
                soft_note="a lower bound: a link whose p' fell below the dump's floor (floor_per_frame) is read as a full cut, never as a cut in part",
                turned_per_frame=per("turned"), turn_deg_max=max(x["turn_deg"] for x in res),
                turn_deg_median_of_frames=float(np.median([x["turn_deg"] for x in res if x["turned"]] or [0.0])),
                layer=paired(pick("layer"), pick("base"), scenes, a.boot), rule=paired(pick("rule"), pick("base"), scenes, a.boot),
                layer_minus_rule=paired(pick("layer"), pick("rule"), scenes, a.boot))


def numbers(recs):
    return {k: float(v) for k, v in QE.graph_numbers(recs).items() if k in KEYS}


def paired(a, b, scenes, B, seed=0):
    """a - b per number with a 95 % interval over resampled scenes (the paired scene bootstrap of the diagnostic; the judge's own is the system's)"""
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
    for path in glob.glob(os.path.join(BP.ROOT, "experiments", "*", "runs", run, "result.json")):
        nums = json.load(open(path, encoding="utf-8")).get("numbers", {})
        return {k: nums.get("graph." + k) for k in KEYS}
    return None


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("run")
    ap.add_argument("--split", choices=("val", "train"), default="val")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--flag", type=float, default=FLAG)
    ap.add_argument("--layered", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    net = os.path.join(BP.RUNS, a.run)
    cfg = json.load(open(os.path.join(net, "config.json"), encoding="utf-8"))
    r = DU.read_dump(argparse.Namespace(run=a.run, seed=cfg["seed"], split=a.split, live=True, every=1), BP.RUNS, 0)
    RO.check_record(r["fr"], r["valid"])
    D = RO.Decode(**cfg["decode"])
    if a.split == "val":
        frames = {f.token: f for f in AD.frames_of("val", AD.gt_splits(net))}
    else:
        if AD.gt_splits(net) != "joint":
            raise SystemExit(f"{a.run}: the TRAIN ground truth is the joint one only, the run scores {AD.gt_splits(net)}")
        frames = {f.token: f for f in JE.frames_of("train", r["ds"])}
    if a.layered:
        out = layered_main(a, cfg, D, r, frames)
        if a.split == "val":
            rec = record_of(a.run)
            off = {k: (out["scorer"][k], rec[k]) for k in RECORD_KEYS if rec is None or rec.get(k) is None or abs(out["scorer"][k] - rec[k]) > 1e-9}
            if off:
                raise SystemExit(f"{a.run}: the base numbers are not the record's: {off}")
        path = os.path.join(a.out, f"{os.path.basename(os.path.normpath(a.layered))}_{a.split}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print("layer - base", json.dumps({k: round(v["diff"], 4) for k, v in out["layer"].items()}))
        print("layer - rule", json.dumps({k: round(v["diff"], 4) for k, v in out["layer_minus_rule"].items()}))
        print(f"written {path}: cut a frame {out['layer_cut_per_frame']:.2f} (rule {out['rule_cut_per_frame']:.2f}), soft edge at least {out['soft_per_frame']:.3f} "
              f"a frame, below the dump's floor {out['floor_per_frame']:.3f}")
        return 0
    res, t0 = [], time.time()
    for i, f in enumerate(r["fr"]):
        fr = frames[f["token"]]
        res.append(frame_rules(r["toks"][i], f, r["valid"][i], fr, D, a.flag))
        res[-1]["scene"] = fr.scene
        if (i + 1) % 100 == 0:
            print(f"{a.run} {a.split}: {i + 1} frames, {time.time() - t0:.0f} s", flush=True)
    scenes, base, nfr = [x["scene"] for x in res], [x["base"] for x in res], len(res)
    out = dict(run=a.run, split=a.split, frames=nfr, scenes=len(set(scenes)), decode=cfg["decode"], flag=a.flag, lo=LO, hi=HI, side=SIDE,
               scorer=numbers(base), links_per_frame=sum(x["links"] for x in res) / nfr, rules={})
    if a.split == "val":
        rec = record_of(a.run)
        out["record"] = rec
        off = {k: (out["scorer"][k], rec[k]) for k in RECORD_KEYS if rec is None or rec.get(k) is None or abs(out["scorer"][k] - rec[k]) > 1e-9}
        if off:
            raise SystemExit(f"{a.run}: the base numbers are not the record's: {off}")
    for name in RULES:
        out["rules"][name] = dict(cut_per_frame=sum(x[name + "_cut"] for x in res) / nfr, led_per_frame=sum(x[name + "_led"] for x in res) / nfr,
                                  numbers=paired([x[name] for x in res], base, scenes, a.boot))
        print(name, json.dumps({k: round(v["diff"], 4) for k, v in out["rules"][name]["numbers"].items()}), flush=True)
    path = os.path.join(a.out, f"{a.run}_{a.split}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"written {path}: {nfr} frames, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
