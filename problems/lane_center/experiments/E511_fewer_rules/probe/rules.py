"""Which of the fixed rule steps behind the learned network does the champion still need? Every combination of them on the same frames, from the same tokens; no training, no new weight.

    python -P rules.py score <run> <out.pkl> [--step 3] [--limit N] [--procs 3]        CPU (--dev cuda: 1.3 GB; beside a training it filled the card and stopped it, 2026-12-27)
    python -P rules.py read <seed 0.pkl> <seed 1.pkl> [--out f.json]                   CPU: every combination minus all rules, the mean of the seeds, the paired scene bootstrap for the ones that pass

The rules (DESIGN's modules 3b, 4b, 6), a letter each, a combination = the letters that stay:
    C  close tokens: a token that a stronger one of its direction covers loses its existence      K  skip links: a link that a path of other links covers is damped
    G  gaps: a weak link that is the only way on from an open end is lifted                       E  open ends: a short open end beside a chain loses its link
    S  map snap: the delivered nodes are moved onto the pixel map
The step inside the node head (soft matrix NMS) and the start rule of the carried state are not here: the network is trained with the first, the second is what E503 won.

THE READING, written before the numbers (2026-12-27), on every 3rd VAL frame, the mean of the two seeds, against all five rules: a combination PASSES when topology F1, junction F1, F1@1.0 and lanes found are each at most
0.005 lower, the duplicates at most 0.005 and the vertices per 100 m at most 0.5 higher (half of the problem's guards and band: the choice is made among 18 on a third of the frames the judge then reads).
Of those that pass, the one with the FEWEST rules is the card's one arm (equal number: the higher topology F1); the judge reads it on all 873 frames, D245 takes it on a tie with no guard broken.
None passes with fewer rules than all: the rules stay until a training makes them needless. S alone is E510's question, asked there on a quiet GPU; what E510 says about S stands whatever is read here."""
import argparse
import itertools
import json
import multiprocessing
import os
import pickle
import time
import warnings

import numpy as np
import torch

import GtGenerator
from lane_center.evaluation import adapter as AD
from lane_center.evaluation import lane_predict as LPR
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.model import jtoken as JK
from lane_center.net.model import lane_net as LN
from lane_center.net.model import lane_readout as RO
from lane_center.net.model import qsnap as QS
from lane_center.net.model import qthin as QTH
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP

RULES = "CKGES"
SETS = ["".join(r for r, on in zip("CKGE", k) if on) + "S" for k in itertools.product((1, 0), repeat=4)] + ["CKGE", ""]          # the snap stays (E510 asks for it), but for these two
MAX_DROP = {"topo_F1": 0.005, "junction_F1": 0.005, "F1@1.0": 0.005, "lanes_found": 0.005}
MAX_RISE = {"dup_frac": 0.005, "vert100_dp": 0.5}
SHOWN = ("topo_F1", "junction_F1", "F1@0.5", "F1@1.0", "lanes_found", "dup_frac", "vert100_dp", "heading_err_deg")
PRED, FRAMES = {}, []                                                               # what the scoring processes inherit


def one(name):
    with QT.lattice(AD.LATTICE):
        return name, QE.score_frames(PRED[name], FRAMES, records=True, lean=True)[1]["graph"]


def settings(net):
    """the settings of C, K, G, E, S: the run's own, and where the run delivers without a rule (E512) the champion's preset, which is then set on the network; -> (the layers of the head, the letters the run delivers with)"""
    h, L = net.head, JK.DELIVER_LAYERS["skipgapends"]
    on = "".join(r for r, v in zip(RULES, (net.nms, h.skip, h.gap, h.ends, net.out_snap)) if v)
    net.nms, net.out_snap = net.nms or dict(QTH.PRESETS["dir14"]), net.out_snap or dict(QS.PRESETS["map"])
    return dict(K=("skip", h.skip or L["skip_suppress"]), G=("gap", h.gap or L["close_gaps"]), E=("ends", h.ends or L["open_ends"])), on


def score(a):
    net, ck = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, a.run, "model.pt"), a.dev, 512)
    h = net.head
    layers, on_here = settings(net)
    assert not a.check or on_here == RULES, "--check compares with the head's own layers: a run that delivers with all five"
    data = LPR.live_data("val", 0, ck["args"]["ident"], carried=net.b.carried)
    ii = list(range(0, len(data), a.step))[:a.limit]
    T, t0 = [data.tokens[i] for i in ii], time.time()
    PRED.update({s: [] for s in SETS})
    for attr, _ in layers.values():                                                 # the head once without them, then the layers in its own order
        setattr(h, attr, None)
    if a.check:
        with torch.no_grad():
            b = LN.head_batch(net.tokens(data[ii[0]]["x"][None].to(a.dev))[1], None)
            q = h(b)
            p, none = q["logp"], q["types"].softmax(-1)[..., 0]
            for (_, cfg), f in zip(layers.values(), (JK.skip_suppress, JK.close_gaps, lambda *z: JK.open_ends(*z[:4], b["flags"], z[4]))):
                p = f(p, q["cand"], none, q["chord"], cfg)
            for attr, cfg in layers.values():
                setattr(h, attr, cfg)
            print("the head's own layers against the ones called here, largest difference", float((h(b)["logp"] - p).abs().max()))
            for attr, _ in layers.values():
                setattr(h, attr, None)
    for i in ii:
        with torch.no_grad():
            raw = net.tokens(data[i]["x"][None].to(a.dev), nms=False)[1]
            for close in ("C", ""):
                tk = net.thinned(raw) if close else raw
                b = LN.head_batch(tk, None)
                plain = h(b)
                cand, none, chord = plain["cand"], plain["types"].softmax(-1)[..., 0], plain["chord"]
                for on in itertools.product((1, 0), repeat=3):
                    p = plain["logp"]
                    p = JK.skip_suppress(p, cand, none, chord, layers["K"][1]) if on[0] else p
                    p = JK.close_gaps(p, cand, none, chord, layers["G"][1]) if on[1] else p
                    p = JK.open_ends(p, cand, none, chord, b["flags"], layers["E"][1]) if on[2] else p
                    out = dict(plain, logp=p)
                    left = close + "".join(r for r, k in zip(layers, on) if k)
                    for snap in ("S", "") if left in ("CKGE", "") else ("S",):
                        n = LLD.tokens_np(LLD.host_tokens(net.delivered(tk, out) if snap else tk), 0)
                        rec = RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[n]))[0]
                        PRED[left + snap].append(RO.graph(n, rec, n["valid"], RO.D115))
    t1 = time.time()
    FRAMES.extend(QE.Frame(q, q, t, 0, g) for q, (t, g) in enumerate(zip(T, GtGenerator.score_graphs(BP.NUSC, T))))
    with multiprocessing.get_context("fork").Pool(a.procs) as pool:
        rec = dict(pool.imap_unordered(one, SETS))
    with open(os.path.join(BP.NUSC, "v1.0-trainval", "sample.json")) as fh:
        of = {x["token"]: x["scene_token"] for x in json.load(fh)}
    with open(a.out, "wb") as fh:
        pickle.dump(dict(run=a.run, token=T, scene=[of[t] for t in T], rec=rec), fh)
    print(f"{a.run}: {len(T)} frames, networks {t1 - t0:.0f} s, scores {time.time() - t1:.0f} s", {s: round(float(QE.graph_numbers(rec[s])["topo_F1"]), 4) for s in ("CKGES", "CKGE", "")}, flush=True)


def read(a):
    runs = []
    for f in a.pkl:
        with open(f, "rb") as fh:
            runs.append(pickle.load(fh))
    assert all(r["token"] == runs[0]["token"] for r in runs), "other frames"
    at = {s: {n: np.mean([float(QE.graph_numbers(r["rec"][s])[n]) for r in runs]) for n in SHOWN} for s in SETS}
    each = {s: [float(QE.graph_numbers(r["rec"][s])["topo_F1"]) for r in runs] for s in SETS}
    by = {}
    for i, s in enumerate(runs[0]["scene"]):
        by.setdefault(s, []).append(i)
    by, rng = list(by.values()), np.random.default_rng(0)
    draws = [[i for k in rng.integers(0, len(by), len(by)) for i in by[k]] for _ in range(a.draws)]
    ref, res = at[RULES], {}
    print(f"{len(runs[0]['token'])} VAL frames, {len(by)} scenes, {[r['run'] for r in runs]}\nall rules  " + "  ".join(f"{n} {ref[n]:.4f}" for n in SHOWN))
    for s in sorted(SETS, key=lambda s: (len(s), -at[s]["topo_F1"])):
        d = {n: at[s][n] - ref[n] for n in SHOWN}
        ok = all(d[n] >= -m for n, m in MAX_DROP.items()) and all(d[n] <= m for n, m in MAX_RISE.items())
        res[s] = dict(diff={n: round(v, 4) for n, v in d.items()}, seeds=[round(v - w, 4) for v, w in zip(each[s], each[RULES])], passes=bool(ok))
        text = ""
        if ok and s != RULES:
            t = [[np.mean([float(QE.graph_numbers([r["rec"][k][i] for i in ii])[n]) for r in runs]) for k in (s, RULES)] for ii in draws for n in ("topo_F1", "junction_F1")]
            t = np.array(t).reshape(len(draws), 2, 2)
            lo, hi = np.percentile(t[..., 0] - t[..., 1], (2.5, 97.5), 0)
            res[s]["interval"] = dict(topo_F1=[round(lo[0], 4), round(hi[0], 4)], junction_F1=[round(lo[1], 4), round(hi[1], 4)])
            text = f" | topo {lo[0]:+.4f} .. {hi[0]:+.4f}, junction {lo[1]:+.4f} .. {hi[1]:+.4f}"
        print(f"{s or '(none)':7s}{'PASSES' if ok else '      '} " + "  ".join(f"{n} {d[n]:+.4f}" for n in SHOWN) + text, flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(all_rules={n: round(float(v), 4) for n, v in ref.items()}, sets=res), fh, indent=1)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("score")
    s.add_argument("run")
    s.add_argument("out")
    s.add_argument("--step", type=int, default=3)
    s.add_argument("--limit", type=int)
    s.add_argument("--procs", type=int, default=3)
    s.add_argument("--dev", default="cpu")
    s.add_argument("--check", action="store_true", help="the first frame: the head with its own layers gives the same wiring")
    r = sub.add_parser("read")
    r.add_argument("pkl", nargs="+")
    r.add_argument("--out")
    r.add_argument("--draws", type=int, default=200)
    a = ap.parse_args()
    torch.set_num_threads(3)
    dict(score=score, read=read)[a.what](a)
