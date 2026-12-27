"""What do the four rules behind the head (close tokens C, skip links K, gaps G, open ends E) repair, and does undoing the small weight of `none` do the same? No training, VAL frames, CPU.

    python -P without_rules.py score <run> <out.pkl> [--step 6] [--limit N] [--procs 3]        about 1 s a frame
    python -P without_rules.py read <seed 0.pkl> <seed 1.pkl> [--out f.json]

1. THE COUNT. The delivered links (both ends kept, p over the read-out's threshold) by the training labels as they are today, without the rules and with the four (the labels are made on the row's own tokens: with C the thinned
   ones, whose next point lies further on):
    right      the target owns the next GT point of the source          twin       the target is near that point and does not own it: right in today's labels, wrong with one owner (E512's switch)
    surplus    the source owns no GT point: its label is `none` today    elsewhere  the source owns a point, the target is near none of the next ones: wrong today
  and the GT links between two owners that are missed: an end is dropped / split (the near tokens reach the threshold together, none alone) / weak (not together either).
2. THE PRIOR. The loss of a source without a successor and of the type `none` is multiplied by W = 0.25 (`none_weight`). A classifier trained so says p_none lower by known odds: q the true share, the optimum is
   W q / (W q + 1 - q). `none` x c in the odds (c = 4 undoes W = 0.25, c = 2 is half the way), for the links and the types, then the same thresholds. If W is why the rules are needed, c = 4 without rules comes near the four rules.

THE READING, written before the numbers (2026-12-27; mean of two seeds, no map snap in any row). The gap is `CKGE x1` minus `none x1`, in topology F1 and in junction F1.
    CLOSED     a row without rules (or with one rule) closes at least 80 % of both gaps: no training is needed for it; that row becomes an arm of E511's card, the judge reads it on all 873 frames.
    PART       at least 40 % of the topology gap: the weight matters; a training with a higher `none_weight` is worth its hours, and the count says whether one owner goes with it (twins at least a third of what the rules remove).
    NO         less: neither the weight nor the owner alone is the reason, no training of E512's kind starts; the count's largest group names the next idea.

3. KNOWN ROADS (`--split train --few`, written after 1 and 2 were read and before its own numbers, 2026-12-27). 2 said NO; the largest group is the surplus points, which the labels call `none` already. Does the network not
   LEARN it, or not CARRY it to new roads? The same rows without the prior's on TRAIN frames, whose labels it has seen: the gap `CKGE x1` minus `none x1` there against VAL's, topology F1 and junction F1 (mean of two seeds).
    NOT LEARNED     both gaps on TRAIN are at least two thirds of VAL's: the objective does not get it across even where the answer is known; what is asked of the network (the target, the choice of the points) has to change.
    NOT CARRIED     both at most one third: it is learned, and lost on new roads; the rules are knowledge that holds everywhere, no other target helps, more drives or a fixed step inside the training forward does.
    BOTH            anything else.
   And the kept points that own nothing: `beside` an owner (within 1.5 m, the same direction: a double) or `alone` (a lane that the ground truth does not have).

4. THINNED IN THE FORWARD (`--few` on E489.step and E489.tracer, proposed by the critic; written before its numbers, 2026-12-27). `step` was trained with the close-token step inside its forward, `tracer` is its control, with the
   step at the delivery only; both are older than the champion (no carried state). What K, G and E still give behind C = `CKGE x1` minus `C x1`, in topology F1 and in junction F1 (mean of two seeds):
    LESS NEEDED     for `step` at most half of what it is for `tracer`, in both: a training with the points thinned first is the way to a head without the other three rules.
    AS NEEDED       more than half in either: thinning in the forward does not teach the wiring; it saves no rule and is not trained for that reason."""
import argparse
import importlib.util
import json
import math
import multiprocessing
import os
import pickle
import sys
import time
import warnings

import numpy as np
import torch

import GtGenerator
from lane_center.evaluation import lane_predict as LPR
from lane_center.evaluation import qgraph_eval as QE
from lane_center.net.model import jtoken as JK
from lane_center.net.model import lane_net as LN
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import lane_tokcache as LC
from lane_center.training import bflc_paths as BP

spec = importlib.util.spec_from_file_location("e511_rules", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "E511_fewer_rules", "probe", "rules.py"))
R = importlib.util.module_from_spec(spec)
sys.modules["e511_rules"] = R                                                    # the scoring processes find `R.one` by this name
spec.loader.exec_module(R)
ROWS = [(rules, c, c) for rules in ("CKGE", "", "C", "CK") for c in (1, 2, 4)] + [("", 4, 1), ("", 1, 4)]           # (rules, none x c in the links, none x c in the types)
FEW = [r for r in ROWS if r[1] == r[2] == 1]
KINDS = ("right", "twin", "surplus", "elsewhere")


def name(r):
    return f"{r[0] or 'none'} x{r[1]}" + ("" if r[1] == r[2] else f" links, x{r[2]} types")


def shifted(out, c_link, c_type):
    """the head's output with `none` x c in the odds, renormalised"""
    p, t = out["logp"].clone(), out["types"].clone()
    p[..., -1] += math.log(c_link)
    t[..., 0] += math.log(c_type)
    return dict(out, logp=p.log_softmax(-1), types=t)


def ruled(out, flags, rules, cfg):
    p, none = out["logp"], out["types"].softmax(-1)[..., 0]
    p = JK.skip_suppress(p, out["cand"], none, out["chord"], cfg["K"]) if "K" in rules else p
    p = JK.close_gaps(p, out["cand"], none, out["chord"], cfg["G"]) if "G" in rules else p
    p = JK.open_ends(p, out["cand"], none, out["chord"], flags, cfg["E"]) if "E" in rules else p
    return dict(out, logp=p)


def links(out, valid):
    """(link matrix, kept tokens, p) of a frame as the read-out takes them"""
    K = len(valid)
    keep = valid & (out["types"].softmax(-1)[0, :, 0].numpy() < RO.D115.keep_thr)
    p = out["logp"][0, :, :, :K].exp().numpy() * out["cand"][0].numpy()
    thr = np.array([RO.D115.link_thr, RO.D115.link_thr_long])[:, None, None]
    return (p >= thr).any(0) & keep[:, None] & keep[None], keep, p, thr[:, 0, 0]


def count(n, L, keep, p, thr, cand, lab):
    y, yo, gid, near, has, beside = lab
    n["links"] += int(L.sum())
    n["right"] += int((L & yo).sum())
    n["twin"] += int((L & y & ~yo).sum())
    n["surplus"] += int((L & ~has[:, None] & ~y).sum())
    n["elsewhere"] += int((L & has[:, None] & ~y & ~yo).sum())
    n["kept"] += int(keep.sum())
    n["kept, owns nothing"] += int((keep & ~has).sum())
    n["of these beside an owner"] += int((keep & ~has & beside).sum())
    for s, j in zip(*np.nonzero(yo)):
        at = near[:, gid[j]].copy()
        at[s] = False
        n["GT links"] += 1
        if (L[s] & at).any():
            n["reached"] += 1
        elif not keep[s] or not (keep & at).any():
            n["an end is dropped"] += 1
        else:
            m = [p[c, s][at & cand[c, s]] for c in (0, 1)]
            n["split" if any(v.sum() >= t for v, t in zip(m, thr)) else "weak"] += 1


def score(a):
    net, ck = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, a.run, "model.pt"), "cpu", 512)
    h = net.head
    cfg = {k: v for k, (_, v) in R.settings(net)[0].items()}
    h.skip = h.gap = h.ends = None
    data = LPR.live_data(a.split, 0, ck["args"]["ident"], carried=net.b.carried)
    ii, t0 = list(range(0, len(data), a.step))[:a.limit], time.time()
    T = [data.tokens[i] for i in ii]
    rows = FEW if a.few else ROWS
    R.PRED.update({name(r): [] for r in rows})
    zero = dict.fromkeys(("links",) + KINDS + ("kept", "kept, owns nothing", "of these beside an owner", "GT links", "reached", "an end is dropped", "split", "weak"), 0)
    n = {"none x1": dict(zero), "CKGE x1": dict(zero), "none x4": dict(zero)}
    for i, table in zip(ii, GtGenerator_tables(T, a.split)):
        with torch.no_grad():
            raw = net.tokens(data[i]["x"][None], nms=False)[1]
            sides = {}
            for close in (True, False):
                tk = net.thinned(raw) if close else raw
                b = LN.head_batch(tk, None)
                t = {k: v[0] for k, v in LLD.host_tokens(tk).items()}
                K = len(t["valid"])
                near, dist = LC.near_matrix(t["pos"], t["dirv"], t["valid"], table["pos"], table["dirv"])
                gid = np.asarray(LC.assign_greedy(near, dist, K)[0])
                lab = (LLD.successor_groups(t, table, gid, K) > 0, LLD.successor_groups(t, table, gid, K, owner=True) > 0, gid, near[:K], gid >= 0,
                       ((np.linalg.norm(t["pos"][:, None] - t["pos"][None], axis=2) < 1.5) & (t["dirv"] @ t["dirv"].T > 0.5) & (gid >= 0)[None]).any(1))
                sides[close] = (h(b), b["flags"], LLD.tokens_np(LLD.host_tokens(tk), 0), lab)
            for r in rows:
                out, flags, tn, lab = sides["C" in r[0]]
                out = ruled(shifted(out, *r[1:]), flags, r[0], cfg)
                rec = RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[tn]))[0]
                R.PRED[name(r)].append(RO.graph(tn, rec, tn["valid"], RO.D115))
                if name(r) in n:
                    L, keep, p, thr = links(out, tn["valid"])
                    count(n[name(r)], L, keep, p, thr, out["cand"][0].numpy(), lab)
    t1 = time.time()
    R.FRAMES.extend(QE.Frame(q, q, t, 0, g) for q, (t, g) in enumerate(zip(T, GtGenerator.score_graphs(BP.NUSC, T))))
    with multiprocessing.get_context("fork").Pool(a.procs) as pool:
        rec = dict(pool.imap_unordered(R.one, [name(r) for r in rows]))
    with open(a.out, "wb") as fh:
        pickle.dump(dict(run=a.run, split=a.split, token=T, rec=rec, count=n), fh)
    print(f"{a.run}: {len(T)} frames, networks {t1 - t0:.0f} s, scores {time.time() - t1:.0f} s", flush=True)


def GtGenerator_tables(T, split):
    """the GT tables of the training labels, frame by frame (the ones of `LiveData(tables=True)`; the predict data above reads none)"""
    data = LLD.LiveData(split, 0)
    at = {t: i for i, t in enumerate(data.tokens)}
    for t in T:
        yield data[at[t]]["table"]


def read(a):
    runs = []
    for f in a.pkl:
        with open(f, "rb") as fh:
            runs.append(pickle.load(fh))
    assert all(r["token"] == runs[0]["token"] for r in runs), "other frames"
    rows = [r for r in ROWS if name(r) in runs[0]["rec"]]
    at = {name(r): {k: float(np.mean([float(QE.graph_numbers(q["rec"][name(r)])[k]) for q in runs])) for k in R.SHOWN} for r in rows}
    top, low = at["CKGE x1"], at["none x1"]
    print(f"{len(runs[0]['token'])} {runs[0].get('split', 'val').upper()} frames, {[r['run'] for r in runs]}, no map snap\n{'':26s}" + "  ".join(f"{k:>12s}" for k in R.SHOWN) + "   share of the gap closed (topology, junction)")
    share = {}
    for r in rows:
        s = share[name(r)] = [round((at[name(r)][k] - low[k]) / (top[k] - low[k]), 2) for k in ("topo_F1", "junction_F1")]
        print(f"{name(r):26s}" + "  ".join(f"{at[name(r)][k]:12.4f}" for k in R.SHOWN) + f"   {s[0]:5.2f} {s[1]:5.2f}")
    counts = {}
    for q in runs:
        print(q["run"])
        for k, v in q["count"].items():
            if not v["links"]:
                continue
            f = len(q["token"])
            print(f"  {k:9s} a frame: " + ", ".join(f"{m} {x / f:.1f}" for m, x in v.items()))
        no, yes = q["count"]["none x1"], q["count"]["CKGE x1"]
        gone = {k: no[k] - yes[k] for k in KINDS}
        wrong = sum(gone[k] for k in KINDS[1:])
        print("  links the rules remove, by kind: " + ", ".join(f"{k} {v}" for k, v in gone.items()) + " | share of the wrong ones: " + ", ".join(f"{k} {gone[k] / wrong:.2f}" for k in KINDS[1:]))
        counts[q["run"]] = dict(count=q["count"], removed=gone)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(frames=len(runs[0]["token"]), rows=at, share=share, runs=counts), fh, indent=1)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("score")
    s.add_argument("run")
    s.add_argument("out")
    s.add_argument("--step", type=int, default=6)
    s.add_argument("--limit", type=int)
    s.add_argument("--split", default="val", choices=("val", "train"))
    s.add_argument("--few", action="store_true", help="the rows without the prior's")
    s.add_argument("--procs", type=int, default=3)
    s = sub.add_parser("read")
    s.add_argument("pkl", nargs=2)
    s.add_argument("--out")
    a = ap.parse_args()
    dict(score=score, read=read)[a.what](a)
