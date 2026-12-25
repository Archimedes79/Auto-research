"""Whose gap is it, the front network's or the lane network's? A trained lane run on three groups of roads of the same two cities:
    both    TRAIN scenes: the front network (GaussianCaR, trained on the official training scenes) and the lane network have learned from them
    front   official training scenes that no split of ours holds: only the front network has learned from them
    none    VAL scenes: neither has
Is `front` as good as `both`, the front network makes the gap; is it as bad as `none`, the lane network learned its own frames by heart, and more scenes can help it.
Nothing is trained, no verdict, never a TEST scene (asserted). The lane GT of every trainval frame is stored; the features of the group `front` are made here, into the scratch folder.

    python -P whose_gap.py feats <folder> [--scenes 12 12]        GPU, about 0.4 s a frame alone; GCAR_REPO, GCAR_WEIGHTS as in net/prep/foundation/README.md
    python -P whose_gap.py score <folder> <run> [--step 2]        the delivered graph of the run on the three groups: the problem's scorer and the misses of the nodes
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import torch

import GtGenerator
from lane_center.net.prep import carried as CR
from lane_center.net.prep import frames as FR
from lane_center.training import bflc_paths as BP

CITIES = ("singapore-onenorth", "boston-seaport")
VERSION = "v1.0-trainval"
SHOWN = ("topo_F1", "junction_F1", "F1@0.5", "F1@1.0", "lanes_found", "heading_err_deg", "dup_frac")


def tables():
    """{scene name: (token, city, its sample tokens in time order)} and our split of every scene that has one"""
    load = lambda n: json.load(open(os.path.join(BP.NUSC, VERSION, n + ".json")))  # noqa: E731
    city = {x["token"]: x["location"] for x in load("log")}
    nxt = {x["token"]: x["next"] for x in load("sample")}

    def chain(t):
        while t:
            yield t
            t = nxt[t]
    sc = {s["name"]: (s["token"], city[s["log_token"]], list(chain(s["first_sample_token"]))) for s in load("scene")}
    name = {v[0]: n for n, v in sc.items()}
    ours = {name.get(t, t): k for k, v in json.load(open(os.path.join(BP.ROOT, "data", "splits.json")))["scenes"].items() for t in v}
    assert set(ours) <= set(sc)
    return sc, ours


def spread(names, n):
    names = sorted(names)
    return [names[int(i)] for i in np.linspace(0, len(names) - 1, min(n, len(names))).astype(int)]


def feats(a):
    from nuscenes.utils.splits import create_splits_scenes

    from lane_center.net.prep.foundation import gcar_features as GF
    sc, ours = tables()
    seen = set(create_splits_scenes()["train"])
    on_disk = lambda n: all(os.path.exists(os.path.join(BP.NUSC, "samples", c, f)) for c, f in first[n].items())  # noqa: E731
    first = {}
    pool = {c: [n for n, v in sc.items() if v[1] == c and n in seen and n not in ours] for c in CITIES}
    nu = GtGenerator.light_nuscenes(BP.NUSC, VERSION, scenes=sorted(sum(pool.values(), [])), cameras=GF.CAMERAS, radars=False)
    for n in sum(pool.values(), []):
        s = nu.get("sample", sc[n][2][0])
        first[n] = {c: os.path.basename(nu.get("sample_data", s["data"][c])["filename"]) for c in GF.CAMERAS}
    del nu
    pick = sum((spread([n for n in pool[c] if on_disk(n)], k) for c, k in zip(CITIES, a.scenes)), [])
    assert pick and not set(pick) & set(ours), "a scene of our splits"
    toks = [t for n in pick for t in sc[n][2]]
    os.makedirs(a.folder, exist_ok=True)
    json.dump(dict(scenes=pick, tokens=toks), open(os.path.join(a.folder, "front.json"), "w"))
    print(len(pick), "scenes,", len(toks), "frames:", pick, flush=True)
    module, cfg = GF.load(os.environ.get("GCAR_REPO"), os.environ.get("GCAR_WEIGHTS"))
    GF.write_part(a.folder, "front", toks, lambda t: GF.frames(module, cfg, t, 2))


def new_items(folder):
    """yields (token, the lane network's input (49, 200, 200)) of the group `front`: the stored form of the features, the carried state by the recursion of the stored states, the start rule of the delivery"""
    d = json.load(open(os.path.join(folder, "front.json")))
    maps = [np.load(os.path.join(folder, f"front_{g}.npy"), mmap_mode="r") for g in ("dec32", "logit7")]
    mean, std = (v[:CR.C, None, None] for v in FR.norm_stats())
    x = lambda i: torch.from_numpy(((np.concatenate([np.asarray(m[i], np.float32) for m in maps]) - mean) / std).astype(np.float16))  # noqa: E731
    P = CR._poses(d["tokens"], d["scenes"])
    for i, r in CR.recursion(P, lambda i: CR.at_1m(x(i))):
        v = x(i)
        yield d["tokens"][i], torch.cat([v, CR.pack(CR.first_look(r, CR.at_1m(v))).half()])


def score(a):
    from lane_center.evaluation import adapter as AD
    from lane_center.evaluation import lane_predict as LPR
    from lane_center.evaluation import qgraph_eval as QE
    from lane_center.net.model import lane_net as LN
    from lane_center.net.model import lane_readout as RO
    from lane_center.net.prep import lane_live_data as LLD
    from lane_center.net.prep import qtargets as QT
    sys.path.insert(0, os.path.join(BP.ROOT, "experiments", "E504_smooth_in_the_loss", "probe"))                    # path work: the node misses of E504's probe
    from sway import put_right
    sc, ours = tables()
    assert not {n for n, k in ours.items() if k == "test"} & set(json.load(open(os.path.join(a.folder, "front.json")))["scenes"])
    net, ck = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, a.run, "model.pt"), a.dev, 512)

    def stored(split, names):
        V = LPR.live_data(split, 0, ck["args"]["ident"], carried=net.b.carried)
        want = {t: n for n in names for t in sc[n][2]}
        for i, t in enumerate(V.tokens):
            if t in want:
                yield t, lambda i=i: V[i]["x"]

    def front():
        for t, x in new_items(a.folder):
            yield t, lambda x=x: x

    of = lambda split, c: [n for n, k in ours.items() if k == split and sc[n][1] == c]  # noqa: E731
    k = [sum(sc[n][1] == c for n in json.load(open(os.path.join(a.folder, "front.json")))["scenes"]) for c in CITIES]
    groups = dict(both=lambda: stored("train", sum((spread(of("train", c), m) for c, m in zip(CITIES, k)), [])), front=front, none=lambda: stored("val", sum((of("val", c) for c in CITIES), [])))
    res, t0 = {}, time.time()
    for name, items in groups.items():
        P, T = [], []
        for j, (t, x) in enumerate(items()):
            if j % a.step:
                continue
            with torch.no_grad():
                tk = net.tokens(x()[None].to(a.dev))[1]
                out = net.head(LN.head_batch(tk, None))
                n = LLD.tokens_np(LLD.host_tokens(net.delivered(tk, out)), 0)
            P.append(RO.graph(n, RO.batch_dump(out, dict(token=[None], row=[-1], tokens_np=[n]))[0], n["valid"], RO.D115))
            T.append(t)
        gt = GtGenerator.score_graphs(BP.NUSC, T)
        gt = [gt[t] for t in T] if isinstance(gt, dict) else list(gt)
        F = [QE.Frame(q, q, t, 0, g) for q, (t, g) in enumerate(zip(T, gt))]
        with QT.lattice(AD.LATTICE):
            miss = [put_right(p, f.gt, 0, 0)[1] for p, f in zip(P, F)]
            g = QE.score_frames(P, F, lean=True)["graph"]
        across = np.concatenate([m[:, 0] for m in miss])
        res[name] = dict(frames=len(F), **{q: round(float(g[q]), 4) for q in SHOWN if q in g}, nodes_across_m=[round(float(v), 3) for v in np.percentile(across, (50, 80, 95))],
                         per_frame={t: (round(float(np.median(m[:, 0])), 4) if len(m) else None) for t, m in zip(T, miss)})
        print(f"{name:6s}", {q: v for q, v in res[name].items() if q != "per_frame"}, f"{time.time() - t0:.0f} s", flush=True)
    json.dump(res, open(os.path.join(a.folder, f"score_{a.run}.json"), "w"), indent=1)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("feats", "score"))
    ap.add_argument("folder")
    ap.add_argument("run", nargs="?")
    ap.add_argument("--scenes", type=int, nargs=2, default=(12, 12))
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--dev", default="cuda")
    a = ap.parse_args()
    torch.set_num_threads(2)
    feats(a) if a.what == "feats" else score(a)


if __name__ == "__main__":
    main()
