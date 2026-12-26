"""The inputs of the additional TRAIN scenes (D244): which scenes, their features, their ground maps and their carried states, in one pass over the frozen front network.

    python -P make_more.py list                                CPU: the scenes by the rule below -> net/prep/more_scenes.json (in git, checked by `more_frames`)
    python -P make_more.py feats <folder of E505's parts.py>   GPU, about 0.5 s a frame alone: <data>/feats/more_<name>/ (goes on from its mark after a stop)
    python -P make_more.py states                              CPU: the carried states of the same frames
    python -P make_more.py check <folder of E505's `new`>      CPU: the frames that E505 made on their own beside the same frames here, a middle frame of every scene both hold
    python -P make_more.py tables                              CPU: the GT tables that the loader would make in the first epoch, and what they hold per city beside TRAIN

Rule: an official nuScenes training scene, in none of our splits (TRAIN, VAL, TEST), whose six pictures and seven radar sweeps of every keyframe lie on this disk and whose keyframes all have a stored lane GT.
The ground maps (E505 `kept_maps.py`, form 32+16, one byte a number) are kept for the training of the front network's last parts: the same pass gives them, a second one would cost another hour."""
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
from lane_center.net.prep.foundation import gcar_features as GF
from lane_center.training import bflc_paths as BP

NAME = "off216"
LIST = os.path.join(BP.ROOT, "net", "prep", "more_scenes.json")
FOLDER = os.path.join(FR.D, "feats", f"more_{NAME}")
RADARS = ("RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT")
SWEEPS = 7
FORM = dict(cam=32, rad=16)


def tab(n):
    with open(os.path.join(BP.NUSC, GF.VERSION, n + ".json")) as fh:
        return json.load(fh)


def make_list(a):
    if os.path.exists(LIST):
        raise SystemExit(f"{LIST} exists and names more than this command writes (the three sets of the pool, the frames without a lane): move it away to make the list anew, then compare")
    from nuscenes.utils.splits import create_splits_scenes
    t0 = time.time()
    official = set(create_splits_scenes()["train"])
    with open(os.path.join(BP.ROOT, "data", "splits.json")) as fh:
        ours = {t for v in json.load(fh)["scenes"].values() for t in v}
    city = {x["token"]: x["location"] for x in tab("log")}
    nxt = {x["token"]: x["next"] for x in tab("sample")}
    pool = {}
    for s in tab("scene"):
        if s["name"] in official and not {s["name"], s["token"]} & ours:
            t, chain = s["first_sample_token"], []
            while t:
                chain.append(t)
                t = nxt[t]
            pool[s["name"]] = (city[s["log_token"]], chain)
    have = {os.path.join(d, c): set(os.listdir(os.path.join(BP.NUSC, d, c))) for d, cs in (("samples", (*GF.CAMERAS, *RADARS)), ("sweeps", RADARS)) for c in cs
            if os.path.isdir(os.path.join(BP.NUSC, d, c))}
    print(f"{len(pool)} official training scenes outside our splits; {sum(map(len, have.values()))} files on the disk, {time.time() - t0:.0f} s", flush=True)
    on_disk = lambda f: os.path.basename(f) in have.get(os.path.dirname(f), ())  # noqa: E731
    nu = GtGenerator.light_nuscenes(BP.NUSC, GF.VERSION, scenes=sorted(pool), cameras=GF.CAMERAS)
    gt, out, why = set(GtGenerator.lane_tokens()), {}, {}
    for n, (c, chain) in sorted(pool.items()):
        bad = None
        for t in chain:
            data = nu.get("sample", t)["data"]
            if t not in gt:
                bad = "no lane GT"
            elif not all(on_disk(nu.get("sample_data", data[k])["filename"]) for k in GF.CAMERAS):
                bad = "a picture is missing"
            else:
                for k in RADARS:
                    sd = nu.get("sample_data", data[k])
                    for _ in range(SWEEPS):
                        bad = bad if on_disk(sd["filename"]) else "a radar sweep is missing"
                        if not sd["prev"]:
                            break
                        sd = nu.get("sample_data", sd["prev"])
            if bad:
                break
        if bad:
            why[bad] = why.get(bad, 0) + 1
        else:
            out[n] = dict(city=c, frames=len(chain))
    cities = {c: [sum(v["city"] == c for v in out.values()), sum(v["frames"] for v in out.values() if v["city"] == c)] for c in sorted({v["city"] for v in out.values()})}
    print(f"{len(out)} scenes, {sum(v['frames'] for v in out.values())} frames; {cities}; left out: {why}; {time.time() - t0:.0f} s", flush=True)
    with open(LIST, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({NAME: dict(rule="official nuScenes training scenes in none of our splits, all pictures and radar sweeps on the disk, lane GT stored (D244)", scenes={n: out[n]["frames"] for n in sorted(out)},
                              empty=[])}, fh, indent=1)               # the frames without a lane and the three sets of it: added after `tables` (E506, "The data")


def frames_of():
    with open(LIST, encoding="utf-8") as fh:
        names = list(json.load(fh)[NAME]["scenes"])
    nxt = {x["token"]: x["next"] for x in tab("sample")}
    first = {s["name"]: s["first_sample_token"] for s in tab("scene")}
    out = []
    for n in names:
        t = first[n]
        while t:
            out.append(t)
            t = nxt[t]
    return names, out


def form(folder):
    """the cut of the two ground maps, fitted on the TRAIN frames of E505's parts.py: made once, then read"""
    p = os.path.join(FOLDER, "ground_form.npz")
    if not os.path.exists(p):
        from kept_maps import Form  # path work: E505's probe folder on PYTHONPATH
        z = {}
        for k, n in FORM.items():
            f = Form(np.load(os.path.join(folder, f"fit_{k}.npy"), mmap_mode="r"), n, "cpu")
            z.update({f"{k}_mean": f.mean.numpy(), f"{k}_U": f.U.numpy(), f"{k}_unit": f.unit.numpy()})
        np.savez(p + ".tmp.npz", **z)
        os.replace(p + ".tmp.npz", p)
    return {k: torch.from_numpy(v).cuda() for k, v in np.load(p).items()}


def rows_of(p, dtype, shape):
    """-> (the open .npy file, put(row, array)), made when it is not there. Plain writes: the flush of a 17 GB memory map on /mnt/c ended a run at frame 4,500 (ENOMEM)"""
    if not os.path.exists(p):
        np.lib.format.open_memmap(p, mode="w+", dtype=dtype, shape=shape)
    head = np.load(p, mmap_mode="r")
    assert head.shape == shape and head.dtype == dtype, f"{p}: another array"
    at, size, fh = head.offset, int(np.prod(shape[1:])) * head.itemsize, open(p, "r+b", buffering=0)

    def put(row, x):
        assert x.shape == shape[1:] and x.dtype == dtype
        fh.seek(at + row * size)
        assert fh.write(x.tobytes()) == size
    return fh, put


def feats(a):
    from omegaconf import OmegaConf
    names, toks = frames_of()
    os.makedirs(FOLDER, exist_ok=True)
    Z = form(a.folder)
    module, cfg = GF.load(os.environ.get("GCAR_REPO"), os.environ.get("GCAR_WEIGHTS"))
    m, root = module.model, GF.need_raw(BP.NUSC)
    nusc = GtGenerator.light_nuscenes(root, GF.VERSION, scenes=names, cameras=GF.CAMERAS)
    conf = [OmegaConf.to_container(x, resolve=True) for x in (cfg.data.img_params, cfg.data.data_config.bev_aug_conf)]
    mean, base = (torch.from_numpy(x).cuda() for x in GF.basis())
    p = os.path.join(FOLDER, "train_ground.npy")
    shape = (len(toks), sum(FORM.values()), 200, 200)
    ground, put = rows_of(p, np.int8, shape)

    def cut(k, x):
        v = torch.einsum("chw,cn->nhw", x[0].float() - Z[f"{k}_mean"][:, None, None], Z[f"{k}_U"]) / Z[f"{k}_unit"][:, None, None]
        return v.round().clamp(-127, 127).to(torch.int8)

    @torch.no_grad()
    def source(todo):
        data = torch.utils.data.DataLoader(GF.GcarData(nusc, todo, *conf), batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=GF.collate)
        for row, b in enumerate(data, len(toks) - len(todo)):
            batch = dict(image=b["image"].cuda(), lidar2img=b["lidar2img"].cuda(), radar_points=[r.cuda() for r in b["radar_points"]])
            c, r = m.forward_features_camera(batch), m.forward_features_radar(batch)
            c = m.gs_render_image(c["features"], c["centers"], c["covariances"], c["opacities"])[0]
            r = m.gs_render_radar(r["features"], r["centers"], r["covariances"], r["opacities"])[0]
            dec = m.decoder(m.fuser(c, r))
            out = m.head(dec)
            put(row, torch.cat([cut("cam", c), cut("rad", r)]).cpu().numpy())                                         # the network's own layout: what `fuser` reads
            if (row + 1) % 100 == 0 or row + 1 == len(toks):
                os.fsync(ground.fileno())
            got = dict(dec32=GF.project(dec[0].float(), mean, base), logit7=torch.cat([out[k] for k in GF.LAYERS], 1)[0].float())
            yield {g: GF.to_lane_layout(v).half().cpu().numpy() for g, v in got.items()}
    GF.write_part(FOLDER, "train", toks, source)


def normed():
    """row -> the 39 normalised features, as `lane_tok_data.TokData` gives them"""
    assert os.path.exists(os.path.join(FOLDER, "train_tokens.json")) and not os.path.exists(os.path.join(FOLDER, "train.extracting")), "the features are not complete: `feats` again"
    maps = [np.load(os.path.join(FOLDER, f"train_{g}.npy"), mmap_mode="r") for g in GF.GROUPS]
    mean, std = (v[:39, None, None] for v in FR.norm_stats())
    return lambda i: torch.from_numpy(((np.concatenate([np.asarray(m[i], np.float32) for m in maps]) - mean) / std).astype(np.float16))


def check(a):
    """two extractions of one frame: the bars are the table of `net/prep/foundation/README.md` (new against new: dec32 mean difference 0.016 .. 0.020, correlation of the worst channel 0.989 .. 0.997; logit7 0.046 .. 0.057, 0.9985)"""
    names, toks = frames_of()
    at, of = {t: i for i, t in enumerate(toks)}, {x["token"]: x["scene_token"] for x in tab("sample")}
    with open(os.path.join(a.folder, "front_tokens.json")) as fh:
        other = json.load(fh)
    by = {}
    for i, t in enumerate(other):
        if t in at:
            by.setdefault(of[t], []).append(i)
    pick = [v[len(v) // 2] for v in by.values()]
    for g in GF.GROUPS:
        x, y = np.load(os.path.join(a.folder, f"front_{g}.npy"), mmap_mode="r"), np.load(os.path.join(FOLDER, f"train_{g}.npy"), mmap_mode="r")
        u, v = (np.stack([np.asarray(m[i], np.float32) for i in ii]) for m, ii in ((x, pick), (y, [at[other[i]] for i in pick])))
        c = [float(np.corrcoef(u[:, k].ravel(), v[:, k].ravel())[0, 1]) for k in range(u.shape[1])]
        print(f"{g}: {len(pick)} frames, one a scene | mean |difference| {np.abs(u - v).mean():.3f} | correlation per channel: median {np.median(c):.4f}, worst {min(c):.4f} | worst frame "
              f"{min(np.corrcoef(p.ravel(), q.ravel())[0, 1] for p, q in zip(u, v)):.4f}", flush=True)


def states(a):
    names, toks = frames_of()
    x, P = normed(), CR._poses(toks, names)
    path, meta = (os.path.join(FOLDER, f"{CR.SIGNATURE}.{e}") for e in ("npy", "json"))
    assert not os.path.exists(meta), f"{meta} exists"
    fh, put = rows_of(path + ".part", np.float16, (len(toks), CR.PACKED, 200, 200))
    done = 0
    for i, r in CR.recursion(P, lambda i: CR.at_1m(x(i))):
        put(i, CR.pack(r).half().numpy())
        done += 1
        if done % 500 == 0:
            print(done, "of", len(toks), flush=True)
    assert done == len(toks)
    os.fsync(fh.fileno())
    fh.close()
    os.replace(path + ".part", path)
    with open(meta, "w") as fh:
        json.dump(dict(CR.MADE_BY, split=f"more_{NAME}", rows=list(range(len(toks)))), fh)
    print("written", path)


def tables(a):
    from multiprocessing import get_context

    from lane_center.net.prep import lane_tok_data as TD
    from lane_center.net.prep import more_frames as MF
    like = TD.TokData("train", res=2.0, feats=False)
    m = MF.MoreData.__new__(MF.MoreData)                                     # the set without its features: only the tables are asked for
    m.tokens = frames_of()[1]
    for k in ("res", "splits", "refined", "intersections", "dir"):
        setattr(m, k, getattr(like, k))
    with open(LIST, encoding="utf-8") as fh:
        scenes = set(json.load(fh)[NAME]["scenes"])
    city = {x["token"]: x["location"] for x in tab("log")}
    of = {s["token"]: city[s["log_token"]] for s in tab("scene")}
    of = {x["token"]: of[x["scene_token"]] for x in tab("sample")}
    t0, rows = time.time(), {}
    for name, d in (("TRAIN", like), ("more", m)):
        global _one
        _one = lambda i, d=d: (lambda t: (len(t["pos"]), len(t["src"]), int((np.bincount(t["src"], minlength=1) > 1).sum()), bool(np.isfinite(t["pos"]).all())))(d.table(i))  # noqa: E731
        ii = range(0, len(d.tokens), 1 if name == "more" else 4)
        with get_context("fork").Pool(a.workers) as pool:
            got = []
            for j, v in enumerate(pool.imap(_call, ii, chunksize=16)):
                got.append(v)
                if (j + 1) % 2000 == 0:
                    print(name, j + 1, f"{time.time() - t0:.0f} s", flush=True)
        for i, v in zip(ii, got):
            rows.setdefault((name, of[d.tokens[i]]), []).append(v)
    print(len(scenes), "scenes; per frame: nodes, links, forks (the median and the share of frames without a node)")
    for k, v in sorted(rows.items()):
        v = np.array(v, float)
        print(f"{k[0]:6s}{k[1]:26s}{len(v):6d} frames  nodes {np.median(v[:, 0]):5.0f}  links {np.median(v[:, 1]):5.0f}  forks {v[:, 2].mean():5.2f}  empty {np.mean(v[:, 0] == 0):.4f}  finite {v[:, 3].all()}", flush=True)


def _call(i):
    return _one(i)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("list", "feats", "check", "states", "tables"))
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(3)
    dict(list=make_list, feats=feats, check=check, states=states, tables=tables)[a.what](a)


if __name__ == "__main__":
    sys.exit(main())
