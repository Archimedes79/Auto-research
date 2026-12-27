"""Graphs of this problem under a published nuScenes protocol, scored by the suite `NuscenesCompare` (its README.md: the protocol, the setup, what a number
says). Here is only what the suite cannot know: which frames this problem may score, where its outputs are, and how one of its graphs is read. Plan:
`PLAN_nuscenes_protocol.md`, stage A. Every number is a diagnostic beside the papers: it feeds no verdict.

    python3 -m research py lane_center -m lane_center.tools.protocol.compare ceiling --split train --every 40   our score ground truth against the protocol's
    python3 -m research py lane_center -m lane_center.tools.protocol.compare run RUN [RUN ...]                  the delivered graphs of lane runs (stored VAL dump, run's decode)
    python3 -m research py lane_center -m lane_center.tools.protocol.compare road runs/<run>/<folder>/road_val.pkl [...]    road graphs of `road_eval` (the tracer's)
    python3 -m research py lane_center -m lane_center.tools.protocol.compare table                             every result of the folder beside the published rows
    python3 -m research py lane_center -m lane_center.tools.protocol.compare truth --split val                 only build and keep the protocol's ground truth

Frames: the rows of `data/splits.json` of TRAIN or VAL (`--every N`: every N-th). TEST is a holdout: the split is refused here, and its frames are put on
the suite's closed list of this machine (`holdout`): the rows of the VAL part's token file that are not VAL rows, and every key frame of the TEST scenes.
So a mix-up of rows is refused by the suite too, and so is a file of graphs given to the suite's own command line. One thing cannot be kept apart: the
score ground truth of the VAL part is one file that holds the TEST rows as well (the scorer's own reader loads it the same way), so `ceiling --split val`
loads it whole and takes the VAL rows from it; no TEST row is looked at, converted or scored. A run's graphs come through the scorer's own reader of the
stored VAL dump (`LaneSubject(net, "val")`).

Our graphs are in the lane frame (the ego pose at the CAM_FRONT key frame, x right, y forward), which is the suite's `ego:CAM_FRONT`, and are scored with
the vertices they have (`--spacing` rewrites them: a sensitivity reading). Results: `<runs>/protocol_cgnet/<name>.json` (`--out`). `--stand-in`: match
without the package rtree; such a result is marked and is not the protocol's number. CPU only; a frame takes 2 to 20 s, the largest junctions more."""
import argparse
import json
import os
import pickle
import sys

from NuscenesCompare import Benchmark

from lane_center.training import bflc_paths as BP

SPLITS = {"train": ("train_tokens.json", "graph_gt_train.pkl"), "val": ("val_tokens.json", "graph_gt_val.pkl")}
OUT = os.path.join(BP.RUNS, "protocol_cgnet")
FRAME = "ego:CAM_FRONT"                                   # the lane frame of this problem, in the suite's words
NETWORK = "camera + radar on a frozen GaussianCaR, trained on 212 of the 700 training scenes"
HOLDOUT = "the TEST holdout of lane_center (problems/lane_center/data/splits.json)"


def _json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def frames(split, every=1):
    """-> [(sample token, row)] of a split in the order of data/splits.json; only TRAIN and VAL can be named"""
    if split not in SPLITS:
        raise SystemExit(f"split {split!r}: train or val (TEST is a holdout: none of its rows is taken here)")
    rows = [int(r) for r in _json(os.path.join(BP.ROOT, "data", "splits.json"))[split]][::every]
    tokens = _json(os.path.join(BP.B123, "feats", SPLITS[split][0]))
    return [(tokens[r], r) for r in rows]


def closed():
    """the sample tokens of the holdout: the rows of the VAL part's token file that are not VAL rows (that file also holds the TEST rows). Only the tokens
    are read, to hand them to the suite as what it must refuse"""
    val = {int(r) for r in _json(os.path.join(BP.ROOT, "data", "splits.json"))["val"]}
    return [t for r, t in enumerate(_json(os.path.join(BP.B123, "feats", SPLITS["val"][0]))) if r not in val]


def holdout(stand_in=False, store=None):
    """the suite with this problem's holdout closed, for this call and on this machine (the suite's <store>/closed.json): the TEST rows, and every key
    frame of the TEST scenes, also one that is no row of the data set. Only tokens and scene names are read for it"""
    rows = closed()
    bench = Benchmark(closed=rows, stand_in=stand_in, store=store)
    bench.close(rows, HOLDOUT)
    bench.close_scenes(_json(os.path.join(BP.ROOT, "data", "splits.json"))["scenes"]["test"], HOLDOUT)
    return bench


def as_graph(raw):
    """a graph of this problem (pts: polylines in the lane frame, edges: the end of piece i goes on at the start of piece j) as the suite takes it"""
    return dict(lines=raw["pts"], links=raw["edges"])


def score_set(bench, name, raw, fr, a, note):
    """the graphs `raw` ({token: dict(pts, edges)}) of the frames -> the suite's result, written to `a.out`"""
    tag = f"{name}_{a.split}" + (f"_every{a.every}" if a.every > 1 else "") + (f"_sp{a.spacing:g}" if a.spacing else "")
    return bench.score({t: as_graph(raw[t]) for t, _ in fr}, tag, frame=FRAME, tokens=[t for t, _ in fr], spacing=a.spacing, workers=a.workers, out=a.out,
                       note=note, replace=True, say=lambda text: print(text, flush=True))      # the tag names the run and the frames: the same thing again


def delivered(net, fr):
    """the delivered graph of every frame of a lane run as the scorer builds it: the stored dump at the run's decode, the read-out, inside the scorer's lattice"""
    from lane_center.evaluation import adapter as A
    from lane_center.evaluation import qgraph_eval as QE
    from lane_center.net.prep import qtargets as QT
    preds = A.LaneSubject(net, "val").preds
    with QT.lattice(A.LATTICE):
        return {t: QE.to_raw(QE.readout(preds[t], 0.5, 0.5)[0]) for t, _ in fr}


def score_truth(split):
    """our score ground truth by row (the file of the VAL part also holds the TEST rows: only the rows of the split are taken from it)"""
    with open(os.path.join(BP.B123, SPLITS[split][1]), "rb") as f:
        return pickle.load(f)


def results(out):
    """the result files of the suite in a folder, by name (anything else there is left alone)"""
    found = []
    for name in sorted(os.listdir(out)) if os.path.isdir(out) else ():
        if name.endswith(".json"):
            d = _json(os.path.join(out, name))
            if isinstance(d, dict) and d.get("suite") == "NuscenesCompare":
                found.append(os.path.join(out, name))
    return found


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("ceiling", "run", "road", "table", "truth"))
    p.add_argument("items", nargs="*", help="run: lane run folders (runs/...); road: road_val.pkl files of road_eval")
    p.add_argument("--split", default="val")
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--spacing", type=float, default=None, help="rewrite every piece with a vertex every so many metres (default: the graph's own vertices)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default=OUT)
    p.add_argument("--stand-in", action="store_true")
    a = p.parse_args(argv)
    if a.what in ("run", "road") and not a.items:
        p.error(f"{a.what}: name at least one " + ("run folder" if a.what == "run" else "road_val.pkl"))
    if a.every < 1:
        p.error("--every: 1 or more")
    if a.what == "table":
        print(Benchmark.table(results(a.out)))
        return 0
    fr = frames(a.split, a.every)
    bench = holdout(a.stand_in)
    if a.what == "truth":
        truth = bench.truth([t for t, _ in fr], a.workers, say=lambda text: print(text, flush=True))
        print(f"{a.split}: {len(fr)} frames in {len({r['scene'] for r in truth.values()})} scenes, {sum(r['graph'] is None for r in truth.values())} without a "
              "lane in the protocol's patch")
    elif a.what == "ceiling":
        ours = score_truth(a.split)
        score_set(bench, "our_truth", {t: ours[r] for t, r in fr}, fr, a, "the score ground truth of lane_center, converted: the ceiling of the convention")
    elif a.what == "run":
        if a.split != "val":
            raise SystemExit("run: the stored dumps that are read are those of VAL")
        for item in a.items:
            net = BP.resolve(item)
            score_set(bench, os.path.basename(os.path.normpath(net)), delivered(net, fr), fr, a, NETWORK)
    elif a.what == "road":
        from lane_center.evaluation import road_score as RS
        for item in a.items:
            path = BP.resolve(item)
            with open(path, "rb") as f:
                graphs = pickle.load(f)
            parts = os.path.normpath(path).split(os.sep)
            score_set(bench, "road_" + "_".join(parts[-3:-1]), {t: RS.chains(graphs[t]) for t, _ in fr}, fr, a, NETWORK + "; the road graph of road_eval")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
