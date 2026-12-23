"""the operating point of the control: E489.tracer's stored dumps decoded again at other thresholds of the short links (the delivery layers keep theirs), VAL, the problem's scorer"""
import argparse, json, os, sys, dataclasses, numpy as np
from lane_center.evaluation import adapter as AD, lane_dump as DU, qgraph_eval as QE
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import qtargets as QT
from lane_center.training import bflc_paths as BP
run, thrs = sys.argv[1], [float(x) for x in sys.argv[2].split(",")]
net = os.path.join(BP.RUNS, run); cfg = json.load(open(net + "/config.json")); frames = AD.frames_of("val", AD.gt_splits(net)); by = {f.token: f for f in frames}
r = DU.read_dump(argparse.Namespace(run=run, seed=cfg["seed"], split="val", live=True, every=1), BP.RUNS, 0); D = RO.Decode(**cfg["decode"])
for t in thrs:
    preds, links = {}, 0
    for i, f in enumerate(r["fr"]):
        d = RO.decode_variant(f, r["valid"][i], t, D.keep_thr, D.none_gate, D.link_thr_long); preds[f["token"]] = RO.frame_prediction(r["toks"][i], d, "rec", D.keep_thr)
        L = preds[f["token"]]["links"]; links += len(next(iter(L.values()))) if isinstance(L, dict) else len(L)
    with QT.lattice(AD.LATTICE): out, _ = QE.score_frames([preds[f.token] for f in frames], frames, records=True, lean=True)
    g = out["graph"]; print(run, "short %.2f" % t, "links/frame %.1f" % (links / len(frames)), {k: round(float(g[k]), 4) for k in ("topo_F1", "junction_F1", "junction_P", "junction_R", "lanes_found", "dup_frac") if k in g}, flush=True)
