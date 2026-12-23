"""a stand-in of a trained E499 run (before the training): E489.tracer_s0's checkpoint with the carried state's entrance at zero and `b_args['carried']`, saved as <runs>/_scratch/E499/standin/model.pt; whatever
reads it (predict, state_off.py, road_eval) must give E489.tracer_s0's result, through the new input path. A diagnostic; the folder goes with the experiment's scratch"""
import argparse, os, pickle, shutil, numpy as np, torch
from lane_center.net.model import lane_net as LN, pyramid as PY
from lane_center.net.prep import carried as CR
from lane_center.training import bflc_paths as BP
src, dst = os.path.join(BP.RUNS, "E489.tracer_s0"), os.path.join(BP.SCRATCH, "E499", "standin")
ck = LN.load_checkpoint(os.path.join(src, "model.pt")); w = ck["b_state"]["pyr.stem.0.weight"].shape[0] if "pyr.stem.0.weight" in ck["b_state"] else 48
ck["b_state"].update({"pyr.past.weight": torch.zeros(w, PY.PAST, 3, 3), "pyr.past.bias": torch.zeros(w)}); ck["b_args"] = dict(ck["b_args"], carried=CR.SIGNATURE); ck["args"] = dict(ck["args"], carried=CR.SIGNATURE)
os.makedirs(dst, exist_ok=True); torch.save(ck, os.path.join(dst, "model.pt")); shutil.copy(os.path.join(src, "config.json"), dst)
off = os.path.join(BP.SCRATCH, "E499", "standin_off"); os.makedirs(off, exist_ok=True); shutil.copy(os.path.join(src, "model.pt"), off); shutil.copy(os.path.join(src, "config.json"), off)      # the control itself beside it
from lane_center.evaluation import lane_predict as LPR
got = []
for d in ("standin_off", "standin"):                                                         # the predict step's own dump, CPU, 15 VAL frames
    p = LPR.dump(argparse.Namespace(run=f"_scratch/E499/{d}", seed=0, split="val", every=60, max=None, live=True, bs=None, cpu=True)); got.append(pickle.load(open(p, "rb")))
def same(a, b):
    if isinstance(a, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(map(same, a, b))
    return np.array_equal(a, b, equal_nan=True) if isinstance(a, np.ndarray) and a.dtype.kind == "f" else bool(np.all(a == b))
print("frames", len(got[0]["frames"]), "| the dump through the state's path equals the control's:", same(got[0]["frames"], got[1]["frames"]), "|", got[1]["meta"]["b_source"]["arch"])
