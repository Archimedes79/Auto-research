"""The flag rule of `ties.py` on the DELIVERED lane graph of a run (the run's dump at its own decode, links only, no node is removed). Diagnostic, no record.

    python3 -m research py lane_center <this> <run> [<run> ...]
"""
import importlib.util
import json
import os
import pickle
import sys

import numpy as np

from lane_center.evaluation import adapter as AD
from lane_center.evaluation import jtoken_eval as E
from lane_center.net.model import lane_readout as RO
from lane_center.training import bflc_paths as BP

_spec = importlib.util.spec_from_file_location("ties", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ties.py"))
ties = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ties)
ties.TRIM = 0.0                                   # links only: the nodes of the delivered graph stay


def main(runs):
    for run in runs:
        net = BP.resolve(run)
        frames = AD.frames_of("val", AD.gt_splits(net))
        with open(os.path.join(net, "config.json"), encoding="utf-8") as f:
            d = json.load(f)["decode"]
        with open(os.path.join(net, "token_val_live.pkl"), "rb") as f:
            dump = {x["token"]: x for x in pickle.load(f)["frames"]}
        preds, gated, links, cut = [], [], 0, 0
        for fr in frames:
            rec = dump[fr.token]
            t = rec["tokens_np"]
            p = RO.graph(t, rec, t["valid"], RO.Decode(**d))
            lk = p["links"]
            g = dict(pts=np.asarray(p["nodes"]["pos"], float), edges=np.stack([lk["src"], lk["dst"]], 1).astype(int).reshape(-1, 2))
            keep = {tuple(e) for e in ties.gate(g, t)["edges"].tolist()}
            mask = np.array([(int(a), int(b)) in keep for a, b in g["edges"]], bool)
            preds.append(p)
            gated.append(dict(p, links={k: (v if v is None else np.asarray(v)[mask]) for k, v in lk.items()}))
            links += len(mask)
            cut += int((~mask).sum())
        print(run, "decode", d, "links", links, "cut", cut, flush=True)
        for name, pp in (("as delivered", preds), ("tie only with a flag", gated)):
            num = E.score_preds(pp, frames, log=lambda *a, **k: None)["graph"]
            print("%-22s topo F1 %.4f  junction F1 %.4f (P %.3f R %.3f)  F1@1.0 %.4f  lanes %.4f  dup %.4f"
                  % (name, num["topo_F1"], num["junction_F1"], num["junction_P"], num["junction_R"], num["F1@1.0"], num["lanes_found"], num["dup_frac"]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
