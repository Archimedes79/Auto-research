"""E495, delivery reference (diagnostic, no record): a stored base v2 run with the pull set for delivery alone (before the merge and the close-token step), no
training, against its own stored delivery. VAL."""
import argparse, json, os, pickle, time
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max", type=int, default=0)
a = ap.parse_args()
torch.set_num_threads(2)

from lane_center.training import bflc_paths as BP
from lane_center.net.model import lane_net as LN, qsnap as QS, lane_readout as RO
from lane_center.net.prep import lane_live_data as LLD
from lane_center.evaluation import lane_dump as DU, jtoken_eval as JE, qgraph_eval as QE

t00 = time.time()
path = os.path.join(BP.RUNS, a.run, "model.pt")
kw = DU.cache_kw(LN.load_checkpoint(path)["args"])
ds = DU.open_cache("val", kw["seed"], kw["ident"])
idx = DU.sample(len(ds), "val", 1)[: a.max or None]
decode = RO.Decode(**json.load(open(os.path.join(BP.RUNS, a.run, "config.json"), encoding="utf-8"))["decode"])
data = LLD.LiveData("val", kw["seed"], kw["ident"], tables=True)
frames_all = JE.frames_of("val", ds)
frames = [frames_all[int(i)] for i in idx]
stored = pickle.load(open(os.path.join(BP.RUNS, a.run, "token_val_live.pkl"), "rb"))
assert stored["meta"]["idx"][: len(idx)] == idx.tolist()
net = LN.LaneNet.from_checkpoint(path, device="cuda", K=ds.K)[0]
assert net.pull is None and net.nms is not None and net.out_snap is not None and net.chain is None
pull = {k: net.out_snap[k] for k in QS.KEYS}
preds = dict(stored=[RO.graph(f["tokens_np"], f, np.asarray(f["tokens_np"]["valid"], bool), decode) for f in stored["frames"][: len(idx)]], deliv=[])


def forward(ii):
    x = torch.stack([data[int(i)]["x"] for i in ii]).cuda()
    with torch.no_grad():
        return net.graph(x, decode)


check = idx[: min(8, len(idx))]
again = [g for c in range(0, len(check), 4) for g in forward(check[c:c + 4])]                 # the launcher's check: the unchanged network delivers what is stored
n_a, n_s = [len(g["nodes"]["pos"]) for g in again], [len(g["nodes"]["pos"]) for g in preds["stored"][: len(check)]]
print(f"{a.run}: {len(idx)} frames; unchanged network vs stored, nodes a frame on {len(check)} frames: {n_a} vs {n_s}", flush=True)
assert abs(sum(n_a) - sum(n_s)) <= 0.02 * sum(n_s), "the script does not reproduce the stored delivery"
net.pull = net.b.pull = pull
for c in range(0, len(idx), 4):
    preds["deliv"] += forward(idx[c:c + 4])
    if (c // 4) % 40 == 0:
        print(f"  {c + 4}/{len(idx)} frames, {time.time() - t00:.0f} s", flush=True)
del net
torch.cuda.empty_cache()
quiet = lambda *x, **k: None  # noqa: E731
sc, res = {}, dict(run=a.run, frames=len(idx), pull=pull, scores={})
for v in ("stored", "deliv"):
    sc[v] = JE.score_preds(preds[v], frames, log=quiet)
    g = dict(sc[v]["graph"], **JE.junction_numbers(sc[v]["rec"]["graph"]))
    res["scores"][v] = {k: float(g[k]) for k in g if isinstance(g[k], (int, float, np.floating))}
    print(f"{v:<7} " + "  ".join(f"{k} {g.get(k, float('nan')):.4f}" for k in ("topo_F1", "junction_F1", "junction_P", "junction_R", "F1@1.0", "lanes_found", "dup_frac", "vert100_dp")) + f"  ({time.time() - t00:.0f} s)", flush=True)
pg = QE.paired(sc["deliv"]["rec"], sc["stored"]["rec"], frames)
pj = JE.paired_junction(sc["deliv"]["rec"], sc["stored"]["rec"], frames)
res["paired"] = json.loads(json.dumps(dict({k: pg[k] for k in ("topo_F1", "F1@1.0", "lanes_found") if k in pg}, junction_F1=pj["junction_F1"]), default=float))
print("deliv - stored: " + "  ".join(f"{k} {d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]" for k, d in res["paired"].items()), flush=True)
tag = f"{a.run}_{len(idx)}"
json.dump(res, open(os.path.join(a.out, f"deliv_{tag}.json"), "w"), indent=1)
pickle.dump({v: sc[v]["rec"] for v in sc}, open(os.path.join(a.out, f"deliv_recs_{tag}.pkl"), "wb"))
print(f"done, total {time.time() - t00:.0f} s", flush=True)
