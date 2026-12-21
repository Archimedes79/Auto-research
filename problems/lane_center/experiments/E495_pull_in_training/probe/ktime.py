import json, os, time, statistics as st
import torch
from lane_center.training import bflc_paths as BP
from lane_center.net.model import lane_net as LN
from lane_center.net.prep import lane_live_data as LLD
from lane_center.evaluation import lane_dump as DU
path = os.path.join(BP.RUNS, "E479.a_s0", "model.pt")
kw = DU.cache_kw(LN.load_checkpoint(path)["args"])
ds = DU.open_cache("val", kw["seed"], kw["ident"])
idx = DU.sample(len(ds), "val", 1)[:24]
data = LLD.LiveData("val", kw["seed"], kw["ident"], tables=True)
xs = [data[int(i)]["x"][None].cuda() for i in idx]
nets = {K: LN.LaneNet.from_checkpoint(path, device="cuda", K=K)[0].eval() for K in (512, 416, 384)}


def timed(f):
    torch.cuda.synchronize()
    t = time.perf_counter()
    f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3


with torch.no_grad():
    for net in nets.values():
        for x in xs[:8]:
            net.delivered(*net(x)[::-1])
    ms = {K: [] for K in nets}
    pyr, node = [], []
    for rep in range(6):
        for x in xs:
            for K, net in nets.items():
                ms[K].append(timed(lambda: (lambda o: net.delivered(o[1], o[0]))(net(x))))
            net = nets[512]
            pyr.append(timed(lambda: net.pyramid(x)))
            P = net.pyramid(x)
            node.append(timed(lambda: net.tokens(x, P=P)))
print("median ms a frame, batch 1, eager: " + "  ".join(f"K {K}: {st.median(v):.2f}" for K, v in ms.items()) + f"  | pyramid {st.median(pyr):.2f}  node head + tokens {st.median(node):.2f}")
