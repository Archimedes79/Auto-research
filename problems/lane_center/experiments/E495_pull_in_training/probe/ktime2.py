import os, time
S = "/mnt/c/Linux/auto-research-data/runs/lane_center/_scratch/E495"
exec(open(os.path.join(S, "ktime.py")).read().split("with torch.no_grad():")[0])
span, seen = {K: [] for K in nets}, {}
for K, net in nets.items():
    t0 = []

    def pre(m, a, K=K, t0=t0):
        torch.cuda.synchronize()
        seen[K] = next(v["e"].shape[1] for v in a if isinstance(v, dict) and "e" in v)
        t0.append(time.perf_counter())

    def post(m, a, o, K=K, t0=t0):
        torch.cuda.synchronize()
        span[K].append((time.perf_counter() - t0.pop()) * 1e3)

    net.head.register_forward_pre_hook(pre)
    net.head.register_forward_hook(post)
with torch.no_grad():
    for rep in range(5):
        for x in xs:
            for K, net in nets.items():
                net(x)
print("tokens the attention head got:", seen)
print("median ms of the attention head alone:  " + "  ".join(f"K {K}: {st.median(v[24:]):.2f}" for K, v in span.items()))
