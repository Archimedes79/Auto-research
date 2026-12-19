"""The lane path of one frame replayed as a CUDA graph: the same kernels as the eager forward, in the same order, launched by one call.

    fast = Replay(net, x.shape)           # net: a `lane_net.LaneNet` in eval mode on a GPU; the shape of its input (B, 39, 200, 200)
    d = fast(x)                           # the delivered tokens (`LaneNet.delivered`) of x: the SAME tensors at every call, overwritten by the next one

Why: a forward of one frame is several hundred small kernels; launched one by one from Python they cost more host time than GPU time (2026-12-18, E479.a on a
loaded host: 40 ms eager, 13 ms replayed). A CUDA graph records the kernels once and launches them again with one call. Nothing is computed differently:
the outputs are bit for bit the eager ones (`check`, which the predict step asserts on its warm-up frames before it times a replay).
What a captured path must not do: read a value back to the host, or make a tensor on the host and copy it over (an index list; a Python number is fine).
`qthin.soft_nms` picked its two flags by an index list until E488. `forward` here is the protocol of `lane_predict.measure_cost` (B' in the caller's
precision). A network with a map head (`amap`) reads a map per frame and is not replayed. Test: net/tests/test_replay.py (needs a GPU)."""
import numpy as np
import torch

from lane_center.net.model import lane_net as LN
from lane_center.net.model import road_readout as RR
from lane_center.net.prep import lane_live_data as LLD


def forward(net, x, bf16=True):
    """the timed path (`lane_predict.measure_cost`): tokens, head, delivery -> (the head's output, the delivered tokens)"""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        tk = net.tokens(x, float32=not bf16)[1]
        out = net.head(LN.head_batch(tk, None))
        return out, net.delivered(tk, out)


class Replay:
    """`forward` of a network for inputs of one shape, captured once. A graph holds the network's tensors, not their values: weights updated in place are read at
    the next replay, a network whose tensors are replaced needs a new Replay"""

    def __init__(self, net, shape, bf16=True):
        assert not net.training and next(net.parameters()).is_cuda, "a replay is the read-out of a network in eval mode on a GPU"
        assert not getattr(net.head, "amap", False), "a network that reads a map per frame is not replayed"
        self.net, self.bf16 = net, bf16
        self.x = torch.zeros(shape, device=next(net.parameters()).device)
        self.graph, (self.out, self.delivered) = captured(lambda: forward(net, self.x, bf16))

    def __call__(self, x):
        assert tuple(x.shape) == tuple(self.x.shape), f"this replay was captured for inputs of shape {tuple(self.x.shape)}, not {tuple(x.shape)} (a copy would broadcast)"
        self.x.copy_(x)
        self.graph.replay()
        return self.delivered


def captured(run):
    """`run()` three times on a side stream (the warm-up of torch's own recipe: cuDNN picks its kernels there), then once under a CUDA graph -> (the graph,
    what `run` returned in it: the tensors every replay overwrites)"""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    return graph, out


def road_forward(net, x, seed):
    """the network part of the tracer's read-out (`LaneNet.roads`): pyramid, road head, the maps a tracker step reads, the entry heat with its maxima, and the
    node stage's tokens (whose split and merge nodes a decode with `marks` reads; tok: as a road head that reads the tokens reads them in every step,
    `RoadHead.token_cache` of the tokens before the close-token step of the delivery, None for another head) -> dict of device tensors"""
    with torch.no_grad():
        P = net.pyramid(x)
        maps, feat = net.road(P)
        heat, peak = RR.entry_peaks(maps, seed)
        reads = net.road.read is not None
        raw = net.tokens(x, P=P, nms=not reads)[1]
        tk = net.mark_tokens(x, P, net.thinned(raw) if reads else raw)
        return dict(maps=maps, feat=feat, pm=net.road.sampled(maps, feat), heat=heat, peak=peak, tk={k: tk[k] for k in LLD.HOST_KEYS},
                    tok=net.road.token_cache(raw) if reads else None)


class Roads:
    """the tracer's graphs (`LaneNet.roads`) with the network part replayed as a CUDA graph, for inputs of one shape: `Roads(net, x.shape)(x, decode)`. The
    tracker's steps are graphs already (`road_readout.Stepper`); the seeds, the bookkeeping of the traces and the join stay on the host. The same graphs as
    the eager path, node for node (`roads_check`). The node stage is part of the captured graph whether or not the decode has marks"""

    def __init__(self, net, shape, seed=RR.DECODE["seed"]):
        assert net.road is not None and not net.training and next(net.parameters()).is_cuda, "the read-out of a network with a road head, in eval mode on a GPU"
        self.net, self.seed = net, seed
        self.x = torch.zeros(shape, device=next(net.parameters()).device)
        self.graph, self.o = captured(lambda: road_forward(net, self.x, seed))

    def __call__(self, x, d=RR.DECODE):
        assert d["seed"] == self.seed, "the seed threshold is part of the captured graph"
        assert tuple(x.shape) == tuple(self.x.shape), f"this replay was captured for inputs of shape {tuple(self.x.shape)}, not {tuple(x.shape)} (a copy would broadcast)"
        self.x.copy_(x)
        self.graph.replay()
        o = self.o
        marks = self.net.marks(None, None, d["marks"]["thr"], o["tk"]) if d["marks"] and not RR.own_source(d) else None
        return RR.decode(self.net.road, o["maps"], o["feat"], d, marks, o["pm"], RR.host_maps(o["maps"], o["heat"], o["peak"]), o["tok"])


def roads_check(net, fast, x, d):
    """the frames of x whose graph from the replay is not the eager one (`LaneNet.roads`), node for node and edge for edge -> their indices"""
    same = lambda a, b: all(np.array_equal(a[k], b[k]) for k in ("pts", "edges"))  # noqa: E731
    return [f for f, (a, b) in enumerate(zip(net.roads(x, d), fast(x, d))) if not same(a, b)]


def differing(a, b):
    """the keys of two dicts whose tensors are not bit for bit equal (NaN counts as equal to NaN)"""
    held = lambda d: {k: v for k, v in d.items() if torch.is_tensor(v)}  # noqa: E731
    a, b = held(a), held(b)
    flat = lambda t: torch.nan_to_num(t.float(), nan=-7e33, posinf=7e33, neginf=-7e33)  # noqa: E731
    return sorted(k for k in set(a) | set(b) if k not in a or k not in b or a[k].shape != b[k].shape or not torch.equal(flat(a[k]), flat(b[k])))


def check(net, fast, x):
    """the replay of x against the eager forward -> the outputs that differ (the head's, then the delivery's), [] when none does"""
    out, d = forward(net, x, fast.bf16)
    eager = [{k: v.clone() for k, v in part.items() if torch.is_tensor(v)} for part in (out, d)]
    fast(x)
    return differing(eager[0], fast.out) + differing(eager[1], fast.delivered)
