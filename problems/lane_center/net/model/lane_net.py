"""The lane network as ONE module: the frozen GaussianCaR features of a frame -> the lane head B' (`qgraph.QGraph`: pyramid, node head, Matrix-NMS
layer; its link, section and assignment heads ride in the checkpoint for stage 0) -> the K cells with the largest existence as tokens -> the token
head (`jtoken.JTokenHead`) -> the delivered graph (`lane_readout`). The trainers, the predict step, the token cache and the evaluation build, load and
run the network here and nowhere else. A network may carry a road head (`road.RoadHead`, D199): a second output, the road-level graph (`road_readout`),
read from the coarse levels of the same pyramid; it changes nothing of the lanes (`outputs`; checkpoint keys `road_state`, `road_args`).

    net, ck = LaneNet.from_checkpoint("<run>/model.pt")        # stage 2 (state, b_state, b_args, args); stage 1 (state, args) with b_run=<its B' run>
    # a run whose args hold output_snap (`qsnap.OUT_KEYS`) moves what it delivers, after the wiring (`LaneNet.delivered`: the head reads the tokens unmoved);
    # one with token_nms (`qthin.NMS_KEYS`) lowers the existence of tokens that a stronger one covers along the lane, before the head (`qthin.soft_nms`);
    # one with tok_sigma gives every token a scale across its line (`out["btok"]`), with fuse (`chain_of`) the delivered positions are fused to the more certain
    # neighbour along the short links (`LaneNet.fused`, after the head, before the snap), `delivered` then carries the fused and the head's scale (btok, btok0)
    net = LaneNet(load_b("<runs>/e292_a_s0"), build_head(args), K=512, train_nodes=True)     # from the parts
    b = build_b(args)                                          # a new B' of a stage-0 run's args (training/train/qgraph_train.py)
    no, tk = net.tokens(x)                                     # x (B, 39, 200, 200) -> the node-stage outputs and the K tokens, graph kept
    out, tk = net(x)                                           # the head's output on the live tokens
    preds = net.graph(x, decode)                               # the delivered graph of every frame (qformat predictions), no_grad
    both = net.outputs(x)                                      # with a road head: dict(lanes, roads) from one pyramid pass
    batch = net.labelled(tk, tables, token, row, gate)         # the head's training batch of live tokens (`lane_live_data.live_batch`)
    net.head.parameters(), net.node_params(), net.pyr_params()  # the three groups of the optimiser and of the clip

Freezing: B' is frozen except its node head (`train_nodes`) and, with `train_pyr`, its pyramid; B' stays in eval mode except the node head, which
follows the module; the pyramid runs under no_grad unless `train_pyr`. B' runs in float32, also inside a trainer's bf16 autocast (as the token cache).
Tokens (`live_tokens`): `lane_tokcache.select_tokens` (a stable argsort by the existence logit: an index choice, every gather keeps the graph), `tok`
rounded to float16 as the cache stores it, the gradient passed straight through. On the GPU at batch 4 the tokens equal the cache bit for bit.
Head: the champion's architecture `ARCH`; `build_head` reads live_inputs and the soft output layers of a run's args. Options that no longer exist
(`REMOVED`: the tag that keeps their code -> option -> the value a stored run must hold) load when a run holds that value or nothing, another value is
refused with the option's name and the tag (`check_removed`; `qgraph.from_args` does the same for B').
Checkpoints as the trainers write them: stage 1 `state` (the head) + `args`; stage 2 adds `b_state` (the whole `QGraph` state), `b_args` and `rec`; a
B' run `state` + `args`. Tests: net/tests/test_lane_net.py, net/tests/test_e2e_reach.py, net/tests/test_jtoken.py"""
import contextlib
import os

import torch
import torch.nn as nn

from lane_center.training import bflc_paths as BP
from lane_center.net.model import context as CX
from lane_center.net.model import jtok as JT
from lane_center.net.model import jtoken as JK
from lane_center.net.model import pyramid as PY
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.model import lane_readout as RO
from lane_center.net.prep import lane_tokcache as LC
from lane_center.net.model import qfuse as QF
from lane_center.net.model import qgraph as QG
from lane_center.net.model import qnodes as QN
from lane_center.net.model import qsnap as QS
from lane_center.net.model import qthin as QTH
from lane_center.net.model import road as RD
from lane_center.net.model import road_readout as RR

ARCH_DEFAULTS = dict(none_weight=1.0, head_seed=None, live_inputs=False)   # what a run of before these options means (the head of the first build)
ARCH = dict(d=64, heads=4, layers=3, ffn=128)                               # the champion's architecture (the head of the first build), a constant since D117
# Options that no longer exist: the tag that keeps their code -> option -> the value a stored run must hold (or nothing): today's head and loss are then that
# run's (`check_removed`)
# D117
REMOVED = {"archive/jtoken-before-simplify-2026-11-17": dict(prior="none", teacher="none", init=None, token_drop=0.0, none_weight_near=None, **ARCH),
           # E376, E379, E381, E383 (K: the one cache's)
           "v1": dict(pos_loss="sum", distill_from=None, distill_weight=1.0, distill_sha256=None, noise_pos=0.0, noise_e=0.0, cache=None, K=512,
                      # E392, E395
                      rounds=0, wire_weight=0.0, msg="real", pos_head=False, curve_w=0.0, node_w=0.0),
           # E399.thin (TIE): a hard token cut
           "archive/e399-thinning-2026-11-28": dict(min_e=None),
           # E432 (TIE): the head's reads of the pixel maps; the map snap of the tokens before the head (D167 took the snap after it)
           "lane_center/E436": dict(pix=0, token_snap=None),
           # E498, E501 (no gain that both seeds hold, headings turned on one): both ends of a short link choose
           "lane_center/E501": dict(mutual=0)}


def check_removed(args, where):
    """a run's args that hold an option of REMOVED at another value than the one named there are refused: that head or loss no longer exists (the message names
    the options and the tag that keeps them)"""
    for tag, options in REMOVED.items():
        held = {k: args[k] for k, v in options.items() if args.get(k) not in (None, v)}
        assert not held, f"{where}: {held}: options that no longer exist (the tag {tag} keeps them)"


def to_device(b, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def build_head(args, width=48):
    """the head of a run's args (live_inputs and the soft output layers skip_suppress (E399), close_gaps (E420), open_ends (E490), fork_gate (E423),
    refine_positions (E424): absent = the default; the architecture `arch`; E469: node_d, ctx_append): the one place that builds it, for the trainer, `load_model` and the stage-2 trainer.
    width = the width of B''s pyramid (read with ctx_append only: the channels of the appended levels)"""
    levels = tuple(args.get("ctx_append") or ())
    d, heads, layers, ffn = arch(args)
    sigma = 0 if not args.get("tok_sigma") else (2 if args.get("sigma_pix") else 1)                  # the sigma chain: a scale per token, with the pixel scale as input when B''s pyramid has one
    return JK.JTokenHead(d=d, heads=heads, layers=layers, ffn=ffn, skip=args.get("skip_suppress"), gap=args.get("close_gaps"), fork=args.get("fork_gate"), refine=args.get("refine_positions"),
                         live_inputs=bool(args.get("live_inputs", ARCH_DEFAULTS["live_inputs"])), amap=bool(args.get("assign_map")),
                         amap_detach=bool(args.get("assign_detach")), road_fuse=args.get("ctx") == "road", sigma=sigma,
                         tok_d=args.get("node_d") or JK.TOK, append_levels=levels, append_in=PY.context_channels(levels, width), ends=args.get("open_ends"))


def chain_of(args):
    """the settings of the fusion of a run's args (`fuse_window`, `fuse_thr`, `fuse_rounds`: `qfuse.FUSE_KEYS`), or None when the run does not fuse (`fuse` absent or 0)"""
    if not args.get("fuse"):
        return None
    return dict(window=float(args["fuse_window"]), thr=float(args["fuse_thr"]), rounds=int(args["fuse_rounds"]))


def arch(args):
    """(d, heads, layers, ffn) = the constants ARCH, the width and the feed-forward size as the args name them (head_d, head_ffn, E469); the args of a removed
    option at another value are refused (`check_removed`)"""
    check_removed(args, "the run's args")
    return args.get("head_d") or ARCH["d"], ARCH["heads"], ARCH["layers"], args.get("head_ffn") or ARCH["ffn"]


def load_checkpoint(path):
    """the dict of a model.pt (or of a trainer's ckpt.pt) on the CPU: with `load_b` the one reader of the network's files"""
    return torch.load(path, map_location="cpu", weights_only=False)


def load_head(run, dev, runs=None):
    """-> (the head of <runs>/<run>/model.pt in eval mode, its args)"""
    ck = load_checkpoint(os.path.join(runs or BP.RUNS, run, "model.pt"))
    check_removed(ck["args"], f"run {run}")
    m = build_head(ck["args"])
    m.load_state_dict(ck["state"])
    return m.to(dev).eval(), ck["args"]


def build_b(args):
    """a new lane head B' of a stage-0 run's args (width, soft_nms: `qgraph.from_args`): what the stage-0 trainer trains (training/train/qgraph_train.py)"""
    return QG.from_args(args)


def load_b(run_dir, device="cpu"):
    """the lane head B' of a run folder: its model.pt (state + args)"""
    sd = torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu")
    # the Matrix-NMS layer is a property of the model (args of the checkpoint)
    m = QG.from_args(sd.get("args") or {})
    m.load_state_dict(sd["state"])
    return m.to(device).eval()


class _Round16(torch.autograd.Function):
    """the float16 rounding of `tok` as the cache stores it, the gradient passed straight through (a plain .half().float() would round the gradient to
    float16)"""

    @staticmethod
    def forward(ctx, x):
        return x.half().float()

    @staticmethod
    def backward(ctx, g):
        return g


def live_tokens(no, K, f2_map=None):
    """`lane_tokcache.select_tokens` of the node-stage outputs `no` (the K best cells by e, a stable argsort: an index choice, no gradient through it; every
    gather keeps the graph) with `tok` through `_Round16` -> dict of tensors (B, K, ...); f2_map = the 2 m pyramid map, gathered as `f2` for a cache build that
    stores it"""
    tk = LC.select_tokens(no, f2_map, K)
    tok = no["tok"].flatten(2).gather(2, tk["cell"].long()[:, None, :].expand(-1, no["tok"].shape[1], -1)).transpose(1, 2)
    return dict(tk, tok=_Round16.apply(tok))


def head_batch(tk, maps=None):
    """what the head reads of the live tokens `tk` (`lane_live_data.head_inputs`) and, for a head with `amap` (D172), the map tensors of the frames on the tokens'
    device (`map_store.batch_maps`; None: no map); a head with the pixel scale as input (`sigma` 2) also gets it (`logb_pix`, which `tokens` adds to the tokens)"""
    b = LLD.head_inputs(tk)
    if "logb_pix" in tk:
        b["logb_pix"] = tk["logb_pix"]
    if "ctxa" in tk:                                                        # E469: the coarse pyramid features at the tokens (`LaneNet.tokens`)
        b["ctxa"] = tk["ctxa"]
    if "rtok" in tk:                                                        # D200: the road tokens of a network with the context module: the head's block 15 reads them
        b["rtok"] = tk["rtok"]
    if maps is not None:
        b.update({k: maps[k].to(tk["pos"].device, non_blocking=True) for k in JK.AMAP_INPUTS})
    return b


def pair_gate(tk, K):
    """the allowed-pair gate of the first K tokens (`jtok.pair_geometry`) as a host array (B, K, K): it feeds statistics of the labels only
    (`lane_live_data.label_batch`)"""
    with torch.no_grad():
        return JT.pair_geometry(tk["pos"][:, :K].detach(), tk["dirv"][:, :K].detach(), tk["valid"][:, :K])[1].cpu().numpy()


class LaneNet(nn.Module):
    """the lane network: `b` = the lane head B' (a `QGraph`), `head` = the token head (None: B' alone, e.g. for a cache build), K = the tokens per frame.
    Everything of B' is frozen except `b.nodes.*` (`train_nodes`) and, with `train_pyr`, `b.pyr.*`; the head's tensors are left as they are (module
    docstring). out_snap = the settings of the map snap of the delivered nodes after the head (`qsnap.OUT_KEYS`), nms = of the directional close-token
    step before the head (`qthin.soft_nms`), None = off; road = the road head (`road.RoadHead`) or None, frozen here (its trainer unfreezes it);
    ctx = the 4 m context module and the road tokens (`context.Context`, D200) or None; chain = the settings of the fusion to the more certain neighbour (`qfuse.FUSE_KEYS`, the sigma chain: `fused`, `delivered`), None = off; it needs a head
    with a scale (`sigma`) and no position layer (`refine_positions` writes the delivered positions itself)"""

    def __init__(self, b, head=None, K=512, train_nodes=False, train_pyr=False, out_snap=None, nms=None, road=None, ctx=None, chain=None):
        super().__init__()
        assert train_nodes or not train_pyr, "train_pyr needs train_nodes (the pyramid's gradient reaches it through the node head)"
        assert out_snap is None or sorted(out_snap) == sorted(QS.OUT_KEYS), out_snap
        self.out_snap = None if out_snap is None else dict(out_snap)
        assert nms is None or sorted(nms) == sorted(QTH.NMS_KEYS), nms
        self.nms = None if nms is None else dict(nms)
        assert chain is None or sorted(chain) == sorted(QF.FUSE_KEYS), chain
        assert chain is None or getattr(head, "sigma", 0), "the fusion needs a head with a scale (tok_sigma)"
        assert chain is None or getattr(head, "refine", None) is None, "the fusion is refused with refine_positions: the head's own delivered positions would override the fused ones"
        self.chain = None if chain is None else dict(chain)
        self.head, self.b = head, b                                       # the head first: the order of parameters() (a trainer's gradient norm sums in it)
        self.K, self.train_pyr = K, bool(train_pyr)
        for p in self.b.parameters():
            p.requires_grad_(False)
        if train_nodes:
            for p in self.b.nodes.parameters():
                p.requires_grad_(True)
        if self.train_pyr:
            for p in self.b.pyr.parameters():
                p.requires_grad_(True)
        self.road = road                                                  # after b: the lane parameters come first, as before
        if road is not None:
            road.requires_grad_(False)
        self.ctx = ctx                                                    # D200: the 4 m context and the road tokens (`context.Context`), None = the champion's network
        self.train()

    @classmethod
    def from_checkpoint(cls, path, device="cpu", K=512, b_run=None):
        """-> (the network of a stage-1 / stage-2 model.pt, frozen, in eval mode; the checkpoint dict). B' = the run folder `b_run` when given, else the
        architecture of the file's `b_args`; a file that carries a trained B' (`b_state`, a complete `QGraph` state) loads it strictly on top. A stage-1 file
        holds the head only: name its B'"""
        ck = load_checkpoint(path)
        assert b_run or "b_state" in ck, f"{path} holds no B' (b_state): name the run folder of its B' (b_run)"
        b = load_b(b_run) if b_run else QG.from_args(ck["b_args"])
        check_removed(ck["args"], path)
        head = build_head(ck["args"], b.pyr.w)
        head.load_state_dict(ck["state"])
        if "b_state" in ck:
            b.load_state_dict(ck["b_state"])
        a = ck["args"]
        road = None
        if "road_state" in ck:
            road = RD.RoadHead.of_args(ck["road_args"])
            road.load_state_dict(ck["road_state"])
        ctx = None
        if "ctx_state" in ck:                                             # D200: the context module of a run with args ctx; the head's own part (`rfuse`) is in `state`
            ctx = CX.Context.of_args(ck["ctx_args"])
            ctx.load_state_dict(ck["ctx_state"])
        assert (ctx is not None) == bool(a.get("ctx")), f"{path}: args ctx {a.get('ctx')!r} and the checkpoint's ctx_state do not match"
        return cls(b, head, K, road=road, ctx=ctx, out_snap=a.get("output_snap"), nms=a.get("token_nms"), chain=chain_of(a)).to(device).eval(), ck

    def train(self, mode=True):
        super().train(mode)
        self.b.eval()
        self.b.nodes.train(mode)
        return self

    def trainable(self):
        return [p for p in self.b.parameters() if p.requires_grad]

    def node_params(self):
        return [p for p in self.b.nodes.parameters() if p.requires_grad]

    def pyr_params(self):
        return [p for p in self.b.pyr.parameters() if p.requires_grad]

    def ctx_params(self):
        """D200: the tensors of the sketch's new blocks, the context module and the head's cross-attention layer (`rfuse`): their own optimiser group and clip group"""
        rf = getattr(self.head, "rfuse", None)
        return (list(self.ctx.parameters()) if self.ctx is not None else []) + (list(rf.parameters()) if rf is not None else [])

    def head_params(self):
        """the head's tensors outside the cross-attention layer (the champion's own)"""
        own = {id(p) for p in self.ctx_params()}
        return [p for p in self.head.parameters() if id(p) not in own]

    def _pyr(self, x):
        """the pyramid in the caller's precision; no_grad unless `train_pyr`"""
        with contextlib.nullcontext() if self.train_pyr else torch.no_grad():
            return self.b.pyr(x.to(next(self.b.parameters()).device).float())

    def pyramid(self, x):
        """the pyramid's outputs for the features x, in float32 as `tokens` runs it: what the road head reads"""
        with torch.autocast(device_type=next(self.b.parameters()).device.type, enabled=False):
            return self._pyr(x)

    def tokens(self, x, K=None, f2=False, float32=True, P=None, nms=True):
        """pyramid + node stage + `live_tokens` -> (no, tk): the node-stage outputs and the K (default: the network's) live tokens, all with the graph of the
        node head (and of the pyramid with `train_pyr`). Device work only (asynchronous on a GPU: nothing is read back to the host). float32=False: B' follows
        the caller's autocast (only the timing protocol of the record, `jtoken_eval.py timing`). P = `pyramid(x)` where it is made already. nms=False: without
        the network's close-token step (`thinned` makes it afterwards): the tokens as a road head that reads them was trained on them"""
        dev = next(self.b.parameters()).device
        # float32, as the cache was made, also inside the trainer's autocast
        with torch.autocast(device_type=dev.type, enabled=False) if float32 else contextlib.nullcontext():
            if P is None:
                P = self._pyr(x)
            road = None
            if self.ctx is not None:                                        # D200: feat2 + the 4 m context (blocks 5 - 7) before the node head; the road tokens
                P, road = self.ctx(P)
            no = self.b.node_stage(P)
            if road is not None:
                no = dict(no, road_cells=road["out"])                      # the cell grid of the road tokens: what the road loss reads
            tk = live_tokens(no, self.K if K is None else K, P["feat2"] if f2 else None)
            if self.nms is not None:                                        # in float32 as B' (the elliptical distances are small differences)
                with torch.autocast(device_type=dev.type, enabled=False):
                    tk = QTH.soft_nms(tk, self.nms) if nms else tk
            levels = getattr(self.head, "append_levels", ())
            if levels:                                                      # E469: the coarse maps read at the tokens, which the head appends; a graph to the pyramid
                tk = dict(tk, ctxa=PY.context_at(P, tk["pos"], levels))
            if "logb1" in P and getattr(self.head, "sigma", 0) == 2:        # the sigma chain: the logit of the pixel scale at every token, an input of the head
                # the position is only an address: the grid gradient of the lookup would carry the scale losses into the node positions (review N3; R14: no term
                # besides the curve loss moves a node); the map logb1 keeps its gradient
                tk = dict(tk, logb_pix=QN.sample(P["logb1"], tk["pos"].detach().transpose(1, 2)[..., None])[:, 0, :, 0])
            if self.out_snap is not None:                                   # read now (the map is at hand), used after the head (`delivered`)
                if self.chain is None:
                    sp, sd = QS.snap(tk["pos"], tk["dirv"], P["centre1"], {k: self.out_snap[k] for k in QS.KEYS})
                    tk = dict(tk, snap_pos=sp, snap_dirv=sd)
                else:                                                       # the fusion moves the positions first (`delivered` snaps the fused ones): the map is kept
                    tk = dict(tk, centre1=P["centre1"])
            if road is not None:
                tk = dict(tk, rtok=road["tok"])                             # the head's block 15 reads them (`lane_live_data.head_inputs`)
            return no, tk

    def thinned(self, tk):
        """the tokens of `tokens(..., nms=False)` after the network's close-token step: the tokens `tokens` gives, value for value (the step changes the
        existence, its probability and `valid`; nothing that `tokens` adds after it reads those)"""
        if self.nms is None:
            return tk
        with torch.autocast(device_type=tk["pos"].device.type, enabled=False):
            return QTH.soft_nms(tk, self.nms)

    def fused(self, tk, out):
        """the fusion to the more certain neighbour (the sigma chain, `qfuse.fuse`) of the tokens `tk` on the head's output `out`: its short links (probability
        `exp(logp)` of the short class inside the pair gate) say who is a neighbour -> None when the head has no scale (no `btok`), else dict(pos (B, K, 2) the
        fused positions, b (B, K) the fused scales, raw (B, K) the head's scales, parent (B, K) long, -1 = none). Without `chain` the tokens' own positions and the
        head's scales. Float32 outside the autocast; the choice of the parent is an index, the values keep the graph"""
        if "btok" not in out:
            return None
        btok = out["btok"]
        if self.chain is None:
            return dict(pos=tk["pos"], b=btok, raw=btok, parent=torch.full(btok.shape, -1, dtype=torch.long, device=btok.device))
        K = tk["pos"].shape[1]
        with torch.autocast(device_type=btok.device.type, enabled=False):
            link = out["logp"][:, 0, :, :K].exp() * out["cand"][:, 0]
            fz = QF.fuse(tk["pos"], tk["dirv"], btok, link, tk["valid"], **self.chain)
        return dict(fz, raw=btok)

    def delivered(self, tk, out):
        """the tokens as the graph delivers them: with a chain their positions fused (`fused`), then with the output snap their position and direction moved
        onto the pixel map (the fused positions are what the snap reads), the direction blended with the chords of the head's short links (`qsnap.chord_blend`);
        else `tk` itself. A head with a scale adds `btok` (fused) and `btok0` (the head's) to the dict, and `pos_pre` / `dirv_pre`, the fused positions and the
        tokens' directions BEFORE the snap (review S1: the snap erases most of a fused shift; the dump keeps both, so that `calib_eval` reads the curve before
        it). The head's wiring is not touched"""
        fz = self.fused(tk, out)
        if self.out_snap is None:
            return tk if fz is None else dict(tk, pos=fz["pos"], btok=fz["b"], btok0=fz["raw"], pos_pre=fz["pos"], dirv_pre=tk["dirv"])
        if self.chain is None:
            sp, sd = tk["snap_pos"], tk["snap_dirv"]
        else:
            sp, sd = QS.snap(fz["pos"], tk["dirv"], tk["centre1"], {k: self.out_snap[k] for k in QS.KEYS})
        dirv = QS.chord_blend(sd, sp, out, self.out_snap["chord"], self.out_snap["chord_mass0"])
        return dict(tk, pos=sp, dirv=dirv) if fz is None else dict(tk, pos=sp, dirv=dirv, btok=fz["b"], btok0=fz["raw"], pos_pre=fz["pos"], dirv_pre=tk["dirv"])

    def labelled(self, tk, tables, token, row, gate=True, groups=False, owner=False):
        """the batch of `lane_ptok_data` from the tokens of `tokens` and the GT tables: the label step, which reads the tokens back to the host (a sync) and
        runs on the CPU (`lane_live_data.label_batch`, `LabelOverflow`); gate=False skips the pair gate (its geometry, its device sync and its host copy:
        `n_reach` of the label dicts is then 0, nothing else changes); groups=True adds ygroup, the targets per GT successor (the loss `fork='all'`);
        owner=True: one target token per GT node (E512)"""
        with torch.autocast(device_type=tk["pos"].device.type, enabled=False):
            return LLD.live_batch(tk, tables, token, row, self.K, pair_gate(tk, self.K) if gate else None, groups, owner)

    def live(self, x, tables, token, row, gate=True):
        """-> dict(no, batch): `tokens` followed by `labelled`"""
        no, tk = self.tokens(x)
        return dict(no=no, batch=self.labelled(tk, tables, token, row, gate))

    def forward(self, x, maps=None, P=None):
        """-> (the head's output on the live tokens of the features x, the tokens); maps = the map tensors of the frames (`map_store.batch_maps`) for a head
        with `amap` (D172); P = `pyramid(x)` where it is made already"""
        no, tk = self.tokens(x, P=P)
        return self.head(head_batch(tk, maps)), tk

    @torch.no_grad()
    def outputs(self, x, decode=RO.D115, road_decode=RR.DECODE):
        """features -> dict(lanes=`graph`, roads=the road-level graph of every frame, `road_readout.decode`) from ONE pyramid pass: the lanes from its
        0.5 - 2 m levels, the road level from the road head's coarse levels (D199). Eval mode only"""
        assert self.road is not None, "this network has no road head"
        P = self.pyramid(x)
        lanes = self.graph(x, decode, P)                                 # refuses a network in train mode
        return dict(lanes=lanes, roads=self.roads(x, road_decode, P))

    @torch.no_grad()
    def mark_tokens(self, x, P, tk=None):
        """the node stage's tokens as delivered without the token head: the tokens of `tokens` (tk, where made already), moved by the output snap where the
        run has one (not with a chain, whose snap follows the fusion). Device work only"""
        tk = self.tokens(x, P=P)[1] if tk is None else tk
        return dict(tk, pos=tk["snap_pos"], dirv=tk["snap_dirv"]) if "snap_pos" in tk else tk

    @torch.no_grad()
    def marks(self, x, P, thr, tk=None):
        """the lane head's split and merge nodes of every frame (`road_readout.token_marks`), from `mark_tokens` (tk, where made already). A device sync"""
        tn = LLD.host_tokens(self.mark_tokens(x, P) if tk is None else tk)
        return [RR.token_marks(tn["pos"][f], tn["dirv"][f], tn["e_p"][f], tn["flags_p"][f], tn["valid"][f], thr) for f in range(len(tn["pos"]))]

    @torch.no_grad()
    def roads(self, x, road_decode=RR.DECODE, P=None):
        """features -> the tracer's graph of every frame (`road_readout.decode`): pyramid, road head and tracker, and for a decode with `marks` the node
        stage, whose split and merge nodes place the forks and merges. A road head that reads the tokens (`road.READ`) reads the node stage's tokens in every
        step, as it was trained on them: before the close-token step of the delivery, which the marks are read after. The token head does not run. Eval
        mode only. `lane_replay.Roads` gives the same graphs with the network part replayed as a CUDA graph"""
        assert self.road is not None and not self.training, "the tracer's read-out of a network with a road head, in eval mode"
        P = self.pyramid(x) if P is None else P
        maps, feat = self.road(P)
        nodes, reads = bool(road_decode["marks"]) and not RR.own_source(road_decode), self.road.read is not None
        raw = self.tokens(x, P=P, nms=not reads)[1] if nodes or reads else None
        marks = self.marks(x, P, road_decode["marks"]["thr"], self.mark_tokens(x, P, self.thinned(raw) if reads else raw)) if nodes else None
        return RR.decode(self.road, maps, feat, road_decode, marks, tok=self.road.token_cache(raw) if reads else None)

    @torch.no_grad()
    def graph(self, x, decode=RO.D115, P=None):
        """features -> the delivered graph of every frame (a qformat prediction) in one forward: `forward`, then the read-out (`lane_readout`: the records of
        the head's output, the decode, the writer); the default decode is the delivered one. NOT the scored path: the evaluation decodes the dump of the predict
        step, which runs B' at batch 4 and the head at batch 8 whatever the batch here (the same nodes and links; the written existence differs by up to 1e-6
        with the head's batch size). Eval mode only: a forward in train mode advances the head's step"""
        assert not self.training, "graph() is the read-out of a network in eval mode"
        out, tk = self(x, P=P)
        tn = LLD.host_tokens(self.delivered(tk, out))
        frames = [LLD.tokens_np(tn, b) for b in range(len(x))]
        recs = RO.batch_dump(out, dict(token=[None] * len(frames), row=[-1] * len(frames), tokens_np=frames))
        return [RO.graph(t, f, t["valid"], decode) for t, f in zip(frames, recs)]
