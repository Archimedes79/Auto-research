"""The token head: self-attention among the K tokens of the lane head B' (its predicted nodes); the wiring is a per-source successor softmax with a none
slot, the node type a seven-way softmax. Its loss is `net/loss/loss_jtoken.py`; `lane_net.build_head` builds it with the champion's sizes.

    head = JTokenHead()                       # the buffer `step` counts the training forwards (the switch of the key weights, below)
    out = head(batch)                         # reads only the INPUTS keys of a batch (`lane_ptok_data` / `lane_live_data`), never a key that carries GT
    pr = probs(out); links = decode(out)      # link probabilities and a plain decode (the delivered read-out is `lane_readout.py`)
    batch = synthetic_batch(B, K, seed)       # a random batch of the batch dict (tests, the trainer's --smoke)

Inputs (B frames, K tokens): tok (B, K, 64), pos (B, K, 2) m, dirv (B, K, 2) unit, e / e_raw (B, K) logits, flags (B, K, 8) logits, s / uout / uin
(B, K) logits, valid (B, K) bool. `live_inputs` False: the forward cuts their graph (`_const`: cached tokens); True: it keeps it (stage 2 trains B''s
node head through the head's loss); the values, and so every output, are the same.
Embedding: x0 = LN(Linear(tok) + MLP[Fourier(pos), dirv, e, e_raw, flags, s, uout, uin]). Three pre-norm self-attention layers (4 heads, FFN 128): the
logit of head h = q.k / 4 + bias_h(g_ij) + log(w_j + 1e-3), bias an MLP of the 13 pair features of `jtok.pair_geometry`, padding masked as keys.
Key weight w_j: sigmoid(e_j) in layer 1, and in every layer for the first SWITCH training steps; afterwards 1 - p_none(j) of the head's own type
softmax, read by one Linear after layer 1 and after layer 3 (both readings get the type loss).
Wiring (on top of layer 3): class c in {short: chord <= 8 m, long: chord > 8 m}, z^c_ij = q^c_i.k^c_j / sqrt(32) + bias^c(g_ij) + log(w_j + 1e-3)
+ b^c_j on the allowed pairs of `jtok.pair_geometry`, plus one learned none slot per class: p^c(.|i) = softmax over {allowed keys} + {none}. Two
handle scales per pair from an MLP of (x_i, x_j, g_ij).
With `mutual` (E498, off by default) both ends of a SHORT link choose: the short class's pair score (q.k + bias) is read a second time per TARGET, a softmax over
its allowed predecessors and its own none slot, p(.|j), with the source's evidence log(w_i + 1e-3) + a_i in the place of the destination's. The output `logp` of the
class is then the smaller of the two (`agree`), and `logp_out` / `logp_in` are the two sides, which the loss reads (each has its own likelihood). The long links stay
the sources' choice alone: many of them end in one node by right, and the target's choice drops those (E498, `probe/head_only.txt`).
Soft output layers (no parameter; off unless a run's args name them, `OUTPUT_LAYERS`), in this order after the wiring: `skip_suppress`, `close_gaps`,
`open_ends` (E490, its own args key `open_ends`), `fork_gate`; `refine_positions` writes the delivered node positions `pos`. The champion delivers with the
first two (D222, `DELIVER_LAYERS`).
With `road_fuse` (D200, off unless a run's args hold ctx 'road'; `context.RoadFuse`) the head also reads the road tokens of the 4 m grid (batch key `rtok`, (B, 625, 64),
no GT) in one zero-initialised cross-attention layer before layer 1 (`rfuse`).
With `amap` (D172, off unless a run's args hold `assign_map`) the head also reads the map of the frame (AMAP_INPUTS) and gives every token a distribution over
the map's pieces and a dustbin (`assign_map`: `qassign`'s map encoder and assigner on the final features).
With `sigma` (the sigma chain, PLAN_sigma_chain.md; off unless a run's args hold `tok_sigma`) a side branch reads the last-layer feature `LN(x)` (1: alone, 2:
with the logit of the pixel scale at the token, `SIGMA_INPUTS`) by one Linear to the scale `btok` across the lane line, `qfuse.scale`: in (0.1, 4) m, 0.3 m at
the start (zero weights, the bias is the logit), and a learned common-mode scale `bcommon`; no existing output changes.
Settings of E469, off by default (the head is then the champion's, parameter for parameter): `tok_d` = the width of the node token; `append_levels` / `append_in`:
the head also reads the batch key `ctxa` (the pyramid's coarse features at each token's position, `LaneNet.tokens`) through a LayerNorm and a zero-initialised
projection added to the token embedding. Tests: net/tests/test_jtoken.py"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lane_center.net.model import context as CX
from lane_center.net.model import jtok as JT
from lane_center.net.model import qassign as QA
from lane_center.net.model import qfuse as QF

SHORT, NG = JT.SHORT, JT.NG
NEG = -1e4                                                                  # the fill of a masked logit
SKIP_KEYS = ("sigma", "hops", "m", "t_short", "t_long", "keep")             # E399: the settings of the soft skip-link layer (`skip_suppress`)
GAP_KEYS = ("sigma", "sigma_lo", "gamma", "lo", "lo_long", "t_short", "t_long", "keep")    # E420: the settings of the soft gap-closing layer (`close_gaps`)
FORK_KEYS = ("sigma", "sigma_rel", "tau", "sigma_f", "t_short", "t_long", "keep")          # E423: the settings of the soft fork gate (`fork_gate`)
ENDS_KEYS = ("sigma", "flag", "t_short", "t_long", "keep")                 # E490: the settings of the soft open-end layer (`open_ends`)
# E490: the columns of the split and the merge flag in B''s 8 flags (`lane_tokcache.FLAGS` = `qtargets.FLAGS`; a test holds them)
FLAG_SPLIT, FLAG_MERGE = 2, 3
# the share a fully covered link keeps in `skip_suppress`: the loss of a head that trains with the layer stays finite
SKIP_FLOOR = 1e-3
# the largest share of a source's old mass `close_gaps` moves to its lifted links: at least half of the none slot stays
GAP_ROOM = 0.5
POS_KEYS = ("gain", "lam", "sigma", "t_short", "keep")                      # E424: the settings of the soft position layer (`refine_positions`)
# the side of B''s node cells (m): a node is its cell's centre plus an offset inside the cell
CELL = 2.0
# named sets of the soft output layers as a run's args hold them (`lane_net.build_head`), at the champion's read-out thresholds (0.3 / 0.2 / 0.6); the settings
# were chosen on the TRAIN sample (cards E399, E420, E423, E424)
OUTPUT_LAYERS = {"soft_output": dict(
    skip_suppress=dict(sigma=0.03, hops=5, m=8, t_short=0.3, t_long=0.2, keep=0.6),
    close_gaps=dict(sigma=0.01, sigma_lo=0.01, gamma=16.0, lo=0.03, lo_long=0.02, t_short=0.3, t_long=0.2, keep=0.6),
    fork_gate=dict(sigma=0.01, sigma_rel=0.02, tau=0.05, sigma_f=0.01, t_short=0.3, t_long=0.2, keep=0.6),
    refine_positions=dict(gain=1.2, lam=0.5, sigma=0.03, t_short=0.3, keep=0.6))}
# D222: the layers a model may DELIVER with, written into its args at the export only (`jlive_train --deliver-layers`): the training runs without them (trained
# behind them the wiring loses, E425). 'skipgap' = the two layers of E472
DELIVER_LAYERS = {"skipgap": {k: OUTPUT_LAYERS["soft_output"][k] for k in ("skip_suppress", "close_gaps")}}
# B's node token, the width, the node types (0 none, 1 lane point, 2 fork, 3 merge, 4 entry, 5 exit, 6 boundary)
TOK, D, NTYPE = 64, 64, 7
FORK = 2
# training steps with the key weight sigmoid(e) in every layer; then the head's own 1 - p_none
SWITCH = 1000
BANDS = 4
NIN = 2 + 4 * BANDS + 2 + 1 + 1 + 8 + 3                                     # pos / HALF, its Fourier features, dirv, e, e_raw, 8 flags, s, uout, uin
INPUTS = ("tok", "pos", "dirv", "e", "e_raw", "flags", "s", "uout", "uin", "valid")      # the only batch keys the forward reads
# D172: the map a head with `amap` reads besides (`map_store.batch_maps`: the simulated lane map of the frame, an input like the features, no GT)
AMAP_INPUTS = ("map_pos", "map_tan", "map_frac", "map_pidx", "map_pfeat", "map_adj", "kmask", "tmask", "map_road")
# the sigma chain: the extra input of a head with `sigma` 2, the raw logit of the pixel scale at the token (B, K); not in INPUTS (the token cache has no such field)
SIGMA_INPUTS = ("logb_pix",)
GT_KEYS = ("y", "ylong", "yscale", "ytype")                                 # the keys of the batch that carry GT (the loss reads them, the forward never)
def _const(t):
    """a cached input: no gradient into B' (the one place that cuts the graph; skipped under `live_inputs`)"""
    return t.detach()


def fourier(pos):
    """(B, K, 2) m -> (B, K, 4 * BANDS) sin / cos of pos / HALF at BANDS octaves"""
    x = pos[..., None] / JT.HALF * (math.pi * 2.0 ** torch.arange(BANDS, device=pos.device, dtype=pos.dtype))
    return torch.cat([x.sin(), x.cos()], -1).flatten(-2)


def pair_mlp(n_out, hid=32):
    return nn.Sequential(nn.Linear(NG, hid), nn.GELU(), nn.Linear(hid, n_out))


class SelfLayer(nn.Module):
    """a pre-norm self-attention layer with the relative-geometry bias and the key weight (module docstring)"""

    def __init__(self, d=D, heads=4, ffn=128):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.bias = pair_mlp(heads)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))

    def forward(self, x, g, logw, valid):
        B, K, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, K, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2)).float() / math.sqrt(self.dh) + self.bias(g).float().permute(0, 3, 1, 2) + logw[:, None, None, :]
        a = a.masked_fill(~valid[:, None, None, :], NEG).softmax(-1)
        x = x + self.o((a.to(v.dtype) @ v).transpose(1, 2).reshape(B, K, -1))
        return x + self.ffn(self.ln2(x))


def wiring_logp(z, zn, cand):
    """z (B, 2, K, K) key logits, zn (B, 2, K) none logits, cand (B, 2, K, K) bool -> (B, 2, K, K + 1) float32 log-probabilities of the per-source softmax over
    {the candidates} + {none} (the LAST column); a key outside
    `cand` has probability exactly 0 and a source without a candidate has p(none) = 1"""
    return torch.cat([z.float().masked_fill(~cand, NEG), zn.float()[..., None]], -1).log_softmax(-1)


def agree(logp, logp_in, cand):
    """E498: a SHORT link is as probable as the more doubtful of its two ends says. logp (B, 2, K, K + 1) of `wiring_logp` per source, logp_in (B, K, K + 1) the
    short class per TARGET (row = the target, column = its predecessor, the target's none slot last), cand (B, 2, K, K) -> (B, 2, K, K + 1) per source:
    p(i -> j) = min(p_out(j|i), p_in(i|j)), and what the target refuses goes to the source's none slot of the class, so every row stays a probability distribution
    and no link gains; the long class as it came. No parameter; the gradient reaches the smaller side"""
    K, c, out = cand.shape[-1], cand[:, 0], logp[:, 0]
    lp = torch.where(c, torch.minimum(out[..., :K], logp_in[..., :K].transpose(-1, -2)), out[..., :K])
    cut = ((out[..., :K].exp() - lp.exp()) * c).sum(-1)
    return torch.stack([torch.cat([lp, torch.logaddexp(out[..., K], cut.clamp_min(1e-30).log())[..., None]], -1), logp[:, 1]], 1)


def link_prob(logp, cand):
    """logp (B, 2, K, K + 1) of `wiring_logp`, cand (B, 2, K, K) -> (B, K, K) the probability of the link i -> j in the class of the pair (0 outside the
    gate)"""
    return (logp[..., :cand.shape[-1]].exp() * cand).sum(1)


def skip_suppress(logp, cand, pnone, chord, cfg):
    """E399: the soft skip-link layer (no parameter, differentiable). logp (B, 2, K, K + 1) of `wiring_logp`, cand (B, 2, K, K), pnone (B, K) the none
    probability of the node type, chord (B, K, K) in m; cfg: sigma, hops, m, t_short, t_long, keep (the thresholds of the read-out). The soft "delivered"
    strength of a link is q = sigmoid((p - t) / sigma) x k_i x k_j with k = sigmoid((keep - pnone) / sigma) and t the threshold of the pair's class (chord above
    8 m: long);
    R(i, j) = the largest product of q along a path i -> .. -> j of 2 .. hops links over every node's m strongest links; p'(i -> j) = p x (1 - (1 - SKIP_FLOOR)
    R) and the removed mass goes to the source's none slot of the class, so every row stays a probability distribution. A link that another path of the same
    graph already covers (a jump ahead on its own lane) is thus damped"""
    B, K = cand.shape[0], cand.shape[-1]
    p = logp[..., :K].exp() * cand
    t = torch.where(chord > SHORT, float(cfg["t_long"]), float(cfg["t_short"])).to(p.dtype)
    s = float(cfg["sigma"])
    k = torch.sigmoid((float(cfg["keep"]) - pnone.to(p.dtype)) / s)
    q = torch.sigmoid((p.sum(1) - t) / s) * cand.any(1) * k[:, :, None] * k[:, None, :]
    w, idx = q.topk(min(int(cfg["m"]), K), dim=-1)                          # every node's strongest links
    m = idx.shape[-1]
    hop = lambda reach: (w[..., None] * reach.gather(1, idx.reshape(B, K * m, 1).expand(-1, -1, K)).view(B, K, m, K)).amax(2)  # noqa: E731
    reach = q                                                               # paths of 1 .. h links
    for _ in range(int(cfg["hops"]) - 2):
        reach = torch.maximum(q, hop(reach))
    p2 = p * (1.0 - (1.0 - SKIP_FLOOR) * hop(reach))[:, None]               # paths of 2 .. hops links
    lp = torch.where(cand, p2.clamp_min(1e-30).log(), logp[..., :K])
    none = (1.0 - p2.sum(-1)).clamp_min(1e-30).log()
    return torch.cat([lp, none[..., None]], -1)


def _max_of_others(q, dim):
    """for every entry of q the largest of the OTHER entries along dim (q.shape[dim] >= 2; of two equal largest entries each sees the other)"""
    v, i = q.topk(2, dim=dim)
    own = torch.zeros_like(q, dtype=torch.bool).scatter(dim, i.narrow(dim, 0, 1), True)
    return torch.where(own, v.narrow(dim, 1, 1), v.narrow(dim, 0, 1))


def close_gaps(logp, cand, pnone, chord, cfg):
    """E420: the soft gap-closing layer (no parameter, differentiable, never decreasing in a pair's own probability). Arguments as `skip_suppress`; cfg: sigma,
    sigma_lo, gamma, lo, lo_long, t_short, t_long, keep. With P the probability of a pair, t its class threshold, k the soft "kept" of a node and q = sigmoid((P
    - t) / sigma) x k_i x k_j the soft "delivered" strength of a link: a pair is OPEN by (1 - max_j' q(i, j')) x (1 - max_i' q(i', j)) over the OTHER pairs j'
    != j and i' != i (no other delivered link leaves its source or reaches its target), ELIGIBLE by sigmoid((P - lo) / sigma_lo) x k_i x k_j (lo_long for the
    long class) and BEST by (m / max over the source's pairs)^gamma x (m / max over the target's pairs)^gamma with m = P x open x eligible (1 for the strongest
    such pair of both its ends, near 0 for a clearly weaker one). With w = open x eligible x best, P is lifted by w x t x (1 - P): at w = 1 to at least t, above
    the threshold and still ordered by P. A pair's own P enters neither its openness nor anything that falls with it, so the output never falls when P rises. A
    row (source, class) whose lifts sum to L makes room by scaling ALL its old mass, the none slot included, by 1 - L' with L' = min(L, GAP_ROOM) and adds the
    lifts (scaled to the sum L'): every row stays a probability distribution and the none slot never empties (at least half of it stays: the loss of a head that
    trains with the layer stays finite). A weak link that is the only way to continue an open end is thus delivered"""
    K = cand.shape[-1]
    p = logp[..., :K].exp() * cand
    P = p.sum(1)
    is_long = chord > SHORT
    t = torch.where(is_long, float(cfg["t_long"]), float(cfg["t_short"])).to(P.dtype)
    lo = torch.where(is_long, float(cfg["lo_long"]), float(cfg["lo"])).to(P.dtype)
    s, gamma = float(cfg["sigma"]), float(cfg["gamma"])
    k = torch.sigmoid((float(cfg["keep"]) - pnone.to(P.dtype)) / s)
    ends = cand.any(1) * k[:, :, None] * k[:, None, :]
    q = torch.sigmoid((P - t) / s) * ends
    gate = (1.0 - _max_of_others(q, 2)) * (1.0 - _max_of_others(q, 1)) * torch.sigmoid((P - lo) / float(cfg["sigma_lo"])) * ends
    m = P * gate
    rel = lambda dim: (m / m.amax(dim, keepdim=True).clamp_min(1e-12)) ** gamma  # noqa: E731
    lift = (gate * rel(2) * rel(1) * t * (1.0 - P).clamp_min(0.0))[:, None] * cand
    total = lift.sum(-1, keepdim=True)
    used = total.clamp(max=GAP_ROOM)
    p2 = p * (1.0 - used) + lift * (used / total.clamp_min(1e-12))
    lp = torch.where(cand, p2.clamp_min(1e-30).log(), logp[..., :K])
    none = logp[..., K] + torch.log1p(-used[..., 0])                           # the old none mass, scaled like the rest
    return torch.cat([lp, none[..., None]], -1)


def _marked(phi, q, flag, s):
    """E490: phi (B, K) a flag's probability, q (B, K, K) the soft delivered strength -> (B, K) the soft mark of a node by that flag at itself or one delivered
    link away: the largest of mu(u), q(n, u) mu(n) and q(u, n) mu(n) over all n, with mu = sigmoid((phi - flag) / s)"""
    mu = torch.sigmoid((phi - flag) / s)
    return torch.maximum(mu, torch.maximum((q * mu[:, :, None]).amax(1), (q * mu[:, None, :]).amax(2)))


def open_ends(logp, cand, pnone, chord, flags, cfg):
    """E490: the soft open-end layer (no parameter, differentiable, no hard choice). Arguments as `skip_suppress`, flags (B, K, 8) the LOGITS of B''s flags (the
    head's input; the token fields' flags_p are their sigmoid); cfg: sigma, flag, t_short, t_long, keep. With q the soft delivered strength of `close_gaps`, a
    node has a predecessor by in(u) = max_k q(k, u) and a successor by out(u) = max_n q(u, n), and is marked as a merge (split) by `_marked` of its merge
    (split) flag. A SHORT link a -> j is an open end beside a chain by x = q(a, j) (1 - in(a)) (1 - M(j)) x the largest q(i, j) in(i) over the other sources
    i of j (another link into j comes from a node that has a predecessor); the mirror on the outgoing side, x' = q(i, b) (1 - out(b)) (1 - S(i)) x the
    largest q(i, j) out(j) over the other targets j of i. Both sides read the same input. p'(i -> j) = p x (1 - (1 - SKIP_FLOOR) c), c = 1 - (1 - x)(1 - x');
    the removed mass goes to the source's none slot of the class, so every row stays a probability distribution and no none slot falls. The hard rule it
    stands for (`experiments/E490_open_end_layer/probe/open_end_rules.py`, `stubs` short only): a short link from a node without a predecessor into a node
    without a merge mark that another link reaches from a node with a predecessor is cut, and the mirror"""
    K = cand.shape[-1]
    p = logp[..., :K].exp() * cand
    P = p.sum(1)
    t = torch.where(chord > SHORT, float(cfg["t_long"]), float(cfg["t_short"])).to(P.dtype)
    s, flag = float(cfg["sigma"]), float(cfg["flag"])
    k = torch.sigmoid((float(cfg["keep"]) - pnone.to(P.dtype)) / s)
    q = torch.sigmoid((P - t) / s) * cand.any(1) * k[:, :, None] * k[:, None, :]
    phi = torch.sigmoid(flags.to(P.dtype))
    merge, split = _marked(phi[..., FLAG_MERGE], q, flag, s), _marked(phi[..., FLAG_SPLIT], q, flag, s)
    short = cand[:, 0].to(P.dtype)                                             # the short class of the head's own gate (chord <= SHORT)
    has_in, has_out = q.amax(1), q.amax(2)                                     # (B, K): a predecessor, a successor
    goes_in = _max_of_others(q * has_in[:, :, None], 1)                        # the strongest other link into j whose source has a predecessor
    goes_out = _max_of_others(q * has_out[:, None, :], 2)                      # the strongest other link from i whose target has a successor
    x_in = q * short * (1.0 - has_in)[:, :, None] * (1.0 - merge)[:, None, :] * goes_in
    x_out = q * short * (1.0 - has_out)[:, None, :] * (1.0 - split)[:, :, None] * goes_out
    c = 1.0 - (1.0 - x_in) * (1.0 - x_out)
    p2 = p * (1.0 - (1.0 - SKIP_FLOOR) * c)[:, None]
    lp = torch.where(cand, p2.clamp_min(1e-30).log(), logp[..., :K])
    none = torch.logaddexp(logp[..., K], (p - p2).sum(-1).clamp_min(1e-30).log())  # the old none mass plus what was cut
    return torch.cat([lp, none[..., None]], -1)


def fork_gate(logp, cand, ptype, chord, cfg):
    """E423: the soft fork gate (no parameter, differentiable, never decreasing in a pair's own probability): a source takes a SECOND successor only as far as
    the head's own type softmax calls it a fork. ptype (B, K, 7); cfg: sigma, sigma_rel, tau, sigma_f, t_short, t_long, keep. With s_ij = P_ij / t (the
    probability over its class threshold, 0 unless both ends are kept) and m_ij = the largest s of the source's OTHER links, the link is a further link by w_ij
    =
    sigmoid((m_ij - s_ij) / sigma_rel) x sigmoid((m_ij - 1) / sigma_rel) (another link is stronger, and delivered); the source is a fork by f_i =
    sigmoid((p_fork(i) - tau) / sigma_f). p'(i -> j) = p x (1 - (1 - f_i) w_ij); the removed mass goes to the source's none slot of the class. The strongest
    link of a source and every link of a fork stay as they are"""
    K = cand.shape[-1]
    p = logp[..., :K].exp() * cand
    P = p.sum(1)
    t = torch.where(chord > SHORT, float(cfg["t_long"]), float(cfg["t_short"])).to(P.dtype)
    k = torch.sigmoid((float(cfg["keep"]) - ptype[..., 0].to(P.dtype)) / float(cfg["sigma"]))
    s = P / t * cand.any(1) * k[:, :, None] * k[:, None, :]
    m = _max_of_others(s, 2)
    rel = float(cfg["sigma_rel"])
    w = torch.sigmoid((m - s) / rel) * torch.sigmoid((m - 1.0) / rel)
    f = torch.sigmoid((ptype[..., FORK].to(P.dtype) - float(cfg["tau"])) / float(cfg["sigma_f"]))
    p2 = p * (1.0 - (1.0 - f[:, :, None]) * w)[:, None]
    lp = torch.where(cand, p2.clamp_min(1e-30).log(), logp[..., :K])
    none = (1.0 - p2.sum(-1)).clamp_min(1e-30).log()
    return torch.cat([lp, none[..., None]], -1)


def refine_positions(pos, dirv, valid, logp, cand, pnone, cfg):
    """E424: the soft position layer (no parameter, differentiable) against the zig-zag of the delivered lines -> positions (B, K, 2). cfg: gain, lam, sigma,
    t_short, keep.
    1. The node head's offset from its 2 m cell centre is shrunk toward the centre; it is scaled by `gain` and held inside the cell (+- 1 m).
    2. Along every short link, a pair of neighbours on one lane lies on a circular arc when the chord has the mean of the two headings: h = (d_i + d_j) /
       |d_i + d_j|, n = h turned left, r_ij = n . (pos_j - pos_i) is the sideways miss. Both ends move toward each other by half of it, weighted by the soft
       delivered strength q_ij = sigmoid((p - t_short) / sigma) k_i k_j, averaged over a node's links (not divided by a weight below 1), times `lam`. Straight
       lanes and circular arcs are fixed points: curves are not pulled straight"""
    half = float(JT.HALF)
    centre = (torch.floor((pos.detach() + half) / CELL) + 0.5) * CELL - half
    pos = torch.where(valid[..., None], centre + (float(cfg["gain"]) * (pos - centre)).clamp(-CELL / 2, CELL / 2), pos)
    K = cand.shape[-1]
    p = (logp[:, 0, :, :K].exp() * cand[:, 0]).to(pos.dtype)                  # the short class
    k = torch.sigmoid((float(cfg["keep"]) - pnone.to(pos.dtype)) / float(cfg["sigma"]))
    q = torch.sigmoid((p - float(cfg["t_short"])) / float(cfg["sigma"])) * cand[:, 0] * k[:, :, None] * k[:, None, :]
    h = F.normalize(dirv[:, :, None] + dirv[:, None], dim=-1)                  # (B, K, K, 2) the mean heading of i and j
    n = torch.stack([-h[..., 1], h[..., 0]], -1)
    res = (n * (pos[:, None] - pos[:, :, None])).sum(-1)                       # (B, K, K) n . (pos_j - pos_i)
    pull = (q * res)[..., None] * n * 0.5
    delta = pull.sum(2) - pull.sum(1)
    weight = q.sum(2) + q.sum(1)
    return pos + float(cfg["lam"]) * delta / weight.clamp_min(1.0)[..., None]


class JTokenHead(nn.Module):
    """live_inputs: False = the INPUTS are cut from their graph (`_const`), True = kept (S4); road_fuse: the cross-attention onto the road tokens before layer 1
    (D200); sigma: 0 = no scale head, 1 = `sigma_head` on the last-layer feature, 2 = also on the pixel scale at the token (`SIGMA_INPUTS`). The two chains meet
    only in the features: `rfuse` changes `x` before layer 1, `sigma_head` reads `xn` after layer 3 and adds an output; no input width is shared"""

    def __init__(self, d=D, heads=4, layers=3, ffn=128, dq=32, live_inputs=False, skip=None, gap=None, fork=None, refine=None, amap=False,
                 amap_detach=False, road_fuse=False, sigma=0, tok_d=TOK, append_levels=(), append_in=0, ends=None, mutual=False):
        super().__init__()
        assert sigma in (0, 1, 2), sigma
        self.amap = bool(amap)
        # D184: the map assigns, it sets no geometry: the assignment reads the tokens detached, so its loss trains the two map modules only
        self.amap_detach = bool(amap_detach)
        if self.amap:                                                       # D172: the assignment of every token to the map's pieces (`assign_map`)
            self.amap_enc, self.amap_asg = QA.MapEncoder(d=d), QA.Assigner(d=d)
        for cfg, keys in ((skip, SKIP_KEYS), (gap, GAP_KEYS), (ends, ENDS_KEYS), (fork, FORK_KEYS), (refine, POS_KEYS)):
            assert cfg is None or sorted(cfg) == sorted(keys), (cfg, keys)
        self.dq = dq
        # the soft layers of the output, no parameter, in this order; None = off
        self.skip = None if skip is None else dict(skip)                     # E399: the skip-link layer on the final wiring (`skip_suppress`)
        self.gap = None if gap is None else dict(gap)                        # E420: the gap-closing layer (`close_gaps`)
        self.ends = None if ends is None else dict(ends)                     # E490: the open-end layer (`open_ends`)
        self.fork = None if fork is None else dict(fork)                     # E423: the fork gate (`fork_gate`)
        self.refine = None if refine is None else dict(refine)               # E424: the position layer (`refine_positions`): the output then holds `pos`
        self.proj = nn.Linear(tok_d, d)
        self.mlp = nn.Sequential(nn.Linear(NIN, d), nn.GELU(), nn.Linear(d, d))
        self.ln0 = nn.LayerNorm(d)
        self.layers = nn.ModuleList([SelfLayer(d, heads, ffn) for _ in range(layers)])
        self.tnorm, self.types = nn.LayerNorm(d), nn.Linear(d, NTYPE)       # ONE reading for both positions (after layer 1 and after the last layer)
        self.lnw = nn.LayerNorm(d)
        self.wq, self.wk = nn.Linear(d, 2 * dq), nn.Linear(d, 2 * dq)       # the two classes (short, long)
        self.wbias, self.dest = pair_mlp(2), nn.Linear(d, 2)                # bias^c(g_ij), the destination evidence b^c_j
        self.none_k, self.none_b = nn.Parameter(torch.randn(2, dq) * 0.1), nn.Parameter(torch.zeros(2))
        # the first Linear of (x_i, x_j, g_ij) split into three
        self.sc_i, self.sc_j, self.sc_g, self.sc_o = nn.Linear(d, 32), nn.Linear(d, 32, bias=False), nn.Linear(NG, 32, bias=False), nn.Linear(32, 2)
        self.register_buffer("step", torch.zeros((), dtype=torch.long))
        # the Python mirror of `step` (no device sync per forward); kept by forward, set_step and load_state_dict
        self._step_py = 0
        self.live_inputs = live_inputs
        # the sketch's block 15 (D200, PLAN_road_tokens.md): the lane tokens read the road tokens of the 4 m grid by one cross-attention layer before layer 1; its output
        # projection starts at 0, so the head is the champion's until it learns otherwise. Off (None) unless a run's args hold ctx 'road'; last of the constructor but the
        # scale head: the order of `parameters()` of the head's other tensors stays as it was
        self.rfuse = CX.RoadFuse(d, heads) if road_fuse else None
        self.sigma = sigma                                                   # after every other module: the initialisation of the rest is the old stream
        if sigma:                                                            # the scale across the lane line: 0.3 m everywhere at the start, a common-mode scale of 0.05 m
            self.sigma_head = nn.Linear(d + (sigma == 2), 1)                 # reads the last-layer feature `xn` (which holds the road tokens' reading, if rfuse is on) and, for 2, the pixel scale
            nn.init.zeros_(self.sigma_head.weight)
            nn.init.constant_(self.sigma_head.bias, QF.raw_of(QF.SIG_INIT))
            self.sigma_common = nn.Parameter(torch.tensor(math.log(QF.COMMON_INIT)))
        # E469, after every other module (off: no module, no parameter, the initialisation of the rest is the old stream): the appended coarse context
        self.append_levels = tuple(append_levels)                           # the pyramid levels (m) the network appends: `LaneNet.tokens` reads it
        if self.append_levels:
            self.cnorm, self.cproj = nn.LayerNorm(append_in), nn.Linear(append_in, d)
            nn.init.zeros_(self.cproj.weight)
            nn.init.zeros_(self.cproj.bias)
        # E498, after every other module (off: no parameter): the target's side of the wiring, the mirror of `dest`, `none_k` and `none_b`
        self.mutual = bool(mutual)
        if self.mutual:
            self.orig = nn.Linear(d, 1)                                     # the source evidence a_i
            self.none_q, self.none_qb = nn.Parameter(torch.randn(dq) * 0.1), nn.Parameter(torch.zeros(1))

    def set_step(self, n):
        self.step.fill_(n)
        self._step_py = int(n)

    def _load_from_state_dict(self, *a, **k):
        super()._load_from_state_dict(*a, **k)
        self._step_py = int(self.step)

    def assign_map(self, batch, xn, pos, dirv, valid, pt):
        """D172: every token -> a distribution over the map's pieces and a dustbin (`qassign`: a geometric cost of distance and heading to the map's shape
        points after a soft registration of the map onto the tokens, plus a learned term of the token's final features and the encoded map); the
        registration weighs the tokens by 1 - p_none (detached). With `amap_detach` the features, positions and headings are read detached too: nothing the
        map says reaches the geometry, at inference or in training. -> assign (B, K, Kmap + 1), map_shift (B, 2), map_yaw (B,)"""
        if self.amap_detach:
            xn, pos, dirv = xn.detach(), pos.detach(), dirv.detach()
        mp = {k: batch[k] for k in AMAP_INPUTS}
        with torch.autocast(device_type=pos.device.type, enabled=False):
            enc = self.amap_enc(mp["map_pos"].float(), mp["map_tan"].float(), mp["map_frac"].float(), mp["map_pidx"], mp["map_pfeat"].float(), mp["map_adj"],
                                mp["kmask"], mp["tmask"])
            A = self.amap_asg(xn.float(), pos, dirv, (1.0 - pt[..., 0]).detach(), valid, dict(mp, map_pos=mp["map_pos"].float(), map_tan=mp["map_tan"].float()),
                              enc, road=False)
        return dict(assign=A["P_piece"], map_shift=A["shift"], map_yaw=A["yaw"])

    def read_types(self, x):
        """-> (type logits, 1 - p_none)"""
        t = self.types(self.tnorm(x)).float()
        return t, 1.0 - t.softmax(-1)[..., 0]                               # logits, 1 - p_none

    def read_wiring(self, x, wb, logw, cand):
        """the wiring read of the module docstring on the features x (B, K, d): wb (B, 2, K, K) = bias^c(g_ij), logw (B, K) = the log key weight, cand the gate
        -> (the log-probabilities of `wiring_logp`, LayerNorm(x), with `mutual` the short class per target (`agree`), else None)"""
        B, K, _ = x.shape
        xn = self.lnw(x)
        q, k = (m(xn).view(B, K, 2, self.dq) for m in (self.wq, self.wk))
        pair = torch.einsum("bicd,bjcd->bcij", q, k).float() / math.sqrt(self.dq) + wb                     # how well i and j fit: both sides read it
        z = pair + logw[:, None, None, :] + self.dest(xn).float().permute(0, 2, 1)[:, :, None, :]
        zn = torch.einsum("bicd,cd->bci", q, self.none_k).float() / math.sqrt(self.dq) + self.none_b[None, :, None]
        if not self.mutual:
            return wiring_logp(z, zn, cand), xn, None
        zt = pair[:, 0].transpose(-1, -2) + logw[:, None, :] + self.orig(xn).float().transpose(-1, -2)      # the short class: row = the target, column = the source
        ztn = (k[:, :, 0] @ self.none_q).float() / math.sqrt(self.dq) + self.none_qb
        return wiring_logp(z, zn, cand), xn, wiring_logp(zt, ztn, cand[:, 0].transpose(-1, -2))

    def read_sigma(self, xn, logb_pix=None):
        """the scale across the lane line of every token (the sigma chain) from the normalised last-layer features xn (B, K, d) and, with `sigma` 2, the logit
        of the pixel scale at the token (B, K) -> (btok (B, K) in (SIG_LO, SIG_HI) m, bcommon () m), float32 outside the autocast"""
        with torch.autocast(device_type=xn.device.type, enabled=False):
            f = xn.float() if self.sigma == 1 else torch.cat([xn.float(), logb_pix.float()[..., None]], -1)
            return QF.scale(self.sigma_head(f)[..., 0]), self.sigma_common.exp()

    def forward(self, batch):
        b = {k: batch[k] if self.live_inputs else _const(batch[k]) for k in INPUTS}
        pix = None
        if self.sigma == 2:                                                 # the pixel scale at the token: an input like the others (cut from its graph unless live_inputs)
            pix = batch[SIGMA_INPUTS[0]] if self.live_inputs else _const(batch[SIGMA_INPUTS[0]])
        valid, pos, dirv = b["valid"].bool(), b["pos"].float(), b["dirv"].float()
        w_in = b["e"].float().sigmoid()
        g, allowed = JT.pair_geometry(pos, dirv, valid, e=w_in)
        lw = lambda w: (w + 1e-3).log()  # noqa: E731
        learned = self._step_py >= SWITCH
        chord = g[..., 2] * 20.0
        cand = torch.stack([allowed & (chord <= SHORT), allowed & (chord > SHORT)], 1)
        feat = torch.cat([pos / JT.HALF, fourier(pos), dirv, b["e"][..., None], b["e_raw"][..., None], b["flags"], b["s"][..., None], b["uout"][..., None],
                          b["uin"][..., None]], -1).float()
        x = self.ln0(self.proj(b["tok"].float()) + self.mlp(feat))
        if self.append_levels:                                              # E469: the coarse features at the token (batch key `ctxa`, 'live' as the other inputs)
            ca = batch["ctxa"] if self.live_inputs else _const(batch["ctxa"])
            x = x + self.cproj(self.cnorm(ca.float()))
        if self.rfuse is not None:                                          # block 15: the road tokens (batch key `rtok`, 'live' as the other inputs)
            rt = batch["rtok"] if self.live_inputs else _const(batch["rtok"])
            x = x + self.rfuse(x, pos, dirv, rt.float())
        x = self.layers[0](x, g, lw(w_in), valid)
        types1, w1 = self.read_types(x)
        for layer in self.layers[1:]:
            x = layer(x, g, lw(w1 if learned else w_in), valid)
        types3, w3 = self.read_types(x)
        wb = self.wbias(g).float().permute(0, 3, 1, 2)                              # bias^c(g_ij)
        logp, xn, logp_in = self.read_wiring(x, wb, lw(w3 if learned else w_in), cand)  # the wiring layer
        sides = {} if logp_in is None else dict(logp_out=logp, logp_in=logp_in)         # E498: what the likelihood of each side reads
        if logp_in is not None:
            logp = agree(logp, logp_in, cand)
        pt = types3.softmax(-1)
        if self.skip is not None:                                           # E399
            logp = skip_suppress(logp, cand, pt[..., 0], chord, self.skip)
        if self.gap is not None:                                            # E420
            logp = close_gaps(logp, cand, pt[..., 0], chord, self.gap)
        if self.ends is not None:                                           # E490
            logp = open_ends(logp, cand, pt[..., 0], chord, b["flags"], self.ends)
        if self.fork is not None:                                           # E423
            logp = fork_gate(logp, cand, pt, chord, self.fork)
        scale = 0.05 + 1.2 * self.sc_o(F.gelu(self.sc_i(xn)[:, :, None] + self.sc_j(xn)[:, None] + self.sc_g(g))).float().sigmoid()
        if self.training:
            self.step += 1
            self._step_py += 1
        out = dict(logp=logp, cand=cand, scale=scale, types=types3, types1=types1, valid=valid, chord=chord, **sides)
        if self.amap:                                                       # D172
            out.update(self.assign_map(batch, xn, pos, dirv, valid, pt))
        if self.refine is not None:                                         # E424: the delivered node positions
            out["pos"] = refine_positions(pos, dirv, valid, logp, cand, pt[..., 0], self.refine)
        if self.sigma:                                                      # the sigma chain: a side branch, every output above is as without it
            out["btok"], out["bcommon"] = self.read_sigma(xn, pix)
        return out


# ------------------------------------------------------------------------------------------------------------------------------ probabilities and decodes
def probs(out):
    """-> p (B, K, K) the probability of the link i -> j in the class of the pair (0 outside the gate), pnone (B, K, K) the none probability of the source i in
    the class of the pair, pt (B, K, 7) the type probabilities, keep (B, K) the kept nodes (valid and p_none < 0.5, the output rule), cand (B, K, K) the allowed
    gate, longm (B, K, K) chord above 8 m"""
    K = out["cand"].shape[-1]
    cand = out["cand"]
    p = link_prob(out["logp"], cand)
    pnone = (out["logp"][..., K].exp()[..., None] * cand).sum(1)
    pt = out["types"].float().softmax(-1)
    return dict(p=p, pnone=pnone, pt=pt, keep=out["valid"] & (pt[..., 0] < 0.5), cand=cand.any(1), longm=out["chord"] > SHORT)


def _links(pr, link):
    link = link & pr["cand"] & pr["keep"][:, :, None] & pr["keep"][:, None, :]
    return dict(keep=pr["keep"], link=link, long=link & pr["longm"], p=pr["p"])


def decode(out, thr=0.3):
    """the decode of record (output only): link i -> j when p^c(j|i) >= thr and p^c(j|i) >= p^c(none|i) and both ends are kept nodes (a fork source keeps both
    branches) -> keep (B, K), link / long (B, K, K) bool, p"""
    pr = probs(out)
    return _links(pr, (pr["p"] >= thr) & (pr["p"] >= pr["pnone"]))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------------------------------------------------------------------ a synthetic batch
def synthetic_batch(B=8, K=48, seed=0):
    """random frames that follow the batch dict of the card (2a): per frame a lane of 10 tokens 2 m apart, a second lane 12 m behind its end (one long link), a
    third lane elsewhere, 4 duplicate tokens 0.5 m beside a lane token (they are in G(i) of its predecessor, assigned to no GT node), padding to K. Types and
    flags follow the token role, so a head can fit them"""
    rng = np.random.RandomState(seed)
    f = lambda *s: np.zeros(s, np.float32)  # noqa: E731
    pos, dirv, valid, ytype, y, ylong = f(B, K, 2), f(B, K, 2), np.zeros((B, K), bool), np.zeros((B, K), np.int64), np.zeros((B, K, K), np.uint8), np.zeros((B, K, K), bool)
    yscale = np.full((B, K, K, 2), np.nan, np.float32)
    dirv[..., 1] = 1.0
    for b in range(B):
        th = rng.uniform(0, 2 * np.pi, 3)
        u = lambda t: np.array([-np.sin(t), np.cos(t)])  # noqa: E731
        start = [rng.uniform(-25, 25, 2) for _ in range(3)]
        start[1] = start[0] + u(th[0]) * (2 * 9 + 12)
        th[1] = th[0]
        lanes = [list(range(10 * l, 10 * l + 10)) for l in range(3)]
        for l, ids in enumerate(lanes):
            for n, i in enumerate(ids):
                pos[b, i], dirv[b, i], valid[b, i], ytype[b, i] = start[l] + u(th[l]) * 2.0 * n, u(th[l]), True, 2 if n == 0 and l == 1 else 1
                if n:
                    y[b, i - 1, i] = 1
        y[b, 9, 10], ylong[b, 9, 10], yscale[b, 9, 10] = 1, True, (0.3, 0.4)
        for n, i in enumerate(range(30, 34)):                              # duplicates of tokens 3, 12, 22, 25
            src = (3, 12, 22, 25)[n]
            pos[b, i], dirv[b, i], valid[b, i] = pos[b, src] + u(th[src // 10] + np.pi / 2) * 0.5, dirv[b, src], True
            y[b, src - 1, i] = 1
        for n in range(34, K - rng.randint(2, 8)):                         # extra tokens that belong to no lane
            pos[b, n], dirv[b, n], valid[b, n] = rng.uniform(-40, 40, 2), u(rng.uniform(0, 2 * np.pi)), True
    ylong |= (y > 0) & (np.linalg.norm(pos[:, None] - pos[:, :, None], axis=-1) > SHORT)
    e = np.where(ytype > 0, 2.5, np.where(valid, -1.0, -6.0)).astype(np.float32)
    flags = (-3.0 + 6.0 * (np.arange(8) == (ytype[..., None] % 8))).astype(np.float32)
    r = lambda *s: rng.randn(*s).astype(np.float32)  # noqa: E731
    batch = dict(tok=torch.from_numpy(r(B, K, TOK) * valid[..., None]), pos=torch.from_numpy(pos), dirv=torch.from_numpy(dirv), e=torch.from_numpy(e), e_raw=torch.from_numpy(e + 0.3 * r(B, K)),
                 flags=torch.from_numpy(flags), s=torch.from_numpy(r(B, K)), uout=torch.from_numpy(r(B, K)), uin=torch.from_numpy(r(B, K)), valid=torch.from_numpy(valid), ytype=torch.from_numpy(ytype),
                 y=torch.from_numpy(y), ylong=torch.from_numpy(ylong), yscale=torch.from_numpy(yscale))
    batch["logb_pix"] = torch.from_numpy(r(B, K))                              # the sigma chain's extra input (a random logit), drawn last: the values above are the old ones
    return batch
