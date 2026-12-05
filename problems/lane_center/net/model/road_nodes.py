"""E473: the road branch of a token head with road nodes (`stage2.road_nodes`; off by default). The road graph beside the lane graph: the ROAD NODES are
slots of the pyramid's 4 m grid (a cell and a travel sector, `net/prep/road_nodes.py`), proposed from the DETACHED pyramid, carried through three
self-attention layers of their own and, between them, through joint layers with the lane tokens (`jtoken.JointLayer`), then read by a link head and a type head.

    road = RoadNodes(width, d, heads, ffn, joint, cross, seed)   # built by `lane_net.build_head`, held by the token head as `rnodes`
    slots, nodes = road.propose(P)                 # in `LaneNet.tokens`; P = the pyramid's outputs (read detached)
    state = road.start(nodes, pos, dirv, w)        # in the head's forward beside lane layer 1: road layer 1 and the geometry of the exchange
    x = road.after(i, state, x, g, logw, valid)    # after lane layer i + 1: joint layer i + 1 (when there is one), then road layer i + 2
    out = road.read(state)                         # rn_link (B, R, R, 2) logits "next" / "two further", rn_cand (B, R, R) bool, rn_types (B, R, 7) logits

R = NODES = 256: the slots with the largest existence logit are the road nodes, in training too (no slot is chosen with the ground truth).
slots = what the road loss reads: exist (B, 2500) logits, off (B, 2500, 2) m from the cell centre (within +-2.5), dirv (B, 2500, 2) unit, sel (B, R) the
slots of the road nodes. nodes = what the head reads (NODE_KEYS): rn_tok (B, R, d), rn_pos (B, R, 2) m and rn_dirv (B, R, 2), both detached, rn_e (B, R) the
existence logit (its sigmoid is the node's key weight, read detached).
Nothing of a loss behind the road features reaches a weight outside the road side: the proposal reads the pyramid detached, the road queries of a joint layer
read the lane tokens detached. Every module here draws from a generator state of its own (seed + SEED_OFFSET) inside `fork_rng`: the random starts of the
token head, the node head and the pyramid are those of a network without road nodes. Tests: net/tests/test_road_nodes.py"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lane_center.net.model import context as CX
from lane_center.net.model import jtok as JT
from lane_center.net.model import jtoken as JK
from lane_center.net.prep import road_nodes as RNP

SECTORS = RNP.SECTORS
NODES = 256                                                            # road nodes per frame
LAYERS = 3                                                             # road self-attention layers, one beside each lane layer
OFF = 2.5                                                              # m: the largest offset of a node from its cell centre, per axis
REACH = 12.0                                                           # m: the link candidates
SEED_OFFSET = 104729                                                   # the road side's generator: the head seed + this
NODE_KEYS = ("rn_tok", "rn_pos", "rn_dirv", "rn_e")


class RoadNodes(nn.Module):
    """width = the width of B''s pyramid (its 4 m and 2 m levels are 3 x width channels each); d, heads, ffn = the token head's; joint = the joint layers
    (0 - 2); cross = 'open' or 'blocked' (the joint layers' pairs across the two sets)"""

    NODE_KEYS = NODE_KEYS

    def __init__(self, width=48, d=JK.D, heads=4, ffn=128, joint=2, cross="open", seed=0):
        super().__init__()
        assert cross in ("open", "blocked") and 0 <= joint < LAYERS and d % heads == 0, (cross, joint, d, heads)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed) + SEED_OFFSET)
            self.ctx = CX.ContextAttn(6 * width, d, rounds=1, heads=heads, ffn=ffn)
            self.slot = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.GELU(), nn.Linear(128, SECTORS * 5))     # existence, offset (2), heading (2)
            self.cell, self.sector = nn.Linear(d, d), nn.Embedding(SECTORS, d)
            self.pp, self.pd = nn.Linear(16, d, bias=False), nn.Linear(2, d, bias=False)
            self.layers = nn.ModuleList([JK.SelfLayer(d, heads, ffn) for _ in range(LAYERS)])
            self.joints = nn.ModuleList([JK.JointLayer(d, heads, ffn, cross == "open") for _ in range(joint)])
            self.ln = nn.LayerNorm(d)
            self.q, self.k = nn.Linear(d, 32), nn.Linear(d, 32)
            self.pair = nn.Sequential(nn.Linear(32 + 32 + JT.NG, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2))      # next, two further
            self.types = nn.Linear(d, JK.NTYPE)
        with torch.no_grad():                                             # a slot starts at existence 0.047, at its cell centre, heading along its sector
            self.slot[-1].weight *= 0.1
            self.slot[-1].bias.zero_()
            self.slot[-1].bias[0::5] = -3.0
        turn = torch.arange(SECTORS) * (2 * math.pi / SECTORS)
        self.register_buffer("axis", torch.stack([turn.cos(), turn.sin()], -1), persistent=False)
        self.register_buffer("centres", RNP.slot_centres(), persistent=False)

    def side_params(self):
        """the road side: everything here but the lane halves of the joint layers (those belong to the token head)"""
        lane = {id(p) for j in self.joints for p in j.lane.parameters()}
        return [p for p in self.parameters() if id(p) not in lane]

    def propose(self, P):
        """P = the pyramid's outputs (feat4 (B, 3 w, 25, 25), feat2 (B, 3 w, 50, 50), read DETACHED) -> (slots, nodes) of the module docstring"""
        c = self.ctx(torch.cat([P["feat4"].detach(), F.avg_pool2d(P["feat2"].detach(), 2)], 1))        # (B, 625, d)
        B, _, d = c.shape
        s = self.slot(c).view(B, -1, SECTORS, 5).float()
        exist = s[..., 0].flatten(1)
        off = (OFF * torch.tanh(s[..., 1:3])).flatten(1, 2)
        dirv = F.normalize(self.axis + s[..., 3:5], dim=-1).flatten(1, 2)
        sel = exist.detach().topk(NODES, 1).indices
        at = lambda t: t.gather(1, sel[..., None].expand(-1, -1, 2)).detach()  # noqa: E731
        pos, head = self.centres[sel] + at(off), at(dirv)
        tok = self.cell(c.gather(1, (sel // SECTORS)[..., None].expand(-1, -1, d))) + self.sector(sel % SECTORS) + self.pp(CX.fourier(pos)) + self.pd(head)
        return dict(exist=exist, off=off, dirv=dirv, sel=sel), dict(rn_tok=tok, rn_pos=pos, rn_dirv=head, rn_e=exist.gather(1, sel))

    def start(self, nodes, pos, dirv, w):
        """nodes = the head's reading of NODE_KEYS; pos, dirv (B, K, 2), w (B, K) = the lane tokens' positions, headings and input existence -> the state of
        the road side after road layer 1"""
        # the existence score weighs the node as a key and enters its pair features, DETACHED: only the slot loss moves it (it is the road graph's node score;
        # in `open` the lane loss would else rewrite it through the attention)
        rpos, rdirv, wr = nodes["rn_pos"].float(), nodes["rn_dirv"].float(), nodes["rn_e"].float().detach().sigmoid()
        g = JT.pair_geometry(rpos, rdirv, e=wr)[0]
        state = dict(g=g, logw=(wr + 1e-3).log(), valid=torch.ones_like(wr, dtype=torch.bool))
        if len(self.joints):
            state["g_lane"] = JT.pair_between((pos, dirv, w), (rpos, rdirv, wr))                              # lane queries -> road keys
            state["g_road"] = JT.pair_between((rpos, rdirv, wr), (pos.detach(), dirv.detach(), w.detach()))   # road queries -> lane keys, the lane side cut
        state["y"] = self.layers[0](nodes["rn_tok"], g, state["logw"], state["valid"])
        return state

    def after(self, i, state, x, g, logw, valid):
        """after lane layer i + 1: joint layer i + 1 (when there is one), then road layer i + 2. x (B, K, d) the lane features, g their pair features, logw
        the key weight that the next lane layer uses, valid -> x"""
        y = state["y"]
        if i < len(self.joints):
            x, y = self.joints[i](x, y, (g, state["g_lane"]), (state["g_road"], state["g"]), logw, state["logw"], valid)
        state["y"] = self.layers[i + 1](y, state["g"], state["logw"], state["valid"])
        return x

    def read(self, state):
        """-> the road graph: rn_link, rn_cand, rn_types of the module docstring"""
        y, g = self.ln(state["y"]), state["g"]
        R = y.shape[1]
        q, k = self.q(y), self.k(y)
        pair = torch.cat([q[:, :, None].expand(-1, -1, R, -1), k[:, None].expand(-1, R, -1, -1), g.to(q.dtype)], -1)
        cand = (g[..., 2] * 20.0 <= REACH) & ~torch.eye(R, dtype=torch.bool, device=y.device)       # g[..., 2] = the chord / 20
        return dict(rn_link=self.pair(pair).float(), rn_cand=cand, rn_types=self.types(y).float())
