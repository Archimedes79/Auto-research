"""The learned close-token step (card 02b "learn", D228 1a / 1b: merge very close nodes, trained end to end): the directional step of `qthin` whose suppression
kernel gets a small learned correction that can see where NOT to suppress (a junction, a fork). A layer of the forward with 385 parameters (the preset `dir14`; off unless a
run's args hold `token_nms_learn`; not together with `token_nms`, which is the same step without the correction).

Per token i the suppressors j are its k nearest VALID tokens by Euclidean distance (an index choice, no gradient: a gather on (B, K, k), never a (B, K, K, features) tensor).
With r_ij the elliptical distance of i from j along j's heading (`qthin.ellipse`):

    s_ij = sigmoid(z_ij) x gate_ij       gate: j stronger than i (`qthin.outranks`), h_i . h_j > `qthin.SAME`, j valid: all three hard, without gradient
    z_ij = (1 - r_ij + SHIFT x tanh(f(phi_ij))) / width          the fixed step's z with a learned shift of the radius, in radius units (at most +-SHIFT)
    phi_ij = [a / along, |s| / side, r, h_i . h_j, e_i / 4, e_j / 4, flags_p_i (8), flags_p_j (8)]      the geometry clipped to +-4, all of it DETACHED: the correction reads the
                                                                  situation and moves no position, heading, flag or logit (R14); the gradient reaches f through z only
    f = Linear(22, hidden) - ReLU - Linear(hidden, 1), the last layer zero (weight and bias): at the start the layer IS the fixed step on the k nearest valid tokens
    x_i  = gamma x max_j s_ij x (1 - protect x p_i), then e, e_p and valid are rewritten by `qthin.decay`, exactly as the fixed step does

Where r is far from 1 the sigmoid of width 0.02 is saturated, so a pair gives f a gradient only near the ellipse's edge (|1 - r| below about 0.1), and the hard cut of `valid` gives
none: what trains the layer is the head's loss through the rewritten e (the head reads it as an input and as a key weight). Tests: net/tests/test_lane_net.py (`_t_learned_nms`:
the start = `qthin.soft_nms`, the shift by hand, the k nearest, the features, the gradient, the checkpoint), net/tests/test_jlive_train.py (the loss path, the optimiser, model.pt)"""
import torch
import torch.nn as nn

from lane_center.net.model import qthin as QTH

NFLAG = 8                           # B''s flag channels (`qtargets.FLAGS`)
NF = 6 + 2 * NFLAG                  # the features of a pair
SHIFT = 1.0                         # the largest shift of the radius that the correction gives, in radius units (c of the card)
NEAR = 5.0                          # a gated pair is 'near' when |z| < NEAR: its sigmoid is not saturated, so it gives f a gradient (the log's `nms_near`)
E_SCALE, CLIP = 4.0, 4.0            # the existence logit is read as e / E_SCALE; the geometry features are clipped to +-CLIP radii (a pair that far apart never decides)
KEYS = QTH.NMS_KEYS + ("hidden", "k")
# named settings, as a run's args hold them (`lane_net.LaneNet`, jlive_train --token-nms-learn): the fixed step's numbers (`qthin.PRESETS`), the width of f and the neighbours per token
PRESETS = {"dir14": dict(QTH.PRESETS["dir14"], hidden=16, k=8)}


def nearest(pos, valid, k):
    """pos (B, K, 2), valid (B, K) -> (B, K, min(k, K)) the indices of the k nearest valid tokens of every token (itself never: a token with fewer than k valid neighbours gets
    invalid ones or itself as the rest, which the gates close); an index choice without gradient"""
    with torch.no_grad():
        p = pos.detach().float()
        d2 = (p[:, :, None] - p[:, None]).square().sum(-1)
        K = p.shape[1]
        d2 = d2.masked_fill(~valid[:, None, :] | torch.eye(K, dtype=torch.bool, device=p.device)[None], float("inf"))
        return d2.topk(min(k, K), dim=-1, largest=False).indices


class LearnedNms(nn.Module):
    """the learned close-token step (module docstring); cfg = a preset of `PRESETS` (`KEYS`); forward(tk) takes and gives the live tokens as `qthin.soft_nms` does"""

    def __init__(self, cfg):
        super().__init__()
        assert sorted(cfg) == sorted(KEYS), cfg
        self.fixed = QTH.settings({k: cfg[k] for k in QTH.NMS_KEYS})
        self.k, self.hidden = int(cfg["k"]), int(cfg["hidden"])
        assert self.k >= 1 and self.hidden >= 1, cfg
        self.f = nn.Sequential(nn.Linear(NF, self.hidden), nn.ReLU(), nn.Linear(self.hidden, 1))
        nn.init.zeros_(self.f[2].weight)
        nn.init.zeros_(self.f[2].bias)
        self.stats = {}                                                         # the numbers of the last call (per frame; device scalars, read by a trainer's log on its logged steps): `forward`

    def pairs(self, tk):
        """the live tokens -> (idx, r, gate, phi): the suppressors of every token i (B, K, k) as indices, the elliptical distances r (B, K, k) with the graph of the positions and
        headings, the hard gate (B, K, k) bool, the features phi (B, K, k, NF) without any graph"""
        along, side = self.fixed[:2]
        e, pos, d, valid = tk["e"].detach().float(), tk["pos"].float(), tk["dirv"].float(), tk["valid"].bool()      # e only as the hard order and as a feature
        flags = tk["flags_p"].float()
        assert flags.shape[-1] == NFLAG, flags.shape
        B, K = e.shape
        idx = nearest(pos, valid, self.k)
        bi = torch.arange(B, device=e.device)[:, None, None]
        rel = pos[:, :, None] - pos[bi, idx]                                    # rel[i, n] = p_i - p_j, j = idx[i, n]
        dj = d[bi, idx]                                                         # the heading of the suppressor j
        a, s, r = QTH.ellipse(rel, dj, along, side)
        cos = (d[:, :, None] * dj).sum(-1)
        gate = QTH.outranks(e[:, :, None], e[bi, idx], torch.arange(K, device=e.device)[None, :, None], idx) & (cos > QTH.SAME) & valid[bi, idx]
        phi = torch.cat([(a / along).clamp(-CLIP, CLIP)[..., None], (s.abs() / side).clamp(max=CLIP)[..., None], r.clamp(max=CLIP)[..., None], cos[..., None],
                         (e[:, :, None] / E_SCALE).expand_as(r)[..., None], (e[bi, idx] / E_SCALE)[..., None], flags[:, :, None].expand(-1, -1, idx.shape[-1], -1), flags[bi, idx]], -1)
        return idx, r, gate, phi.detach()

    def forward(self, tk):
        """tk: the live tokens (`lane_net.live_tokens`) -> the same dict with e, e_p and valid after the learned step (float32: call it outside the autocast)"""
        gamma, protect = self.fixed[3:]
        width = self.fixed[2]
        r, gate, phi = self.pairs(tk)[1:]
        shift = torch.tanh(self.f(phi)[..., 0])
        z = (1.0 - r + SHIFT * shift) / width
        with torch.no_grad():                                                   # the instrument: neither the output nor the graph depends on it
            n = gate.sum()
            self.stats = dict(pairs=n / gate.shape[0], near=((z.abs() < NEAR) & gate).sum() / gate.shape[0], shift=(shift * gate).sum() / n.clamp_min(1))
        return QTH.decay(tk, torch.sigmoid(z) * gate, gamma, protect)
