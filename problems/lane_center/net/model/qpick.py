"""The node pick: a layer of the token head without a parameter that thins the nodes along the lane, with no processing order (off unless a run's args hold
`node_pick` = the reach in metres). A token is switched off by a STRONGER token of its direction that is itself on and lies within an ellipse along that
token's heading (`reach` along, SIDE across); all tokens are updated at once:

    k_i <- prot_i + (1 - prot_i) x prod over the near, stronger j of (1 - w_j k_j)          from k = 1, ROUNDS times

w_j = the node weight of token j (the head's key weight: only a node switches another off), prot_i = the probability that token i is an event node (fork,
merge, entry, exit, boundary): a token is protected as far as the HEAD reads it as an event, so a fork or merge that the head reads as a lane point can be
switched off. "Stronger": the larger node log odds, a token with prot > 0.5 above every other, equal values by position;
never by the token's index, so the result does not depend on the order of the tokens. With w and prot in {0, 1} the fixed point is what a strongest-first
pass keeps. Differentiable in w and prot through the last round only (the rounds before it are the same values without a graph); not in the order and not in the
positions. A token is PICKED when k > 0.5. Tests: net/tests/test_qpick.py"""
import torch

SIDE, SAME = 1.4, 0.5       # across the lane in metres; two tokens thin each other only when the cosine of their headings is above SAME (as `qthin`)
ROUNDS = 32                 # a chain of falling strength resolves one token per round: 32 tokens, about 64 m at the grid's 2 m (real frames: as 400 rounds)
EVENT_RANK = 1e4


def node_pick(w, score, prot, pos, dirv, valid, reach):
    """w, score, prot (B, K): node weight in [0, 1], its log odds (order only), event probability; pos, dirv (B, K, 2); valid (B, K) bool -> k (B, K) in [0, 1]"""
    assert reach > 0, reach
    w, prot, pos, h = w.float(), prot.float(), pos.detach().float(), dirv.detach().float()
    rank = score.detach().float() + EVENT_RANK * (prot.detach() > 0.5)
    rel = pos[:, :, None] - pos[:, None]                                    # rel[i, j] = p_i - p_j
    hj = h[:, None]                                                          # the heading of token j
    along = (rel * hj).sum(-1)
    side = hj[..., 0] * rel[..., 1] - hj[..., 1] * rel[..., 0]
    near = ((along / reach).square() + (side / SIDE).square() <= 1.0) & ((h @ h.transpose(1, 2)) > SAME) & valid[:, None, :]
    ri, rj = rank[:, :, None], rank[:, None]
    later = (rel[..., 0] < 0) | ((rel[..., 0] == 0) & (rel[..., 1] < 0))    # p_j after p_i by position: the tie rule
    hit = (near & ((rj > ri) | ((rj == ri) & later))).float()

    def step(k, w, prot):
        g = (hit * (w * k)[:, None, :]).clamp(max=1.0 - 1e-6)
        return prot + (1.0 - prot) * torch.log1p(-g).sum(-1).exp()

    with torch.no_grad():
        k = torch.ones_like(w)
        for _ in range(ROUNDS - 1):
            k = step(k, w, prot)
    return step(k, w, prot)
