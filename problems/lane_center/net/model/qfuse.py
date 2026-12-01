"""The sigma chain's shared constants and helpers (PLAN_sigma_chain.md 6.2): the bounded scale across the lane line, its logit, and the gates of the fusion.
Package A adds `fuse` here; every other package imports only what is in this first version.

    scale(raw)    the scale b in metres from a logit: SIG_LO + (SIG_HI - SIG_LO) * sigmoid(raw); any shape, the dtype of the input
    raw_of(b)     the logit that gives the scale b (a float): raw_of(0.3) = -2.9178
"""
import math

SIG_LO, SIG_HI = 0.1, 4.0                       # m: the bounds of every scale across a line
SIG_INIT = 0.3                                  # m: where the scale of a token and of a pixel starts (the champion's median miss is 0.27 m)
COMMON_INIT = 0.05                              # m: the common-mode scale of a curve sample at the start
COS_MIN, LAT_MAX = 0.5, 1.5                     # the fusion's gates: the two headings within 60 degrees; the parent's line within 1.5 m of the token
FUSE_KEYS = ("window", "thr", "rounds")         # the keys of a chain dict (`LaneNet(chain=)`)


def scale(raw):
    """b in (SIG_LO, SIG_HI) metres from a logit (a tensor of any shape and float dtype)"""
    return SIG_LO + (SIG_HI - SIG_LO) * raw.sigmoid()


def raw_of(b):
    """the logit whose scale is b (SIG_LO < b < SIG_HI)"""
    p = (b - SIG_LO) / (SIG_HI - SIG_LO)
    return math.log(p / (1.0 - p))
