"""The Laplace negative log-likelihood of the sigma chain (PLAN_sigma_chain.md 6.2), the one form every package uses.

    laplace_nll(r, b, beta=0.5)  = b.detach() ** (2 beta) * (r / b + log b)         elementwise

r the residual across a lane line in metres (>= 0), b the scale (> 0). The weight is the beta-NLL of Seitzer et al. 2022 (detached): with beta = 0.5 the gradient
on r is 1 whatever b is (the sign of a miss, as the distance of D182) and on b it is 1 - r / b (the Laplace fixed point b = r); beta = 0 is the plain NLL.

The NLL is the sum of two parts, `laplace_fit` (the miss: b.detach() ** (2 beta) r / b) and `laplace_norm` (the scale alone: b.detach() ** (2 beta) log b, with
beta = 0.5 the b log b of the value). The curve loss weights them differently: the miss by the link's probability, the scale part not (curves.curve_loss).
"""


def laplace_nll(r, b, beta=0.5):
    """see the module docstring; r and b broadcast, the result has their shape"""
    return b.detach() ** (2.0 * beta) * (r / b + b.log())


def laplace_fit(r, b, beta=0.5):
    """the part of `laplace_nll` that holds the miss r; the two parts add up to `laplace_nll` (test_qfuse)"""
    return b.detach() ** (2.0 * beta) * (r / b)


def laplace_norm(b, beta=0.5):
    """the part of `laplace_nll` that holds the scale alone: it does not depend on where a curve runs"""
    return b.detach() ** (2.0 * beta) * b.log()
