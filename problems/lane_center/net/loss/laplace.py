"""The Laplace negative log-likelihood of the sigma chain (PLAN_sigma_chain.md 6.2), the one form every package uses.

    laplace_nll(r, b, beta=0.5)  = b.detach() ** (2 beta) * (r / b + log b)         elementwise

r the residual across a lane line in metres (>= 0), b the scale (> 0). The weight is the beta-NLL of Seitzer et al. 2022 (detached): with beta = 0.5 the gradient
on r is 1 whatever b is (the sign of a miss, as the distance of D182) and on b it is 1 - r / b (the Laplace fixed point b = r); beta = 0 is the plain NLL.
"""


def laplace_nll(r, b, beta=0.5):
    """see the module docstring; r and b broadcast, the result has their shape"""
    return b.detach() ** (2.0 * beta) * (r / b + b.log())
