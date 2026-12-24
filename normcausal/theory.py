"""Asymptotic ATE bias of estimators that adjust for the normalised window only.

With N(X) = z and level independent of z, adjusting for z leaves
    Delta = E_z[ E[level | A=1, z] - E[level | A=0, z] ].
Exogenous outcome:  bias = beta * Delta
RevIN, next value:  bias = c * beta * E[s] * E[1/s] * Delta   (squared loss on (y-m)/s)
E[s]E[1/s] >= 1 by Jensen, so varying volatility amplifies the RevIN bias.
"""
import numpy as np

from .sims import NEXT_LEVEL_COEF, SCALE_LOGSD, controlled, shape_policy, sigmoid


def delta(gamma, seed=123, n=20000):
    x = controlled(n, 0.0, 0.0, seed=seed).x[:, :, 0]
    z_last = (x[:, -1] - x.mean(1)) / x.std(1)
    nodes, w = np.polynomial.hermite_e.hermegauss(60)
    w = w / w.sum()
    p = sigmoid(gamma * nodes[None] + shape_policy(z_last)[:, None])
    e1 = (p * nodes * w).sum(1) / (p * w).sum(1)
    e0 = ((1 - p) * nodes * w).sum(1) / ((1 - p) * w).sum(1)
    return float((e1 - e0).mean())


def predicted_bias(gamma, beta, outcome):
    b = beta * delta(gamma)
    return b if outcome == "exogenous" else NEXT_LEVEL_COEF * np.exp(SCALE_LOGSD ** 2) * b
