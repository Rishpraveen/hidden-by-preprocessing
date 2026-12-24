"""Asymptotic ATE bias of estimators that adjust for the normalised window only.

With N(X) = z and level independent of z, adjusting for z leaves
    Delta = E_z[ E[level | A=1, z] - E[level | A=0, z] ].
Exogenous outcome:  bias = beta * Delta
RevIN, next value:  bias = c * beta * E[s] * E[1/s] * Delta   (squared loss on (y-m)/s)
E[s]E[1/s] >= 1 by Jensen, so varying volatility amplifies the plug-in RevIN bias.
AIPW whose propensity also sees only z: the residual correction cancels that factor,
leaving c * beta * Delta. (Derived after seeing pilot results, unlike the two lines above;
checked without neural networks in tests/test_core.py.)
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


def predicted_bias(gamma, beta, outcome, estimator="plug-in"):
    b = beta * delta(gamma)
    if outcome == "exogenous":
        return b
    return NEXT_LEVEL_COEF * b * (np.exp(SCALE_LOGSD ** 2) if estimator == "plug-in" else 1.0)
