"""Simulators with known counterfactuals.

Controlled simulator: a window is X = m + s*z, where z has exactly zero mean and unit
standard deviation. (m, s) are therefore exactly the window statistics that instance
normalisation removes, and z is exactly what it keeps.
"""
from dataclasses import dataclass

import numpy as np

TAU = 1.0            # treatment effect (in units of s for the "next" outcome)
LEVEL_MEAN, LEVEL_SD = 100.0, 20.0
SCALE_BASE, SCALE_LOGSD = 5.0, 0.5
NEXT_LEVEL_COEF = 5.0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def shape_policy(z_last):
    return 0.5 * z_last


@dataclass
class Data:
    x: np.ndarray       # (n, T, channels) raw history; channel 0 is the normalised series
    a: np.ndarray       # (n,) treatment index
    y: np.ndarray       # (n,) factual outcome
    y_cf: np.ndarray    # (n, n_actions) noise-free potential outcomes


def controlled(n, gamma, beta, outcome="exogenous", T=12, seed=0):
    """gamma: level -> treatment. beta: level -> outcome (beyond affine equivariance)."""
    rng = np.random.default_rng(seed)
    u = np.zeros((n, T))
    u[:, 0] = rng.normal(size=n)
    for t in range(1, T):
        u[:, t] = 0.7 * u[:, t - 1] + rng.normal(size=n) * np.sqrt(1 - 0.49)
    z = (u - u.mean(1, keepdims=True)) / u.std(1, keepdims=True)
    level = rng.normal(size=n)
    m = LEVEL_MEAN + LEVEL_SD * level
    s = SCALE_BASE * np.exp(SCALE_LOGSD * rng.normal(size=n))
    x = m[:, None] + s[:, None] * z
    a = (rng.random(n) < sigmoid(gamma * level + shape_policy(z[:, -1]))).astype(int)
    g = 0.5 * z[:, -1] + 0.5 * np.tanh(z[:, -2])
    acts = np.array([0.0, 1.0])[None, :]
    if outcome == "exogenous":
        y_cf = g[:, None] + TAU * acts + beta * level[:, None]
        noise = 0.5 * rng.normal(size=n)
    elif outcome == "next":
        y_cf = m[:, None] + s[:, None] * (g[:, None] + TAU * acts) + NEXT_LEVEL_COEF * beta * level[:, None]
        noise = 0.5 * s * rng.normal(size=n)
    else:
        raise ValueError(outcome)
    y = y_cf[np.arange(n), a] + noise
    return Data(x[:, :, None], a, y, y_cf)


# ---- Tumour growth (Geng et al. 2017), the usual benchmark for this literature. ----
# Constants and policy follow the MIT-licensed CausalTransformer simulator; vectorised here.
def volume(d):
    return np.pi / 6 * d ** 3


def diameter(v):
    return (6 * v / np.pi) ** (1 / 3)


D_MAX = 13.0
STAGES = {"I": (1.72, 4.70, 0.3, 5.0, 1432), "II": (1.96, 1.63, 0.3, 13.0, 128),
          "IIIA": (1.91, 9.40, 0.3, 13.0, 1306), "IIIB": (2.76, 6.87, 0.3, 13.0, 7248),
          "IV": (3.86, 8.82, 0.3, 13.0, 12840)}
ACTIONS = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])   # (chemo, radio)


def tumour(n, gamma, window=15, horizon=40, seed=0, randomise_last=False):
    """One decision point per patient. Returns history (volume, chemo dose, radio dose) and
    next-day volume under all four actions."""
    from scipy.stats import truncnorm
    rng = np.random.default_rng(seed)
    N = n * 4                                            # oversample; early exits are dropped
    p = np.array([v[4] for v in STAGES.values()], float)
    stage = rng.choice(len(p), N, p=p / p.sum())
    mu, sd, lo, hi = np.array([v[:4] for v in STAGES.values()])[stage].T
    d0 = np.exp(mu + sd * truncnorm.rvs((np.log(lo) - mu) / sd, (np.log(hi) - mu) / sd, size=N, random_state=rng))
    ma, sa, mr, sr, corr = 0.0398, 0.168, 7e-5, 7.23e-3, 0.87
    cov = [[sa ** 2, corr * sa * sr], [corr * sa * sr, sr ** 2]]
    par = rng.multivariate_normal([ma, mr], cov, size=N * 4)
    par = par[(par > 0).all(1)][:N]
    if len(par) < N:
        raise RuntimeError("too few valid parameter draws")
    kind = rng.integers(1, 4, N)
    alpha, rho = par[:, 0] + ma * 0.1 * (kind == 1), par[:, 1]
    bc = 0.028 + 0.0007 * rng.normal(size=N) + 0.028 * 0.1 * (kind == 3)
    K = volume(30.0)

    def step(v, chemo, radio, eps=0.0):
        return v * (1 + rho * np.log(K / v) - bc * chemo - (alpha * radio + alpha / 10 * radio ** 2) + eps)

    V, C, R, act = (np.zeros((N, horizon + 1)) for _ in range(4))
    V[:, 0] = volume(d0)
    end = np.full(N, horizon)                            # first day the patient is no longer simulated
    alive = np.ones(N, bool)
    dcf = np.zeros((N, horizon, 4))
    for t in range(horizon):
        hist = diameter(V[:, max(0, t - window):t]).mean(1) if t else np.zeros(N)
        prob = sigmoid(gamma / D_MAX * (hist - D_MAX / 2))
        ch, ra = rng.random(N) < prob, rng.random(N) < prob
        carry = C[:, t - 1] * 0.5 if t else 0.0
        C[:, t], R[:, t], act[:, t] = carry + 5.0 * ch, 2.0 * ra, ch + 2 * ra
        safe = np.where(alive, V[:, t], 1.0)
        for k, (c, r) in enumerate(ACTIONS):
            dcf[:, t, k] = np.clip(step(safe, carry + 5.0 * c, 2.0 * r), 0, volume(D_MAX))
        nxt = step(safe, C[:, t], R[:, t], 0.01 * rng.normal(size=N))
        nxt = np.clip(nxt, 0, volume(D_MAX))
        gone = alive & ((nxt >= volume(D_MAX)) | (rng.random(N) < np.exp(-nxt * 5.8e8)))
        V[:, t + 1] = nxt
        end[gone] = t + 1
        alive &= ~gone
    ok = np.flatnonzero(end > window)                    # day t needs a full window and V[t] live
    if len(ok) < n:
        raise RuntimeError(f"only {len(ok)} of {n} patients have a full window")
    ok = ok[:n]
    t = window + (rng.random(n) * (end[ok] - window)).astype(int)
    idx = t[:, None] + np.arange(-window + 1, 1)[None]
    vol = V[ok[:, None], idx]
    # Doses are listed one day behind volume, so today's (post-decision) dose is never shown.
    x = np.stack([vol, C[ok[:, None], idx - 1] / 5, R[ok[:, None], idx - 1] / 2], -1)
    a, y = act[ok, t].astype(int), V[ok, t + 1]
    if randomise_last:                                   # same histories, final decision by coin flip: no confounding left
        a = rng.integers(0, 4, n)
        y = np.clip(dcf[ok, t, a] + 0.01 * V[ok, t] * rng.normal(size=n), 0, volume(D_MAX))
    return Data(x, a, y, dcf[ok, t])
