import numpy as np
import pytest

from normcausal.models import Encoder, aipw, window_stats
from normcausal.sims import ACTIONS, controlled, tumour, sigmoid
from normcausal.theory import delta, predicted_bias


def test_three_price_zscore_erases_size_of_late_rise():
    x = np.array([[1000., 1000., 1010.], [1000., 1000., 2000.]])[:, :, None]
    z = Encoder("instance", x)(x)[0].numpy()
    assert np.allclose(z[0], z[1], atol=1e-2)          # the flaw in the original prototype


def test_window_stats_are_exactly_the_latent_level_and_scale():
    d = controlled(500, 1, 1, seed=1)
    x2 = d.x * 3 + 7
    e = Encoder("instance", d.x)
    assert np.allclose(e(d.x)[0], e(x2)[0], atol=1e-4)


def test_stats_arm_is_invertible():
    d = controlled(200, 1, 1, seed=2)
    e = Encoder("instance+stats", d.x)
    z, c = e(d.x)
    st = c.numpy() * e.ss + e.sm
    assert np.allclose(z.numpy()[:, :, 0] * np.exp(st[:, 1:]) + st[:, :1], d.x[:, :, 0], rtol=1e-3)


def test_non_stats_arms_never_see_statistics():
    d = controlled(50, 1, 1)
    for arm in ("global", "instance", "revin"):
        assert (Encoder(arm, d.x)(d.x)[1] == 0).all()


def test_theory_zero_without_both_arrows_and_matches_simulation():
    assert abs(delta(0.0)) < 1e-9 and predicted_bias(2, 0, "exogenous") == 0
    # Oracle regression on z only: stratify finely on z_last, the only policy-relevant shape.
    d = controlled(400000, 1.5, 1.0, seed=3)
    m, s = window_stats(d.x)
    zl = (d.x[:, -1, 0] - m) / s
    lev = (m - 100) / 20
    bins = np.digitize(zl, np.quantile(zl, np.linspace(0, 1, 41)[1:-1]))
    est = np.mean([lev[(bins == b) & (d.a == 1)].mean() - lev[(bins == b) & (d.a == 0)].mean() for b in range(40)])
    assert est == pytest.approx(delta(1.5), abs=0.02)


def test_aipw_consistent_with_wrong_outcome_model_and_true_propensity():
    d = controlled(400000, 1.0, 1.0, seed=4)
    m, s = window_stats(d.x)
    e = sigmoid((m - 100) / 20 + 0.5 * (d.x[:, -1, 0] - m) / s)
    psi = aipw(d.y, d.a, np.zeros((len(d.y), 2)), e, clip=1e-6)
    assert psi.mean() == pytest.approx(1.0, abs=0.03)


def test_tumour_counterfactual_matches_factual_and_confounding_grows():
    d = tumour(1500, 8, seed=0)
    assert np.isfinite(d.x).all() and d.y_cf.shape == (1500, len(ACTIONS))
    f = d.y_cf[np.arange(1500), d.a]
    assert np.abs(d.y - f).max() <= 0.06 * d.x[:, -1, 0].max()
    assert (d.y_cf[:, 3] <= d.y_cf[:, 0] + 1e-9).all()    # treating never grows the tumour
    level = d.x[:, :, 0].mean(1)
    assert level[d.a == 3].mean() > 1.5 * level[d.a == 0].mean()
    d0 = tumour(1500, 0, seed=0)
    assert np.allclose(np.bincount(d0.a, minlength=4) / 1500, .25, atol=.05)


def test_revin_bias_formulas_without_neural_networks():
    """Closed-form z-only nuisances: plug-in keeps the Jensen factor, AIPW cancels it."""
    n, gamma = 400000, 1.5
    d = controlled(n, gamma, 1.0, "next", seed=5)
    m, s = window_stats(d.x)
    zl = (d.x[:, -1, 0] - m) / s
    bins = np.digitize(zl, np.quantile(zl, np.linspace(0, 1, 41)[1:-1]))
    z2 = np.tanh((d.x[:, -2, 0] - m) / s)
    r = (d.y - m) / s - 0.5 * zl - 0.5 * z2           # remove the known shape effect
    f, e = np.zeros((n, 2)), np.zeros(n)
    for b in range(40):
        q = bins == b
        e[q] = d.a[q].mean()
        for k in (0, 1):
            f[q, k] = r[q & (d.a == k)].mean()
    mu = m[:, None] + s[:, None] * (f + (0.5 * zl + 0.5 * z2)[:, None])
    truth = (d.y_cf[:, 1] - d.y_cf[:, 0]).mean()
    assert (mu[:, 1] - mu[:, 0]).mean() - truth == pytest.approx(predicted_bias(gamma, 1, "next"), rel=0.03)
    assert aipw(d.y, d.a, mu, e).mean() - truth == pytest.approx(predicted_bias(gamma, 1, "next", "aipw"), rel=0.03)


def test_rejection_sampling_keeps_covariates_and_effect_but_confounds():
    from normcausal.x5 import reject
    rng = np.random.default_rng(0)
    n = 400000
    c = rng.normal(size=n)
    a = (rng.random(n) < 0.5).astype(int)
    y = 2 * c + a * (1 + 0.5 * c) + rng.normal(size=n)
    p = sigmoid(c)
    k = reject(a, p, rng)
    assert c[k].mean() == pytest.approx(0, abs=0.01) and c[k].std() == pytest.approx(1, abs=0.01)
    b = np.abs(p[k] - 0.7) < 0.02
    assert a[k][b].mean() == pytest.approx(0.7, abs=0.02)
    assert y[k][a[k] == 1].mean() - y[k][a[k] == 0].mean() > 2                     # naive is confounded
    ak, yk, pk = a[k], y[k], p[k]
    assert (ak * yk / pk - (1 - ak) * yk / (1 - pk)).mean() == pytest.approx(1, abs=0.04)   # truth recovered


def test_leakage_bound_holds_and_tightens():
    """|E_z[E[l|1,z]-E[l|0,z]]| <= sqrt(1-R2) * sqrt(E[1/(e_z(1-e_z))]) for standardised l."""
    rng = np.random.default_rng(1)
    n = 400000
    prev = np.inf
    for rho in (0.0, 0.6, 0.95):                        # corr(shape, level); R2 = rho^2
        z = rng.normal(size=n)
        l = rho * z + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
        a = rng.random(n) < sigmoid(1.5 * l + 0.3 * z)
        bins = np.digitize(z, np.quantile(z, np.linspace(0, 1, 101)[1:-1]))
        e = np.array([a[bins == b].mean() for b in range(100)])
        d = np.mean([l[(bins == b) & a].mean() - l[(bins == b) & ~a].mean() for b in range(100)])
        bound = np.sqrt(1 - rho ** 2) * np.sqrt((1 / (e * (1 - e))).mean())
        assert 0 < d <= bound and d < prev
        prev = d


def test_sequence_theory_matches_single_decision_and_simulation():
    from normcausal import sequence as q
    from normcausal.theory import delta
    assert abs(q.predicted(1, 1.0) - delta(1.0)) < 0.01
    # Without neural networks: average level by plan, adjusting for the normalised blocks with their exact plan probability.
    K, g, n = 3, 1.0, 400000
    x, a, y, truth = q.simulate(n, K, g, seed=5)
    z = ((x - x.mean(2, keepdims=True)) / x.std(2, keepdims=True))[:, :, -1]
    nodes, w = np.polynomial.hermite_e.hermegauss(40)
    est = []
    for plan in (1, 0):
        idx = (a == plan).all(1)
        like = np.tile(w / w.sum(), (idx.sum(), 1))
        for k in range(K):
            p = q.sigmoid(g * (nodes[None] + q.FEEDBACK * plan * k) + 0.5 * z[idx, k][:, None])
            like *= p if plan else 1 - p
        v = 1 / like.sum(1)                               # 1 / P(plan | normalised blocks)
        est.append((v * y[idx]).sum() / v.sum())
    assert abs((est[0] - est[1] - truth) - q.predicted(K, g)) < 0.03


def test_revin_loss_scale_and_nonproportional_effect():
    """RevIN limits without neural networks: the loss scale sets the bias factor, and an additive effect is misread even in a trial."""
    from normcausal.theory import delta, predicted_bias
    rng = np.random.default_rng(3)
    n = 1000000
    z, l, s = rng.normal(size=n), rng.normal(size=n), 5 * np.exp(0.5 * rng.normal(size=n))
    bins = np.digitize(z, np.quantile(z, np.linspace(0, 1, 51)[1:-1]))
    def contrast(v, a, w):
        f = lambda k: np.bincount(bins, (a == k) * w * v, 50) / np.bincount(bins, (a == k) * w, 50)
        return ((f(1) - f(0)) * np.bincount(bins) / n).sum() * s.mean()
    a = rng.random(n) < 1 / (1 + np.exp(-l - 0.5 * z))
    r = 0.5 * z + a + 5 * l / s
    for w, loss in ((np.ones(n), "normalised"), (s ** 2, "denorm")):
        assert abs(contrast(r, a, w) - s.mean() - predicted_bias(1.0, 1.0, "next", "plug-in", loss)) < 0.12
    a = rng.random(n) < 0.5
    r = 0.5 * z + a / s                                    # additive effect of exactly 1, randomised
    assert abs(contrast(r, a, np.ones(n)) - np.exp(0.25)) < 0.02
    assert abs(contrast(r, a, s ** 2) - np.exp(-0.25)) < 0.02


def test_load_skips_files_of_other_analyses():
    from normcausal.analyse import load
    d = load("x5")                                          # results/x5_placebo.csv has other columns and no arms
    assert set(d.encoder) == {"gru", "chronos"} and d.arm.notna().all()
