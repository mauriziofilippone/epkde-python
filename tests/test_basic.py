"""
Basic sanity tests for bayeskde.

Run with:  pytest tests/test_basic.py -v
"""

import numpy as np
import pytest
from bayeskde import (
    ep_kde_isotropic, ep_kde_diagonal, ep_kde_full, ep_kde_online,
    kde_predict, model_evidence,
)

RNG = np.random.default_rng(42)
N, D = 60, 2
X = RNG.standard_normal((N, D))


# ---------------------------------------------------------------------------
# Isotropic
# ---------------------------------------------------------------------------
class TestIsotropic:

    def test_returns_positive_parameters(self):
        fit = ep_kde_isotropic(X, prior_shape=1.0, prior_rate=1.0)
        assert fit is not None
        assert fit.post_shape > 0
        assert fit.post_rate  > 0

    def test_finite_log_evidence(self):
        fit = ep_kde_isotropic(X, prior_shape=1.0, prior_rate=1.0)
        assert np.isfinite(fit.log_evidence)

    def test_flat_prior_converges(self):
        fit = ep_kde_isotropic(X, prior_shape=0.0, prior_rate=0.0)
        assert fit is not None
        assert np.isfinite(fit.log_evidence)

    def test_univariate(self):
        x1d = RNG.standard_normal(50)
        fit = ep_kde_isotropic(x1d, prior_shape=1.0, prior_rate=1.0)
        assert fit is not None
        assert fit.post_shape > 0

    def test_factor_lengths(self):
        fit = ep_kde_isotropic(X, prior_shape=1.0, prior_rate=1.0)
        assert fit.shape_factors.shape    == (N,)
        assert fit.rate_factors.shape     == (N,)
        assert fit.log_norm_factors.shape == (N,)

    def test_mean_precision_matches(self):
        fit = ep_kde_isotropic(X, prior_shape=1.0, prior_rate=1.0)
        assert np.isclose(fit.post_mean_precision,
                          fit.post_shape / fit.post_rate)


# ---------------------------------------------------------------------------
# Diagonal
# ---------------------------------------------------------------------------
class TestDiagonal:

    def test_returns_valid_parameters(self):
        fit = ep_kde_diagonal(X,
                              prior_shape=np.ones(D),
                              prior_rate=np.ones(D))
        assert fit is not None
        assert fit.post_shape.shape == (D,)
        assert fit.post_rate.shape  == (D,)
        assert np.all(fit.post_shape > 0)
        assert np.all(fit.post_rate  > 0)

    def test_finite_log_evidence(self):
        fit = ep_kde_diagonal(X, np.ones(D), np.ones(D))
        assert np.isfinite(fit.log_evidence)

    def test_factor_shape(self):
        fit = ep_kde_diagonal(X, np.ones(D), np.ones(D))
        assert fit.shape_factors.shape == (N, D)
        assert fit.rate_factors.shape  == (N, D)

    def test_wrong_prior_length_raises(self):
        with pytest.raises(ValueError):
            ep_kde_diagonal(X, prior_shape=np.ones(D + 1), prior_rate=np.ones(D))


# ---------------------------------------------------------------------------
# Full
# ---------------------------------------------------------------------------
class TestFull:

    def test_returns_valid_precision(self):
        fit = ep_kde_full(X)
        assert fit is not None
        assert fit.post_nu > D
        eigs = np.linalg.eigvalsh(fit.post_mean)
        assert np.all(eigs > 0), "Posterior mean precision is not positive definite."

    def test_finite_log_evidence(self):
        fit = ep_kde_full(X)
        assert np.isfinite(fit.log_evidence)

    def test_bandwidth_is_inverse_of_mean_precision(self):
        fit = ep_kde_full(X)
        product = fit.post_mean @ fit.bandwidth_matrix
        assert np.allclose(product, np.eye(D), atol=1e-6)


# ---------------------------------------------------------------------------
# Online update
# ---------------------------------------------------------------------------
class TestOnline:

    def test_online_close_to_offline(self):
        m       = 10
        x_old   = X[:N - m]
        x_new   = X[N - m:]
        fit_old = ep_kde_isotropic(x_old, prior_shape=1.0, prior_rate=1.0)
        fit_upd = ep_kde_online(x_old, x_new,
                                prior_shape=1.0, prior_rate=1.0,
                                fit_old=fit_old)
        fit_all = ep_kde_isotropic(X, prior_shape=1.0, prior_rate=1.0)
        assert fit_upd is not None
        # Online and offline posteriors should be in the same ballpark
        diff = abs(fit_upd.post_mean_precision - fit_all.post_mean_precision)
        assert diff < 10 * fit_all.post_mean_precision, (
            f"Online ({fit_upd.post_mean_precision:.3f}) too far from "
            f"offline ({fit_all.post_mean_precision:.3f})."
        )

    def test_factor_length_grows(self):
        m       = 8
        x_old   = X[:N - m]
        x_new   = X[N - m:]
        fit_old = ep_kde_isotropic(x_old, prior_shape=1.0, prior_rate=1.0)
        fit_upd = ep_kde_online(x_old, x_new,
                                prior_shape=1.0, prior_rate=1.0,
                                fit_old=fit_old)
        assert fit_upd.shape_factors.shape == (N,)


# ---------------------------------------------------------------------------
# Prediction and model comparison
# ---------------------------------------------------------------------------
class TestPredict:

    def test_positive_densities(self):
        fit    = ep_kde_isotropic(X, prior_shape=1.0, prior_rate=1.0)
        Lambda = fit.post_mean_precision * np.eye(D)
        x_test = RNG.standard_normal((10, D))
        p      = kde_predict(x_test, X, Lambda)
        assert p.shape == (10,)
        assert np.all(p > 0)

    def test_log_scale(self):
        fit    = ep_kde_isotropic(X, prior_shape=1.0, prior_rate=1.0)
        Lambda = fit.post_mean_precision * np.eye(D)
        x_test = RNG.standard_normal((5, D))
        logp   = kde_predict(x_test, X, Lambda, log_scale=True)
        p      = kde_predict(x_test, X, Lambda, log_scale=False)
        assert np.allclose(np.exp(logp), p)

    def test_model_evidence_wrapper(self):
        fit = ep_kde_isotropic(X, prior_shape=1.0, prior_rate=1.0)
        ev  = model_evidence(fit)
        assert ev == fit.log_evidence

    def test_all_three_evidences_finite(self):
        fit_iso  = ep_kde_isotropic(X, prior_shape=1.0, prior_rate=1.0)
        fit_diag = ep_kde_diagonal(X,  np.ones(D), np.ones(D))
        fit_full = ep_kde_full(X)
        for fit in (fit_iso, fit_diag, fit_full):
            assert np.isfinite(model_evidence(fit))
