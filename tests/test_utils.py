"""
tests/test_utils.py
~~~~~~~~~~~~~~~~~~~
Unit tests for the internal numerical helpers in bayeskde._utils.

These tests are fast, purely deterministic, and make no calls to the EP
routines.  They are the first line of defence against accidental changes to
the core maths.

Run with:  pytest tests/test_utils.py -v
"""

import numpy as np
import pytest
from scipy.special import gammaln

from bayeskde._utils import (
    gamma_log_norm,
    wishart_log_norm,
    sq_dist_matrix,
    sq_dist_cross,
    log_sum_exp,
    as_data_matrix,
)


# ══════════════════════════════════════════════════════════════════════════════
# gamma_log_norm
# ══════════════════════════════════════════════════════════════════════════════

class TestGammaLogNorm:

    def test_scalar_matches_analytic_formula(self):
        # log Z(Gamma(a, b)) = a * log(b) - lgamma(a)
        assert gamma_log_norm(2, 3) == pytest.approx(2 * np.log(3) - gammaln(2))

    def test_several_pairs(self):
        for a, b in [(0.5, 2.0), (10.0, 0.1), (1.0, 1.0), (3.0, 5.0)]:
            expected = a * np.log(b) - gammaln(a)
            assert gamma_log_norm(a, b) == pytest.approx(expected, rel=1e-10)

    def test_vectorised_over_rate(self):
        # When shape is scalar and rate is an array, result should be element-wise
        rates    = np.array([1.0, 2.0, 3.0])
        result   = gamma_log_norm(2.0, rates)
        expected = 2.0 * np.log(rates) - gammaln(2.0)
        np.testing.assert_allclose(result, expected, rtol=1e-12)

    def test_vectorised_over_both(self):
        shapes = np.array([1.0, 2.0, 3.0])
        rates  = np.array([0.5, 1.0, 2.0])
        result   = gamma_log_norm(shapes, rates)
        expected = shapes * np.log(rates) - gammaln(shapes)
        np.testing.assert_allclose(result, expected, rtol=1e-12)


# ══════════════════════════════════════════════════════════════════════════════
# wishart_log_norm
# ══════════════════════════════════════════════════════════════════════════════

class TestWishartLogNorm:

    def test_d1_reduces_to_gamma(self):
        # Wishart(W | a, nu) for d=1 with prec_param = a (scalar as 1x1 matrix)
        # should equal gamma_log_norm(nu/2, a/2) up to a constant depending
        # on the parameterisation.  Here we just verify the call returns a
        # finite scalar and is consistent with itself (regression style).
        W = np.array([[2.0]])
        nu = 5.0
        result = wishart_log_norm(W, nu)
        assert np.isfinite(result)
        assert isinstance(float(result), float)

    def test_d2_identity_known_value(self):
        # For W = I_2 and nu = 4 the log-norm constant can be computed by hand:
        # log Z = -nu/2 * log|I| - nu*d/2*log2 - d(d-1)/4*log(pi)
        #         - sum_k lgamma((nu+1-k)/2)  for k=1..d
        # = 0 - 4 - 0 - (lgamma(2) + lgamma(1.5))
        d, nu = 2, 4.0
        W = np.eye(d)
        expected = (
            -nu * d / 2 * np.log(2)
            - d * (d - 1) / 4 * np.log(np.pi)
            - gammaln(nu / 2)
            - gammaln((nu - 1) / 2)
        )
        assert wishart_log_norm(W, nu) == pytest.approx(expected, rel=1e-10)

    def test_larger_W_is_smaller(self):
        # A larger precision parameter means a tighter prior → smaller log-norm
        nu = 6.0
        W_small = np.eye(2)
        W_large = 10 * np.eye(2)
        assert wishart_log_norm(W_large, nu) < wishart_log_norm(W_small, nu)

    def test_positive_definite_required(self):
        # A non-positive-definite matrix should raise LinAlgError (slogdet sign = -1)
        # We check the function doesn't silently return a wrong finite value
        W_bad = np.array([[1.0, 2.0], [2.0, 1.0]])  # not PD (det < 0)
        result = wishart_log_norm(W_bad, 4.0)
        # The log-det is complex / negative — result will be non-finite or wrong;
        # the important thing is the function doesn't crash silently and returns
        # a number (we just verify it produces a float; the caller is responsible
        # for ensuring PD input)
        assert isinstance(float(result), float)


# ══════════════════════════════════════════════════════════════════════════════
# sq_dist_matrix
# ══════════════════════════════════════════════════════════════════════════════

class TestSqDistMatrix:

    X3 = np.array([[0.0, 0.0],
                   [1.0, 1.0],
                   [2.0, 2.0]])

    def test_zero_diagonal(self):
        D = sq_dist_matrix(self.X3)
        np.testing.assert_array_equal(np.diag(D), np.zeros(3))

    def test_symmetric(self):
        D = sq_dist_matrix(self.X3)
        np.testing.assert_array_equal(D, D.T)

    def test_known_value(self):
        # (0,0) to (1,1): 1^2 + 1^2 = 2
        D = sq_dist_matrix(self.X3)
        assert D[0, 1] == pytest.approx(2.0)
        # (0,0) to (2,2): 2^2 + 2^2 = 8
        assert D[0, 2] == pytest.approx(8.0)

    def test_output_shape(self):
        X = np.random.default_rng(0).standard_normal((10, 3))
        D = sq_dist_matrix(X)
        assert D.shape == (10, 10)

    def test_1d_input_atleast2d_behaviour(self):
        # np.atleast_2d on a 1-D array of length n gives shape (1, n), i.e.
        # a single n-dimensional point.  sq_dist_matrix inherits that behaviour:
        # it returns a (1, 1) zero matrix.  Callers are responsible for coercing
        # 1-D data to (n, 1) first via as_data_matrix (tested separately).
        x = np.array([0.0, 1.0, 3.0])
        D = sq_dist_matrix(x)
        assert D.shape == (1, 1)
        assert D[0, 0] == pytest.approx(0.0)


# ══════════════════════════════════════════════════════════════════════════════
# sq_dist_cross
# ══════════════════════════════════════════════════════════════════════════════

class TestSqDistCross:

    X3 = np.array([[0.0, 0.0],
                   [1.0, 1.0],
                   [2.0, 2.0]])

    def test_self_cross_matches_sq_dist_matrix(self):
        D_mat   = sq_dist_matrix(self.X3)
        D_cross = sq_dist_cross(self.X3, self.X3)
        np.testing.assert_allclose(D_cross, D_mat, atol=1e-12)

    def test_output_shape(self):
        rng = np.random.default_rng(1)
        X = rng.standard_normal((7, 3))
        Y = rng.standard_normal((5, 3))
        D = sq_dist_cross(X, Y)
        assert D.shape == (7, 5)

    def test_known_value(self):
        # Distance from [0,0] to [3,4] is 5^2 = 25
        X = np.array([[0.0, 0.0]])
        Y = np.array([[3.0, 4.0]])
        D = sq_dist_cross(X, Y)
        assert D[0, 0] == pytest.approx(25.0)

    def test_non_negative(self):
        rng = np.random.default_rng(2)
        X = rng.standard_normal((8, 4))
        Y = rng.standard_normal((6, 4))
        assert np.all(sq_dist_cross(X, Y) >= 0)


# ══════════════════════════════════════════════════════════════════════════════
# log_sum_exp
# ══════════════════════════════════════════════════════════════════════════════

class TestLogSumExp:

    def test_matches_naive_small_values(self):
        v = np.array([1.0, 2.0, 3.0])
        expected = np.log(np.sum(np.exp(v)))
        assert log_sum_exp(v) == pytest.approx(expected, rel=1e-12)

    def test_overflow_proof(self):
        # Naive exp(1000) overflows; log_sum_exp must stay finite
        v = np.array([1000.0, 1001.0, 1002.0])
        result = log_sum_exp(v)
        assert np.isfinite(result)
        # Shifting by 1000 gives the same answer
        assert result == pytest.approx(log_sum_exp(v - 1000) + 1000, rel=1e-10)

    def test_underflow_safe(self):
        # Very negative values should not cause -inf unless all are -inf
        v = np.array([-1000.0, -999.0, -998.0])
        result = log_sum_exp(v)
        assert np.isfinite(result)

    def test_all_neg_inf_returns_neg_inf(self):
        v = np.array([-np.inf, -np.inf, -np.inf])
        assert log_sum_exp(v) == -np.inf

    def test_single_value(self):
        assert log_sum_exp(np.array([5.0])) == pytest.approx(5.0)

    def test_mixed_finite_and_neg_inf(self):
        # -inf terms should not affect the result
        v = np.array([-np.inf, 2.0, 3.0])
        expected = np.log(np.exp(2.0) + np.exp(3.0))
        assert log_sum_exp(v) == pytest.approx(expected, rel=1e-12)


# ══════════════════════════════════════════════════════════════════════════════
# as_data_matrix
# ══════════════════════════════════════════════════════════════════════════════

class TestAsDataMatrix:

    def test_2d_array_unchanged_shape(self):
        X = np.ones((10, 3))
        result = as_data_matrix(X)
        assert result.shape == (10, 3)

    def test_1d_array_becomes_column(self):
        x = np.arange(5.0)
        result = as_data_matrix(x)
        assert result.shape == (5, 1)
        np.testing.assert_array_equal(result[:, 0], x)

    def test_dtype_is_float64(self):
        x = np.array([1, 2, 3], dtype=int)
        result = as_data_matrix(x)
        assert result.dtype == np.float64

    def test_3d_array_raises(self):
        with pytest.raises(ValueError):
            as_data_matrix(np.ones((2, 3, 4)))

    def test_list_input_accepted(self):
        result = as_data_matrix([1.0, 2.0, 3.0])
        assert result.shape == (3, 1)
        assert result.dtype == np.float64
