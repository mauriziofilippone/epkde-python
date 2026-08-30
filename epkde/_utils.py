"""
bayeskde._utils
~~~~~~~~~~~~~~~
Internal numerical helpers shared across all EP modules.

References
----------
Filippone, M. & Sanguinetti, G. (2011). Approximate inference of the bandwidth
in multivariate kernel density estimation.
Computational Statistics & Data Analysis, 55(12), 3104-3122.
doi:10.1016/j.csda.2011.05.023
"""

import numpy as np
from scipy.special import gammaln
from scipy.spatial.distance import pdist, squareform


# ---------------------------------------------------------------------------
# Log-normalization constant of Gamma(shape, rate)
#   log Z = shape * log(rate) - log Gamma(shape)
# Works element-wise on NumPy arrays.
# ---------------------------------------------------------------------------
def gamma_log_norm(shape, rate):
    """Log-normalization constant of Gamma(shape, rate)."""
    return shape * np.log(rate) - gammaln(shape)


# ---------------------------------------------------------------------------
# Log-normalization constant of Wishart(Lambda | prec_param, nu)
#   prec_param = W_0  (the precision / inverse-scale parameter, d x d)
#   Uses slogdet for numerical stability.
# ---------------------------------------------------------------------------
def wishart_log_norm(prec_param, nu):
    """Log-normalization constant of Wishart(Lambda | prec_param, nu)."""
    d = prec_param.shape[0]
    _, log_det = np.linalg.slogdet(prec_param)
    return (
        -nu / 2 * log_det
        - nu * d / 2 * np.log(2)
        - d * (d - 1) / 4 * np.log(np.pi)
        - np.sum(gammaln((nu + 1 - np.arange(1, d + 1)) / 2))
    )


# ---------------------------------------------------------------------------
# Squared pairwise Euclidean distance matrix  D[i,j] = ||x_i - x_j||^2
# Input x: (n, d) array.  Returns (n, n) array.
# ---------------------------------------------------------------------------
def sq_dist_matrix(x):
    """Squared pairwise Euclidean distances; returns (n, n) matrix."""
    x = np.atleast_2d(x)
    return squareform(pdist(x)) ** 2


# ---------------------------------------------------------------------------
# Cross squared distances between two sets of points.
# x: (n, d),  y: (m, d).  Returns (n, m) matrix D where D[i,j]=||x_i-y_j||^2
# Uses the identity ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a'b.
# ---------------------------------------------------------------------------
def sq_dist_cross(x, y):
    """Squared Euclidean distances between every pair (x_i, y_j)."""
    x = np.atleast_2d(x)
    y = np.atleast_2d(y)
    return (
        np.sum(x ** 2, axis=1, keepdims=True)
        + np.sum(y ** 2, axis=1)
        - 2 * x @ y.T
    )


# ---------------------------------------------------------------------------
# Numerically stable log(sum(exp(log_vals)))
# ---------------------------------------------------------------------------
def log_sum_exp(log_vals):
    """Numerically stable log-sum-exp over a 1-D array."""
    finite = log_vals[np.isfinite(log_vals)]
    if len(finite) == 0:
        return -np.inf
    m = np.max(finite)
    return m + np.log(np.sum(np.exp(log_vals - m)))


# ---------------------------------------------------------------------------
# Ensure x is a 2-D array of shape (n, d); return (n, d)
# ---------------------------------------------------------------------------
def as_data_matrix(x):
    """Coerce x to a 2-D float64 array (n, d)."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, np.newaxis]
    if x.ndim != 2:
        raise ValueError("x must be 1-D or 2-D.")
    return x
