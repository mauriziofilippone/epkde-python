"""
bayeskde.diagonal
~~~~~~~~~~~~~~~~~
EP inference for a diagonal kernel precision matrix.

Model
-----
  KDE kernel : N(x ; 0, diag(lambda)^{-1})  where lambda = (lambda_1,...,lambda_d)
  Prior      : independent Gamma(lambda_k | prior_shape[k], prior_rate[k])
  Likelihood : leave-one-out cross-validated (eq. 4 in the paper)

EP approximates the posterior with independent Gamma marginals:
  q(lambda_k) = Gamma(lambda_k | post_shape[k], post_rate[k])

References
----------
Filippone & Sanguinetti (2011), CSDA 55:3104-3122, Appendix.
"""

import warnings
import numpy as np
from dataclasses import dataclass
from typing import Optional

from ._utils import gamma_log_norm, as_data_matrix


@dataclass
class DiagonalEPResult:
    """Return type for :func:`ep_kde_diagonal`."""

    post_shape: np.ndarray
    """(d,) array of posterior Gamma shape parameters."""

    post_rate: np.ndarray
    """(d,) array of posterior Gamma rate parameters."""

    post_mean_precision: np.ndarray
    """(d,) posterior mean precision E[lambda_k] = post_shape[k] / post_rate[k]."""

    log_evidence: float
    """Approximate log model evidence."""

    log_norm_const: float
    """Log normalization constant of the approximate posterior."""

    shape_factors: np.ndarray
    """(n, d) matrix of EP factor shape parameters."""

    rate_factors: np.ndarray
    """(n, d) matrix of EP factor rate parameters."""

    log_norm_factors: np.ndarray
    """(n,) array of EP factor log normalization constants."""


def ep_kde_diagonal(
    x,
    prior_shape,
    prior_rate,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Optional[DiagonalEPResult]:
    """Run EP to approximate the posterior over the diagonal kernel precision.

    Parameters
    ----------
    x : array-like, shape (n, d)
        Training data matrix (must be 2-D).
    prior_shape : array-like, shape (d,)
        Shape parameters a_{0k} for the independent Gamma priors on lambda_k.
        Pass ``np.zeros(d)`` for an improper flat prior.
    prior_rate : array-like, shape (d,)
        Rate parameters b_{0k}.  Pass ``np.zeros(d)`` for a flat prior.
    max_iter : int
        Maximum number of EP outer iterations.
    tol : float
        Convergence tolerance (summed absolute change in posterior parameters).

    Returns
    -------
    DiagonalEPResult or None
        None is returned (with a warning) if EP fails to converge.

    Examples
    --------
    >>> import numpy as np
    >>> from bayeskde import ep_kde_diagonal
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal((80, 3))
    >>> fit = ep_kde_diagonal(x,
    ...                       prior_shape=np.ones(3),
    ...                       prior_rate=np.ones(3))
    >>> print(fit.post_mean_precision)
    """
    x = as_data_matrix(x)
    n, d = x.shape

    prior_shape = np.asarray(prior_shape, dtype=float)
    prior_rate  = np.asarray(prior_rate,  dtype=float)
    if prior_shape.ndim == 0:
        prior_shape = np.full(d, float(prior_shape))
    if prior_rate.ndim == 0:
        prior_rate = np.full(d, float(prior_rate))
    if prior_shape.shape != (d,) or prior_rate.shape != (d,):
        raise ValueError("prior_shape and prior_rate must each have length d.")

    # --- Precompute per-dimension half squared distances ---
    # half_sq_dists[r, j, k] = (x[r,k] - x[j,k])^2 / 2
    half_sq_dists = np.empty((n, n, d))
    for k in range(d):
        col = x[:, k]
        mat = 0.5 * (col[:, None] - col[None, :]) ** 2   # (n, n)
        np.fill_diagonal(mat, 1.0)                        # dummy; excluded in EP
        half_sq_dists[:, :, k] = mat

    # --- Initialise EP factors ---
    init_shape = np.ones(d)
    init_rate  = np.full(d, 0.01)

    shape_factors    = np.empty((n, d))
    rate_factors     = np.empty((n, d))
    for k in range(d):
        shape_factors[:, k] = 1.0 - prior_shape[k] / n + init_shape[k] / n
        rate_factors[:, k]  = -prior_rate[k]  / n + init_rate[k]  / n
    log_norm_factors = np.zeros(n)

    # Log normalization of the prior (sum over active dimensions)
    active_dims    = prior_shape != 0
    log_prior_norm = float(np.sum(
        gamma_log_norm(prior_shape[active_dims], prior_rate[active_dims])
    )) if np.any(active_dims) else 0.0

    post_shape     = init_shape.copy()
    post_rate      = init_rate.copy()
    log_norm_const = 0.0
    new_shape = new_rate = None
    log_new_norm = 0.0

    # --- EP outer loop ---
    for _iter in range(max_iter):
        post_shape_prev = post_shape.copy()
        post_rate_prev  = post_rate.copy()

        for j in range(n):
            # 1. Cavity distribution (vector over dimensions)
            cavity_shape = (shape_factors.sum(axis=0) + prior_shape
                            - shape_factors[j] - (n - 1))   # (d,)
            cavity_rate  = (rate_factors.sum(axis=0)  + prior_rate
                            - rate_factors[j])                # (d,)
            log_cavity_norm = (log_prior_norm
                               + log_norm_factors.sum() - log_norm_factors[j])

            # Guard negative cavity rates
            neg_k = cavity_rate < 0
            if np.any(neg_k):
                warnings.warn(
                    f"Cavity rate negative in dim(s) {np.where(neg_k)[0]} "
                    f"at obs {j}; adjusting prior."
                )
                prior_rate[neg_k]   += -cavity_rate[neg_k] + 1e-3
                cavity_rate[neg_k]   = 1e-3

            # 2. Tilted distribution: product of d Gamma mixtures
            tilt_shape = cavity_shape + 0.5    # (d,)
            # tilt_rates[r, k] = cavity_rate[k] + half_sq_dists[r, j, k]
            tilt_rates = cavity_rate + half_sq_dists[:, j, :]  # (n, d)

            # 3. Unnormalized log weights (sum over dimensions)
            log_weights = np.zeros(n)
            for k in range(d):
                log_weights -= gamma_log_norm(tilt_shape[k], tilt_rates[:, k])

            if np.any(np.isnan(log_weights)):
                warnings.warn(
                    f"EP (diagonal) did not converge at obs {j}. "
                    "Try larger prior_shape / prior_rate."
                )
                return None

            weights      = np.exp(log_weights)
            weights[j]   = 0.0
            total_weight = np.sum(weights)
            norm_weights = weights / total_weight   # (n,)

            log_norm_const_j = (log_cavity_norm
                                 - np.log(n - 1)
                                 - d / 2 * np.log(2 * np.pi)
                                 + np.log(total_weight))

            # 4. Moment matching per dimension
            # E[lambda_k] and Var[lambda_k] under the weighted mixture
            # norm_weights: (n,),  tilt_shape: (d,),  tilt_rates: (n, d)
            e1 = (norm_weights @ (tilt_shape / tilt_rates))   # (d,)
            e2 = (norm_weights @ (tilt_shape / tilt_rates ** 2
                                  + (tilt_shape / tilt_rates) ** 2)
                  - e1 ** 2)                                    # (d,)

            new_shape = e1 ** 2 / e2
            new_rate  = e1      / e2
            log_new_norm = (log_norm_const_j
                            + float(np.sum(gamma_log_norm(new_shape, new_rate))))

            # 5. Update the j-th EP factor
            log_norm_factors[j] = log_new_norm - log_cavity_norm
            shape_factors[j]    = new_shape - cavity_shape + 1.0
            rate_factors[j]     = new_rate  - cavity_rate

        # Convergence check
        change = np.sum(np.abs(post_shape - new_shape) + np.abs(post_rate - new_rate))
        if change < tol:
            break
        post_shape     = new_shape.copy()
        post_rate      = new_rate.copy()
        log_norm_const = log_new_norm

    post_shape     = new_shape
    post_rate      = new_rate
    log_norm_const = log_new_norm

    return DiagonalEPResult(
        post_shape           = post_shape.copy(),
        post_rate            = post_rate.copy(),
        post_mean_precision  = post_shape / post_rate,
        log_evidence         = log_norm_const - float(np.sum(gamma_log_norm(post_shape, post_rate))),
        log_norm_const       = log_norm_const,
        shape_factors        = shape_factors.copy(),
        rate_factors         = rate_factors.copy(),
        log_norm_factors     = log_norm_factors.copy(),
    )
