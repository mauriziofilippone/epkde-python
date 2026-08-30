"""
bayeskde.full
~~~~~~~~~~~~~
EP inference for a full d x d kernel precision matrix.

Model
-----
  KDE kernel : N(x ; 0, Lambda^{-1})
  Prior      : Wishart(Lambda | prec_param_0, nu_0)   (nu_0=0 = flat prior)
  Likelihood : leave-one-out cross-validated (eq. 4 in the paper)

EP approximates the posterior with a Wishart distribution:
  q(Lambda) = Wishart(Lambda | Sigma_new^{-1}, nu_new)

The Woodbury / Sherman-Morrison identity (eq. 21) is used to update
the cavity precision matrix without a full matrix inversion per step.

References
----------
Filippone & Sanguinetti (2011), CSDA 55:3104-3122, Sections 3 & 5.
"""

import warnings
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from ._utils import wishart_log_norm, as_data_matrix


@dataclass
class FullEPResult:
    """Return type for :func:`ep_kde_full`."""

    post_prec: np.ndarray
    """(d, d) posterior Wishart precision parameter Lambda_new."""

    post_nu: float
    """Posterior Wishart degrees-of-freedom nu_new."""

    post_mean: np.ndarray
    """(d, d) posterior mean E[Lambda] = nu_new * Lambda_new."""

    bandwidth_matrix: np.ndarray
    """(d, d) posterior mean bandwidth matrix Sigma_new / nu_new = E[Lambda]^{-1}."""

    log_evidence: float
    """Approximate log model evidence."""

    log_norm_const: float
    """Log normalization constant of the approximate posterior."""


def ep_kde_full(
    x,
    prior_cov: Optional[np.ndarray] = None,
    prior_nu: float = 0.0,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Optional[FullEPResult]:
    """Run EP to approximate the posterior over the full kernel precision matrix.

    Parameters
    ----------
    x : array-like, shape (n, d)
        Training data matrix (must be 2-D).
    prior_cov : ndarray of shape (d, d), optional
        Prior covariance matrix Sigma_0 = Lambda_0^{-1}.
        Pass ``None`` (default) for a diffuse (near-flat) prior.
        Ignored when ``prior_nu = 0``.
    prior_nu : float
        Wishart degrees-of-freedom nu_0 for the prior.
        Use 0 (default) for an improper flat prior.
    max_iter : int
        Maximum number of EP outer iterations.
    tol : float
        Convergence tolerance on the change in nu.

    Returns
    -------
    FullEPResult or None
        None (with a warning) if EP fails to converge numerically.

    Examples
    --------
    >>> import numpy as np
    >>> from bayeskde import ep_kde_full
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal((60, 2))
    >>> fit = ep_kde_full(x)
    >>> print(fit.bandwidth_matrix)
    """
    x = as_data_matrix(x)
    n, d = x.shape
    Id   = np.eye(d)

    # --- Prior setup ---
    if prior_cov is None or prior_nu == 0:
        prior_cov = Id * 1e3
        prior_nu  = 0.0
    prior_cov = np.asarray(prior_cov, dtype=float)

    log_prior_norm = (0.0 if prior_nu == 0
                      else wishart_log_norm(np.linalg.inv(prior_cov), prior_nu))

    # --- Initialise EP factors ---
    # sigma_factors[j] = (d, d) approximate Wishart covariance parameter for factor j
    # nu_factors[j]    = approximate degrees-of-freedom for factor j
    init_cov = Id * 1e3
    init_nu  = float(d + 2)

    # Initialise so that the product of all factors + prior = starting posterior
    init_sigma_j   = (init_cov - prior_cov) / n
    sigma_factors    = np.tile(init_sigma_j[np.newaxis], (n, 1, 1))   # (n, d, d)
    nu_factors       = np.full(n, init_nu / n - prior_nu / n + d + 1)  # (n,)
    log_norm_factors = np.zeros(n)

    post_cov       = init_cov.copy()
    post_nu        = init_nu
    log_norm_const = 0.0

    woodbury_mats = np.empty((n, d, d))
    log_z         = np.empty(n)
    new_nu        = post_nu
    new_sigma     = post_cov.copy()
    log_new_norm  = 0.0

    # --- EP outer loop ---
    for _iter in range(max_iter):
        post_nu_prev = post_nu

        for j in range(n):
            # 1. Build cavity covariance (prior + sum of all factors except j)
            sum_sigma = prior_cov + sigma_factors.sum(axis=0) - sigma_factors[j]

            # Ensure positive definiteness via eigendecomposition
            eigvals, eigvecs = np.linalg.eigh(sum_sigma)
            min_eig = eigvals[0]
            if min_eig < 0:
                warnings.warn(
                    f"Cavity covariance not positive definite at obs {j}; "
                    "skipping factor update. Consider a tighter prior_cov."
                )
                continue   # match R behavior: skip this factor, leave it unchanged

            cavity_cov      = sum_sigma
            cavity_nu       = (prior_nu + nu_factors.sum() - nu_factors[j]
                               - (d + 1) * (n - 1))
            log_cavity_norm = (log_prior_norm
                               + log_norm_factors.sum() - log_norm_factors[j])

            # 2. Cavity precision via eigendecomposition (numerically stable)
            cavity_prec = (eigvecs / eigvals) @ eigvecs.T
            cavity_prec = 0.5 * (cavity_prec + cavity_prec.T)   # enforce symmetry

            # 3. Woodbury / Sherman-Morrison update (eq. 21)
            #    diff_vecs[:, r] = x[r] - x[j],  shape (d, n)
            #    U_r = Q - (Q a_r)(Q a_r)' / (1 + a_r' Q a_r)
            diff_vecs  = (x - x[j]).T                           # (d, n)
            prec_diffs = cavity_prec @ diff_vecs                # (d, n)
            denom      = 1.0 + np.sum(diff_vecs * prec_diffs, axis=0)  # (n,)

            for r in range(n):
                v = prec_diffs[:, r]
                woodbury_mats[r] = cavity_prec - np.outer(v, v) / denom[r]
            woodbury_mats[j] = Id   # self-term excluded

            tilt_alpha = cavity_nu + 1   # Wishart degrees of freedom

            # 4. Unnormalized log weights
            for r in range(n):
                log_z[r] = -wishart_log_norm(woodbury_mats[r], tilt_alpha)
            log_z[j] = -np.inf

            min_logz     = np.min(log_z[np.isfinite(log_z)])
            weights      = np.exp(log_z - min_logz)
            weights[j]   = 0.0
            total_weight = np.sum(weights)
            norm_weights = weights / total_weight   # (n,)

            if np.any(np.isnan(norm_weights)):
                warnings.warn("EP (full) failed to converge numerically.")
                fallback_prec = Id
                return FullEPResult(
                    post_prec        = fallback_prec,
                    post_nu          = float(d + 1),
                    post_mean        = fallback_prec * (d + 1),
                    bandwidth_matrix = Id / (d + 1),
                    log_norm_const   = 0.0,
                    log_evidence     = -np.inf,
                )

            log_norm_const_j = (log_cavity_norm
                                 - np.log(n - 1)
                                 - d / 2 * np.log(2 * np.pi)
                                 + min_logz + np.log(total_weight))

            # 5. Moment matching for the Wishart (eqs. 13-17)
            # E1 = E[Lambda] = tilt_alpha * sum_r w_r U_r  (d, d)
            E1 = tilt_alpha * np.einsum("r,rij->ij", norm_weights, woodbury_mats)

            # Frobenius-norm-based variance (scalar, eq. 14)
            rho = np.sum(
                norm_weights * (
                    (tilt_alpha + tilt_alpha ** 2) * np.sum(woodbury_mats ** 2,
                                                             axis=(1, 2))
                    + tilt_alpha * np.trace(woodbury_mats.reshape(n, d, d),
                                            axis1=1, axis2=2) ** 2
                )
            ) - np.sum(E1 ** 2)

            new_nu    = (np.sum(E1 ** 2) + np.trace(E1) ** 2) / rho
            new_sigma = np.linalg.inv(E1 / new_nu)
            log_new_norm = (log_norm_const_j
                            + wishart_log_norm(np.linalg.inv(new_sigma), new_nu))

            # 6. Update j-th EP factor (eqs. 18-20)
            sigma_factors[j]    = new_sigma - cavity_cov
            nu_factors[j]       = new_nu - cavity_nu + (d + 1)
            log_norm_factors[j] = log_new_norm - log_cavity_norm

        # Convergence check
        if abs(post_nu - new_nu) < tol:
            break
        post_cov       = new_sigma.copy()
        post_nu        = new_nu
        log_norm_const = log_new_norm

    post_cov       = new_sigma
    post_nu        = new_nu
    log_norm_const = log_new_norm
    post_prec      = np.linalg.inv(post_cov)

    return FullEPResult(
        post_prec        = post_prec,
        post_nu          = post_nu,
        post_mean        = post_nu * post_prec,
        bandwidth_matrix = post_cov / post_nu,
        log_norm_const   = log_norm_const,
        log_evidence     = log_norm_const - wishart_log_norm(post_prec, post_nu),
    )
