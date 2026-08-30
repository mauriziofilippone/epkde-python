"""
bayeskde.isotropic
~~~~~~~~~~~~~~~~~~
EP inference for isotropic (scalar) kernel precision.

Model
-----
  KDE kernel : N(x ; 0, lambda^{-1} I_d)
  Prior      : Gamma(lambda | prior_shape, prior_rate)
  Likelihood : leave-one-out cross-validated (eq. 4 in the paper)

EP approximates the posterior with a Gamma distribution:
  q(lambda) = Gamma(lambda | post_shape, post_rate)

References
----------
Filippone & Sanguinetti (2011), CSDA 55:3104-3122, Sections 3 & Appendix.
"""

import warnings
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from ._utils import gamma_log_norm, sq_dist_matrix, sq_dist_cross, as_data_matrix


@dataclass
class IsotropicEPResult:
    """Return type for :func:`ep_kde_isotropic` and :func:`ep_kde_online`."""

    post_shape: float
    """Posterior Gamma shape parameter a."""

    post_rate: float
    """Posterior Gamma rate parameter b."""

    post_mean_precision: float
    """Posterior mean E[lambda] = post_shape / post_rate."""

    log_evidence: float
    """Approximate log model evidence."""

    log_norm_const: float
    """Log normalization constant of the approximate posterior (expert use)."""

    shape_factors: np.ndarray
    """(n,) array of EP factor shape parameters, one per training point."""

    rate_factors: np.ndarray
    """(n,) array of EP factor rate parameters, one per training point."""

    log_norm_factors: np.ndarray
    """(n,) array of EP factor log normalization constants."""

    prior_shape: float = 0.0
    """Prior shape used in this fit (stored for online updates)."""

    prior_rate: float = 0.0
    """Prior rate used in this fit (stored for online updates)."""


def ep_kde_isotropic(
    x,
    prior_shape: float = 0.0,
    prior_rate: float = 0.0,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> Optional[IsotropicEPResult]:
    """Run EP to approximate the posterior over the isotropic kernel precision.

    Parameters
    ----------
    x : array-like, shape (n,) or (n, d)
        Training data.
    prior_shape : float
        Shape a_0 of the Gamma prior on lambda (0 = improper flat prior).
    prior_rate : float
        Rate b_0 of the Gamma prior on lambda (0 = improper flat prior).
    max_iter : int
        Maximum number of EP outer iterations.
    tol : float
        Convergence tolerance on the change in posterior parameters.

    Returns
    -------
    IsotropicEPResult or None
        None is returned (with a warning) if EP fails to converge.

    Examples
    --------
    >>> import numpy as np
    >>> from bayeskde import ep_kde_isotropic
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal((100, 2))
    >>> fit = ep_kde_isotropic(x, prior_shape=1.0, prior_rate=1.0)
    >>> print(f"Posterior mean precision: {fit.post_mean_precision:.3f}")
    """
    x = as_data_matrix(x)
    n, d = x.shape

    # --- Precompute half squared pairwise distances ---
    # half_sq_dists[r, j] = ||x_r - x_j||^2 / 2
    # Diagonal entries are set to a dummy value of 1;
    # the j-th entry is zeroed out later (leave-one-out).
    half_sq_dists = sq_dist_matrix(x) / 2
    np.fill_diagonal(half_sq_dists, 1.0)

    # --- Initialise EP factors ---
    # f_j(lambda) ~ Gamma(lambda | shape_factors[j], rate_factors[j])
    # Initialised so that their product equals a diffuse starting posterior.
    init_shape = 1.0
    init_rate  = 0.01

    shape_factors    = np.full(n, 1.0 - prior_shape / n + init_shape / n)
    rate_factors     = np.full(n, -prior_rate  / n + init_rate  / n)
    log_norm_factors = np.zeros(n)

    log_prior_norm = (0.0 if (prior_shape == 0 and prior_rate == 0)
                      else float(gamma_log_norm(prior_shape, prior_rate)))

    post_shape     = init_shape
    post_rate      = init_rate
    log_norm_const = 0.0
    new_shape = new_rate = log_new_norm = 0.0  # will be set in loop

    # --- EP outer loop ---
    for _iter in range(max_iter):
        post_shape_prev = post_shape
        post_rate_prev  = post_rate

        for j in range(n):
            # 1. Cavity distribution q^{-j}(lambda) = Gamma(cavity_shape, cavity_rate)
            cavity_shape = (np.sum(shape_factors) + prior_shape
                            - shape_factors[j] - (n - 1))
            cavity_rate  = (np.sum(rate_factors)  + prior_rate
                            - rate_factors[j])
            log_cavity_norm = (log_prior_norm
                               + np.sum(log_norm_factors) - log_norm_factors[j])

            # Guard: cavity rate must stay positive
            if cavity_rate < 0:
                warnings.warn(
                    f"Cavity rate went negative at observation {j}; "
                    "adjusting prior_rate. Consider a larger prior_rate."
                )
                prior_rate += -cavity_rate + 1e-3
                cavity_rate = 1e-3

            # 2. Tilted distribution: mixture of Gamma over r != j
            tilt_shape = cavity_shape + d / 2           # scalar
            tilt_rates = cavity_rate + half_sq_dists[:, j]  # (n,)

            # 3. Unnormalized log weights
            log_weights = -gamma_log_norm(tilt_shape, tilt_rates)  # (n,)
            if np.any(np.isnan(log_weights)):
                warnings.warn(
                    f"EP (isotropic) did not converge at observation {j}. "
                    "Try larger prior_shape / prior_rate."
                )
                return None

            weights = np.exp(log_weights)
            weights[j] = 0.0          # exclude self-term (leave-one-out)
            total_weight = np.sum(weights)
            norm_weights = weights / total_weight

            log_norm_const_j = (log_cavity_norm
                                 - np.log(n - 1)
                                 - d / 2 * np.log(2 * np.pi)
                                 + np.log(total_weight))

            # 4. Moment matching: Gamma with the same mean and variance
            #    as the tilted distribution.
            e1 = np.sum(norm_weights * tilt_shape / tilt_rates)  # E[lambda]
            e2 = (np.sum(norm_weights *
                          (tilt_shape / tilt_rates ** 2 +
                           (tilt_shape / tilt_rates) ** 2))
                  - e1 ** 2)                                      # Var[lambda]

            new_shape = e1 ** 2 / e2
            new_rate  = e1      / e2
            log_new_norm = log_norm_const_j + float(gamma_log_norm(new_shape, new_rate))

            # 5. Update j-th EP factor (divide new joint by cavity)
            log_norm_factors[j] = log_new_norm - log_cavity_norm
            shape_factors[j]    = (new_shape + n
                                   - (np.sum(shape_factors) + prior_shape - shape_factors[j]))
            rate_factors[j]     = (new_rate
                                   - (np.sum(rate_factors) + prior_rate - rate_factors[j]))

        # Convergence check
        if abs(post_shape - new_shape) + abs(post_rate - new_rate) < tol:
            break
        post_shape     = new_shape
        post_rate      = new_rate
        log_norm_const = log_new_norm

    post_shape     = new_shape
    post_rate      = new_rate
    log_norm_const = log_new_norm

    return IsotropicEPResult(
        post_shape           = post_shape,
        post_rate            = post_rate,
        post_mean_precision  = post_shape / post_rate,
        log_evidence         = log_norm_const - float(gamma_log_norm(post_shape, post_rate)),
        log_norm_const       = log_norm_const,
        shape_factors        = shape_factors.copy(),
        rate_factors         = rate_factors.copy(),
        log_norm_factors     = log_norm_factors.copy(),
        prior_shape          = prior_shape,
        prior_rate           = prior_rate,
    )


def ep_kde_online(
    x_old,
    x_new,
    prior_shape: float,
    prior_rate: float,
    fit_old: IsotropicEPResult,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> Optional[IsotropicEPResult]:
    """Update an isotropic EP fit when new data arrive (online learning).

    Incorporates *m* new observations into a previously computed EP
    approximation on *n* original points, without reprocessing the original
    data from scratch.

    Parameters
    ----------
    x_old : array-like, shape (n, d)
        Original training data used to produce *fit_old*.
    x_new : array-like, shape (m, d)
        New observations to incorporate.
    prior_shape, prior_rate : float
        Prior parameters (same values as used for *fit_old*).
    fit_old : IsotropicEPResult
        Result returned by :func:`ep_kde_isotropic` on *x_old*.
    max_iter, tol : int, float
        Convergence control.

    Returns
    -------
    IsotropicEPResult or None
    """
    x_old = as_data_matrix(x_old)
    x_new = as_data_matrix(x_new)
    n, d = x_old.shape
    m    = x_new.shape[0]

    shape_factors_old    = fit_old.shape_factors.copy()
    rate_factors_old     = fit_old.rate_factors.copy()
    log_norm_factors_old = fit_old.log_norm_factors.copy()

    # Current posterior from old fit becomes the updated prior for step 1
    updated_prior_shape = fit_old.prior_shape + np.sum(shape_factors_old) - n
    updated_prior_rate  = fit_old.prior_rate  + np.sum(rate_factors_old)

    log_prior_norm = (0.0 if (prior_shape == 0 and prior_rate == 0)
                      else float(gamma_log_norm(prior_shape, prior_rate)))

    # Cross distances: (m+n) x m, rows 0..m-1 are new-to-new, rows m..m+n-1 old-to-new
    all_pts           = np.vstack([x_new, x_old])
    sq_d_all_to_new   = sq_dist_cross(all_pts, x_new)   # (m+n, m)
    half_old_to_new   = sq_d_all_to_new[m:, :] / 2      # (n, m)

    shape_factors    = shape_factors_old.copy()
    rate_factors     = rate_factors_old.copy()
    log_norm_factors = log_norm_factors_old.copy()

    post_shape = updated_prior_shape
    post_rate  = updated_prior_rate
    new_shape = new_rate = log_new_norm = 0.0

    # ---- Step 1: refine old n factors to account for the n+m model ----
    for _iter in range(max_iter):
        for j in range(n):
            cavity_shape = (np.sum(shape_factors) + prior_shape
                            - shape_factors[j] - (n - 1))
            cavity_rate  = (np.sum(rate_factors)  + prior_rate
                            - rate_factors[j])
            log_cavity_norm = (log_prior_norm
                               + np.sum(log_norm_factors) - log_norm_factors[j])

            if cavity_rate < 0:
                prior_rate += -cavity_rate + 1e-3
                cavity_rate = 1e-3

            # Mixture: m new-data terms + 1 collapsed-old-data term
            tilt_shape_new = cavity_shape + d / 2
            tilt_rates_new = cavity_rate + half_old_to_new[j, :]   # (m,)

            tilt_shape_old = cavity_shape + shape_factors_old[j] - 1
            tilt_rate_old  = cavity_rate  + rate_factors_old[j]

            alpha_vec = np.concatenate([np.full(m, tilt_shape_new),
                                        [tilt_shape_old]])
            beta_vec  = np.concatenate([tilt_rates_new, [tilt_rate_old]])

            log_weights = -gamma_log_norm(alpha_vec, beta_vec)
            # Scale the collapsed old-data term by its original normalization
            log_weights[-1] += (np.log(n - 1)
                                + log_norm_factors_old[j]
                                + d / 2 * np.log(2 * np.pi))

            if np.any(np.isnan(log_weights)):
                warnings.warn(f"Online EP failed at old observation {j}.")
                return None

            weights      = np.exp(log_weights)
            total_weight = np.sum(weights)
            norm_weights = weights / total_weight

            log_norm_const_j = (log_cavity_norm
                                 - np.log(n + m - 1)
                                 - d / 2 * np.log(2 * np.pi)
                                 + np.log(total_weight))

            e1 = np.sum(norm_weights * alpha_vec / beta_vec)
            e2 = (np.sum(norm_weights *
                          (alpha_vec / beta_vec ** 2 +
                           (alpha_vec / beta_vec) ** 2))
                  - e1 ** 2)

            new_shape = e1 ** 2 / e2
            new_rate  = e1      / e2
            log_new_norm = log_norm_const_j + float(gamma_log_norm(new_shape, new_rate))

            log_norm_factors[j] = log_new_norm - log_cavity_norm
            shape_factors[j]    = (new_shape + n
                                   - (np.sum(shape_factors) + prior_shape - shape_factors[j]))
            rate_factors[j]     = (new_rate
                                   - (np.sum(rate_factors) + prior_rate - rate_factors[j]))

        if abs(post_shape - new_shape) + abs(post_rate - new_rate) < tol:
            break
        post_shape = new_shape
        post_rate  = new_rate

    # The updated posterior serves as the prior for step 2
    new_prior_shape    = new_shape
    new_prior_rate     = new_rate
    log_new_prior_norm = log_new_norm

    saved_shape    = shape_factors.copy()
    saved_rate     = rate_factors.copy()
    saved_log_norm = log_norm_factors.copy()

    # ---- Step 2: run EP for the m new factors ----
    # Use the full (m+n) x m distance matrix so old observations serve
    # as kernel centres in the LOO likelihood for each new point.
    half_sq_full = sq_d_all_to_new / 2          # (m+n, m)
    for _k in range(m):                          # dummy self-distance on diagonal
        half_sq_full[_k, _k] = 1.0

    shape_factors_new    = np.ones(m)
    rate_factors_new     = np.full(m, 0.01)
    log_norm_factors_new = np.zeros(m)

    post_shape = new_prior_shape
    post_rate  = new_prior_rate
    new_shape = new_rate = log_new_norm = 0.0

    for _iter in range(max_iter):
        for j in range(m):
            cavity_shape = (np.sum(shape_factors_new) + new_prior_shape
                            - shape_factors_new[j] - (m - 1))
            cavity_rate  = (np.sum(rate_factors_new)  + new_prior_rate
                            - rate_factors_new[j])
            log_cavity_norm = (log_new_prior_norm
                               + np.sum(log_norm_factors_new) - log_norm_factors_new[j])

            if cavity_rate < 0:
                new_prior_rate += -cavity_rate + 1e-3
                cavity_rate = 1e-3

            tilt_shape = cavity_shape + d / 2
            tilt_rates = cavity_rate + half_sq_full[:, j]  # length m+n

            log_weights  = -gamma_log_norm(tilt_shape, tilt_rates)
            weights      = np.exp(log_weights)
            weights[j]   = 0.0
            total_weight = np.sum(weights)
            norm_weights = weights / total_weight

            log_norm_const_j = (log_cavity_norm
                                 - np.log(n + m - 1)
                                 - d / 2 * np.log(2 * np.pi)
                                 + np.log(total_weight))

            e1 = np.sum(norm_weights * tilt_shape / tilt_rates)
            e2 = (np.sum(norm_weights *
                          (tilt_shape / tilt_rates ** 2 +
                           (tilt_shape / tilt_rates) ** 2))
                  - e1 ** 2)

            new_shape = e1 ** 2 / e2
            new_rate  = e1      / e2
            log_new_norm = log_norm_const_j + float(gamma_log_norm(new_shape, new_rate))

            log_norm_factors_new[j] = log_new_norm - log_cavity_norm
            shape_factors_new[j]    = (new_shape + m
                                       - (np.sum(shape_factors_new) + new_prior_shape
                                          - shape_factors_new[j]))
            rate_factors_new[j]     = (new_rate
                                       - (np.sum(rate_factors_new) + new_prior_rate
                                          - rate_factors_new[j]))

        if abs(post_shape - new_shape) + abs(post_rate - new_rate) < tol:
            break
        post_shape = new_shape
        post_rate  = new_rate

    post_shape     = new_shape
    post_rate      = new_rate
    log_norm_const = log_new_norm

    return IsotropicEPResult(
        post_shape           = post_shape,
        post_rate            = post_rate,
        post_mean_precision  = post_shape / post_rate,
        log_evidence         = log_norm_const - float(gamma_log_norm(post_shape, post_rate)),
        log_norm_const       = log_norm_const,
        shape_factors        = np.concatenate([saved_shape,    shape_factors_new]),
        rate_factors         = np.concatenate([saved_rate,     rate_factors_new]),
        log_norm_factors     = np.concatenate([saved_log_norm, log_norm_factors_new]),
    )
